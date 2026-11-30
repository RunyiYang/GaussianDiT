"""Training loop of GaussianDiT (one process per GPU, torchrun or srun).

Run directory: <run>/config.json (frozen at the first start; a changed config is a new run),
<run>/checkpoints/step_XXXXXXX.pt, <run>/latest.json {checkpoint, sha256, update, status: running|interrupted|
finished}, <run>/metrics.jsonl. SIGUSR1 (e.g. Slurm's warning signal before the time limit) or SIGTERM makes every
rank finish its update; a checkpoint is written with status "interrupted" and the process exits 0; rerunning the same
command resumes from latest.json.

Data: one TokenBatches stream per rank (token-budget varlen batches, its own seed per rank and restart), plus per-scene
context masks (`known` tokens: one side of a vertical plane, or everything outside an xy box), so one network learns
unconditional generation and scene completion.
"""
from __future__ import annotations

import contextlib
import datetime
import hashlib
import json
import math
import os
import signal
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from gaussiandit.dit.model import build_model, loss as flow_loss
from gaussiandit.dit.tokens import PackedScenes, SampleConfig, TokenBatches, collate, sample_scene

DEFAULTS = dict(
    seed=0,
    total_updates=400_000,
    ckpt_every=2_000,             # rolling checkpoint (latest.json); older rolling checkpoints are deleted
    keep_every=20_000,            # checkpoints kept forever
    log_every=50,
    val_every=5_000,
    val_scenes=64,                # deterministic val-loss scenes (fixed phase, crop and generator)
    data=dict(train="", val="", batch_tokens=20480, max_tokens=4096, random_phase=True, workers=4, accum=1),
    context=dict(p_half=0.25, p_box=0.15),   # per scene: known = one side of a vertical plane / outside an xy box
    optim=dict(lr=2e-4, betas=(0.9, 0.95), weight_decay=0.0, eps=1e-8, warmup=2_000, schedule="constant",
               min_lr_factor=0.1, grad_clip=1.0, ema=0.9999),
    model=dict(token_dim=4104, width=1024, depth=16, head_dim=64, t_shift=6.0, flag_weight=16.0),
)


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def load_config(path: str | Path) -> dict:
    return config_from_dict(json.loads(Path(path).read_text()))


def config_from_dict(d: dict) -> dict:
    return _merge(DEFAULTS, d)


class HashingWriter:
    """File wrapper that hashes what torch.save writes, so a checkpoint is never read back to be hashed (half the
    I/O; matters on GCP nodes, which reach the shared filesystem over a slow link)."""

    def __init__(self, f):
        self.f, self.h = f, hashlib.sha256()

    def write(self, b):
        self.h.update(b)
        return self.f.write(b)

    def flush(self):
        self.f.flush()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ context masks
def context_masks(batch: dict, rng: np.random.Generator, p_half: float, p_box: float) -> torch.Tensor:
    """Per scene: with p_half the tokens on one side of a random vertical plane (x or y, at a 20-80% quantile) are
    known (outpainting); with p_box the tokens OUTSIDE a random xy box covering 20-60% of each extent are known
    (inpainting); otherwise none (unconditional)."""
    pos = batch["pos"].numpy()
    known = np.zeros(len(pos), bool)
    at = 0
    for n in batch["seq_counts"].tolist():
        p = pos[at:at + n]
        u = rng.random()
        if u < p_half:
            ax = int(rng.integers(0, 2))
            sgn = 1.0 if rng.random() < 0.5 else -1.0
            thr = np.quantile(sgn * p[:, ax], rng.uniform(0.2, 0.8))
            known[at:at + n] = sgn * p[:, ax] < thr
        elif u < p_half + p_box:
            lo, hi = p[:, :2].min(0), p[:, :2].max(0)
            size = (hi - lo) * rng.uniform(0.2, 0.6, 2)
            a = lo + (hi - lo - size) * rng.random(2)
            inside = np.all((p[:, :2] >= a) & (p[:, :2] <= a + size), axis=1)
            known[at:at + n] = ~inside
        at += n
    return torch.from_numpy(known)


# ------------------------------------------------------------------------------------------------ helpers
def lr_at(o: dict, step: int, total: int) -> float:
    w = o["warmup"]
    if step < w:
        return o["lr"] * (step + 1) / w
    if o["schedule"] == "cosine":
        f = min(1.0, (step - w) / max(1, total - w))
        return o["lr"] * (o["min_lr_factor"] + (1 - o["min_lr_factor"]) * 0.5 * (1 + math.cos(math.pi * f)))
    return o["lr"]


def to_device(batch: dict, device) -> dict:
    out = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
    out["x0"] = out["x0"].float()               # float16 on the host, float32 for the objective
    return out


class Stop:
    """SIGUSR1 (time limit) or SIGTERM (preemption; 30 s before SIGKILL) -> stop after the current update (all ranks
    agree via all-reduce) and checkpoint. A preempted save may not finish in time; latest.json only ever names a
    complete checkpoint."""

    def __init__(self):
        self.flag = False
        signal.signal(signal.SIGUSR1, self._set)
        signal.signal(signal.SIGTERM, self._set)

    def _set(self, *_):
        self.flag = True


def val_batches(root: str, cfg: dict, n: int, rank: int, world: int) -> list[dict]:
    """Deterministic val scenes (fixed per-scene phase/crop), sharded over ranks, one scene per batch."""
    store = PackedScenes(root)
    sc = SampleConfig(max_tokens=cfg["data"]["max_tokens"], random_phase=cfg["data"]["random_phase"])   # same token grid as training
    out = []
    for i in range(min(n, len(store)))[rank::world]:
        out.append(collate([sample_scene(store, i, np.random.default_rng([12345, i]), sc)]))
    return out


# ------------------------------------------------------------------------------------------------ training
def train(config_path: str, run: str, resume: str | None = None, device: str | None = None):
    run = Path(run)
    cfg = load_config(config_path)
    world = int(os.getenv("WORLD_SIZE", 1))
    rank = int(os.getenv("RANK", 0))
    local = int(os.getenv("LOCAL_RANK", 0))
    if device is None:
        device = f"cuda:{local}" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    if world > 1:
        dist.init_process_group("nccl" if dev.type == "cuda" else "gloo", timeout=datetime.timedelta(hours=1))
    if rank == 0:
        (run/"checkpoints").mkdir(parents=True, exist_ok=True)
        for t in (run/"checkpoints").glob("step_*.tmp"):      # a save cut short by preemption (never named by latest.json)
            t.unlink(missing_ok=True)
        frozen = run/"config.json"
        if frozen.exists() and json.loads(frozen.read_text()) != json.loads(json.dumps(cfg)):
            raise SystemExit(f"{frozen} differs from {config_path}: a changed config is a new run")
        frozen.write_text(json.dumps(cfg, indent=1))
    torch.manual_seed(cfg["seed"] + rank)
    model = build_model(cfg["model"]).to(dev)
    o = cfg["optim"]
    decay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
    other = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=o["weight_decay"]), dict(params=other, weight_decay=0.0)],
                            lr=o["lr"], betas=tuple(o["betas"]), eps=o["eps"], fused=dev.type == "cuda")
    ema = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
    step, restarts = 0, 0
    latest = run/"latest.json"
    if resume is None and latest.exists():
        resume = str(run/json.loads(latest.read_text())["checkpoint"])
    if resume:
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        ema = {k: v.to(dev) for k, v in ck["ema"].items()}
        step, restarts = int(ck["step"]), int(ck.get("restarts", 0)) + 1
        del ck
    ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local] if dev.type == "cuda" else None) if world > 1 else model
    dc = cfg["data"]
    stream = TokenBatches(dc["train"], dc["batch_tokens"], SampleConfig(max_tokens=dc["max_tokens"], random_phase=dc["random_phase"]),
                          seed=cfg["seed"] * 1000 + restarts, rank=rank)
    loader = torch.utils.data.DataLoader(stream, batch_size=None, num_workers=dc["workers"], pin_memory=dev.type == "cuda",
                                         prefetch_factor=4 if dc["workers"] else None, persistent_workers=bool(dc["workers"]))
    vals = val_batches(dc["val"], cfg, cfg["val_scenes"], rank, world) if dc.get("val") else []
    latent_map = PackedScenes(dc["train"]).map.as_dict()     # stored with every checkpoint: sampling needs it to decode
    ctx_rng = np.random.default_rng([cfg["seed"], rank, restarts, 7])
    gen = torch.Generator(device=dev).manual_seed(cfg["seed"] * 7919 + rank * 104729 + restarts)
    stop = Stop()
    metrics = open(run/"metrics.jsonl", "a") if rank == 0 else None
    acc, t0, tokens, bad = {}, time.time(), 0, 0
    it = iter(loader)

    def save(status: str):
        if rank == 0:
            path = run/"checkpoints"/f"step_{step:07d}.pt"
            tmp = path.with_suffix(".tmp")
            with open(tmp, "wb") as f:
                hw = HashingWriter(f)
                torch.save(dict(model=model.state_dict(), ema={k: v.cpu() for k, v in ema.items()}, opt=opt.state_dict(), step=step,
                                restarts=restarts, config=cfg, latent_map=latent_map), hw)
                f.flush()
                os.fsync(f.fileno())
            tmp.replace(path)
            latest = run/"latest.json"
            prev = json.loads(latest.read_text())["checkpoint"] if latest.exists() else None
            info = dict(checkpoint=f"checkpoints/{path.name}", sha256=hw.h.hexdigest(), update=step, status=status)
            t = latest.with_suffix(".tmp")
            t.write_text(json.dumps(info, indent=1))
            t.replace(latest)
            if prev and prev != info["checkpoint"]:
                old = run/prev
                if int(old.stem.split("_")[1]) % cfg["keep_every"] != 0:
                    old.unlink(missing_ok=True)
        if world > 1:
            dist.barrier()

    def agree(flag: bool) -> bool:
        if world == 1:
            return flag
        t = torch.tensor([float(flag)], device=dev)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return bool(t.item())

    # Gradient accumulation (data.accum, default 1): one update = `accum` micro-batches of batch_tokens per rank, each
    # loss scaled by 1/accum, gradients all-reduced on the last one only (DDP no_sync before). 4 ranks x 2 x 20,480 is
    # the same per-micro-batch mean objective and update size as 8 ranks x 20,480. accum = 1 is the previous loop.
    accum = int(dc.get("accum", 1))
    while step < cfg["total_updates"]:
        lr = lr_at(o, step, cfg["total_updates"])
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        opt.zero_grad(set_to_none=True)
        nonfinite, n_tok, mterms = False, 0, {}
        for micro in range(accum):
            batch = next(it)
            batch["known"] = context_masks(batch, ctx_rng, cfg["context"]["p_half"], cfg["context"]["p_box"])
            b = to_device(batch, dev)
            sync = world == 1 or micro == accum - 1
            with (contextlib.nullcontext() if sync else ddp.no_sync()):
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    loss, terms = flow_loss(ddp, b, gen)
                if agree(not bool(torch.isfinite(loss))):
                    nonfinite = True
                    break
                (loss / accum if accum > 1 else loss).backward()
            n_tok += len(batch["x0"])
            for k, v in dict(loss=loss, **terms).items():
                mterms[k] = mterms.get(k, 0.0) + float(v) / accum
        if nonfinite:
            bad += 1
            opt.zero_grad(set_to_none=True)
            if rank == 0:
                metrics.write(json.dumps(dict(step=step, nonfinite=True)) + "\n"); metrics.flush()
            if bad > 20:
                raise RuntimeError("more than 20 non-finite losses")
            continue
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), o["grad_clip"])
        if not torch.isfinite(gn):
            opt.zero_grad(set_to_none=True)
            bad += 1
            continue
        opt.step()
        bad = 0
        step += 1
        d = min(o["ema"], (1 + step) / (10 + step))
        with torch.no_grad():
            sd = model.state_dict()
            fl = [k for k in sd if sd[k].dtype == torch.float32]
            torch._foreach_lerp_([ema[k] for k in fl], [sd[k] for k in fl], 1 - d)
            for k in sd:
                if sd[k].dtype != torch.float32:
                    ema[k].copy_(sd[k])
        tokens += n_tok
        for k, v in dict(mterms, grad_norm=float(gn)).items():
            acc[k] = acc.get(k, 0.0) + float(v)
        acc["_n"] = acc.get("_n", 0) + 1
        if step % cfg["log_every"] == 0:
            n = acc.pop("_n")
            vec = torch.tensor([acc[k] / n for k in sorted(acc)] + [tokens], device=dev, dtype=torch.float64)
            if world > 1:
                dist.all_reduce(vec)
                vec[:-1] /= world
            if rank == 0:
                dt = time.time() - t0
                rec = dict(step=step, lr=lr, **{k: round(float(x), 6) for k, x in zip(sorted(acc), vec[:-1])},
                           tokens_per_s=round(float(vec[-1]) / dt), seconds=round(dt, 1),
                           mem_gb=round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 1) if dev.type == "cuda" else 0)
                metrics.write(json.dumps(rec) + "\n"); metrics.flush()
            acc, t0, tokens = {}, time.time(), 0
        if vals and step % cfg["val_every"] == 0:
            validate(model, ema, vals, step, dev, world, rank, metrics)
        if agree(stop.flag):
            save("interrupted")
            return "interrupted"
        if step % cfg["ckpt_every"] == 0 or step == cfg["total_updates"]:
            save("finished" if step == cfg["total_updates"] else "running")
    return "finished"


@torch.no_grad()
def validate(model, ema: dict, vals: list, step: int, dev, world: int, rank: int, metrics):
    """Mean loss terms over the deterministic val scenes, live and EMA weights, fixed generator per scene."""
    live = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.eval()
    out = {}
    for name, weights in (("live", None), ("ema", ema)):
        if weights is not None:
            model.load_state_dict({k: v.to(live[k].dtype) for k, v in weights.items()})
        sums, n = {}, 0
        for i, vb in enumerate(vals):
            g = torch.Generator(device=dev).manual_seed(1000 + i * world + rank)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                loss, terms = flow_loss(model, to_device(vb, dev), g)
            for k, v in dict(loss=loss, **terms).items():
                sums[k] = sums.get(k, 0.0) + float(v)
            n += 1
        keys = sorted(sums)
        vec = torch.tensor([sums[k] for k in keys] + [n], device=dev, dtype=torch.float64)
        if world > 1:
            dist.all_reduce(vec)
        out.update({f"val_{name}_{k}": round(float(v / max(1, vec[-1])), 6) for k, v in zip(keys, vec[:-1])})
    model.load_state_dict(live)
    model.train()
    if rank == 0:
        metrics.write(json.dumps(dict(step=step, **out)) + "\n"); metrics.flush()

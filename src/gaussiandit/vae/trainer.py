"""Training of the Gaussian VAE (one process per GPU, torchrun or srun).

Recipe (configs/vae/gaussiandit_vae.json; the paper's VAE: 350k updates on 4 GPUs, one visit per GPU per update):
  phase A  updates [0, 20k)     Chorus frozen, heads warm up over 1k updates (lr 2e-4)
  phase B  updates [20k, 290k)  Chorus fine-tuned at 0.1 x lr after a 2k-update warmup
  phase C  updates [290k, 350k) every learning rate x 0.1
DenseV3 adds its own schedule on the same update counter: posterior noise ramp (2k-20k), latent masking ramp
(20k-25k), 3D-only structure stage until 100k (render loss ramps in over 2k updates after it), decoding with the
decoder's own predicted structure on 30 % of visits from 105k.

A visit = one unit of one scene (gaussiandit.vae.visit). Units are drawn with fixed per-domain probabilities; within
a domain every unit is visited once before any repeats (VisitSchedule). The visit sequence is a pure function of
(seed, phase, units), so a resumed run sees exactly the visits it would have seen.

Run directory: config.json, metrics.jsonl, latest.json {checkpoint, update, status}, checkpoints/, validation/.
SIGUSR1 / SIGTERM (e.g. Slurm's warning signal before the time limit) -> every rank finishes its update, a
checkpoint is written and the process exits; rerunning the same command resumes from latest.json.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import random
import signal
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, IterableDataset

from gaussiandit.data.store import SourceStore
from gaussiandit.data.units import read_manifest, source_units
from gaussiandit.utils import json_write, torch_write
from gaussiandit.vae.chorus import checkpoint_blocks
from gaussiandit.vae.config import VAEConfig
from gaussiandit.vae.evaluate import Metrics, aggregate, evaluate_source
from gaussiandit.vae.loss import to_device, visit_loss
from gaussiandit.vae.model import DenseVAE
from gaussiandit.vae.visit import build_visit

CHECKPOINT_KIND = "gaussiandit.vae.train.v1"


# ------------------------------------------------------------------------------------------------ visit order
def _rng(*keys) -> np.random.Generator:
    digest = hashlib.sha256(json.dumps(keys, sort_keys=True).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


class VisitSchedule:
    """Deterministic domain-balanced unit cycles: domains are drawn i.i.d. with the configured probabilities; within a
    domain every unit is visited once per (shuffled) cycle before any unit repeats."""

    def __init__(self, units: list[tuple[int, int]], unit_domains: list[str], probabilities: dict[str, float],
                 seed: int, phase: str):
        domains = sorted(set(unit_domains))
        missing = [d for d in domains if probabilities.get(d, 0) <= 0]
        if missing:
            raise ValueError(f"Every domain with training units needs a nonzero probability: {missing}")
        extra = set(probabilities) - set(domains)
        if extra:
            raise ValueError(f"Probabilities for domains without units: {extra}")
        p = np.array([probabilities[d] for d in domains], np.float64)
        self.domains, self.p = domains, p / p.sum()
        self.units = np.asarray(units, np.int64)
        self.members = [np.flatnonzero(np.asarray(unit_domains) == d) for d in domains]
        self.seed, self.phase = int(seed), str(phase)
        self._picks = np.zeros(0, np.int64)
        self._unit = np.zeros(0, np.int64)

    def _extend(self, count: int) -> None:
        chunk = 1 << 16
        while len(self._picks) < count:
            c = len(self._picks) // chunk
            picks = _rng(self.seed, self.phase, "domains", c).choice(len(self.domains), chunk, p=self.p)
            self._picks = np.concatenate([self._picks, picks])
        n = len(self._picks)
        unit = np.empty(n, np.int64)
        for d, members in enumerate(self.members):
            where = np.flatnonzero(self._picks == d)
            if not len(where):
                continue
            pos = np.arange(len(where))
            epoch, within = pos // len(members), pos % len(members)
            out = np.empty(len(where), np.int64)
            for e in np.unique(epoch):
                perm = _rng(self.seed, self.phase, "cycle", self.domains[d], int(e)).permutation(len(members))
                sel = epoch == e
                out[sel] = members[perm[within[sel]]]
            unit[where] = out
        self._unit = unit

    def visit(self, index: int) -> tuple[int, int, int]:
        """(source index, unit index, per-visit seed) of global visit `index`."""
        if index >= len(self._unit):
            self._extend(index + 1)
        u = int(self._unit[index])
        seed = int.from_bytes(hashlib.sha256(f"{self.seed}:{self.phase}:{index}".encode()).digest()[:8], "little")
        return int(self.units[u, 0]), int(self.units[u, 1]), seed


def phase_of(cfg: VAEConfig, update: int) -> tuple[str, int]:
    """(phase name, first update of the phase)."""
    s = cfg.schedule
    if update < s.backbone_frozen:
        return "A", 0
    if update < s.decay_at:
        return "B", s.backbone_frozen
    return "C", s.decay_at


class VisitStream(IterableDataset):
    """The visits of one rank for updates [start, end): visit index (update - phase start) * world + rank."""

    def __init__(self, rows: list[dict], units: list, unit_domains: list[str], cfg: VAEConfig, rank: int, world: int,
                 start: int, end: int):
        self.rows, self.units, self.unit_domains, self.cfg = rows, units, unit_domains, cfg
        self.rank, self.world, self.start, self.end = rank, world, start, end

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        schedules, stores = {}, {}
        for n, u in enumerate(range(self.start, self.end)):
            if n % nw != wid:
                continue
            phase, phase_start = phase_of(self.cfg, u)
            if phase not in schedules:
                schedules[phase] = VisitSchedule([(s, i) for i, (s, _) in enumerate(self.units)], self.unit_domains,
                                                 self.cfg.data["domain_probabilities"], self.cfg.seed, phase)
            v = (u - phase_start) * self.world + self.rank
            source, unit_index, seed = schedules[phase].visit(v)
            row = self.rows[source]
            if row["store"] not in stores:
                if len(stores) > 64:
                    stores.clear()
                stores[row["store"]] = SourceStore(row["store"])
            try:
                batch = build_visit(stores[row["store"]], self.units[unit_index][1], np.random.default_rng(seed),
                                    self.cfg.visit, self.cfg.dense)
                err = None
            except Exception as e:  # surfaced to the trainer, which fails loudly
                batch, err = None, f"{type(e).__name__}: {e}"
            yield dict(update=u, visit=v, source=source, unit=unit_index, batch=batch, error=err)


# ------------------------------------------------------------------------------------------------ trainer
def _rng_state():
    return dict(torch=torch.get_rng_state(), numpy=np.random.get_state(), python=random.getstate(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def _restore_rng(s):
    torch.set_rng_state(s["torch"])
    np.random.set_state(s["numpy"])
    random.setstate(s["python"])
    if s["cuda"]:
        torch.cuda.set_rng_state_all(s["cuda"])


class Trainer:
    def __init__(self, cfg: VAEConfig, out: str | Path, *, resume: str | None = None, workers: int = 6):
        self.cfg, self.out, self.workers = cfg, Path(out), workers
        self.rank, self.world = int(os.getenv("RANK", "0")), int(os.getenv("WORLD_SIZE", "1"))
        self.local = int(os.getenv("LOCAL_RANK", "0"))
        if self.world != cfg.world_size:
            raise ValueError(f"{self.world} processes but the configuration's world_size is {cfg.world_size}: one visit "
                             "per GPU per update, so the GPU count is part of the recipe")
        # srun --gpus-per-task=1 exposes one device per task; torchrun exposes all.
        self.device = torch.device(f"cuda:{self.local if torch.cuda.device_count() > self.local else 0}")
        torch.cuda.set_device(self.device)
        if self.world > 1 and not dist.is_initialized():
            # full validation splits scenes round-robin, so ranks can reach its collectives far apart in time
            dist.init_process_group("nccl", device_id=self.device, timeout=datetime.timedelta(hours=3))
        data = cfg.data
        self.rows = read_manifest(data["train_manifest"])
        self.val_rows = read_manifest(data["val_manifest"]) if data.get("val_manifest") else []
        self.units = [(si, u) for si, r in enumerate(self.rows) for u in r["units"]]
        self.unit_domains = [self.rows[si]["domain"] for si, _ in self.units]
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        random.seed(cfg.seed)
        latest = self.out/"latest.json"
        if resume is None and latest.exists():
            resume = str(self.out/json.loads(latest.read_text())["checkpoint"])
        self.model = DenseVAE(cfg.chorus, cfg.dense, cfg.lattice.root_size, initialize=resume is None).to(self.device)
        self.ema = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        self.update = 0
        self.optimizer, self.backbone_on = None, False
        self._build_optimizer()
        torch.manual_seed(cfg.seed + self.rank)
        if resume:
            self._load(resume)
        elif self.rank == 0:
            self.out.mkdir(parents=True, exist_ok=True)
            json_write(self.out/"config.json", cfg.as_dict())
        self.stop = False
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
            signal.signal(sig, self._request_stop)
        self.metrics = Metrics(self.device) if self.val_rows else None
        self.panel = self._panel()

    def _request_stop(self, *_):
        self.stop = True

    def _barrier(self):
        if self.world > 1:
            dist.barrier()

    def _panel(self) -> list[int]:
        by = {}
        for i, r in enumerate(self.val_rows):
            by.setdefault(r["domain"], []).append(i)
        out, n = [], self.cfg.validation.panel_sources_per_domain
        for d in sorted(by):
            ids = sorted(by[d], key=lambda i: self.val_rows[i]["source_id"])
            out += ids[::max(1, len(ids) // n)][:n]
        return out

    # ---------------------------------------------------------------- optimizer
    def _build_optimizer(self):
        """Heads always; the Chorus backbone joins (with fresh moments, head moments retained) when phase A ends."""
        trainable = self.update >= self.cfg.schedule.backbone_frozen
        heads = [p for n, p in self.model.named_parameters() if not n.startswith("backbone.")]
        groups = [dict(params=heads, name="heads")]
        self.model.backbone.requires_grad_(trainable)
        if trainable:
            checkpoint_blocks(self.model.backbone)      # memory only: identical outputs and gradients
            groups.append(dict(params=list(self.model.backbone.parameters()), name="backbone"))
        o = self.cfg.optim
        old = self.optimizer
        self.optimizer = torch.optim.AdamW(groups, lr=o.lr, betas=o.betas, weight_decay=o.weight_decay)
        if old is not None:
            self.optimizer.state.update({p: old.state[p] for p in heads if p in old.state})
        self.backbone_on = trainable

    def _set_lr(self, u: int):
        s, o = self.cfg.schedule, self.cfg.optim
        for g in self.optimizer.param_groups:
            backbone = g["name"] == "backbone"
            g["lr"] = s.lr(u, o.lr * (o.backbone_lr_scale if backbone else 1.0), backbone)

    # ---------------------------------------------------------------- checkpoints
    def save(self, name: str | None = None, status: str = "running"):
        rngs = [None] * self.world
        if self.world > 1:
            dist.all_gather_object(rngs, _rng_state())
        else:
            rngs = [_rng_state()]
        if self.rank == 0:
            name = name or f"step_{self.update:07d}.pt"
            path = self.out/"checkpoints"/name
            torch_write(path, dict(kind=CHECKPOINT_KIND, config=self.cfg.as_dict(), update=self.update,
                                   world_size=self.world, model=self.model.state_dict(), ema=self.ema,
                                   optimizer=self.optimizer.state_dict(),
                                   optimizer_groups=[g["name"] for g in self.optimizer.param_groups], rng_by_rank=rngs))
            json_write(self.out/"latest.json", dict(checkpoint=str(path.relative_to(self.out)), update=self.update,
                                                    status=status))
            rolling = sorted((self.out/"checkpoints").glob("step_*.pt"))
            for f in rolling[:-3]:                       # keep the last 3 rolling checkpoints
                f.unlink()
        self._barrier()

    def _load(self, path: str):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck.get("kind") != CHECKPOINT_KIND:
            raise ValueError(f"{path} is not a training checkpoint of this trainer")
        strip = lambda c: {k: v for k, v in c.items() if k != "data"} | dict(
            probabilities=c["data"].get("domain_probabilities"))        # manifest paths may move between machines
        if strip(ck["config"]) != strip(self.cfg.as_dict()):
            raise ValueError("The configuration differs from the checkpoint's: a changed configuration is a new run")
        if ck["world_size"] != self.world:
            raise ValueError("The world size differs from the checkpoint's")
        self.update = int(ck["update"])
        self._build_optimizer()
        self.model.load_state_dict(ck["model"], strict=True)
        self.ema = {k: v.to(self.device) for k, v in ck["ema"].items()}
        if [g["name"] for g in self.optimizer.param_groups] != ck["optimizer_groups"]:
            raise ValueError("Optimizer groups differ from the checkpoint")
        self.optimizer.load_state_dict(ck["optimizer"])
        _restore_rng(ck["rng_by_rank"][self.rank])
        if self.rank == 0:
            print(json.dumps(dict(event="resumed", checkpoint=str(path), update=self.update)), flush=True)

    # ---------------------------------------------------------------- validation
    def validate(self, indices: list[int], kind: str):
        """EMA weights, every rank a share of the scenes; RNG state restored so training is unaffected."""
        self.optimizer.zero_grad(set_to_none=True)          # the next update resets them anyway; frees memory
        torch.cuda.empty_cache()
        saved = _rng_state()
        live = {k: v.detach().to("cpu", copy=True) for k, v in self.model.state_dict().items()}
        self.model.load_state_dict(self.ema, strict=True)
        self.model.eval()
        local = []
        for i in indices[self.rank::self.world]:
            row = self.val_rows[i]
            try:
                local.append(evaluate_source(self.model, self.cfg, row, source_units(row), self.metrics, self.device,
                                             self.out/"val_view_cache",
                                             region_views=self.cfg.validation.region_views_per_source, scene=True))
            except Exception as e:  # noqa: BLE001 - recorded per scene
                local.append(dict(source_id=row["source_id"], domain=row["domain"], error=f"{type(e).__name__}: {e}"))
            torch.cuda.empty_cache()
        self.model.load_state_dict(live, strict=True)
        self.model.train()
        _restore_rng(saved)
        parts = [None] * self.world
        if self.world > 1:
            dist.all_gather_object(parts, local)
        else:
            parts = [local]
        if self.rank == 0:
            results = [r for p in parts for r in p]
            agg = aggregate(results)
            json_write(self.out/"validation"/f"{kind}_{self.update:07d}.json", dict(update=self.update, **agg,
                                                                                     scenes=results))
            m = agg["macro"]
            print(json.dumps(dict(event=f"validation_{kind}", update=self.update,
                                  **{k: round(m[k], 4) for k in ("region_psnr", "region_lpips", "scene_psnr",
                                                                 "scene_lpips", "occ8_iou") if k in m})), flush=True)

    # ---------------------------------------------------------------- loop
    def run(self) -> str:
        cfg, total = self.cfg, self.cfg.schedule.total_updates
        if self.update >= total:
            return "finished"
        stream = VisitStream(self.rows, self.units, self.unit_domains, cfg, self.rank, self.world, self.update, total)
        loader = DataLoader(stream, batch_size=None, num_workers=self.workers, prefetch_factor=2 if self.workers else None,
                            collate_fn=lambda x: x)
        acc, t_log, bad_loss, bad_grad = {}, time.time(), 0, 0
        for item in loader:
            u = item["update"]
            if item["error"]:
                raise RuntimeError(f"Visit {item['visit']} (unit {item['unit']}) failed: {item['error']}")
            if u >= cfg.schedule.backbone_frozen and not self.backbone_on:
                self.save(f"phase_A_end_{u:07d}.pt")
                self._build_optimizer()
            if u == cfg.schedule.decay_at:
                self.save(f"phase_B_end_{u:07d}.pt")
            self._set_lr(u)
            self.optimizer.zero_grad(set_to_none=True)
            self.model.train()
            b = to_device(item["batch"], self.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, terms, _ = visit_loss(self.model, b, frozen=not self.backbone_on, weights=cfg.render_loss, update=u)
            if torch.isfinite(loss):
                loss.backward()
                bad_loss = 0
                for k, v in terms.items():
                    acc[k] = acc.get(k, 0.0) + float(v.detach())
            else:                                  # this visit contributes no gradient (zeros in the all-reduce)
                bad_loss += 1
                print(json.dumps(dict(event="nonfinite_loss", update=u, rank=self.rank, source=item["source"])), flush=True)
                if bad_loss >= 10:
                    raise RuntimeError("10 consecutive non-finite losses")
            del b
            if self.world > 1:
                self._allreduce_grads()
            params = [p for p in self.model.parameters() if p.requires_grad]
            norm = torch.nn.utils.clip_grad_norm_(params, cfg.optim.grad_clip, error_if_nonfinite=False)
            if torch.isfinite(norm):
                self.optimizer.step()
                with torch.no_grad():
                    for key, val in self.model.state_dict().items():
                        if val.is_floating_point():
                            self.ema[key].lerp_(val, 1 - cfg.optim.ema)
                        else:
                            self.ema[key].copy_(val)
                bad_grad = 0
            else:                                  # skip the update (weights, EMA and moments unchanged)
                bad_grad += 1
                self.optimizer.zero_grad(set_to_none=True)
                if bad_grad >= 5:
                    raise RuntimeError("5 consecutive non-finite gradients")
            self.update = u + 1
            acc["_n"] = acc.get("_n", 0) + 1
            if self.update % 20 == 0:
                self._log(acc, norm, t_log)
                acc, t_log = {}, time.time()
            flag = torch.tensor(int(self.stop), device=self.device)
            if self.world > 1:
                dist.all_reduce(flag)
            if flag.item():
                self.save(status="interrupted")
                return "interrupted"
            v = cfg.validation
            if self.val_rows and (self.update % v.every == 0 or self.update == total):
                self.validate(list(range(len(self.val_rows))), "full")
                self.save(f"full_{self.update:07d}.pt")
            elif self.val_rows and self.update % v.panel_every == 0:
                self.validate(self.panel, "panel")
            if self.update % 2000 == 0 or self.update == total:
                self.save(status="finished" if self.update == total else "running")
        return "finished"

    def _allreduce_grads(self):
        """Mean gradient over ranks as one flat all-reduce (parameters a visit did not reach get zeros)."""
        for p in self.model.parameters():
            if p.requires_grad and p.grad is None:
                p.grad = torch.zeros_like(p)
        grads = [p.grad for p in self.model.parameters() if p.requires_grad]
        flat = torch.cat([g.flatten() for g in grads])
        dist.all_reduce(flat)
        flat /= self.world
        i = 0
        for g in grads:
            n = g.numel()
            g.copy_(flat[i:i + n].view_as(g))
            i += n

    def _log(self, acc: dict, norm, t_log: float):
        n = acc.pop("_n")
        keys = sorted(acc)
        vals = torch.tensor([acc[k] / n for k in keys], device=self.device, dtype=torch.float64)
        if self.world > 1:
            dist.all_reduce(vals)
            vals /= self.world
        if self.rank == 0:
            groups = {g["name"]: g["lr"] for g in self.optimizer.param_groups}
            rec = dict(update=self.update, phase=phase_of(self.cfg, self.update - 1)[0],
                       **{k: round(float(v), 6) for k, v in zip(keys, vals.tolist())},
                       lr_heads=groups["heads"], lr_backbone=groups.get("backbone", 0.0), grad_norm=float(norm),
                       seconds_per_update=round((time.time() - t_log) / n, 3),
                       peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1))
            with (self.out/"metrics.jsonl").open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)

#!/usr/bin/env python3
"""Generation evaluation (paper Tables 2 and 3 protocol): 64 test crops, ground-truth reference.

The 64 templates (assets/generation_eval/templates_test64.json) are deterministic crops (<= 4,096 blocks of 64 cm, full
height) of test scenes evenly spaced over the packed test split; the "half" variant knows the tokens on one side of a
vertical plane (outpainting / completion).

  reference  ground-truth Gaussians cropped to each template box, rendered at eye-height views chosen on their own
             Gaussians (the released camera files in assets/generation_eval/ref_views are reused) -> <out>/feats.npz
  generate   GaussianDiT samples for every template (--context none | half; EMA weights, 50 Euler steps, seed = template
             index) decoded by the VAE -> <out>/scenes/<source_id>.npz, rendered at views chosen on each generated scene
             -> <out>/feats.npz (one process per GPU with torchrun; rank 0 merges)
  score      FID / KID / Inception Score of generated vs reference views, COV / MMD of Gaussian-centre clouds (Table 2)
  paired     completion vs ground truth at the reference's own cameras (Table 3): PSNR / SSIM / LPIPS, FID / KID of
             the paired views, Chamfer distance (whole crop and the generated side only)

    python scripts/eval_generation.py reference --store data/store --out eval/gen_ref
    torchrun --nproc_per_node 8 scripts/eval_generation.py generate --model GaussianDiT/GaussianDiT-B \\
        --packed data/latents/packed/test --context none --out eval/gen_none
    python scripts/eval_generation.py score --gen eval/gen_none --ref eval/gen_ref --out eval/gen_none.json
    torchrun --nproc_per_node 8 scripts/eval_generation.py generate ... --context half --out eval/gen_half
    python scripts/eval_generation.py paired --scenes eval/gen_half/scenes --ref eval/gen_ref --store data/store \\
        --out eval/gen_half_paired.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from gaussiandit.evaluation import (GAUSSIAN_KEYS, InceptionFeats, chamfer, chamfer_matrix, cloud, cov_mmd, crop,
                                    image_scores, inception_score, load_gt, to_torch)

ASSETS = Path(__file__).resolve().parents[1]/"assets"/"generation_eval"
W, H = 384, 288


class _Named:
    def __init__(self, name):
        self.meta = dict(source_id=name)


def views_and_images(g: dict, name: str, cache: Path, n_views: int, dev):
    """(images [V,H,W,3], viewmats, Ks) at eye-height views chosen on the scene's own Gaussians, or None."""
    from gaussiandit.vae.evaluate import _k, scene_views
    from gaussiandit.vae.render import render
    if len(g["means"]) < 100:
        return None
    sv = scene_views(_Named(name), g, W, H, n_views, cache, dev)
    if not sv["viewmats"]:
        return None
    vm = torch.as_tensor(np.array(sv["viewmats"]), device=dev, dtype=torch.float32)
    ks = torch.as_tensor(np.stack([_k(W, H, f) for f in sv["fov"]]), device=dev)
    return render(g, vm, ks, W, H)[0].clamp(0, 1), vm, ks


def featurise(items, out: Path, dev, inc: InceptionFeats, views: int = 8, points: int = 2048) -> dict:
    """items: (template, view-cache name, Gaussians as numpy dict or None). Returns f (Inception features of every
    view), c (Gaussian-centre clouds), rows."""
    imgs, clouds, rows = [], [], []
    t0 = time.time()
    for t, name, g in items:
        row = dict(i=t["i"], source_id=t["source_id"], domain=t["domain"], gaussians=0, views=0)
        if g is not None and len(g["means"]):
            gt = to_torch(g, dev)
            row["gaussians"] = int(len(g["means"]))
            v = views_and_images(gt, name, out/"views", views, dev)
            if v is not None:
                imgs.append(v[0].cpu())
                row["views"] = int(len(v[0]))
            clouds.append(cloud(gt["means"], points, np.random.default_rng(int(t["i"]))).cpu().numpy())
        rows.append(row)
        print(json.dumps(dict(**row, seconds=round(time.time() - t0))), flush=True)
        torch.cuda.empty_cache()
    f = inc(torch.cat(imgs)) if imgs else np.zeros((0, 2048), np.float32)
    return dict(f=f, c=np.stack(clouds) if clouds else np.zeros((0, points, 3), np.float32), rows=rows)


def save_feats(path: Path, d: dict):
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, f=d["f"], c=d["c"], rows=np.array(json.dumps(d["rows"])))
    tmp.replace(path)


def load_feats(path: Path) -> dict:
    z = np.load(path/"feats.npz" if path.is_dir() else path)
    return dict(f=z["f"], c=z["c"], rows=json.loads(str(z["rows"])))


def templates(path: str | None) -> list:
    return json.loads(Path(path or ASSETS/"templates_test64.json").read_text())["templates"]


# ------------------------------------------------------------------------------------------------ commands
def cmd_reference(a):
    dev = torch.device("cuda")
    out = Path(a.out)
    (out/"views").mkdir(parents=True, exist_ok=True)
    if (ASSETS/"ref_views").is_dir():                  # the released cameras (identical to what scene_views picks)
        for f in (ASSETS/"ref_views").glob("gt_*.json"):
            if not (out/"views"/f.name).exists():
                shutil.copy(f, out/"views"/f.name)
    T = templates(a.templates)
    items = ((t, f"gt_{t['i']}", crop(load_gt(a.store, t["source_id"]), t["box_lo"], t["box_hi"])) for t in T)
    save_feats(out/"feats.npz", featurise(items, out, dev, InceptionFeats(dev)))


def cmd_generate(a):
    from gaussiandit.dit.sampling import decode_tokens, generate, load_dit
    from gaussiandit.dit.tokens import PackedScenes, SampleConfig, collate, sample_scene
    from gaussiandit.dit.trainer import context_masks
    from gaussiandit.vae.codec import load_vae
    rank, world = int(os.getenv("RANK", 0)), int(os.getenv("WORLD_SIZE", 1))
    dev = torch.device(f"cuda:{int(os.getenv('LOCAL_RANK', 0))}")
    torch.cuda.set_device(dev)
    out = Path(a.out)
    (out/"scenes").mkdir(parents=True, exist_ok=True)
    vae, _, _ = load_vae(a.vae or a.model, dev)
    store = PackedScenes(a.packed)
    model, cfg, lmap, step = load_dit(a.dit or a.model, dev)
    lmap = lmap or store.map
    T = templates(a.templates)
    for t in T[rank::world]:
        i, sid = int(t["i"]), t["source_id"]
        f = out/"scenes"/f"{sid}.npz"
        if f.exists():
            continue
        rng = np.random.default_rng([777, i])                 # the template's deterministic crop (and half plane)
        s = sample_scene(store, i, rng, SampleConfig(max_tokens=a.max_tokens, random_phase=False))
        batch = collate([s])
        meta = batch["meta"][0]
        if meta["source_id"] != sid:
            raise SystemExit(f"template {i} is {sid} but the packed split has {meta['source_id']} there")
        if a.context == "half":
            batch["known"] = context_masks(batch, rng, 1.0, 0.0)
        x = generate(model, batch, steps=a.steps, seed=i + a.seed_offset, device=dev)
        try:
            g = decode_tokens(vae, x, meta, lmap, dev)
            oom = False
        except torch.cuda.OutOfMemoryError:                   # a generated root denser than any real one: empty scene
            torch.cuda.empty_cache()
            g, oom = {k: torch.zeros(0, *s_) for k, s_ in dict(means=(3,), scales=(3,), quats=(4,), opacities=(),
                                                                 colors=(3,)).items()}, True
        arr = {k: g[k].float().cpu().numpy() for k in GAUSSIAN_KEYS}
        arr["opacities"] = arr["opacities"].reshape(-1)
        np.savez(f.with_suffix(".tmp.npz"), **arr, tokens=x.astype(np.float16), known=batch["known"].numpy(),
                 info=np.array(json.dumps(dict(i=i, seed=i + a.seed_offset, step=step, steps=a.steps, context=a.context,
                                               decode_oom=oom))))
        f.with_suffix(".tmp.npz").replace(f)
        print(json.dumps(dict(rank=rank, i=i, source_id=sid, gaussians=len(arr["means"]), decode_oom=oom)), flush=True)
        del g
        torch.cuda.empty_cache()
    (out/f"done_{rank}").touch()
    if rank != 0:
        return
    while not all((out/f"done_{r}").exists() for r in range(world)):
        time.sleep(10)

    def items():
        for t in T:
            with np.load(out/"scenes"/f"{t['source_id']}.npz") as z:
                yield t, f"gen_{t['i']}", {k: z[k].astype(np.float32) for k in GAUSSIAN_KEYS}
    save_feats(out/"feats.npz", featurise(items(), out, dev, InceptionFeats(dev)))


def cmd_score(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g, r = load_feats(Path(a.gen)), load_feats(Path(a.ref))
    res = dict(gen=a.gen, ref=a.ref, image=image_scores(g["f"], r["f"]))
    fc = _fc()
    res["image"]["is"], res["image"]["is_std"] = inception_score(g["f"], fc)
    res["image"]["is_ref"], _ = inception_score(r["f"], fc)
    tg = [torch.as_tensor(c, device=dev) for c in g["c"]]
    tr = [torch.as_tensor(c, device=dev) for c in r["c"]]
    half = len(tr) // 2
    res["points"] = dict(n_gen=len(tg), n_ref=len(tr))
    for name, sq in (("squared", True), ("linear", False)):          # the paper reports the squared Chamfer variant
        res["points"][name] = dict(gen_vs_ref=cov_mmd(chamfer_matrix(tg, tr, sq)),
                                   floor_refA_vs_refB=cov_mmd(chamfer_matrix(tr[:half], tr[half:], sq)) if half > 1 else {})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    i, p = res["image"], res["points"]["squared"]["gen_vs_ref"]
    print(f"FID {i.get('fid', float('nan')):.1f}  KID x1e3 {1e3 * i.get('kid', float('nan')):.1f}  IS {i['is']:.2f}  "
          f"COV-CD {100 * p['cov']:.1f} %  MMD-CD x1e3 {1e3 * p['mmd']:.0f}  (views {i['n_gen']} / {i['n_ref']})", flush=True)


def _fc():
    from torchvision.models import Inception_V3_Weights, inception_v3
    net = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, aux_logits=True)
    return net.fc.weight.detach().double(), net.fc.bias.detach().double()


def unknown_side(g: dict, t: dict) -> dict:
    """The generated side of the template's half plane (known: sign * (x_axis - corner) < thr)."""
    h = t["half"]
    x = h["sign"] * (g["means"][:, h["axis"]] - h["corner"])
    return {k: g[k][x >= h["thr"]] for k in GAUSSIAN_KEYS}


def cmd_paired(a):
    from gaussiandit.vae.evaluate import Metrics, _k
    from gaussiandit.vae.render import render
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda")
    metrics, inc = Metrics(dev), InceptionFeats(dev)
    rows, fg, fr, missing = [], [], [], []
    for t in templates(a.templates):
        i, sid = int(t["i"]), t["source_id"]
        f = Path(a.scenes)/f"{sid}.npz"
        if not f.exists():
            missing.append(sid)
            continue
        v = json.loads((Path(a.ref)/"views"/f"gt_{i}.json").read_text())
        if not v["viewmats"]:
            rows.append(dict(i=i, source_id=sid, domain=t["domain"], error="reference has no views"))
            continue
        views = torch.as_tensor(np.array(v["viewmats"]), device=dev, dtype=torch.float32)
        ks = torch.as_tensor(np.stack([_k(v["width"], v["height"], fov) for fov in v["fov"]]), device=dev)
        tgt = crop(load_gt(a.store, sid), t["box_lo"], t["box_hi"])
        with np.load(f) as z:
            pred = crop({k: z[k].astype(np.float32).reshape(-1, *z[k].shape[1:]) for k in GAUSSIAN_KEYS},
                        t["box_lo"], t["box_hi"])
        pred["opacities"] = pred["opacities"].reshape(-1)
        with torch.no_grad():
            tr = render(to_torch(tgt, dev), views, ks, v["width"], v["height"])
            if len(pred["means"]):
                pr = render(to_torch(pred, dev), views, ks, v["width"], v["height"])
            else:                                              # nothing generated in the box: empty renders
                pr = (torch.zeros_like(tr[0]), torch.zeros_like(tr[1]), torch.zeros_like(tr[2]))
            m = metrics(pr[0], pr[1], pr[2], tr[0], tr[1], tr[2], masked=False)
            fg.append(inc(pr[0].clamp(0, 1)))
            fr.append(inc(tr[0].clamp(0, 1)))
        uk_p, uk_t = unknown_side(pred, t), unknown_side(tgt, t)
        rows.append(dict(i=i, source_id=sid, domain=t["domain"], views=len(v["viewmats"]),
                         **{k: float(torch.nanmean(m[k])) for k in ("psnr", "ssim", "lpips")},
                         cd=chamfer(pred["means"], pred["opacities"], tgt["means"], tgt["opacities"], sid),
                         cd_unknown=chamfer(uk_p["means"], uk_p["opacities"], uk_t["means"], uk_t["opacities"], sid)
                         if len(uk_t["means"]) else float("nan")))
        print(json.dumps(rows[-1]), flush=True)
        torch.cuda.empty_cache()
    ok = [r for r in rows if "error" not in r]
    mean = lambda k: float(np.nanmean([r[k] for r in ok])) if ok else float("nan")
    fg = np.concatenate(fg) if fg else np.zeros((0, 2048), np.float32)
    fr = np.concatenate(fr) if fr else np.zeros((0, 2048), np.float32)
    res = dict(scenes=str(a.scenes), scored=len(ok), missing=missing, image=image_scores(fg, fr),
               psnr=mean("psnr"), ssim=mean("ssim"), lpips=mean("lpips"), cd=mean("cd"), cd_unknown=mean("cd_unknown"),
               cd_failed=[r["source_id"] for r in ok if not np.isfinite(r["cd"])], rows=rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    i = res["image"]
    print(f"paired: FID {i.get('fid', float('nan')):.1f}  KID x1e3 {1e3 * i.get('kid', float('nan')):.1f}  "
          f"PSNR {res['psnr']:.2f}  SSIM {res['ssim']:.3f}  LPIPS {res['lpips']:.3f}  CD x1e3 {1e3 * res['cd']:.2f}  "
          f"({len(ok)} scenes, {len(missing)} missing)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("reference")
    s.add_argument("--store", required=True)
    s.add_argument("--templates", default=None)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_reference)
    s = sp.add_parser("generate")
    s.add_argument("--model", default="GaussianDiT/GaussianDiT-B", help="Hub repo id or local model directory")
    s.add_argument("--dit", default=None, help="override: DiT model directory / repo or training checkpoint")
    s.add_argument("--vae", default=None, help="override: VAE model directory / repo or training checkpoint")
    s.add_argument("--packed", required=True, help="packed test split (the templates index into it)")
    s.add_argument("--templates", default=None)
    s.add_argument("--context", default="none", choices=("none", "half"))
    s.add_argument("--steps", type=int, default=50)
    s.add_argument("--seed-offset", type=int, default=0, help="sampling seed = template index + offset (0 = paper)")
    s.add_argument("--max-tokens", type=int, default=4096)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_generate)
    s = sp.add_parser("score")
    s.add_argument("--gen", required=True)
    s.add_argument("--ref", required=True)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_score)
    s = sp.add_parser("paired")
    s.add_argument("--scenes", required=True)
    s.add_argument("--ref", required=True, help="reference directory (its views/ hold the cameras)")
    s.add_argument("--store", required=True)
    s.add_argument("--templates", default=None)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_paired)
    a = ap.parse_args()
    a.fn(a)

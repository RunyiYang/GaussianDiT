#!/usr/bin/env python3
"""Reconstruction evaluation of the VAE (paper Table 1 protocol).

  reconstruct  encode + decode every scene of a manifest -> <out>/<source_id>.npz (evaluation frame: means, scales,
               quats, opacities, colors). One process per GPU (torchrun) or --shard / --num-shards; resumable.
  score        render prediction and ground truth at the scene's cached views (assets/view_cache/<split>) -> PSNR /
               SSIM / LPIPS / depth error per view, mean per scene, plus the Chamfer distance of the Gaussian centres
               -> <out>/scores_<split>_<shard>.jsonl
  aggregate    mean over scenes, overall and per domain -> <out>/aggregate_<split>.json

    torchrun --nproc_per_node 8 scripts/eval_vae.py reconstruct --vae GaussianDiT/GaussianDiT-B \\
        --manifest data/manifests/test.jsonl --out eval/vae_test
    python scripts/eval_vae.py score --pred eval/vae_test --store data/store --split test --out eval/vae_test_scores
    python scripts/eval_vae.py aggregate --split test --out eval/vae_test_scores
"""
from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path

import numpy as np
import torch

from gaussiandit.evaluation import GAUSSIAN_KEYS, chamfer, to_torch

ASSETS = Path(__file__).resolve().parents[1]/"assets"
METRICS = ("psnr", "ssim", "lpips", "depth", "cd")


def cmd_reconstruct(a):
    from gaussiandit.data.units import read_manifest
    from gaussiandit.vae.codec import load_vae, reconstruct_source
    rank, world = int(os.getenv("RANK", a.shard)), int(os.getenv("WORLD_SIZE", a.num_shards))
    dev = torch.device(f"cuda:{int(os.getenv('LOCAL_RANK', 0))}")
    torch.cuda.set_device(dev)
    model, cfg, _ = load_vae(a.vae, dev)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for row in sorted(read_manifest(a.manifest), key=lambda r: r["source_id"])[rank::world]:
        f = out/f"{row['source_id']}.npz"
        if f.exists():
            continue
        try:
            g = reconstruct_source(model, cfg, row, dev)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"{row['source_id']}: FAILED out of memory (set GAUSSIANDIT_MEM_GIB lower)", flush=True)
            continue
        tmp = out/f"{row['source_id']}.tmp.npz"
        np.savez(tmp, **{k: g[k].numpy().astype(np.float32) for k in GAUSSIAN_KEYS})
        os.replace(tmp, f)
        print(f"{row['source_id']}: {len(g['means'])} Gaussians", flush=True)
        torch.cuda.empty_cache()


def load_target(store: str, sid: str) -> dict:
    """Every Gaussian of the scene in the evaluation frame (means.npy + meta.json translation), activated."""
    d = Path(store)/sid
    g = d/"gaussians"
    means = np.load(g/"means.npy").astype(np.float64)
    means += np.asarray(json.loads((d/"meta.json").read_text())["translation"], np.float64)
    quats = np.load(g/"quats.npy").astype(np.float32)
    quats /= np.linalg.norm(quats, axis=1, keepdims=True) + 1e-8
    return dict(means=means.astype(np.float32), scales=np.exp(np.load(g/"log_scales.npy").astype(np.float32)),
                quats=quats, opacities=np.load(g/"opacities.npy").astype(np.float32),
                colors=np.load(g/"colors.npy").astype(np.float32))


def render(g: dict, views: torch.Tensor, ks: torch.Tensor, w: int, h: int):
    from gsplat import rasterization
    o, a, _ = rasterization(means=g["means"], quats=g["quats"], scales=g["scales"], opacities=g["opacities"],
                            colors=g["colors"], viewmats=views, Ks=ks, width=w, height=h, packed=True,
                            near_plane=0.01, far_plane=1000.0, eps2d=0.3, render_mode="RGB+ED")
    return o[..., :3], o[..., 3], a[..., 0]


def cmd_score(a):
    from gaussiandit.vae.evaluate import Metrics, _k
    # SSIM's E[x^2] - mu^2 loses precision in TF32 convolutions (differences of ~0.007 between GPU types)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda")
    metrics = Metrics(dev)
    splits = Path(a.splits)
    domains = {l.split("\t")[0]: l.split("\t")[2] for l in (splits/"sources.tsv").read_text().splitlines()[1:]}
    views_dir = Path(a.views or ASSETS/"view_cache"/a.split)
    rows = []
    for sid in (splits/f"{a.split}.txt").read_text().split()[a.shard::a.num_shards]:
        f = Path(a.pred)/f"{sid}.npz"
        if not f.exists():
            rows.append(dict(source_id=sid, domain=domains[sid], error="missing reconstruction"))
            continue
        try:
            v = json.loads((views_dir/f"{sid}.json").read_text())
            views = torch.as_tensor(np.array(v["viewmats"]), device=dev, dtype=torch.float32)
            ks = torch.as_tensor(np.stack([_k(v["width"], v["height"], fov) for fov in v["fov"]]), device=dev)
            src = load_target(a.store, sid)
            p = np.load(f)
            pred = {k: torch.as_tensor(p[k], device=dev, dtype=torch.float32).reshape(-1, *p[k].shape[1:])
                    for k in GAUSSIAN_KEYS}
            with torch.no_grad():
                tr = render(to_torch(src, dev), views, ks, v["width"], v["height"])
                pr = render(pred, views, ks, v["width"], v["height"])
                m = metrics(pr[0], pr[1], pr[2], tr[0], tr[1], tr[2], masked=False)
            row = dict(source_id=sid, domain=domains[sid], views=len(v["viewmats"]),
                       gaussians_pred=int(len(pred["means"])), gaussians_target=int(len(src["means"])),
                       **{k: float(torch.nanmean(m[k])) for k in METRICS if k != "cd"},
                       cd=chamfer(p["means"].astype(np.float32), p["opacities"].reshape(-1).astype(np.float32),
                                  src["means"], src["opacities"], sid))
        except Exception as e:  # noqa: BLE001 - one bad scene is reported, the shard continues
            row = dict(source_id=sid, domain=domains[sid], error=f"{type(e).__name__}: {e}")
            torch.cuda.empty_cache()
        rows.append(row)
        print(json.dumps(row), flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out/f"scores_{a.split}_{a.shard:02d}of{a.num_shards:02d}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def cmd_aggregate(a):
    out = Path(a.out)
    rows = [json.loads(l) for f in sorted(out.glob(f"scores_{a.split}_*.jsonl")) for l in f.read_text().splitlines()]
    ok = [r for r in rows if "error" not in r]
    groups = collections.defaultdict(list)
    for r in ok:
        groups[r["domain"]].append(r)
        groups["all"].append(r)
    agg = {g: dict(scenes=len(rs), **{k: float(np.nanmean([r[k] for r in rs])) for k in METRICS})
           for g, rs in sorted(groups.items())}
    agg["failures"] = [r for r in rows if "error" in r]
    (out/f"aggregate_{a.split}.json").write_text(json.dumps(agg, indent=1))
    a_ = agg.get("all", {})
    print(f"{a.split}: {a_.get('scenes', 0)} scenes  PSNR {a_.get('psnr', float('nan')):.2f}  SSIM {a_.get('ssim', float('nan')):.3f}  "
          f"LPIPS {a_.get('lpips', float('nan')):.3f}  CD x1e3 {1e3 * a_.get('cd', float('nan')):.2f}  "
          f"failures {len(agg['failures'])}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("reconstruct")
    s.add_argument("--vae", required=True, help="Hub repo id / model directory (VAE in vae/) or training checkpoint")
    s.add_argument("--manifest", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--shard", type=int, default=0)
    s.add_argument("--num-shards", type=int, default=1)
    s.set_defaults(fn=cmd_reconstruct)
    s = sp.add_parser("score")
    s.add_argument("--pred", required=True)
    s.add_argument("--store", required=True)
    s.add_argument("--split", default="test", choices=("val", "test"))
    s.add_argument("--splits", default=str(ASSETS/"splits"/"full_A"))
    s.add_argument("--views", default=None, help="default: assets/view_cache/<split>")
    s.add_argument("--out", required=True)
    s.add_argument("--shard", type=int, default=0)
    s.add_argument("--num-shards", type=int, default=1)
    s.set_defaults(fn=cmd_score)
    s = sp.add_parser("aggregate")
    s.add_argument("--split", default="test", choices=("val", "test"))
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_aggregate)
    a = ap.parse_args()
    a.fn(a)

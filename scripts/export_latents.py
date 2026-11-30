#!/usr/bin/env python3
"""Encode every scene of the given manifests with the frozen VAE (EMA weights, posterior mean): one npz per scene
(coords32, z, occ8, meta; see gaussiandit.vae.codec.save_latents) under <out>/<split>/. One process per GPU, scenes
strided over ranks; finished scenes are skipped, so a repeated run continues where it stopped.

    torchrun --nproc_per_node 8 scripts/export_latents.py --vae GaussianDiT/GaussianDiT-B \\
        --manifest data/manifests/train.jsonl,data/manifests/val.jsonl,data/manifests/test.jsonl \\
        --splits train,val,test --out data/latents
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

from gaussiandit.data.units import read_manifest
from gaussiandit.vae.codec import encode_source, load_vae, save_latents


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vae", required=True, help="Hub repo id / model directory (VAE in vae/) or training checkpoint")
    ap.add_argument("--manifest", required=True, help="comma-separated manifests, one per split")
    ap.add_argument("--splits", required=True, help="comma-separated split names, one per manifest")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    manifests, splits = a.manifest.split(","), a.splits.split(",")
    if len(splits) != len(manifests):
        raise SystemExit("one split name per manifest")
    rank, world = int(os.getenv("RANK", 0)), int(os.getenv("WORLD_SIZE", 1))
    dev = torch.device(f"cuda:{int(os.getenv('LOCAL_RANK', 0))}")
    torch.cuda.set_device(dev)
    model, cfg, info = load_vae(a.vae, dev)
    out = Path(a.out)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        (out/"export.json").write_text(json.dumps(dict(info, manifests=dict(zip(splits, manifests)), latent=cfg.dense.latent,
                                                       lattice=cfg.lattice.as_dict(), encode="posterior mean, EMA weights"),
                                                  indent=1))
    t0 = time.time()
    done = failed = 0
    for split, manifest in zip(splits, manifests):
        d = out/split
        d.mkdir(parents=True, exist_ok=True)
        rows = sorted(read_manifest(manifest), key=lambda r: r["source_id"])[rank::world]
        for i, row in enumerate(rows):
            f = d/f"{row['source_id']}.npz"
            if f.exists():
                continue
            try:
                arr = encode_source(model, cfg, row, dev)
                save_latents(f, arr, row, split, cfg, info)
                done += 1
                (d/f"{row['source_id']}.error").unlink(missing_ok=True)
            except Exception as e:  # noqa: BLE001 - recorded per scene, the export continues
                failed += 1
                (d/f"{row['source_id']}.error").write_text(f"{type(e).__name__}: {e}\n")
            torch.cuda.empty_cache()
            if i % 50 == 0:
                print(json.dumps(dict(rank=rank, split=split, at=i, of=len(rows), done=done, failed=failed,
                                      seconds=round(time.time() - t0))), flush=True)
    print(json.dumps(dict(rank=rank, finished=True, done=done, failed=failed, seconds=round(time.time() - t0))), flush=True)


if __name__ == "__main__":
    main()

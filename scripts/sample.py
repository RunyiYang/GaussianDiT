#!/usr/bin/env python3
"""Generate scenes with GaussianDiT and save them as standard 3DGS PLY files.

Unconditional: a box of the given size (metres, x y height) is filled with tokens and generated from noise.
    python scripts/sample.py --model GaussianDiT/GaussianDiT-B --size 6.4 4.8 2.88 --seeds 0 1 2 3 --out samples/

Completion: a real scene from a packed split; --context half keeps the tokens on one side of a random vertical plane,
--context box keeps everything outside a random xy box; the rest is generated. Also writes <name>_known.ply (the kept
part through the VAE) and <name>_vae.ply (the whole scene through the VAE, for reference).
    python scripts/sample.py --model GaussianDiT/GaussianDiT-B --packed data/latents/packed/test --index 12 \\
        --context half --out samples/

--model is a Hugging Face Hub repo id or a local model directory (DiT at the top, VAE in vae/); --dit / --vae
override either part (model directories or training checkpoints).
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from gaussiandit.dit.sampling import decode_tokens, empty_box, generate, load_dit
from gaussiandit.dit.tokens import PackedScenes, SampleConfig, collate, sample_scene
from gaussiandit.dit.trainer import context_masks
from gaussiandit.utils import export_ply
from gaussiandit.vae.codec import load_vae

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="GaussianDiT/GaussianDiT-B", help="Hub repo id or local model directory")
    ap.add_argument("--dit", default=None, help="override: DiT model directory / repo or training checkpoint")
    ap.add_argument("--vae", default=None, help="override: VAE model directory / repo or training checkpoint")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--size", type=float, nargs=3, default=None, help="unconditional box size in metres (x y height)")
    ap.add_argument("--packed", default=None, help="packed split for completion")
    ap.add_argument("--index", type=int, default=0, help="scene index in the packed split")
    ap.add_argument("--context", default="half", choices=("half", "box", "none"))
    ap.add_argument("--max-tokens", type=int, default=4096)
    a = ap.parse_args()
    dev = torch.device("cuda")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    vae, _, _ = load_vae(a.vae or a.model, dev)
    store = PackedScenes(a.packed) if a.packed else None
    model, _, lmap, step = load_dit(a.dit or a.model, dev)
    lmap = lmap or (store.map if store else None)
    if lmap is None:
        raise SystemExit("this DiT checkpoint has no latent map: pass --packed (the map is read from the packed split)")
    for seed in a.seeds:
        if store is None:
            s = empty_box(a.size or (6.4, 4.8, 2.88))
            name = f"box_{'x'.join(f'{v:g}' for v in (a.size or (6.4, 4.8, 2.88)))}_seed{seed}"
            batch = collate([s])
        else:
            rng = np.random.default_rng([777, a.index])
            s = sample_scene(store, a.index, rng, SampleConfig(max_tokens=a.max_tokens, random_phase=False))
            batch = collate([s])
            if a.context != "none":
                batch["known"] = context_masks(batch, rng, float(a.context == "half"), float(a.context == "box"))
            name = f"{s['source_id']}_{a.context}_seed{seed}"
        x = generate(model, batch, steps=a.steps, seed=seed, device=dev)
        meta = batch["meta"][0]
        export_ply(out/f"{name}.ply", decode_tokens(vae, x, meta, lmap, dev))
        if store is not None and a.context != "none":
            known = batch["known"].numpy()
            x0 = batch["x0"].numpy().astype(np.float32)
            only = np.where(known[:, None], x0, np.concatenate([np.zeros_like(x0[:, :-8]), -np.ones_like(x0[:, -8:])], 1))
            export_ply(out/f"{name}_known.ply", decode_tokens(vae, only, meta, lmap, dev))
            export_ply(out/f"{name}_vae.ply", decode_tokens(vae, x0, meta, lmap, dev))
        print(f"{out/name}.ply  ({int((x[:, -8:] > 0).sum())} cells, DiT step {step})", flush=True)

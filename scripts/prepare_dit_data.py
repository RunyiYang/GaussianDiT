#!/usr/bin/env python3
"""Turn exported latents (scripts/export_latents.py) into the DiT's packed token stores (CPU).

    python scripts/prepare_dit_data.py --latents data/latents --splits train,val,test

1. fits the latent map on the train split: per-channel mean and one global scale (unit mean variance per channel)
   -> <latents>/latent_map.npz (skipped when it exists; the released latents ship the paper's map);
2. packs every split with that same map -> <latents>/packed/<split>/ (cells.npy, feats.npy [N, 512] float16,
   occupied.npy, index.json, latent_map.npz), memory-mapped by the trainer.
"""
import argparse
import json
from pathlib import Path

from gaussiandit.dit.tokens import LatentMap, pack_split

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--latents", required=True)
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--fit-scenes", type=int, default=800, help="random train scenes the latent map is fit on")
    a = ap.parse_args()
    root = Path(a.latents)
    mp = root/"latent_map.npz"
    if not mp.exists():
        files = sorted(f for f in (root/"train").glob("*.npz") if not f.name.endswith(".tmp.npz"))
        LatentMap.fit(files, a.fit_scenes).save(mp)
    lmap = LatentMap.load(mp)
    print(json.dumps(dict(latent_map=str(mp), scale=lmap.scale)), flush=True)
    for split in a.splits.split(","):
        info = pack_split(root/split, root/"packed"/split, lmap)
        print(json.dumps(dict(split=split, scenes=len(info["sources"]), cells=info["cells"])), flush=True)

#!/usr/bin/env python3
"""Train GaussianDiT on packed VAE latents (scripts/prepare_dit_data.py). One process per GPU.

    torchrun --nproc_per_node 8 scripts/train_dit.py --config configs/dit/gaussiandit_b.json --out runs/dit_b

The paper's GaussianDiT-B: 8 GPUs x 20,480 tokens per update, 220k updates. With fewer GPUs set data.accum so that
GPUs x accum stays 8 (e.g. 4 GPUs, accum 2: same update size and objective). Rerunning resumes from latest.json.
"""
import argparse

from gaussiandit.dit.trainer import train

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True, help="run directory")
    ap.add_argument("--resume", default=None)
    a = ap.parse_args()
    print(f"[dit] {train(a.config, a.out, a.resume)}", flush=True)

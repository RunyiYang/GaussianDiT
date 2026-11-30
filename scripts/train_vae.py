#!/usr/bin/env python3
"""Train the Gaussian VAE. One process per GPU; the GPU count must equal the config's world_size (4 for the paper).

    torchrun --nproc_per_node 4 scripts/train_vae.py --config configs/vae/gaussiandit_vae.json --out runs/vae

Rerunning the same command resumes from <out>/latest.json (e.g. after a preemption or a Slurm time limit; send
SIGUSR1 / SIGTERM a few minutes before the limit and the trainer checkpoints and exits).
"""
import argparse
import json

from gaussiandit.vae.config import VAEConfig
from gaussiandit.vae.trainer import Trainer

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", default=None, help="training checkpoint (default: <out>/latest.json if present)")
    ap.add_argument("--train-manifest", default=None, help="override data.train_manifest")
    ap.add_argument("--val-manifest", default=None, help="override data.val_manifest ('' = no validation)")
    ap.add_argument("--chorus-checkpoint", default=None, help="override chorus.checkpoint (pretrained Chorus weights)")
    ap.add_argument("--workers", type=int, default=6, help="data loader processes per GPU")
    a = ap.parse_args()
    d = json.loads(open(a.config).read())
    for key, val in (("train_manifest", a.train_manifest), ("val_manifest", a.val_manifest)):
        if val is not None:
            d.setdefault("data", {})[key] = val
    if a.chorus_checkpoint is not None:
        d.setdefault("chorus", {})["checkpoint"] = a.chorus_checkpoint
    status = Trainer(VAEConfig.from_dict(d), a.out, resume=a.resume, workers=a.workers).run()
    print(f"[vae] {status}", flush=True)

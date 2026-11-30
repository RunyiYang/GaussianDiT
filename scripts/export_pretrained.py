#!/usr/bin/env python3
"""Write model directories in the Hugging Face format (config.json + model.safetensors, EMA weights) from training
checkpoints:

    # the VAE (e.g. uploaded as GaussianDiT/GaussianVAE)
    python scripts/export_pretrained.py vae --ckpt runs/vae/checkpoints/full_0350000.pt --out hf/GaussianVAE
    # a DiT; its config names the VAE it was trained with (a Hub repo id or a directory)
    python scripts/export_pretrained.py dit --ckpt runs/dit_b/checkpoints/step_0220000.pt \\
        --vae GaussianDiT/GaussianVAE --out hf/GaussianDiT-B
    # then upload a directory: huggingface-cli upload <org>/<name> hf/GaussianDiT-B
"""
import argparse

from gaussiandit.dit.sampling import load_dit
from gaussiandit.vae.codec import load_vae

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=("vae", "dit"))
    ap.add_argument("--ckpt", required=True, help="training checkpoint (.pt) or model directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--vae", default="GaussianDiT/GaussianVAE", help="dit: the VAE this DiT decodes with")
    ap.add_argument("--latent-map", default=None, help="dit: latent_map.npz (default: the one stored with the DiT)")
    a = ap.parse_args()
    if a.kind == "vae":
        vae, cfg, info = load_vae(a.ckpt, "cpu")
        vae.save_pretrained(a.out, cfg, info["update"])
        print(f"wrote {a.out} (VAE update {info['update']})")
    else:
        dit, cfg, lmap, step = load_dit(a.ckpt, "cpu", latent_map=a.latent_map)
        if lmap is None:
            raise SystemExit("the DiT checkpoint has no latent map: pass --latent-map")
        training = {k: cfg[k] for k in ("optim", "context") if k in cfg}
        if "data" in cfg:
            training["data"] = {k: v for k, v in cfg["data"].items() if k not in ("train", "val", "workers")}
        dit.save_pretrained(a.out, lmap.as_dict(), vae=str(a.vae), step=step, sampling=dict(steps=50), training=training)
        print(f"wrote {a.out} (DiT step {step}, VAE {a.vae})")

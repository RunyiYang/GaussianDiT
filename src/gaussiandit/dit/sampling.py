"""Scene generation with a trained GaussianDiT and the frozen VAE.

    model, cfg, lmap, step = load_dit("GaussianDiT/GaussianDiT-B", device)      # Hub repo, local dir or training .pt
    sample = empty_box(size_m=(6.4, 4.8, 2.88))                    # unconditional: a room-sized box of tokens
    # or a real scene from a packed split (completion: mark known tokens with context_masks / your own mask)
    tokens = generate(model, collate([sample]), steps=50, seed=0, device=device)
    gaussians = decode_tokens(vae, tokens, collate([sample])["meta"][0], lmap, device)

The DiT is given the box only through its token positions (every 64 cm block of the box is a token); it decides which
cells are occupied (presence flags) and their latents. decode_tokens turns the present cells' latents into Gaussians
with the VAE decoder (store frame: metres, z up, floor at z = -1.28 m like the training scenes).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from gaussiandit.dit.model import GaussianDiT, build_model, sample
from gaussiandit.dit.tokens import LatentMap, Scene, decode_sample, token_array, tokenize
from gaussiandit.dit.trainer import config_from_dict, to_device
from gaussiandit.vae.codec import decode_latents

ORIGIN, ROOT_SIZE, CELL = (-5.12, -5.12, -1.28), 2.56, 0.32       # the store lattice (gaussiandit.data.store)


def load_dit(checkpoint: str | Path, device, latent_map: str | Path | None = None, revision: str | None = None):
    """(model with EMA weights in eval mode, config, LatentMap, training step).

    `checkpoint`: a Hugging Face Hub repo id or a local model directory (config.json + model.safetensors), or a training
    checkpoint (.pt) of gaussiandit.dit.trainer. `latent_map` (latent_map.npz) overrides the stored latent map."""
    if str(checkpoint).endswith(".pt"):
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        cfg = config_from_dict(ck["config"])
        model = build_model(cfg["model"]).to(device)
        model.load_state_dict({k: v.to(model.state_dict()[k].dtype) for k, v in ck["ema"].items()})
        model.eval().requires_grad_(False)
        stored, step = ck.get("latent_map"), int(ck["step"])
    else:
        model = GaussianDiT.from_pretrained(checkpoint, revision=revision, device=device)
        cfg, stored, step = model.pretrained_config, model.latent_map, int(model.pretrained_config.get("step", 0))
    lmap = LatentMap.load(Path(latent_map)) if latent_map else (LatentMap.from_dict(stored) if stored else None)
    return model, cfg, lmap, step


def empty_box(size_m=(6.4, 4.8, 2.88), latent: int = 512) -> dict:
    """A token sample (as gaussiandit.dit.tokens.sample_scene returns) for an empty box of the given size in metres:
    every token unknown, positions from the box corner / floor. Feed collate([it]) to generate()."""
    shape = np.maximum(1, np.round(np.asarray(size_m, np.float64) / CELL)).astype(np.int64)
    lo = np.array([-(shape[0] // 2), -(shape[1] // 2), 0], np.int64)       # xy centred, floor at the lattice origin z
    sc = Scene(cells=np.zeros((0, 3), np.int64), feats=np.zeros((0, latent), np.float16), lo=lo, shape=shape, floor=0,
               cell=CELL, meta={})
    tok = tokenize(sc)
    return dict(x0=token_array(tok), pos=tok["pos"], void=~tok["present"], blocks=tok["blocks"], phase=tok["phase"],
                lo=lo, source_id="empty_box", domain="", cell=CELL, origin=list(ORIGIN), root_size=ROOT_SIZE)


def generate(model, batch: dict, steps: int = 50, seed: int = 0, device="cuda") -> np.ndarray:
    """Sampled tokens [N, D] (float32) for one collated scene; batch["known"] tokens are kept (completion)."""
    gen = torch.Generator(device=device).manual_seed(int(seed))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.device(device).type == "cuda"):
        return sample(model, to_device(batch, device), steps=steps, generator=gen).float().cpu().numpy()


def decode_tokens(vae, tokens: np.ndarray, meta: dict, lmap: LatentMap, device) -> dict:
    """Tokens of one scene -> Gaussians (torch, store frame): present cells' latents through the VAE decoder."""
    cells, z = decode_sample(tokens, meta, lmap, len(lmap.mean))
    return decode_latents(vae, cells, z, meta["origin"], meta["root_size"], device)

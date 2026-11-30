"""GaussianDiTPipeline: GaussianDiT + GaussianVAE, scenes in a few lines.

    from gaussiandit import GaussianDiTPipeline
    pipe = GaussianDiTPipeline.from_pretrained("GaussianDiT/GaussianDiT-B", device="cuda")   # VAE: GaussianDiT/GaussianVAE
    scene = pipe(size=(6.4, 4.8, 2.88), seed=0)       # dict of Gaussians: means, scales, quats, colors, opacities
    pipe.save_ply(scene, "scene.ply")                 # standard 3DGS PLY (degree-0 colour)

Scene completion from a packed split of VAE latents (DATA.md) is in scripts/sample.py (--context half / box).
"""
from __future__ import annotations

from pathlib import Path

import torch

from gaussiandit.dit.sampling import decode_tokens, empty_box, generate, load_dit
from gaussiandit.dit.tokens import collate
from gaussiandit.utils import export_ply
from gaussiandit.vae.codec import load_vae


class GaussianDiTPipeline:
    def __init__(self, dit, vae, latent_map, device="cuda", steps: int = 50):
        self.dit, self.vae, self.latent_map, self.device, self.steps = dit, vae, latent_map, torch.device(device), steps

    @classmethod
    def from_pretrained(cls, path_or_repo: str | Path = "GaussianDiT/GaussianDiT-B", device="cuda",
                        revision: str | None = None, vae: str | Path | None = None) -> "GaussianDiTPipeline":
        """The DiT from `path_or_repo` (Hub repo id or local directory) and the VAE its config names
        ("GaussianDiT/GaussianVAE"), a `vae/` folder inside it, or `vae` (repo id / directory) when given."""
        dit, _, lmap, _ = load_dit(path_or_repo, device, revision=revision)
        vae_model, _, _ = load_vae(vae or path_or_repo, device)
        return cls(dit, vae_model, lmap, device)

    @torch.no_grad()
    def __call__(self, size=(6.4, 4.8, 2.88), seed: int = 0, steps: int | None = None) -> dict:
        """One unconditional scene filling a box of `size` metres (x, y, height). Gaussians in metres, z up, floor at
        z = -1.28 m."""
        batch = collate([empty_box(size, latent=len(self.latent_map.mean))])
        tokens = generate(self.dit, batch, steps=steps or self.steps, seed=seed, device=self.device)
        return decode_tokens(self.vae, tokens, batch["meta"][0], self.latent_map, self.device)

    @staticmethod
    def save_ply(scene: dict, path: str | Path) -> None:
        export_ply(path, scene)

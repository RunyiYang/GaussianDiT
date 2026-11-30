"""Configuration of a VAE run (one JSON file, see configs/vae/gaussiandit_vae.json).

    lattice     the global store lattice (must equal the stores' own lattice)
    chorus      the Chorus backbone (pretrained checkpoint, pinned revision, channels)
    visit       render supervision and Chorus input per visit
    render_loss weights inside the render loss
    dense       the VAE architecture and objective schedule (gaussiandit.vae.model.DenseV3)
    optim       AdamW + EMA
    schedule    learning-rate schedule (warmup, Chorus frozen at first, final decay)
    data        train / val manifests and the domain sampling probabilities
    validation  periodic validation on held-out scenes

Model directories (gaussiandit.hub) store this configuration in vae/config.json.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path

from gaussiandit.data.store import Lattice
from gaussiandit.vae.chorus import ChorusConfig
from gaussiandit.vae.model import DenseV3
from gaussiandit.vae.render import RenderLoss
from gaussiandit.vae.visit import VisitConfig


@dataclass(frozen=True)
class Optim:
    lr: float = 2e-4                 # decoder / encoder head learning rate
    backbone_lr_scale: float = 0.1   # Chorus learning rate = lr x this
    weight_decay: float = 0.01
    betas: tuple = (0.9, 0.999)
    grad_clip: float = 1.0
    ema: float = 0.999


@dataclass(frozen=True)
class Schedule:
    """Phase A (0 .. backbone_frozen): Chorus frozen, heads warm up over `warmup` updates. Phase B: Chorus trains at
    backbone_lr_scale x lr after its own warmup. Phase C (decay_at .. total_updates): every learning rate x decay."""
    total_updates: int = 350_000
    warmup: int = 1_000
    backbone_frozen: int = 20_000
    backbone_warmup: int = 2_000
    decay_at: int = 290_000
    decay: float = 0.1

    def lr(self, update: int, base: float, backbone: bool) -> float:
        """Learning rate at `update` (0-based index of the update being computed); 0 = group not trained yet."""
        f = self.decay if update >= self.decay_at else 1.0
        if not backbone:
            return base * f * min(1.0, (update + 1) / max(1, self.warmup))
        if update < self.backbone_frozen:
            return 0.0
        return base * f * min(1.0, (update - self.backbone_frozen + 1) / max(1, self.backbone_warmup))


@dataclass(frozen=True)
class Validation:
    every: int = 25_000                 # full validation (all val scenes) every this many updates
    panel_every: int = 2_000            # quick validation on `panel_sources_per_domain` scenes per domain
    panel_sources_per_domain: int = 2
    region_views_per_source: int = 32
    scene_views_per_source: int = 8
    scene_size: tuple = (384, 288)


@dataclass
class VAEConfig:
    lattice: Lattice = field(default_factory=lambda: Lattice((-5.12, -5.12, -1.28), 2.56, (4, 4, 2), 5, 1))
    chorus: ChorusConfig = field(default_factory=ChorusConfig)
    visit: VisitConfig = field(default_factory=VisitConfig)
    render_loss: RenderLoss = field(default_factory=RenderLoss)
    dense: DenseV3 = field(default_factory=DenseV3)
    optim: Optim = field(default_factory=Optim)
    schedule: Schedule = field(default_factory=Schedule)
    validation: Validation = field(default_factory=Validation)
    data: dict = field(default_factory=lambda: dict(train_manifest="", val_manifest="", domain_probabilities={}))
    world_size: int = 4                 # GPUs; one visit per GPU per update (the effective batch is part of the recipe)
    seed: int = 20261002

    def as_dict(self) -> dict:
        return json.loads(json.dumps(dataclasses.asdict(self)))

    @classmethod
    def from_dict(cls, d: dict) -> "VAEConfig":
        d = dict(d)
        t = lambda x: tuple(x) if isinstance(x, list) else x
        out = cls()
        kw = {}
        if "lattice" in d:
            kw["lattice"] = Lattice(**{k: t(v) for k, v in d["lattice"].items()})
        if "chorus" in d:
            kw["chorus"] = ChorusConfig(**{k: t(v) for k, v in d["chorus"].items()})
        if "visit" in d:
            kw["visit"] = VisitConfig.from_dict(d["visit"])
        if "render_loss" in d:
            kw["render_loss"] = RenderLoss.from_dict(d["render_loss"])
        if "dense" in d:
            kw["dense"] = DenseV3.from_dict(d["dense"])
        for name, typ in (("optim", Optim), ("schedule", Schedule), ("validation", Validation)):
            if name in d:
                kw[name] = typ(**{k: t(v) for k, v in d[name].items()})
        for name in ("data", "world_size", "seed"):
            if name in d:
                kw[name] = d[name]
        return dataclasses.replace(out, **kw)

    @classmethod
    def load(cls, path: str | Path) -> "VAEConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))

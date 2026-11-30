"""Chorus point encoder (PTv3, pretrained on 3DGS scenes) used as the VAE's backbone.

Chorus is an external checkout (see INSTALL.md); it is imported here and never downloaded. The released VAE was
trained with Chorus at commit ba0cee2c and the pretrained checkpoint `lang-dino-enc-pretrain-scan-ppv2-mp3d-mcmc.pth`
(only its `backbone.*` weights are used, then fine-tuned with the VAE).

Input recipe (chorus_input): a deterministic 2 cm grid over the unit's Gaussians (+ halo), the representative of a
cell is the lowest source row in it, encoder-only centring (xy midpoint, min z), features
[colour * 2 - 1, opacity, quaternion wxyz, linear scale].
"""
from __future__ import annotations

import copy
import os
import subprocess
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from gaussiandit.utils import sha256

CHORUS_REVISION = "ba0cee2cd18a9cd847fd2de4e609b74e09d11b5d"


@dataclass(frozen=True)
class ChorusConfig:
    checkpoint: str = ""                       # pretrained Chorus weights; only needed to train a VAE from scratch
    checkpoint_sha256: str = ""                # optional integrity check of `checkpoint`
    revision: str = CHORUS_REVISION            # Chorus commit the VAE was trained with
    channels: tuple = (48, 96, 192, 384, 512)  # PTv3 encoder channels per level (must match the Chorus preset)
    enable_flash: bool = True


def chorus_input(g: dict, original_rows: np.ndarray, grid_size: float) -> tuple[dict, np.ndarray]:
    """Deterministic 2 cm grid; representative = lowest ORIGINAL source row in the cell.

    Encoder-only CenterShift (xy midpoint, min z) on the context bounds; features
    [color*2-1, opacity, quat wxyz, linear scale]. Returns (data, ctx_row -> grid row).
    """
    xyz = g["means"].astype(np.float64)
    low, high = xyz.min(0), xyz.max(0)
    shift = np.array([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]])
    centered = xyz - shift
    grid = np.floor(centered / grid_size).astype(np.int64)
    grid -= grid.min(0)
    dims = grid.max(0) + 1
    key = (grid[:, 0] * dims[1] + grid[:, 1]) * dims[2] + grid[:, 2]
    order = np.argsort(original_rows, kind="stable")
    _, first, inverse_sorted = np.unique(key[order], return_index=True, return_inverse=True)
    selected = order[first]
    inverse = np.empty(len(key), np.int64)
    inverse[order] = inverse_sorted
    feat = np.concatenate([g["colors"][selected] * 2 - 1, g["opacities"][selected, None],
                           g["quats"][selected], g["scales"][selected]], -1).astype(np.float32)
    data = dict(coord=centered[selected].astype(np.float32), grid_coord=grid[selected],
                feat=feat, offset=np.array([len(selected)], np.int64))
    return data, inverse


def chorus_shift(xyz: np.ndarray) -> np.ndarray:
    """The encoder-only translation chorus_input applies (xy midpoint, min z of the context bounds)."""
    x = xyz.astype(np.float64)
    low, high = x.min(0), x.max(0)
    return np.array([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]])


def _check_revision(root: Path, want: str) -> None:
    try:
        revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True,
                                           stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        warnings.warn(f"Cannot read the Chorus git revision at {root}; the VAE was trained with Chorus {want[:8]}")
        return
    if revision != want and not os.environ.get("GAUSSIANDIT_ALLOW_CHORUS_MISMATCH"):
        raise RuntimeError(f"Chorus checkout {root} is at {revision[:8]}, the VAE needs {want[:8]} "
                           "(set GAUSSIANDIT_ALLOW_CHORUS_MISMATCH=1 to proceed anyway)")


def make_backbone(cfg: ChorusConfig) -> nn.Module:
    try:
        import chorus
        from chorus.configs import get_preset
        from chorus.models.point_transformer_v3m2_sonata import PointTransformerV3
    except ImportError as exc:
        raise RuntimeError("Chorus is not importable: clone it at the pinned commit and add it to PYTHONPATH "
                           "(see INSTALL.md)") from exc
    _check_revision(Path(chorus.__file__).resolve().parent.parent, cfg.revision)
    settings = get_preset("chorus_3dgs")["model"]["backbone"]
    settings.pop("type")
    if tuple(settings["enc_channels"]) != tuple(cfg.channels):
        raise ValueError("The Chorus preset's channels disagree with the VAE configuration")
    settings.update(shuffle_orders=False, enable_flash=cfg.enable_flash)
    backbone = PointTransformerV3(**settings)
    # GridPooling has its own shuffle_orders flag, independent of the model flag.
    for module in backbone.modules():
        if hasattr(module, "shuffle_orders"):
            module.shuffle_orders = False
    return backbone


def initialize_backbone(backbone: nn.Module, cfg: ChorusConfig) -> dict:
    """Load the pretrained Chorus `backbone.*` weights (VAE training from scratch only)."""
    path = Path(cfg.checkpoint).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Pretrained Chorus checkpoint not found: {cfg.checkpoint!r} (chorus.checkpoint)")
    digest = sha256(path)
    if cfg.checkpoint_sha256 and digest != cfg.checkpoint_sha256:
        raise ValueError("Chorus checkpoint SHA256 mismatch")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload.get("state_dict", payload)
    selected = {}
    for key, value in state.items():
        key = key.removeprefix("module.")
        if key.startswith("backbone."):
            selected[key[len("backbone."):]] = value
    if not selected:
        raise ValueError("Expected a Chorus checkpoint with backbone.* keys")
    backbone.load_state_dict(selected, strict=True)
    return {"sha256": digest, "backbone_tensors": len(selected)}


def checkpoint_blocks(backbone: nn.Module) -> int:
    """Activation checkpointing for every PTv3 Block (memory only: identical outputs and gradients).

    A Block reads and rewrites only `point.feat` and `point.sparse_conv_feat`, so each call runs on a shallow copy of
    the Point and only the output features are kept; the block is recomputed from its input features in backward.
    Active only while gradients flow into the backbone; frozen / no-grad forwards run unchanged. Idempotent.
    """
    from chorus.models.point_transformer_v3m2_sonata import Block

    wrapped = 0
    for module in backbone.modules():
        if not isinstance(module, Block) or getattr(module, "_gd_checkpoint", False):
            continue
        plain = module.forward

        def forward(point, _plain=plain):
            if not (torch.is_grad_enabled() and point.feat.requires_grad):
                return _plain(point)
            sparse = point.sparse_conv_feat

            def run(feat):
                p = copy.copy(point)
                p.feat = feat
                p.sparse_conv_feat = sparse.replace_feature(feat)
                return _plain(p).feat

            feat = checkpoint(run, point.feat, use_reentrant=False)
            point.feat = feat
            point.sparse_conv_feat = sparse.replace_feature(feat)
            return point

        module.forward = forward
        module._gd_checkpoint = True
        wrapped += 1
    return wrapped

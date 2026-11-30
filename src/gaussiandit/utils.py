"""Small shared helpers: hashing, atomic writes, Gaussian sets and PLY export."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

GAUSSIAN_KEYS = ("means", "scales", "quats", "colors", "opacities")
C0 = 0.28209479177387814          # SH degree-0 constant: colour = 0.5 + C0 * f_dc


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def json_write(path: str | Path, value: object) -> None:
    """Atomic JSON write (temp file + rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temp, path)


def torch_write(path: str | Path, value: object) -> None:
    """Atomic torch.save (temp file + rename): a checkpoint path never names a partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    torch.save(value, temp)
    os.replace(temp, path)


def covariance(scales: torch.Tensor, quats: torch.Tensor) -> torch.Tensor:
    """3x3 covariance R diag(s^2) R^T of Gaussians with wxyz quaternions."""
    q = torch.nn.functional.normalize(quats.float(), dim=-1)
    w, x, y, z = q.unbind(-1)
    r = torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ], -1).reshape(*q.shape[:-1], 3, 3)
    return (r * scales.float().square().unsqueeze(-2)) @ r.transpose(-1, -2)


def export_ply(path: str | Path, g: dict) -> None:
    """Standard degree-zero 3DGS PLY (log scales, logit opacity, SH DC), readable by common 3DGS viewers.

    g: means [N,3] metres, scales [N,3] linear, quats [N,4] wxyz, colors [N,3] in [0,1], opacities [N] in [0,1]."""
    a = {k: (v.detach().float().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v, np.float32))
         for k, v in g.items() if k in GAUSSIAN_KEYS}
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2",
             "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    n = len(a["means"])
    out = np.zeros(n, dtype=[(name, "<f4") for name in names])
    for j, name in enumerate(("x", "y", "z")):
        out[name] = a["means"][:, j]
    for j in range(3):
        out[f"f_dc_{j}"] = (a["colors"][:, j] - 0.5) / C0
        out[f"scale_{j}"] = np.log(np.clip(a["scales"][:, j], 1e-12, None))
    opacity = np.clip(a["opacities"].reshape(-1), 1e-6, 1 - 1e-6)
    out["opacity"] = np.log(opacity / (1 - opacity))
    for j in range(4):
        out[f"rot_{j}"] = a["quats"][:, j]
    header = "ply\nformat binary_little_endian 1.0\nelement vertex " + str(n) + "\n"
    header += "".join(f"property float {name}\n" for name in names) + "end_header\n"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(header.encode())
        out.tofile(f)

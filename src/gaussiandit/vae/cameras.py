"""Constructed camera protocols (synthetic source-render targets, never real photographs)."""
from __future__ import annotations

import numpy as np


def look_at(position: np.ndarray, target: np.ndarray, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """World-to-camera OpenCV matrix (x right, y down, z forward)."""
    position, target = np.asarray(position, np.float64), np.asarray(target, np.float64)
    forward = target - position
    forward /= np.linalg.norm(forward)
    up = np.asarray(up, np.float64)
    if abs(float(forward @ up)) > 0.999:
        up = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    r = np.stack([right, down, forward])
    view = np.eye(4)
    view[:3, :3] = r
    view[:3, 3] = -r @ position
    return view


def intrinsics(size: int, fov_deg: float) -> np.ndarray:
    f = (size / 2) / np.tan(np.deg2rad(fov_deg) / 2)
    return np.array([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1]], np.float64)


def region_orbit(center: np.ndarray, cell_size: float, rng: np.random.Generator, views: int,
                 fov_deg: float = 60.0, elevation=(-20.0, 70.0), size: int = 128):
    """Cameras outside a cubic cell's bounding sphere, looking at its center.

    The region is rendered in isolation (only its own Gaussians), so every
    camera sees the complete region; there is no occluding context.
    """
    radius = cell_size * np.sqrt(3) / 2
    distance = 1.05 * radius / np.sin(np.deg2rad(fov_deg) / 2)
    az = rng.uniform(0, 2 * np.pi, views)
    el = np.deg2rad(rng.uniform(elevation[0], elevation[1], views))
    out = []
    for a, e in zip(az, el):
        position = center + distance * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        out.append(look_at(position, center))
    k = np.repeat(intrinsics(size, fov_deg)[None], views, 0)
    return np.stack(out).astype(np.float32), k.astype(np.float32)


def translate_viewmats(viewmats: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """Cameras for world points shifted by +translation (x' = x + T)."""
    out = np.array(viewmats, np.float64, copy=True)
    out[..., :3, 3] -= np.einsum("...ij,j->...i", out[..., :3, :3], np.asarray(translation, np.float64))
    return out.astype(np.float32)

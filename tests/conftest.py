"""Synthetic fixtures for CPU software tests (no data, no GPU)."""
import numpy as np
import pytest

from gaussiandit.utils import C0


def write_ply(path, n=4000, seed=0, extent=(3.0, 2.5, 2.4)):
    """A small standard 3DGS PLY (SH degree 0): a box-shaped room of random Gaussians."""
    rng = np.random.default_rng(seed)
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
             "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    a = np.zeros(n, dtype=[(k, "<f4") for k in names])
    xyz = rng.uniform(0, 1, (n, 3)) * np.asarray(extent) + np.array([10.0, -3.0, 0.5])
    for j, k in enumerate("xyz"):
        a[k] = xyz[:, j]
    for j in range(3):
        a[f"f_dc_{j}"] = (rng.uniform(0.1, 0.9, n) - 0.5) / C0
        a[f"scale_{j}"] = np.log(rng.uniform(0.005, 0.03, n))
    a["opacity"] = rng.normal(1.0, 1.0, n)
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    for j in range(4):
        a[f"rot_{j}"] = q[:, j]
    header = "ply\nformat binary_little_endian 1.0\nelement vertex " + str(n) + "\n"
    header += "".join(f"property float {k}\n" for k in names) + "end_header\n"
    with open(path, "wb") as f:
        f.write(header.encode())
        a.tofile(f)
    return xyz


@pytest.fixture
def store(tmp_path):
    from gaussiandit.data.sources import build_store
    from gaussiandit.data.store import Lattice, SourceStore
    ply = tmp_path/"room.ply"
    write_ply(ply)
    lat = Lattice((-5.12, -5.12, -1.28), 2.56, (4, 4, 2), 5, 1)
    build_store(dict(source_id="room", domain="Test", path=str(ply), reader="3dgs_ply"), tmp_path/"store", lat)
    return SourceStore(tmp_path/"store"/"room")

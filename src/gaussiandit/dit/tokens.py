"""Whole-scene tokens for the DiT, built from the exported VAE latents (scripts/export_latents.py).

Tokens. A scene's box (robust bounds of its occupied 32 cm cells, plus the VAE's dense margin) is tiled by 64 cm
blocks; a patch phase p in {0,1}^3 (training augmentation) shifts the block grid by one cell. EVERY block of the box
is a token. Token layout [8 * 512 + 8 = 4104]: the 8 cells' latents, cell-major in sub order
i -> ((i>>2)&1, (i>>1)&1, i&1) = (x, y, z) offset, then the 8 presence flags (+1 = cell in the VAE's dense set,
-1 = void: never decoded, latent features 0). Latents are concatenated, never averaged over a block.

Latent features (LatentMap, fit on the train split): centred by the global per-channel mean and divided by ONE global
scalar (unit mean variance per channel). No per-channel whitening.

Positions. pos [M,3] = block centre: x, y in metres from the box's lower corner, z = height in metres above the scene
floor (robust minimum of the occupied cells). Scenes above max_tokens blocks are cropped to a random xy window over the
full height (best of a few windows by present cells).

Packed store. pack_split() concatenates a split's npz files into memory-mapped arrays (cells, features, occupied)
plus index.json and latent_map.npz, so every rank on a node shares the page cache instead of re-reading npz files.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from gaussiandit.vae.codec import load_latents

SUBS = np.stack(np.meshgrid(*(np.arange(2),) * 3, indexing="ij"), -1).reshape(8, 3)   # sub index -> (sx, sy, sz)


# --------------------------------------------------------------------------------------------- latent transform
@dataclass
class LatentMap:
    """latent -> DiT features: (z - mean) / scale, with the train split's per-channel mean and ONE global scale."""
    mean: np.ndarray                      # [C]
    scale: float

    @classmethod
    def fit(cls, latent_files: list, n: int = 800, seed: int = 0) -> "LatentMap":
        """Streaming mean / mean per-channel variance over n random training scenes (float64)."""
        pick = np.random.default_rng(seed).permutation(len(latent_files))[:n]
        s = ss = None
        cnt = 0
        for i in pick:
            z = load_latents(latent_files[i])["z"].astype(np.float64)
            if s is None:
                s, ss = np.zeros(z.shape[1]), np.zeros(z.shape[1])
            s += z.sum(0)
            ss += np.square(z).sum(0)
            cnt += len(z)
        mean = s / cnt
        var = ss / cnt - np.square(mean)
        return cls(mean, float(np.sqrt(var.mean())))

    def encode(self, z: np.ndarray) -> np.ndarray:
        return (z.astype(np.float32) - self.mean.astype(np.float32)) / self.scale

    def decode(self, y: np.ndarray) -> np.ndarray:
        return y.astype(np.float32) * self.scale + self.mean.astype(np.float32)

    def save(self, path: Path) -> None:
        np.savez(path, mean=self.mean, scale=np.float64(self.scale))

    def as_dict(self) -> dict:
        return dict(mean=np.asarray(self.mean, np.float64).tolist(), scale=float(self.scale))

    @classmethod
    def from_dict(cls, d: dict) -> "LatentMap":
        return cls(np.asarray(d["mean"], np.float64), float(d["scale"]))

    @classmethod
    def load(cls, path: Path) -> "LatentMap":
        with np.load(path) as f:
            return cls(f["mean"], float(f["scale"]))


# --------------------------------------------------------------------------------------------- scene geometry
def robust_box(cells: np.ndarray, occupied: np.ndarray, trim: float = 0.005, margin: int = 1) -> tuple[np.ndarray, np.ndarray, int]:
    """(lo, hi) inclusive cell bounds: per-axis [trim, 1-trim] quantiles of the occupied cells, widened by `margin`;
    and the floor cell (low quantile of the occupied cells' z)."""
    occ = cells[occupied] if occupied.any() else cells
    lo = np.floor(np.quantile(occ, trim, axis=0)).astype(np.int64)
    hi = np.ceil(np.quantile(occ, 1 - trim, axis=0)).astype(np.int64)
    return lo - margin, hi + margin, int(lo[2])


@dataclass
class Scene:
    """One scene's cells in box-relative coordinates, ready to tokenise."""
    cells: np.ndarray             # [N,3] int64 box-relative (>= 0)
    feats: np.ndarray             # [N,F] generator latent features (LatentMap applied)
    lo: np.ndarray                # [3] box lower corner, lattice cells
    shape: np.ndarray             # [3] box size in cells
    floor: int                    # floor cell z, box-relative
    cell: float                   # metres
    meta: dict = field(default_factory=dict)


def make_scene(coords32: np.ndarray, feats: np.ndarray, occupied: np.ndarray, meta: dict, trim: float = 0.005) -> Scene:
    lo, hi, floor = robust_box(coords32, occupied, trim, int(meta.get("dense_margin", 1)))
    inside = np.all((coords32 >= lo) & (coords32 <= hi), axis=1)
    return Scene(cells=coords32[inside] - lo, feats=feats[inside], lo=lo, shape=hi - lo + 1, floor=floor - int(lo[2]),
                 cell=float(meta["cell"]), meta=meta)


def block_grid(shape: np.ndarray, phase: np.ndarray) -> np.ndarray:
    return (shape + phase + 1) // 2


def tokenize(scene: Scene, phase=(0, 0, 0), window: tuple | None = None) -> dict:
    """Every 64 cm block of the box (or of `window` = (block lo, block shape)) as a token.
    Returns blocks [M,3] (block grid coords), feats [M,8,F] (0 for void cells), present [M,8] bool,
    pos [M,3] = (x, y metres from the box corner, height in metres above the floor) of the block centre."""
    p = np.asarray(phase, np.int64)
    grid = block_grid(scene.shape, p)
    wlo, wshape = (np.zeros(3, np.int64), grid) if window is None else (np.asarray(window[0]), np.asarray(window[1]))
    r = [np.arange(wlo[i], wlo[i] + wshape[i]) for i in range(3)]
    blocks = np.stack(np.meshgrid(*r, indexing="ij"), -1).reshape(-1, 3)
    M = len(blocks)
    shifted = scene.cells + p
    b = shifted // 2
    sub = ((shifted % 2) * np.array([4, 2, 1])).sum(1)
    rel = b - wlo
    ok = np.all((rel >= 0) & (rel < wshape), axis=1)
    flat = (rel[ok, 0] * wshape[1] + rel[ok, 1]) * wshape[2] + rel[ok, 2]
    F = scene.feats.shape[1]
    feats = np.zeros((M, 8, F), np.float16 if scene.feats.dtype == np.float16 else np.float32)
    present = np.zeros((M, 8), bool)
    feats[flat, sub[ok]] = scene.feats[ok]
    present[flat, sub[ok]] = True
    centre = ((2 * blocks + 1 - p) * scene.cell).astype(np.float64)   # metres from the box corner
    centre[:, 2] -= scene.floor * scene.cell                           # z: height above the floor
    return dict(blocks=blocks, feats=feats, present=present, pos=centre.astype(np.float32), phase=p, window_lo=wlo)


def token_array(tok: dict, dtype=np.float16) -> np.ndarray:
    """[M, 8F + 8]: the 8 cells' features (cell-major, sub order (x,y,z) bits), then the 8 presence flags (+-1).
    float16 on the host (full-dimension tokens are 8.2 KB each); the trainer casts to float32 on the GPU."""
    M = len(tok["feats"])
    out = np.empty((M, tok["feats"].shape[1] * tok["feats"].shape[2] + 8), dtype)
    out[:, :-8] = tok["feats"].reshape(M, -1)
    out[:, -8:] = np.where(tok["present"], 1.0, -1.0)
    return out


def detokenize(x: np.ndarray, blocks: np.ndarray, phase, lo: np.ndarray, F: int) -> tuple[np.ndarray, np.ndarray]:
    """Generated tokens [M, 8F + 8] -> (lattice cells [N,3], features [N,F]) of the cells whose flag > 0."""
    M = len(x)
    feats = x[:, : 8 * F].reshape(M, 8, F)
    keep = x[:, 8 * F:] > 0
    cells = 2 * blocks[:, None, :] + SUBS[None] - np.asarray(phase)[None, None]
    return cells[keep] + lo, feats[keep]


def crop_window(grid: np.ndarray, max_tokens: int, rng: np.random.Generator, occupancy: np.ndarray | None = None,
                tries: int = 4) -> tuple[np.ndarray, np.ndarray] | None:
    """A random xy window (full height; z cropped too only if a column alone exceeds the budget) with at most
    max_tokens blocks, the best of `tries` by `occupancy` (blocks [K,3] that hold present cells). None = no crop."""
    gx, gy, gz = (int(v) for v in grid)
    if gx * gy * gz <= max_tokens:
        return None
    wz = min(gz, max_tokens)
    area = max(1, max_tokens // wz)
    wx = int(np.clip(round(np.sqrt(area * gx / gy)), 1, gx))
    wy = int(np.clip(area // wx, 1, gy))
    wx = int(np.clip(area // wy, 1, gx))
    shape = np.array([wx, wy, wz])
    best, best_n = None, -1
    for _ in range(tries):
        lo = np.array([rng.integers(0, gx - wx + 1), rng.integers(0, gy - wy + 1), rng.integers(0, gz - wz + 1)])
        n = 0 if occupancy is None else int(np.all((occupancy >= lo) & (occupancy < lo + shape), axis=1).sum())
        if n > best_n:
            best, best_n = lo, n
    return best, shape


# --------------------------------------------------------------------------------------------- packed split store
def pack_split(npz_dir: str | Path, out: str | Path, lmap: LatentMap) -> dict:
    """Concatenate a split's exported npz files into memory-mapped arrays: cells.npy int32 [N,3], feats.npy float16
    [N,F] (LatentMap applied), occupied.npy bool [N]; latent_map.npz; index.json lists per source its row range and
    metadata."""
    npz_dir, out = Path(npz_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in npz_dir.glob("*.npz") if not f.name.endswith(".tmp.npz"))
    sizes = []
    for f in files:
        with np.load(f) as a:
            sizes.append(len(a["coords32"]))
    N = int(sum(sizes))
    cells = np.lib.format.open_memmap(out/"cells.npy", "w+", np.int32, (N, 3))
    feats = np.lib.format.open_memmap(out/"feats.npy", "w+", np.float16, (N, len(lmap.mean)))
    occupied = np.lib.format.open_memmap(out/"occupied.npy", "w+", bool, (N,))
    index, at = [], 0
    for f, n in zip(files, sizes):
        s = load_latents(f)
        cells[at:at + n] = s["coords32"]
        feats[at:at + n] = lmap.encode(s["z"]).astype(np.float16)
        occupied[at:at + n] = s["occ8"].any(1)
        index.append(dict(start=at, count=n, **{k: s["meta"][k] for k in ("source_id", "domain", "split", "cell", "dense_margin",
                                                                          "origin", "root_size")}))
        at += n
    for m in (cells, feats, occupied):
        m.flush()
    lmap.save(out/"latent_map.npz")
    info = dict(spec=dict(latent=len(lmap.mean)), sources=index, cells=N, npz_dir=str(npz_dir),
                latent_map=dict(scale=lmap.scale))
    (out/"index.json").write_text(json.dumps(info))
    return info


class PackedScenes:
    """A packed split (pack_split) opened read-only with memory maps."""

    def __init__(self, root: str | Path):
        root = Path(root)
        info = json.loads((root/"index.json").read_text())
        self.latent = int(info["spec"]["latent"])
        self.sources = info["sources"]
        self.map = LatentMap.load(root/"latent_map.npz")
        self.cells = np.load(root/"cells.npy", mmap_mode="r")
        self.feats = np.load(root/"feats.npy", mmap_mode="r")
        self.occupied = np.load(root/"occupied.npy", mmap_mode="r")

    def __len__(self) -> int:
        return len(self.sources)

    def scene(self, i: int, trim: float = 0.005) -> Scene:
        s = self.sources[i]
        a, n = s["start"], s["count"]
        return make_scene(np.asarray(self.cells[a:a + n], np.int64), np.asarray(self.feats[a:a + n]),
                          np.asarray(self.occupied[a:a + n]), s, trim)


# --------------------------------------------------------------------------------------------- training samples
@dataclass
class SampleConfig:
    max_tokens: int = 4096        # blocks per scene sample (crop above)
    random_phase: bool = True     # patch phase augmentation
    trim: float = 0.005
    crop_tries: int = 4


def sample_scene(store: PackedScenes, i: int, rng: np.random.Generator | None, cfg: SampleConfig,
                 phase=None, window=None) -> dict:
    """One scene sample. rng None = deterministic (phase 0 unless given, no crop unless `window`).
    Only the cells inside the (cropped) window have their features read from the memory map: full-dimension
    features are 1 KB per cell and a large scene holds up to ~500k cells."""
    s = store.sources[i]
    a, n = s["start"], s["count"]
    coords = np.asarray(store.cells[a:a + n], np.int64)
    lo, hi, floor = robust_box(coords, np.asarray(store.occupied[a:a + n]), cfg.trim, int(s.get("dense_margin", 1)))
    rows = np.flatnonzero(np.all((coords >= lo) & (coords <= hi), axis=1))
    rel = coords[rows] - lo
    shape = hi - lo + 1
    if phase is None:
        phase = rng.integers(0, 2, 3) if (rng is not None and cfg.random_phase) else np.zeros(3, np.int64)
    phase = np.asarray(phase, np.int64)
    blocks = (rel + phase) // 2
    if window is None and rng is not None:
        window = crop_window(block_grid(shape, phase), cfg.max_tokens, rng, np.unique(blocks, axis=0), cfg.crop_tries)
    if window is not None:
        wlo, wshape = np.asarray(window[0]), np.asarray(window[1])
        keep = np.all((blocks >= wlo) & (blocks < wlo + wshape), axis=1)
        rows, rel = rows[keep], rel[keep]
    feats = np.asarray(store.feats[a + rows]) if len(rows) else np.zeros((0, store.feats.shape[1]), np.float16)
    sc = Scene(cells=rel, feats=feats, lo=lo, shape=shape, floor=floor - int(lo[2]), cell=float(s["cell"]), meta=s)
    tok = tokenize(sc, phase, window)
    return dict(x0=token_array(tok), pos=tok["pos"], void=~tok["present"], blocks=tok["blocks"], phase=tok["phase"],
                lo=sc.lo, source_id=s["source_id"], domain=s["domain"], cell=sc.cell, origin=s["origin"],
                root_size=s["root_size"])


def collate(samples: list[dict]) -> dict:
    """Varlen packing: tokens of all samples concatenated in sample order; seq_counts [S]; `known` [N] marks
    context tokens (set by the trainer / sampler). Per-sample facts for decoding stay in `meta`."""
    pos = torch.from_numpy(np.concatenate([s["pos"] for s in samples]))
    return dict(x0=torch.from_numpy(np.concatenate([s["x0"] for s in samples])), pos=pos,
                seq_counts=torch.tensor([len(s["x0"]) for s in samples], dtype=torch.long),
                known=torch.zeros(len(pos), dtype=torch.bool),
                meta=[{k: s[k] for k in ("blocks", "phase", "lo", "source_id", "domain", "cell", "origin", "root_size")}
                      for s in samples])


def decode_sample(x0: np.ndarray, meta: dict, lmap: LatentMap, F: int) -> tuple[np.ndarray, np.ndarray]:
    """Generator tokens of one scene -> (lattice cells, VAE latents float16) for gaussiandit.vae.codec.decode_latents."""
    cells, f = detokenize(x0, meta["blocks"], meta["phase"], meta["lo"], F)
    return cells, lmap.decode(f).astype(np.float16)


class TokenBatches(torch.utils.data.IterableDataset):
    """Endless token-budget batches for one rank: scenes drawn uniformly with a per-(seed, rank, worker)
    generator, packed until the next scene would exceed `batch_tokens`."""

    def __init__(self, root: str | Path, batch_tokens: int, cfg: SampleConfig, seed: int, rank: int = 0):
        self.root, self.batch_tokens, self.cfg, self.seed, self.rank = root, batch_tokens, cfg, seed, rank

    def __iter__(self):
        store = PackedScenes(self.root)
        info = torch.utils.data.get_worker_info()
        wid = info.id if info else 0
        rng = np.random.default_rng([self.seed, self.rank, wid])
        p = None
        pending = None
        while True:
            batch, tokens = [], 0
            if pending is not None:
                batch.append(pending); tokens = len(pending["x0"]); pending = None
            while True:
                s = sample_scene(store, int(rng.choice(len(store), p=p)), rng, self.cfg)
                if batch and tokens + len(s["x0"]) > self.batch_tokens:
                    pending = s
                    break
                batch.append(s); tokens += len(s["x0"])
            yield collate(batch)

"""CPU side of one VAE visit: the unit's own (+ halo) Gaussians, its Chorus input, the dense 32 cm cells of its
occupied roots and the 1.28 m regions decoded down to Gaussians and rendered. Occupancy and slot targets are built on
the GPU from the own Gaussians (gaussiandit.vae.loss), so nothing here depends on the decoder's selections."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gaussiandit.data.store import SourceStore
from gaussiandit.data.units import Unit, halo_rows, unit_layout
from gaussiandit.vae.cameras import region_orbit
from gaussiandit.vae.chorus import chorus_input, chorus_shift
from gaussiandit.vae.model import DenseV3


@dataclass(frozen=True)
class VisitConfig:
    """Render supervision and Chorus input of a visit."""
    views_per_region: int = 2          # cameras per rendered 1.28 m region
    render_size: int = 128             # square renders, pixels
    fov_deg: float = 60.0
    elevation: tuple = (-20.0, 70.0)   # camera elevation range, degrees
    grid_size: float = 0.02            # Chorus input grid, metres
    max_grid_points: int = 1_600_000   # a unit above this Chorus input size is an error (manifests split units below it)

    @staticmethod
    def from_dict(d: dict) -> "VisitConfig":
        d = dict(d)
        if "elevation" in d:
            d["elevation"] = tuple(d["elevation"])
        return VisitConfig(**d)


def _key(c: np.ndarray) -> np.ndarray:
    c = c.astype(np.int64) + (1 << 20)
    return (c[:, 0] << 42) | (c[:, 1] << 21) | c[:, 2]


def dense_cells(nodes: dict, cell_depth: int, margin: int, rng: np.random.Generator | None = None,
                far_empty: float = 0.0) -> np.ndarray:
    """Occupied cells of `cell_depth` dilated by `margin` cells, kept inside the unit's occupied roots (whole empty
    roots of sparse, spread-out sources would otherwise dominate: up to 33.7M cells for one Hypersim unit), plus
    (with rng) `far_empty` x that many cells drawn from the rest of the occupied roots."""
    occ = nodes["gcoord"][(nodes["depth"] == cell_depth) & (nodes["count"] > 0)].astype(np.int64)
    roots = nodes["gcoord"][(nodes["depth"] == 0) & (nodes["count"] > 0)].astype(np.int64)
    rkeys = np.sort(_key(roots))
    r = np.arange(-margin, margin + 1)
    off = np.stack(np.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
    parts = []
    for a in range(0, len(occ), 200_000):                       # bounded memory on huge units
        c = (occ[a:a + 200_000, None] + off[None]).reshape(-1, 3)
        parts.append(np.unique(_key(c)))
    keys = np.unique(np.concatenate(parts)) if parts else np.zeros(0, np.int64)
    cells = _unkey(keys)
    inside = np.isin(_key(cells >> cell_depth), rkeys)
    cells, keys = cells[inside], keys[inside]
    if rng is not None and far_empty > 0 and len(roots):
        n = int(far_empty * len(cells)) + 1
        side = 1 << cell_depth
        pick = roots[rng.integers(0, len(roots), n)] * side + rng.integers(0, side, (n, 3))
        extra = pick[~np.isin(_key(pick), keys)]
        cells = np.concatenate([cells, np.unique(extra, axis=0)])
    return cells


def _unkey(k: np.ndarray) -> np.ndarray:
    m = (1 << 21) - 1
    return np.stack([(k >> 42) & m, (k >> 21) & m, k & m], -1).astype(np.int64) - (1 << 20)


def budget_cells(cells: np.ndarray, region_roots: np.ndarray, cell_depth: int, budget: int,
                 rng: np.random.Generator) -> np.ndarray:
    """Whole roots of cells within `budget`: the regions' roots and their 26 neighbours first, then random roots."""
    if len(cells) <= budget:
        return cells
    root = cells >> cell_depth
    rk = _key(root)
    uniq, inv, cnt = np.unique(rk, return_inverse=True, return_counts=True)
    r = np.arange(-1, 2)
    off = np.stack(np.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
    near = np.unique(_key((region_roots[:, None] + off[None]).reshape(-1, 3))) if len(region_roots) else np.zeros(0, np.int64)
    own = np.isin(uniq, _key(region_roots)) if len(region_roots) else np.zeros(len(uniq), bool)
    first = np.isin(uniq, near) & ~own
    order = np.concatenate([np.flatnonzero(own), rng.permutation(np.flatnonzero(first)),
                            rng.permutation(np.flatnonzero(~own & ~first))])
    total = np.cumsum(cnt[order])
    take = order[: max(int(own.sum()), int(np.searchsorted(total, budget, side="right")))]
    keep = np.zeros(len(uniq), bool)
    keep[take] = True
    return cells[keep[inv]]


def leaf_cells(nodes: dict, n_own: int, leaf_depth: int) -> np.ndarray:
    """Lattice coordinates of every own row's leaf (8 cm) node, from the store's own octree membership: recomputing
    cells from float32 means puts boundary Gaussians into the neighbouring cell (which may lie in an empty root)."""
    m = (nodes["depth"] == leaf_depth) & (nodes["count"] > 0)
    starts, counts, g = nodes["start"][m].astype(np.int64), nodes["count"][m].astype(np.int64), nodes["gcoord"][m]
    total = int(counts.sum())
    owner = np.repeat(np.arange(len(starts)), counts)
    rows = starts[owner] + (np.arange(total) - np.concatenate([[0], np.cumsum(counts)[:-1]])[owner])
    if total != n_own or len(np.unique(rows)) != n_own or (len(rows) and (rows.min() < 0 or rows.max() >= n_own)):
        raise ValueError("Leaf nodes do not partition the unit's own rows")
    out = np.empty((n_own, 3), np.int64)
    out[rows] = g[owner]
    return out


def build_visit(store: SourceStore, unit: Unit, rng: np.random.Generator, vc: VisitConfig, d: DenseV3,
                   *, deterministic: bool = False, render: bool = True) -> dict:
    own, nodes = unit_layout(store, unit)
    halo = halo_rows(store, list(unit.tiles), unit.roots)
    ctx_rows = np.concatenate([own, halo])
    g = store.gather(ctx_rows)
    data, inverse = chorus_input(g, store.arrays["row_ids"][ctx_rows], vc.grid_size)
    if len(data["feat"]) > vc.max_grid_points:
        raise ValueError(f"Chorus grid budget exceeded: {len(data['feat'])} > {vc.max_grid_points}")
    lat = store.lattice
    if lat.max_depth != d.cell_depth + 2:
        raise ValueError("The dense VAE expects 8 cm store leaves two levels below its cells")
    c8 = leaf_cells(nodes, len(own), lat.max_depth)
    regions = np.flatnonzero((nodes["depth"] == 1) & (nodes["count"] > 0))
    if deterministic:
        regions = regions[np.argsort(-nodes["count"][regions], kind="stable")]
    elif d.region_alpha > 0 and len(regions) and render:
        w = nodes["count"][regions].astype(np.float64) ** d.region_alpha
        regions = rng.choice(regions, size=min(len(regions), d.regions_per_visit), replace=False, p=w / w.sum())
    else:
        rng.shuffle(regions)
    regions = regions[: d.regions_per_visit] if render else regions[:0]
    if deterministic:
        coords32 = dense_cells(nodes, d.cell_depth, d.dense_margin)
    else:
        coords32 = dense_cells(nodes, d.cell_depth, d.dense_margin, rng, d.far_empty)
        roots = nodes["gcoord"][regions].astype(np.int64) >> 1 if len(regions) else np.zeros((0, 3), np.int64)
        coords32 = budget_cells(coords32, roots, d.cell_depth, d.cell_budget, rng)   # regions are depth-1 nodes
    specs = []
    for r in regions:
        center = lat.node_center(nodes["gcoord"][r], 1).astype(np.float64)
        size = float(lat.node_size(1))
        views, ks = region_orbit(center, size, rng, vc.views_per_region, vc.fov_deg, vc.elevation,
                                 vc.render_size)
        distance = 1.05 * size * np.sqrt(3) / 2 / np.sin(np.deg2rad(vc.fov_deg) / 2)
        specs.append(dict(region=nodes["gcoord"][r].astype(np.int64), target_start=int(nodes["start"][r]),
                          target_count=int(nodes["count"][r]), viewmats=views, intrinsics=ks, distance=distance,
                          depth=lat.max_depth))
    n_src = store.meta["rows"]
    rendered = sum(s["target_count"] for s in specs)
    record = dict(encoded=len(own) / n_src, render=rendered / n_src, render_views=float(len(specs) * vc.views_per_region),
                  nodes=float(len(coords32)), **{f"param_d{lat.max_depth}": rendered / n_src})
    return dict(gaussians=g, n_own=len(own), chorus=data, inverse=inverse, shift=chorus_shift(g["means"]),
                coords32=coords32, c8=c8, render=specs, record=record, origin=np.asarray(lat.origin, np.float64),
                root_size=float(lat.root_size))

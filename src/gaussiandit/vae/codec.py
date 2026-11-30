"""Encode scenes to latents and decode latents to Gaussians with a trained (frozen) VAE.

  load_vae(checkpoint)                     -> (model with EMA weights, VAEConfig, info)
  encode_source(model, cfg, row)           -> per 32 cm cell of the scene: lattice coords32, posterior mean z, 8 cm
                                              occupancy (what scripts/export_latents.py saves for the DiT)
  decode_latents(model, coords32, z, ...)  -> Gaussians decoded with the decoder's own structure predictions
  reconstruct_source(model, cfg, row)      -> encode + decode a whole scene (reconstruction evaluation)

Whole scenes are processed in Morton-ordered groups of whole 2.56 m roots (<= CHUNK_CELLS cells, scaled by GPU
memory) with a one-root halo of context; only the core roots of each group are kept, so the result does not depend
on the grouping beyond the halo.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from gaussiandit.data.store import SourceStore
from gaussiandit.data.units import source_units
from gaussiandit.utils import GAUSSIAN_KEYS
from gaussiandit.vae.attention import morton, pack3
from gaussiandit.vae.config import VAEConfig
from gaussiandit.vae.loss import (Geometry, chorus_chain, div, encoder_inputs, k_from_logits, select_children,
                                  to_device)
from gaussiandit.vae.model import DenseVAE, mem_scale
from gaussiandit.vae.visit import build_visit

CHUNK_CELLS = 60_000


def load_vae(checkpoint: str | Path, device, subfolder: str | None = None, revision: str | None = None
             ) -> tuple[DenseVAE, VAEConfig, dict]:
    """The VAE (eval mode, no gradients, EMA weights), its configuration and checkpoint facts.

    `checkpoint`: a Hugging Face Hub repo id or a local model directory (e.g. "GaussianDiT/GaussianVAE"; a GaussianDiT
    repo also works: its config names its VAE), or a training checkpoint (.pt) of gaussiandit.vae.trainer."""
    if str(checkpoint).endswith(".pt"):
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        cfg, update = VAEConfig.from_dict(ck["config"]), int(ck["update"])
        model = DenseVAE(cfg.chorus, cfg.dense, cfg.lattice.root_size).to(device)
        model.load_state_dict(ck["ema"], strict=True)
        model.eval().requires_grad_(False)
        del ck
    else:
        from gaussiandit.hub import CONFIG_NAME, has_file, resolve_file
        if subfolder is None:
            if has_file(checkpoint, CONFIG_NAME, "vae", revision):              # a model directory with its VAE inside
                subfolder = "vae"
            else:
                top = json.loads(resolve_file(checkpoint, CONFIG_NAME, None, revision).read_text())
                if top.get("model_type") == "gaussiandit":                     # a DiT repo: load the VAE it names
                    return load_vae(top["vae"], device)
        model = DenseVAE.from_pretrained(checkpoint, subfolder=subfolder, revision=revision, device=device)
        cfg, update = model.vae_config, model.update
    return model, cfg, dict(checkpoint=str(checkpoint), update=update)


def root_chunks(cells: torch.Tensor, budget: int = CHUNK_CELLS):
    """Split a unit's dense cells into spatially compact groups of whole roots (<= budget cells each, along a Morton
    curve over roots), each with a one-root halo for context. Yields (cells of core + halo, core root keys)."""
    root = div(cells, 8)
    rk = pack3(root)
    uniq, inv, cnt = torch.unique(rk, return_inverse=True, return_counts=True)
    if len(cells) <= budget:
        yield cells, uniq
        return
    first = torch.zeros(len(uniq), dtype=torch.long, device=cells.device).scatter_(0, inv, torch.arange(len(cells), device=cells.device))
    rc = root[first]
    order = torch.argsort(morton(rc - rc.min(0).values))
    groups, cur, tot = [], [], 0
    for i in order.tolist():
        if cur and tot + int(cnt[i]) > budget:
            groups.append(cur); cur, tot = [], 0
        cur.append(i); tot += int(cnt[i])
    groups.append(cur)
    r = torch.arange(-1, 2, device=cells.device)
    off = torch.stack(torch.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
    for gidx in groups:
        core = torch.tensor(gidx, device=cells.device)
        near = torch.unique(pack3((rc[core][:, None] + off[None]).reshape(-1, 3)))
        take = torch.isin(uniq, near)
        yield cells[take[inv]], uniq[core]

MAX8, MAX2 = 400_000, 1_200_000     # token ceilings per decoded chunk (true data: ~15 x 8 cm per 32 cm cell, ~11 x 2 cm per 8 cm)


def capped(logits: torch.Tensor, threshold: float, cap: int) -> tuple[torch.Tensor, bool]:
    """Children above threshold; if more than `cap`, the `cap` highest logits among them (an over-predicting decoder,
    e.g. early in training or on off-distribution latents, must not blow up the next stage)."""
    sel = logits.float() > threshold
    if int(sel.sum()) <= cap:
        return sel, False
    flat = logits.float().flatten().masked_fill(~sel.flatten(), float("-inf"))
    keep = torch.zeros_like(flat, dtype=torch.bool)
    keep[torch.topk(flat, cap).indices] = True
    return keep.view_as(sel), True


@torch.no_grad()
def decode_cells(model: DenseVAE, geo: Geometry, z: torch.Tensor, pos32: torch.Tensor, threshold: float | None = None,
                 stats: dict | None = None):
    """Full decode of one unit from z with the decoder's own selections. Returns active Gaussians (flat) and the
    selected 8 cm / 2 cm coordinates."""
    dec = model.decoder
    H, logit8 = dec.stage32(z, geo.coords32, pos32)
    t8 = model.dense.threshold8 if threshold is None else threshold
    t2 = model.dense.threshold2 if threshold is None else threshold
    s = mem_scale(z.device)
    sel8, hit8 = capped(logit8, t8, int(MAX8 * s))
    p32, sub8, c8 = select_children(sel8, geo.coords32)
    empty = {k: torch.zeros(0, *s, device=z.device) for k, s in
             dict(means=(3,), colors=(3,), opacities=(), quats=(4,), scales=(3,)).items()}
    empty["cell2"] = torch.zeros(0, 3, dtype=torch.long, device=z.device)
    if not len(c8):
        return empty, c8, c8
    pos8 = geo.pos(c8, geo.s8)
    s8, logit2 = dec.stage8(H, geo.coords32, p32, sub8, c8, pos8, pos32)
    sel2, hit2 = capped(logit2, t2, int(MAX2 * s))
    if stats is not None:
        stats["cap_hits"] = stats.get("cap_hits", 0) + int(hit8) + int(hit2)
    p8, sub2, c2 = select_children(sel2, c8)
    if not len(c2):
        return empty, c8, c2
    pos2 = geo.pos(c2, geo.s2)
    s2, logitk = dec.stage2(s8, c8, p8, sub2, c2, pos2, pos8)
    K = k_from_logits(logitk)
    pred, active = dec.gaussians(s2, c2, pos2, geo.centre(c2, geo.s2), geo.s2, K)
    out = {k: v[active].float() for k, v in pred.items()}
    out["cell2"] = c2[:, None].expand(-1, active.shape[1], -1)[active]
    return out, c8, c2


@torch.no_grad()
def encode_source(model: DenseVAE, cfg: VAEConfig, row: dict, device) -> dict:
    """Clean posterior mean of every dense cell of every unit of one source (one entry per cell, units disjoint)."""
    d = model.dense
    store = SourceStore(row["store"])
    out = dict(coords32=[], z=[], occ8=[])
    budget = int(CHUNK_CELLS * mem_scale(device))
    for unit in source_units(row):
        v = build_visit(store, unit, np.random.default_rng(0), cfg.visit, d, deterministic=True, render=False)
        if not len(v["coords32"]):
            continue
        b = to_device(v, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.device(device).type == "cuda"):
            chain = chorus_chain(model, b, frozen=True)
            for cells, core in root_chunks(b["coords32"], budget):
                bc = dict(b, coords32=cells)
                geo = Geometry(bc, d)
                enc = encoder_inputs(model, bc, geo, frozen=True, chain=chain)
                mu = model.encoder(enc).float()
                in_core = torch.isin(pack3(div(cells, 8)), core)
                out["coords32"].append(cells[in_core].int().cpu())
                out["z"].append(mu[in_core].half().cpu())
                out["occ8"].append(geo.occ8()[in_core].cpu())
                del enc, geo, mu
        del b, chain
    if not out["z"]:
        return dict(coords32=np.zeros((0, 3), np.int32), z=np.zeros((0, d.latent), np.float16),
                    occ8=np.zeros((0, 8), np.uint8), duplicates=0)
    c = torch.cat(out["coords32"]).numpy()
    z = torch.cat(out["z"]).numpy()
    o = np.packbits(torch.cat(out["occ8"]).numpy(), axis=1)
    _, first = np.unique(c, axis=0, return_index=True)     # units are disjoint; guard anyway (first encode wins)
    first = np.sort(first)
    return dict(coords32=c[first], z=z[first], occ8=o[first], duplicates=int(len(c) - len(first)))


def _fake_batch(coords32: torch.Tensor, origin, root_size: float, device) -> dict:
    """The minimum of a visit that Geometry needs when there are no source Gaussians (generated scenes)."""
    g = dict(means=torch.zeros(0, 3, device=device), opacities=torch.zeros(0, device=device))
    return dict(g=g, n_own=0, origin=torch.as_tensor(np.asarray(origin, np.float64), device=device),
                coords32=coords32, c8=torch.zeros(0, 3, dtype=torch.long, device=device), root_size=float(root_size))


def _root_groups(c: torch.Tensor, budget: int):
    """Roots of the cells, Morton-ordered groups of whole roots with <= budget cells (as root_chunks)."""
    root = div(c, 8)
    uniq, inv, cnt = torch.unique(pack3(root), return_inverse=True, return_counts=True)
    first = torch.zeros(len(uniq), dtype=torch.long, device=c.device).scatter_(0, inv, torch.arange(len(c), device=c.device))
    rc = root[first]
    order = torch.argsort(morton(rc - rc.min(0).values)).tolist()
    groups, cur, tot = [], [], 0
    for i in order:
        if cur and tot + int(cnt[i]) > budget:
            groups.append(cur); cur, tot = [], 0
        cur.append(i); tot += int(cnt[i])
    groups.append(cur)
    return uniq, inv, rc, groups


@torch.no_grad()
def decode_latents(model: DenseVAE, coords32, z, origin, root_size: float, device, threshold: float | None = None,
                   budget: int | None = None) -> dict:
    """Gaussians (store frame, float32) decoded from cells + latents with the decoder's own selections, in compact
    whole-root chunks with a one-root halo of context (the validation protocol, without unit boundaries). A chunk that
    runs out of GPU memory is split in two (Morton halves) and retried, down to single roots."""
    d = model.dense
    c = torch.as_tensor(np.asarray(coords32), device=device).long()
    zz = torch.as_tensor(np.asarray(z), device=device)
    if zz.device.type == "cuda":
        zz = zz.to(torch.bfloat16)
    parts = {k: [] for k in GAUSSIAN_KEYS}
    stats = {"oom_splits": 0}
    if not len(c):
        out = {k: torch.zeros(0, *s, device=device) for k, s in
               dict(means=(3,), colors=(3,), opacities=(), quats=(4,), scales=(3,)).items()}
        out.update(cap_hits=0, oom_splits=0)
        return out
    keys = pack3(c)
    order = torch.argsort(keys)
    sk = keys[order]
    uniq, inv, rc, groups = _root_groups(c, budget or int(CHUNK_CELLS * mem_scale(device)))
    r = torch.arange(-1, 2, device=c.device)
    off = torch.stack(torch.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)

    def run(group: list):
        core_idx = torch.tensor(group, device=c.device)
        near = torch.unique(pack3((rc[core_idx][:, None] + off[None]).reshape(-1, 3)))
        cells = c[torch.isin(uniq, near)[inv]]
        core = uniq[core_idx]
        row = order[torch.searchsorted(sk, pack3(cells))]
        geo = Geometry(_fake_batch(cells, origin, root_size, device), d)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.device(device).type == "cuda"):
            g, _, _ = decode_cells(model, geo, zz[row], geo.pos(cells, geo.cell), threshold=threshold, stats=stats)
        keep = torch.isin(pack3(div(g["cell2"], geo.per_root)), core)
        return {key: g[key][keep].float() for key in GAUSSIAN_KEYS}

    stack = list(reversed(groups))
    while stack:
        group = stack.pop()
        try:
            out = run(group)
        except torch.cuda.OutOfMemoryError:
            if len(group) == 1:
                raise
            torch.cuda.empty_cache()
            stats["oom_splits"] += 1
            h = len(group) // 2
            stack += [group[h:], group[:h]]
            continue
        for key in GAUSSIAN_KEYS:
            parts[key].append(out[key])
    out = {key: torch.cat(v) for key, v in parts.items()}
    out["cap_hits"] = stats.get("cap_hits", 0)
    out["oom_splits"] = stats["oom_splits"]
    return out


@torch.no_grad()
def reconstruct_source(model: DenseVAE, cfg: VAEConfig, row: dict, device) -> dict:
    """Encode (posterior mean) and decode a whole scene, unit by unit; Gaussians in the store frame (float32, CPU)."""
    d = model.dense
    store = SourceStore(row["store"])
    parts = {key: [] for key in GAUSSIAN_KEYS}
    for unit in source_units(row):
        v = build_visit(store, unit, np.random.default_rng(0), cfg.visit, d, deterministic=True, render=False)
        if not len(v["coords32"]):
            continue
        b = to_device(v, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.device(device).type == "cuda"):
            chain = chorus_chain(model, b, frozen=True)
            for cells, core in root_chunks(b["coords32"], int(CHUNK_CELLS * mem_scale(device))):
                bc = dict(b, coords32=cells)
                geo = Geometry(bc, d)
                enc = encoder_inputs(model, bc, geo, frozen=True, chain=chain)
                mu = model.encoder(enc)
                g, _, _ = decode_cells(model, geo, mu, enc["pos32"])
                keep = torch.isin(pack3(div(g["cell2"], geo.per_root)), core)
                for key in GAUSSIAN_KEYS:
                    parts[key].append(g[key][keep].float().cpu())
                del enc, geo
        del b, chain
    return {key: torch.cat(v) if v else torch.zeros(0) for key, v in parts.items()}


def save_latents(path: Path, arr: dict, row: dict, split: str, cfg: VAEConfig, info: dict) -> None:
    """One scene's latents (npz): coords32 int32 [N,3] (global lattice), z float16 [N,512], occ8 uint8 [N,8]
    (np.packbits of the 64 true 8 cm occupancy bits), meta (JSON)."""
    d, lat = cfg.dense, cfg.lattice
    meta = dict(domain=row["domain"], source_id=row["source_id"], split=split, origin=[float(x) for x in lat.origin],
                root_size=float(lat.root_size), cell=float(lat.root_size) / 2 ** d.cell_depth, cell_depth=d.cell_depth,
                dense_margin=d.dense_margin, latent=d.latent, duplicates=arr["duplicates"], **info)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, coords32=arr["coords32"], z=arr["z"], occ8=arr["occ8"], meta=np.array(json.dumps(meta)))
    tmp.replace(path)


def load_latents(path: str | Path, z: bool = True) -> dict:
    with np.load(path) as f:
        out = dict(coords32=f["coords32"].astype(np.int64), occ8=np.unpackbits(f["occ8"], axis=1).astype(bool),
                   meta=json.loads(str(f["meta"])))
        if z:
            out["z"] = f["z"]
    return out

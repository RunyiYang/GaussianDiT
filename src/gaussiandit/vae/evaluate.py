"""Reconstruction metrics of the VAE on held-out scenes (the validation protocol of the trainer).

Per scene (evaluate_source): encode + decode every unit with the decoder's own structure predictions, then
  * region metrics: the 32 largest 1.28 m regions, each rendered in isolation from 2 region-orbit cameras (128 px),
    decoded vs source (PSNR / SSIM / LPIPS / edge / depth / alpha, masked to rendered pixels);
  * scene metrics: 8 eye-height interior views (384 x 288, chosen once on the source scene and cached), whole decoded
    scene vs whole source scene, unmasked;
  * structure: 8 cm / fine occupancy IoU, precision and recall against the source.
aggregate() averages per domain (source-macro) and over domains (domain-macro).

The paper's reconstruction table uses scripts/eval_vae.py (whole-scene decodes of the 934 test scenes, scored with
the protocol shared with the baselines); these metrics are the training-time validation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from gaussiandit.data.store import SourceStore
from gaussiandit.utils import GAUSSIAN_KEYS as KEYS
from gaussiandit.vae.attention import pack3
from gaussiandit.vae.cameras import look_at, region_orbit
from gaussiandit.vae.codec import CHUNK_CELLS, decode_cells, root_chunks
from gaussiandit.vae.loss import Geometry, chorus_chain, div, encoder_inputs, lookup, to_device
from gaussiandit.vae.model import mem_scale
from gaussiandit.vae.render import render, sobel, ssim
from gaussiandit.vae.visit import build_visit

SCENE_PROTOCOL = "gaussiandit.scene_views.v1"


def _seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "little")


def render_sets(sets: list[dict], views: torch.Tensor, ks: torch.Tensor, width: int, height: int,
                budget: int = 8_000_000):
    """Render each Gaussian set with its own cameras; batches similar sizes with padding."""
    order = sorted(range(len(sets)), key=lambda i: len(sets[i]["means"]))
    out = [None] * len(sets)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and (j - i + 1) * max(1, len(sets[order[j]]["means"])) <= budget:
            j += 1
        idx = order[i:j]
        i = j
        n = max(1, max(len(sets[k]["means"]) for k in idx))
        stacked = {}
        for key in KEYS:
            rows = []
            for k in idx:
                x = sets[k][key]
                pad = n - len(x)
                if pad:
                    f = x.new_zeros(pad, *x.shape[1:])
                    if key == "quats":
                        f[:, 0] = 1
                    if key == "scales":
                        f += 1e-4
                    x = torch.cat([x, f])
                rows.append(x)
            stacked[key] = torch.stack(rows)
        from gsplat import rasterization
        o, a, _ = rasterization(means=stacked["means"].float(), quats=stacked["quats"].float(),
                                scales=stacked["scales"].float(), opacities=stacked["opacities"].float(),
                                colors=stacked["colors"].float(), viewmats=views[idx].float(), Ks=ks[idx].float(),
                                width=width, height=height, packed=False, near_plane=0.01, far_plane=1000.0,
                                eps2d=0.3, render_mode="RGB+ED", rasterize_mode="classic")
        for local, k in enumerate(idx):
            out[k] = (o[local, ..., :3], o[local, ..., 3], a[local, ..., 0])
    return out


class Metrics:
    """PSNR, SSIM, LPIPS (AlexNet), edge error, relative depth error and alpha error per view."""

    def __init__(self, device):
        import lpips
        self.lpips = lpips.LPIPS(net="alex", verbose=False).to(device).eval().requires_grad_(False)

    def __call__(self, pr, pd, pa, tr, td, ta, masked: bool) -> dict:
        """pr,tr [V,H,W,3]; depth/alpha [V,H,W]. Per-view metric arrays."""
        support = (ta > 0.02) | (pa > 0.02)
        if masked:
            n = support.sum((1, 2)).clamp_min(1)
            mse = ((pr - tr).square().mean(-1) * support).sum((1, 2)) / n
        else:
            mse = (pr - tr).square().mean((1, 2, 3))
        psnr = -10 * torch.log10(mse.clamp_min(1e-10))
        s = ssim(pr.clamp(0, 1), tr)
        lp = self.lpips(pr.clamp(0, 1).permute(0, 3, 1, 2) * 2 - 1, tr.permute(0, 3, 1, 2) * 2 - 1).flatten()
        et, ep = sobel(tr), sobel(pr.clamp(0, 1))
        em = et > 0.05
        edge = ((ep - et).abs() * em).sum((1, 2)) / (et * em).sum((1, 2)).clamp_min(1e-6)
        both = (ta > 0.5) & (pa > 0.5)
        dtv, dpv = td, pd   # gsplat "ED" depth is already alpha-normalized
        depth = ((dpv - dtv).abs() / dtv.clamp_min(1e-3) * both).sum((1, 2)) / both.sum((1, 2)).clamp_min(1)
        alpha = ((pa - ta).abs() * support).sum((1, 2)) / support.sum((1, 2)).clamp_min(1)
        valid_depth = both.sum((1, 2)) > 0
        return dict(psnr=psnr, ssim=s, lpips=lp, edge=edge, depth=torch.where(valid_depth, depth, torch.nan),
                    alpha=alpha)


def scene_views(store: SourceStore, g: dict, width: int, height: int, n_views: int, cache: Path, device) -> dict:
    """Constructed eye-height views validated on the SOURCE render; cached for all checkpoints."""
    f = cache/f"{store.meta['source_id']}.json"
    if f.exists():
        return json.loads(f.read_text())
    m = g["means"]
    z = m[:, 2].float()
    zf, zc = torch.quantile(z[::max(1, len(z) // 200000)], torch.tensor([0.02, 0.98], device=device)).tolist()
    eye = zf + min(1.5, 0.6 * (zc - zf))
    xy = m[::max(1, len(m) // 200000), :2].float()
    lo = torch.quantile(xy, 0.05, dim=0).tolist()
    hi = torch.quantile(xy, 0.95, dim=0).tolist()
    ext = max(hi[0] - lo[0], hi[1] - lo[1])
    grid = 1 if ext < 6 else (2 if ext < 12 else 3)
    xs = [lo[0] + (hi[0] - lo[0]) * (i + 0.5) / grid for i in range(grid)]
    ys = [lo[1] + (hi[1] - lo[1]) * (i + 0.5) / grid for i in range(grid)]
    cands = []
    for x in xs:
        for y in ys:
            for yaw in range(0, 360, 45):
                a = np.deg2rad(yaw)
                pos = np.array([x, y, eye])
                tgt = pos + np.array([np.cos(a), np.sin(a), -np.tan(np.deg2rad(10))])
                cands.append(("interior", look_at(pos, tgt), 90.0))
    low_w, low_h = 96, 72
    def coverage(cs):
        v = torch.as_tensor(np.stack([c[1] for c in cs]), device=device, dtype=torch.float32)
        k = torch.as_tensor(np.stack([_k(low_w, low_h, c[2]) for c in cs]), device=device, dtype=torch.float32)
        from gsplat import rasterization
        o, a, _ = rasterization(means=g["means"], quats=g["quats"], scales=g["scales"], opacities=g["opacities"],
                                colors=g["colors"], viewmats=v, Ks=k, width=low_w, height=low_h, packed=True,
                                near_plane=0.01, far_plane=1000.0, eps2d=0.3, render_mode="RGB+ED")
        al = a[..., 0]
        d = (o[..., 3] / al.clamp_min(1e-4))
        cov = (al > 0.5).float().mean((1, 2))
        med = torch.stack([d[i][al[i] > 0.5].median() if (al[i] > 0.5).any() else d.new_tensor(0.) for i in range(len(cs))])
        return cov.tolist(), med.tolist()
    cov, med = coverage(cands)
    ok = [i for i in range(len(cands)) if cov[i] >= 0.7 and med[i] >= 0.5]
    ok.sort(key=lambda i: (-cov[i], i))
    # Spread the chosen views over positions/yaws deterministically.
    chosen = ok[::max(1, len(ok) // n_views)][:n_views]
    if len(chosen) < 2:
        c = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (zf + zc) / 2])
        diag = float(np.linalg.norm([hi[0] - lo[0], hi[1] - lo[1], zc - zf]))
        dist = 0.6 * diag / np.tan(np.deg2rad(30)) + 0.5
        over = []
        for az in range(45, 360, 90):
            e, a = np.deg2rad(50), np.deg2rad(az)
            pos = c + dist * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
            over.append(("overview", look_at(pos, c), 60.0))
        oc, om = coverage(over)
        cands += over
        chosen += [len(cands) - len(over) + i for i in range(len(over)) if oc[i] >= 0.2][: n_views - len(chosen)]
        cov += oc
        med += om
    views = dict(protocol=SCENE_PROTOCOL, width=width, height=height, kinds=[cands[i][0] for i in chosen],
                 viewmats=[cands[i][1].tolist() for i in chosen], fov=[cands[i][2] for i in chosen],
                 source_coverage=[cov[i] for i in chosen], candidates=len(cands))
    cache.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(views))
    tmp.replace(f)
    return views


def _k(w, h, fov_x):
    fx = (w / 2) / np.tan(np.deg2rad(fov_x) / 2)
    return np.array([[fx, 0, w / 2], [0, fx, h / 2], [0, 0, 1]], np.float32)


def _key_pr(pred: torch.Tensor, true: torch.Tensor) -> tuple[float, float]:
    kp, kt = torch.unique(pack3(pred)), torch.unique(pack3(true))
    tp = int((lookup(kp, kt) >= 0).sum()) if len(kp) and len(kt) else 0
    return tp / max(1, len(kp)), tp / max(1, len(kt))


def _key_iou(a: torch.Tensor, b: torch.Tensor) -> float:
    ka, kb = torch.unique(pack3(a)), torch.unique(pack3(b))
    inter = int((lookup(ka, kb) >= 0).sum()) if len(ka) and len(kb) else 0
    return inter / max(1, len(ka) + len(kb) - inter)


@torch.no_grad()
def evaluate_source(model, cfg, row: dict, units: list, metrics: "Metrics", device, cache: Path, *,
                    region_views: int = 32, scene: bool = True) -> dict:
    """Metrics of one scene (see the module docstring). `units`: gaussiandit.data.units.source_units(row)."""
    lat = cfg.lattice
    d = model.dense
    store = SourceStore(row["store"])
    fields = (*KEYS, "cell2")
    dec = {k: [] for k in fields}
    occ = dict(p8=[], t8=[], p2=[], t2=[])
    zs = []
    caps = {}
    per_region = None
    for unit in units:
        v = build_visit(store, unit, np.random.default_rng(0), cfg.visit, d, deterministic=True, render=False)
        b = to_device(v, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            chain = chorus_chain(model, b, frozen=True)
            for cells, core in root_chunks(b["coords32"], int(CHUNK_CELLS * mem_scale(device))):
                bc = dict(b, coords32=cells)
                geo = Geometry(bc, d)
                enc = encoder_inputs(model, bc, geo, frozen=True, chain=chain)
                mu = model.encoder(enc)
                in_core = torch.isin(pack3(div(cells, 8)), core)
                zs.append(mu[in_core].float())
                g, c8, c2 = decode_cells(model, geo, mu, enc["pos32"], stats=caps)
                keep = torch.isin(pack3(div(g["cell2"], geo.per_root)), core)
                for k in fields:
                    dec[k].append(g[k][keep])
                occ["p8"].append(c8[torch.isin(pack3(div(c8, 32)), core)])
                occ["p2"].append(c2[torch.isin(pack3(div(c2, geo.per_root)), core)])
                tc = torch.isin(pack3(div(geo.c8, 32)), core) & geo.eff
                occ["t8"].append(geo.c8[tc]); occ["t2"].append(geo.c2[tc])
                per_region = geo.per_region
                del enc, geo
        del b, chain
    dec = {k: torch.cat(v) if v else torch.zeros(0, device=device) for k, v in dec.items()}
    result = dict(source_id=row["source_id"], domain=row["domain"], source_gaussians=int(store.meta["rows"]))
    z = torch.cat(zs)
    result["z_rms"] = float(z.square().mean().sqrt())
    result["cells32"] = float(len(z))
    result["decode_cap_hits"] = float(caps.get("cap_hits", 0))
    for lvl in ("8", "2"):
        p, t = torch.cat(occ["p" + lvl]), torch.cat(occ["t" + lvl])
        result[f"occ{lvl}_iou"] = _key_iou(p, t) if len(p) or len(t) else 1.0
        result.update(zip((f"occ{lvl}_precision", f"occ{lvl}_recall"), _key_pr(p, t)))
    result["decoded_gaussians"] = float(len(dec["opacities"]))
    src = {k: torch.as_tensor(v, device=device) for k, v in store.gather(np.arange(store.meta["rows"])).items()}
    # Region views: depth-1 regions, largest first, fixed per-source seeds.
    regs = []
    for t in range(store.num_tiles):
        n = store.tile_nodes(t)
        m = (n["depth"] == 1) & (n["count"] > 0)
        for gc, s, c in zip(n["gcoord"][m], n["start"][m], n["count"][m]):
            regs.append((int(c), tuple(int(x) for x in gc), int(s)))
    regs.sort(key=lambda x: (-x[0], x[1]))
    regs = regs[:region_views]
    if regs and per_region is not None:
        rv, rk = [], []
        for c, gc, s in regs:
            rng = np.random.default_rng(_seed("region", row["source_id"], gc))
            vv, kk = region_orbit(lat.node_center(np.asarray(gc), 1), float(lat.node_size(1)), rng, 2,
                                  cfg.visit.fov_deg, cfg.visit.elevation, cfg.visit.render_size)
            rv.append(vv)
            rk.append(kk)
        views = torch.as_tensor(np.stack(rv), device=device)
        ks = torch.as_tensor(np.stack(rk), device=device)
        size = cfg.visit.render_size
        targets = render_sets([{k: src[k][s:s + c] for k in KEYS} for c, gc, s in regs], views, ks, size, size)
        anc = div(dec["cell2"].long(), per_region) if len(dec["cell2"]) else torch.zeros(0, 3, dtype=torch.long, device=device)
        sets = []
        for c, gc, s in regs:
            sel = (anc == torch.as_tensor(gc, device=device)).all(-1)
            sets.append({k: dec[k][sel] for k in KEYS})
        preds = render_sets(sets, views, ks, size, size)
        per = [metrics(p[0], p[1], p[2], t[0], t[1], t[2], masked=True) for p, t in zip(preds, targets)]
        for key in per[0]:
            vals = torch.cat([x[key].flatten() for x in per])
            result[f"region_{key}"] = float(torch.nanmean(vals))
    if scene:
        w, h = cfg.validation.scene_size
        sv = scene_views(store, src, w, h, cfg.validation.scene_views_per_source, cache, device)
        if sv["viewmats"]:
            vm = torch.as_tensor(np.array(sv["viewmats"]), device=device, dtype=torch.float32)
            k = torch.as_tensor(np.stack([_k(w, h, f) for f in sv["fov"]]), device=device)
            tr = render(src, vm, k, w, h)
            pr = render(dec, vm, k, w, h)
            for key, val in metrics(pr[0], pr[1], pr[2], tr[0], tr[1], tr[2], masked=False).items():
                result[f"scene_{key}"] = float(torch.nanmean(val))
        result["scene_views"] = len(sv["viewmats"])
    result["region_views"] = 2 * len(regs)
    return result


def aggregate(results: list[dict]) -> dict:
    """Source-macro per domain, domain-macro overall, lower tails; failures counted."""
    ok = [r for r in results if "error" not in r]
    keys = sorted({k for r in ok for k, v in r.items() if isinstance(v, float)})
    per_domain = {}
    for dom in sorted({r["domain"] for r in results}):
        rs = [r for r in ok if r["domain"] == dom]
        out = dict(sources=len(rs), failures=sum(1 for r in results if r["domain"] == dom and "error" in r))
        for k in keys:
            vals = np.array([r[k] for r in rs if k in r and np.isfinite(r[k])])
            if len(vals):
                out[k] = float(vals.mean())
                out[k + "_p10"] = float(np.percentile(vals, 10))
                out[k + "_p90"] = float(np.percentile(vals, 90))
        per_domain[dom] = out
    macro = {}
    for k in keys:
        vals = [d[k] for d in per_domain.values() if k in d]
        if vals:
            macro[k] = float(np.mean(vals))
    return dict(per_domain=per_domain, macro=macro, sources=len(results), failures=len(results) - len(ok))

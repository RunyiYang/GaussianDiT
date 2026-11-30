"""GPU forward of one VAE training visit: geometry tables, encoder inputs, targets, teacher-forced decode, losses.

Coordinates: integer lattice coordinates at 32 cm / 8 cm / the decoder's fine level (`c32`, `c8`, `c2`: 4 cm for the
released fine_factor 2; the encoder always aggregates raw Gaussians in 2 cm cells, `ce`), metres in the store frame
for Gaussians, and RoPE positions in metres relative to the visit's dense-grid corner. Source Gaussians are encoder
input and targets only; the decoder sees z and the cell coordinates it selected.

Objective (`visit_loss`): BCE on 8 cm and fine occupancy, BCE on the per-cell Gaussian count K, a slot-assignment
loss of every decoded Gaussian against moment-matched targets of the source Gaussians (all attributes), and after the
structure stage a render loss (L1 + DSSIM + alpha + depth) of every decoded region against the source region.
"""
from __future__ import annotations

import contextlib
import itertools

import numpy as np
import torch
from torch.nn import functional as F

from gaussiandit.vae.attention import pack3
from gaussiandit.vae.model import DenseV3, DenseVAE, DiagonalGaussian, mem_scale
from gaussiandit.vae.render import RenderLoss, merge_targets, relcov, render_regions
from gaussiandit.utils import covariance

def _sub(f: int) -> torch.Tensor:
    r = torch.arange(f)
    return torch.stack(torch.meshgrid(r, r, r, indexing="ij"), -1).reshape(f ** 3, 3)   # child index -> offset


SUBS = {f: _sub(f) for f in (2, 4)}


def to_device(batch: dict, device) -> dict:
    t = lambda x, dt=None: torch.as_tensor(x, device=device, dtype=dt)
    g = {k: t(v, torch.float32) for k, v in batch["gaussians"].items()}
    return dict(g=g, n_own=int(batch["n_own"]), chorus={k: t(v) for k, v in batch["chorus"].items()},
                inverse=t(batch["inverse"], torch.long), shift=t(batch["shift"], torch.float64),
                coords32=t(batch["coords32"], torch.long), c8=t(batch["c8"], torch.long),
                origin=t(batch["origin"], torch.float64),
                root_size=float(batch["root_size"]),
                render=[dict(region=t(r["region"], torch.long), start=r["target_start"], count=r["target_count"],
                             depth=r["depth"], viewmats=t(r["viewmats"], torch.float32),
                             intrinsics=t(r["intrinsics"], torch.float32),
                             distance=t(r["distance"], torch.float32)) for r in batch["render"]])


def lookup(keys: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    """Row of each query key in `keys` (unsorted, unique), -1 if absent."""
    sk, si = torch.sort(keys)
    pos = torch.searchsorted(sk, query).clamp_max(max(len(sk) - 1, 0))
    hit = sk[pos] == query if len(sk) else torch.zeros_like(query, dtype=torch.bool)
    return torch.where(hit, si[pos], torch.full_like(query, -1))


def div(c: torch.Tensor, n: int) -> torch.Tensor:
    return torch.div(c, n, rounding_mode="floor")


def sub_index(child: torch.Tensor, parent: torch.Tensor, f: int = 4) -> torch.Tensor:
    o = child - parent * f
    return ((o[..., 0] * f + o[..., 1]) * f + o[..., 2]).long()


class Geometry:
    """Lattice tables of one visit (own Gaussians -> 2 cm / 8 cm / 32 cm cells, dense cells, positions)."""

    def __init__(self, b: dict, d: DenseV3):
        self.cell = b["root_size"] / 2 ** d.cell_depth
        self.f = d.fine_factor
        self.s8 = self.cell / 4
        self.s2 = self.s8 / self.f                          # decoder fine cells (2 cm for f=4, 4 cm for f=2)
        self.se = self.cell / 16                             # encoder 2 cm cells (raw-Gaussian aggregation)
        self.per_region = round(b["root_size"] / 2 / self.s2)   # fine cells per 1.28 m region edge
        self.per_root = 2 * self.per_region
        n = b["n_own"]
        self.origin = b["origin"]
        self.coords32 = b["coords32"]
        self.base = (self.coords32.min(0).values.double() * self.cell)
        self.key32 = pack3(self.coords32)
        # Leaf (8 cm) cells come from the store's octree; the 2 cm cell is taken inside it (clamped), so boundary
        # Gaussians stay in the cells the store assigned them to. Own rows outside the visit's cells (a training
        # visit keeps a cell budget) are left out of encoding and targets: `sel` indexes the kept own rows.
        c8 = b["c8"]
        idx = lookup(self.key32, pack3(div(c8, 4)))
        self.sel = torch.nonzero(idx >= 0).flatten()
        self.idx32 = idx[self.sel]
        self.c8 = c8[self.sel]
        self.c32 = div(self.c8, 4)
        x = b["g"]["means"][:n][self.sel].double()
        raw = torch.floor((x - self.origin) / self.s2).long()
        self.c2 = self.c8 * self.f + (raw - self.c8 * self.f).clamp(0, self.f - 1)
        raw = torch.floor((x - self.origin) / self.se).long()
        self.ce = self.c8 * 4 + (raw - self.c8 * 4).clamp(0, 3)
        self.eff = b["g"]["opacities"][:n][self.sel] >= d.eff_opacity
        self.x = x

    def pos(self, c: torch.Tensor, size: float) -> torch.Tensor:
        """RoPE positions: cell centres in metres from the dense-grid corner (float32)."""
        return ((c.double() + 0.5) * size - self.base).float()

    def centre(self, c: torch.Tensor, size: float) -> torch.Tensor:
        return (self.origin + (c.double() + 0.5) * size).float()

    def occ8(self) -> torch.Tensor:
        """[C, 64] true 8 cm occupancy (effective Gaussians) of every dense cell."""
        occ = torch.zeros(len(self.coords32), 64, dtype=torch.bool, device=self.c2.device)
        e = self.eff
        occ[self.idx32[e], sub_index(self.c8[e], self.c32[e])] = True
        return occ


def chorus_chain(model: DenseVAE, b: dict, frozen: bool) -> list:
    """PTv3 levels of the visit's Chorus input, finest first."""
    scope = torch.no_grad() if frozen else contextlib.nullcontext()
    with scope:
        point = model.backbone(dict(b["chorus"]))
    chain, p = [], point
    while True:
        chain.append(p)
        if "pooling_parent" not in p:
            break
        p = p["pooling_parent"]
    chain.reverse()
    return chain


def encoder_inputs(model: DenseVAE, b: dict, geo: Geometry, frozen: bool, chain: list | None = None) -> dict:
    """Chorus levels at their own resolution + every kept own Gaussian, routed to the dense 32 cm cells."""
    n = b["n_own"]
    if chain is None:
        chain = chorus_chain(model, b, frozen)
    sel = geo.sel
    g = {k: v[:n][sel] for k, v in b["g"].items()}
    key2 = pack3(geo.ce)
    uniq2, cell2 = torch.unique(key2, return_inverse=True)
    n2 = len(uniq2)
    coords2 = torch.zeros(n2, 3, dtype=torch.long, device=key2.device).scatter_reduce(
        0, cell2[:, None].expand(-1, 3), geo.ce, "amax", include_self=False)
    c32_of2 = div(coords2, 16)
    rel2 = (((geo.x - geo.origin) / geo.se - geo.ce.double() - 0.5).float() * 2).clamp(-1, 1)
    log_scale = (g["scales"] / geo.se).clamp_min(1e-12).log().clamp(-8, 8) / 4
    q = g["quats"]
    q = q * torch.where(q[:, :1] < 0, -1.0, 1.0)
    attr = torch.cat([g["colors"], log_scale, q, g["opacities"][:, None]], -1)
    lv0 = chain[0]["feat"][b["inverse"][:n][sel]]
    levels = []
    for lv in chain[1:]:
        world = lv["coord"].double() + b["shift"]
        f32 = (world - geo.origin) / geo.cell
        c32 = torch.floor(f32).long()
        idx = lookup(geo.key32, pack3(c32))
        keep = idx >= 0
        rel = ((f32 - c32.double() - 0.5) * 2).float().clamp(-1, 1)
        levels.append((lv["feat"][keep], rel[keep], idx[keep]))
    e = dict(g_rel2=rel2, g_attr=attr.to(lv0.dtype), lv0=lv0, g_cell2=cell2,
             c2_rel32=(((coords2.double() + 0.5) / 16 - c32_of2.double() - 0.5) * 2).float(),
             c2_cell32=lookup(geo.key32, pack3(c32_of2)), levels=levels, coords32=geo.coords32,
             pos32=geo.pos(geo.coords32, geo.cell))
    return e


def tau_max(d: DenseV3, update: int) -> float:
    a, z = d.noise_ramp
    return d.noise_tau * float(np.clip((update - a) / max(1, z - a), 0.0, 1.0))


def app_ramp_at(d: DenseV3, update: int) -> float:
    """Render-loss weight factor after stage S: 0 -> 1 over app_ramp updates (1 when app_ramp is 0)."""
    if d.app_ramp <= 0:
        return 1.0
    return float(np.clip((update - d.structure_steps) / d.app_ramp, 0.0, 1.0))


def mask_max_at(d: DenseV3, update: int) -> float:
    a, z = d.mask_ramp
    return d.mask_max * float(np.clip((update - a) / max(1, z - a), 0.0, 1.0))


PERMS = {}


def _perms(k: int, device) -> torch.Tensor:
    if (k, device) not in PERMS:
        PERMS[(k, device)] = torch.tensor(list(itertools.permutations(range(k))), device=device)
    return PERMS[(k, device)]


def cell_targets(geo: Geometry, coords2: torch.Tensor, d: DenseV3, b: dict) -> tuple[dict, torch.Tensor]:
    """<= k_cap target Gaussians per selected 2 cm cell (exact when it holds <= k_cap effective Gaussians, else
    a moment-matched merge of up to members_cap strided members) and its effective count."""
    e = torch.nonzero(geo.eff).flatten()
    row = lookup(pack3(coords2), pack3(geo.c2[e]))
    keep = row >= 0
    e, row = geo.sel[e[keep]], row[keep]                                     # e: rows of b["g"]
    order = torch.argsort(row, stable=True)
    e, row = e[order], row[order]
    n = len(coords2)
    count = torch.zeros(n, dtype=torch.long, device=coords2.device).index_add_(0, row, torch.ones_like(row))
    start = F.pad(count.cumsum(0), (1, 0))[:-1]
    m = count.clamp_max(d.members_cap)
    width = max(int(m.max()) if n else 1, 1)
    j = torch.arange(width, device=coords2.device)
    valid = j[None] < m[:, None]
    pick = start[:, None] + (j[None] * count[:, None]) // m.clamp_min(1)[:, None]
    rows = torch.where(valid, e[pick.clamp_max(max(len(e) - 1, 0))] if len(e) else pick, torch.zeros_like(pick))
    g = b["g"]
    centres = geo.centre(coords2, geo.s2)
    size = torch.full((n,), geo.s2, device=coords2.device)
    rel = (g["means"][rows] - centres[:, None]) / geo.s2
    q = g["quats"][rows]
    q = q * torch.where(q[..., :1] < 0, -1.0, 1.0)
    pts = torch.cat([rel, g["colors"][rows], (g["scales"][rows] / geo.s2).clamp_min(1e-12).log().clamp(-12, 8), q,
                     g["opacities"][rows][..., None]], -1) * valid[..., None]
    t = merge_targets(pts, valid, centres, size, count.clamp_min(1), k=d.k_cap)
    return t, count


def _cost(pred: dict, t: dict, s2: float, positions_only: bool) -> torch.Tensor:
    pm = pred["means"].float()
    pos = torch.cdist(pm, t["means"].float()).square() / s2 ** 2
    if positions_only:
        return torch.where(t["valid"][:, None, :], pos, torch.zeros_like(pos))   # null targets cost nothing
    pc = covariance(pred["scales"], pred["quats"])
    col = (pred["colors"].float()[:, :, None] - t["colors"][:, None]).square().mean(-1)
    cv = relcov(pc[:, :, None], t["cov"][:, None], s2 ** 2)
    opa = (pred["opacities"].float()[:, :, None] - t["opacities"][:, None]).abs()
    real = pos + col + 0.5 * cv + opa
    null = pred["opacities"].float()[:, :, None].expand_as(real)
    return torch.where(t["valid"][:, None, :], real, null)                       # [n, slot, target]


def slot_loss(pred: dict, active: torch.Tensor, t: dict, s2: float, positions_only: bool = False,
              iters: int = 40, eps: float = 0.005) -> torch.Tensor:
    """Assignment of each cell's active slots to its <= k targets (null targets: transparent). An inactive slot may
    only take a null target (a real target left to it costs BIG), so every real target goes to an active slot
    whenever there are enough of them: no free "transparent everything" solution. Exact over permutations for
    k <= 4; an eps-annealed log-domain Sinkhorn plan (no gradient) beyond."""
    k = active.shape[1]
    cost = _cost(pred, t, s2, positions_only)
    with torch.no_grad():
        guard = torch.where(active[:, :, None], cost.detach(), t["valid"][:, None, :].float().expand_as(cost) * 1e4)
    if k <= 4:
        perms = _perms(k, cost.device)
        slot = torch.arange(k, device=cost.device)[None].expand(len(perms), k)
        best = guard[:, slot, perms].sum(-1).argmin(-1)
        chosen = cost[:, slot, perms][torch.arange(len(cost), device=cost.device), best] * active
        return chosen.sum(-1) / active.sum(-1).clamp_min(1)
    with torch.no_grad():
        # float64 potentials, and the plan's exponent capped at 0: with large costs (an untrained attribute head gives
        # relative-covariance costs ~1e8) fp32 round-off in f + g - c reached +1e3 and exp(+1e3 / eps) = inf, which
        # made every full-attribute slot loss of D2-C256-best / SRT infinite from their first update.
        c = guard.double()
        f = torch.zeros_like(c[..., 0])
        g = torch.zeros_like(c[:, 0])
        for e in torch.logspace(0.0, float(np.log10(eps)), iters).tolist():
            f = -e * torch.logsumexp((g[:, None, :] - c) / e, -1)
            g = -e * torch.logsumexp((f[:, :, None] - c) / e, -2)
        plan = torch.exp(((f[:, :, None] + g[:, None, :] - c) / eps).clamp_max(0.0)).to(cost.dtype)
    return (plan * cost * active[:, :, None]).sum((-1, -2)) / active.sum(-1).clamp_min(1)


def bce(logits: torch.Tensor, target: torch.Tensor, pos_weight: float) -> torch.Tensor:
    if not logits.numel():
        return logits.sum() * 0
    pw = torch.tensor(pos_weight, device=logits.device)
    loss = F.binary_cross_entropy_with_logits(logits.float(), target.float(), pos_weight=pw, reduction="none")
    return loss.mean()


def iou(pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    inter = (pred & true).sum().float()
    union = (pred | true).sum().float().clamp_min(1)
    return inter / union


def k_from_logits(logits: torch.Tensor) -> torch.Tensor:
    return 1 + (logits.float() > 0).sum(-1)


def select_children(parent_mask: torch.Tensor, parent_coords: torch.Tensor):
    """(parent row, child index, child coordinates) of every set bit of a [P, f^3] mask (f from its width)."""
    f = round(parent_mask.shape[1] ** (1 / 3))
    p, s = torch.nonzero(parent_mask, as_tuple=True)
    return p, s, parent_coords[p] * f + SUBS[f].to(parent_coords.device)[s]


def child_occupancy(geo: Geometry, child_coords: torch.Tensor, fine: torch.Tensor, f: int = 4) -> torch.Tensor:
    """[n, f^3] occupancy of each child cell's own children by effective Gaussians (fine = their f-times finer cell)."""
    e = geo.eff
    row = lookup(pack3(child_coords), pack3(div(fine[e], f)))
    occ = torch.zeros(len(child_coords), f ** 3, dtype=torch.bool, device=child_coords.device)
    hit = row >= 0
    occ[row[hit], sub_index(fine[e][hit], div(fine[e][hit], f), f)] = True
    return occ


def prf(pred: torch.Tensor, true: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    tp = (pred & true).sum().float()
    return tp / pred.sum().float().clamp_min(1), tp / true.sum().float().clamp_min(1)


def visit_loss(model: DenseVAE, b: dict, *, frozen: bool, weights: RenderLoss, update: int,
               generator: torch.Generator | None = None, render: bool = True) -> tuple[torch.Tensor, dict, dict]:
    """Loss of one visit at global training update `update` (the stage / ramp schedules of DenseV3 key on it)."""
    d = model.dense
    dec = model.decoder
    geo = Geometry(b, d)
    # VAE posterior q(z | x) = N(mu, std^2 I) per cell (model.DiagonalGaussian): training draws the std per cell from
    # U(0, tau_max) and decodes a reparameterized sample; evaluation decodes the mode.
    enc = encoder_inputs(model, b, geo, frozen)
    mu = model.encoder(enc)
    tau = tau_max(d, update)
    dev = mu.device
    std = torch.rand(len(mu), 1, device=dev, generator=generator) * tau if model.training and tau > 0 else None
    post = DiagonalGaussian(mu, std)
    z = post.sample(generator)
    kl_cell = post.kl()                     # logged only: constant w.r.t. the network (RMS-normalized mean, fixed std)
    # Latent token masking: hidden cells keep their position but lose z, so the decoder reconstructs them from context.
    r = mask_max_at(d, update) if model.training else 0.0
    hide = torch.zeros(len(z), dtype=torch.bool, device=dev)
    if r > 0:
        ratio = float(torch.rand((), device=dev, generator=generator)) * r
        hide = torch.rand(len(z), device=dev, generator=generator) < ratio
        z = z.masked_fill(hide[:, None], 0)
    H, logit8 = dec.stage32(z, geo.coords32, enc["pos32"])
    occ8 = geo.occ8()
    # Regions decoded to Gaussians: their cells, teacher-forced (or predicted) 8 cm selection.
    regions = torch.stack([r["region"] for r in b["render"]]) if b["render"] else geo.coords32.new_zeros(0, 3)
    in_region = lookup(pack3(regions), pack3(div(geo.coords32, 4))) if len(regions) else torch.full_like(geo.coords32[:, 0], -1)
    stage_s = update < d.structure_steps
    use_pred = (model.training and not stage_s and d.pred_mask_prob > 0 and update >= d.pred_mask_start
                and float(torch.rand((), generator=generator, device=dev)) < d.pred_mask_prob)
    union = d.union_from >= 0 and update >= d.union_from
    pred8 = logit8.detach().float() > d.threshold8
    if use_pred:
        sel8 = pred8.clone()
    else:
        sel8 = occ8 | (torch.rand(occ8.shape, device=dev, generator=generator) < d.fp8)
        if union:
            sel8 |= pred8
    sel8 &= (in_region >= 0)[:, None]
    p32, sub8, c8 = select_children(sel8, geo.coords32)
    pos8 = geo.pos(c8, geo.s8)
    p8_, r8_ = prf(pred8, occ8)
    terms = dict(occ8=bce(logit8, occ8, d.pos_weight), tau=torch.tensor(tau, device=dev),
                 iou8=iou(pred8, occ8), prec8=p8_, rec8=r8_, z_rms=mu.detach().float().square().mean().sqrt(),
                 stage_s=torch.tensor(float(stage_s), device=dev), use_pred=torch.tensor(float(use_pred), device=dev),
                 mask=hide.float().mean())
    if hide.any():
        terms["iou8_mask"] = iou(pred8[hide], occ8[hide])
    kl = kl_cell.mean() / mu.shape[-1] if kl_cell is not None else None     # nats per latent dimension
    if kl is not None:
        terms["kl"] = kl.detach()
    total = d.w_occ8 * terms["occ8"]
    f = d.fine_factor
    if len(c8):
        s8, logit2 = dec.stage8(H, geo.coords32, p32, sub8, c8, pos8, enc["pos32"])
        occ2 = child_occupancy(geo, c8, geo.c2, f)
        pred2 = logit2.detach().float() > d.threshold2
        p2_, r2_ = prf(pred2, occ2)
        terms.update(occ2=bce(logit2, occ2, d.pos_weight), iou2=iou(pred2, occ2), prec2=p2_, rec2=r2_)
        total = total + d.w_occ2 * terms["occ2"]
        if use_pred:
            sel2 = pred2.clone()
        else:
            sel2 = occ2 | (torch.rand(occ2.shape, device=dev, generator=generator) < d.fp2)
            if union:
                sel2 |= pred2
        p8, sub2, c2 = select_children(sel2, c8)
        # Execution guard: the fine stages hold grads for every fine token (x k_cap slots in the slot head); regions
        # beyond the token cap (in visit order) are left out of stage 3 and of the render loss, a first region that
        # alone exceeds it drops the whole fine stage of this visit (structure losses still apply). The cap is a
        # starting point: a CUDA OOM inside the fine stage frees the visit, halves the cap and retries (up to three
        # times, then the fine stage is skipped), so no fixed cap has to fit every card -- D2-C512-best OOMed at
        # 166,720 on 80 GB H100s with cells2 well under the cap. Below the 94 GiB reference the cap starts at the
        # square of the memory ratio.
        cap2 = int(MAX_TRAIN_CELLS2 * mem_scale(dev) ** 2)
        ridx = lookup(pack3(regions), pack3(div(c2, geo.per_region))) if len(regions) else torch.full_like(c2[:, 0], -1)
        cnt_all = torch.bincount(ridx.clamp_min(0), minlength=len(regions)).cumsum(0) if len(regions) else None

        def fine_stage(cap: int):
            kept_regions = list(range(len(b["render"])))
            p8_, sub2_, c2_ = p8, sub2, c2
            if len(c2_) > cap and cnt_all is not None:
                kept_regions = [r for r in range(len(regions)) if int(cnt_all[r]) <= cap]
                keep2 = torch.isin(ridx, torch.tensor(kept_regions, device=dev, dtype=torch.long))
                p8_, sub2_, c2_ = p8_[keep2], sub2_[keep2], c2_[keep2]
            out = dict(regions_dropped=torch.tensor(float(len(b["render"]) - len(kept_regions)), device=dev))
            add = torch.zeros((), device=dev)
            if not len(c2_):
                return add, out
            pos2 = geo.pos(c2_, geo.s2)
            s2t, logitk = dec.stage2(s8, c8, p8_, sub2_, c2_, pos2, pos8)
            with torch.autocast("cuda", enabled=False):
                t, count = cell_targets(geo, c2_, d, b)
            real = count > 0
            k_true = count.clamp(1, d.k_cap)
            thr = torch.arange(1, d.k_cap, device=dev)
            if real.any():
                out["k"] = bce(logitk[real], (k_true[real, None] > thr[None]), 1.0)
                out["k_acc"] = (k_from_logits(logitk.detach()[real]) == k_true[real]).float().mean()
                add = add + d.w_k * out["k"]
            K = k_from_logits(logitk.detach()) if use_pred else k_true
            pred, active = dec.gaussians(s2t, c2_, pos2, geo.centre(c2_, geo.s2), geo.s2, K)
            with torch.autocast("cuda", enabled=False):
                pred = {k: v.float() for k, v in pred.items()}
                if stage_s and not d.s_attrs:
                    # Stage S: 3D structure only (occupancy, K, Gaussian positions); appearance waits for stage A.
                    out["pos"] = slot_loss(pred, active, t, geo.s2, positions_only=True).mean()
                    add = add + d.w_param * out["pos"]
                else:
                    # After stage S, or during it with s_attrs: every Gaussian attribute against its 3D target.
                    out["param"] = slot_loss(pred, active, t, geo.s2).mean()
                    add = add + d.w_param * out["param"]
                if render and b["render"] and not stage_s:
                    region_of = div(c2_, geo.per_region)
                    specs = []
                    for i in kept_regions:
                        r = b["render"][i]
                        nodes = torch.nonzero((region_of == r["region"]).all(-1)).flatten()
                        specs.append(dict(nodes=nodes, start=r["start"], count=r["count"], depth=r["depth"],
                                          viewmats=r["viewmats"], intrinsics=r["intrinsics"], distance=r["distance"]))
                    rt = render_regions(pred, dict(render=specs, g=b["g"]), weights, ed_normalized=True)
                    ramp = app_ramp_at(d, update)
                    add = add + d.w_render * ramp * rt["render"]
                    out.update(rt, app_ramp=torch.tensor(ramp, device=dev))
            out["decoded"] = active.sum().float()
            out["cells2"] = torch.tensor(float(len(c2_)), device=dev)
            return add, out

        cap, retries = cap2, 0
        while True:
            oom = False
            try:
                add, out = fine_stage(cap)
            except torch.cuda.OutOfMemoryError:
                oom = True
            if not oom:
                break
            retries += 1
            import gc
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            if retries > 3 or cap <= 1024:
                add, out = torch.zeros((), device=dev), dict(regions_dropped=torch.tensor(float(len(b["render"])), device=dev))
                break
            cap //= 2
        total = total + add
        terms.update(out)
        terms["oom_retries"] = torch.tensor(float(retries), device=dev)
    terms["loss"] = total
    # Every visit reports the same keys: the trainer all-reduces the logged terms as one tensor across ranks.
    for key in TERM_KEYS:
        if key not in terms:
            terms[key] = torch.zeros((), device=dev)
    diag = dict(mu=mu.detach())
    return total, terms, diag


TERM_KEYS = ("occ8", "tau", "kl", "iou8", "prec8", "rec8", "z_rms", "occ2", "iou2", "prec2", "rec2", "k", "k_acc", "param",
             "pos", "render", "render_l1", "render_dssim", "render_alpha", "render_depth", "render_support", "decoded",
             "cells2", "regions_dropped", "oom_retries", "stage_s", "use_pred", "mask", "iou8_mask", "app_ramp", "loss")
MAX_TRAIN_CELLS2 = 65536

"""Rendering (gsplat) and the render / target helpers of the VAE objective.

render_regions renders every fully decoded 1.28 m region and the same region of the source scene in isolation (no
occluding context), with the region-orbit cameras of the visit, and returns the contribution-masked L1, DSSIM, alpha
and depth terms. merge_targets builds the <= k target Gaussians of each fine cell (moment-matched merge when the cell
holds more source Gaussians than decoder slots).
"""
from __future__ import annotations

import functools
from dataclasses import dataclass

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from gaussiandit.utils import GAUSSIAN_KEYS, covariance

RENDER_TERMS = ("l1", "alpha", "depth", "dssim", "support")


@dataclass(frozen=True)
class RenderLoss:
    """Weights inside the render loss: l1 + dssim * DSSIM + alpha * |alpha diff| + depth * relative depth error."""
    dssim: float = 0.2
    alpha: float = 0.5
    depth: float = 0.1

    @staticmethod
    def from_dict(d: dict) -> "RenderLoss":
        return RenderLoss(**d)


# ------------------------------------------------------------------------------------------------ image metrics
def _gaussian_window(size=11, sigma=1.5, device=None):
    x = torch.arange(size, device=device, dtype=torch.float32) - size // 2
    g = torch.exp(-x.square() / (2 * sigma * sigma))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def ssim(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Mean SSIM per image; a, b [N,H,W,3] in [0,1]."""
    a, b = a.permute(0, 3, 1, 2), b.permute(0, 3, 1, 2)
    w = _gaussian_window(device=a.device).expand(3, 1, -1, -1)
    mu_a = F.conv2d(a, w, padding=5, groups=3)
    mu_b = F.conv2d(b, w, padding=5, groups=3)
    s_a = F.conv2d(a * a, w, padding=5, groups=3) - mu_a.square()
    s_b = F.conv2d(b * b, w, padding=5, groups=3) - mu_b.square()
    s_ab = F.conv2d(a * b, w, padding=5, groups=3) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu_a * mu_b + c1) * (2 * s_ab + c2)) / ((mu_a.square() + mu_b.square() + c1) * (s_a + s_b + c2))
    return m.mean((1, 2, 3))


def sobel(x: torch.Tensor) -> torch.Tensor:
    """Gradient magnitude of luminance; x [N,H,W,3] -> [N,H,W]."""
    lum = (x * x.new_tensor([0.299, 0.587, 0.114])).sum(-1)[:, None]
    kx = lum.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])[None, None] / 8
    gx = F.conv2d(lum, kx, padding=1)
    gy = F.conv2d(lum, kx.transpose(-1, -2), padding=1)
    return (gx.square() + gy.square() + 1e-12).sqrt()[:, 0]


# ------------------------------------------------------------------------------------------------ rasterization
def rasterize(g: dict, viewmats: torch.Tensor, ks: torch.Tensor, size: int):
    """Batched gsplat: g tensors [R,N,...], cameras [R,V,...] -> rgb [R,V,H,W,3], depth, alpha."""
    from gsplat import rasterization
    out, alpha, _ = rasterization(
        means=g["means"].float(), quats=g["quats"].float(), scales=g["scales"].float(),
        opacities=g["opacities"].float(), colors=g["colors"].float(), viewmats=viewmats.float(),
        Ks=ks.float(), width=size, height=size, packed=False, near_plane=0.01, far_plane=1000.0,
        eps2d=0.3, render_mode="RGB+ED", rasterize_mode="classic")
    return out[..., :3], out[..., 3], alpha[..., 0]


def render(g: dict, viewmats: torch.Tensor, ks: torch.Tensor, width: int, height: int):
    """One Gaussian set [N,...] from V cameras -> rgb [V,H,W,3], expected depth [V,H,W], alpha [V,H,W]."""
    from gsplat import rasterization
    o, a, _ = rasterization(means=g["means"].float(), quats=g["quats"].float(), scales=g["scales"].float(),
                            opacities=g["opacities"].float(), colors=g["colors"].float(), viewmats=viewmats, Ks=ks,
                            width=width, height=height, packed=True, near_plane=0.01, far_plane=1000.0, eps2d=0.3,
                            render_mode="RGB+ED")
    return o[..., :3], o[..., 3], a[..., 0]


def render_terms(pred_rgb, pred_depth, pred_alpha, tgt_rgb, tgt_depth, tgt_alpha, distance):
    """Contribution-masked losses: pixels where either render is non-empty count, background-only
    pixels do not dilute the average. Depth only where both are opaque (supported)."""
    support = (tgt_alpha > 0.02) | (pred_alpha > 0.02)
    n = support.sum((-1, -2)).clamp_min(1)
    l1 = ((pred_rgb - tgt_rgb).abs().mean(-1) * support).sum((-1, -2)) / n
    alpha = ((pred_alpha - tgt_alpha).abs() * support).sum((-1, -2)) / n
    both = (tgt_alpha > 0.5) & (pred_alpha > 0.5)
    nd = both.sum((-1, -2)).clamp_min(1)
    pd = pred_depth / pred_alpha.clamp_min(1e-4)
    td = tgt_depth / tgt_alpha.clamp_min(1e-4)
    depth = ((pd - td).abs() * both).sum((-1, -2)) / nd / distance
    flat = lambda x: x.reshape(-1, *x.shape[-3:])
    s = ssim(flat(pred_rgb).clamp(0, 1), flat(tgt_rgb)).reshape(pred_rgb.shape[:-3])
    return dict(l1=l1, alpha=alpha, depth=depth, dssim=1 - s, support=support.float().mean((-1, -2)))


def _pad_stack(rows: list, n: int, key: str) -> torch.Tensor:
    """Stack per-region Gaussian sets, padding with transparent fillers (no contribution)."""
    out = []
    for x in rows:
        pad = n - len(x)
        if pad:
            filler = x.new_zeros(pad, *x.shape[1:])
            if key == "quats":
                filler[:, 0] = 1
            if key == "scales":
                filler += 1e-4
            x = torch.cat([x, filler])
        out.append(x)
    return torch.stack(out)


def _group_terms(group: list, g: dict, size: int, ed_normalized: bool, *pred_values) -> torch.Tensor:
    """Per-view render terms [len(RENDER_TERMS), views] of one batched group of regions."""
    pred = dict(zip(GAUSSIAN_KEYS, pred_values))
    k = pred["means"].shape[1]
    npred = max(len(r["nodes"]) for r in group) * k
    ntgt = max(r["count"] for r in group)
    P = {key: _pad_stack([pred[key][r["nodes"]].flatten(0, 1) for r in group], npred, key) for key in GAUSSIAN_KEYS}
    T = {key: _pad_stack([g[key][r["start"]:r["start"] + r["count"]] for r in group], ntgt, key) for key in GAUSSIAN_KEYS}
    views = torch.stack([r["viewmats"] for r in group])
    ks = torch.stack([r["intrinsics"] for r in group])
    with torch.no_grad():
        tr, td, ta = rasterize(T, views, ks, size)
    pr, pdp, pa = rasterize(P, views, ks, size)
    distance = torch.stack([r["distance"] for r in group])[:, None].expand(-1, views.shape[1])
    if ed_normalized:
        # gsplat "ED" is already alpha-normalized; render_terms divides by alpha, so pre-multiply.
        pdp, td = pdp * pa.clamp_min(1e-4), td * ta.clamp_min(1e-4)
    t = render_terms(pr, pdp, pa, tr, td, ta, distance)
    return torch.stack([t[key].reshape(-1) for key in RENDER_TERMS])


def render_regions(pred: dict, b: dict, weights: RenderLoss, max_batch_gaussians: int = 6_000_000,
                   ed_normalized: bool = False, max_batch_views: int = 384, checkpoint_views: int = 768) -> dict:
    """Render each fully decoded region and its complete source target in isolation (batched).

    Groups are bounded by Gaussians and by views. Visits with more than `checkpoint_views` views (e.g. sparse units
    with thousands of small regions) recompute each group in backward instead of keeping every group's images and
    rasterizer buffers alive: same loss and gradient, peak memory of one group.
    """
    k = pred["means"].shape[1]
    regs = sorted(b["render"], key=lambda r: max(len(r["nodes"]) * k, r["count"]))
    g = b["g"]
    size = int(regs[0]["intrinsics"][0, 0, 2].item() * 2)
    nviews = lambda r: r["viewmats"].shape[0]
    recompute = torch.is_grad_enabled() and pred["means"].requires_grad and sum(map(nviews, regs)) > checkpoint_views
    values = [pred[key] for key in GAUSSIAN_KEYS]
    parts = []
    i = 0
    while i < len(regs):
        j, v = i + 1, nviews(regs[i])
        while j < len(regs):
            c = max(len(regs[j]["nodes"]) * k, regs[j]["count"])
            if (j - i + 1) * c > max_batch_gaussians or v + nviews(regs[j]) > max_batch_views:
                break
            v += nviews(regs[j])
            j += 1
        fn = functools.partial(_group_terms, regs[i:j], g, size, ed_normalized)
        parts.append(checkpoint(fn, *values, use_reentrant=False) if recompute else fn(*values))
        i = j
    cat = dict(zip(RENDER_TERMS, torch.cat(parts, 1).mean(1)))
    loss = cat["l1"] + weights.dssim * cat["dssim"] + weights.alpha * cat["alpha"] + weights.depth * cat["depth"]
    return dict(render=loss, render_l1=cat["l1"], render_dssim=cat["dssim"], render_alpha=cat["alpha"],
                render_depth=cat["depth"], render_support=cat["support"])


# ------------------------------------------------------------------------------------------------ slot targets
def points_to_gaussians(points: torch.Tensor, centers: torch.Tensor, sizes: torch.Tensor) -> dict:
    return dict(means=centers[:, None] + sizes[:, None, None] * points[..., :3],
                colors=points[..., 3:6],
                scales=sizes[:, None, None] * points[..., 6:9].exp(),
                quats=F.normalize(points[..., 9:13], dim=-1),
                opacities=points[..., 13])


def relcov(a, b, scale2):
    """Relative covariance error ||a - b||_F^2 / (||b||_F + scale^2)^2."""
    return (a - b).square().sum((-1, -2)) / (b.square().sum((-1, -2)).sqrt() + scale2).square()


@torch.no_grad()
def merge_targets(points: torch.Tensor, mask: torch.Tensor, centers: torch.Tensor, sizes: torch.Tensor,
                  counts: torch.Tensor, k: int = 16, iters: int = 5) -> dict:
    """Moment-matched merge of each node's sampled members into <= k target Gaussians.

    Nodes with <= k valid members keep them unchanged. Otherwise mass-weighted k-means on means
    (strided init) and moment matching of mean/covariance/colour; merged opacity = clip(mass /
    sqrt(det cov)), with mass scaled by count/m when the members are a strided subset. This is the
    capacity-oracle target (scratch capacity_oracle_v1.json: 28-31 dB at 8 cm / 16 slots).
    Returns tensors [n, k, ...] and a validity mask [n, k].
    """
    g = points_to_gaussians(points.float(), centers.float(), sizes.float())
    n, m = mask.shape
    cov = covariance(g["scales"], g["quats"])
    vol = torch.linalg.det(cov.double()).clamp_min(1e-30).sqrt().float()
    m_valid = mask.sum(-1)
    w = g["opacities"].float() * vol * mask * (counts.float() / m_valid.clamp_min(1))[:, None]
    if m <= k:
        pad = k - m
        z = lambda x: torch.cat([x, x.new_zeros(n, pad, *x.shape[2:])], 1) if pad else x
        return dict(means=z(g["means"]), cov=z(cov), colors=z(g["colors"].float()), opacities=z(g["opacities"].float() * mask),
                    valid=z(mask))
    small = m_valid <= k
    init = (torch.arange(k, device=points.device)[None] * m_valid.clamp_min(1)[:, None] // k).clamp_max(m - 1)
    cent = torch.gather(g["means"], 1, init[..., None].expand(-1, -1, 3))
    x = g["means"]
    for _ in range(iters):
        d = torch.cdist(x, cent).masked_fill(~mask[..., None], 1e9)
        lab = d.argmin(-1)
        oh = torch.nn.functional.one_hot(lab, k).float() * w[..., None]
        mass = oh.sum(1)
        cent = torch.einsum("nmk,nmc->nkc", oh, x) / mass.clamp_min(1e-20)[..., None]
        cent = torch.where(mass[..., None] > 0, cent, torch.gather(x, 1, init[..., None].expand(-1, -1, 3)))
    second = torch.einsum("nmk,nmij->nkij", oh, cov + x[..., :, None] * x[..., None, :])
    mcov = second / mass.clamp_min(1e-20)[..., None, None] - cent[..., :, None] * cent[..., None, :]
    mcov = 0.5 * (mcov + mcov.transpose(-1, -2)) + 1e-10 * torch.eye(3, device=x.device)
    col = torch.einsum("nmk,nmc->nkc", oh, g["colors"].float()) / mass.clamp_min(1e-20)[..., None]
    det = torch.linalg.det(mcov.double()).clamp_min(1e-30).sqrt().float()
    op = (mass / det).clamp(0, 1)
    valid = mass > 0
    # Nodes with <= k members: their members are the targets.
    take = lambda a, b_: torch.where(small.view(-1, *([1] * (a.dim() - 1))), b_, a)
    first_k = lambda t: t[:, :k] if t.shape[1] >= k else torch.cat([t, t.new_zeros(n, k - t.shape[1], *t.shape[2:])], 1)
    return dict(means=take(cent, first_k(g["means"])), cov=take(mcov, first_k(cov)), colors=take(col, first_k(g["colors"].float())),
                opacities=take(op, first_k(g["opacities"].float() * mask)), valid=take(valid, first_k(mask)))

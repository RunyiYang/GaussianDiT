"""Evaluation protocol of the paper (shared with the GaussianGPT baseline).

Reconstruction (scripts/eval_vae.py): every Gaussian of a test scene is the target; both sets are rendered with gsplat
at the scene's 8 cached eye-height views (assets/view_cache, 384 x 288) and compared with PSNR (unmasked) / SSIM /
LPIPS-alex (gaussiandit.vae.evaluate.Metrics, TF32 off); `chamfer` is the symmetric Chamfer distance of the Gaussian
centres (m^2; tables report x 10^3).

Generation (scripts/eval_generation.py): 64 test crops (assets/generation_eval/templates_test64.json). The reference
is the ground-truth Gaussians cropped to each template box, rendered at eye-height views chosen on its own Gaussians;
each generated scene is rendered at views chosen on its own Gaussians. FID / KID (and the Inception Score) use
torchvision's Inception-v3 (IMAGENET1K_V1) pool features: internally consistent, NOT comparable to numbers computed
with the TF-ported Inception of pytorch-fid. COV / MMD use Chamfer distances of 2,048 Gaussian centres per scene.
"""
from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np
import torch

GAUSSIAN_KEYS = ("means", "scales", "quats", "opacities", "colors")


class InceptionFeats:
    """torchvision Inception-v3 (IMAGENET1K_V1) 2048-d pool features (fc removed, eval mode). Downloads the weights
    once into TORCH_HOME; set TORCH_HOME to a pre-filled cache on offline machines."""

    def __init__(self, device):
        from torchvision.models import Inception_V3_Weights, inception_v3
        net = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, aux_logits=True)
        self.fc = (net.fc.weight.detach().double().cpu(), net.fc.bias.detach().double().cpu())
        net.fc = torch.nn.Identity()
        self.net = net.eval().to(device).requires_grad_(False)
        self.device = device
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, imgs: torch.Tensor, batch: int = 64) -> np.ndarray:
        """imgs [N,H,W,3] in 0..1 -> [N,2048]."""
        out = []
        for i in range(0, len(imgs), batch):
            x = imgs[i:i + batch].permute(0, 3, 1, 2).float().clamp(0, 1).to(self.device)
            x = torch.nn.functional.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
            out.append(self.net((x - self.mean) / self.std).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 2048), np.float32)


def inception_score(feats: np.ndarray, fc: tuple, splits: int = 10) -> tuple[float, float]:
    """IS = exp(E_x KL(p(y|x) || p(y))) from saved pool features through the same network's fc layer (10 splits)."""
    w, b = fc
    p = torch.softmax(torch.as_tensor(np.asarray(feats, np.float64)) @ w.T + b, -1).numpy()
    p = p[np.random.default_rng(0).permutation(len(p))]
    out = []
    for part in np.array_split(p, splits):
        py = part.mean(0, keepdims=True)
        out.append(np.exp((part * (np.log(part + 1e-12) - np.log(py + 1e-12))).sum(1).mean()))
    return float(np.mean(out)), float(np.std(out))


def frechet(a: np.ndarray, b: np.ndarray) -> float:
    from scipy import linalg
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean, _ = linalg.sqrtm(s1 @ s2, disp=False)
    covmean = covmean.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


def kid(a: np.ndarray, b: np.ndarray, subsets: int = 100, subset_size: int = 0, seed: int = 0) -> tuple[float, float]:
    """Unbiased MMD^2 with the cubic polynomial kernel, averaged over random subsets: (mean, std)."""
    d = a.shape[1]
    # default subset: 1000 (the usual), or half the smaller set when that is smaller, so subsets actually vary
    n = max(2, min(subset_size or min(1000, min(len(a), len(b)) // 2), len(a), len(b)))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(subsets):
        x = a[rng.choice(len(a), n, replace=False)].astype(np.float64)
        y = b[rng.choice(len(b), n, replace=False)].astype(np.float64)
        kxx, kyy, kxy = (x @ x.T / d + 1) ** 3, (y @ y.T / d + 1) ** 3, (x @ y.T / d + 1) ** 3
        np.fill_diagonal(kxx, 0.0)
        np.fill_diagonal(kyy, 0.0)
        vals.append(kxx.sum() / (n * (n - 1)) + kyy.sum() / (n * (n - 1)) - 2 * kxy.mean())
    return float(np.mean(vals)), float(np.std(vals))


def cloud(means: torch.Tensor, n: int, rng: np.random.Generator, centre: bool = True) -> torch.Tensor:
    """[n,3] points sampled from the Gaussian centres (xy centred, z kept: height above the floor matters)."""
    m = means.float()
    idx = torch.as_tensor(rng.choice(len(m), n, replace=len(m) < n), device=m.device)
    p = m[idx]
    if centre:
        p = p - torch.cat([p[:, :2].mean(0), p.new_zeros(1)])
    return p


def chamfer_matrix(a: list, b: list, squared: bool = False) -> torch.Tensor:
    """[len(a), len(b)] Chamfer distances between point clouds: mean nearest-neighbour distance both ways (metres),
    or of squared distances (m^2) with squared=True (the paper's COV-CD / MMD-CD)."""
    out = torch.zeros(len(a), len(b))
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            d = torch.cdist(x[None], y[None])[0]
            if squared:
                d = d * d
            out[i, j] = float(d.min(1).values.mean() + d.min(0).values.mean())
    return out


def cov_mmd(dist: torch.Tensor) -> dict:
    """dist [G, R] generated x reference. MMD = mean over reference of the nearest generated; COV = fraction of
    reference scenes that are some generated scene's nearest reference."""
    if not dist.numel():
        return dict(mmd=float("nan"), cov=float("nan"))
    return dict(mmd=float(dist.min(0).values.mean()), cov=float(len(torch.unique(dist.argmin(1))) / dist.shape[1]))


def image_scores(gen: np.ndarray, ref: np.ndarray, seed: int = 0) -> dict:
    """FID / KID of generated vs reference features, plus the floor: reference half A vs half B."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ref))
    ha, hb = ref[perm[: len(ref) // 2]], ref[perm[len(ref) // 2:]]
    out = dict(n_gen=len(gen), n_ref=len(ref))
    if len(gen) > 2 and len(ref) > 2:
        out["fid"] = frechet(gen, ref)
        out["kid"], out["kid_std"] = kid(gen, ref, seed=seed)
    if len(ha) > 2 and len(hb) > 2:
        out["fid_floor"] = frechet(ha, hb)
        out["kid_floor"], out["kid_floor_std"] = kid(ha, hb, seed=seed)
    return out


# ------------------------------------------------------------------------------------------------ ground truth
def load_gt(store: str | Path, source_id: str) -> dict:
    """Every Gaussian of a scene in the evaluation frame (means.npy + meta.json translation), activated parameters:
    means [N,3] m, scales [N,3] linear, quats [N,4] unit wxyz, opacities [N] and colors [N,3] in [0, 1]."""
    d = Path(store)/source_id
    t = np.asarray(json.loads((d/"meta.json").read_text())["translation"], np.float64)
    g = d/"gaussians"
    q = np.load(g/"quats.npy").astype(np.float32)
    q /= np.clip(np.linalg.norm(q, axis=1, keepdims=True), 1e-8, None)
    return dict(means=(np.load(g/"means.npy").astype(np.float64) + t).astype(np.float32),
                scales=np.exp(np.load(g/"log_scales.npy").astype(np.float32)), quats=q,
                opacities=np.load(g/"opacities.npy").astype(np.float32).reshape(-1),
                colors=np.load(g/"colors.npy").astype(np.float32))


def crop(g: dict, lo, hi) -> dict:
    m = g["means"]
    keep = np.all((m >= np.asarray(lo, np.float32)) & (m < np.asarray(hi, np.float32)), axis=1)
    return {k: g[k][keep] for k in GAUSSIAN_KEYS}


def robust_bounds(means: np.ndarray, q: float = 0.005) -> tuple[np.ndarray, np.ndarray]:
    """Per-axis q / 1-q quantile box (about 3 % of scenes carry floaters far outside the room)."""
    s = np.asarray(means[:: max(1, len(means) // 200000)], np.float64)
    return np.quantile(s, q, axis=0), np.quantile(s, 1 - q, axis=0)


CD_MIN_OPACITY = 0.1
CD_MARGIN_M = 0.5
CD_MAX_POINTS = 200_000


def chamfer(pred: np.ndarray, pred_opacity: np.ndarray, tgt: np.ndarray, tgt_opacity: np.ndarray, sid: str) -> float:
    """Symmetric Chamfer distance in m^2: mean squared nearest-neighbour distance pred -> target plus target -> pred.
    Points are Gaussian centres with opacity >= 0.1, both cropped to the target's 0.5-99.5 % box grown by 0.5 m. Each
    direction averages over at most 200k query points (per-scene seed) whose nearest neighbours are searched in the
    complete other set, so identical sets score exactly 0."""
    from scipy.spatial import cKDTree
    t = tgt[tgt_opacity >= CD_MIN_OPACITY]
    p = pred[pred_opacity >= CD_MIN_OPACITY]
    lo, hi = robust_bounds(t)
    lo, hi = lo - CD_MARGIN_M, hi + CD_MARGIN_M
    t = t[np.all((t >= lo) & (t <= hi), axis=1)]
    p = p[np.all((p >= lo) & (p <= hi), axis=1)]
    if not len(p) or not len(t):
        return float("nan")
    rng = np.random.default_rng(zlib.crc32(sid.encode()))
    tq = t[rng.choice(len(t), min(len(t), CD_MAX_POINTS), replace=False)]
    pq = p[rng.choice(len(p), min(len(p), CD_MAX_POINTS), replace=False)]
    d_pt = cKDTree(t).query(pq, workers=-1)[0]
    d_tp = cKDTree(p).query(tq, workers=-1)[0]
    return float(np.mean(d_pt ** 2) + np.mean(d_tp ** 2))


def to_torch(g: dict, device) -> dict:
    return {k: torch.as_tensor(np.ascontiguousarray(g[k]), device=device, dtype=torch.float32) for k in GAUSSIAN_KEYS}

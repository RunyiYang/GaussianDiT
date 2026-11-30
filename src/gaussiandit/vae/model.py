"""The Gaussian VAE: q(z | x) = N(mu, std^2 I) with one 512-d latent per 32 cm cell (DiagonalGaussian).

Encoder: Chorus (PTv3) multi-level point features + every raw Gaussian -> one latent per 32 cm cell of a dense grid
(the occupied cells dilated by one cell; empty cells included). Decoder: z -> 8 cm occupancy -> 4 cm occupancy
(`fine_factor` 2; the code calls this level "2" for historical reasons) -> <= k_cap Gaussians per fine cell.
All structure decisions are classification heads inside the decoder; the generator only ever sees z.

Stage interfaces take explicit token selections, so training runs teacher-forced selections and evaluation the
decoder's own predictions through the same code.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import torch
from torch.utils.checkpoint import checkpoint
from torch import nn
from torch.nn import functional as F

from gaussiandit.vae.attention import (Cross, Groups, JointLayer, Layer, Rope3D, SlotLayer, fourier, grid_windows, mlp,
                                       neighbour_cross, segment_softmax_pool, serial_windows)
from gaussiandit.vae.chorus import ChorusConfig, initialize_backbone, make_backbone

FB = 4                       # Fourier bands of in-cell relative positions
FD = 3 + 6 * FB


def mem_scale(device) -> float:
    """Memory ceilings (training fine-token guard, evaluation chunks and decode caps) were sized on 96 GB GPUs (RTX PRO
    6000 / H200 = 1.0); smaller cards scale them down by their memory. GAUSSIANDIT_MEM_GIB fixes the memory a run is
    sized for, so runs on different GPU types train and evaluate identically."""
    fixed = os.environ.get("GAUSSIANDIT_MEM_GIB")
    if fixed:
        return min(1.0, float(fixed) / 94.0)
    if torch.device(device).type != "cuda":
        return 1.0
    return min(1.0, torch.cuda.get_device_properties(device).total_memory / 2**30 / 94.0)


@dataclass(frozen=True)
class DenseV3:
    """Architecture and objective of the Gaussian VAE. Defaults are the released configuration (GaussianDiT VAE)."""
    latent: int = 512
    cell_depth: int = 3            # 32 cm cells (root 2.56 m / 2^3)
    k_cap: int = 16                # Gaussians per fine cell
    fine_factor: int = 2           # fine cells per 8 cm cell edge: 2 -> 4 cm fine cells
    eff_opacity: float = 0.01      # source Gaussians below this opacity never make a cell occupied
    head_dim: int = 64
    # encoder head
    enc_point: int = 128
    enc_width: int = 512
    enc_queries: int = 4
    enc_xattn: int = 2
    enc_window_layers: int = 4
    # decoder
    trunk_width: int = 768
    trunk_layers: int = 8
    pt_width: int = 512
    pt_layers: int = 6
    ft_width: int = 384
    ft_layers: int = 4
    at_layers: int = 6
    joint_layers: int = 2
    slot_width: int = 192
    grid_window: int = 8           # cells per side (encoder windows, trunk, position Transformer)
    serial_window: int = 1024
    max_scale_log2: float = 7.0    # decoded scale <= 2^7 x fine cell
    # training
    dense_margin: int = 1          # dense cells = occupied 32 cm cells dilated by this many cells (inside occupied roots)
    far_empty: float = 0.02        # training also adds this fraction (of the dense cells) of farther empty cells
    cell_budget: int = 20480       # training: visits above this many cells keep whole roots around the regions + random roots
    regions_per_visit: int = 16    # 1.28 m regions decoded down to Gaussians (and rendered) per visit
    region_alpha: float = 0.5      # training regions drawn with probability ~ (Gaussian count)^alpha
    fp8: float = 0.02              # teacher-forced 8 cm selection adds this fraction of empty sub-cells
    fp2: float = 0.02              # ... and of empty fine cells
    noise_tau: float = 0.5         # posterior std per cell ~ U(0, tau_max) (DiagonalGaussian); tau_max ramps 0 -> noise_tau
    noise_ramp: tuple = (2000, 20000)
    mask_max: float = 0.5          # latent token masking (MAE on z): per visit a ratio r ~ U(0, r_max) of the 32 cm
    mask_ramp: tuple = (20000, 25000)  # cells get z := 0 (RMS-1 latents make 0 unambiguous); r_max ramps 0 -> mask_max
    pred_mask_prob: float = 0.3    # probability of decoding a visit with the predicted masks (after pred_mask_start)
    pred_mask_start: int = 105000
    union_from: int = 3000         # from this update, teacher-forced selections also include the decoder's own positives
    structure_steps: int = 100000  # stage S: until this update only 3D losses (occupancy, K, Gaussian parameters)
    s_attrs: bool = True           # stage S also supervises every Gaussian attribute (full slot loss, still 3D-only)
    app_ramp: int = 2000           # after stage S the render loss weight ramps 0 -> w_render over this many updates
    threshold8: float = 0.0        # decode logit thresholds (evaluation / predicted-mask training)
    threshold2: float = 0.0
    members_cap: int = 64          # members per fine cell used for the moment-matched target merge
    w_occ8: float = 1.0
    w_occ2: float = 1.0
    w_k: float = 0.5
    w_param: float = 1.0
    w_render: float = 1.0
    pos_weight: float = 2.0        # BCE weight of occupied sub-cells

    @staticmethod
    def from_dict(d: dict) -> "DenseV3":
        d = dict(d)
        for k in ("noise_ramp", "mask_ramp"):
            if k in d:
                d[k] = tuple(d[k])
        return DenseV3(**d)


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    """Per-cell RMS = 1, no learnable gain: the encoder cannot shrink the posterior noise by growing its mean."""
    return x * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6).to(x.dtype)


class DiagonalGaussian:
    """Posterior of the dense VAE, q(z | x) = N(mean, std^2 I) for every 32 cm cell (mean [N, C], std [N, 1] or None).

    The encoder predicts the mean, RMS-normalized per cell (||mean||^2 = C, the expected squared norm under the prior
    N(0, I)). The std is not predicted: training draws it per cell from U(0, tau_max) (DenseV3.noise_tau, ramped over
    noise_ramp); evaluation and latent export use the mode (std None). Against the prior,
        KL(q || N(0, I)) = 1/2 (||mean||^2 + C std^2 - C - C log std^2) = 1/2 C (std^2 - log std^2)   (||mean||^2 = C),
    which depends on std alone: the KL has zero gradient w.r.t. the network, so the ELBO reduces to the reconstruction
    terms up to a constant; the KL is only logged."""

    def __init__(self, mean: torch.Tensor, std: torch.Tensor | None = None):
        self.mean, self.std = mean, std

    def sample(self, generator: torch.Generator | None = None) -> torch.Tensor:
        """Reparameterized sample mean + std * eps (the mode when std is None)."""
        if self.std is None:
            return self.mean
        eps = torch.randn(self.mean.shape, device=self.mean.device, generator=generator)
        return self.mean + (self.std * eps).to(self.mean.dtype)

    def mode(self) -> torch.Tensor:
        return self.mean

    def kl(self, std_floor: float = 1e-4) -> torch.Tensor | None:
        """KL(q || N(0, I)) per cell in nats (None for the deterministic mode; std floored, since std -> 0 diverges)."""
        if self.std is None:
            return None
        C = self.mean.shape[-1]
        s2 = self.std.float().clamp_min(std_floor).square().expand(len(self.mean), 1)[:, 0]
        return 0.5 * (self.mean.float().square().sum(-1) + C * s2 - C - C * torch.log(s2))


class Encoder(nn.Module):
    def __init__(self, d: DenseV3, channels: tuple, cell: float):
        super().__init__()
        P, W, hd = d.enc_point, d.enc_width, d.head_dim
        self.d = d
        self.point = mlp(FD + 3 + 3 + 4 + 1 + channels[0], P, P)
        self.score = nn.Linear(P, 1)
        self.tok2 = nn.Linear(2 * P + FD, W)
        self.lvl = nn.ModuleList(nn.Linear(c + FD, W) for c in channels[1:])
        self.kind = nn.Parameter(torch.zeros(len(channels), W))
        self.queries = nn.Parameter(torch.randn(d.enc_queries, W) * 0.02)
        self.xattn = nn.ModuleList(Layer(W, hd, None, ctx_dim=W, ctx_rope=False) for _ in range(d.enc_xattn))
        self.merge = nn.Linear(d.enc_queries * W, W)
        self.empty = nn.Parameter(torch.zeros(W))
        self.window = nn.ModuleList(Layer(W, hd, Rope3D(hd, 2 * cell, 128 * cell)) for _ in range(d.enc_window_layers))
        self.out = nn.Sequential(nn.LayerNorm(W), nn.Linear(W, d.latent))

    def forward(self, e: dict) -> torch.Tensor:
        """e: point attributes of every own Gaussian, its 2 cm cell, the Chorus level tokens and the dense cells."""
        # On cards sized below ~56 GB (mem_scale < 0.6, e.g. A100 40 GB) the per-Gaussian MLP and the cross layers
        # recompute their activations in backward: identical outputs and gradients, less memory.
        ck = self.training and torch.is_grad_enabled() and mem_scale(self.queries.device) < 0.6
        run = (lambda f, *a, **k: checkpoint(f, *a, use_reentrant=False, **k)) if ck else (lambda f, *a, **k: f(*a, **k))
        x = run(self.point, torch.cat([fourier(e["g_rel2"], FB), e["g_attr"].float(), e["lv0"].float()], -1))
        n2 = len(e["c2_rel32"])
        pooled = segment_softmax_pool(x, self.score(x)[:, 0], e["g_cell2"], n2)
        toks = [self.tok2(torch.cat([pooled, fourier(e["c2_rel32"], FB).to(pooled.dtype)], -1)) + self.kind[0]]
        cells = [e["c2_cell32"]]
        for i, (feat, rel, c32) in enumerate(e["levels"]):
            toks.append(self.lvl[i](torch.cat([feat, fourier(rel, FB).to(feat.dtype)], -1)) + self.kind[i + 1])
            cells.append(c32)
        kv = torch.cat(toks)
        kv_cell = torch.cat(cells)
        C = len(e["coords32"])
        occupied, kv_cell = torch.unique(kv_cell, return_inverse=True)          # cells that have any token
        Q = self.d.enc_queries
        q = self.queries[None].expand(len(occupied), -1, -1).reshape(-1, kv.shape[1]).to(kv.dtype)
        qg = Groups.contiguous(torch.full((len(occupied),), Q, device=kv.device))
        kvg = Groups.from_keys(kv_cell)
        cross = Cross(qg, kvg.order, kvg.cu, kvg.max_len)
        for layer in self.xattn:
            q = run(layer, q, None, qg, ctx=kv, ctx_pos=None, cross=cross)
        merged = self.merge(q.view(len(occupied), -1))
        h = self.empty.to(merged.dtype)[None].expand(C, -1).clone()
        h[occupied] = merged
        for i, layer in enumerate(self.window):
            g = grid_windows(e["coords32"], self.d.grid_window, (i % 2) * (self.d.grid_window // 2))
            h = layer(h, e["pos32"], g)
        return rms_norm(self.out(h))


class Decoder(nn.Module):
    def __init__(self, d: DenseV3, cell: float):
        super().__init__()
        self.d = d
        hd, T, PW, FW, SW, K = d.head_dim, d.trunk_width, d.pt_width, d.ft_width, d.slot_width, d.k_cap
        s8 = cell / 4
        s2 = s8 / d.fine_factor
        nf = d.fine_factor ** 3
        self.inp = nn.Linear(d.latent, T)
        self.trunk = nn.ModuleList(Layer(T, hd, Rope3D(hd, 2 * cell, 128 * cell)) for _ in range(d.trunk_layers))
        self.head8 = nn.Sequential(nn.LayerNorm(T), nn.Linear(T, 64))
        self.to8 = nn.Linear(T, PW)
        self.pos8 = nn.Parameter(torch.randn(64, PW) * 0.02)
        self.pt = nn.ModuleList(Layer(PW, hd, Rope3D(hd, 2 * s8, 128 * s8), ctx_dim=T) for _ in range(d.pt_layers))
        self.head2 = nn.Sequential(nn.LayerNorm(PW), nn.Linear(PW, nf))
        self.to2 = nn.Linear(PW, FW)
        self.pos2 = nn.Parameter(torch.randn(nf, FW) * 0.02)
        rope2 = lambda: Rope3D(hd, 2 * s2, 256 * s2)
        self.ft = nn.ModuleList(Layer(FW, hd, rope2(), ctx_dim=PW) for _ in range(d.ft_layers))
        self.headk = nn.Sequential(nn.LayerNorm(FW), nn.Linear(FW, K - 1))
        self.slot_emb = nn.Parameter(torch.randn(K, SW) * 0.02)
        self.k_emb = nn.Embedding(K + 1, SW)
        self.slot_in = nn.Linear(FW, SW)
        self.slot_layers = nn.ModuleList(SlotLayer(SW, hd) for _ in range(2))
        self.xyz = nn.Linear(SW, 3)
        self.fpos = nn.Linear(SW, 64)
        self.a_in = nn.Linear(FW, FW)
        self.a_set = mlp(FD + 64, FW, FW)
        self.a_merge = nn.Linear(2 * FW, FW)
        self.at = nn.ModuleList(Layer(FW, hd, rope2(), ctx_dim=FW) for _ in range(d.at_layers))
        self.joint = nn.ModuleList(JointLayer(FW, hd, rope2()) for _ in range(d.joint_layers))
        self.g_in = mlp(FW + SW + FD + 64, SW, SW)
        self.g_layers = nn.ModuleList([SlotLayer(SW, hd)])
        self.g_out = nn.Linear(SW, 14)
        self.max_scale_log = d.max_scale_log2 * math.log(2)

    # ---- stage ②: z -> 32 cm trunk -> 8 cm occupancy
    def stage32(self, z, coords32, pos32):
        h = self.inp(z)
        w = self.d.grid_window
        for i, layer in enumerate(self.trunk):
            h = layer(h, pos32, grid_windows(coords32, w, (i % 2) * (w // 2)))
        return h, self.head8(h)

    # ---- 8 cm sub-cells (selected) -> 2 cm occupancy
    def stage8(self, H, coords32, parent32, sub8, coords8, pos8, pos32):
        s = self.to8(H[parent32]) + self.pos8[sub8].to(H.dtype)
        cross = neighbour_cross(parent32, coords32)
        w = self.d.grid_window
        for i, layer in enumerate(self.pt):
            s = layer(s, pos8, grid_windows(coords8, w, (i % 2) * (w // 2)), ctx=H, ctx_pos=pos32, cross=cross)
        return s, self.head2(s)

    # ---- 2 cm cells (selected) -> K logits
    def stage2(self, s8, coords8, parent8, sub2, coords2, pos2, pos8):
        s = self.to2(s8[parent8]) + self.pos2[sub2].to(s8.dtype)
        cross = neighbour_cross(parent8, coords8)
        for i, layer in enumerate(self.ft):
            s = layer(s, pos2, serial_windows(coords2, self.d.serial_window, i), ctx=s8, ctx_pos=pos8, cross=cross)
        return s, self.headk(s)

    # ---- Gaussians of every selected 2 cm cell, K of them active
    def gaussians(self, s2, coords2, pos2, center2, size2: float, K):
        d, n = self.d, len(s2)
        k = d.k_cap
        active = torch.arange(k, device=s2.device)[None] < K[:, None]
        q = self.slot_emb[None].to(s2.dtype) + self.k_emb(K)[:, None].to(s2.dtype) + self.slot_in(s2)[:, None]
        for layer in self.slot_layers:
            q = layer(q, active)
        rel = 0.75 * torch.tanh(self.xyz(q).float())                               # in 2 cm cells, |rel| < 0.75
        f_pos = self.fpos(q)
        setf = self.a_set(torch.cat([fourier(rel, FB).to(q.dtype), f_pos], -1))
        am = active[..., None]
        cnt = active.sum(1, keepdim=True).clamp_min(1)
        mean = (setf * am).sum(1) / cnt
        mx = setf.masked_fill(~am, -1e4).max(1).values
        a = self.a_in(s2) + self.a_merge(torch.cat([mean, mx], -1))
        self_cross = neighbour_cross(torch.arange(n, device=s2.device), coords2)
        for i, layer in enumerate(self.at):
            a = layer(a, pos2, serial_windows(coords2, d.serial_window, i + 1), ctx=s2, ctx_pos=pos2, cross=self_cross)
        for i, layer in enumerate(self.joint):
            a, s2 = layer(a, s2, pos2, serial_windows(coords2, d.serial_window, i))
        h = self.g_in(torch.cat([a[:, None].expand(-1, k, -1), q, fourier(rel, FB).to(q.dtype), f_pos], -1))
        for layer in self.g_layers:
            h = layer(h, active)
        raw = self.g_out(h).float()
        means = center2[:, None] + size2 * (rel + 0.25 * torch.tanh(raw[..., 11:14]))
        quat = raw[..., 4:8] + raw.new_tensor([1, 0, 0, 0])
        return dict(means=means,
                    colors=torch.sigmoid(raw[..., 0:3]),
                    opacities=torch.sigmoid(raw[..., 3] - 2) * active,
                    quats=F.normalize(quat, dim=-1, eps=1e-8),
                    scales=size2 * (raw[..., 8:11] - 1).clamp(-8, self.max_scale_log).exp()), active


class DenseVAE(nn.Module):
    """Chorus backbone (`backbone`) + Encoder (`encoder`) + Decoder (`decoder`). The backbone always runs in eval mode
    (no drop-path, frozen normalisation statistics); whether it receives gradients is set by the trainer."""

    def __init__(self, chorus: ChorusConfig, d: DenseV3, root_size: float = 2.56, *, backbone: nn.Module | None = None,
                 initialize: bool = False):
        super().__init__()
        self.chorus, self.dense = chorus, d
        self.backbone = make_backbone(chorus) if backbone is None else backbone
        if initialize:
            initialize_backbone(self.backbone, chorus)
        self.cell = root_size / 2 ** d.cell_depth
        self.encoder = Encoder(d, tuple(chorus.channels), self.cell)
        self.decoder = Decoder(d, self.cell)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    @classmethod
    def from_pretrained(cls, path_or_repo="GaussianDiT/GaussianVAE", subfolder: str | None = None,
                        revision: str | None = None, device="cpu", **hub_kwargs) -> "DenseVAE":
        """Weights + VAEConfig (`.vae_config`) from a model directory or a Hugging Face Hub repo."""
        from gaussiandit.hub import load_pretrained
        from gaussiandit.vae.config import VAEConfig
        config, state = load_pretrained(path_or_repo, subfolder, revision, **hub_kwargs)
        cfg = VAEConfig.from_dict({k: v for k, v in config.items() if k not in ("model_type", "update")})
        model = cls(cfg.chorus, cfg.dense, cfg.lattice.root_size)
        model.load_state_dict(state, strict=True)
        model.vae_config, model.update = cfg, int(config.get("update", 0))
        return model.to(device).eval().requires_grad_(False)

    def save_pretrained(self, directory, cfg, update: int = 0) -> None:
        """config.json (the VAEConfig, machine-specific paths cleared) + model.safetensors."""
        from gaussiandit.hub import save_pretrained
        d = cfg.as_dict()
        d["chorus"]["checkpoint"] = ""
        d["data"] = dict(d["data"], train_manifest="", val_manifest="")
        save_pretrained(directory, dict(model_type="gaussiandit-vae", update=int(update), **d), self.state_dict())

    def posterior(self, enc: dict, std: torch.Tensor | None = None) -> DiagonalGaussian:
        """q(z | x) of every dense 32 cm cell: the encoder's RMS-normalized mean and the given (not learned) std."""
        return DiagonalGaussian(self.encoder(enc), std)


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())

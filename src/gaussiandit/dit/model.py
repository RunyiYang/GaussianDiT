"""GaussianDiT: the flow-matching Transformer over whole-scene latent tokens (gaussiandit.dit.tokens).

  build_model(cfg) -> GaussianDiT;  loss(model, batch, generator) -> (loss, terms);
  sample(model, batch, steps, generator) -> x0 [N, D]

Rectified flow, t in [0, 1], t = 0 clean: x_t = (1 - t) x0 + t eps. The network predicts x0; the loss is the
velocity-space error ((x0_hat - x0) / max(t, t_min))^2 (x-prediction with a v-loss). t ~ logit-normal per scene,
shifted toward noise (t_shift 6) for the high-dimensional tokens. Tokens of a scene attend to each other (full
attention per scene, varlen), 3D RoPE on metric positions, absolute height as a Fourier embedding, adaLN-zero
conditioning on t. Known (context) tokens get a small t and no loss, which trains scene completion with the same
network; sampling holds them at their (lightly noised) values.

Released models: GaussianDiT-B (width 1024, depth 16) and GaussianDiT-L (width 1280, depth 20), head_dim 64.

    model = GaussianDiT.from_pretrained("GaussianDiT/GaussianDiT-B")      # Hub repo id or local directory
    model.latent_map                                                      # {"mean": [512], "scale": float}
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from gaussiandit.vae.attention import Groups, Rope3D, attend


def _timestep(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    f = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    a = t.float()[:, None] * 1000.0 * f[None]
    return torch.cat([a.cos(), a.sin()], -1)


def _fourier(x: torch.Tensor, bands: int, max_wl: float = 32.0, min_wl: float = 0.25) -> torch.Tensor:
    wl = torch.logspace(math.log10(min_wl), math.log10(max_wl), bands, device=x.device)
    a = x.float()[:, None] * (2 * math.pi / wl)[None]
    return torch.cat([a.cos(), a.sin()], -1)


class Block(nn.Module):
    def __init__(self, width: int, head_dim: int, mlp_ratio: float, rope: Rope3D):
        super().__init__()
        self.h, self.d = width // head_dim, head_dim
        self.n1 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.n2 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(width, 3 * width)
        self.qn = nn.RMSNorm(head_dim, eps=1e-6)
        self.kn = nn.RMSNorm(head_dim, eps=1e-6)
        self.proj = nn.Linear(width, width)
        hidden = int(width * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(width, hidden), nn.GELU(approximate="tanh"), nn.Linear(hidden, width))
        self.ada = nn.Linear(width, 6 * width)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)
        self.rope = rope

    def forward(self, x, c, pos, g: Groups):
        s1, b1, g1, s2, b2, g2 = self.ada(F.silu(c)).chunk(6, -1)
        h = self.n1(x) * (1 + s1) + b1
        q, k, v = self.qkv(h).view(len(x), 3, self.h, self.d).unbind(1)
        q, k = self.rope(self.qn(q), pos), self.rope(self.kn(k), pos)
        a = attend(q.to(v.dtype), k.to(v.dtype), v, g.cu, g.cu, g.max_len, g.max_len).reshape(len(x), -1)
        x = x + g1 * self.proj(a)
        return x + g2 * self.mlp(self.n2(x) * (1 + s2) + b2)


class GaussianDiT(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        D, W = cfg["token_dim"], cfg.get("width", 768)
        hd = cfg.get("head_dim", 64)
        self.inp = nn.Linear(D, W)
        self.t_emb = nn.Sequential(nn.Linear(256, W), nn.SiLU(), nn.Linear(W, W))
        self.h_emb = nn.Linear(2 * 16, W)
        rope = Rope3D(hd, cfg.get("rope_min_wl", 0.64), cfg.get("rope_max_wl", 64.0))
        self.blocks = nn.ModuleList(Block(W, hd, cfg.get("mlp_ratio", 4.0), rope) for _ in range(cfg.get("depth", 12)))
        self.nf = nn.LayerNorm(W, elementwise_affine=False, eps=1e-6)
        self.ada_f = nn.Linear(W, 2 * W)
        self.out = nn.Linear(W, D)
        for m in (self.ada_f, self.out):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    @classmethod
    def from_pretrained(cls, path_or_repo, subfolder: str | None = None, revision: str | None = None, device="cpu",
                        **hub_kwargs) -> "GaussianDiT":
        """Weights + config from a model directory (config.json, model.safetensors) or a Hugging Face Hub repo."""
        from gaussiandit.hub import load_pretrained
        config, state = load_pretrained(path_or_repo, subfolder, revision, **hub_kwargs)
        model = cls(config["model"])
        model.load_state_dict(state, strict=True)
        model.latent_map = config.get("latent_map")
        model.pretrained_config = config
        return model.to(device).eval().requires_grad_(False)

    def save_pretrained(self, directory, latent_map: dict, **extra) -> None:
        """config.json ({model, latent_map, **extra}) + model.safetensors."""
        from gaussiandit.hub import save_pretrained
        save_pretrained(directory, dict(model_type="gaussiandit", model=dict(self.cfg), latent_map=latent_map, **extra),
                        self.state_dict())

    def forward(self, x_t, t, pos, seq_counts, cond=None):
        g = Groups.contiguous(seq_counts)
        c = self.t_emb(_timestep(t, 256))
        x = self.inp(x_t) + self.h_emb(_fourier(pos[:, 2], 16))
        for blk in self.blocks:
            x = blk(x, c, pos, g)
        s, b = self.ada_f(F.silu(c)).chunk(2, -1)
        return dict(x0=self.out(self.nf(x) * (1 + s) + b))


def build_model(cfg: dict) -> GaussianDiT:
    return GaussianDiT(cfg)


def _shift(t: torch.Tensor, s: float) -> torch.Tensor:
    return s * t / (1 + (s - 1) * t)


def _scene_t(seq_counts: torch.Tensor, generator, device, shift: float, mean: float = 0.0) -> torch.Tensor:
    u = torch.randn(len(seq_counts), device=device, generator=generator) + mean
    return torch.repeat_interleave(_shift(torch.sigmoid(u), shift), seq_counts.to(device))


def loss(model, batch, generator):
    """Flow-matching loss of a token batch (varlen scenes); batch["known"] marks context tokens (no loss)."""
    m = getattr(model, "module", model)
    cfg = m.cfg
    x0 = batch["x0"].float()
    t = _scene_t(batch["seq_counts"], generator, x0.device, cfg.get("t_shift", 3.0))
    known = batch["known"]
    t = torch.where(known, torch.rand(len(t), device=x0.device, generator=generator) * 0.1, t)
    eps = torch.randn(x0.shape, device=x0.device, generator=generator)
    xt = (1 - t[:, None]) * x0 + t[:, None] * eps
    x0_hat = model(xt, t, batch["pos"], batch["seq_counts"])["x0"].float()
    err = (x0_hat - x0) / t.clamp_min(cfg.get("t_min", 0.05))[:, None]
    w = (~known).float()
    sq = err.square()
    fw = cfg.get("flag_weight", 1.0)   # the 8 presence flags are 8 of 8F+8 dims; > 1 counters under-generated cells
    if fw != 1.0:
        sq = torch.cat([sq[:, :-8], sq[:, -8:] * fw], 1)
    l = (sq.mean(-1) * w).sum() / w.sum().clamp_min(1)
    with torch.no_grad():
        mse = ((x0_hat - x0).square()[:, :-8].mean(-1) * w).sum() / w.sum().clamp_min(1)
        flag_acc = (((x0_hat[:, -8:] > 0) == (x0[:, -8:] > 0)).float().mean(-1) * w).sum() / w.sum().clamp_min(1)
    return l, dict(x0_mse=mse, flag_acc=flag_acc, t_mean=t.mean())


@torch.no_grad()
def sample(model, batch, steps: int = 50, generator=None):
    """Euler steps on the velocity implied by the x0 prediction, t: 1 -> 0 on the training shift; known tokens are
    held at their (lightly noised) true values. batch: x0 [N, D] (read only where known), pos, seq_counts, known."""
    m = getattr(model, "module", model)
    dev = batch["pos"].device
    n, D = batch["x0"].shape
    known = batch["known"]
    x = torch.randn(n, D, device=dev, generator=generator)
    ts = _shift(torch.linspace(1, 0, steps + 1, device=dev), m.cfg.get("t_shift", 3.0))
    x0_known = batch["x0"].float()
    for i in range(steps):
        t, tn = ts[i], ts[i + 1]
        tt = torch.full((n,), float(t), device=dev)
        if known.any():
            tk = torch.full((n,), 0.02, device=dev)
            noise = torch.randn(n, D, device=dev, generator=generator)
            x = torch.where(known[:, None], (1 - tk[:, None]) * x0_known + tk[:, None] * noise, x)
            tt = torch.where(known, tk, tt)
        x0_hat = model(x, tt, batch["pos"], batch["seq_counts"])["x0"].float()
        v = (x - x0_hat) / t
        if tn <= 0:
            x = x0_hat
            break
        x = x + (tn - t) * v
    return torch.where(known[:, None], x0_known, x)

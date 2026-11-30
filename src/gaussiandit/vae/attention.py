"""Variable-length attention for the dense VAE.

Every attention here runs over groups of tokens: windows of a regular grid, chunks of a Morton-serialized
point set, the kv neighbourhood of a parent cell, or the slots of one cell. Groups are contiguous runs of a
permuted token order described by int32 prefix sums (``cu``), the flash-attn varlen layout; masks never
appear as -inf entries, removed tokens are simply not in the arrays. On CUDA with half precision the flash
kernel runs; elsewhere a padded scaled_dot_product_attention reference gives the same result.

Positions are metres in one frame per visit, so every RoPE (grid cells, sub-cells, 2 cm cells, Gaussians)
agrees on relative offsets between token kinds.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

try:  # optional CUDA kernel; the reference path below is exact
    from flash_attn import flash_attn_varlen_func
except Exception:  # pragma: no cover - depends on the environment
    flash_attn_varlen_func = None

KEY_BIAS = 1 << 20


def pack3(c: torch.Tensor) -> torch.Tensor:
    """Integer coordinates (|c| < 2^20) -> one sortable int64 key."""
    c = c.long() + KEY_BIAS
    return (c[..., 0] << 42) | (c[..., 1] << 21) | c[..., 2]


def _spread(x: torch.Tensor) -> torch.Tensor:
    x = x & 0x1FFFFF
    x = (x | (x << 32)) & 0x1F00000000FFFF
    x = (x | (x << 16)) & 0x1F0000FF0000FF
    x = (x | (x << 8)) & 0x100F00F00F00F00F
    x = (x | (x << 4)) & 0x10C30C30C30C30C3
    x = (x | (x << 2)) & 0x1249249249249249
    return x


def morton(c: torch.Tensor) -> torch.Tensor:
    """Z-order code of non-negative integer coordinates < 2^21."""
    c = c.long()
    return (_spread(c[..., 0]) << 2) | (_spread(c[..., 1]) << 1) | _spread(c[..., 2])


@dataclass
class Groups:
    """A permutation that makes every group contiguous, and the groups' prefix sums."""
    order: torch.Tensor      # [N] token index at each permuted position
    cu: torch.Tensor         # [G+1] int32
    max_len: int

    @staticmethod
    def from_keys(keys: torch.Tensor) -> "Groups":
        order = torch.argsort(keys, stable=True)
        _, counts = torch.unique_consecutive(keys[order], return_counts=True)
        return Groups(order, F.pad(counts.cumsum(0), (1, 0)).int(), int(counts.max()) if len(counts) else 0)

    @staticmethod
    def contiguous(counts: torch.Tensor) -> "Groups":
        """Tokens already stored group after group."""
        n = int(counts.sum())
        return Groups(torch.arange(n, device=counts.device), F.pad(counts.cumsum(0), (1, 0)).int(),
                      int(counts.max()) if len(counts) else 0)


def grid_windows(coords: torch.Tensor, window: int, shift: int) -> Groups:
    """Cubic windows of `window` cells per side over integer cell coordinates, offset by `shift` cells."""
    return Groups.from_keys(pack3(torch.div(coords.long() + shift, window, rounding_mode="floor")))


def serial_windows(coords: torch.Tensor, window: int, variant: int) -> Groups:
    """Chunks of `window` consecutive tokens along a Morton curve. Variants permute the axes and move the
    chunk boundaries by half a window, so consecutive layers mix across chunk borders."""
    perm = [(0, 1, 2), (1, 2, 0), (2, 0, 1)][variant % 3]
    c = coords.long()
    c = c - c.min(0).values
    order = torch.argsort(morton(c[:, perm]), stable=True)
    n = len(order)
    offset = (window // 2) if variant % 2 else 0
    first = window - offset if offset else window
    starts = torch.arange(first, n, window, device=coords.device) if n > first else torch.zeros(0, dtype=torch.long, device=coords.device)
    cu = torch.cat([starts.new_zeros(1), starts, starts.new_full((1,), n)]).unique_consecutive().int()
    lens = cu[1:] - cu[:-1]
    return Groups(order, cu, int(lens.max()) if len(lens) else 0)


# Sequences per varlen call: the CUDA grid limit is 65,535, but flash-attn's varlen backward also pads its fp32 dq
# accumulator by 128 rows per sequence ([total_q + 128 x groups, heads, head_dim]), which reached 12 GB for the
# one-query-per-group neighbour cross-attention (D1 job 1123346 OOM at update ~980). Splitting bounds that buffer to
# ~1-2 GB per call; each chunk is its own autograd node, so backward frees them one at a time.
MAX_GROUPS = 4096


def attend(q, k, v, cu_q, cu_k, max_q: int, max_k: int) -> torch.Tensor:
    """q [Nq,H,D], k/v [Nk,H,D], already grouped contiguously. Every group needs >= 1 key."""
    g = len(cu_q) - 1
    if g > MAX_GROUPS:
        out = []
        for a in range(0, g, MAX_GROUPS):
            b = min(g, a + MAX_GROUPS)
            qa, qb, ka, kb = int(cu_q[a]), int(cu_q[b]), int(cu_k[a]), int(cu_k[b])
            out.append(attend(q[qa:qb], k[ka:kb], v[ka:kb], cu_q[a:b + 1] - qa, cu_k[a:b + 1] - ka, max_q, max_k))
        return torch.cat(out)
    if q.is_cuda and flash_attn_varlen_func is not None and q.dtype in (torch.float16, torch.bfloat16):
        return flash_attn_varlen_func(q.contiguous(), k.contiguous(), v.contiguous(), cu_q, cu_k, max_q, max_k)
    g = len(cu_q) - 1
    lq, lk = (cu_q[1:] - cu_q[:-1]).long(), (cu_k[1:] - cu_k[:-1]).long()
    gq = torch.repeat_interleave(torch.arange(g, device=q.device), lq)
    gk = torch.repeat_interleave(torch.arange(g, device=q.device), lk)
    pq = torch.arange(len(q), device=q.device) - cu_q[:-1].long()[gq]
    pk = torch.arange(len(k), device=q.device) - cu_k[:-1].long()[gk]
    h, d = q.shape[1:]
    Q = q.new_zeros(g, max_q, h, d)
    K = k.new_zeros(g, max_k, h, d)
    V = v.new_zeros(g, max_k, h, d)
    Q[gq, pq], K[gk, pk], V[gk, pk] = q, k, v
    mask = torch.arange(max_k, device=q.device)[None] < lk[:, None]
    out = F.scaled_dot_product_attention(Q.transpose(1, 2), K.transpose(1, 2), V.transpose(1, 2),
                                         attn_mask=mask[:, None, None, :])
    return out.transpose(1, 2)[gq, pq]


class Rope3D(nn.Module):
    """Rotary embedding over metric xyz: head_dim // 6 frequency pairs per axis, log-spaced wavelengths."""

    def __init__(self, head_dim: int, min_wavelength: float, max_wavelength: float):
        super().__init__()
        f = head_dim // 6
        if f < 1:
            raise ValueError("head_dim must be >= 6 for 3D RoPE")
        self.rot = 6 * f
        wl = torch.logspace(math.log10(min_wavelength), math.log10(max_wavelength), f)
        self.register_buffer("inv", 2 * math.pi / wl, persistent=False)

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        n, h, d = x.shape
        ang = (pos.float()[:, :, None] * self.inv[None, None]).flatten(1)          # [N, 3f]
        cos, sin = ang.cos()[:, None], ang.sin()[:, None]
        xr = x[..., :self.rot].float().reshape(n, h, -1, 2)
        a, b = xr[..., 0], xr[..., 1]
        out = torch.stack([a * cos - b * sin, a * sin + b * cos], -1).reshape(n, h, self.rot)
        return torch.cat([out.to(x.dtype), x[..., self.rot:]], -1)


def mlp(dim: int, hidden: int, out: int | None = None) -> nn.Sequential:
    return nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, out or dim))


@dataclass
class Cross:
    """Cross-attention routing: query groups (permutation of queries) and the kv rows of each group."""
    q: Groups
    kv_index: torch.Tensor   # [Nk] rows of the context, group after group
    cu_k: torch.Tensor       # [G+1] int32
    max_k: int


def neighbour_cross(parent_of_query: torch.Tensor, ctx_coords: torch.Tensor, radius: int = 1) -> Cross:
    """Queries attend to the context cells within Chebyshev `radius` of their parent cell (the parent is the
    context row `parent_of_query`; context cells are identified by integer coordinates)."""
    q = Groups.from_keys(parent_of_query)
    parents = parent_of_query[q.order][q.cu[:-1].long()]                       # one parent per group
    keys = pack3(ctx_coords)
    sk, si = torch.sort(keys)
    r = torch.arange(-radius, radius + 1, device=ctx_coords.device)
    off = torch.stack(torch.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
    want = pack3(ctx_coords[parents][:, None] + off[None])                     # [G, 27]
    pos = torch.searchsorted(sk, want).clamp_max(len(sk) - 1)
    hit = sk[pos] == want
    rows = si[pos]
    counts = hit.sum(1)
    return Cross(q, rows[hit], F.pad(counts.cumsum(0), (1, 0)).int(), int(counts.max()))


class Layer(nn.Module):
    """Pre-norm transformer layer: grouped self-attention (+ optional grouped cross-attention) + FFN."""

    def __init__(self, dim: int, head_dim: int, rope: Rope3D | None, ctx_dim: int | None = None,
                 ctx_rope: bool = True, mlp_ratio: float = 4.0):
        super().__init__()
        self.h, self.d = dim // head_dim, head_dim
        self.rope = rope
        self.n1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.cross = ctx_dim is not None
        if self.cross:
            self.ctx_rope = ctx_rope
            self.nc, self.nctx = nn.LayerNorm(dim), nn.LayerNorm(ctx_dim)
            self.q = nn.Linear(dim, dim)
            self.kv = nn.Linear(ctx_dim, 2 * dim)
            self.cproj = nn.Linear(dim, dim)
        self.n2 = nn.LayerNorm(dim)
        self.ffn = mlp(dim, int(dim * mlp_ratio))

    def _self(self, x, pos, g: Groups):
        n = len(x)
        q, k, v = self.qkv(self.n1(x)).view(n, 3, self.h, self.d).unbind(1)
        if self.rope is not None:
            q, k = self.rope(q, pos), self.rope(k, pos)
        o = attend(q[g.order], k[g.order], v[g.order], g.cu, g.cu, g.max_len, g.max_len)
        out = torch.empty_like(o)
        out[g.order] = o
        return self.proj(out.reshape(n, -1))

    def _cross(self, x, pos, ctx, ctx_pos, c: Cross):
        n = len(x)
        q = self.q(self.nc(x)).view(n, self.h, self.d)
        k, v = self.kv(self.nctx(ctx[c.kv_index])).view(len(c.kv_index), 2, self.h, self.d).unbind(1)
        if self.rope is not None and self.ctx_rope:
            q, k = self.rope(q, pos), self.rope(k, ctx_pos[c.kv_index])
        o = attend(q[c.q.order], k, v, c.q.cu, c.cu_k, c.q.max_len, c.max_k)
        out = torch.empty_like(o)
        out[c.q.order] = o
        return self.cproj(out.reshape(n, -1))

    def forward(self, x, pos, groups: Groups, ctx=None, ctx_pos=None, cross: Cross | None = None):
        x = x + self._self(x, pos, groups)
        if self.cross:
            x = x + self._cross(x, pos, ctx, ctx_pos, cross)
        return x + self.ffn(self.n2(x))


class JointLayer(nn.Module):
    """MM-DiT style two-stream layer: separate weights per stream, one attention over both streams' tokens of
    each window (= self-attention within each stream + cross-attention both ways). Both streams hold one
    token per cell, so a window's sequence is [its stream-a tokens, its stream-b tokens]."""

    def __init__(self, dim: int, head_dim: int, rope: Rope3D, mlp_ratio: float = 4.0):
        super().__init__()
        self.h, self.d, self.rope = dim // head_dim, head_dim, rope
        self.n1 = nn.ModuleList([nn.LayerNorm(dim), nn.LayerNorm(dim)])
        self.qkv = nn.ModuleList([nn.Linear(dim, 3 * dim), nn.Linear(dim, 3 * dim)])
        self.proj = nn.ModuleList([nn.Linear(dim, dim), nn.Linear(dim, dim)])
        self.n2 = nn.ModuleList([nn.LayerNorm(dim), nn.LayerNorm(dim)])
        self.ffn = nn.ModuleList([mlp(dim, int(dim * mlp_ratio)), mlp(dim, int(dim * mlp_ratio))])

    @staticmethod
    def joint_index(g: Groups) -> tuple[torch.Tensor, torch.Tensor]:
        n = len(g.order)
        lens = (g.cu[1:] - g.cu[:-1]).long()
        win = torch.repeat_interleave(torch.arange(len(lens), device=g.order.device), lens)
        p = torch.arange(n, device=g.order.device) - g.cu[:-1].long()[win]
        base = 2 * g.cu[:-1].long()[win]
        idx = torch.empty(2 * n, dtype=torch.long, device=g.order.device)
        idx[base + p] = g.order
        idx[base + lens[win] + p] = g.order + n
        return idx, (2 * g.cu).int()

    def forward(self, a, b, pos, g: Groups):
        n = len(a)
        qkv = [self.qkv[i](self.n1[i](x)).view(n, 3, self.h, self.d).unbind(1) for i, x in enumerate((a, b))]
        q = torch.cat([self.rope(qkv[0][0], pos), self.rope(qkv[1][0], pos)])
        k = torch.cat([self.rope(qkv[0][1], pos), self.rope(qkv[1][1], pos)])
        v = torch.cat([qkv[0][2], qkv[1][2]])
        idx, cu = self.joint_index(g)
        o = attend(q[idx], k[idx], v[idx], cu, cu, 2 * g.max_len, 2 * g.max_len)
        out = torch.empty_like(o)
        out[idx] = o
        out = out.reshape(2 * n, -1)
        a = a + self.proj[0](out[:n])
        b = b + self.proj[1](out[n:])
        a = a + self.ffn[0](self.n2[0](a))
        b = b + self.ffn[1](self.n2[1](b))
        return a, b


class SlotLayer(nn.Module):
    """Attention among the (<= k_cap) slots of each cell, padded: [cells, k_cap, dim] with an active mask."""

    def __init__(self, dim: int, head_dim: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.h, self.d = dim // head_dim, head_dim
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.ffn = mlp(dim, int(dim * mlp_ratio))

    def forward(self, x: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        # Explicit einsum (s <= k_cap): SDPA kernels reject the millions-of-cells batch of a full-unit decode.
        c, s, _ = x.shape
        q, k, v = self.qkv(self.n1(x)).view(c, s, 3, self.h, self.d).unbind(2)            # [c, s, h, d]
        mask = active[:, None, None, :] | ~active.any(-1)[:, None, None, None]   # a cell with no active slot attends to all
        att = torch.einsum("cqhd,ckhd->chqk", q.float(), k.float()) / self.d ** 0.5
        att = att.masked_fill(~mask, float("-inf")).softmax(-1)
        o = torch.einsum("chqk,ckhd->cqhd", att, v.float()).to(x.dtype)
        x = x + self.proj(o.reshape(c, s, -1))
        return x + self.ffn(self.n2(x))


def fourier(x: torch.Tensor, bands: int) -> torch.Tensor:
    """[..., 3] in roughly [-1, 1] -> [..., 3 + 6 bands]."""
    freq = (2.0 ** torch.arange(bands, device=x.device, dtype=torch.float32)) * math.pi
    ang = x.float()[..., None, :] * freq[:, None]
    return torch.cat([x.float(), ang.sin().flatten(-2), ang.cos().flatten(-2)], -1)


def segment_softmax_pool(x: torch.Tensor, score: torch.Tensor, seg: torch.Tensor, n: int) -> torch.Tensor:
    """Attention pooling of rows x [M, C] into n segments with logits score [M]: sum softmax(score) x, plus the
    segment max; returns [n, 2C]."""
    s = score.float()
    smax = torch.full((n,), -1e30, device=x.device).scatter_reduce(0, seg, s, "amax", include_self=True)
    w = (s - smax[seg]).exp()
    den = torch.zeros(n, device=x.device).index_add_(0, seg, w)
    w = (w / den[seg].clamp_min(1e-20)).to(x.dtype)
    avg = torch.zeros(n, x.shape[1], device=x.device, dtype=x.dtype).index_add_(0, seg, x * w[:, None])
    mx = torch.full((n, x.shape[1]), -1e30, device=x.device, dtype=torch.float32).scatter_reduce(
        0, seg[:, None].expand_as(x), x.float(), "amax", include_self=True).to(x.dtype)
    return torch.cat([avg, mx], -1)

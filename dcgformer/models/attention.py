"""Surface-Anchored Attention (SAA).

The bottleneck tokens (B, D, Hb, W, C) attend along the three axes of the
volume. The predicted retinal surfaces enter the attention operator in three
ways:

* surface-conditioned inter-B-scan alignment: before the depth attention each
  token column is shifted by the offset of the mean surface height of its
  B-scan from the volume mean, so that tokens of the same anatomy meet across
  misaligned B-scans; the shift is undone afterwards;
* curvature-adaptive attention spans: a Gaussian relative-distance bias whose
  width (span) is predicted per query and head from the local surface
  curvature (depth and width attention);
* confidence-gated geometric guidance: the curvature features and the
  alignment shift are scaled by a learned gate of the surface confidence.
"""
import math
from typing import Dict, Optional

import torch
import torch.nn as nn

from .blocks import StochasticDepth
from .geometry import lift_to_tokens, shift_columns, zscore


class SpanPredictor(nn.Module):
    """Query-dependent Gaussian attention span per head (in grid units).

    sigma = sigma_min * (sigma_max / sigma_min) ** sigmoid(b_head + W f), where f are the
    curvature features of the query token. The bias starts at ``sigma_init`` and the
    curvature weights at a negative prior (more curvature -> narrower span).
    """

    def __init__(self, num_heads: int, sigma_min: float, sigma_max: float, sigma_init: float,
                 use_curvature: bool = True, n_feat: int = 2, prior: float = -1.0):
        super().__init__()
        self.sigma_min, self.sigma_max = float(sigma_min), float(sigma_max)
        self.log_ratio = math.log(self.sigma_max / self.sigma_min)
        u0 = min(max(math.log(float(sigma_init) / self.sigma_min) / self.log_ratio, 1e-3), 1 - 1e-3)
        z0 = math.log(u0 / (1 - u0))
        self.use_curvature = bool(use_curvature)
        self.bias = nn.Parameter(torch.full((num_heads,), z0))
        if self.use_curvature:
            self.proj = nn.Linear(n_feat, num_heads)
            nn.init.constant_(self.proj.weight, float(prior))
            nn.init.zeros_(self.proj.bias)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        """feat: (B, D, Hb, W, n_feat) -> sigma (B, D, Hb, W, heads)."""
        z = self.bias.view(1, 1, 1, 1, -1).expand(*feat.shape[:4], -1)
        if self.use_curvature:
            z = z + self.proj(feat.to(self.proj.weight.dtype))
        return self.sigma_min * torch.exp(torch.sigmoid(z.float()) * self.log_ratio)


class AxialAttention(nn.Module):
    """Multi-head self-attention along one axis with an optional Gaussian span bias -d^2 / (2 sigma^2)."""

    def __init__(self, dim: int, num_heads: int, dropout: float):
        super().__init__()
        assert dim % num_heads == 0
        self.h, self.hd = num_heads, dim // num_heads
        self.scale = self.hd ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, sigma: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x: (N, L, C) sequences; sigma: (N, L, heads) span of every query (or None)."""
        Bx, L, C = x.shape
        qkv = self.qkv(x).reshape(Bx, L, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (N, h, L, L)
        if sigma is not None:
            pos = torch.arange(L, device=x.device, dtype=torch.float32)
            d2 = (pos.view(1, L) - pos.view(L, 1)) ** 2
            s = sigma.permute(0, 2, 1).float().unsqueeze(-1)  # (N, h, L, 1)
            attn = attn + (-(d2.view(1, 1, L, L)) / (2.0 * s * s)).to(attn.dtype)
        attn = self.drop(attn.softmax(dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(Bx, L, C)
        return self.proj(out)


class SAABlock(nn.Module):
    """One SAA block: aligned depth attention -> height attention -> width attention -> MLP (pre-norm, residual)."""

    def __init__(self, dim: int, num_heads: int, Wb: int, Dmax: int, dropout: float,
                 mlp_ratio: float = 4.0, sd_rate: float = 0.0):
        super().__init__()
        self.n1, self.n2, self.n3, self.n4 = (nn.LayerNorm(dim) for _ in range(4))
        self.attn_d = AxialAttention(dim, num_heads, dropout)
        self.attn_h = AxialAttention(dim, num_heads, dropout)
        self.attn_w = AxialAttention(dim, num_heads, dropout)
        self.span_d = SpanPredictor(num_heads, 0.5, float(Dmax), 2.0)
        self.span_w = SpanPredictor(num_heads, 0.75, float(Wb), 4.0)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dim), nn.Dropout(dropout))
        self.sd = StochasticDepth(sd_rate)
        self.last_sigma: Dict[str, torch.Tensor] = {}

    def zero_init_residuals(self):
        """Identity block at initialisation (zero output projections)."""
        for mod in (self.attn_d.proj, self.attn_h.proj, self.attn_w.proj, self.mlp[3]):
            nn.init.zeros_(mod.weight)
            nn.init.zeros_(mod.bias)

    def forward(self, x: torch.Tensor, geo: Dict[str, torch.Tensor]) -> torch.Tensor:
        B, D, Hb, W, C = x.shape
        sig_d = self.span_d(geo["feat_d"])  # (B, D, Hb, W, heads)
        sig_w = self.span_w(geo["feat_w"])
        self.last_sigma = {"d": sig_d.detach(), "w": sig_w.detach()}

        # depth axis (across B-scans) in surface-aligned coordinates, curvature-adaptive span
        y = shift_columns(self.n1(x), geo["align_delta"])
        y_d = y.permute(0, 2, 3, 1, 4).reshape(B * Hb * W, D, C)
        s_d = sig_d.permute(0, 2, 3, 1, 4).reshape(B * Hb * W, D, -1)
        y_d = self.attn_d(y_d, s_d).view(B, Hb, W, D, C).permute(0, 3, 1, 2, 4)
        y_d = shift_columns(y_d, -geo["align_delta"])
        x = x + self.sd(y_d)

        # height axis (across layers), no span bias
        y = self.n2(x).permute(0, 1, 3, 2, 4).reshape(B * D * W, Hb, C)
        y = self.attn_h(y).view(B, D, W, Hb, C).permute(0, 1, 3, 2, 4)
        x = x + self.sd(y)

        # width axis (along the B-scan), curvature-adaptive span
        y = self.n3(x).reshape(B * D * Hb, W, C)
        s_w = sig_w.reshape(B * D * Hb, W, -1)
        y = self.attn_w(y, s_w).view(B, D, Hb, W, C)
        x = x + self.sd(y)

        return x + self.sd(self.mlp(self.n4(x)))


class SurfaceAnchoredBottleneck(nn.Module):
    """Stack of SAA blocks on the stride-8 bottleneck features.

    Args:
        dim: channels of the bottleneck features.
        Dmax: maximum number of B-scans (size of the learned depth position table).
        Hb, Wb: bottleneck grid height and width.
    """

    def __init__(self, dim: int, num_heads: int, num_blocks: int, Dmax: int, Hb: int, Wb: int,
                 dropout: float, mlp_ratio: float = 4.0, stochastic_depth_rate: float = 0.0):
        super().__init__()
        self.Hb, self.Wb = Hb, Wb
        self.pos_d = nn.Parameter(torch.randn(1, Dmax, 1, 1, dim) * 0.02)
        self.pos_w = nn.Parameter(torch.randn(1, 1, 1, Wb, dim) * 0.02)
        self.pos_h = nn.Parameter(torch.randn(1, 1, Hb, 1, dim) * 0.02)
        rates = [stochastic_depth_rate * i / max(1, num_blocks - 1) for i in range(num_blocks)]
        self.blocks = nn.ModuleList([
            SAABlock(dim, num_heads, Wb, Dmax, dropout, mlp_ratio=mlp_ratio, sd_rate=rates[i])
            for i in range(num_blocks)
        ])

    def geometry(self, h_grid: torch.Tensor, curv: Dict[str, torch.Tensor], gate: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Per-token geometric inputs of the SAA blocks.

        h_grid: (B, S, D, W) coarse surfaces in grid rows; curv: their curvature maps;
        gate: (B, S, D, W) confidence gate in [0, 1].
        """
        Hb = self.Hb
        hg = h_grid.detach().float()

        def lift(key):
            return lift_to_tokens(curv[key].detach().float(), hg, Hb)

        kw = torch.log1p(lift("kappa_w").abs())
        kd = torch.log1p(lift("kappa_d").abs())
        cv = torch.log1p(lift("curvedness"))
        kw, kd, cv = (zscore(v, dims=(1, 2, 3)).unsqueeze(-1) for v in (kw, kd, cv))
        mean_h = hg.mean(dim=1)  # (B, D, W): mean surface height of every column
        gcol = gate.float().mean(dim=1)  # (B, D, W): column gate
        return {
            "feat_w": torch.cat([kw, cv], dim=-1) * gcol[:, :, None, :, None],
            "feat_d": torch.cat([kd, cv], dim=-1) * gcol[:, :, None, :, None],
            # offset of each B-scan column from the volume mean, scaled by the gate
            "align_delta": (mean_h - mean_h.mean(dim=1, keepdim=True)) * gcol,
        }

    def forward(self, x: torch.Tensor, h_grid: torch.Tensor, curv: Dict[str, torch.Tensor], gate: torch.Tensor) -> torch.Tensor:
        """x: (B, C, D, Hb, W) features -> (B, C, D, Hb, W)."""
        B, C, D, Hb, W = x.shape
        t = x.permute(0, 2, 3, 4, 1)  # (B, D, Hb, W, C)
        geo = self.geometry(h_grid, curv, gate)
        t = t + (self.pos_d[:, :D] + self.pos_w + self.pos_h)
        for blk in self.blocks:
            t = blk(t, geo)
        return t.permute(0, 4, 1, 2, 3).contiguous()

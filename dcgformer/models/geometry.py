"""Surface geometry used by DCGFormer.

Surfaces are stored as heights ``h`` of shape (B, S, D, W): for each of the S
ordered retinal surfaces, each B-scan d and each A-scan (column) w, the row
position in full-resolution pixels of the 256-row network grid (edge
convention: a surface lying between rows r-1 and r has height r - 0.5).
"""
import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Read-out of surfaces from row logits
# ---------------------------------------------------------------------------

def soft_argmax_rows(
    logits: torch.Tensor,
    stride: int,
    window_center: Optional[torch.Tensor] = None,
    window_sigma: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Soft-argmax of per-surface row logits.

    Args:
        logits: (B, S, D, Hs, W) logits over the Hs rows of a grid of stride ``stride``.
        window_center: optional (B, S, D, W) heights (px) of the coarser level; a Gaussian
            window of width ``window_sigma`` around them restricts the read-out (coarse-to-fine).

    Returns:
        heights (B, S, D, W) in full-resolution pixel rows and the peak probability
        (B, S, D, W), used as the surface confidence.
    """
    B, S, D, Hs, W = logits.shape
    rows = (torch.arange(Hs, device=logits.device, dtype=torch.float32) + 0.5) * stride - 0.5
    rows5 = rows.view(1, 1, 1, Hs, 1)
    l = logits.float()
    if window_center is not None:
        l = l - 0.5 * ((rows5 - window_center.unsqueeze(3)) / float(window_sigma)) ** 2
    p = l.softmax(dim=3)
    h = (p * rows5).sum(dim=3)
    conf = p.max(dim=3).values
    return h, conf


def order_surfaces(h: torch.Tensor) -> torch.Tensor:
    """Enforce the anatomical order of the surfaces (cumulative maximum along the surface axis)."""
    return torch.cummax(h, dim=1).values


# ---------------------------------------------------------------------------
# Curvature of each surface (Monge patch z = h(d, w)), in bottleneck-grid units
# ---------------------------------------------------------------------------

def _cdiff(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Central difference along D (dim=2) or W (dim=3) with replicate padding."""
    pad = [1, 1, 0, 0] if dim == 3 else [0, 0, 1, 1]
    p = F.pad(x, pad, mode="replicate")
    if dim == 3:
        return (p[..., :, 2:] - p[..., :, :-2]) / 2.0
    return (p[..., 2:, :] - p[..., :-2, :]) / 2.0


def _sdiff(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Second difference along D (dim=2) or W (dim=3) with replicate padding."""
    pad = [1, 1, 0, 0] if dim == 3 else [0, 0, 1, 1]
    p = F.pad(x, pad, mode="replicate")
    if dim == 3:
        return p[..., :, 2:] - 2.0 * x + p[..., :, :-2]
    return p[..., 2:, :] - 2.0 * x + p[..., :-2, :]


def surface_curvature(h_grid: torch.Tensor, eps: float = 1e-6) -> Dict[str, torch.Tensor]:
    """Per-surface curvature maps of heights ``h_grid`` (B, S, D, W) given in grid rows.

    Returns directional curvatures along W and D (``kappa_w``, ``kappa_d``), mean and Gaussian
    curvature, principal curvatures, shape index, curvedness and slopes, each (B, S, D, W).
    """
    h_d = _cdiff(h_grid, 2)
    h_w = _cdiff(h_grid, 3)
    h_dd = _sdiff(h_grid, 2)
    h_ww = _sdiff(h_grid, 3)
    h_dw = _cdiff(h_d, 3)
    q = 1.0 + h_d * h_d + h_w * h_w
    H_mean = ((1.0 + h_d * h_d) * h_ww + (1.0 + h_w * h_w) * h_dd - 2.0 * h_d * h_w * h_dw) / (2.0 * q * torch.sqrt(q) + eps)
    K_gauss = (h_dd * h_ww - h_dw * h_dw) / (q * q + eps)
    disc = torch.sqrt(torch.clamp(H_mean * H_mean - K_gauss, min=0.0) + eps)
    k1, k2 = H_mean + disc, H_mean - disc
    shape_index = (2.0 / math.pi) * torch.atan2(k1 + k2, (k1 - k2) + eps)
    curvedness = torch.sqrt(0.5 * (k1 * k1 + k2 * k2) + eps)
    kappa_w = h_ww / torch.pow(1.0 + h_w * h_w, 1.5)
    kappa_d = h_dd / torch.pow(1.0 + h_d * h_d, 1.5)
    out = dict(kappa_w=kappa_w, kappa_d=kappa_d, H_mean=H_mean, K_gauss=K_gauss, k1=k1, k2=k2,
               shape_index=shape_index, curvedness=curvedness, slope_w=h_w, slope_d=h_d)
    return {k: torch.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0) for k, v in out.items()}


def lift_to_tokens(surface_map: torch.Tensor, h_grid: torch.Tensor, Hb: int, band_sigma: float = 1.0) -> torch.Tensor:
    """Lift a per-surface quantity (B, S, D, W) onto the bottleneck tokens (B, D, Hb, W).

    Every token receives the average of the surface values weighted by a Gaussian of its row
    distance to each surface (grid rows).
    """
    rows = torch.arange(Hb, device=surface_map.device, dtype=torch.float32).view(1, 1, 1, Hb, 1)
    band = torch.exp(-0.5 * ((rows - h_grid.unsqueeze(3)) / band_sigma) ** 2)  # (B,S,D,Hb,W)
    num = (band * surface_map.unsqueeze(3)).sum(dim=1)
    den = band.sum(dim=1) + 1e-6
    return num / den


def zscore(x: torch.Tensor, dims) -> torch.Tensor:
    """Standardise ``x`` over ``dims`` (per volume)."""
    m = x.mean(dim=dims, keepdim=True)
    s = x.std(dim=dims, keepdim=True, unbiased=False).clamp_min(1e-6)
    return torch.nan_to_num((x - m) / s)


def shift_columns(x: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """Surface-conditioned inter-B-scan alignment: integer shift of every token column.

    x: (B, D, Hb, W, C) tokens; delta: (B, D, W) shift in grid rows. Output row r of column
    (d, w) reads input row clamp(r + round(delta[d, w])) (no interpolation blur).
    """
    B, D, Hb, W, C = x.shape
    rows = torch.arange(Hb, device=x.device).view(1, 1, Hb, 1)
    src = (rows + torch.round(delta).long().unsqueeze(2)).clamp_(0, Hb - 1)  # (B,D,Hb,W)
    return torch.gather(x, 2, src.unsqueeze(-1).expand(-1, -1, -1, -1, C))


def surface_distance_maps(heights_px: torch.Tensor, H_s: int, W_s: int, stride: int, scale_px: float = 8.0) -> torch.Tensor:
    """Signed-distance representation of the surfaces on a decoder grid.

    heights_px: (B, S, D, Wh) surfaces in full-resolution pixel rows (detached).
    Returns (B, S, D, H_s, W_s) = tanh((row_px - h_s) / scale_px) on the grid of stride ``stride``.
    """
    B, S, D, Wh = heights_px.shape
    h = heights_px.detach().float()
    if Wh != W_s:
        h = F.interpolate(h.reshape(B, S * D, Wh), size=W_s, mode="linear", align_corners=True).view(B, S, D, W_s)
    rows = (torch.arange(H_s, device=h.device, dtype=torch.float32) + 0.5) * stride - 0.5
    return torch.tanh((rows.view(1, 1, 1, H_s, 1) - h.unsqueeze(3)) / scale_px)


# ---------------------------------------------------------------------------
# Reference surfaces from layer masks (training targets and evaluation)
# ---------------------------------------------------------------------------

@torch.no_grad()
def gt_surfaces_from_mask(mask: torch.Tensor, num_classes: int, ignore_index: int = 255,
                          background: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Ordered surfaces read from a layer label map.

    mask: (B, D, H, W) integer labels.

    * ``background=None`` (Duke DME): labels 0..K-1 are K ordered layers, ``ignore_index``
      outside the retina -> K+1 surfaces (top of layer 0 ... bottom of layer K-1).
    * ``background=0`` (HCMS, LOUVRE): label 0 is the background above and below the retina and
      labels 1..K-1 are the K-1 ordered layers -> K surfaces.

    A surface between rows r-1 and r has height r - 0.5; where a layer is absent in a column its
    upper surface coincides with the next one. Returns heights (B, S, D, W) and the column
    validity (B, D, W) (columns that contain retina).
    """
    B, D, H, W = mask.shape
    idx = torch.arange(H, device=mask.device).view(1, 1, H, 1).expand(B, D, H, W)
    big = torch.full_like(idx, H)
    if background is not None:
        retina = (mask != ignore_index) & (mask != background)
        first_k = 2
    else:
        retina = mask != ignore_index
        first_k = 1
    colvalid = retina.any(dim=2)
    first = torch.where(retina, idx, big).amin(dim=2)
    last = torch.where(retina, idx, torch.full_like(idx, -1)).amax(dim=2)
    bottom = (last + 1).float() - 0.5
    hs = [first.float() - 0.5]
    for k in range(first_k, num_classes):
        m = retina & (mask >= k)
        fk = torch.where(m, idx, big).amin(dim=2)
        hs.append(torch.where(fk < H, fk.float() - 0.5, bottom))
    hs.append(bottom)
    h = torch.stack(hs, dim=1)
    h = torch.where(colvalid.unsqueeze(1), h, torch.zeros_like(h))
    return h, colvalid


def pool_surfaces(h: torch.Tensor, colvalid: torch.Tensor, factor: int):
    """Masked average of surfaces (B, S, D, W) over blocks of ``factor`` columns (reference at a coarser level)."""
    if factor == 1:
        return h, colvalid
    B, S, D, W = h.shape
    Wc = W // factor
    v = colvalid.float().view(B, 1, D, Wc, factor)
    num = (h.view(B, S, D, Wc, factor) * v).sum(-1)
    den = v.sum(-1)
    pooled = num / den.clamp_min(1.0)
    return pooled, (den.squeeze(1) >= factor / 2.0)

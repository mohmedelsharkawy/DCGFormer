"""DCGFormer: surface-anchored attention for volumetric OCT retinal layer segmentation.

Pipeline for an input volume x of shape (B, 1, D, H, W) (D B-scans of H x W pixels):

1. Anisotropic encoder (AEB): separable (1,3,3) convolutions, stride 8 in H/W,
   depth preserved.
2. Coarse surface head (CSH): soft-argmax heights of the S ordered retinal
   surfaces at the bottleneck, ordered by a cumulative maximum, with a peak
   confidence per column.
3. Surface-anchored attention (SAA) bottleneck: axial attention along depth,
   height and width with surface-conditioned inter-B-scan alignment,
   curvature-adaptive spans and confidence-gated geometry.
4. Surface-guided decoder (SGD): every decoder stage sees the signed distances
   to the surfaces of the previous scale; surface refinement heads (SRH)
   re-estimate the surfaces at strides 4, 2 and 1 inside a window around the
   coarser estimate.
5. Boundary head (BH) and segmentation head (SH). For training, the finest
   surfaces are also rasterised into a soft layer occupancy.

An optional ordering projection (:func:`ordering_projection`) turns the
segmentation probabilities into a mask whose layer order is guaranteed.
"""
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import SurfaceAnchoredBottleneck
from .blocks import ConfidenceGate, ConvBlock, DecoderStageCond, EncoderStage
from .geometry import order_surfaces, soft_argmax_rows, surface_curvature, surface_distance_maps

#: Channel widths, attention heads and SAA blocks per model size. The paper's model is "S".
MODEL_SIZES = {
    "XS": {"channels": [16, 32, 64, 128], "heads": 4, "blocks": 1},
    "S": {"channels": [24, 48, 96, 192], "heads": 4, "blocks": 2},
    "M": {"channels": [32, 64, 128, 256], "heads": 8, "blocks": 3},
    "L": {"channels": [48, 96, 192, 384], "heads": 8, "blocks": 4},
}


class DCGFormer(nn.Module):
    """DCGFormer (the configuration evaluated in the paper).

    Args:
        num_classes: number of label classes (Duke DME: 7 layers; HCMS: background + 8 layers = 9;
            LOUVRE: background + 11 layers = 12).
        background_class: index of the background class (0 for HCMS and LOUVRE) or ``None`` when
            every label is a retinal layer and the region outside the retina is ignored (Duke DME).
        img_size: (D, H, W) of the input volume; H and W must be divisible by 8. D sets the size of
            the learned depth position table (D + 4), so a checkpoint expects the same D.
        model_size: one of ``MODEL_SIZES`` ("S" in the paper).
        dropout: dropout of the attention and MLP layers of the SAA blocks.
        raster_tau: temperature (px) of the differentiable rasterisation.
        refine_window_factor: width of the coarse-to-fine read-out window, in units of the stride.
    """

    def __init__(
        self,
        num_classes: int,
        background_class: Optional[int] = None,
        img_size: Tuple[int, int, int] = (11, 256, 256),
        model_size: str = "S",
        in_channels: int = 1,
        dropout: float = 0.1,
        raster_tau: float = 0.5,
        refine_window_factor: float = 4.0,
        stochastic_depth_rate: float = 0.0,
    ):
        super().__init__()
        cfg = MODEL_SIZES[model_size.upper()]
        ch, heads, blocks = cfg["channels"], cfg["heads"], cfg["blocks"]
        self.num_classes = int(num_classes)
        self.background_class = background_class
        self.num_layers = self.num_classes - (1 if background_class is not None else 0)
        self.num_surfaces = S = self.num_layers + 1
        self.raster_tau = float(raster_tau)
        self.refine_window_factor = float(refine_window_factor)
        D, H, W = (int(v) for v in img_size)
        if H % 8 or W % 8:
            raise ValueError(f"img_size H and W must be divisible by 8, got {img_size}")
        self.img_size = (D, H, W)
        n_stages = len(ch) - 1
        self.stride = 2 ** n_stages
        Hb, Wb = H // self.stride, W // self.stride

        # confidence gates of the bottleneck geometry and of the decoder distance maps
        self.gate_bottleneck = ConfidenceGate()
        self.gate_decoder = ConfidenceGate()

        # anisotropic encoder
        self.input_proj = nn.Sequential(ConvBlock(in_channels, ch[0], separable=True), ConvBlock(ch[0], ch[0], separable=True))
        self.encoders = nn.ModuleList([EncoderStage(ch[i], ch[i + 1], separable=True) for i in range(n_stages)])

        # coarse surface head (row logits of every surface at the bottleneck)
        self.coarse_surface = nn.Sequential(ConvBlock(ch[-1], ch[-1], separable=True), nn.Conv3d(ch[-1], S, kernel_size=1))

        # surface-anchored attention bottleneck
        self.bottleneck = SurfaceAnchoredBottleneck(ch[-1], heads, blocks, D + 4, Hb, Wb, float(dropout),
                                                    stochastic_depth_rate=stochastic_depth_rate)

        # surface-guided decoder with surface refinement heads
        self.decoders = nn.ModuleList()
        self.refine_heads = nn.ModuleList()
        for i in range(n_stages):
            in_ch, skip_ch, out_ch = ch[-(i + 1)], ch[-(i + 1)], ch[-(i + 2)]
            last = i == n_stages - 1  # the full-resolution stage uses dense convolutions
            self.decoders.append(DecoderStageCond(in_ch, skip_ch, out_ch, S, separable=not last))
            self.refine_heads.append(nn.Sequential(ConvBlock(out_ch, out_ch, separable=True), nn.Conv3d(out_ch, S, kernel_size=1)))

        # boundary head and segmentation head
        bnd_hidden = max(8, ch[0] // 2)
        self.boundary_head = nn.Sequential(ConvBlock(ch[0], bnd_hidden, separable=True), ConvBlock(bnd_hidden, bnd_hidden, separable=True), nn.Conv3d(bnd_hidden, 1, 1))
        seg_in = ch[0] + 1 + S
        self.seg_head = nn.Sequential(ConvBlock(seg_in, ch[0], separable=True), ConvBlock(ch[0], ch[0], separable=True), nn.Conv3d(ch[0], num_classes, 1))

        self._init_weights()
        for blk in self.bottleneck.blocks:
            blk.zero_init_residuals()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    # ------------------------------------------------------------------
    def rasterize(self, heights: torch.Tensor, H: int) -> torch.Tensor:
        """Soft layer occupancy (B, K, D, H, W) of ordered surfaces (B, L+1, D, W) in px.

        With a background class (class 0), its occupancy is max(0, 1 - sum of the layer occupancies).
        """
        rows = torch.arange(H, device=heights.device, dtype=torch.float32).view(1, 1, 1, H, 1)
        h = heights.float().unsqueeze(3)  # (B, S, D, 1, W)
        above = torch.sigmoid((rows - h[:, :-1]) / self.raster_tau)
        below = torch.sigmoid((h[:, 1:] - rows) / self.raster_tau)
        layers = above * below
        if self.background_class is None:
            return layers
        bg = (1.0 - layers.sum(dim=1, keepdim=True)).clamp(0.0, 1.0)
        return torch.cat([bg, layers], dim=1)

    def forward(self, x: torch.Tensor, return_all: bool = False):
        """x: (B, 1, D, H, W) image in [0, 1].

        Returns ``(seg_logits, boundary_logits)``, or with ``return_all=True`` a dict with
        ``seg`` (B, K, D, H, W), ``bnd`` (B, 1, D, H, W), ``heights`` (list of (surfaces (B, S, D, W_s) px,
        stride) from coarse to fine), ``confidence``, ``curvature``, ``raster``, ``gate`` and ``sigma``.
        """
        if x.dim() != 5 or tuple(x.shape[2:]) != self.img_size:
            raise ValueError(
                f"DCGFormer expects input of shape (B, 1, D, H, W) with (D, H, W) = {self.img_size} (img_size of the model / "
                f"checkpoint), got {tuple(x.shape)}. Resample the volume to {self.img_size[1]} x {self.img_size[2]} B-scans and "
                f"use a checkpoint trained with D = {x.shape[2] if x.dim() == 5 else '?'} B-scans (11 for Duke DME / LOUVRE, 32 for HCMS).")
        B, _, D, H, W = x.shape
        xe = self.input_proj(x)
        skips: List[torch.Tensor] = []
        for enc in self.encoders:
            xe, s = enc(xe)
            skips.append(s)

        # coarse surfaces (the surface branch does not back-propagate into the shared features)
        heights: List[Tuple[torch.Tensor, int]] = []
        confs: List[torch.Tensor] = []
        h_c, conf_c = soft_argmax_rows(self.coarse_surface(xe.detach()), self.stride)
        h_c = order_surfaces(h_c)
        heights.append((h_c, self.stride))
        confs.append(conf_c)
        h_grid = (h_c.detach() + 0.5) / self.stride - 0.5  # px -> bottleneck grid rows
        curv = surface_curvature(h_grid)
        gate_b = self.gate_bottleneck(conf_c.detach())

        xd = self.bottleneck(xe, h_grid, curv, gate_b)

        # surface-guided decoding with coarse-to-fine surface refinement
        prev_h = h_c
        for i, dec in enumerate(self.decoders):
            skip = skips[-(i + 1)]
            stride = self.stride // (2 ** (i + 1))
            dist = surface_distance_maps(prev_h, skip.shape[3], skip.shape[4], stride)
            gd = self.gate_decoder(confs[-1].detach())  # (B, S, D, W_prev)
            gd = F.interpolate(gd.reshape(B, -1, gd.shape[-1]), size=skip.shape[4], mode="linear", align_corners=True).view(B, self.num_surfaces, D, skip.shape[4])
            xd = dec(xd, skip, dist * gd.unsqueeze(3))
            logits = self.refine_heads[i](xd.detach())
            W_s = logits.shape[-1]
            prev_up = F.interpolate(prev_h.reshape(B, -1, prev_h.shape[-1]), size=W_s, mode="linear", align_corners=True).view(B, self.num_surfaces, D, W_s)
            h_s, conf_s = soft_argmax_rows(logits, stride, window_center=prev_up, window_sigma=max(3.0, self.refine_window_factor * stride))
            h_s = order_surfaces(h_s)
            heights.append((h_s, stride))
            confs.append(conf_s)
            prev_h = h_s

        boundary_logits = self.boundary_head(xd)
        dist_f = surface_distance_maps(heights[-1][0], H, W, 1) * self.gate_decoder(confs[-1].detach()).unsqueeze(3)
        seg_logits = self.seg_head(torch.cat([xd, torch.sigmoid(boundary_logits), dist_f.to(xd.dtype)], dim=1))

        if not return_all:
            return seg_logits, boundary_logits
        return {
            "seg": seg_logits,
            "bnd": boundary_logits,
            "heights": heights,
            "confidence": confs,
            "curvature": curv,
            "raster": self.rasterize(heights[-1][0], H),
            "gate": {"bottleneck": gate_b.detach()},
            "sigma": [blk.last_sigma for blk in self.bottleneck.blocks],
        }


@torch.no_grad()
def ordering_projection(seg_logits: torch.Tensor, outer: torch.Tensor, background: Optional[int] = None):
    """Optional ordering projection (inference only): a label map with guaranteed layer order.

    Within the retina mask chi(r) = [h_top < r < h_bottom] of every column, boundary k is placed at
    the expected number of retinal rows above it, h~_k = h_top + sum_r chi(r) sum_{k' < k} P_k'(r),
    which is non-decreasing in k, so the labels never decrease down a column.

    Args:
        seg_logits: (B, K, D, H, W) segmentation logits.
        outer: (B, 2, D, W) top (ILM) and bottom (BM) surfaces in px, e.g. the first and last
            surface of the finest surface head.
        background: background class index (its probability is removed and rows outside the
            retina get this label) or ``None`` (Duke DME).

    Returns:
        heights (B, L+1, D, W) of the projected boundaries and the label map (B, D, H, W).
    """
    B, K, D, H, W = seg_logits.shape
    p = seg_logits.float().softmax(dim=1)
    if background is not None:
        p = p[:, 1:] / p[:, 1:].sum(dim=1, keepdim=True).clamp_min(1e-6)
        K = K - 1
    rows = torch.arange(H, device=seg_logits.device, dtype=torch.float32).view(1, 1, H, 1)
    top, bot = outer[:, 0].unsqueeze(2), outer[:, 1].unsqueeze(2)
    inside = ((rows > top) & (rows < bot)).float()  # (B, D, H, W)
    top_h = top.squeeze(2)
    cum = p.cumsum(dim=1)  # cum[:, k-1] = P(label < k)
    heights = [top_h]
    for k in range(1, K):
        heights.append(top_h + (cum[:, k - 1] * inside).sum(dim=2))
    heights.append(top_h + inside.sum(dim=2))
    h = torch.stack(heights, dim=1)
    label = sum((rows > h[:, k].unsqueeze(2)).long() for k in range(1, K))
    label = label.clamp_(0, K - 1)
    if background is not None:
        label = torch.where(inside.bool(), label + 1, torch.full_like(label, int(background)))
    return h, label

"""Training objective of DCGFormer.

    L = L_Dice + L_CE + 0.5 L_bnd + 0.02 L_surf + 0.5 L_rast

* L_Dice, L_CE: soft Dice and cross-entropy over the labelled voxels (label 255 is ignored).
* L_bnd: boundary head; binary cross-entropy (positive weight 5, focal factor (1 - p_t)^1,
  averaged over the 60 % of labelled voxels with the largest loss) + 0.5 x boundary Dice.
* L_surf: column-masked L1 distance (px) between the predicted surfaces of every level and the
  reference surfaces pooled to that level, averaged over the four levels.
* L_rast: Dice loss of the rasterised surfaces against the one-hot reference (with a background
  channel max(0, 1 - sum_k R_k) where a background class exists).
"""
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models.geometry import gt_surfaces_from_mask, pool_surfaces


class DiceLossIgnore(nn.Module):
    """Soft Dice loss over all classes (batch-global), ignoring ``ignore_index`` voxels."""

    def __init__(self, num_classes: int, ignore_index: int = 255, smooth: float = 1e-5):
        super().__init__()
        self.C, self.ign, self.smooth = int(num_classes), int(ignore_index), float(smooth)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=1)
        valid = targets != self.ign
        if valid.sum().item() == 0:
            return logits.new_tensor(0.0)
        t = targets.clone()
        t[~valid] = 0
        onehot = F.one_hot(t, self.C).permute(0, 4, 1, 2, 3).float()
        v = valid.unsqueeze(1).float()
        probs = probs * v
        onehot = onehot * v
        dims = (0, 2, 3, 4)
        inter = (probs * onehot).sum(dim=dims)
        union = probs.sum(dim=dims) + onehot.sum(dim=dims)
        dice = (2.0 * inter + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class SegBoundaryLoss(nn.Module):
    """L_Dice + L_CE on the segmentation logits plus ``w_bnd`` x the boundary loss."""

    def __init__(self, num_classes: int, ignore_index: int = 255, w_bnd: float = 0.5, bce_pos_weight: float = 5.0,
                 bnd_dice_weight: float = 0.5, top_k_boundary: float = 0.6, boundary_focal_gamma: float = 1.0):
        super().__init__()
        self.ignore_index = int(ignore_index)
        self.w_bnd = float(w_bnd)
        self.dice = DiceLossIgnore(num_classes, ignore_index)
        self.ce = nn.CrossEntropyLoss(ignore_index=int(ignore_index))
        self.bnd_dice_weight = float(bnd_dice_weight)
        self.top_k_boundary = float(top_k_boundary)
        self.boundary_focal_gamma = float(boundary_focal_gamma)
        self.register_buffer("_posw", torch.tensor(float(bce_pos_weight), dtype=torch.float32))
        self.bce = nn.BCEWithLogitsLoss(pos_weight=self._posw, reduction="none")

    def forward(self, seg_logits, masks, bnd_logits, bnd_gt) -> Tuple[torch.Tensor, Dict[str, float]]:
        valid = (masks != self.ignore_index).unsqueeze(1).float()
        l_seg = self.dice(seg_logits, masks) + self.ce(seg_logits, masks)

        loss_map = self.bce(bnd_logits, bnd_gt)
        if self.boundary_focal_gamma > 0.0:
            prob = torch.sigmoid(bnd_logits)
            pt = prob * bnd_gt + (1.0 - prob) * (1.0 - bnd_gt)
            loss_map = loss_map * (1.0 - pt).clamp_min(1e-6).pow(self.boundary_focal_gamma)
        valid_loss = loss_map[valid.bool()]
        if 0.0 < self.top_k_boundary < 1.0 and valid_loss.numel() > 0:
            k = max(1, int(round(valid_loss.numel() * self.top_k_boundary)))
            l_bnd = torch.topk(valid_loss, k=k, largest=True).values.mean()
        else:
            l_bnd = valid_loss.mean() if valid_loss.numel() else loss_map.new_tensor(0.0)
        p = torch.sigmoid(bnd_logits) * valid
        t = bnd_gt * valid
        inter = (p * t).sum()
        l_bnd = l_bnd + self.bnd_dice_weight * (1.0 - (2.0 * inter + 1e-6) / (p.sum() + t.sum() + 1e-6))

        total = l_seg + self.w_bnd * l_bnd
        return total, {"seg": float(l_seg.detach()), "bnd": float(l_bnd.detach())}


class DCGFormerLoss(nn.Module):
    """Full training objective (segmentation + boundary + surface + rasterisation losses).

    Args:
        num_classes: number of label classes.
        background_class: background index (0 for HCMS/LOUVRE) or ``None`` (Duke DME).
        w_surf, w_rast: weights of L_surf and L_rast (0.02 and 0.5 in the paper).
    """

    def __init__(self, num_classes: int, background_class: Optional[int] = None, ignore_index: int = 255,
                 w_bnd: float = 0.5, w_surf: float = 0.02, w_rast: float = 0.5):
        super().__init__()
        self.base = SegBoundaryLoss(num_classes, ignore_index, w_bnd=w_bnd)
        self.K, self.ignore, self.background = int(num_classes), int(ignore_index), background_class
        self.w_surf, self.w_rast = float(w_surf), float(w_rast)

    def forward(self, out: Dict, masks: torch.Tensor, bnd_gt: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        """out: model output with ``return_all=True``; masks: (B, D, H, W) long; bnd_gt: (B, 1, D, H, W)."""
        total, parts = self.base(out["seg"], masks, out["bnd"], bnd_gt)

        # surface L1 at every level against the reference pooled to that level
        gt_h, colvalid = gt_surfaces_from_mask(masks, self.K, self.ignore, self.background)
        terms = []
        for h_pred, _stride in out["heights"]:
            factor = gt_h.shape[-1] // h_pred.shape[-1]
            g, v = pool_surfaces(gt_h, colvalid, factor)
            v = v.unsqueeze(1).float()
            err = (h_pred.float() - g).abs() * v
            terms.append(err.sum() / (v.sum() * g.shape[1]).clamp_min(1.0))
        l_surf = torch.stack(terms).mean()
        parts["surf_px"] = float(terms[-1].detach())

        # rasterisation Dice: pixel validity defines the one-hot reference, column validity the
        # region where predicted occupancy is penalised
        l_rast = out["seg"].new_tensor(0.0)
        if self.w_rast > 0:
            pix_valid = (masks != self.ignore).unsqueeze(1).float()
            col_valid = pix_valid.amax(dim=3, keepdim=True).expand_as(pix_valid)
            onehot = F.one_hot(masks.clamp(0, self.K - 1), self.K).permute(0, 4, 1, 2, 3).float() * pix_valid
            p = out["raster"].float() * col_valid
            inter = (p * onehot).sum(dim=(0, 2, 3, 4))
            den = p.sum(dim=(0, 2, 3, 4)) + onehot.sum(dim=(0, 2, 3, 4))
            present = onehot.sum(dim=(0, 2, 3, 4)) > 0
            dice = 1.0 - (2.0 * inter + 1e-6) / (den + 1e-6)
            l_rast = dice[present].mean() if present.any() else dice.mean() * 0.0
            parts["rast"] = float(l_rast.detach())

        total = total + self.w_surf * l_surf + self.w_rast * l_rast
        parts["surf"] = float(l_surf.detach())
        return total, parts

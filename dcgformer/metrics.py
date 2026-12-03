"""Evaluation metrics (same definitions as the paper).

All metrics are computed per volume on the 256 x 256 model grid over the
annotated voxels (label != 255) and then averaged over volumes.

* Dice / IoU: mean over the layer classes (background excluded) present in the
  prediction or the reference.
* HD95 (voxels): for every layer, the 95th percentile of the symmetric
  surface-voxel distances (3-D, unit voxel spacing); mean over the layers with a
  finite value.
* Boundary error BE (µm): surfaces are read from each mask by the same rule
  (:func:`dcgformer.models.geometry.gt_surfaces_from_mask`); mean absolute
  height difference over the annotated A-scans, times the axial pixel size of
  the B-scan, averaged over the inner surfaces (first and last excluded).
* Thickness error (µm): mean absolute difference of the layer thicknesses
  (differences of consecutive surfaces), averaged over the layers.
* Topology violations (%): fraction of annotated A-scans whose top-to-bottom
  label sequence is not monotone (with a background class, background inside
  the retina also counts).
"""
from typing import Dict, List, Optional

import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt

from .models.geometry import gt_surfaces_from_mask

IGNORE_INDEX = 255


# ---------------------------------------------------------------------------
# Overlap
# ---------------------------------------------------------------------------

def layer_classes(num_classes: int, background: Optional[int]) -> List[int]:
    return [c for c in range(num_classes) if c != background]


def dice_iou(pred: np.ndarray, gt: np.ndarray, num_classes: int, background: Optional[int], ignore_index: int = IGNORE_INDEX):
    """Per-layer Dice and IoU (NaN where a layer is absent from both masks) and their means."""
    valid = gt != ignore_index
    dice, iou = [], []
    for c in layer_classes(num_classes, background):
        pb = (pred == c) & valid
        gb = (gt == c) & valid
        inter = (pb & gb).sum()
        den = pb.sum() + gb.sum()
        dice.append(2 * inter / den if den else np.nan)
        iou.append(inter / (den - inter) if den - inter else np.nan)
    return float(np.nanmean(dice)), float(np.nanmean(iou)), [float(x) for x in dice]


@torch.no_grad()
def miou_dice_fg(preds: torch.Tensor, masks: torch.Tensor, num_classes: int, ignore_index: int = IGNORE_INDEX,
                 exclude_bg: bool = True):
    """Batch mIoU and mDice over the foreground classes present (used for checkpoint selection)."""
    device = preds.device
    inter = torch.zeros(num_classes, device=device)
    uni = torch.zeros(num_classes, device=device)
    ps = torch.zeros(num_classes, device=device)
    gs = torch.zeros(num_classes, device=device)
    valid = masks != ignore_index
    for c in range(num_classes):
        pc = (preds == c) & valid
        gc = (masks == c) & valid
        inter[c] = (pc & gc).sum().float()
        uni[c] = (pc | gc).sum().float()
        ps[c] = pc.sum().float()
        gs[c] = gc.sum().float()
    iou = inter / (uni + 1e-8)
    dice = (2.0 * inter) / (ps + gs + 1e-8)
    fg = slice(1 if exclude_bg and num_classes >= 2 else 0, num_classes)
    present = uni[fg] > 0
    miou = float(iou[fg][present].mean().item()) if present.any() else 0.0
    mdice = float(dice[fg][present].mean().item()) if present.any() else 0.0
    return miou, mdice


# ---------------------------------------------------------------------------
# HD95
# ---------------------------------------------------------------------------

def _surface_voxels(mask: np.ndarray) -> np.ndarray:
    if mask.sum() == 0:
        return mask
    return mask ^ binary_erosion(mask)


def hd95_binary(pred: np.ndarray, gt: np.ndarray, spacing=(1.0, 1.0, 1.0)) -> float:
    """95th percentile of the symmetric distances between the surface voxels of two binary volumes."""
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    if pred.sum() == 0 and gt.sum() == 0:
        return 0.0
    if pred.sum() == 0 or gt.sum() == 0:
        return float("inf")
    pred_s, gt_s = _surface_voxels(pred), _surface_voxels(gt)
    if pred_s.sum() == 0 or gt_s.sum() == 0:
        return float("inf")
    dt_gt = distance_transform_edt(~gt_s, sampling=spacing)
    dt_pr = distance_transform_edt(~pred_s, sampling=spacing)
    d = np.concatenate([dt_gt[pred_s], dt_pr[gt_s]], axis=0)
    return float(np.percentile(d, 95)) if d.size else 0.0


def hd95_volume(pred: np.ndarray, gt: np.ndarray, num_classes: int, background: Optional[int], ignore_index: int = IGNORE_INDEX) -> float:
    """Mean HD95 (voxels) over the layers present in either mask (non-finite values excluded)."""
    valid = gt != ignore_index
    vals = []
    for c in layer_classes(num_classes, background):
        p = (pred == c) & valid
        g = (gt == c) & valid
        if p.sum() == 0 and g.sum() == 0:
            continue
        vals.append(hd95_binary(p, g))
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("inf")


# ---------------------------------------------------------------------------
# Surfaces, thickness, topology
# ---------------------------------------------------------------------------

def mask_surfaces(mask: np.ndarray, num_classes: int, background: Optional[int], ignore_index: int = IGNORE_INDEX):
    """Surfaces (S, D, W) in rows and column validity (D, W) read from a (D, H, W) label map."""
    h, v = gt_surfaces_from_mask(torch.from_numpy(mask.astype(np.int64))[None], num_classes, ignore_index, background)
    return h[0].numpy(), v[0].numpy()


def surface_errors(pred: np.ndarray, gt: np.ndarray, num_classes: int, background: Optional[int],
                   axial_um_per_px: np.ndarray, ignore_index: int = IGNORE_INDEX) -> Dict:
    """Boundary and thickness errors (px and µm) of the surfaces read from both masks."""
    valid = gt != ignore_index
    gh, gv = mask_surfaces(gt, num_classes, background, ignore_index)
    ph, _ = mask_surfaces(np.where(valid, pred, ignore_index), num_classes, background, ignore_index)
    S, D, W = gh.shape
    scale = np.asarray(axial_um_per_px, dtype=np.float64).reshape(1, D, 1)
    e = np.abs(ph - gh)
    surf_px = [float(e[s][gv].mean()) for s in range(S)]
    surf_um = [float((e * scale)[s][gv].mean()) for s in range(S)]
    te = np.abs((ph[1:] - ph[:-1]) - (gh[1:] - gh[:-1]))
    thick_px = [float(te[k][gv].mean()) for k in range(S - 1)]
    thick_um = [float((te * scale)[k][gv].mean()) for k in range(S - 1)]
    return {"surface_px": surf_px, "surface_um": surf_um, "be_um": float(np.mean(surf_um[1:-1])), "be_px": float(np.mean(surf_px[1:-1])),
            "thick_px": thick_px, "thick_um": thick_um, "thick_err_um": float(np.mean(thick_um)), "thick_err_px": float(np.mean(thick_px))}


def topology_violations(mask: np.ndarray, background: Optional[int], ignore_index: int = IGNORE_INDEX) -> float:
    """Fraction of annotated A-scans whose label order is not monotone from top to bottom."""
    D, H, W = mask.shape
    bad = total = 0
    for d in range(D):
        m = mask[d]
        for w in range(W):
            col = m[:, w]
            col = col[col != ignore_index]
            if background is not None:
                nz = np.where(col != background)[0]
                if nz.size == 0:
                    continue
                col = col[nz[0]:nz[-1] + 1]
                if np.any(col == background):
                    bad += 1
                    total += 1
                    continue
            if col.size == 0:
                continue
            total += 1
            bad += int(np.any(np.diff(col.astype(np.int64)) < 0))
    return bad / max(total, 1)


def volume_metrics(pred: np.ndarray, gt: np.ndarray, num_classes: int, background: Optional[int],
                   axial_um_per_px: np.ndarray, ignore_index: int = IGNORE_INDEX) -> Dict:
    """All paper metrics of one volume. ``pred`` and ``gt`` are (D, H, W) label maps."""
    dice, iou, dice_layers = dice_iou(pred, gt, num_classes, background, ignore_index)
    out = {"dice": dice, "iou": iou, "dice_per_layer": dice_layers,
           "hd95": hd95_volume(pred, gt, num_classes, background, ignore_index),
           "topology": topology_violations(np.where(gt != ignore_index, pred, ignore_index), background, ignore_index)}
    out.update(surface_errors(pred, gt, num_classes, background, axial_um_per_px, ignore_index))
    return out

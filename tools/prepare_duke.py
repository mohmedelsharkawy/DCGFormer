"""Convert the Duke DME dataset (Chiu et al., Biomed. Opt. Express 2015) to DCGFormer .npz volumes.

Input: the ten MATLAB files ``Subject_01.mat`` ... ``Subject_10.mat`` of the Duke DME release, each with
``images`` (496 x 768 x 61) and the manual boundaries ``manualLayers1`` (8 x 768 x 61, MATLAB 1-indexed rows,
NaN where not annotated) of expert 1.

Output: ``<out-dir>/Subject_XX.npz`` with ``image`` float32 (11, 256, 256), ``label`` uint8 (11, 256, 256)
(layers 0..6 = NFL, GCL+IPL, INL, OPL, ONL+IS, OS, RPE; 255 = outside the annotated retina) and
``axial_um_per_px`` float32 (11,).

Preprocessing (the paper's):
1. labels: in every column with all 8 boundaries annotated, rows round(b_k - 1) .. round(b_{k+1} - 1) - 1 get
   layer k (boundaries made monotone); other columns and rows are 255;
2. the 11 annotated B-scans (at least 25 % annotated columns) are kept;
3. every B-scan is cropped in depth to [first labelled row - 121, last labelled row + 163) (at least 256 rows);
4. image (bilinear) and labels (nearest) are resized to 256 x 256 (PIL), the volume is cropped to the columns
   annotated in any of its B-scans and zero-padded (label 255) back to 256 centred columns;
5. intensities are scaled to [0, 1]; axial size of a row = crop height x 3.87 um / 256.

Steps 4-5 were checked to reproduce the paper's network inputs exactly from the cropped B-scans of step 3, and
the crop rule of step 3 reproduces the recorded crops of all 110 B-scans. Steps 1-2 follow the authors'
description but could not be re-run from the raw .mat files on the release machine (untested).

Usage:
    python tools/prepare_duke.py --mat-dir /path/to/duke_mat_files --out-dir data/duke_npz
"""
import argparse
import glob
import os

import numpy as np
from PIL import Image

AXIAL_UM = 3.87      # Spectralis axial pixel size of the Duke DME B-scans (um per native row)
GRID = 256
IGNORE = 255


def boundaries_to_labels(layers: np.ndarray, H: int) -> np.ndarray:
    """``manualLayers`` (8, W, D) -> labels (D, H, W): layers 0..6 between consecutive boundaries, 255 elsewhere."""
    S, W, D = layers.shape
    out = np.full((D, H, W), IGNORE, np.uint8)
    for d in range(D):
        y = layers[:, :, d].astype(np.float32) - 1.0          # MATLAB 1-indexed -> 0-indexed rows
        ok = np.isfinite(y).all(0)
        if not ok.any():
            continue
        cols = np.clip(np.round(np.nan_to_num(y)).astype(np.int32), 0, H - 1)  # np.round, as in the authors' original Duke label code
        cols = np.maximum.accumulate(cols, axis=0)            # monotone boundaries
        for x in np.where(ok)[0]:
            c = cols[:, x]
            for i in range(7):
                if c[i + 1] > c[i]:
                    out[d, c[i]:c[i + 1], x] = i
    return out


def crop_rows(label2d: np.ndarray, top_margin: int = 121, bottom_margin: int = 163, min_height: int = 256):
    """Depth crop [y0, y1) of one B-scan around its labelled rows."""
    H = label2d.shape[0]
    rows = np.where((label2d != IGNORE).any(1))[0]
    y0 = max(0, int(rows[0]) - top_margin)
    y1 = min(H, int(rows[-1]) + bottom_margin)
    if y1 - y0 < min_height:
        extra = min_height - (y1 - y0)
        y0 = max(0, y0 - extra // 2)
        y1 = min(H, y0 + min_height)
        y0 = max(0, y1 - min_height)
    return y0, y1


def to_model_grid(images_u8, labels_u8):
    """Cropped B-scans (lists of uint8 (h_d, W) arrays) -> image float32 (D, 256, 256), label uint8 (D, 256, 256)."""
    imgs = [np.array(Image.fromarray(im, mode="L").resize((GRID, GRID), resample=Image.BILINEAR), dtype=np.uint8) for im in images_u8]
    labs = [np.array(Image.fromarray(lb, mode="L").resize((GRID, GRID), resample=Image.NEAREST), dtype=np.uint8) for lb in labels_u8]
    img, lab = np.stack(imgs), np.stack(labs)
    xs = np.where((lab != IGNORE).any(axis=(0, 1)))[0]          # columns annotated in any B-scan
    x0, x1 = (int(xs.min()), int(xs.max())) if xs.size else (0, GRID - 1)
    img, lab = img[:, :, x0:x1 + 1], lab[:, :, x0:x1 + 1]
    w = img.shape[2]
    left = (GRID - w) // 2
    pad = ((0, 0), (0, 0), (left, GRID - w - left))
    img = np.pad(img, pad, constant_values=0)
    lab = np.pad(lab, pad, constant_values=IGNORE)
    # same float32 round trip as the training loader (u8 -> [0,1] -> u8 -> [0,1])
    img = np.clip((img.astype(np.float32) / np.float32(255.0)) * np.float32(255.0), 0, 255).astype(np.uint8)
    return img.astype(np.float32) / np.float32(255.0), lab


def load_mat(path: str):
    from scipy.io import loadmat
    m = loadmat(path)
    images = np.asarray(m["images"])               # (H, W, D)
    layers = np.asarray(m["manualLayers1"], dtype=np.float64)  # (8, W, D)
    return images, layers


def convert_subject(path: str, max_bscans: int = 11, min_valid_col_frac: float = 0.25):
    images, layers = load_mat(path)
    H, W, D = images.shape
    if images.dtype != np.uint8:
        im = images.astype(np.float64)
        if im.max() <= 1.5:
            im = im * 255.0
        images = np.clip(np.round(im), 0, 255).astype(np.uint8)
    labels = boundaries_to_labels(layers, H)          # (D, H, W)
    frac = np.isfinite(layers).all(0).mean(0)         # annotated-column fraction per B-scan
    keep = [d for d in range(D) if frac[d] >= min_valid_col_frac][:max_bscans]
    crops, ims, lbs = [], [], []
    for d in keep:
        y0, y1 = crop_rows(labels[d])
        crops.append((y0, y1))
        ims.append(np.ascontiguousarray(images[y0:y1, :, d]))
        lbs.append(np.ascontiguousarray(labels[d, y0:y1, :]))
    img, lab = to_model_grid(ims, lbs)
    um = np.array([(y1 - y0) * AXIAL_UM / GRID for y0, y1 in crops], np.float32)
    return img, lab, um, keep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mat-dir", required=True, help="folder with Subject_01.mat ... Subject_10.mat")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.mat_dir, "Subject_*.mat")))
    if not files:
        raise FileNotFoundError(f"no Subject_*.mat in {a.mat_dir}")
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        img, lab, um, keep = convert_subject(f)
        if len(keep) != 11:
            print(f"warning: {name}: {len(keep)} annotated B-scans (expected 11)")
        np.savez_compressed(os.path.join(a.out_dir, f"{name}.npz"), image=img, label=lab, axial_um_per_px=um, scanner=np.array("Spectralis"))
        print(f"{name}: B-scans {keep} -> {img.shape}, axial um/px {um.min():.2f}-{um.max():.2f}")


if __name__ == "__main__":
    main()

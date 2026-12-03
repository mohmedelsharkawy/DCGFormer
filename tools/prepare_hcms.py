"""Convert the HCMS data resource (He et al., Data in Brief 2019; 14 healthy controls and 21 MS patients,
Spectralis, 49 B-scans of 496 x 1024 per eye) to DCGFormer .npz volumes.

Input: the per-eye MATLAB files of the data resource (searched recursively under ``--mat-dir``), each holding
``img_vol`` (496 x 1024 x 49, intensities in [0, 1]) and ``bd_pts`` (1024 x 49 x 9, the nine manual boundaries in
MATLAB 1-indexed rows). Both MATLAB v7.3 (HDF5, read with h5py) and older files (scipy) are accepted. The eye name
is the file name, or the parent folder name when the file is called ``subject_all.mat``.

Output: ``<out-dir>/<eye>.npz`` with ``image`` float32 (32, 256, 256), ``label`` uint8 (32, 256, 256)
(0 = background, 1..8 = RNFL, GCL+IPL, INL, OPL, ONL, IS, OS, RPE) and ``axial_um_per_px`` float32 (32,).

Preprocessing (the paper's):
1. B-scan intensities -> uint8 (round(255 x img_vol));
2. labels: with t_k = round(b_k) - 1 (MATLAB rounding, 0-indexed rows, sorted per column), layer k (1..8)
   occupies rows t_k .. t_{k+1} - 1, the last layer also row t_9, and all other rows are background (0);
3. the 32 central of the 49 B-scans are kept;
4. every B-scan is resized from 496 x 1024 to 256 x 256 (OpenCV, bilinear for the image, nearest for the labels)
   and the image is scaled to [0, 1];
5. axial size of a row = 3.9 um x 496 / 256.

This converter was checked to reproduce the paper's network inputs exactly from the data resource files.

Usage:
    python tools/prepare_hcms.py --mat-dir /path/to/hcms --out-dir data/hcms_npz
"""
import argparse
import glob
import os

import cv2
import numpy as np

AXIAL_UM, NATIVE_ROWS, GRID, DEPTH = 3.9, 496, 256, 32


def load_mat(path: str):
    """Returns img_vol (H, W, D) float and bd_pts (W, D, 9) in MATLAB orientation, or None if the file has neither."""
    try:
        import h5py
        with h5py.File(path, "r") as f:
            if "img_vol" not in f or "bd_pts" not in f:
                return None
            return np.array(f["img_vol"]).T, np.array(f["bd_pts"]).T   # HDF5 stores MATLAB arrays transposed
    except OSError:
        from scipy.io import loadmat
        m = loadmat(path)
        if "img_vol" not in m or "bd_pts" not in m:
            return None
        return np.asarray(m["img_vol"]), np.asarray(m["bd_pts"])


def matlab_round(x: np.ndarray) -> np.ndarray:
    return np.floor(x + 0.5)


def boundaries_to_labels(bd: np.ndarray, H: int) -> np.ndarray:
    """Boundaries (W, 9) of one B-scan -> labels (H, W): 0 background, 1..8 layers."""
    W, K = bd.shape
    t = np.sort(matlab_round(bd).astype(np.int64) - 1, axis=1)   # first row of each layer (0-indexed), ordered
    rows = np.arange(H)[:, None]
    count = sum((rows >= t[:, k][None]).astype(np.int64) for k in range(K - 1))
    inside = (rows >= t[:, 0][None]) & (rows <= t[:, K - 1][None])
    return np.where(inside, count, 0).astype(np.uint8)


def convert_eye(img_vol: np.ndarray, bd_pts: np.ndarray, depth: int = DEPTH):
    H, W, D = img_vol.shape
    ids = list(range(D))
    if D > depth:
        s = (D - depth) // 2
        ids = ids[s:s + depth]
    imgs, labs = [], []
    for d in ids:
        u8 = np.clip(np.round(img_vol[:, :, d] * 255.0), 0, 255).astype(np.uint8)
        lab = boundaries_to_labels(bd_pts[:, d, :], H)
        im = u8.astype(np.float32)
        if im.max() > 1.5:
            im = im / 255.0
        im = np.clip(cv2.resize(im, (GRID, GRID), interpolation=cv2.INTER_LINEAR).astype(np.float32), 0.0, 1.0)
        lb = np.rint(cv2.resize(lab.astype(np.float32), (GRID, GRID), interpolation=cv2.INTER_NEAREST)).astype(np.uint8)
        imgs.append(im)
        labs.append(lb)
    um = np.full(len(ids), AXIAL_UM * NATIVE_ROWS / GRID, np.float32)
    return np.stack(imgs).astype(np.float32), np.stack(labs), um


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mat-dir", required=True, help="folder (searched recursively) with the HCMS .mat files")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    n = 0
    for f in sorted(glob.glob(os.path.join(a.mat_dir, "**", "*.mat"), recursive=True)):
        data = load_mat(f)
        if data is None:
            continue
        stem = os.path.splitext(os.path.basename(f))[0]
        name = os.path.basename(os.path.dirname(f)) if stem == "subject_all" else stem
        img, lab, um = convert_eye(*data)
        np.savez_compressed(os.path.join(a.out_dir, f"{name}.npz"), image=img, label=lab, axial_um_per_px=um, scanner=np.array("Spectralis"))
        n += 1
        print(f"{name}: {img.shape}")
    print(f"{n} eyes written to {a.out_dir}")


if __name__ == "__main__":
    main()

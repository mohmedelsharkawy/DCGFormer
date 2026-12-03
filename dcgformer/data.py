"""Volume datasets, splits and training-time augmentation.

Every volume is one compressed ``.npz`` file holding the network input on the
model grid (see ``tools/prepare_duke.py`` and ``tools/prepare_hcms.py``):

=====================  ============  =========================================================
key                    dtype/shape   meaning
=====================  ============  =========================================================
``image``              float32       (D, H, W) intensities in [0, 1] (exactly the network input)
``label``              uint8         (D, H, W) layer labels; 255 = not annotated (ignored)
``axial_um_per_px``    float32       (D,) axial size of one row of the grid, per B-scan, in µm
``scanner``            str, optional acquisition device (informative only)
=====================  ============  =========================================================

``label`` may be missing for inference-only volumes.
"""
import glob
import json
import os
import random
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

IGNORE_INDEX = 255


def list_volumes(data_dir: str) -> List[str]:
    """Sorted list of the ``.npz`` volume files in ``data_dir``."""
    files = sorted(glob.glob(os.path.join(data_dir, "*.npz")))
    if not files:
        raise FileNotFoundError(f"no .npz volumes found in {data_dir}")
    return files


def volume_name(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def make_splits(files: List[str], split: Dict) -> Dict[str, List[str]]:
    """Train/validation/test split of the volume files.

    ``split["mode"]``:

    * ``"cv5"`` (Duke DME): 5-fold cross-validation over the sorted volumes; fold k tests volumes
      [2k, 2k+1], validates on the next two (cyclic) and trains on the remaining ones.
    * ``"file"`` (HCMS, LOUVRE): a JSON file (``path``) with the keys ``train``, ``val`` and ``test`` (volume names),
      or, for cross-validation, with a list ``folds`` of such entries, of which ``fold`` selects one
      (``configs/splits/hcms_cv5.json`` holds the five HCMS folds of the paper).
    * ``"explicit"``: lists of volume names under ``train``, ``val`` and ``test``.
    * ``"random"``: the sorted volumes are shuffled with ``numpy.random.RandomState(seed)`` and cut into
      round(train_frac n) training, round(val_frac n) validation and the remaining test volumes.
    * ``"all"``: every volume in every subset (inference / evaluation only).
    """
    files = sorted(files)
    by_name = {volume_name(f): f for f in files}
    mode = str(split.get("mode", "all")).lower()
    if mode == "all":
        return {"train": list(files), "val": list(files), "test": list(files)}
    if mode == "cv5":
        n, k = len(files), int(split.get("fold", 0))
        test = [files[(2 * k) % n], files[(2 * k + 1) % n]]
        val = [files[(2 * k + 2) % n], files[(2 * k + 3) % n]]
        return {"train": [f for f in files if f not in test and f not in val], "val": val, "test": test}
    if mode == "random":
        subjects = list(files)
        np.random.RandomState(int(split.get("seed", 42))).shuffle(subjects)
        n = len(subjects)
        n_train = max(1, int(round(float(split.get("train_frac", 0.7)) * n)))
        n_val = max(1, int(round(float(split.get("val_frac", 0.15)) * n)))
        n_test = max(1, n - n_train - n_val)
        while n_train + n_val + n_test > n:
            n_train = max(1, n_train - 1)
        while n_train + n_val + n_test < n:
            n_test += 1
        return {"train": subjects[:n_train], "val": subjects[n_train:n_train + n_val], "test": subjects[n_train + n_val:]}
    if mode in ("explicit", "file"):
        if mode == "explicit":
            spec = split
        else:
            if not split.get("path") or not os.path.exists(split["path"]):
                raise FileNotFoundError(f"split file not found: {split.get('path')} (set data.split.path in the config or pass --split-file; "
                                        "tools/make_cv_splits.py writes one for your own data)")
            with open(split["path"]) as fh:
                spec = json.load(fh)
            if isinstance(spec.get("folds"), list):          # cross-validation file: one entry per fold
                k = int(split.get("fold", 0))
                if not 0 <= k < len(spec["folds"]):
                    raise ValueError(f"fold {k} is not in {split['path']} ({len(spec['folds'])} folds)")
                spec = spec["folds"][k]
        out = {}
        for part in ("train", "val", "test"):
            names = spec.get(part, [])
            missing = [nm for nm in names if nm not in by_name]
            if missing:
                raise KeyError(f"split '{part}': volumes not found: {missing}")
            out[part] = [by_name[nm] for nm in names]
        return out
    raise ValueError(f"unknown split mode '{mode}'")


def boundary_from_mask_2d(mask2d: torch.Tensor, ignore_index: int = IGNORE_INDEX, thickness: int = 1) -> torch.Tensor:
    """Binary map of the label transitions of one B-scan (4-neighbourhood, both sides labelled)."""
    valid = mask2d != ignore_index
    if valid.sum().item() == 0:
        return mask2d.new_zeros(mask2d.shape, dtype=torch.float32)
    b = torch.zeros_like(mask2d, dtype=torch.bool)
    for dy, dx in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
        m2 = torch.roll(mask2d, shifts=(dy, dx), dims=(0, 1))
        v2 = torch.roll(valid, shifts=(dy, dx), dims=(0, 1))
        b |= (mask2d != m2) & valid & v2
    b = b.float()
    if thickness and thickness > 1:
        k = 2 * thickness + 1
        b = F.max_pool2d(b[None, None], kernel_size=k, stride=1, padding=k // 2)[0, 0]
    return (b > 0).float()


def translate(image: np.ndarray, mask: np.ndarray, dy: int, dx: int, ignore_index: int = IGNORE_INDEX):
    """Shift a (D, H, W) volume in the B-scan plane; uncovered pixels get intensity 0 and label ``ignore_index``."""
    out = np.zeros_like(image)
    gt = np.full_like(mask, ignore_index)
    h, w = mask.shape[-2:]
    ys = slice(max(0, -dy), min(h, h - dy)); xs = slice(max(0, -dx), min(w, w - dx))
    yd = slice(max(0, dy), min(h, h + dy)); xd = slice(max(0, dx), min(w, w + dx))
    out[..., yd, xd] = image[..., ys, xs]
    gt[..., yd, xd] = mask[..., ys, xs]
    return out, gt


class OCTVolumeDataset(Dataset):
    """Dataset of ``.npz`` volumes.

    Returns ``(image (1, D, H, W) float, label (D, H, W) long, boundary (1, D, H, W) float, name)``.

    Args:
        files: ``.npz`` paths.
        augment: ``None`` (evaluation) or a dict with
            ``flip`` (horizontal flip of the whole volume, p = 0.5),
            ``intensity`` (contrast x U(0.85, 1.15) and brightness + U(-0.05, 0.05), image only) and
            ``translation`` (maximum in-plane shift in px, uniform integer in [-t, t] for each axis).
            The paper uses flip + intensity + translation 8 on Duke DME and translation 8 on HCMS and LOUVRE.
    """

    def __init__(self, files: List[str], augment: Optional[Dict] = None, ignore_index: int = IGNORE_INDEX,
                 boundary_thickness: int = 1):
        self.files = list(files)
        self.augment = augment or None
        self.ignore_index = int(ignore_index)
        self.boundary_thickness = int(boundary_thickness)
        self.translation_rng = np.random.RandomState(0)

    def set_epoch(self, seed: int, epoch: int):
        """Re-seed the translation generator (separate from the global RNGs), as in the paper's protocol."""
        self.translation_rng.seed(((int(seed) + 1) * 10000 + int(epoch)) % (2 ** 32))  # unchanged for the paper seeds

    def __len__(self) -> int:
        return len(self.files)

    def load(self, i: int) -> Dict[str, np.ndarray]:
        with np.load(self.files[i], allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    def __getitem__(self, i: int):
        z = self.load(i)
        image = z["image"].astype(np.float32)
        label = z["label"].astype(np.int64) if "label" in z else np.full(image.shape, self.ignore_index, np.int64)
        aug = self.augment
        if aug:
            if aug.get("flip"):
                if random.random() < 0.5:
                    image = np.ascontiguousarray(image[:, :, ::-1])
                    label = np.ascontiguousarray(label[:, :, ::-1])
            if aug.get("intensity"):
                contrast = float(np.random.uniform(0.85, 1.15))
                brightness = float(np.random.uniform(-0.05, 0.05))
                image = np.clip(image * contrast + brightness, 0.0, 1.0).astype(np.float32)
            t = int(aug.get("translation", 0) or 0)
            if t > 0:
                dy, dx = self.translation_rng.randint(-t, t + 1, size=2)
                image, label = translate(image, label, int(dy), int(dx), self.ignore_index)
        x = torch.from_numpy(np.ascontiguousarray(image)).float().unsqueeze(0)
        y = torch.from_numpy(np.ascontiguousarray(label)).long()
        bnd = torch.stack([boundary_from_mask_2d(m, self.ignore_index, self.boundary_thickness) for m in y]).unsqueeze(0).float()
        return x, y, bnd, volume_name(self.files[i])

"""Write a patient-level k-fold cross-validation split file for a folder of .npz volumes.

All volumes of a patient are kept in the same fold, as in the paper's protocol. The patients are shuffled with
``--seed`` and dealt to the folds so that the folds hold similar numbers of volumes; fold k tests the patients of
fold k, validates on the first ``--val-fraction`` of the patients of fold k+1 and trains on all other patients.

``--patients`` is a CSV file with one line ``volume_name,patient_id`` per volume (volume name = file name without
``.npz``; a header line ``volume,patient`` is allowed). Without it, every volume is its own patient.

The output is read by ``train.py`` / ``test.py`` with ``data.split: {mode: file, path: <out>, fold: k}`` or
``--split-file <out> --fold k``. This tool builds a split for your own data; the fold lists of the paper are in
``configs/splits`` for the public datasets.

Usage:
    python tools/make_cv_splits.py --data-dir data/LOUVRE --patients patients.csv --out data/louvre_cv5.json
"""
import argparse
import csv
import glob
import json
import os

import numpy as np


def make_folds(volumes, patient_of, n_folds=5, seed=42, val_fraction=0.5):
    groups = {}
    for v in sorted(volumes):
        groups.setdefault(patient_of.get(v, v), []).append(v)
    patients = sorted(groups)
    if len(patients) < n_folds:
        raise ValueError(f"{len(patients)} patients cannot be split into {n_folds} folds")
    np.random.RandomState(seed).shuffle(patients)
    patients.sort(key=lambda p: -len(groups[p]))            # stable: larger patients first, shuffled order within a size
    parts = [[] for _ in range(n_folds)]
    for p in patients:                                      # each patient to the fold with the fewest volumes so far
        k = min(range(n_folds), key=lambda i: (sum(len(groups[q]) for q in parts[i]), i))
        parts[k].append(p)
    folds = []
    for k in range(n_folds):
        nxt = parts[(k + 1) % n_folds]
        n_val = max(1, int(round(val_fraction * len(nxt))))
        val_p, test_p = set(nxt[:n_val]), set(parts[k])
        train_p = [p for p in sorted(groups) if p not in val_p and p not in test_p]
        folds.append({"train": sorted(v for p in train_p for v in groups[p]),
                      "val": sorted(v for p in val_p for v in groups[p]),
                      "test": sorted(v for p in test_p for v in groups[p])})
    return folds


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, help="folder of .npz volumes")
    ap.add_argument("--patients", default=None, help="CSV: volume_name,patient_id (default: one patient per volume)")
    ap.add_argument("--out", required=True, help="output JSON split file")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-fraction", type=float, default=0.5, help="fraction of the next fold's patients used for validation")
    a = ap.parse_args()
    volumes = [os.path.splitext(os.path.basename(f))[0] for f in sorted(glob.glob(os.path.join(a.data_dir, "*.npz")))]
    if not volumes:
        raise FileNotFoundError(f"no .npz volumes found in {a.data_dir}")
    patient_of = {}
    if a.patients:
        with open(a.patients, newline="") as fh:
            for row in csv.reader(fh):
                if len(row) >= 2 and row[0].strip() and row[0].strip().lower() != "volume":
                    patient_of[row[0].strip()] = row[1].strip()
        missing = [v for v in volumes if v not in patient_of]
        if missing:
            raise KeyError(f"no patient given for: {missing[:10]}{' ...' if len(missing) > 10 else ''}")
    folds = make_folds(volumes, patient_of, a.folds, a.seed, a.val_fraction)
    for k, f in enumerate(folds):
        owner = {v: patient_of.get(v, v) for v in volumes}
        sets = [{owner[v] for v in f[p]} for p in ("train", "val", "test")]
        assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2]), "patient in two subsets"
        print(f"fold {k}: {len(f['train'])} training / {len(f['val'])} validation / {len(f['test'])} test volumes")
    with open(a.out, "w") as fh:
        json.dump({"description": f"patient-level {a.folds}-fold cross-validation (seed {a.seed})", "folds": folds}, fh, indent=1)
    print(f"written {a.out}")


if __name__ == "__main__":
    main()

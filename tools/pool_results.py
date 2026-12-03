"""Pool the per-volume results of several test.py runs (e.g. the five cross-validation folds).

The paper reports the mean and standard deviation over all test volumes of the five folds (every volume is a test
volume of exactly one fold).

Usage:
    python tools/pool_results.py results/dcgformer_s_duke_fold*_test
"""
import argparse
import csv
import os

import numpy as np

KEYS = [("dice", 100.0, "Dice (%)"), ("iou", 100.0, "IoU (%)"), ("hd95", 1.0, "HD95 (vox)"), ("be_um", 1.0, "BE (um)"),
        ("thick_err_um", 1.0, "Thickness error (um)"), ("topology", 100.0, "Topology violations (%)")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("result_dirs", nargs="+", help="output folders of test.py (each with per_volume.csv)")
    a = ap.parse_args()
    rows = []
    for d in a.result_dirs:
        with open(os.path.join(d, "per_volume.csv"), newline="") as fh:
            rows += [r for r in csv.DictReader(fh) if r.get("dice") not in (None, "")]
    names = [r["volume"] for r in rows]
    if len(set(names)) != len(names):
        raise SystemExit("a volume appears in more than one result folder")
    print(f"{len(rows)} volumes from {len(a.result_dirs)} result folders")
    for prefix, title in (("", ""), ("proj_", "ordering projection: ")):
        for k, scale, label in KEYS:
            vals = np.array([float(r[prefix + k]) for r in rows if r.get(prefix + k) not in (None, "")], dtype=float)
            vals = vals[np.isfinite(vals)]
            if vals.size:
                print(f"{title}{label}: {scale * vals.mean():.2f} ({scale * vals.std(ddof=1) if vals.size > 1 else 0.0:.2f})")


if __name__ == "__main__":
    main()

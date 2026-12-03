"""Evaluate a DCGFormer checkpoint and/or save its predictions.

Examples:
    # test eyes of Duke DME fold 0, with predictions and the ordering projection
    python test.py --config configs/duke.yaml --data-dir data/duke_npz --fold 0 \
        --checkpoint checkpoints/dcgformer_s_duke_fold0.pth --save-predictions --ordering-projection

    # test eyes of HCMS fold 0
    python test.py --config configs/hcms.yaml --data-dir data/hcms_npz --fold 0 \
        --checkpoint checkpoints/dcgformer_s_hcms_fold0.pth

    # inference on your own volumes (labels optional): every .npz in the folder
    python test.py --config configs/louvre.yaml --data-dir my_volumes --split all \
        --checkpoint checkpoints/dcgformer_s_louvre_fold0.pth --save-predictions

Writes <out-dir>/per_volume.csv, <out-dir>/summary.json and, with --save-predictions,
<out-dir>/predictions/<name>.npz (``prediction`` uint8 (D, H, W), ``surfaces`` float32 (S, D, W) of the
finest surface head in rows of the model grid, and ``projection`` with --ordering-projection).
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # run from any folder, also with python -I

from dcgformer.data import OCTVolumeDataset, list_volumes, make_splits
from dcgformer.metrics import volume_metrics
from dcgformer.models import ordering_projection
from dcgformer.utils import build_model, load_checkpoint, load_config, resolve_device

SUMMARY_KEYS = [("dice", 100.0, "Dice (%)"), ("iou", 100.0, "IoU (%)"), ("hd95", 1.0, "HD95 (vox)"), ("be_um", 1.0, "BE (um)"),
                ("thick_err_um", 1.0, "Thickness error (um)"), ("topology", 100.0, "Topology violations (%)")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-dir", default=None, help="folder of .npz volumes (overrides data.data_dir)")
    ap.add_argument("--split", default="test", choices=["test", "val", "train", "all"], help="subset to evaluate")
    ap.add_argument("--fold", type=int, default=None, help="cross-validation fold (0..4; split mode cv5 or a split file with folds)")
    ap.add_argument("--split-file", default=None, help="JSON split file (overrides data.split.path)")
    ap.add_argument("--out-dir", default=None, help="default: results/<checkpoint name>_<split>")
    ap.add_argument("--device", default="auto", help="cuda | cpu | auto")
    ap.add_argument("--no-amp", action="store_true", help="fp32 on CUDA (default: fp16 autocast on CUDA, as in the paper; CPU is always fp32)")
    ap.add_argument("--save-predictions", action="store_true")
    ap.add_argument("--ordering-projection", action="store_true", help="also compute the order-guaranteed projection (paper Sec. III-E)")
    a = ap.parse_args()

    cfg = load_config(a.config)
    if a.data_dir:
        cfg["data"]["data_dir"] = a.data_dir
    if a.split_file:
        cfg["data"]["split"].update(mode="file", path=a.split_file)
    if a.fold is not None:
        cfg["data"]["split"]["fold"] = a.fold
    files = list_volumes(cfg["data"]["data_dir"])
    files = files if a.split == "all" else make_splits(files, cfg["data"]["split"])[a.split]
    num_classes = int(cfg["model"]["num_classes"])
    background = cfg["model"].get("background_class")
    ignore = int(cfg["data"].get("ignore_index", 255))
    device = resolve_device(a.device)
    amp = device.type == "cuda" and not a.no_amp

    model = build_model(cfg)
    load_checkpoint(model, a.checkpoint)
    model.to(device).eval()
    out = a.out_dir or os.path.join("results", f"{os.path.splitext(os.path.basename(a.checkpoint))[0]}_{a.split}")
    os.makedirs(out, exist_ok=True)
    if a.save_predictions:
        os.makedirs(os.path.join(out, "predictions"), exist_ok=True)

    ds = OCTVolumeDataset(files, augment=None, ignore_index=ignore)
    rows, times = [], []
    for i in range(len(ds)):
        x, y, _, name = ds[i]
        meta = ds.load(i)
        has_label = "label" in meta
        um = meta.get("axial_um_per_px", np.ones(x.shape[1], np.float32))
        if tuple(x.shape[-3:]) != tuple(model.img_size):
            raise SystemExit(f"{name}: volume is {tuple(x.shape[-3:])} (D, H, W) but the model expects {tuple(model.img_size)} "
                             f"(model.img_size in {a.config}). Use 256 x 256 B-scans and a checkpoint/config with the same number of B-scans.")
        x = x[None].to(device)
        with torch.no_grad():
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                o = model(x, return_all=True)
            seg = o["seg"].float()
            pred = seg.argmax(1)[0].cpu().numpy().astype(np.uint8)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append(1000.0 * (time.perf_counter() - t0))
            surfaces = o["heights"][-1][0][0].float().cpu().numpy()
            proj = None
            if a.ordering_projection:
                fin = o["heights"][-1][0].float()
                _, pm = ordering_projection(seg, torch.stack([fin[:, 0], fin[:, -1]], dim=1), background)
                proj = pm[0].cpu().numpy().astype(np.uint8)
        if a.save_predictions:
            save = {"prediction": pred, "surfaces": surfaces.astype(np.float32)}
            if proj is not None:
                save["projection"] = proj
            np.savez_compressed(os.path.join(out, "predictions", f"{name}.npz"), **save)
        row = {"volume": name}
        if has_label:
            gt = y.numpy()
            m = volume_metrics(pred, gt, num_classes, background, um, ignore)
            row.update({k: m[k] for k, _, _ in SUMMARY_KEYS})
            names = cfg.get("layer_names") or [f"layer{c}" for c in range(len(m["dice_per_layer"]))]
            row.update({f"dice_{n}": v for n, v in zip(names, m["dice_per_layer"])})
            if proj is not None:
                mp = volume_metrics(proj, gt, num_classes, background, um, ignore)
                row.update({f"proj_{k}": mp[k] for k, _, _ in SUMMARY_KEYS})
            print(f"{name}: Dice {100 * m['dice']:.2f}  IoU {100 * m['iou']:.2f}  HD95 {m['hd95']:.2f}  BE {m['be_um']:.2f} um  "
                  f"Thick {m['thick_err_um']:.2f} um  Topo {100 * m['topology']:.2f} %"
                  + (f"  | projection Dice {100 * mp['dice']:.2f} Topo {100 * mp['topology']:.2f} %" if proj is not None else ""), flush=True)
        else:
            print(f"{name}: predicted (no label in file)", flush=True)
        rows.append(row)

    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(os.path.join(out, "per_volume.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    summary = {"checkpoint": os.path.basename(a.checkpoint), "dataset": cfg["dataset"], "split": a.split, "n_volumes": len(rows),
               "device": str(device), "amp": amp, "forward_ms_mean": float(np.mean(times)) if times else None, "metrics": {}}
    labelled = [r for r in rows if "dice" in r]
    for prefix in ("", "proj_"):
        for k, scale, label in SUMMARY_KEYS:
            vals = np.array([r[prefix + k] for r in labelled if prefix + k in r], dtype=float)
            vals = vals[np.isfinite(vals)]
            if vals.size:
                summary["metrics"][("projection " if prefix else "") + label] = {"mean": float(scale * vals.mean()), "sd": float(scale * vals.std(ddof=1)) if vals.size > 1 else 0.0}
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    if labelled:
        print("mean over %d volumes: " % len(labelled) + ", ".join(f"{k} {v['mean']:.2f}" for k, v in summary["metrics"].items()))
    print(f"results written to {out}")


if __name__ == "__main__":
    main()

"""Train DCGFormer.

Example:
    python train.py --config configs/duke.yaml --data-dir data/duke_npz --fold 0
    python train.py --config configs/hcms.yaml --data-dir data/hcms_npz --fold 0
    python train.py --config configs/duke.yaml --data-dir data/duke_npz --fold 0 --device cpu --max-iters 2   # quick smoke test

Protocol of the paper: AdamW (lr 1e-4, weight decay 0.01), cosine annealing over the epochs,
span and gate parameters at 20x the learning rate without weight decay, mixed precision (CUDA),
gradient clipping at 1.0, batch size 1, optional weight EMA (0.995 on Duke DME and HCMS, none on
LOUVRE), and the checkpoint with the best validation mIoU (EMA weights when EMA is on).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # run from any folder, also with python -I

from dcgformer.data import OCTVolumeDataset, list_volumes, make_splits, volume_name
from dcgformer.losses import DCGFormerLoss
from dcgformer.metrics import miou_dice_fg
from dcgformer.utils import build_model, load_config, resolve_device, setup_seed


def enable_activation_checkpointing(model):
    """Recompute the convolutional stages in the backward pass (saves GPU memory, same results)."""
    mods = [model.input_proj, *model.encoders, *model.decoders, model.boundary_head, model.seg_head, model.coarse_surface, *model.refine_heads]
    for m in mods:
        original = m.forward

        def forward(*args, _m=m, _f=original, **kw):
            if _m.training and torch.is_grad_enabled():
                return checkpoint(_f, *args, use_reentrant=False, **kw)
            return _f(*args, **kw)
        m.forward = forward


def param_groups(model, lr, weight_decay, span_mult):
    """Span predictors and confidence gates get ``span_mult`` x the learning rate and no weight decay."""
    fast = [p for n, p in model.named_parameters() if ".span_d." in n or ".span_w." in n or n.startswith("gate_")]
    ids = {id(p) for p in fast}
    rest = [p for p in model.parameters() if id(p) not in ids]
    return [{"params": rest}, {"params": fast, "lr": span_mult * lr, "weight_decay": 0.0}]


@torch.no_grad()
def validate(model, loader, device, num_classes, exclude_bg, amp):
    model.eval()
    ious, dices = [], []
    for x, y, _, _ in loader:
        x, y = x.to(device), y.to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp and x.is_cuda):
            seg, _ = model(x)
        miou, mdice = miou_dice_fg(seg.float().argmax(1), y, num_classes, exclude_bg=exclude_bg)
        ious.append(miou)
        dices.append(mdice)
    return float(np.mean(ious)), float(np.mean(dices))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="YAML config (configs/*.yaml)")
    ap.add_argument("--data-dir", default=None, help="folder of .npz volumes (overrides data.data_dir)")
    ap.add_argument("--split-file", default=None, help="JSON split file (overrides data.split.path)")
    ap.add_argument("--out-dir", default=None, help="output folder (default runs/<dataset>[_fold<k>]_seed<seed>)")
    ap.add_argument("--fold", type=int, default=None, help="cross-validation fold (0..4; split mode cv5 or a split file with folds)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max-iters", type=int, default=None, help="stop after this many training iterations (smoke test)")
    ap.add_argument("--device", default="auto", help="cuda | cpu | auto")
    ap.add_argument("--no-amp", action="store_true", help="disable mixed precision")
    a = ap.parse_args()

    cfg = load_config(a.config)
    if a.data_dir:
        cfg["data"]["data_dir"] = a.data_dir
    if a.split_file:
        cfg["data"]["split"].update(mode="file", path=a.split_file)
    if a.fold is not None:
        cfg["data"]["split"]["fold"] = a.fold
    t = cfg["train"]
    if a.seed is not None:
        t["seed"] = a.seed
    if a.epochs is not None:
        t["epochs"] = a.epochs
    seed, epochs = int(t["seed"]), int(t["epochs"])
    device = resolve_device(a.device)
    amp = bool(t["amp"]) and not a.no_amp and device.type == "cuda"
    num_classes = int(cfg["model"]["num_classes"])
    background = cfg["model"].get("background_class")
    ignore = int(cfg["data"].get("ignore_index", 255))

    tag = cfg["dataset"] + (f"_fold{cfg['data']['split']['fold']}" if "fold" in cfg["data"]["split"] else "") + f"_seed{seed}"
    out = a.out_dir or os.path.join("runs", tag)
    os.makedirs(out, exist_ok=True)

    setup_seed(seed)
    splits = make_splits(list_volumes(cfg["data"]["data_dir"]), cfg["data"]["split"])
    train_ds = OCTVolumeDataset(splits["train"], augment=t.get("augment"), ignore_index=ignore)
    val_ds = OCTVolumeDataset(splits["val"], augment=None, ignore_index=ignore)
    train_loader = DataLoader(train_ds, batch_size=int(t["batch_size"]), shuffle=True, num_workers=int(t.get("num_workers", 0)), pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)
    with open(os.path.join(out, "split.json"), "w") as fh:
        json.dump({k: [volume_name(f) for f in v] for k, v in splits.items()}, fh, indent=1)

    model = build_model(cfg).to(device)
    if t.get("activation_checkpointing"):
        enable_activation_checkpointing(model)
    criterion = DCGFormerLoss(num_classes, background, ignore, **cfg["loss"]).to(device)
    opt = torch.optim.AdamW(param_groups(model, float(t["lr"]), float(t["weight_decay"]), float(t["span_lr_multiplier"])),
                            lr=float(t["lr"]), weight_decay=float(t["weight_decay"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=1024.0)
    ema_decay = float(t.get("ema_decay", 0.0))
    ema = {k: v.detach().clone().float() for k, v in model.state_dict().items()} if ema_decay > 0 else None
    print(f"DCGFormer-{cfg['model']['model_size']} | {model.count_parameters():,} parameters | train {len(train_ds)} / val {len(val_ds)} volumes | "
          f"device {device} | AMP {amp} | EMA {ema_decay}", flush=True)

    def swap_in(state):
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict({k: v.to(backup[k].dtype) for k, v in state.items()})
        return backup

    history = {"train_loss": [], "val_mIoU": [], "val_mDice": []}
    best, best_epoch, it = -1.0, 0, 0
    exclude_bg = background is not None
    started = time.time()
    for epoch in range(1, epochs + 1):
        setup_seed(seed * 10000 + epoch)  # shuffling, flip/intensity augmentation and dropout of this epoch
        train_ds.set_epoch(seed, epoch)   # translation offsets of this epoch
        model.train()
        losses = []
        for x, y, bnd, _ in train_loader:
            x, y, bnd = x.to(device), y.to(device), bnd.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                outp = model(x, return_all=True)
            outp["seg"], outp["bnd"] = outp["seg"].float(), outp["bnd"].float()
            loss, parts = criterion(outp, y, bnd)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(t["grad_clip"]))
            scaler.step(opt)
            scaler.update()
            if ema is not None:
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if v.dtype.is_floating_point:
                            ema[k].mul_(ema_decay).add_(v.detach().float(), alpha=1.0 - ema_decay)
                        else:
                            ema[k].copy_(v)
            losses.append(float(loss.detach()))
            it += 1
            if a.max_iters and it >= a.max_iters:
                break

        backup = swap_in(ema) if ema is not None else None
        vi, vd = validate(model, val_loader, device, num_classes, exclude_bg, amp)
        if vi > best:
            best, best_epoch = vi, epoch
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, os.path.join(out, "best_model.pth"))
        if backup is not None:
            model.load_state_dict(backup)
        sched.step()
        history["train_loss"].append(float(np.mean(losses)))
        history["val_mIoU"].append(vi)
        history["val_mDice"].append(vd)
        print(f"epoch {epoch}/{epochs} loss {np.mean(losses):.4f} val mIoU {vi:.4f} val Dice {vd:.4f} best {best:.4f} (epoch {best_epoch}) "
              f"[{(time.time() - started) / 60:.1f} min]", flush=True)
        torch.save({"model": model.state_dict(), "ema": ema, "optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "epoch": epoch},
                   os.path.join(out, "last.pth"))
        with open(os.path.join(out, "history.json"), "w") as fh:
            json.dump({"history": history, "best_val_mIoU": best, "best_epoch": best_epoch, "config": cfg}, fh, indent=1)
        if a.max_iters and it >= a.max_iters:
            print(f"stopped after {it} iterations (--max-iters)", flush=True)
            break
    print(f"best validation mIoU {best:.4f} at epoch {best_epoch}; checkpoint: {os.path.join(out, 'best_model.pth')}", flush=True)


if __name__ == "__main__":
    main()

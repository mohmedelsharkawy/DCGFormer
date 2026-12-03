"""Configuration, model construction, checkpoints and seeding."""
import copy
import os
import random
from typing import Dict, Optional

import numpy as np
import torch
import yaml

from .models import DCGFormer

DEFAULTS = {
    "dataset": "custom",
    "data": {"data_dir": None, "split": {"mode": "all"}, "ignore_index": 255},
    "model": {"num_classes": None, "background_class": None, "img_size": [11, 256, 256], "model_size": "S", "dropout": 0.1},
    "train": {"epochs": 100, "lr": 1.0e-4, "weight_decay": 0.01, "span_lr_multiplier": 20.0, "batch_size": 1, "amp": True,
              "grad_clip": 1.0, "ema_decay": 0.0, "seed": 42, "augment": {"flip": False, "intensity": False, "translation": 8},
              "activation_checkpointing": False, "num_workers": 0},
    "loss": {"w_bnd": 0.5, "w_surf": 0.02, "w_rast": 0.5},
    "layer_names": None,
}


def _merge(base: Dict, over: Dict) -> Dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str) -> Dict:
    """Read a YAML config and fill in the defaults. Relative ``data_dir`` and split-file paths are resolved against the
    repository root (the parent of the ``configs`` folder) when they do not exist relative to the working directory."""
    with open(path) as fh:
        cfg = _merge(DEFAULTS, yaml.safe_load(fh) or {})
    root = os.path.dirname(os.path.dirname(os.path.abspath(path)))
    d = cfg["data"].get("data_dir")
    if d and not os.path.isabs(d) and not os.path.exists(d):
        cand = os.path.join(root, d)
        if os.path.exists(cand):
            cfg["data"]["data_dir"] = cand
    f = cfg["data"]["split"].get("path")
    if f and not os.path.isabs(f) and not os.path.exists(f):
        cand = os.path.join(root, f)
        if os.path.exists(cand):
            cfg["data"]["split"]["path"] = cand
    return cfg


def build_model(cfg: Dict) -> DCGFormer:
    m = cfg["model"]
    if m.get("num_classes") is None:
        raise ValueError("model.num_classes must be set in the config")
    return DCGFormer(num_classes=int(m["num_classes"]), background_class=m.get("background_class"),
                     img_size=tuple(int(v) for v in m["img_size"]), model_size=str(m.get("model_size", "S")),
                     dropout=float(m.get("dropout", 0.1)))


def load_checkpoint(model: torch.nn.Module, path: str, map_location="cpu", strict: bool = True):
    """Load a plain ``state_dict`` (or a dict holding one under ``ema`` / ``model`` / ``state_dict``).

    For a training ``last.pth`` the EMA weights are used when the run had EMA (as for ``best_model.pth``),
    otherwise the raw model weights.
    """
    state = torch.load(path, map_location=map_location, weights_only=True)
    if isinstance(state, dict) and isinstance(state.get("ema"), dict):
        state = state["ema"]
    elif isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
        state = state["model"]
    elif isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    return model.load_state_dict(state, strict=strict)


def setup_seed(seed: int, deterministic: bool = True):
    seed = int(seed) % (2 ** 32)  # numpy accepts 0 .. 2**32 - 1; unchanged for the paper seeds
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(name: Optional[str]) -> torch.device:
    if name in (None, "", "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)

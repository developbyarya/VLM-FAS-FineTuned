"""
utils/utils.py
==============
Shared utilities: config loading, seeding, device setup, logging.
"""

import os
import random
import logging
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml


# ============================================================
#  CONFIG
# ============================================================

def load_config(config_path: str) -> Dict:
    """Load YAML config and return as nested dict."""
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg


def merge_config(base: Dict, override: Dict) -> Dict:
    """Recursively merge override into base."""
    merged = base.copy()
    for k, v in override.items():
        if k in merged and isinstance(merged[k], dict) and isinstance(v, dict):
            merged[k] = merge_config(merged[k], v)
        else:
            merged[k] = v
    return merged


def get_nested(cfg: Dict, *keys, default=None):
    """Safe nested dict access: get_nested(cfg, 'model', 'backbone')"""
    d = cfg
    for key in keys:
        if isinstance(d, dict) and key in d:
            d = d[key]
        else:
            return default
    return d


# ============================================================
#  REPRODUCIBILITY
# ============================================================

def set_seed(seed: int = 42):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
#  DEVICE
# ============================================================

def get_device(prefer_cuda: bool = True) -> str:
    if prefer_cuda and torch.cuda.is_available():
        device = "cuda"
        gpu_name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"Using GPU: {gpu_name} ({vram:.1f} GB VRAM)")
    elif torch.backends.mps.is_available():
        device = "mps"
        print("Using Apple MPS")
    else:
        device = "cpu"
        print("Using CPU")
    return device


# ============================================================
#  LOGGING
# ============================================================

def setup_logger(log_dir: str = "logs", name: str = "fas_vlm") -> logging.Logger:
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    fmt = logging.Formatter("[%(asctime)s][%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")

    # Console handler
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler
    fh = logging.FileHandler(Path(log_dir) / f"{name}.log")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


# ============================================================
#  MODEL UTILS
# ============================================================

def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    return {"total": total, "trainable": trainable, "frozen": frozen}


def print_model_summary(model: torch.nn.Module):
    counts = count_parameters(model)
    print("=" * 50)
    print(f"Model Parameter Summary")
    print(f"  Total      : {counts['total']:>12,}")
    print(f"  Trainable  : {counts['trainable']:>12,}")
    print(f"  Frozen     : {counts['frozen']:>12,}")
    print(f"  Ratio      : {counts['trainable']/counts['total']*100:.2f}% trainable")
    print("=" * 50)


# ============================================================
#  METRIC UTILS
# ============================================================

def format_metrics(metrics: Dict) -> str:
    parts = []
    for k, v in metrics.items():
        if isinstance(v, float):
            parts.append(f"{k}: {v:.4f}")
        elif isinstance(v, int):
            parts.append(f"{k}: {v}")
    return " | ".join(parts)

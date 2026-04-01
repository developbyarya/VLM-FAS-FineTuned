"""
train.py
========
Main training script for FAS-VLM.

Usage:
  python train.py --config configs/config.yaml
  python train.py --config configs/config.yaml --data.train_dir /path/to/train
  python train.py --config configs/config.yaml --training.epochs 50
"""

import argparse
import sys
from pathlib import Path

import torch

# ── Add project root to path ──
sys.path.insert(0, str(Path(__file__).parent))

from utils.utils import load_config, merge_config, set_seed, get_device, setup_logger
from data.dataset import build_dataloaders, build_test_loader
from models.fas_vlm import FASVLMModel
from models.cache_builder import CacheBuilder
from trainers.trainer import FASTrainer


def parse_args():
    parser = argparse.ArgumentParser("FAS-VLM Training")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--override", nargs="*", default=[],
                        help="Override config values: key.subkey=value")
    return parser.parse_args()


def apply_overrides(cfg: dict, overrides: list) -> dict:
    """Apply CLI overrides like 'training.epochs=50'."""
    for item in overrides:
        keys, val = item.split("=", 1)
        keys = keys.split(".")
        # Try to cast
        try:
            val = int(val)
        except ValueError:
            try:
                val = float(val)
            except ValueError:
                if val.lower() == "true":
                    val = True
                elif val.lower() == "false":
                    val = False

        d = cfg
        for k in keys[:-1]:
            d = d.setdefault(k, {})
        d[keys[-1]] = val
    return cfg


def main():
    args = parse_args()
    cfg = load_config(args.config)
    cfg = apply_overrides(cfg, args.override)

    # ── Setup ─────────────────────────────────────────────
    logger = setup_logger(cfg["training"]["log_dir"])
    set_seed(cfg["training"]["seed"])
    device = get_device()

    class_names = cfg["classes"]["names"]
    logger.info(f"Classes: {class_names}")

    # ── Data ──────────────────────────────────────────────
    logger.info("Building dataloaders...")
    train_loader, val_loader = build_dataloaders(
        train_dir=cfg["data"]["train_dir"],
        class_names=class_names,
        image_size=cfg["model"]["image_size"],
        batch_size=cfg["training"]["batch_size"],
        num_workers=cfg["data"]["num_workers"],
        pin_memory=cfg["data"]["pin_memory"],
        val_dir=cfg["data"].get("val_dir"),
        val_split=cfg["data"]["val_split"],
        augmentation_cfg=cfg["augmentation"],
        seed=cfg["training"]["seed"],
    )
    logger.info(f"Train: {len(train_loader.dataset)} | Val: {len(val_loader.dataset)}")

    # ── Model ─────────────────────────────────────────────
    logger.info("Building FAS-VLM model...")
    prompt_cfg = cfg["prompt"]
    tip_cfg = cfg["tip_adapter"]

    model = FASVLMModel(
        class_names=class_names,
        clip_model_name=cfg["model"]["backbone"],
        # Prompt learning
        n_ctx=prompt_cfg["n_ctx"],
        ctx_init=prompt_cfg["ctx_init"],
        class_token_position=prompt_cfg["class_token_position"],
        csc=prompt_cfg["csc"],
        use_meta_net=prompt_cfg["use_meta_net"],
        meta_net_hidden_dim=prompt_cfg["meta_net_hidden_dim"],
        # Tip-Adapter
        tip_alpha=tip_cfg["alpha"],
        tip_beta=tip_cfg["beta"],
        tip_use_mlp=tip_cfg["use_mlp"],
        adapter_hidden_dim=tip_cfg["adapter_hidden_dim"],
        device=device,
    )

    logger.info(f"Trainable: {model.trainable_param_count():,} / {model.total_param_count():,} params")

    # ── Tip-Adapter Cache ──────────────────────────────────
    if tip_cfg["enabled"]:
        logger.info("Building Tip-Adapter cache...")
        cache_builder = CacheBuilder(
            model=model,
            class_names=class_names,
            cache_dir=cfg["data"]["cache_dir"],
            device=device,
        )

        # Use training-free for first run, then fine-tune
        trainable_cache = (tip_cfg["mode"] == "finetune")
        cache_builder.build_and_set_cache(
            train_loader=train_loader,
            shots=tip_cfg["cache_shots"],
            use_full_cache=False,
            force_rebuild=not cfg["data"]["cache_features"],
            trainable_cache=trainable_cache,
        )
        logger.info(f"Tip-Adapter mode: {tip_cfg['mode']}")

    # ── Class weights ──────────────────────────────────────
    class_weights = None
    if cfg["loss"]["class_weights"] is None and hasattr(train_loader.dataset, "get_class_weights_tensor"):
        class_weights = train_loader.dataset.get_class_weights_tensor(device)
        logger.info(f"Auto class weights: {class_weights.tolist()}")

    # ── Trainer ───────────────────────────────────────────
    opt_cfg = cfg["optimizer"]
    adp_opt_cfg = cfg["adapter_optimizer"]
    sch_cfg = cfg["scheduler"]
    train_cfg = cfg["training"]

    trainer = FASTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        class_names=class_names,
        device=device,
        label_smoothing=cfg["loss"]["label_smoothing"],
        class_weights=class_weights,
        prompt_lr=opt_cfg["lr"],
        prompt_weight_decay=opt_cfg["weight_decay"],
        adapter_lr=adp_opt_cfg["lr"],
        adapter_weight_decay=adp_opt_cfg["weight_decay"],
        scheduler_name=sch_cfg["name"],
        warmup_epochs=sch_cfg["warmup_epochs"],
        min_lr=sch_cfg["min_lr"],
        epochs=train_cfg["epochs"],
        amp=train_cfg["amp"],
        gradient_clip=train_cfg["gradient_clip"],
        eval_freq=train_cfg["eval_freq"],
        save_dir=train_cfg["save_dir"],
        log_dir=train_cfg["log_dir"],
        log_interval=cfg["logging"]["log_interval"],
        use_wandb=cfg["logging"]["use_wandb"],
        wandb_project=cfg["logging"]["wandb_project"],
    )

    # ── Train ─────────────────────────────────────────────
    history = trainer.fit(resume_path=train_cfg.get("resume", ""))

    # ── Test ──────────────────────────────────────────────
    if cfg["data"].get("test_dir") and Path(cfg["data"]["test_dir"]).exists():
        logger.info("Running test evaluation...")
        test_loader = build_test_loader(
            test_dir=cfg["data"]["test_dir"],
            class_names=class_names,
            image_size=cfg["model"]["image_size"],
            batch_size=cfg["training"]["batch_size"],
            num_workers=cfg["data"]["num_workers"],
            augmentation_cfg=cfg["augmentation"],
        )
        # Load best model
        best_ckpt = Path(train_cfg["save_dir"]) / "best_model.pth"
        if best_ckpt.exists():
            trainer.load_checkpoint(str(best_ckpt))
        test_results = trainer.test(test_loader)
        logger.info(f"Test Macro F1: {test_results['test_macro_f1']:.4f}")
        logger.info(f"Test Accuracy: {test_results['test_accuracy']:.4f}")

    logger.info("Done.")


if __name__ == "__main__":
    main()

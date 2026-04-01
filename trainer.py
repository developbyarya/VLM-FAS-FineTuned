"""
trainers/trainer.py
===================
Training and evaluation loop for FAS-VLM.
Supports:
  - Mixed precision training (AMP)
  - Prompt learner + Tip-Adapter joint fine-tuning
  - Macro F1, per-class accuracy, confusion matrix
  - WandB logging (optional)
  - Checkpoint saving / resume
"""

import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score,
)
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from torch.utils.data import DataLoader
from tqdm import tqdm


class FASTrainer:
    """
    End-to-end trainer for FAS-VLM.
    Only updates: prompt_learner parameters + tip_adapter parameters.
    CLIP backbone is kept frozen.
    """

    def __init__(
        self,
        model,                          # FASVLMModel
        train_loader: DataLoader,
        val_loader: DataLoader,
        class_names: List[str],
        device: str = "cuda",
        # Loss
        label_smoothing: float = 0.1,
        class_weights: Optional[torch.Tensor] = None,
        # Optimizer - Prompt Learner
        prompt_lr: float = 2e-3,
        prompt_weight_decay: float = 5e-4,
        # Optimizer - Tip-Adapter
        adapter_lr: float = 2e-4,
        adapter_weight_decay: float = 1e-4,
        # Scheduler
        scheduler_name: str = "cosine",
        warmup_epochs: int = 2,
        min_lr: float = 1e-6,
        # Training
        epochs: int = 30,
        amp: bool = True,
        gradient_clip: float = 1.0,
        eval_freq: int = 1,
        # Logging
        save_dir: str = "checkpoints",
        log_dir: str = "logs",
        log_interval: int = 10,
        use_wandb: bool = False,
        wandb_project: str = "fas-vlm",
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.class_names = class_names
        self.n_classes = len(class_names)
        self.device = device
        self.epochs = epochs
        self.amp = amp
        self.gradient_clip = gradient_clip
        self.eval_freq = eval_freq
        self.log_interval = log_interval
        self.use_wandb = use_wandb

        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # ── Loss ──────────────────────────────────────────
        self.criterion = nn.CrossEntropyLoss(
            weight=class_weights.to(device) if class_weights is not None else None,
            label_smoothing=label_smoothing,
        )

        # ── Optimizers ────────────────────────────────────
        param_groups = model.get_trainable_params()
        self.optimizer = torch.optim.AdamW(
            [
                {"params": param_groups["prompt_learner"], "lr": prompt_lr, "weight_decay": prompt_weight_decay},
                {"params": param_groups["tip_adapter"], "lr": adapter_lr, "weight_decay": adapter_weight_decay},
                {"params": param_groups["logit_scale"], "lr": prompt_lr * 0.1, "weight_decay": 0.0},
            ]
        )

        # ── Scheduler ─────────────────────────────────────
        total_steps = epochs * len(train_loader)
        warmup_steps = warmup_epochs * len(train_loader)
        self.scheduler = self._build_scheduler(scheduler_name, total_steps, warmup_steps, min_lr)
        self.warmup_steps = warmup_steps
        self.current_step = 0

        # ── AMP ───────────────────────────────────────────
        self.scaler = GradScaler() if amp else None

        # ── State ─────────────────────────────────────────
        self.best_val_f1 = 0.0
        self.history: Dict[str, List] = {
            "train_loss": [], "val_loss": [],
            "val_acc": [], "val_macro_f1": [],
            "lr": [],
        }

        # ── WandB ─────────────────────────────────────────
        if use_wandb:
            import wandb
            wandb.init(project=wandb_project)
            wandb.watch(model, log="gradients")

    def _build_scheduler(self, name, total_steps, warmup_steps, min_lr):
        if name == "cosine":
            return CosineAnnealingLR(
                self.optimizer,
                T_max=total_steps - warmup_steps,
                eta_min=min_lr,
            )
        elif name == "step":
            return StepLR(self.optimizer, step_size=total_steps // 3, gamma=0.1)
        else:
            return None

    def _warmup_lr(self, step: int):
        if step < self.warmup_steps:
            scale = (step + 1) / max(1, self.warmup_steps)
            for pg in self.optimizer.param_groups:
                pg["lr"] = pg["lr"] * scale

    def train_epoch(self, epoch: int) -> Dict:
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        start = time.time()

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}", leave=False)
        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            # Warmup
            self._warmup_lr(self.current_step)
            self.current_step += 1

            self.optimizer.zero_grad()

            if self.amp and self.scaler:
                with autocast():
                    logits, _ = self.model(images)
                    loss = self.criterion(logits, labels)
                self.scaler.scale(loss).backward()
                if self.gradient_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(
                        [p for p in self.model.parameters() if p.requires_grad],
                        self.gradient_clip
                    )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                logits, _ = self.model(images)
                loss = self.criterion(logits, labels)
                loss.backward()
                if self.gradient_clip > 0:
                    nn.utils.clip_grad_norm_(
                        [p for p in self.model.parameters() if p.requires_grad],
                        self.gradient_clip
                    )
                self.optimizer.step()

            if self.scheduler and self.current_step >= self.warmup_steps:
                self.scheduler.step()

            # Stats
            total_loss += loss.item()
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            if (batch_idx + 1) % self.log_interval == 0:
                avg_loss = total_loss / (batch_idx + 1)
                acc = correct / total
                lr = self.optimizer.param_groups[0]["lr"]
                pbar.set_postfix(loss=f"{avg_loss:.4f}", acc=f"{acc:.3f}", lr=f"{lr:.2e}")

        elapsed = time.time() - start
        metrics = {
            "train_loss": total_loss / len(self.train_loader),
            "train_acc": correct / total,
            "elapsed": elapsed,
            "lr": self.optimizer.param_groups[0]["lr"],
        }
        return metrics

    @torch.no_grad()
    def evaluate(self) -> Dict:
        self.model.eval()
        all_preds = []
        all_labels = []
        total_loss = 0.0

        for images, labels in tqdm(self.val_loader, desc="Evaluating", leave=False):
            images = images.to(self.device, non_blocking=True)
            labels_dev = labels.to(self.device, non_blocking=True)

            logits, _ = self.model(images)
            loss = self.criterion(logits, labels_dev)
            total_loss += loss.item()

            preds = logits.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)

        macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
        accuracy = accuracy_score(all_labels, all_preds)
        per_class_f1 = f1_score(all_labels, all_preds, average=None, zero_division=0)
        cm = confusion_matrix(all_labels, all_preds)

        metrics = {
            "val_loss": total_loss / len(self.val_loader),
            "val_acc": accuracy,
            "val_macro_f1": macro_f1,
            "per_class_f1": {self.class_names[i]: per_class_f1[i] for i in range(self.n_classes)},
            "confusion_matrix": cm,
        }
        return metrics

    def fit(self, resume_path: str = ""):
        """Full training loop."""
        start_epoch = 0
        if resume_path and Path(resume_path).exists():
            start_epoch = self.load_checkpoint(resume_path)

        print(f"\n{'='*60}")
        print(f"FAS-VLM Training")
        print(f"  Trainable params : {self.model.trainable_param_count():,}")
        print(f"  Total params     : {self.model.total_param_count():,}")
        print(f"  Train batches    : {len(self.train_loader)}")
        print(f"  Val batches      : {len(self.val_loader)}")
        print(f"{'='*60}\n")

        for epoch in range(start_epoch, self.epochs):
            # Train
            train_metrics = self.train_epoch(epoch)
            self.history["train_loss"].append(train_metrics["train_loss"])
            self.history["lr"].append(train_metrics["lr"])

            # Evaluate
            if (epoch + 1) % self.eval_freq == 0:
                val_metrics = self.evaluate()
                self.history["val_loss"].append(val_metrics["val_loss"])
                self.history["val_acc"].append(val_metrics["val_acc"])
                self.history["val_macro_f1"].append(val_metrics["val_macro_f1"])

                # Print epoch summary
                print(
                    f"Epoch [{epoch+1:3d}/{self.epochs}] "
                    f"| Train Loss: {train_metrics['train_loss']:.4f} "
                    f"| Val Loss: {val_metrics['val_loss']:.4f} "
                    f"| Acc: {val_metrics['val_acc']:.4f} "
                    f"| Macro F1: {val_metrics['val_macro_f1']:.4f} "
                    f"| LR: {train_metrics['lr']:.2e} "
                    f"| {train_metrics['elapsed']:.1f}s"
                )

                # Per-class F1
                per_cls = val_metrics["per_class_f1"]
                for cls, f1 in per_cls.items():
                    print(f"    {cls:<20} F1: {f1:.4f}")

                # Save best
                if val_metrics["val_macro_f1"] > self.best_val_f1:
                    self.best_val_f1 = val_metrics["val_macro_f1"]
                    self.save_checkpoint(epoch, val_metrics, is_best=True)
                    print(f"  ★ New best macro F1: {self.best_val_f1:.4f}")

                # WandB
                if self.use_wandb:
                    import wandb
                    wandb.log({**train_metrics, **{k: v for k, v in val_metrics.items()
                                                   if k != "confusion_matrix"}, "epoch": epoch})

            # Regular checkpoint
            if (epoch + 1) % 5 == 0:
                self.save_checkpoint(epoch, {}, is_best=False)

        print(f"\nTraining complete. Best Macro F1: {self.best_val_f1:.4f}")
        return self.history

    def save_checkpoint(self, epoch: int, metrics: Dict, is_best: bool = False):
        state = {
            "epoch": epoch,
            "model_state_dict": {
                k: v for k, v in self.model.state_dict().items()
                if any(p in k for p in ["prompt_learner", "tip_adapter", "logit_scale"])
            },
            "optimizer_state_dict": self.optimizer.state_dict(),
            "metrics": metrics,
            "best_val_f1": self.best_val_f1,
            "class_names": self.class_names,
        }
        name = "best_model.pth" if is_best else f"checkpoint_epoch{epoch+1}.pth"
        torch.save(state, self.save_dir / name)

    def load_checkpoint(self, path: str) -> int:
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"], strict=False)
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.best_val_f1 = ckpt.get("best_val_f1", 0.0)
        epoch = ckpt.get("epoch", 0)
        print(f"Resumed from checkpoint: {path} (epoch {epoch+1})")
        return epoch + 1

    def test(self, test_loader: DataLoader) -> Dict:
        """Run final evaluation on test set."""
        self.model.eval()
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for images, labels in tqdm(test_loader, desc="Testing"):
                images = images.to(self.device)
                logits, _ = self.model(images)
                preds = logits.argmax(dim=-1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(labels.numpy())

        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)

        print("\n" + "=" * 60)
        print("TEST RESULTS")
        print("=" * 60)
        print(classification_report(
            all_labels, all_preds,
            target_names=self.class_names,
            zero_division=0,
        ))

        macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
        accuracy = accuracy_score(all_labels, all_preds)

        return {
            "test_macro_f1": macro_f1,
            "test_accuracy": accuracy,
            "predictions": all_preds,
            "labels": all_labels,
            "confusion_matrix": confusion_matrix(all_labels, all_preds),
        }

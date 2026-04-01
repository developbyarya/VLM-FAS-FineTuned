"""
scripts/zero_shot_eval.py
==========================
Evaluates CLIP zero-shot performance with multi-template prompt ensemble.
Useful for assessing prompt quality BEFORE any fine-tuning.

Usage:
  python scripts/zero_shot_eval.py \
      --config configs/config.yaml \
      --data_dir data/val
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from sklearn.metrics import classification_report, f1_score

import clip
from data.dataset import build_test_loader
from prompts.fas_prompts import FASPromptBuilder
from utils.utils import load_config, get_device


def build_zero_shot_text_features(
    model,
    class_names,
    prompts_per_class,
    device,
):
    """
    Build per-class text features by averaging over multiple templates.
    prompts_per_class: {class_name: [prompt_str, ...]}
    """
    all_class_features = []

    with torch.no_grad():
        for cls in class_names:
            prompts = prompts_per_class[cls]
            tokens = clip.tokenize(prompts).to(device)
            text_feats = model.encode_text(tokens)  # [N_prompts, dim]
            text_feats = F.normalize(text_feats, dim=-1)
            # Average over templates
            avg_feat = text_feats.mean(dim=0)
            avg_feat = F.normalize(avg_feat, dim=-1)
            all_class_features.append(avg_feat)

    return torch.stack(all_class_features, dim=0)  # [n_cls, dim]


def evaluate_zero_shot(
    clip_model,
    text_features,
    data_loader,
    class_names,
    device,
):
    all_preds = []
    all_labels = []

    clip_model.eval()
    with torch.no_grad():
        for images, labels in tqdm(data_loader, desc="Zero-shot eval"):
            images = images.to(device)
            image_features = clip_model.encode_image(images)
            image_features = F.normalize(image_features, dim=-1)

            logits = image_features @ text_features.T  # [B, n_cls]
            preds = logits.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)

    print("\n" + "=" * 60)
    print("ZERO-SHOT EVALUATION RESULTS")
    print("=" * 60)
    print(classification_report(all_labels, all_preds, target_names=class_names, zero_division=0))
    print(f"Macro F1: {macro_f1:.4f}")

    return macro_f1


def main():
    parser = argparse.ArgumentParser("FAS Zero-Shot Eval")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--data_dir", type=str, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device()
    class_names = cfg["classes"]["names"]

    # Load vanilla CLIP
    clip_model, preprocess = clip.load(cfg["model"]["backbone"], device=device)
    clip_model.eval()

    # Build prompts
    builder = FASPromptBuilder(class_names=class_names)
    builder.summary()
    prompts_per_class = builder.build_all_prompts()

    # Build text features (ensemble average)
    print("\nBuilding zero-shot text features...")
    text_features = build_zero_shot_text_features(
        clip_model, class_names, prompts_per_class, device
    )

    # Dataloader (use CLIP's own preprocess)
    from data.dataset import FASDataset
    from torch.utils.data import DataLoader
    dataset = FASDataset(
        root=args.data_dir,
        class_names=class_names,
        transform=preprocess,
    )
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4)

    evaluate_zero_shot(clip_model, text_features, loader, class_names, device)


if __name__ == "__main__":
    main()

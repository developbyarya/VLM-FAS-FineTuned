"""
infer.py
========
Inference script: single image, folder, or batch CSV.

Usage:
  # Single image
  python infer.py --checkpoint checkpoints/best_model.pth \
                  --image path/to/face.jpg

  # Folder of images
  python infer.py --checkpoint checkpoints/best_model.pth \
                  --image_dir path/to/images/ \
                  --output results.csv

  # Zero-shot (no checkpoint, just CLIP + prompts)
  python infer.py --zero_shot --image path/to/face.jpg
"""

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

from utils.utils import load_config, get_device
from models.fas_vlm import FASVLMModel
from data.dataset import build_transforms

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class FASInference:
    """
    High-level inference API for FAS-VLM.
    Supports:
      - Single image prediction
      - Batch prediction
      - Zero-shot (no fine-tuning, uses prompt templates only)
      - Confidence scores and top-k
    """

    def __init__(
        self,
        config_path: str = "configs/config.yaml",
        checkpoint_path: Optional[str] = None,
        device: Optional[str] = None,
    ):
        self.cfg = load_config(config_path)
        self.device = device or get_device()
        self.class_names = self.cfg["classes"]["names"]
        self.n_classes = len(self.class_names)

        # Build model
        self.model = self._build_model()

        # Load checkpoint
        if checkpoint_path and Path(checkpoint_path).exists():
            self._load_checkpoint(checkpoint_path)
            print(f"Loaded checkpoint: {checkpoint_path}")
        else:
            print("No checkpoint loaded. Running in zero-shot mode.")

        self.model.eval()

        # Build transform (val mode)
        self.transform = build_transforms(
            "val",
            image_size=self.cfg["model"]["image_size"],
            augmentation_cfg=self.cfg["augmentation"],
        )

    def _build_model(self) -> FASVLMModel:
        prompt_cfg = self.cfg["prompt"]
        tip_cfg = self.cfg["tip_adapter"]
        return FASVLMModel(
            class_names=self.class_names,
            clip_model_name=self.cfg["model"]["backbone"],
            n_ctx=prompt_cfg["n_ctx"],
            ctx_init=prompt_cfg["ctx_init"],
            class_token_position=prompt_cfg["class_token_position"],
            csc=prompt_cfg["csc"],
            use_meta_net=prompt_cfg["use_meta_net"],
            meta_net_hidden_dim=prompt_cfg["meta_net_hidden_dim"],
            tip_alpha=tip_cfg["alpha"],
            tip_beta=tip_cfg["beta"],
            tip_use_mlp=tip_cfg["use_mlp"],
            adapter_hidden_dim=tip_cfg["adapter_hidden_dim"],
            device=self.device,
        )

    def _load_checkpoint(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"], strict=False)

    def preprocess(self, image_path: str) -> torch.Tensor:
        img = Image.open(image_path).convert("RGB")
        tensor = self.transform(img).unsqueeze(0).to(self.device)
        return tensor

    @torch.no_grad()
    def predict_single(
        self,
        image_path: str,
        top_k: int = 3,
    ) -> Dict:
        """Predict class for a single image."""
        tensor = self.preprocess(image_path)
        logits, clip_logits = self.model(tensor)
        probs = F.softmax(logits, dim=-1)[0]

        top_probs, top_indices = probs.topk(min(top_k, self.n_classes))

        return {
            "image": str(image_path),
            "predicted_class": self.class_names[probs.argmax().item()],
            "predicted_idx": probs.argmax().item(),
            "confidence": probs.max().item(),
            "top_k": [
                {"class": self.class_names[idx.item()], "prob": prob.item()}
                for idx, prob in zip(top_indices, top_probs)
            ],
            "all_probs": {
                cls: probs[i].item() for i, cls in enumerate(self.class_names)
            },
            "is_real": self.class_names[probs.argmax().item()] == "realperson",
        }

    @torch.no_grad()
    def predict_batch(
        self,
        image_paths: List[str],
        batch_size: int = 32,
    ) -> List[Dict]:
        """Predict classes for a list of images."""
        results = []
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i : i + batch_size]
            tensors = []
            valid_paths = []
            for p in batch_paths:
                try:
                    tensors.append(self.preprocess(p))
                    valid_paths.append(p)
                except Exception as e:
                    print(f"Error loading {p}: {e}")

            if not tensors:
                continue

            batch = torch.cat(tensors, dim=0)
            logits, _ = self.model(batch)
            probs = F.softmax(logits, dim=-1)

            for j, path in enumerate(valid_paths):
                p = probs[j]
                results.append({
                    "image": str(path),
                    "predicted_class": self.class_names[p.argmax().item()],
                    "confidence": p.max().item(),
                    "is_real": self.class_names[p.argmax().item()] == "realperson",
                })

        return results

    def predict_folder(
        self,
        folder_path: str,
        output_csv: Optional[str] = None,
        batch_size: int = 32,
    ) -> List[Dict]:
        """Predict all images in a folder."""
        folder = Path(folder_path)
        image_paths = [
            str(p) for p in sorted(folder.rglob("*"))
            if p.suffix.lower() in VALID_EXTENSIONS
        ]
        print(f"Found {len(image_paths)} images in {folder_path}")

        results = []
        for i in tqdm(range(0, len(image_paths), batch_size), desc="Predicting"):
            batch_paths = image_paths[i : i + batch_size]
            batch_results = self.predict_batch(batch_paths, batch_size=batch_size)
            results.extend(batch_results)

        if output_csv:
            self._save_csv(results, output_csv)
            print(f"Results saved to {output_csv}")

        return results

    def _save_csv(self, results: List[Dict], path: str):
        with open(path, "w", newline="") as f:
            fieldnames = ["image", "predicted_class", "confidence", "is_real"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in results:
                writer.writerow({k: r[k] for k in fieldnames})


def main():
    parser = argparse.ArgumentParser("FAS-VLM Inference")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--image", type=str, default=None)
    parser.add_argument("--image_dir", type=str, default=None)
    parser.add_argument("--output", type=str, default="predictions.csv")
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--zero_shot", action="store_true")
    args = parser.parse_args()

    inferencer = FASInference(
        config_path=args.config,
        checkpoint_path=None if args.zero_shot else args.checkpoint,
    )

    if args.image:
        result = inferencer.predict_single(args.image, top_k=args.top_k)
        print(f"\nImage: {result['image']}")
        print(f"Prediction: {result['predicted_class']} (conf: {result['confidence']:.4f})")
        print(f"Is Real: {result['is_real']}")
        print("\nTop predictions:")
        for r in result["top_k"]:
            print(f"  {r['class']:<20} {r['prob']:.4f}")

    elif args.image_dir:
        results = inferencer.predict_folder(
            args.image_dir, output_csv=args.output
        )
        real_count = sum(1 for r in results if r["is_real"])
        print(f"\nSummary: {real_count}/{len(results)} classified as real person")

    else:
        print("Provide --image or --image_dir")


if __name__ == "__main__":
    main()

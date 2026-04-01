"""
models/cache_builder.py
========================
Builds and saves the Tip-Adapter few-shot feature cache.

The cache consists of:
  - cache_keys   [N, visual_dim]  : L2-normalized CLIP image features
  - cache_values [N, n_classes]   : one-hot class labels

N = n_classes * cache_shots (few-shot) OR all training samples (full-cache)
"""

import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm


class CacheBuilder:
    """
    Extracts CLIP image features from training data and builds the
    Tip-Adapter cache. Supports optional disk caching to avoid
    re-extracting features on every run.
    """

    def __init__(
        self,
        model,          # FASVLMModel instance
        class_names: List[str],
        cache_dir: str = "cache",
        device: str = "cuda",
    ):
        self.model = model
        self.class_names = class_names
        self.n_classes = len(class_names)
        self.cache_dir = Path(cache_dir)
        self.device = device
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @torch.no_grad()
    def extract_features(
        self,
        dataloader: DataLoader,
        desc: str = "Extracting features",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extracts all image features and labels.
        Returns:
          features [N, visual_dim]
          labels   [N]
        """
        self.model.eval()
        all_features = []
        all_labels = []

        for images, labels in tqdm(dataloader, desc=desc):
            images = images.to(self.device)
            features = self.model.encode_image(images)
            all_features.append(features.cpu())
            all_labels.append(labels)

        features = torch.cat(all_features, dim=0)
        labels = torch.cat(all_labels, dim=0)
        return features, labels

    def build_few_shot_cache(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        shots: int = 16,
        seed: int = 42,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Samples `shots` examples per class to build the few-shot cache.
        Returns cache_keys [N*shots, dim], cache_values [N*shots, n_cls].
        """
        random.seed(seed)
        torch.manual_seed(seed)

        cache_keys_list = []
        cache_values_list = []

        for cls_idx in range(self.n_classes):
            cls_mask = labels == cls_idx
            cls_features = features[cls_mask]

            if len(cls_features) == 0:
                print(f"WARNING: No samples for class '{self.class_names[cls_idx]}'")
                continue

            # Sample min(shots, available) examples
            n = min(shots, len(cls_features))
            indices = torch.randperm(len(cls_features))[:n]
            sampled = cls_features[indices]

            # Average if multiple shots (prototypical)
            # For Tip-Adapter keep them separate, not averaged
            cache_keys_list.append(sampled)

            # One-hot label vector
            label_vec = torch.zeros(n, self.n_classes)
            label_vec[:, cls_idx] = 1.0
            cache_values_list.append(label_vec)

        cache_keys = F.normalize(torch.cat(cache_keys_list, dim=0), dim=-1)
        cache_values = torch.cat(cache_values_list, dim=0)
        return cache_keys, cache_values

    def build_full_cache(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Uses ALL training features as cache (max performance, more memory).
        """
        cache_keys = F.normalize(features, dim=-1)
        cache_values = F.one_hot(labels, num_classes=self.n_classes).float()
        return cache_keys, cache_values

    def save_cache(
        self,
        cache_keys: torch.Tensor,
        cache_values: torch.Tensor,
        tag: str = "train",
    ):
        torch.save(cache_keys, self.cache_dir / f"{tag}_cache_keys.pt")
        torch.save(cache_values, self.cache_dir / f"{tag}_cache_values.pt")
        print(f"Cache saved to {self.cache_dir} (keys: {cache_keys.shape}, values: {cache_values.shape})")

    def load_cache(
        self, tag: str = "train"
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        keys_path = self.cache_dir / f"{tag}_cache_keys.pt"
        values_path = self.cache_dir / f"{tag}_cache_values.pt"
        if keys_path.exists() and values_path.exists():
            cache_keys = torch.load(keys_path)
            cache_values = torch.load(values_path)
            print(f"Cache loaded from {self.cache_dir}")
            return cache_keys, cache_values
        return None

    def build_and_set_cache(
        self,
        train_loader: DataLoader,
        shots: int = 16,
        use_full_cache: bool = False,
        force_rebuild: bool = False,
        trainable_cache: bool = True,
        tag: str = "train",
    ):
        """
        High-level: extract features → build cache → set on model.
        Loads from disk if available and force_rebuild=False.
        """
        # Try loading from disk
        if not force_rebuild:
            cached = self.load_cache(tag)
            if cached is not None:
                cache_keys, cache_values = cached
                self.model.tip_adapter.set_cache(
                    cache_keys.to(self.device),
                    cache_values.to(self.device),
                    trainable=trainable_cache,
                )
                return

        # Extract features
        features, labels = self.extract_features(train_loader, desc=f"Building {tag} cache")

        # Build cache
        if use_full_cache:
            cache_keys, cache_values = self.build_full_cache(features, labels)
        else:
            cache_keys, cache_values = self.build_few_shot_cache(features, labels, shots=shots)

        # Save to disk
        self.save_cache(cache_keys, cache_values, tag=tag)

        # Set on model
        self.model.tip_adapter.set_cache(
            cache_keys.to(self.device),
            cache_values.to(self.device),
            trainable=trainable_cache,
        )

        print(f"Cache built: {cache_keys.shape[0]} entries × {cache_keys.shape[1]} dim")

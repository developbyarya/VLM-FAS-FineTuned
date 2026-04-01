"""
data/dataset.py
===============
Dataset and DataLoader for FAS 6-class classification.
Supports:
  - Folder-based dataset (ImageFolder-compatible)
  - FAS-specific augmentations (JPEG compression, noise, etc.)
  - Feature caching for Tip-Adapter
  - Auto val-split from train if no val dir provided
"""

import io
import os
import random
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler, random_split
from torchvision import datasets, transforms
from torchvision.transforms import functional as TF


# ============================================================
#  FAS-SPECIFIC TRANSFORMS
# ============================================================

class JPEGCompression:
    """Simulate JPEG compression artifact (common in printed/screen attacks)."""
    def __init__(self, quality_range: Tuple[int, int] = (60, 95)):
        self.quality_range = quality_range

    def __call__(self, img: Image.Image) -> Image.Image:
        quality = random.randint(*self.quality_range)
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        return Image.open(buffer).copy()

    def __repr__(self):
        return f"JPEGCompression(quality_range={self.quality_range})"


class AddGaussianNoise:
    """Add Gaussian noise to tensor image (after ToTensor)."""
    def __init__(self, std: float = 0.02):
        self.std = std

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor + torch.randn_like(tensor) * self.std

    def __repr__(self):
        return f"AddGaussianNoise(std={self.std})"


class RandomMoirePattern:
    """Simulate moiré pattern artifact from screen/print spoofing."""
    def __init__(self, prob: float = 0.2, intensity: float = 0.03):
        self.prob = prob
        self.intensity = intensity

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if random.random() > self.prob:
            return tensor
        _, H, W = tensor.shape
        x = torch.linspace(0, 1, W)
        y = torch.linspace(0, 1, H)
        freq = random.uniform(5, 20)
        angle = random.uniform(0, math.pi)
        moire = self.intensity * torch.sin(
            2 * math.pi * freq * (x.unsqueeze(0) * math.cos(angle) +
                                   y.unsqueeze(1) * math.sin(angle))
        )
        return (tensor + moire.unsqueeze(0)).clamp(0, 1)

    def __repr__(self):
        return f"RandomMoirePattern(prob={self.prob})"


import math  # needed for RandomMoirePattern

# ============================================================
#  TRANSFORM BUILDER
# ============================================================

IMAGENET_MEAN = [0.48145466, 0.4578275, 0.40821073]  # CLIP mean
IMAGENET_STD = [0.26862954, 0.26130258, 0.27577711]   # CLIP std


def build_transforms(
    split: str,
    image_size: int = 224,
    augmentation_cfg: Optional[Dict] = None,
) -> transforms.Compose:
    """
    Build train/val transforms.
    split: "train" | "val" | "test"
    """
    cfg = augmentation_cfg or {}
    normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    if split == "train":
        train_cfg = cfg.get("train", {})
        transform_list = []

        # PIL-level transforms
        if train_cfg.get("jpeg_compression", True):
            quality = train_cfg.get("jpeg_quality", [60, 95])
            transform_list.append(JPEGCompression(quality_range=tuple(quality)))

        if train_cfg.get("random_resized_crop", True):
            scale = train_cfg.get("crop_scale", [0.8, 1.0])
            transform_list.append(
                transforms.RandomResizedCrop(image_size, scale=tuple(scale))
            )
        else:
            transform_list.extend([
                transforms.Resize(int(image_size * 1.15)),
                transforms.CenterCrop(image_size),
            ])

        if train_cfg.get("horizontal_flip", True):
            transform_list.append(transforms.RandomHorizontalFlip())

        if train_cfg.get("color_jitter", True):
            jitter_params = train_cfg.get(
                "color_jitter_params",
                {"brightness": 0.4, "contrast": 0.4, "saturation": 0.4, "hue": 0.1}
            )
            transform_list.append(transforms.ColorJitter(**jitter_params))

        if train_cfg.get("random_grayscale", False):
            transform_list.append(
                transforms.RandomGrayscale(p=train_cfg.get("grayscale_prob", 0.1))
            )

        if train_cfg.get("gaussian_blur", False):
            transform_list.append(
                transforms.RandomApply(
                    [transforms.GaussianBlur(kernel_size=5)],
                    p=train_cfg.get("blur_prob", 0.1)
                )
            )

        # To tensor
        transform_list.append(transforms.ToTensor())

        # Tensor-level transforms
        if train_cfg.get("random_noise", True):
            std = train_cfg.get("noise_std", 0.02)
            transform_list.append(AddGaussianNoise(std=std))

        # Normalize
        if train_cfg.get("normalize", True):
            transform_list.append(normalize)

        return transforms.Compose(transform_list)

    else:  # val / test
        val_cfg = cfg.get("val", {})
        resize = val_cfg.get("resize", int(image_size * 1.15))
        center_crop = val_cfg.get("center_crop", image_size)
        return transforms.Compose([
            transforms.Resize(resize),
            transforms.CenterCrop(center_crop),
            transforms.ToTensor(),
            normalize,
        ])


# ============================================================
#  DATASET
# ============================================================

class FASDataset(Dataset):
    """
    Face Anti-Spoofing dataset loaded from folder structure:
      root/
        realperson/   img1.jpg, img2.jpg, ...
        fake_printed/ ...
        fake_mask/    ...
        fake_screen/  ...
        fake_mannequin/ ...
        fake_unknown/ ...

    Compatible with torchvision ImageFolder but adds:
      - Custom label map
      - Sample weights for WeightedRandomSampler
    """

    VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

    def __init__(
        self,
        root: Union[str, Path],
        class_names: List[str],
        transform: Optional[Callable] = None,
        label_map: Optional[Dict[str, int]] = None,
    ):
        self.root = Path(root)
        self.class_names = class_names
        self.transform = transform

        # Build label map
        if label_map is not None:
            self.label_map = label_map
        else:
            self.label_map = {name: idx for idx, name in enumerate(class_names)}

        # Gather samples
        self.samples: List[Tuple[Path, int]] = []
        self._load_samples()

        # Class counts for weighted sampling
        self.class_counts = self._count_classes()

    def _load_samples(self):
        for class_name in self.class_names:
            class_dir = self.root / class_name
            if not class_dir.exists():
                continue
            label = self.label_map[class_name]
            for filepath in sorted(class_dir.iterdir()):
                if filepath.suffix.lower() in self.VALID_EXTENSIONS:
                    self.samples.append((filepath, label))

        if len(self.samples) == 0:
            raise RuntimeError(
                f"No images found in {self.root}. "
                f"Expected subfolders: {self.class_names}"
            )

    def _count_classes(self) -> Dict[int, int]:
        counts: Dict[int, int] = {i: 0 for i in range(len(self.class_names))}
        for _, label in self.samples:
            counts[label] += 1
        return counts

    def get_sample_weights(self) -> List[float]:
        """Returns per-sample weights for WeightedRandomSampler."""
        total = len(self.samples)
        weights = []
        for _, label in self.samples:
            count = self.class_counts[label]
            weights.append(total / (len(self.class_names) * count))
        return weights

    def get_class_weights_tensor(self, device: str = "cpu") -> torch.Tensor:
        """Returns per-class loss weights (inverse frequency)."""
        total = sum(self.class_counts.values())
        weights = torch.zeros(len(self.class_names))
        for idx, count in self.class_counts.items():
            weights[idx] = total / (len(self.class_names) * max(count, 1))
        return weights.to(device)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        filepath, label = self.samples[idx]
        img = Image.open(filepath).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


# ============================================================
#  DATALOADER FACTORY
# ============================================================

def build_dataloaders(
    train_dir: str,
    class_names: List[str],
    image_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 4,
    pin_memory: bool = True,
    val_dir: Optional[str] = None,
    val_split: float = 0.15,
    augmentation_cfg: Optional[Dict] = None,
    use_weighted_sampler: bool = True,
    label_map: Optional[Dict[str, int]] = None,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader]:
    """
    Returns (train_loader, val_loader).
    If val_dir is None, splits train_dir by val_split ratio.
    """
    train_transform = build_transforms("train", image_size, augmentation_cfg)
    val_transform = build_transforms("val", image_size, augmentation_cfg)

    if val_dir and Path(val_dir).exists():
        train_dataset = FASDataset(train_dir, class_names, train_transform, label_map)
        val_dataset = FASDataset(val_dir, class_names, val_transform, label_map)
    else:
        # Build full dataset with val transform temporarily, split, then re-apply
        full_dataset = FASDataset(train_dir, class_names, transform=None, label_map=label_map)
        total = len(full_dataset)
        val_size = int(total * val_split)
        train_size = total - val_size

        generator = torch.Generator().manual_seed(seed)
        train_subset, val_subset = random_split(
            full_dataset, [train_size, val_size], generator=generator
        )
        # Wrap with transforms
        train_dataset = _TransformSubset(train_subset, train_transform)
        val_dataset = _TransformSubset(val_subset, val_transform)

    # Weighted sampler for class imbalance
    sampler = None
    shuffle = True
    if use_weighted_sampler and isinstance(train_dataset, FASDataset):
        weights = train_dataset.get_sample_weights()
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
        shuffle = False

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, val_loader


def build_test_loader(
    test_dir: str,
    class_names: List[str],
    image_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 4,
    augmentation_cfg: Optional[Dict] = None,
    label_map: Optional[Dict[str, int]] = None,
) -> DataLoader:
    test_transform = build_transforms("val", image_size, augmentation_cfg)
    test_dataset = FASDataset(test_dir, class_names, test_transform, label_map)
    return DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )


class _TransformSubset(Dataset):
    """Wraps a Subset and applies a transform."""
    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        img, label = self.subset[idx]
        if isinstance(img, Image.Image) and self.transform:
            img = self.transform(img)
        return img, label

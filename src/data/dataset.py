"""
PyTorch Dataset and DataLoader factory for KYC document classification.

Loads images from a class-folder layout:
    data/processed/{split}/{class_name}/*.jpg

Supports configurable augmentation levels via transforms.py.
"""

from pathlib import Path
from typing import Optional

import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.data.transforms import get_train_transform, get_val_transform
from src.utils.logger import logger

CLASS_NAMES = ["emirates_id", "passport", "driver_license"]


class KYCDocumentDataset(Dataset):
    """
    Dataset that loads images from a class-folder layout:
        root_dir/{split}/emirates_id/*.jpg
        root_dir/{split}/passport/*.jpg
        root_dir/{split}/driver_license/*.jpg
    """

    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        transform: Optional[T.Compose] = None,
        augmentation: str = "intermediate_gentle",
        image_size: int = 224,
    ):
        self.root = Path(root_dir) / split
        self.split = split
        self.class_to_idx = {name: i for i, name in enumerate(CLASS_NAMES)}
        self.samples: list[tuple[str, int]] = []

        # Assign transform
        if transform is not None:
            self.transform = transform
        elif split == "train":
            self.transform = get_train_transform(image_size, augmentation)
        else:
            self.transform = get_val_transform(image_size)

        if not self.root.exists():
            logger.warning(f"Dataset directory not found: {self.root}")
            return

        for class_name, idx in self.class_to_idx.items():
            class_dir = self.root / class_name
            if class_dir.exists():
                for img_path in sorted(class_dir.glob("*")):
                    if img_path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"):
                        self.samples.append((str(img_path), idx))

        logger.info(f"Loaded {len(self.samples)} samples from {self.root} ({split})")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224), (0, 0, 0))
            logger.warning(f"Failed to load image: {path}")
        if self.transform:
            img = self.transform(img)
        return img, label

    def get_class_distribution(self) -> dict[str, int]:
        """Return count per class."""
        dist = {name: 0 for name in CLASS_NAMES}
        for _, idx in self.samples:
            dist[CLASS_NAMES[idx]] += 1
        return dist


def create_data_loaders(
    data_dir: str,
    batch_size: int = 32,
    num_workers: int = 0,
    image_size: int = 224,
    augmentation: str = "intermediate_gentle",
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, val, test DataLoaders.

    Args:
        data_dir: Root directory containing train/val/test subdirectories.
        batch_size: Batch size for all loaders.
        num_workers: Number of data loading workers.
        image_size: Target image size.
        augmentation: Augmentation level for training (from transforms.py).

    Returns:
        Tuple of (train_loader, val_loader, test_loader).
    """
    train_ds = KYCDocumentDataset(
        data_dir, split="train", augmentation=augmentation, image_size=image_size,
    )
    val_ds = KYCDocumentDataset(
        data_dir, split="val", image_size=image_size,
    )
    test_ds = KYCDocumentDataset(
        data_dir, split="test", image_size=image_size,
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
    )

    return train_loader, val_loader, test_loader

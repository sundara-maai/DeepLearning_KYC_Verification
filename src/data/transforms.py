"""
Image transforms for training and inference.

Provides multiple augmentation strategies aligned with the standard practices
(04_cv_dl_with_limited_data). Document-safe augmentations avoid operations
that would destroy text readability (e.g. horizontal/vertical flips).

Augmentation levels (from empirical studies):
  - none:                 Resize + Normalize only (baseline)
  - basic:                + small rotation
  - intermediate:         + crop + colour jitter
  - intermediate_gentle:  Same but gentler parameters (best for tiny datasets)
  - advanced:             + blur + perspective + erasing
  - advanced_gentle:      Same but gentler parameters

Reference: 04_tl_aug_finetune_aed_denomination.ipynb
"""

import numpy as np
import torchvision.transforms as T
from PIL import Image

# ImageNet normalisation constants (required for pretrained ResNet)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Available augmentation strategy names
AUGMENTATION_LEVELS = [
    "none",
    "basic",
    "intermediate",
    "intermediate_gentle",
    "advanced",
    "advanced_gentle",
]


def get_augmentation_strategy(level: str, image_size: int = 224) -> T.Compose:
    """
    Return a training transform pipeline for the given augmentation level.

    Document-safe: NO horizontal or vertical flips (text would be mirrored/inverted).

    Args:
        level: One of AUGMENTATION_LEVELS.
        image_size: Target image size (default 224 for ResNet).

    Returns:
        torchvision.transforms.Compose pipeline.
    """
    base = [
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]

    if level == "none":
        return T.Compose(base)

    elif level == "basic":
        return T.Compose([
            T.RandomRotation(degrees=10),
            *base,
        ])

    elif level == "intermediate":
        return T.Compose([
            T.RandomRotation(degrees=15),
            T.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    elif level == "intermediate_gentle":
        return T.Compose([
            T.RandomRotation(degrees=8),
            T.RandomResizedCrop(image_size, scale=(0.9, 1.0)),
            T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    elif level == "advanced":
        return T.Compose([
            T.RandomRotation(degrees=15),
            T.RandomResizedCrop(image_size, scale=(0.75, 1.0)),
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
            T.RandomPerspective(distortion_scale=0.2, p=0.3),
            T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),
            T.RandomAdjustSharpness(sharpness_factor=2, p=0.3),
            T.ToTensor(),
            T.RandomErasing(p=0.15, scale=(0.02, 0.1)),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    elif level == "advanced_gentle":
        return T.Compose([
            T.RandomRotation(degrees=10),
            T.RandomResizedCrop(image_size, scale=(0.85, 1.0)),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            T.RandomPerspective(distortion_scale=0.1, p=0.2),
            T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
            T.ToTensor(),
            T.RandomErasing(p=0.1, scale=(0.02, 0.06)),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    else:
        raise ValueError(
            f"Unknown augmentation level: '{level}'. "
            f"Choose from: {AUGMENTATION_LEVELS}"
        )


def get_train_transform(image_size: int = 224, augmentation: str = "intermediate_gentle") -> T.Compose:
    """
    Default training transform.

    Uses 'intermediate_gentle' by default — empirical testing shows this
    outperforms aggressive augmentation on small datasets.
    """
    return get_augmentation_strategy(augmentation, image_size)


def get_val_transform(image_size: int = 224) -> T.Compose:
    """Validation/test transforms — no augmentation, just resize + normalize."""
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def load_image(path: str) -> Image.Image:
    """Load an image from disk as PIL RGB."""
    return Image.open(path).convert("RGB")


def pil_to_numpy(img: Image.Image) -> np.ndarray:
    """Convert PIL image to RGB numpy array."""
    return np.array(img)


def numpy_to_pil(arr: np.ndarray) -> Image.Image:
    """Convert RGB numpy array to PIL image."""
    return Image.fromarray(arr)

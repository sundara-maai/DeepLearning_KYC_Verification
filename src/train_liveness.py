"""
Training script for Anti-Spoofing Liveness CNN.

NOTE: This module is EXPERIMENTAL and provided for documentation/demonstration
purposes. The trained CNN is NOT integrated in the main KYC pipeline (which uses
Optical Flow instead). To actually train this model, you need a real face
anti-spoofing dataset such as:

  - NUAA Imposter Database (12,614 images, print attacks only)
    Official download is dead. Try Kaggle mirror:
    kaggle datasets download -d olgabelitskaya/nuaaaa

  - CelebA-Spoof (625K images, multiple attack types)
    https://github.com/ZhangYuanhan-AI/CelebA-Spoof

  - CASIA-FASD (requires academic registration)
    http://www.cbsr.ia.ac.cn/english/FASDB.asp

Follows the same 3-step comparison pattern as the document classifier:

  Step 1: Train from scratch (lightweight CNN) -> poor results
  Step 2: Transfer learning (frozen ResNet-18) -> overfits
  Step 3: Fine-tuning + augmentation -> best anti-spoofing accuracy

Data preparation:
  The script expects data in:
    data/liveness/train/live/
    data/liveness/train/spoof/
    data/liveness/val/live/
    data/liveness/val/spoof/
    data/liveness/test/live/
    data/liveness/test/spoof/

Usage:
    python -m src.train_liveness                # Run 3-step comparison
    python -m src.train_liveness --step 3       # Run only fine-tuning step
    python -m src.train_liveness --prepare      # Prepare data (requires raw dataset)
"""

import json
import shutil
import time

import matplotlib
import torch
import torch.nn as nn
import torchvision.transforms as T
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision.datasets import ImageFolder

matplotlib.use("Agg")
from pathlib import Path

import matplotlib.pyplot as plt

from src.config import get_settings
from src.models.liveness import AntiSpoofingCNN
from src.utils.helpers import count_parameters, ensure_dir, get_device, set_seed
from src.utils.logger import logger

# ---------------------------------------------------------------------------
# Data Preparation
# ---------------------------------------------------------------------------

def get_liveness_transforms(augmentation: str = "none", image_size: int = 224):
    """
    Get transforms for liveness training.

    Augmentations are face-appropriate:
      - Horizontal flip (faces are symmetric)
      - Color jitter (lighting variation)
      - Random rotation (slight head tilt)
      - NO vertical flip (faces don't appear upside down)
    """
    normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    if augmentation == "none":
        return T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            normalize,
        ])
    elif augmentation == "gentle":
        return T.Compose([
            T.Resize((image_size + 20, image_size + 20)),
            T.RandomCrop(image_size),
            T.RandomHorizontalFlip(p=0.5),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            T.ToTensor(),
            normalize,
        ])
    else:  # "full" augmentation for fine-tuning
        return T.Compose([
            T.Resize((image_size + 32, image_size + 32)),
            T.RandomCrop(image_size),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(10),
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
            T.RandomGrayscale(p=0.1),
            T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
            T.ToTensor(),
            normalize,
        ])


def prepare_nuaa_data(data_dir: str = "data/liveness") -> None:
    """
    Prepare liveness data from a raw anti-spoofing dataset.

    Expects raw data in data/liveness/raw/ with subdirectories for each class.
    Supported directory names:
      - live/real/genuine/client/ClientFace  (for live faces)
      - spoof/fake/imposter/attack/ImposterFace  (for spoof faces)

    The function splits the data into train/val/test with a 70/15/15 ratio.

    If no raw data is found, prints instructions for obtaining a real dataset.
    No synthetic data is generated — synthetic smiley faces are not useful
    for training a real anti-spoofing model.
    """
    base_dir = Path(data_dir)
    raw_dir = base_dir / "raw"

    # Check if raw dataset exists
    if raw_dir.exists() and any(raw_dir.iterdir()):
        logger.info("Found raw liveness data. Splitting into train/val/test...")
        _split_raw_data(raw_dir, base_dir)
        return

    # No raw data — print instructions
    logger.warning("=" * 70)
    logger.warning("NO LIVENESS TRAINING DATA FOUND")
    logger.warning("=" * 70)
    logger.warning("")
    logger.warning("The anti-spoofing CNN requires a real face anti-spoofing dataset.")
    logger.warning("Synthetic data (smiley faces, etc.) is NOT useful for training.")
    logger.warning("")
    logger.warning("Option 1: NUAA Imposter Database (recommended for this project)")
    logger.warning("  kaggle datasets download -d olgabelitskaya/nuaaaa")
    logger.warning("  Then extract into: data/liveness/raw/live/ and data/liveness/raw/spoof/")
    logger.warning("")
    logger.warning("Option 2: CelebA-Spoof (625K images, 50GB)")
    logger.warning("  https://github.com/ZhangYuanhan-AI/CelebA-Spoof")
    logger.warning("")
    logger.warning("Option 3: CASIA-FASD (requires academic registration)")
    logger.warning("  http://www.cbsr.ia.ac.cn/english/FASDB.asp")
    logger.warning("")
    logger.warning("After downloading, place images in:")
    logger.warning("  data/liveness/raw/live/   (real face images)")
    logger.warning("  data/liveness/raw/spoof/  (printed/screen attack images)")
    logger.warning("Then re-run: python -m src.train_liveness --prepare")
    logger.warning("")
    logger.warning("NOTE: The main KYC pipeline uses Optical Flow for liveness detection,")
    logger.warning("which does NOT require any training data. The trained CNN is optional")
    logger.warning("and provided as an experimental comparison method.")
    logger.warning("=" * 70)


def _split_raw_data(raw_dir: Path, base_dir: Path) -> None:
    """Split raw liveness data into train/val/test with 70/15/15 ratio."""
    import random
    random.seed(42)

    for class_name in ["live", "spoof"]:
        class_dir = raw_dir / class_name
        if not class_dir.exists():
            # Try alternative naming (ClientFace, ImposterFace)
            alt_names = {
                "live": ["ClientFace", "real", "genuine", "client"],
                "spoof": ["ImposterFace", "fake", "imposter", "attack"],
            }
            for alt in alt_names.get(class_name, []):
                alt_dir = raw_dir / alt
                if alt_dir.exists():
                    class_dir = alt_dir
                    break

        if not class_dir.exists():
            logger.warning(f"Class directory not found: {class_dir}")
            continue

        images = sorted([
            f for f in class_dir.iterdir()
            if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        ])
        random.shuffle(images)

        n = len(images)
        train_end = int(0.7 * n)
        val_end = int(0.85 * n)

        splits = {
            "train": images[:train_end],
            "val": images[train_end:val_end],
            "test": images[val_end:],
        }

        for split_name, split_images in splits.items():
            dest_dir = base_dir / split_name / class_name
            dest_dir.mkdir(parents=True, exist_ok=True)
            for img_path in split_images:
                shutil.copy2(str(img_path), str(dest_dir / img_path.name))

        logger.info(f"  {class_name}: {n} images -> train={train_end}, val={val_end-train_end}, test={n-val_end}")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_liveness_model(
    model_mode: str = "finetune",
    augmentation: str = "full",
    num_epochs: int = 15,
    learning_rate: float = 1e-4,
    data_dir: str = "data/liveness",
) -> dict:
    """
    Train the anti-spoofing CNN.

    Args:
        model_mode: One of "scratch", "frozen", "finetune".
        augmentation: Augmentation level ("none", "gentle", "full").
        num_epochs: Number of training epochs.
        learning_rate: Learning rate.
        data_dir: Path to liveness data directory.
    """
    settings = get_settings()
    set_seed(settings.random_seed)
    device = get_device()

    # Check data exists
    train_dir = Path(data_dir) / "train"
    val_dir = Path(data_dir) / "val"
    if not train_dir.exists():
        logger.error(f"No liveness training data at {train_dir}")
        logger.error("Run: python -m src.train_liveness --prepare")
        logger.error("(Requires a real anti-spoofing dataset — see instructions above)")
        return {}

    # Create data loaders
    train_transform = get_liveness_transforms(augmentation, settings.image_size)
    val_transform = get_liveness_transforms("none", settings.image_size)

    train_dataset = ImageFolder(str(train_dir), transform=train_transform)
    val_dataset = ImageFolder(str(val_dir), transform=val_transform)

    if len(train_dataset) == 0:
        logger.error("Training dataset is empty!")
        return {}

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=0)

    logger.info(f"Liveness data: {len(train_dataset)} train, {len(val_dataset)} val")
    logger.info(f"Classes: {train_dataset.classes}")

    # Create model
    if model_mode == "scratch":
        # Simple CNN from scratch (for comparison)
        model = AntiSpoofingCNN(pretrained=False, freeze_backbone=False)
        # Re-init all weights randomly
        for m in model.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    elif model_mode == "frozen":
        model = AntiSpoofingCNN(pretrained=True, freeze_backbone=True)
    else:  # "finetune"
        model = AntiSpoofingCNN(pretrained=True, freeze_backbone=False)

    model.to(device)
    total_params, trainable_params = count_parameters(model)
    logger.info(f"Anti-Spoofing Model ({model_mode}) | Total: {total_params:,} | Trainable: {trainable_params:,}")

    # Training setup
    criterion = nn.CrossEntropyLoss()
    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_parameters, lr=learning_rate, weight_decay=1e-4)

    # CosineAnnealing for fine-tuning, StepLR for others
    if model_mode == "finetune":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=max(1, num_epochs // 3), T_mult=2, eta_min=1e-6,
        )
    else:
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    # TensorBoard
    tb_dir = ensure_dir(f"runs/liveness_{model_mode}")
    writer = SummaryWriter(log_dir=str(tb_dir))

    ckpt_dir = ensure_dir(settings.checkpoint_dir)
    best_val_acc = 0.0
    history: dict[str, list[float]] = {
        "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": [],
    }

    logger.info(f"Training liveness model: {num_epochs} epochs | mode={model_mode} | aug={augmentation}")
    start_time = time.time()

    for epoch in range(1, num_epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]

        # Train
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            train_correct += (predicted == labels).sum().item()
            train_total += labels.size(0)

        train_loss /= max(train_total, 1)
        train_acc = train_correct / max(train_total, 1)

        # Validate
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                val_correct += (predicted == labels).sum().item()
                val_total += labels.size(0)

        val_loss /= max(val_total, 1)
        val_acc = val_correct / max(val_total, 1)

        scheduler.step()

        # Log
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)

        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("Accuracy/train", train_acc, epoch)
        writer.add_scalar("Accuracy/val", val_acc, epoch)
        writer.add_scalar("LearningRate", current_lr, epoch)

        logger.info(
            f"Epoch {epoch:2d}/{num_epochs} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc*100:.1f}% | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc*100:.1f}% | "
            f"LR: {current_lr:.2e}"
        )

        # Save best
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            ckpt_name = "best_antispoof.pt" if model_mode == "finetune" else f"best_antispoof_{model_mode}.pt"
            ckpt_path = str(ckpt_dir / ckpt_name)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_mode": model_mode,
                    "epoch": epoch,
                    "val_acc": val_acc,
                },
                ckpt_path,
            )
            logger.info(f"  Saved best -> {ckpt_path} (val_acc={val_acc*100:.1f}%)")

    elapsed = time.time() - start_time
    writer.close()
    logger.info(f"Liveness training done in {elapsed:.1f}s | Best val acc: {best_val_acc*100:.1f}%")

    # Save history and plot
    out_dir = ensure_dir(settings.output_dir)
    with open(out_dir / f"liveness_history_{model_mode}.json", "w") as f:
        json.dump(history, f, indent=2)

    _plot_liveness_curves(history, model_mode, str(out_dir / f"liveness_curves_{model_mode}.png"))

    return history


def _plot_liveness_curves(history: dict, title: str, save_path: str) -> None:
    """Plot training curves for liveness model."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs, history["train_loss"], "r-", label="Train Loss", linewidth=2)
    axes[0].plot(epochs, history["val_loss"], "orange", label="Val Loss", linewidth=2)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title(f"Anti-Spoofing Loss ({title})")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], "b-", label="Train Acc", linewidth=2)
    axes[1].plot(epochs, history["val_acc"], "g-", label="Val Acc", linewidth=2)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title(f"Anti-Spoofing Accuracy ({title})")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Liveness curves saved to {save_path}")


def run_liveness_comparison() -> dict[str, dict]:
    """Run 3-step comparison for liveness training (mirrors document classifier)."""
    results = {}

    logger.info("=" * 70)
    logger.info("LIVENESS STEP 1: Training anti-spoofing CNN from scratch")
    logger.info("=" * 70)
    results["scratch"] = train_liveness_model(
        model_mode="scratch", augmentation="none", num_epochs=10,
    )

    logger.info("=" * 70)
    logger.info("LIVENESS STEP 2: Transfer learning (frozen ResNet-18)")
    logger.info("=" * 70)
    results["frozen"] = train_liveness_model(
        model_mode="frozen", augmentation="none", num_epochs=10,
    )

    logger.info("=" * 70)
    logger.info("LIVENESS STEP 3: Fine-tuning + augmentation")
    logger.info("=" * 70)
    results["finetune"] = train_liveness_model(
        model_mode="finetune", augmentation="full", num_epochs=15,
    )

    # Summary
    logger.info("=" * 70)
    logger.info("LIVENESS 3-STEP COMPARISON")
    logger.info("=" * 70)
    for mode, hist in results.items():
        if hist:
            best_val = max(hist.get("val_acc", [0]))
            logger.info(f"  {mode:12s} | Best Val Acc: {best_val*100:.1f}%")

    return results


def main():
    """Entry point for liveness training."""
    import argparse
    parser = argparse.ArgumentParser(description="Train anti-spoofing liveness model")
    parser.add_argument("--prepare", action="store_true", help="Prepare liveness dataset")
    parser.add_argument("--step", type=int, choices=[1, 2, 3], default=None,
                        help="Run only a specific step")
    parser.add_argument("--epochs", type=int, default=15, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    args = parser.parse_args()

    if args.prepare:
        prepare_nuaa_data()
        return

    if args.step is None:
        run_liveness_comparison()
    elif args.step == 1:
        train_liveness_model("scratch", "none", args.epochs, args.lr)
    elif args.step == 2:
        train_liveness_model("frozen", "none", args.epochs, args.lr)
    elif args.step == 3:
        train_liveness_model("finetune", "full", args.epochs, args.lr)


if __name__ == "__main__":
    main()

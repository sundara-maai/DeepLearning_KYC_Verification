"""
Training script for document classification — 3-step comparison.

Follows the established pattern for limited data:

  Step 1: Train from scratch (SimpleDocumentClassifier)
          → Shows that small data is not enough
  Step 2: Transfer learning without augmentation (ResNet-18, frozen backbone)
          → Shows overfitting (high train acc, lower test acc)
  Step 3: Transfer learning WITH augmentation + fine-tuning (ResNet-18, unfreeze layer3+4)
          → Best results — the correct approach

Enhancements from standard practices:
  - TensorBoard logging (Debugging DL Models)
  - CosineAnnealingWarmRestarts scheduler (DL Optimizers)
  - Training diagnostics: gradient norms, learning rate tracking

Each step saves:
  - Best checkpoint to checkpoints/best_{model_name}.pt
  - Training history to outputs/training_history_{model_name}.json
  - Training curves plot to outputs/training_curves_{model_name}.png
  - TensorBoard logs to runs/{model_name}/

Usage:
    python -m src.train                    # Run all 3 steps
    python -m src.train --step 3           # Run only Step 3
    python -m src.train --step 2 --aug none  # Step 2 with no augmentation
"""

import json
import time

import matplotlib
import torch
import torch.nn as nn

matplotlib.use("Agg")  # Non-interactive backend for saving plots
from pathlib import Path

import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter

from src.config import get_settings, validate_settings
from src.data.dataset import create_data_loaders
from src.models.classifier import MODEL_REGISTRY, create_model
from src.utils.helpers import count_parameters, ensure_dir, get_device, set_seed
from src.utils.logger import logger

# ─────────────────────────────────────────────────────────────────────────────
# TensorBoard Logging Helpers
# ─────────────────────────────────────────────────────────────────────────────

def log_training_diagnostics(
    writer: SummaryWriter,
    model: nn.Module,
    epoch: int,
    train_loss: float,
    train_acc: float,
    val_loss: float,
    val_acc: float,
    lr: float,
) -> None:
    """Log training metrics and model diagnostics to TensorBoard."""
    # Scalars
    writer.add_scalar("Loss/train", train_loss, epoch)
    writer.add_scalar("Loss/val", val_loss, epoch)
    writer.add_scalar("Accuracy/train", train_acc, epoch)
    writer.add_scalar("Accuracy/val", val_acc, epoch)
    writer.add_scalar("LearningRate", lr, epoch)
    writer.add_scalar("Generalization_Gap", train_acc - val_acc, epoch)

    # Weight and gradient statistics (from tensortattler/training_logger.py pattern)
    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is not None:
            writer.add_histogram(f"Weights/{name}", param.data, epoch)
            writer.add_histogram(f"Gradients/{name}", param.grad.data, epoch)
            # Gradient norm per layer
            grad_norm = param.grad.data.norm(2).item()
            writer.add_scalar(f"GradNorm/{name}", grad_norm, epoch)


def compute_gradient_norm(model: nn.Module) -> float:
    """Compute total gradient norm across all trainable parameters."""
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total_norm += p.grad.data.norm(2).item() ** 2
    return total_norm ** 0.5


# ─────────────────────────────────────────────────────────────────────────────
# Core Training Functions
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    writer: SummaryWriter = None,
    global_step: int = 0,
) -> tuple[float, float, int]:
    """Train for one epoch. Returns (avg_loss, accuracy, updated_global_step)."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()

        # Log batch-level gradient norm to TensorBoard
        if writer is not None and batch_idx % 10 == 0:
            grad_norm = compute_gradient_norm(model)
            writer.add_scalar("BatchGradNorm", grad_norm, global_step)
            writer.add_scalar("BatchLoss", loss.item(), global_step)

        optimizer.step()
        global_step += 1

        total_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

    avg_loss = total_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    return avg_loss, accuracy, global_step


def validate(
    model: nn.Module, loader, criterion: nn.Module, device: torch.device,
) -> tuple[float, float]:
    """Validate the model. Returns (avg_loss, accuracy)."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    return avg_loss, accuracy


# ─────────────────────────────────────────────────────────────────────────────
# Learning Rate Scheduler Factory
# ─────────────────────────────────────────────────────────────────────────────

def create_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_type: str,
    num_epochs: int,
    **kwargs,
) -> torch.optim.lr_scheduler.LRScheduler:
    """
    Create a learning rate scheduler.

    Scheduler types :
      - "step": StepLR — reduces LR by gamma every step_size epochs
      - "cosine": CosineAnnealingWarmRestarts — smooth cosine decay with warm restarts
      - "onecycle": OneCycleLR — super-convergence (1cycle policy)

    For fine-tuning (Step 3), CosineAnnealingWarmRestarts is preferred because:
      - Smooth LR decay avoids sudden drops that can destabilize fine-tuned features
      - Warm restarts allow the model to escape local minima
      - Better generalization than StepLR on small datasets (empirical studies)
    """
    if scheduler_type == "cosine":
        # T_0: restart every T_0 epochs; T_mult: multiply period after each restart
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=max(1, num_epochs // 3),  # Restart every ~1/3 of training
            T_mult=2,                      # Double period after each restart
            eta_min=1e-6,                  # Minimum LR
        )
    elif scheduler_type == "onecycle":
        # OneCycleLR: super-convergence — ramp up then decay
        steps_per_epoch = kwargs.get("steps_per_epoch", 10)
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=optimizer.param_groups[0]["lr"] * 10,
            epochs=num_epochs,
            steps_per_epoch=steps_per_epoch,
        )
    else:
        # Default: StepLR (baseline for comparison)
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=max(1, num_epochs // 3),
            gamma=0.5,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_curves(history: dict, title: str, save_path: str) -> None:
    """
    Plot training loss and accuracy curves (standard style).

    Generates a 1×3 figure:
      Left:   Training & Validation loss over epochs
      Center: Train vs Val accuracy over epochs
      Right:  Learning rate schedule
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    epochs = range(1, len(history["train_loss"]) + 1)

    # Loss plot
    axes[0].plot(epochs, history["train_loss"], color="red", label="Train Loss", linewidth=2)
    if history.get("val_loss"):
        axes[0].plot(epochs, history["val_loss"], color="orange", label="Val Loss", linewidth=2)
    axes[0].set_xlabel("Epoch", fontsize=12)
    axes[0].set_ylabel("Loss", fontsize=12)
    axes[0].set_title("Training Loss", fontsize=13)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy plot
    axes[1].plot(epochs, history["train_acc"], label="Train Acc", color="blue", linewidth=2)
    if history.get("val_acc"):
        axes[1].plot(epochs, history["val_acc"], label="Val Acc", color="green", linewidth=2)
    axes[1].set_xlabel("Epoch", fontsize=12)
    axes[1].set_ylabel("Accuracy", fontsize=12)
    axes[1].set_title("Accuracy", fontsize=13)
    axes[1].set_ylim(0, 1.05)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Learning rate plot
    if history.get("lr"):
        axes[2].plot(epochs, history["lr"], color="purple", linewidth=2)
        axes[2].set_xlabel("Epoch", fontsize=12)
        axes[2].set_ylabel("Learning Rate", fontsize=12)
        axes[2].set_title("LR Schedule", fontsize=13)
        axes[2].grid(True, alpha=0.3)
        axes[2].set_yscale("log")
    else:
        axes[2].text(0.5, 0.5, "No LR data", ha="center", va="center", fontsize=14)
        axes[2].axis("off")

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Training curves saved to {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main Training Loop
# ─────────────────────────────────────────────────────────────────────────────

def train_model(
    model_name: str = "resnet18",
    augmentation: str = "intermediate_gentle",
    num_epochs: int | None = None,
    learning_rate: float | None = None,
    scheduler_type: str | None = None,
) -> dict:
    """
    Train a single classification model end-to-end.

    Args:
        model_name: One of "scratch", "resnet18", "resnet18_ft".
        augmentation: Augmentation level for training data.
        num_epochs: Override number of epochs (default from config).
        learning_rate: Override learning rate (default from config).
        scheduler_type: LR scheduler type ("step", "cosine", "onecycle").
                       Defaults to "step" for scratch/resnet18, "cosine" for resnet18_ft.

    Returns:
        Training history dictionary.
    """
    settings = get_settings()
    validate_settings(settings)
    set_seed(settings.random_seed)
    device = get_device()

    epochs = num_epochs or settings.num_epochs
    lr = learning_rate or settings.learning_rate

    # Auto-select scheduler based on model type (best-practice)
    if scheduler_type is None:
        scheduler_type = "cosine" if model_name == "resnet18_ft" else "step"

    # Check that data exists
    data_path = Path(settings.processed_data_dir)
    if not data_path.exists() or not any(data_path.iterdir()):
        logger.error(
            f"No training data found in {settings.processed_data_dir}.\n"
            f"Please run: python -m src.data.prepare_real_data\n"
            f"Or place images in data/raw/{{emirates_id,passport,driver_license}}/"
        )
        return {}

    # Create data loaders with specified augmentation
    train_loader, val_loader, _ = create_data_loaders(
        settings.processed_data_dir,
        batch_size=settings.batch_size,
        num_workers=settings.num_workers,
        image_size=settings.image_size,
        augmentation=augmentation,
    )

    if len(train_loader.dataset) == 0:
        logger.error("Training dataset is empty!")
        return {}

    # Create model
    model = create_model(model_name, num_classes=settings.num_classes, pretrained=(model_name != "scratch"))
    model.to(device)
    total_params, trainable_params = count_parameters(model)
    logger.info(f"Model: {model_name} | Total: {total_params:,} | Trainable: {trainable_params:,}")

    # Training setup
    criterion = nn.CrossEntropyLoss()

    # Only optimise trainable parameters
    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_parameters, lr=lr, weight_decay=settings.weight_decay)

    # Create LR scheduler (CosineAnnealing for fine-tuning)
    scheduler = create_scheduler(
        optimizer, scheduler_type, epochs,
        steps_per_epoch=len(train_loader),
    )

    # TensorBoard writer (Debugging DL Models)
    tb_dir = ensure_dir(f"runs/{model_name}")
    writer = SummaryWriter(log_dir=str(tb_dir))
    logger.info(f"TensorBoard logs → {tb_dir} (run: tensorboard --logdir=runs/)")

    # Log model graph to TensorBoard
    try:
        dummy_input = torch.randn(1, 3, settings.image_size, settings.image_size).to(device)
        writer.add_graph(model, dummy_input)
    except Exception as e:
        logger.warning(f"Could not log model graph to TensorBoard: {e}")

    ckpt_dir = ensure_dir(settings.checkpoint_dir)
    best_val_acc = 0.0
    global_step = 0
    history: dict[str, list[float]] = {
        "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": [],
    }

    logger.info(
        f"Starting training: {epochs} epochs | augmentation={augmentation} | "
        f"lr={lr} | scheduler={scheduler_type} | device={device}"
    )
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        # Get current LR
        current_lr = optimizer.param_groups[0]["lr"]

        train_loss, train_acc, global_step = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, writer, global_step,
        )
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        # Step scheduler (CosineAnnealing steps per epoch, OneCycle steps per batch)
        if scheduler_type != "onecycle":
            scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)

        # Log epoch-level diagnostics to TensorBoard
        log_training_diagnostics(
            writer, model, epoch, train_loss, train_acc, val_loss, val_acc, current_lr,
        )

        logger.info(
            f"Epoch {epoch:2d}/{epochs} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc*100:.1f}% | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc*100:.1f}% | "
            f"LR: {current_lr:.2e}"
        )

        # Save best model (per model_name)
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            ckpt_path = str(ckpt_dir / f"best_{model_name}.pt")
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_name": model_name,
                    "epoch": epoch,
                    "val_acc": val_acc,
                    "augmentation": augmentation,
                    "scheduler": scheduler_type,
                },
                ckpt_path,
            )
            logger.info(f"  ✓ Saved best model → {ckpt_path} (val_acc={val_acc*100:.1f}%)")

    elapsed = time.time() - start_time
    logger.info(f"Training completed in {elapsed:.1f}s | Best val accuracy: {best_val_acc*100:.1f}%")

    # Close TensorBoard writer
    writer.close()

    # Save training history
    out_dir = ensure_dir(settings.output_dir)
    history_path = out_dir / f"training_history_{model_name}.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    # Plot training curves
    desc = MODEL_REGISTRY.get(model_name, model_name)
    plot_path = str(out_dir / f"training_curves_{model_name}.png")
    plot_training_curves(history, desc, plot_path)

    return history


# ─────────────────────────────────────────────────────────────────────────────
# 3-Step Comparison
# ─────────────────────────────────────────────────────────────────────────────

def run_three_step_comparison() -> dict[str, dict]:
    """
    Run the 3-step training comparison.

    Step 1: Train from scratch — no augmentation, StepLR
    Step 2: Transfer learning (frozen ResNet-18) — no augmentation, StepLR
    Step 3: Transfer learning + fine-tuning + augmentation, CosineAnnealing

    Returns:
        Dictionary of {model_name: history} for all 3 steps.
    """
    settings = get_settings()
    results: dict[str, dict] = {}

    # ── Step 1: From Scratch ──
    logger.info("=" * 70)
    logger.info("STEP 1: Training from scratch (SimpleDocumentClassifier)")
    logger.info("  Expected: Model struggles — small data is not enough")
    logger.info("  Scheduler: StepLR (baseline)")
    logger.info("=" * 70)
    results["scratch"] = train_model(
        model_name="scratch",
        augmentation="none",
        num_epochs=settings.num_epochs,
        scheduler_type="step",
    )

    # ── Step 2: Transfer Learning (frozen) — no augmentation ──
    logger.info("=" * 70)
    logger.info("STEP 2: Transfer Learning (frozen ResNet-18, NO augmentation)")
    logger.info("  Expected: Overfits — 100% train acc, lower test acc")
    logger.info("  Scheduler: StepLR")
    logger.info("=" * 70)
    results["resnet18"] = train_model(
        model_name="resnet18",
        augmentation="none",
        num_epochs=settings.num_epochs,
        scheduler_type="step",
    )

    # ── Step 3: Fine-tuning + augmentation ──
    logger.info("=" * 70)
    logger.info("STEP 3: Fine-tuning (ResNet-18 layer3+4) WITH augmentation")
    logger.info("  Expected: Best results — this is the correct approach")
    logger.info("  Scheduler: CosineAnnealingWarmRestarts ")
    logger.info("=" * 70)
    results["resnet18_ft"] = train_model(
        model_name="resnet18_ft",
        augmentation="intermediate_gentle",
        num_epochs=settings.num_epochs,
        scheduler_type="cosine",
    )

    # ── Summary comparison ──
    logger.info("=" * 70)
    logger.info("3-STEP COMPARISON SUMMARY")
    logger.info("=" * 70)
    for name, hist in results.items():
        if hist:
            best_val = max(hist.get("val_acc", [0]))
            final_train = hist["train_acc"][-1] if hist.get("train_acc") else 0
            logger.info(f"  {name:15s} | Train Acc: {final_train*100:5.1f}% | Best Val Acc: {best_val*100:5.1f}%")

    # Save comparison plot
    _plot_comparison(results)

    return results


def _plot_comparison(results: dict[str, dict]) -> None:
    """Plot a comparison of all 3 steps' accuracy curves."""
    settings = get_settings()
    out_dir = ensure_dir(settings.output_dir)

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    colors = {"scratch": "#e74c3c", "resnet18": "#3498db", "resnet18_ft": "#2ecc71"}
    labels = {
        "scratch": "Step 1: From Scratch",
        "resnet18": "Step 2: TL (frozen)",
        "resnet18_ft": "Step 3: TL + FT + Aug",
    }

    for name, hist in results.items():
        if not hist:
            continue
        epochs = range(1, len(hist["train_acc"]) + 1)
        color = colors.get(name, "gray")
        label = labels.get(name, name)

        # Train accuracy
        axes[0].plot(epochs, hist["train_acc"], color=color, label=label, linewidth=2)
        # Val accuracy
        axes[1].plot(epochs, hist["val_acc"], color=color, label=label, linewidth=2)
        # LR schedule
        if hist.get("lr"):
            axes[2].plot(epochs, hist["lr"], color=color, label=label, linewidth=2)

    axes[0].set_xlabel("Epoch", fontsize=12)
    axes[0].set_ylabel("Accuracy", fontsize=12)
    axes[0].set_title("Training Accuracy — 3-Step Comparison", fontsize=14)
    axes[0].set_ylim(0, 1.05)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel("Epoch", fontsize=12)
    axes[1].set_ylabel("Accuracy", fontsize=12)
    axes[1].set_title("Validation Accuracy — 3-Step Comparison", fontsize=14)
    axes[1].set_ylim(0, 1.05)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    axes[2].set_xlabel("Epoch", fontsize=12)
    axes[2].set_ylabel("Learning Rate", fontsize=12)
    axes[2].set_title("LR Schedule — 3-Step Comparison", fontsize=14)
    axes[2].legend(fontsize=10)
    axes[2].grid(True, alpha=0.3)
    axes[2].set_yscale("log")

    plt.tight_layout()
    save_path = str(out_dir / "comparison_3step.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Comparison plot saved to {save_path}")


def main():
    """
    Entry point: run the full 3-step comparison by default.
    Use --step N to run only one step.
    """
    import argparse
    parser = argparse.ArgumentParser(description="Train document classification models")
    parser.add_argument("--step", type=int, choices=[1, 2, 3], default=None,
                        help="Run only a specific step (1=scratch, 2=TL, 3=FT+aug)")
    parser.add_argument("--aug", type=str, default="intermediate_gentle",
                        help="Augmentation level (for step 3 or single-step runs)")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of epochs")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--scheduler", type=str, choices=["step", "cosine", "onecycle"],
                        default=None, help="LR scheduler type")
    args = parser.parse_args()

    if args.step is None:
        # Run full 3-step comparison
        run_three_step_comparison()
    elif args.step == 1:
        train_model("scratch", augmentation="none", num_epochs=args.epochs,
                    learning_rate=args.lr, scheduler_type=args.scheduler or "step")
    elif args.step == 2:
        train_model("resnet18", augmentation="none", num_epochs=args.epochs,
                    learning_rate=args.lr, scheduler_type=args.scheduler or "step")
    elif args.step == 3:
        train_model("resnet18_ft", augmentation=args.aug, num_epochs=args.epochs,
                    learning_rate=args.lr, scheduler_type=args.scheduler or "cosine")


if __name__ == "__main__":
    main()

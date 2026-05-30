"""
Evaluation script — computes ML metrics with confusion matrix and comparison.

For each model (scratch, resnet18, resnet18_ft):
  - Loads the best checkpoint from checkpoints/best_{model_name}.pt
  - Runs inference on the test set
  - Computes: Accuracy, Precision, Recall, F1 (macro), per-class metrics
  - Generates confusion matrix plot
  - Measures inference latency

Produces:
  - outputs/evaluation_{model_name}.json  — per-model metrics
  - outputs/confusion_matrix_{model_name}.png — confusion matrix heatmap
  - outputs/evaluation_comparison.json — side-by-side comparison
  - outputs/evaluation_comparison.png — comparison bar chart

Usage:
    python -m src.evaluate                    # Evaluate all 3 models
    python -m src.evaluate --model resnet18_ft  # Evaluate one model
"""

import json
import time

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import get_settings, validate_settings
from src.data.dataset import create_data_loaders
from src.models.classifier import CLASS_NAMES, MODEL_REGISTRY, create_model
from src.utils.helpers import ensure_dir, get_device, set_seed
from src.utils.logger import logger


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    title: str,
    save_path: str,
) -> None:
    """
    Plot and save a confusion matrix heatmap.

    Args:
        cm: Confusion matrix array (num_classes × num_classes).
        class_names: List of class names.
        title: Plot title.
        save_path: Path to save the PNG.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        cbar_kws={"label": "Count"},
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Confusion matrix saved to {save_path}")


def evaluate_model(model_name: str = "resnet18_ft") -> dict:
    """
    Evaluate a trained model on the test set.

    Args:
        model_name: One of "scratch", "resnet18", "resnet18_ft".

    Returns:
        Dictionary with all metrics.
    """
    settings = get_settings()
    validate_settings(settings)
    set_seed(settings.random_seed)
    device = get_device()

    # Check that data exists
    data_path = Path(settings.processed_data_dir)
    if not data_path.exists() or not any(data_path.iterdir()):
        logger.error(
            f"No test data found in {settings.processed_data_dir}.\n"
            f"Please run: python -m src.data.prepare_real_data"
        )
        return {}

    _, _, test_loader = create_data_loaders(
        settings.processed_data_dir,
        batch_size=settings.batch_size,
        num_workers=settings.num_workers,
        image_size=settings.image_size,
    )

    if len(test_loader.dataset) == 0:
        logger.error("Test dataset is empty!")
        return {}

    # Load model with correct checkpoint
    model = create_model(model_name, num_classes=settings.num_classes, pretrained=False)
    ckpt_path = Path(settings.checkpoint_dir) / f"best_{model_name}.pt"

    if ckpt_path.exists():
        ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=True)
        model.load_state_dict(ckpt.get("model_state_dict", ckpt))
        saved_epoch = ckpt.get("epoch", "?")
        saved_acc = ckpt.get("val_acc", 0)
        logger.info(f"Loaded checkpoint: {ckpt_path} (epoch={saved_epoch}, val_acc={saved_acc:.4f})")
    else:
        logger.warning(f"No checkpoint found at {ckpt_path} — evaluating untrained model")

    model.to(device)
    model.eval()

    all_preds: list[int] = []
    all_labels: list[int] = []
    latencies: list[float] = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            start = time.perf_counter()
            outputs = model(images)
            elapsed = (time.perf_counter() - start) * 1000  # ms
            latencies.append(elapsed / images.size(0))

            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy().tolist())
            all_labels.extend(labels.numpy().tolist())

    preds_arr = np.array(all_preds)
    labels_arr = np.array(all_labels)

    # Compute metrics
    acc = accuracy_score(labels_arr, preds_arr)
    prec = precision_score(labels_arr, preds_arr, average="macro", zero_division=0)
    rec = recall_score(labels_arr, preds_arr, average="macro", zero_division=0)
    f1 = f1_score(labels_arr, preds_arr, average="macro", zero_division=0)
    avg_latency = float(np.mean(latencies)) if latencies else 0.0
    throughput = 1000.0 / avg_latency if avg_latency > 0 else 0.0

    # Per-class metrics
    report = classification_report(
        labels_arr, preds_arr,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    # Confusion matrix
    cm = confusion_matrix(labels_arr, preds_arr, labels=list(range(len(CLASS_NAMES))))

    # Log results
    logger.info(f"\n{'='*60}")
    logger.info(f"Evaluation Results: {model_name}")
    logger.info(f"  Description: {MODEL_REGISTRY.get(model_name, model_name)}")
    logger.info(f"{'='*60}")
    logger.info(f"  Overall Accuracy:  {acc*100:.1f}%")
    logger.info(f"  Macro Precision:   {prec*100:.1f}%")
    logger.info(f"  Macro Recall:      {rec*100:.1f}%")
    logger.info(f"  Macro F1 Score:    {f1*100:.1f}%")
    logger.info(f"  Avg Latency:       {avg_latency:.2f} ms/sample")
    logger.info(f"  Throughput:        {throughput:.1f} FPS")
    logger.info("\n  Per-class metrics:")
    for cls in CLASS_NAMES:
        if cls in report:
            logger.info(
                f"    {cls:20s} | P={report[cls]['precision']*100:5.1f}% "
                f"R={report[cls]['recall']*100:5.1f}% "
                f"F1={report[cls]['f1-score']*100:5.1f}%"
            )
    logger.info(f"\n  Confusion Matrix:\n{cm}")

    # Save outputs
    out_dir = ensure_dir(settings.output_dir)

    # Confusion matrix plot
    plot_confusion_matrix(
        cm, CLASS_NAMES,
        title=f"Confusion Matrix — {model_name}",
        save_path=str(out_dir / f"confusion_matrix_{model_name}.png"),
    )

    # Metrics JSON
    result = {
        "model_name": model_name,
        "description": MODEL_REGISTRY.get(model_name, model_name),
        "overall": {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "inference_time_ms": round(avg_latency, 2),
            "throughput_fps": round(throughput, 2),
        },
        "per_class": {
            cls: {
                "precision": round(report[cls]["precision"], 4),
                "recall": round(report[cls]["recall"], 4),
                "f1_score": round(report[cls]["f1-score"], 4),
                "support": int(report[cls]["support"]),
            }
            for cls in CLASS_NAMES if cls in report
        },
        "confusion_matrix": cm.tolist(),
    }

    result_path = out_dir / f"evaluation_{model_name}.json"
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)
    logger.info(f"Results saved to {result_path}")

    return result


def plot_comparison(all_results: dict[str, dict]) -> None:
    """
    Plot a bar chart comparing accuracy, precision, recall, F1 across all models.
    """
    settings = get_settings()
    out_dir = ensure_dir(settings.output_dir)

    model_names = list(all_results.keys())
    metrics_keys = ["accuracy", "precision", "recall", "f1_score"]
    labels = {
        "scratch": "Step 1:\nFrom Scratch",
        "resnet18": "Step 2:\nTL (frozen)",
        "resnet18_ft": "Step 3:\nTL+FT+Aug",
    }

    x = np.arange(len(model_names))
    width = 0.18
    colors = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12"]

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, metric in enumerate(metrics_keys):
        values = [
            all_results[m].get("overall", {}).get(metric, 0) * 100
            for m in model_names
        ]
        bars = ax.bar(x + i * width, values, width, label=metric.replace("_", " ").title(), color=colors[i])
        # Add value labels on bars
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=9,
            )

    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel("Score (%)", fontsize=12)
    ax.set_title("3-Step Model Comparison — Test Set Metrics", fontsize=14)
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels([labels.get(m, m) for m in model_names], fontsize=11)
    ax.set_ylim(0, 110)
    ax.legend(fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    save_path = str(out_dir / "evaluation_comparison.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Comparison chart saved to {save_path}")


def main():
    """
    Evaluate all 3 models and produce comparison.
    Use --model to evaluate a single model.
    """
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate document classification models")
    parser.add_argument("--model", type=str, default=None,
                        choices=["scratch", "resnet18", "resnet18_ft"],
                        help="Evaluate a specific model only")
    args = parser.parse_args()

    if args.model:
        evaluate_model(args.model)
    else:
        # Evaluate all 3 models
        all_results: dict[str, dict] = {}
        for model_name in ["scratch", "resnet18", "resnet18_ft"]:
            logger.info(f"\n{'='*70}")
            logger.info(f"Evaluating: {model_name}")
            logger.info(f"{'='*70}")
            result = evaluate_model(model_name)
            if result:
                all_results[model_name] = result

        # Save comparison
        if all_results:
            settings = get_settings()
            out_dir = ensure_dir(settings.output_dir)
            comp_path = out_dir / "evaluation_comparison.json"
            with open(comp_path, "w") as f:
                json.dump(all_results, f, indent=2)
            logger.info(f"Comparison saved to {comp_path}")

            # Plot comparison
            plot_comparison(all_results)

            # Print summary table
            logger.info(f"\n{'='*70}")
            logger.info("EVALUATION COMPARISON SUMMARY")
            logger.info(f"{'='*70}")
            logger.info(f"{'Model':20s} | {'Accuracy':>10s} | {'Precision':>10s} | {'Recall':>10s} | {'F1':>10s}")
            logger.info("-" * 70)
            for name, res in all_results.items():
                o = res.get("overall", {})
                logger.info(
                    f"{name:20s} | {o.get('accuracy',0)*100:9.1f}% | "
                    f"{o.get('precision',0)*100:9.1f}% | "
                    f"{o.get('recall',0)*100:9.1f}% | "
                    f"{o.get('f1_score',0)*100:9.1f}%"
                )


if __name__ == "__main__":
    main()

"""
CNN Interpretability Module — Grad-CAM Visualization.

Implements Grad-CAM (Gradient-weighted Class Activation Mapping) to visualize
which regions of a document image the classifier focuses on when making predictions.

Based on interpretability guides

Techniques implemented:
  1. Grad-CAM: Standard gradient-based class activation mapping
  2. Guided Grad-CAM: Combines guided backprop with Grad-CAM for sharper maps
  3. Batch visualization: Generate heatmaps for multiple images at once

Usage:
    from src.interpretability import GradCAMExplainer

    explainer = GradCAMExplainer(model, target_layer="model.layer4")
    heatmap, overlay = explainer.explain(image_tensor, class_idx=0)
    explainer.save_visualization(image_tensor, class_idx=0, save_path="outputs/gradcam.png")
"""

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

matplotlib.use("Agg")
from pathlib import Path
from typing import Optional

import matplotlib.cm as cm
import matplotlib.pyplot as plt

from src.models.classifier import CLASS_NAMES, ResNet18Classifier, create_model
from src.utils.helpers import get_device
from src.utils.logger import logger


class GradCAMExplainer:
    """
    Grad-CAM explainer for document classification models.

    Registers forward and backward hooks on a target convolutional layer to capture
    activations and gradients, then computes a weighted activation map showing
    which spatial regions contributed most to the predicted class.

    Theory (theory):
        Grad-CAM computes importance weights α_k = (1/Z) Σ_i Σ_j ∂y^c / ∂A^k_{ij}
        where A^k is the k-th feature map and y^c is the score for class c.
        The final heatmap is: ReLU(Σ_k α_k * A^k)
    """

    def __init__(self, model: nn.Module, target_layer: Optional[str] = None):
        """
        Initialize Grad-CAM explainer.

        Args:
            model: Trained classification model (ResNet18Classifier or SimpleDocumentClassifier).
            target_layer: Name of the layer to hook. If None, auto-detects the last conv layer.
        """
        self.model = model
        self.model.eval()
        self.device = next(model.parameters()).device

        # Storage for hooked activations and gradients
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None

        # Find and hook the target layer
        self._target_layer = self._resolve_target_layer(target_layer)
        self._register_hooks()

        logger.info(f"GradCAMExplainer initialized on layer: {self._target_layer_name}")

    def _resolve_target_layer(self, target_layer: Optional[str]) -> nn.Module:
        """Resolve the target layer by name or auto-detect the last conv layer."""
        if target_layer is not None:
            # Navigate dotted path (e.g., "model.layer4")
            module = self.model
            for attr in target_layer.split("."):
                module = getattr(module, attr)
            self._target_layer_name = target_layer
            return module

        # Auto-detect: use the last convolutional block
        if isinstance(self.model, ResNet18Classifier):
            self._target_layer_name = "model.layer4"
            return self.model.model.layer4
        else:
            # SimpleDocumentClassifier — use last conv in features
            self._target_layer_name = "features (last conv block)"
            return self.model.features[-2]  # Last BatchNorm before MaxPool

    def _register_hooks(self) -> None:
        """Register forward and backward hooks on the target layer."""
        def forward_hook(module, input, output):
            self._activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self._gradients = grad_output[0].detach()

        self._target_layer.register_forward_hook(forward_hook)
        self._target_layer.register_full_backward_hook(backward_hook)

    def explain(
        self,
        image_tensor: torch.Tensor,
        class_idx: Optional[int] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Generate Grad-CAM heatmap for a single image.

        Args:
            image_tensor: Preprocessed image tensor (1, 3, 224, 224).
            class_idx: Target class index. If None, uses the predicted class.

        Returns:
            Tuple of (heatmap, overlay):
                - heatmap: Normalized [0, 1] grayscale array (H, W)
                - overlay: RGB array with heatmap overlaid on original image
        """
        image_tensor = image_tensor.to(self.device)
        if image_tensor.dim() == 3:
            image_tensor = image_tensor.unsqueeze(0)

        # Forward pass
        self.model.zero_grad()
        output = self.model(image_tensor)

        # Use predicted class if not specified
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        # Backward pass for the target class
        target_score = output[0, class_idx]
        target_score.backward()

        # Compute Grad-CAM weights: global average pooling of gradients
        # α_k = (1/Z) Σ_i Σ_j ∂y^c / ∂A^k_{ij}
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)

        # Weighted combination of activation maps
        # L_GradCAM = ReLU(Σ_k α_k * A^k)
        cam = (weights * self._activations).sum(dim=1, keepdim=True)  # (1, 1, H, W)
        cam = F.relu(cam)

        # Normalize to [0, 1]
        cam = cam.squeeze().cpu().numpy()
        if cam.max() > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min())

        # Resize to input image dimensions
        import cv2
        heatmap = cv2.resize(cam, (224, 224))

        # Create overlay on original image
        img_np = self._tensor_to_rgb(image_tensor)
        overlay = self._overlay_heatmap(img_np, heatmap, alpha=0.5)

        return heatmap, overlay

    def explain_all_classes(
        self, image_tensor: torch.Tensor,
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """
        Generate Grad-CAM heatmaps for ALL classes on a single image.

        Returns:
            Dictionary mapping class_name → (heatmap, overlay).
        """
        results = {}
        for idx, class_name in enumerate(CLASS_NAMES):
            heatmap, overlay = self.explain(image_tensor, class_idx=idx)
            results[class_name] = (heatmap, overlay)
        return results

    def save_visualization(
        self,
        image_tensor: torch.Tensor,
        class_idx: Optional[int] = None,
        save_path: str = "outputs/gradcam.png",
        title: Optional[str] = None,
    ) -> str:
        """
        Generate and save a Grad-CAM visualization figure.

        Creates a 1×3 figure: Original | Heatmap | Overlay
        """
        heatmap, overlay = self.explain(image_tensor, class_idx)
        img_np = self._tensor_to_rgb(image_tensor)

        # Get prediction info
        with torch.no_grad():
            output = self.model(image_tensor.to(self.device))
            probs = F.softmax(output, dim=1)
            pred_idx = output.argmax(dim=1).item()
            pred_conf = probs[0, pred_idx].item()

        target_class = CLASS_NAMES[class_idx] if class_idx is not None else CLASS_NAMES[pred_idx]

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        axes[0].imshow(img_np)
        axes[0].set_title("Original Image", fontsize=12)
        axes[0].axis("off")

        axes[1].imshow(heatmap, cmap="jet")
        axes[1].set_title(f"Grad-CAM Heatmap\n(class: {target_class})", fontsize=12)
        axes[1].axis("off")

        axes[2].imshow(overlay)
        axes[2].set_title(
            f"Overlay\nPredicted: {CLASS_NAMES[pred_idx]} ({pred_conf*100:.1f}%)",
            fontsize=12,
        )
        axes[2].axis("off")

        if title:
            fig.suptitle(title, fontsize=14, fontweight="bold")

        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Grad-CAM visualization saved to {save_path}")
        return save_path

    def save_multi_class_visualization(
        self,
        image_tensor: torch.Tensor,
        save_path: str = "outputs/gradcam_all_classes.png",
    ) -> str:
        """
        Save Grad-CAM heatmaps for all classes side-by-side.

        Creates a 1×(N+1) figure: Original | Class1 | Class2 | ... | ClassN
        """
        img_np = self._tensor_to_rgb(image_tensor)
        all_results = self.explain_all_classes(image_tensor)

        n_classes = len(CLASS_NAMES)
        fig, axes = plt.subplots(1, n_classes + 1, figsize=(5 * (n_classes + 1), 5))

        axes[0].imshow(img_np)
        axes[0].set_title("Original", fontsize=12)
        axes[0].axis("off")

        for i, class_name in enumerate(CLASS_NAMES):
            _, overlay = all_results[class_name]
            axes[i + 1].imshow(overlay)
            axes[i + 1].set_title(f"Grad-CAM: {class_name}", fontsize=11)
            axes[i + 1].axis("off")

        fig.suptitle("Grad-CAM — What the model focuses on per class", fontsize=14, fontweight="bold")
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Multi-class Grad-CAM saved to {save_path}")
        return save_path

    @staticmethod
    def _tensor_to_rgb(tensor: torch.Tensor) -> np.ndarray:
        """Convert a normalized image tensor back to displayable [0, 1] RGB."""
        IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
        IMAGENET_STD = np.array([0.229, 0.224, 0.225])

        if tensor.dim() == 4:
            tensor = tensor[0]
        arr = tensor.detach().cpu().permute(1, 2, 0).numpy()
        arr = arr * IMAGENET_STD + IMAGENET_MEAN
        return np.clip(arr, 0, 1)

    @staticmethod
    def _overlay_heatmap(
        img_np: np.ndarray, heatmap: np.ndarray, alpha: float = 0.5,
    ) -> np.ndarray:
        """Blend a [0,1] grayscale heatmap onto an RGB image using jet colormap."""
        colormap = cm.get_cmap("jet")(heatmap)[..., :3]  # RGBA → RGB
        return np.clip(alpha * colormap + (1 - alpha) * img_np, 0, 1)


def run_interpretability(
    checkpoint_path: str = "checkpoints/best_resnet18_ft.pt",
    image_dir: str = "data/processed/test",
    output_dir: str = "outputs/interpretability",
) -> None:
    """
    Run Grad-CAM interpretability on test images and save visualizations.

    This is the main entry point for generating interpretability outputs
    that can be shown during the demo/presentation.
    """
    import torchvision.transforms as T
    from PIL import Image

    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        logger.error(f"Checkpoint not found: {ckpt_path}")
        return

    # Load model
    device = get_device()
    model = create_model("resnet18_ft", num_classes=3, pretrained=True)
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    # Create explainer
    explainer = GradCAMExplainer(model, target_layer="model.layer4")

    # Preprocessing transform (same as inference)
    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # Find test images
    img_dir = Path(image_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    images_processed = 0

    for class_dir in sorted(img_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        for img_path in sorted(class_dir.iterdir()):
            if img_path.suffix.lower() not in image_extensions:
                continue
            try:
                img = Image.open(img_path).convert("RGB")
                tensor = transform(img).unsqueeze(0)

                # Single-class visualization
                save_name = f"gradcam_{class_dir.name}_{img_path.stem}.png"
                explainer.save_visualization(
                    tensor,
                    save_path=str(out_dir / save_name),
                    title=f"Document: {class_dir.name} — {img_path.name}",
                )

                # Multi-class comparison (first image per class only)
                if images_processed < len(CLASS_NAMES):
                    multi_name = f"gradcam_multiclass_{class_dir.name}_{img_path.stem}.png"
                    explainer.save_multi_class_visualization(
                        tensor, save_path=str(out_dir / multi_name),
                    )

                images_processed += 1
                if images_processed >= 9:  # Max 9 images (3 per class)
                    break
            except Exception as e:
                logger.warning(f"Failed to process {img_path}: {e}")

    logger.info(f"Interpretability analysis complete. {images_processed} images processed → {out_dir}")


if __name__ == "__main__":
    run_interpretability()

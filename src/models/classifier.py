"""
Document Classification Models.

Three training modes aligned with the established methodologies:

  Step 1 — "scratch":    SimpleDocumentClassifier trained from scratch
  Step 2 — "resnet18":   ResNet-18 transfer learning (frozen backbone, new head only)
  Step 3 — "resnet18_ft": ResNet-18 fine-tuning (unfreeze layer3 + layer4 + new head)

Plus HybridClassifier for inference-time pattern/CNN arbitration.
"""

from typing import Optional

import torch
import torch.nn as nn
import torchvision.models as models

from src.config import get_settings
from src.schemas.contracts import ClassificationResult, DocumentType
from src.utils.logger import logger


class SimpleDocumentClassifier(nn.Module):
    """
    Simple CNN for document classification — trained from scratch.

    This is Step 1 in the established pattern: demonstrates that training
    from scratch on small data produces poor results.
    """

    def __init__(self, num_classes: int = 3, dropout_rate: float = 0.5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.MaxPool2d(2, 2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(128, 256), nn.ReLU(True),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


class ResNet18Classifier(nn.Module):
    """
    ResNet-18 for document classification.

    Two modes:
      - freeze_backbone=True  (Step 2): Only the new fc head is trainable.
      - freeze_backbone=False (Step 3): layer3, layer4, and fc are trainable.
    """

    def __init__(
        self,
        num_classes: int = 3,
        pretrained: bool = True,
        freeze_backbone: bool = True,
    ):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.model = models.resnet18(weights=weights)

        if freeze_backbone:
            # Step 2: Freeze ALL pretrained layers
            for param in self.model.parameters():
                param.requires_grad = False
        else:
            # Step 3: Freeze early layers, unfreeze layer3 + layer4
            for param in self.model.parameters():
                param.requires_grad = False
            for param in self.model.layer3.parameters():
                param.requires_grad = True
            for param in self.model.layer4.parameters():
                param.requires_grad = True

        # Replace final classification layer (always trainable)
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


# Class index mapping — must match training data folder order
CLASS_NAMES = ["emirates_id", "passport", "driver_license"]

# Model registry for the 3-step comparison
MODEL_REGISTRY = {
    "scratch": "SimpleDocumentClassifier — trained from scratch (Step 1)",
    "resnet18": "ResNet-18 transfer learning — frozen backbone (Step 2)",
    "resnet18_ft": "ResNet-18 fine-tuning — unfreeze layer3+layer4 (Step 3)",
}


def create_model(
    model_name: str = "resnet18",
    num_classes: int = 3,
    pretrained: bool = True,
) -> nn.Module:
    """
    Factory function to create a classification model.

    Args:
        model_name: One of "scratch", "resnet18", "resnet18_ft".
        num_classes: Number of output classes.
        pretrained: Whether to use ImageNet pretrained weights (for ResNet models).

    Returns:
        PyTorch model ready for training.
    """
    if model_name == "scratch" or model_name == "simple":
        model = SimpleDocumentClassifier(num_classes=num_classes)
    elif model_name == "resnet18":
        # Step 2: Transfer learning — frozen backbone
        model = ResNet18Classifier(
            num_classes=num_classes, pretrained=pretrained, freeze_backbone=True,
        )
    elif model_name == "resnet18_ft":
        # Step 3: Fine-tuning — unfreeze last 2 blocks
        model = ResNet18Classifier(
            num_classes=num_classes, pretrained=pretrained, freeze_backbone=False,
        )
    else:
        raise ValueError(
            f"Unknown model: '{model_name}'. Choose from: {list(MODEL_REGISTRY.keys())}"
        )

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Created {model_name} | Total params: {total:,} | Trainable: {trainable:,}")
    return model


class HybridClassifier:
    """
    Combines CNN classifier output with OCR pattern-based detection.

    Strategy:
    1. Run OCR pattern detection first (cheap, reliable for known doc types).
    2. Run CNN classifier.
    3. If CNN confidence < threshold, prefer pattern result.
    4. If both agree, boost confidence.
    """

    def __init__(self, model: Optional[nn.Module] = None, device: str = "cpu"):
        self._settings = get_settings()
        self.device = torch.device(device)
        self.model = model
        if self.model is not None:
            self.model.to(self.device)
            self.model.eval()

    def classify(
        self,
        image_tensor: Optional[torch.Tensor],
        pattern_result: Optional[ClassificationResult],
    ) -> ClassificationResult:
        """
        Hybrid classification: pattern detection + CNN.

        Args:
            image_tensor: Preprocessed image tensor (1, 3, H, W) or None.
            pattern_result: Result from OCR pattern detection or None.

        Returns:
            Final ClassificationResult.
        """
        cnn_result = self._run_cnn(image_tensor) if image_tensor is not None and self.model is not None else None

        # Decision logic
        if pattern_result and cnn_result:
            if pattern_result.document_type == cnn_result.document_type:
                return ClassificationResult(
                    document_type=pattern_result.document_type,
                    confidence=min(1.0, (pattern_result.confidence + cnn_result.confidence) / 2 + 0.1),
                    method="hybrid_agree",
                )
            if cnn_result.confidence < self._settings.pattern_override_confidence:
                logger.info(
                    f"Pattern override: CNN said {cnn_result.document_type.value} "
                    f"({cnn_result.confidence:.2f}) but pattern says {pattern_result.document_type.value}"
                )
                return ClassificationResult(
                    document_type=pattern_result.document_type,
                    confidence=pattern_result.confidence,
                    method="pattern_override",
                )
            return cnn_result

        if pattern_result:
            return pattern_result
        if cnn_result:
            return cnn_result

        return ClassificationResult(
            document_type=DocumentType.UNKNOWN,
            confidence=0.0,
            method="none",
        )

    def _run_cnn(self, tensor: torch.Tensor) -> ClassificationResult:
        """Run the CNN classifier on a preprocessed tensor."""
        with torch.no_grad():
            tensor = tensor.to(self.device)
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1)
            conf, idx = torch.max(probs, dim=1)
            class_idx = idx.item()
            doc_type_str = CLASS_NAMES[class_idx] if class_idx < len(CLASS_NAMES) else "unknown"
            try:
                doc_type = DocumentType(doc_type_str)
            except ValueError:
                doc_type = DocumentType.UNKNOWN
            return ClassificationResult(
                document_type=doc_type,
                confidence=round(conf.item(), 4),
                method="classifier",
            )

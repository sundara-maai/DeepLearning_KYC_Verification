"""
OrientationCNN — Trained from scratch (~0.5M parameters).

Detects document rotation: 0, 90, 180, or 270 degrees.
Fulfils the project requirement for a model trained from scratch (<=50M params).
"""

import torch
import torch.nn as nn


class OrientationCNN(nn.Module):
    """Simple 3-block CNN for orientation detection. ~0.5M parameters."""

    ANGLES = [0, 90, 180, 270]

    def __init__(self, num_classes: int = 4, dropout_rate: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 3 -> 16
            nn.Conv2d(3, 16, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # Block 2: 16 -> 32
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # Block 3: 32 -> 64
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, num_classes),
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
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def predict_angle(self, x: torch.Tensor) -> tuple[int, float]:
        """Return (predicted_angle, confidence)."""
        with torch.no_grad():
            logits = self.forward(x)
            probs = torch.softmax(logits, dim=1)
            conf, idx = torch.max(probs, dim=1)
            angle = self.ANGLES[idx.item()]
            return angle, conf.item()

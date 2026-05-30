"""Tests for model creation and forward passes — covers the 3-step comparison."""

import pytest
import torch

from src.models.classifier import (
    MODEL_REGISTRY,
    ResNet18Classifier,
    SimpleDocumentClassifier,
    create_model,
)
from src.models.orientation import OrientationCNN
from src.utils.helpers import count_parameters


class TestOrientationCNN:
    """Tests for the scratch-trained OrientationCNN."""

    def test_creation(self):
        model = OrientationCNN()
        assert model is not None

    def test_forward_pass(self):
        model = OrientationCNN()
        x = torch.randn(1, 3, 224, 224)
        out = model(x)
        assert out.shape == (1, 4)

    def test_param_count_under_50m(self):
        model = OrientationCNN()
        total, _ = count_parameters(model)
        assert total < 50_000_000, f"OrientationCNN has {total:,} params (limit: 50M)"

    def test_predict_angle(self):
        model = OrientationCNN()
        model.eval()
        x = torch.randn(1, 3, 224, 224)
        angle, conf = model.predict_angle(x)
        assert angle in [0, 90, 180, 270]
        assert 0.0 <= conf <= 1.0


class TestSimpleClassifier:
    """Tests for Step 1: SimpleDocumentClassifier (from scratch)."""

    def test_creation(self):
        model = SimpleDocumentClassifier(num_classes=3)
        assert model is not None

    def test_forward_pass(self):
        model = SimpleDocumentClassifier(num_classes=3)
        x = torch.randn(2, 3, 224, 224)
        out = model(x)
        assert out.shape == (2, 3)

    def test_param_count_under_50m(self):
        model = SimpleDocumentClassifier(num_classes=3)
        total, _ = count_parameters(model)
        assert total < 50_000_000

    def test_all_params_trainable(self):
        """Step 1: All parameters must be trainable (from scratch)."""
        model = SimpleDocumentClassifier(num_classes=3)
        total, trainable = count_parameters(model)
        assert total == trainable, "All params should be trainable for scratch model"


class TestResNet18Frozen:
    """Tests for Step 2: ResNet-18 with frozen backbone."""

    def test_creation(self):
        model = ResNet18Classifier(num_classes=3, pretrained=False, freeze_backbone=True)
        assert model is not None

    def test_forward_pass(self):
        model = ResNet18Classifier(num_classes=3, pretrained=False, freeze_backbone=True)
        x = torch.randn(2, 3, 224, 224)
        out = model(x)
        assert out.shape == (2, 3)

    def test_only_fc_trainable(self):
        """Step 2: Only the fc layer should be trainable."""
        model = ResNet18Classifier(num_classes=3, pretrained=False, freeze_backbone=True)
        total, trainable = count_parameters(model)
        assert trainable < total, "Frozen model should have fewer trainable params than total"
        # fc layer for 3 classes: 512*3 + 3 = 1539 params
        assert trainable == 512 * 3 + 3, f"Expected 1539 trainable params (fc only), got {trainable}"


class TestResNet18FineTune:
    """Tests for Step 3: ResNet-18 with layer3+layer4 unfrozen."""

    def test_creation(self):
        model = ResNet18Classifier(num_classes=3, pretrained=False, freeze_backbone=False)
        assert model is not None

    def test_forward_pass(self):
        model = ResNet18Classifier(num_classes=3, pretrained=False, freeze_backbone=False)
        x = torch.randn(2, 3, 224, 224)
        out = model(x)
        assert out.shape == (2, 3)

    def test_partial_unfreeze(self):
        """Step 3: layer3, layer4, and fc should be trainable."""
        model = ResNet18Classifier(num_classes=3, pretrained=False, freeze_backbone=False)
        total, trainable = count_parameters(model)
        # More than just fc, but less than all
        assert trainable > 1539, "Fine-tune model should have more trainable params than fc-only"
        assert trainable < total, "Fine-tune model should still have some frozen params"


class TestCreateModel:
    """Tests for the model factory function."""

    def test_create_scratch(self):
        model = create_model("scratch", num_classes=3, pretrained=False)
        assert isinstance(model, SimpleDocumentClassifier)

    def test_create_simple_alias(self):
        """'simple' should still work as alias for 'scratch'."""
        model = create_model("simple", num_classes=3, pretrained=False)
        assert isinstance(model, SimpleDocumentClassifier)

    def test_create_resnet18(self):
        model = create_model("resnet18", num_classes=3, pretrained=False)
        assert isinstance(model, ResNet18Classifier)

    def test_create_resnet18_ft(self):
        model = create_model("resnet18_ft", num_classes=3, pretrained=False)
        assert isinstance(model, ResNet18Classifier)

    def test_invalid_model_name(self):
        with pytest.raises(ValueError):
            create_model("invalid_model")

    def test_model_registry_has_all_models(self):
        """Ensure all 3 steps are in the registry."""
        assert "scratch" in MODEL_REGISTRY
        assert "resnet18" in MODEL_REGISTRY
        assert "resnet18_ft" in MODEL_REGISTRY

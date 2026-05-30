"""Configuration management for the KYC pipeline. Single source of truth for all parameters."""

from functools import lru_cache
from pathlib import Path

from pydantic import ConfigDict, Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings with validation. No hardcoded values elsewhere."""

    model_config = ConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # --- Project Paths ---
    data_dir: str = Field(default="data", description="Data directory")
    raw_data_dir: str = Field(default="data/raw", description="Raw data directory")
    processed_data_dir: str = Field(default="data/processed", description="Processed data directory")
    checkpoint_dir: str = Field(default="checkpoints", description="Checkpoint directory")
    output_dir: str = Field(default="outputs", description="Output directory")
    log_dir: str = Field(default="logs", description="Log directory")

    # --- Training Configuration ---
    model_name: str = Field(default="resnet18", description="Model architecture")
    learning_rate: float = Field(default=1e-3, gt=0.0, description="Learning rate")
    batch_size: int = Field(default=32, gt=0, description="Batch size")
    num_epochs: int = Field(default=10, gt=0, description="Number of epochs")
    num_workers: int = Field(default=0, ge=0, description="Number of data workers")
    weight_decay: float = Field(default=1e-4, ge=0.0, description="Weight decay")
    momentum: float = Field(default=0.9, ge=0.0, le=1.0, description="SGD momentum")
    augmentation_level: str = Field(default="intermediate_gentle", description="Augmentation strategy: none, basic, intermediate, intermediate_gentle, advanced, advanced_gentle")

    # --- Data Configuration ---
    image_size: int = Field(default=224, gt=0, description="Image size for model input")
    num_classes: int = Field(default=3, gt=0, description="Number of document classes")
    train_split: float = Field(default=0.7, gt=0.0, lt=1.0, description="Training split ratio")
    val_split: float = Field(default=0.15, gt=0.0, lt=1.0, description="Validation split ratio")
    test_split: float = Field(default=0.15, gt=0.0, lt=1.0, description="Test split ratio")

    # --- Inference Configuration ---
    confidence_threshold: float = Field(default=0.7, ge=0.0, le=1.0, description="Confidence threshold for classification")
    inference_device: str = Field(default="cpu", description="Device for inference (mps, cpu, cuda)")

    # --- OCR Configuration ---
    ocr_lang: str = Field(default="eng+ara", description="Tesseract OCR language(s)")
    ocr_psm: int = Field(default=6, ge=0, le=13, description="Tesseract page segmentation mode")
    ocr_oem: int = Field(default=3, ge=0, le=3, description="Tesseract OCR engine mode")
    clahe_clip_limit: float = Field(default=2.0, gt=0.0, description="CLAHE clip limit")
    clahe_grid_size: int = Field(default=8, gt=0, description="CLAHE tile grid size")
    bilateral_d: int = Field(default=9, gt=0, description="Bilateral filter diameter")
    bilateral_sigma_color: float = Field(default=75.0, gt=0.0, description="Bilateral sigma color")
    bilateral_sigma_space: float = Field(default=75.0, gt=0.0, description="Bilateral sigma space")
    adaptive_thresh_block: int = Field(default=11, gt=0, description="Adaptive threshold block size")
    adaptive_thresh_c: int = Field(default=2, description="Adaptive threshold constant")

    # --- Quality Gate ---
    blur_threshold: float = Field(default=100.0, gt=0.0, description="Minimum Laplacian variance for blur check")

    # --- Face Matching ---
    face_match_threshold: float = Field(default=0.6, ge=0.0, le=1.0, description="Cosine similarity threshold for face match")

    # --- Pattern Detection ---
    pattern_override_confidence: float = Field(default=0.7, ge=0.0, le=1.0, description="Below this classifier confidence, pattern matching overrides")

    # --- Reproducibility ---
    random_seed: int = Field(default=42, description="Random seed")

    # --- Logging ---
    log_level: str = Field(default="INFO", description="Logging level")




@lru_cache()
def get_settings() -> Settings:
    """Get cached application settings."""
    return Settings()


def validate_settings(settings: Settings) -> None:
    """Validate settings consistency and create required directories."""
    total_split = settings.train_split + settings.val_split + settings.test_split
    if abs(total_split - 1.0) > 0.01:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_split}")
    for dir_path in [
        settings.data_dir, settings.checkpoint_dir,
        settings.output_dir, settings.log_dir,
    ]:
        Path(dir_path).mkdir(parents=True, exist_ok=True)

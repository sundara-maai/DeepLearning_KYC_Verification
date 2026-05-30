"""Pydantic v2 data contracts for the KYC pipeline. All data flows through typed models."""

from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class DocumentType(str, Enum):
    """Supported document types."""
    EMIRATES_ID = "emirates_id"
    PASSPORT = "passport"
    DRIVER_LICENSE = "driver_license"
    UNKNOWN = "unknown"


class VerificationStatus(str, Enum):
    """Final verification decision."""
    PASS = "PASS"
    REVIEW = "REVIEW"
    FAIL = "FAIL"


class QualityResult(BaseModel):
    """Output from the quality gate."""
    model_config = ConfigDict(strict=False)
    passed: bool = Field(..., description="Whether the image passed quality checks")
    blur_score: float = Field(..., ge=0.0, description="Laplacian variance blur score")


class OrientationResult(BaseModel):
    """Output from orientation detection."""
    model_config = ConfigDict(strict=False)
    detected_angle: int = Field(..., description="Detected rotation angle (0, 90, 180, 270)")
    corrected: bool = Field(..., description="Whether the image was rotated to correct orientation")


class DetectionResult(BaseModel):
    """Output from object detection (YOLO or heuristic)."""
    model_config = ConfigDict(strict=False)
    document_detected: bool = Field(default=False)
    face_detected: bool = Field(default=False)
    text_block_detected: bool = Field(default=False)
    face_bbox: Optional[list[float]] = Field(default=None, description="[x1,y1,x2,y2] face bounding box")
    text_bbox: Optional[list[float]] = Field(default=None, description="[x1,y1,x2,y2] text region bbox")
    doc_bbox: Optional[list[float]] = Field(default=None, description="[x1,y1,x2,y2] document bbox")


class ClassificationResult(BaseModel):
    """Output from document classification."""
    model_config = ConfigDict(strict=False)
    document_type: DocumentType = Field(..., description="Predicted document type")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Classification confidence")
    method: str = Field(default="classifier", description="Detection method used (classifier, pattern, hybrid)")


class ExtractedFields(BaseModel):
    """Structured fields extracted from the document via OCR."""
    model_config = ConfigDict(strict=False)
    id_number: Optional[str] = Field(default=None, description="ID or passport number")
    name: Optional[str] = Field(default=None, description="Full name")
    nationality: Optional[str] = Field(default=None, description="Nationality")
    date_of_birth: Optional[str] = Field(default=None, description="Date of birth")
    sex: Optional[str] = Field(default=None, description="Sex/Gender")
    date_of_expiry: Optional[str] = Field(default=None, description="Expiry date")
    date_of_issue: Optional[str] = Field(default=None, description="Issue date")
    card_number: Optional[str] = Field(default=None, description="Card number (Emirates ID)")
    raw_text: Optional[str] = Field(default=None, description="Full raw OCR text")

    def count_found(self) -> int:
        """Count how many fields were successfully extracted (excluding raw_text)."""
        fields = [self.id_number, self.name, self.nationality, self.date_of_birth,
                  self.sex, self.date_of_expiry, self.date_of_issue]
        return sum(1 for f in fields if f is not None)


class MRZData(BaseModel):
    """Parsed Machine Readable Zone data."""
    model_config = ConfigDict(strict=False)
    mrz_type: Optional[str] = Field(default=None, description="TD1, TD2, or TD3")
    raw_lines: list[str] = Field(default_factory=list, description="Raw MRZ lines")
    document_number: Optional[str] = Field(default=None)
    date_of_birth: Optional[str] = Field(default=None)
    date_of_expiry: Optional[str] = Field(default=None)
    nationality: Optional[str] = Field(default=None)
    sex: Optional[str] = Field(default=None)
    surname: Optional[str] = Field(default=None)
    given_names: Optional[str] = Field(default=None)
    valid_checksums: bool = Field(default=False, description="Whether MRZ checksums are valid")


class ValidationResult(BaseModel):
    """Output from the validation engine."""
    model_config = ConfigDict(strict=False)
    is_valid: bool = Field(..., description="Whether document passed all validation checks")
    errors: list[str] = Field(default_factory=list, description="Critical validation errors")
    warnings: list[str] = Field(default_factory=list, description="Non-critical warnings")
    fields_extracted: int = Field(default=0, description="Number of fields successfully extracted")


class FaceMatchResult(BaseModel):
    """Output from face matching."""
    model_config = ConfigDict(strict=False)
    face_detected_doc: bool = Field(default=False, description="Face found in document")
    face_detected_selfie: bool = Field(default=False, description="Face found in selfie")
    similarity_score: float = Field(default=0.0, ge=0.0, le=1.0)
    is_match: bool = Field(default=False)


class LivenessResult(BaseModel):
    """Output from liveness detection."""
    model_config = ConfigDict(strict=False)
    is_live: bool = Field(default=False)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0, description="Confidence score")
    message: str = Field(default="")


class PipelineResult(BaseModel):
    """Complete output from the full KYC pipeline."""
    model_config = ConfigDict(strict=False)
    overall_result: VerificationStatus = Field(default=VerificationStatus.REVIEW)
    processing_time_ms: float = Field(default=0.0, ge=0.0)
    quality_gate: QualityResult = Field(default_factory=lambda: QualityResult(passed=False, blur_score=0.0))
    orientation: OrientationResult = Field(default_factory=lambda: OrientationResult(detected_angle=0, corrected=False))
    detection: DetectionResult = Field(default_factory=DetectionResult)
    classification: ClassificationResult = Field(default_factory=lambda: ClassificationResult(document_type=DocumentType.UNKNOWN, confidence=0.0))
    extracted_fields: ExtractedFields = Field(default_factory=ExtractedFields)
    mrz_data: MRZData = Field(default_factory=MRZData)
    validation: ValidationResult = Field(default_factory=lambda: ValidationResult(is_valid=False))
    face_match: Optional[FaceMatchResult] = Field(default=None)
    liveness: Optional[LivenessResult] = Field(default=None)


class TrainingConfig(BaseModel):
    """Configuration for model training."""
    model_config = ConfigDict(strict=False)
    model_name: str = Field(default="resnet18")
    learning_rate: float = Field(default=1e-3, gt=0.0)
    batch_size: int = Field(default=32, gt=0)
    num_epochs: int = Field(default=10, gt=0)
    device: str = Field(default="cpu")
    random_seed: int = Field(default=42)
    checkpoint_dir: str = Field(default="checkpoints")


class EvaluationMetrics(BaseModel):
    """Evaluation metrics for model performance."""
    model_config = ConfigDict(strict=False)
    accuracy: float = Field(..., ge=0.0, le=1.0)
    precision: float = Field(..., ge=0.0, le=1.0)
    recall: float = Field(..., ge=0.0, le=1.0)
    f1_score: float = Field(..., ge=0.0, le=1.0)
    inference_time_ms: float = Field(..., ge=0.0)
    throughput_fps: float = Field(..., ge=0.0)

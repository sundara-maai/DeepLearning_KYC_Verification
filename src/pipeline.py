"""
Unified KYC Pipeline Orchestrator.

Ties together all modules into a single end-to-end pipeline:
  Quality Gate → Orientation → Detection → Classification → OCR → MRZ → Validation → Face Match → Liveness

All data flows through Pydantic contracts. No raw strings.

Liveness strategy:
  - Primary: Dense Optical Flow (Farneback) — video-based, no training required
  - Fallback: Haar cascade challenge-response — when only a single selfie frame is available
  - The trained anti-spoofing CNN is available as a standalone demo in the UI but is NOT
    used in the pipeline (requires the NUAA dataset for training, which is unavailable).
"""

import time as _time
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torchvision.transforms as T

from src.config import get_settings
from src.models.classifier import HybridClassifier, create_model
from src.models.detector import DocumentDetector
from src.models.face_matcher import FaceMatcher
from src.models.liveness import LivenessDetector, QualityGate
from src.ocr_engine import OCRExtractor
from src.schemas.contracts import (
    DocumentType,
    ExtractedFields,
    MRZData,
    OrientationResult,
    PipelineResult,
    ValidationResult,
    VerificationStatus,
)
from src.utils.helpers import Timer, set_seed
from src.utils.logger import logger


class KYCPipeline:
    """End-to-end KYC document verification pipeline."""

    def __init__(
        self,
        classifier_weights: Optional[str] = None,
        yolo_weights: Optional[str] = None,
    ):
        self._settings = get_settings()
        set_seed(self._settings.random_seed)

        device_str = self._settings.inference_device
        self.device = torch.device(device_str)

        # --- Initialise sub-modules ---
        self.quality_gate = QualityGate()
        self.detector = DocumentDetector(yolo_weights_path=yolo_weights)
        self.ocr = OCRExtractor()
        self.liveness = LivenessDetector()

        # Classifier
        model = None
        if classifier_weights and Path(classifier_weights).exists():
            try:
                model = create_model(
                    self._settings.model_name,
                    num_classes=self._settings.num_classes,
                    pretrained=False,
                )
                ckpt = torch.load(classifier_weights, map_location=self.device, weights_only=True)
                state = ckpt.get("model_state_dict", ckpt)
                model.load_state_dict(state)
                logger.info(f"Loaded classifier weights from {classifier_weights}")
            except Exception as e:
                logger.warning(f"Failed to load classifier weights: {e}. Using pretrained.")
                model = create_model(self._settings.model_name, pretrained=True)
        else:
            model = create_model(self._settings.model_name, pretrained=True)

        self.classifier = HybridClassifier(model=model, device=device_str)

        # Face matcher
        self.face_matcher = FaceMatcher(device=device_str)

        # Image transform for classifier
        self._transform = T.Compose([
            T.ToPILImage(),
            T.Resize((self._settings.image_size, self._settings.image_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        logger.info("KYCPipeline initialised")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(
        self,
        image: np.ndarray,
        selfie: np.ndarray,
        video_frames: Optional[list[np.ndarray]] = None,
    ) -> PipelineResult:
        """
        Run the full KYC pipeline on a document image.

        Args:
            image: Document image as RGB numpy array.
            selfie: Selfie image as RGB numpy array (**mandatory** — face matching
                    is a core KYC requirement).
            video_frames: Optional list of RGB video frames for Optical Flow
                          liveness detection. If not provided, a single-frame
                          heuristic check is used as a fallback.

        Returns:
            PipelineResult with all sub-results.
        """
        result = PipelineResult()
        _start = _time.perf_counter()

        # 0. Selfie is mandatory — reject immediately if missing
        if selfie is None:
            result.overall_result = VerificationStatus.FAIL
            result.validation = ValidationResult(
                is_valid=False,
                errors=["Selfie is required for KYC verification (face matching + liveness)"],
            )
            result.processing_time_ms = round((_time.perf_counter() - _start) * 1000, 2)
            return result

        with Timer() as timer:
            # 1. Quality Gate
            result.quality_gate = self.quality_gate.check(image)
            if not result.quality_gate.passed:
                result.overall_result = VerificationStatus.FAIL
                result.validation = ValidationResult(
                    is_valid=False,
                    errors=["Image quality too low (blurry)"],
                )
                result.processing_time_ms = timer.elapsed_ms if hasattr(timer, "elapsed_ms") else 0
                return result

            # 2. Orientation (placeholder — returns 0 for now)
            result.orientation = OrientationResult(detected_angle=0, corrected=False)

            # 3. Object Detection
            result.detection = self.detector.detect(image)

            # 4. Classification (hybrid: pattern + CNN)
            pattern_result = self.ocr.detect_document_type(image)
            tensor = self._prepare_tensor(image)
            result.classification = self.classifier.classify(tensor, pattern_result)

            doc_type = result.classification.document_type
            logger.info(
                f"Classification: {doc_type.value} "
                f"(conf={result.classification.confidence:.2f}, method={result.classification.method})"
            )

            # 5. OCR Extraction + MRZ
            fields, mrz, raw_text = self.ocr.extract_fields(image, doc_type)
            result.extracted_fields = fields
            result.mrz_data = mrz

            # 6. Validation
            result.validation = self._validate(fields, mrz, doc_type)

            # 7. Face Matching (mandatory — selfie is always provided)
            result.face_match = self.face_matcher.match(
                image, selfie,
                face_bbox=result.detection.face_bbox,
            )

            # 8. Liveness Detection
            #    Primary: Optical Flow (video-based) — requires multiple frames
            #    Fallback: Haar cascade heuristic (single selfie frame)
            if video_frames and len(video_frames) >= 3:
                result.liveness = self.liveness.check_video(video_frames)
                logger.info(f"Liveness (Optical Flow): {result.liveness.message}")
            else:
                # Fallback: single-frame heuristic check on the selfie
                result.liveness = self.liveness.check(selfie, challenge="front")
                logger.info(f"Liveness (Heuristic fallback): {result.liveness.message}")

            # 9. Overall Decision
            result.overall_result = self._decide(result)

        result.processing_time_ms = round(timer.elapsed_ms, 2)
        logger.info(f"Pipeline completed in {result.processing_time_ms:.0f}ms → {result.overall_result.value}")
        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _prepare_tensor(self, image: np.ndarray) -> torch.Tensor:
        """Convert RGB numpy image to model-ready tensor (1, 3, H, W)."""
        tensor = self._transform(image)
        return tensor.unsqueeze(0)

    def _validate(
        self, fields: ExtractedFields, mrz: MRZData, doc_type: DocumentType,
    ) -> ValidationResult:
        """Run rule-based validation on extracted fields."""
        errors: list[str] = []
        warnings: list[str] = []
        n_fields = fields.count_found()

        # Minimum field count
        if doc_type == DocumentType.EMIRATES_ID:
            if n_fields < 3:
                errors.append(f"Only {n_fields} fields extracted (expected >=3 for Emirates ID)")
        elif doc_type == DocumentType.PASSPORT:
            if n_fields < 2:
                errors.append(f"Only {n_fields} fields extracted (expected >=2 for Passport)")

        # ID number format
        if fields.id_number and doc_type == DocumentType.EMIRATES_ID:
            import re
            if not re.match(r"784[-\s]?\d{4}[-\s]?\d{7}[-\s]?\d", fields.id_number):
                warnings.append(f"ID number format may be incorrect: {fields.id_number}")

        # Expiry check
        if fields.date_of_expiry:
            try:
                parts = fields.date_of_expiry.replace("-", "/").replace(".", "/").split("/")
                if len(parts) == 3:
                    day, month, year = int(parts[0]), int(parts[1]), int(parts[2])
                    if year < 100:
                        year += 2000
                    expiry_date = datetime(year, month, day)
                    if expiry_date < datetime.now():
                        errors.append(f"Document expired on {fields.date_of_expiry}")
                    else:
                        logger.info(f"Document valid until {fields.date_of_expiry}")
            except (ValueError, IndexError):
                warnings.append(f"Could not parse expiry date: {fields.date_of_expiry}")

        # MRZ cross-check
        if mrz.document_number and fields.id_number:
            mrz_num_clean = mrz.document_number.replace("-", "").replace(" ", "")
            field_num_clean = fields.id_number.replace("-", "").replace(" ", "")
            if mrz_num_clean not in field_num_clean and field_num_clean not in mrz_num_clean:
                warnings.append("MRZ document number does not match extracted ID number")

        is_valid = len(errors) == 0
        return ValidationResult(
            is_valid=is_valid,
            errors=errors,
            warnings=warnings,
            fields_extracted=n_fields,
        )

    def _decide(self, result: PipelineResult) -> VerificationStatus:
        """Make final pass/review/fail decision."""
        # Fail conditions
        if not result.quality_gate.passed:
            return VerificationStatus.FAIL
        if result.validation.errors:
            return VerificationStatus.FAIL

        # Face match: FAIL if selfie face not detected or faces don't match
        if result.face_match:
            if not result.face_match.face_detected_selfie:
                return VerificationStatus.FAIL
            if not result.face_match.is_match:
                return VerificationStatus.FAIL

        # Liveness: FAIL if detected as spoof
        if result.liveness and not result.liveness.is_live:
            return VerificationStatus.FAIL

        # Review conditions
        if result.classification.confidence < 0.5:
            return VerificationStatus.REVIEW
        if result.extracted_fields.count_found() < 2:
            return VerificationStatus.REVIEW
        if result.face_match and not result.face_match.face_detected_doc:
            return VerificationStatus.REVIEW
        if result.validation.warnings:
            return VerificationStatus.REVIEW

        return VerificationStatus.PASS

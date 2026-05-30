"""
Face Matching Module using FaceNet (InceptionResnetV1).

Pre-trained model (~23.5M params) — no fine-tuning needed for face embedding.
Compares document photo face with selfie face using cosine similarity.
"""

from typing import Optional

import numpy as np
import torch

from src.config import get_settings
from src.schemas.contracts import FaceMatchResult
from src.utils.logger import logger


class FaceMatcher:
    """Face matching using FaceNet embeddings and cosine similarity."""

    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device)
        self._model = None
        self._mtcnn = None
        self._settings = get_settings()
        self._load_model()

    def _load_model(self):
        """Lazy-load FaceNet model."""
        try:
            from facenet_pytorch import MTCNN, InceptionResnetV1
            self._mtcnn = MTCNN(
                image_size=160,
                margin=20,
                keep_all=False,
                device=self.device,
            )
            self._model = InceptionResnetV1(pretrained="vggface2").eval().to(self.device)
            logger.info("FaceNet (InceptionResnetV1) loaded successfully")
        except Exception as e:
            logger.warning(f"FaceNet loading failed: {e}. Face matching will be unavailable.")
            self._model = None
            self._mtcnn = None

    @property
    def is_available(self) -> bool:
        return self._model is not None

    def match(
        self,
        document_image: np.ndarray,
        selfie_image: Optional[np.ndarray] = None,
        face_bbox: Optional[list[float]] = None,
    ) -> FaceMatchResult:
        """
        Compare face in document with selfie.

        Args:
            document_image: Full document image (RGB).
            selfie_image: Selfie image (RGB) or None.
            face_bbox: Optional pre-detected face bbox [x1,y1,x2,y2].

        Returns:
            FaceMatchResult with similarity score and match decision.
        """
        if not self.is_available:
            return FaceMatchResult(
                face_detected_doc=False,
                face_detected_selfie=False,
                similarity_score=0.0,
                is_match=False,
            )

        # Extract face from document
        doc_embedding = self._get_embedding(document_image, face_bbox)
        face_detected_doc = doc_embedding is not None

        if selfie_image is None:
            return FaceMatchResult(
                face_detected_doc=face_detected_doc,
                face_detected_selfie=False,
                similarity_score=0.0,
                is_match=False,
            )

        # Extract face from selfie
        selfie_embedding = self._get_embedding(selfie_image)
        face_detected_selfie = selfie_embedding is not None

        if doc_embedding is None or selfie_embedding is None:
            return FaceMatchResult(
                face_detected_doc=face_detected_doc,
                face_detected_selfie=face_detected_selfie,
                similarity_score=0.0,
                is_match=False,
            )

        # Cosine similarity
        similarity = torch.nn.functional.cosine_similarity(
            doc_embedding, selfie_embedding,
        ).item()
        # Normalize to [0, 1]
        similarity = max(0.0, min(1.0, (similarity + 1.0) / 2.0))

        is_match = similarity >= self._settings.face_match_threshold

        logger.info(f"Face match score: {similarity:.4f} (threshold: {self._settings.face_match_threshold})")

        return FaceMatchResult(
            face_detected_doc=True,
            face_detected_selfie=True,
            similarity_score=round(similarity, 4),
            is_match=is_match,
        )

    def _get_embedding(
        self, image: np.ndarray, bbox: Optional[list[float]] = None,
    ) -> Optional[torch.Tensor]:
        """Extract face embedding from an image."""
        try:
            from PIL import Image

            # If bbox provided, crop the face region first
            if bbox is not None:
                x1, y1, x2, y2 = [int(c) for c in bbox]
                h, w = image.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                face_crop = image[y1:y2, x1:x2]
                if face_crop.size == 0:
                    face_crop = image
            else:
                face_crop = image

            pil_image = Image.fromarray(face_crop)

            # Detect and align face using MTCNN
            face_tensor = self._mtcnn(pil_image)
            if face_tensor is None:
                logger.debug("No face detected by MTCNN")
                return None

            face_tensor = face_tensor.unsqueeze(0).to(self.device)
            with torch.no_grad():
                embedding = self._model(face_tensor)
            return embedding

        except Exception as e:
            logger.warning(f"Face embedding extraction failed: {e}")
            return None

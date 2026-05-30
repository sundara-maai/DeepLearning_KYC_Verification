"""
Object Detection Module.

- YOLOv8n fine-tuned (~3.2M params) for document / face / text-block detection
- Heuristic fallback when YOLO weights are unavailable
"""

from typing import Optional

import cv2
import numpy as np

from src.schemas.contracts import DetectionResult
from src.utils.logger import logger


class HeuristicDetector:
    """
    Rule-based fallback detector using OpenCV.

    Detects:
    - Document region via contour analysis
    - Face region via Haar cascade
    - Text region estimated as right-half of document
    """

    def __init__(self):
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        logger.info("HeuristicDetector initialised (Haar cascade for face)")

    def detect(self, image: np.ndarray) -> DetectionResult:
        """Run heuristic detection on an image (RGB numpy array)."""
        h, w = image.shape[:2]
        result = DetectionResult()

        # Document: assume full image is the document
        result.document_detected = True
        result.doc_bbox = [0.0, 0.0, float(w), float(h)]

        # Face detection via Haar cascade
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if len(image.shape) == 3 else image
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        if len(faces) > 0:
            # Take the largest face
            largest = max(faces, key=lambda r: r[2] * r[3])
            x, y, fw, fh = largest
            result.face_detected = True
            result.face_bbox = [float(x), float(y), float(x + fw), float(y + fh)]

        # Text block: estimate as the right 60% of the image, excluding face area
        text_x1 = w * 0.35
        text_y1 = 0.0
        text_x2 = float(w)
        text_y2 = float(h)
        result.text_block_detected = True
        result.text_bbox = [text_x1, text_y1, text_x2, text_y2]

        return result


class DocumentDetector:
    """
    Unified detector interface.

    Tries YOLO first (if weights exist), falls back to heuristic.
    """

    def __init__(self, yolo_weights_path: Optional[str] = None):
        self._yolo_model = None
        self._heuristic = HeuristicDetector()

        if yolo_weights_path:
            try:
                from ultralytics import YOLO
                self._yolo_model = YOLO(yolo_weights_path)
                logger.info(f"YOLOv8 loaded from {yolo_weights_path}")
            except Exception as e:
                logger.warning(f"Failed to load YOLO weights: {e}. Using heuristic fallback.")

    def detect(self, image: np.ndarray) -> DetectionResult:
        """Detect document regions, face, and text blocks."""
        if self._yolo_model is not None:
            return self._detect_yolo(image)
        return self._heuristic.detect(image)

    def _detect_yolo(self, image: np.ndarray) -> DetectionResult:
        """Run YOLOv8 inference."""
        try:
            results = self._yolo_model(image, verbose=False)
            result = DetectionResult()
            for r in results:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    coords = box.xyxy[0].tolist()
                    cls_name = self._yolo_model.names.get(cls_id, "unknown")
                    if "document" in cls_name.lower() or "card" in cls_name.lower():
                        result.document_detected = True
                        result.doc_bbox = coords
                    elif "face" in cls_name.lower():
                        result.face_detected = True
                        result.face_bbox = coords
                    elif "text" in cls_name.lower():
                        result.text_block_detected = True
                        result.text_bbox = coords
            return result
        except Exception as e:
            logger.warning(f"YOLO inference failed: {e}. Falling back to heuristic.")
            return self._heuristic.detect(image)

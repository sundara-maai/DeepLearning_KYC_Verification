"""Tests for OCR engine components."""

import numpy as np

from src.ocr_engine import MRZParser, OCRPreprocessor, PatternDetector
from src.schemas.contracts import DocumentType


class TestPatternDetector:
    """Tests for pattern-based document type detection."""

    def test_emirates_id_detection(self):
        text = "United Arab Emirates\nID Number: 784-1234-5678901-2\nIdentity Card"
        det = PatternDetector()
        result = det.detect(text)
        assert result is not None
        assert result.document_type == DocumentType.EMIRATES_ID

    def test_passport_detection(self):
        text = "PASSPORT\nP<IND\nRepublic of India"
        det = PatternDetector()
        result = det.detect(text)
        assert result is not None
        assert result.document_type == DocumentType.PASSPORT

    def test_unknown_text(self):
        text = "random text with no document markers"
        det = PatternDetector()
        result = det.detect(text)
        assert result is None


class TestMRZParser:
    """Tests for MRZ parsing."""

    def test_td3_parse(self):
        parser = MRZParser()
        lines = [
            "P<INDPERSON<<SAMPLE<<<<<<<<<<<<<<<<<<<<<<<<",
            "J12345678<0IND9005101M3005101<<<<<<<<<<<<<<0",
        ]
        raw = "\n".join(lines)
        result = parser.parse(raw)
        assert result.mrz_type == "TD3"
        assert result.surname is not None

    def test_no_mrz(self):
        parser = MRZParser()
        result = parser.parse("This is just normal text with no MRZ")
        assert result.mrz_type is None
        assert len(result.raw_lines) == 0


class TestOCRPreprocessor:
    """Tests for image preprocessing."""

    def test_emirates_id_preprocess(self):
        img = np.random.randint(0, 255, (400, 640, 3), dtype=np.uint8)
        proc = OCRPreprocessor()
        result = proc.preprocess(img, DocumentType.EMIRATES_ID)
        assert result.shape[:2] == (400, 640)
        assert len(result.shape) == 2  # Should be grayscale

    def test_passport_preprocess(self):
        img = np.random.randint(0, 255, (500, 700, 3), dtype=np.uint8)
        proc = OCRPreprocessor()
        result = proc.preprocess(img, DocumentType.PASSPORT)
        assert result.shape[:2] == (500, 700)

    def test_mrz_preprocess(self):
        img = np.random.randint(0, 255, (500, 700, 3), dtype=np.uint8)
        proc = OCRPreprocessor()
        result = proc.preprocess_for_mrz(img)
        assert result.shape[1] == 700  # Width preserved
        assert result.shape[0] < 500   # Only bottom portion

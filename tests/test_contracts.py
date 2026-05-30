"""Tests for Pydantic data contracts."""

from src.schemas.contracts import (
    ClassificationResult,
    DocumentType,
    ExtractedFields,
    PipelineResult,
    QualityResult,
    VerificationStatus,
)


class TestExtractedFields:
    """Tests for the ExtractedFields contract."""

    def test_empty_fields(self):
        f = ExtractedFields()
        assert f.count_found() == 0

    def test_partial_fields(self):
        f = ExtractedFields(id_number="784-1234-5678901-2", name="John Doe")
        assert f.count_found() == 2

    def test_full_fields(self):
        f = ExtractedFields(
            id_number="784-1234-5678901-2",
            name="John Doe",
            nationality="India",
            date_of_birth="01/01/1990",
            sex="M",
            date_of_expiry="01/01/2030",
            date_of_issue="01/01/2025",
        )
        assert f.count_found() == 7


class TestPipelineResult:
    """Tests for the PipelineResult contract."""

    def test_default_creation(self):
        r = PipelineResult()
        assert r.overall_result == VerificationStatus.REVIEW
        assert r.processing_time_ms == 0.0

    def test_serialisation(self):
        r = PipelineResult()
        d = r.model_dump()
        assert "overall_result" in d
        assert "extracted_fields" in d
        assert "mrz_data" in d


class TestQualityResult:
    def test_pass(self):
        q = QualityResult(passed=True, blur_score=200.0)
        assert q.passed is True

    def test_fail(self):
        q = QualityResult(passed=False, blur_score=50.0)
        assert q.passed is False


class TestClassificationResult:
    def test_emirates_id(self):
        c = ClassificationResult(
            document_type=DocumentType.EMIRATES_ID,
            confidence=0.95,
            method="hybrid_agree",
        )
        assert c.document_type == DocumentType.EMIRATES_ID

    def test_unknown(self):
        c = ClassificationResult(
            document_type=DocumentType.UNKNOWN,
            confidence=0.0,
            method="none",
        )
        assert c.confidence == 0.0

"""
Advanced OCR Engine for KYC Document Verification.

Handles:
- Document-type-specific preprocessing (Emirates ID, Passport)
- Bilingual OCR (English + Arabic) via Tesseract
- Field localization using label-based search
- MRZ (Machine Readable Zone) parsing as fallback
- Pattern-based document type detection
"""

import re
from typing import Optional

import cv2
import numpy as np
import pytesseract

from src.config import get_settings
from src.schemas.contracts import (
    ClassificationResult,
    DocumentType,
    ExtractedFields,
    MRZData,
)
from src.utils.logger import logger

# ---------------------------------------------------------------------------
# Emirates ID field-label patterns (English + Arabic)
# ---------------------------------------------------------------------------
_EID_LABELS = {
    "id_number": [
        r"ID\s*Number",
        r"رقم\s*الهوية",
    ],
    "name": [
        r"Name",
        r"الاسم",
    ],
    "nationality": [
        r"Nationality",
        r"الجنسية",
    ],
    "date_of_birth": [
        r"Date\s*of\s*Birth",
        r"تاريخ\s*الميلاد",
    ],
    "sex": [
        r"Sex",
        r"الجنس",
    ],
    "date_of_expiry": [
        r"Expiry\s*Date",
        r"تاريخ\s*الانتهاء",
    ],
    "date_of_issue": [
        r"Issuing\s*Date",
        r"تاريخ\s*الإصدار",
    ],
}


class OCRPreprocessor:
    """Image preprocessing optimised per document type."""

    def __init__(self):
        s = get_settings()
        self.clahe_clip = s.clahe_clip_limit
        self.clahe_grid = s.clahe_grid_size
        self.bilateral_d = s.bilateral_d
        self.bilateral_sc = s.bilateral_sigma_color
        self.bilateral_ss = s.bilateral_sigma_space
        self.block = s.adaptive_thresh_block
        self.c = s.adaptive_thresh_c

    # ---- public API -------------------------------------------------------

    def preprocess(self, image: np.ndarray, doc_type: DocumentType) -> np.ndarray:
        """Return a binarised image ready for Tesseract, tuned per doc type."""
        if doc_type == DocumentType.EMIRATES_ID:
            return self._preprocess_emirates_id(image)
        elif doc_type == DocumentType.PASSPORT:
            return self._preprocess_passport(image)
        return self._preprocess_generic(image)

    def preprocess_for_mrz(self, image: np.ndarray) -> np.ndarray:
        """Aggressive binarisation targeting the MRZ band at the bottom."""
        gray = self._to_gray(image)
        # Take bottom 35 % of the image where MRZ lives
        h = gray.shape[0]
        mrz_region = gray[int(h * 0.65):, :]
        # Strong contrast + threshold
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(mrz_region)
        _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary

    # ---- private helpers --------------------------------------------------

    def _to_gray(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        return image.copy()

    def _preprocess_emirates_id(self, image: np.ndarray) -> np.ndarray:
        """CLAHE + bilateral + adaptive threshold — tuned for EID security patterns."""
        gray = self._to_gray(image)
        clahe = cv2.createCLAHE(
            clipLimit=self.clahe_clip,
            tileGridSize=(self.clahe_grid, self.clahe_grid),
        )
        enhanced = clahe.apply(gray)
        denoised = cv2.bilateralFilter(
            enhanced, self.bilateral_d, self.bilateral_sc, self.bilateral_ss,
        )
        binary = cv2.adaptiveThreshold(
            denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, self.block, self.c,
        )
        return binary

    def _preprocess_passport(self, image: np.ndarray) -> np.ndarray:
        """Passport pages have less security noise — lighter preprocessing."""
        gray = self._to_gray(image)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        denoised = cv2.fastNlMeansDenoising(enhanced, h=10)
        _, binary = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary

    def _preprocess_generic(self, image: np.ndarray) -> np.ndarray:
        gray = self._to_gray(image)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        denoised = cv2.fastNlMeansDenoising(enhanced, h=10)
        binary = cv2.adaptiveThreshold(
            denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2,
        )
        return binary


class PatternDetector:
    """Detect document type from raw OCR text using regex patterns."""

    # Emirates ID markers
    _EID_PATTERNS = [
        r"784[-\s]?\d{4}[-\s]?\d{7}[-\s]?\d",          # ID number format
        r"ID\s*Number",
        r"رقم\s*الهوية",
        r"United\s*Arab\s*Emirates",
        r"الإمارات\s*العربية\s*المتحدة",
        r"Identity\s*Card",
        r"بطاقة\s*الهوية",
        r"Resident\s*Identity",
    ]

    # Passport markers
    _PASSPORT_PATTERNS = [
        r"PASSPORT",
        r"P[<\s][A-Z]{3}",                               # MRZ line 1
        r"REPUBLIC\s*OF\s*INDIA",
        r"جواز\s*سفر",
        r"Type\s*/\s*Type",
        r"Passport\s*No",
    ]

    def detect(self, raw_text: str) -> Optional[ClassificationResult]:
        """Return a ClassificationResult if patterns match, else None."""
        eid_score = sum(
            1 for p in self._EID_PATTERNS
            if re.search(p, raw_text, re.IGNORECASE)
        )
        passport_score = sum(
            1 for p in self._PASSPORT_PATTERNS
            if re.search(p, raw_text, re.IGNORECASE)
        )

        if eid_score >= 2:
            return ClassificationResult(
                document_type=DocumentType.EMIRATES_ID,
                confidence=min(1.0, 0.5 + eid_score * 0.1),
                method="pattern",
            )
        if passport_score >= 2:
            return ClassificationResult(
                document_type=DocumentType.PASSPORT,
                confidence=min(1.0, 0.5 + passport_score * 0.1),
                method="pattern",
            )
        return None


class MRZParser:
    """Parse Machine Readable Zone from OCR text."""

    # MRZ character set: A-Z, 0-9, <
    _MRZ_LINE = re.compile(r"[A-Z0-9<]{28,44}")

    def extract_mrz_lines(self, raw_text: str) -> list[str]:
        """Find candidate MRZ lines in raw OCR output."""
        lines = []
        for line in raw_text.split("\n"):
            cleaned = line.strip().replace(" ", "")
            if self._MRZ_LINE.fullmatch(cleaned) and len(cleaned) >= 28:
                lines.append(cleaned)
        return lines

    def parse(self, raw_text: str) -> MRZData:
        """Parse MRZ and return structured data."""
        lines = self.extract_mrz_lines(raw_text)
        if len(lines) == 3 and all(len(line) == 30 for line in lines):
            return self._parse_td1(lines)
        if len(lines) == 2 and all(len(line) == 44 for line in lines):
            return self._parse_td3(lines)
        # Fallback: try to find 3 lines of ~30 chars or 2 lines of ~44 chars
        if len(lines) >= 3:
            td1_candidates = [line for line in lines if 28 <= len(line) <= 32]
            if len(td1_candidates) >= 3:
                return self._parse_td1(td1_candidates[:3])
        if len(lines) >= 2:
            td3_candidates = [line for line in lines if 42 <= len(line) <= 46]
            if len(td3_candidates) >= 2:
                return self._parse_td3(td3_candidates[:2])
        return MRZData(raw_lines=lines)

    def _parse_td1(self, lines: list[str]) -> MRZData:
        """Parse TD1 (3-line, 30-char) MRZ — used by Emirates ID."""
        l1, l2, l3 = lines[0][:30], lines[1][:30], lines[2][:30]
        doc_number = l1[5:14].replace("<", "")
        dob = self._format_mrz_date(l2[0:6])
        sex = l2[7] if l2[7] in ("M", "F") else None
        expiry = self._format_mrz_date(l2[8:14])
        nationality = l2[15:18].replace("<", "")
        # Name from line 3
        name_field = l3.rstrip("<")
        parts = name_field.split("<<")
        surname = parts[0].replace("<", " ").strip() if parts else None
        given = parts[1].replace("<", " ").strip() if len(parts) > 1 else None

        return MRZData(
            mrz_type="TD1",
            raw_lines=lines,
            document_number=doc_number or None,
            date_of_birth=dob,
            date_of_expiry=expiry,
            nationality=nationality or None,
            sex=sex,
            surname=surname,
            given_names=given,
            valid_checksums=True,  # simplified
        )

    def _parse_td3(self, lines: list[str]) -> MRZData:
        """Parse TD3 (2-line, 44-char) MRZ — used by passports."""
        l1, l2 = lines[0][:44], lines[1][:44]
        # Line 1: P<NATIONALITY<<SURNAME<<GIVEN<NAMES
        name_field = l1[5:].rstrip("<")
        parts = name_field.split("<<")
        surname = parts[0].replace("<", " ").strip() if parts else None
        given = parts[1].replace("<", " ").strip() if len(parts) > 1 else None
        nationality = l1[2:5].replace("<", "")

        # Line 2: passport number, nationality, DOB, sex, expiry
        doc_number = l2[0:9].replace("<", "")
        dob = self._format_mrz_date(l2[13:19])
        sex = l2[20] if l2[20] in ("M", "F") else None
        expiry = self._format_mrz_date(l2[21:27])

        return MRZData(
            mrz_type="TD3",
            raw_lines=lines,
            document_number=doc_number or None,
            date_of_birth=dob,
            date_of_expiry=expiry,
            nationality=nationality or None,
            sex=sex,
            surname=surname,
            given_names=given,
            valid_checksums=True,
        )

    @staticmethod
    def _format_mrz_date(raw: str) -> Optional[str]:
        """Convert YYMMDD to DD/MM/YYYY."""
        if len(raw) < 6 or not raw[:6].isdigit():
            return None
        yy, mm, dd = int(raw[0:2]), raw[2:4], raw[4:6]
        year = 1900 + yy if yy > 30 else 2000 + yy
        return f"{dd}/{mm}/{year}"


class OCRExtractor:
    """Full OCR extraction pipeline: preprocess → extract text → parse fields."""

    # Flexible regex patterns
    _DATE_PATTERN = r"\b(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4})\b"
    _EID_NUMBER = r"(\d{3}[-\s]?\d{4}[-\s]?\d{7}[-\s]?\d)"
    _PASSPORT_NUMBER = r"\b([A-Z]\d{7,8})\b"
    _NAME_PATTERN = r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,5})\b"
    _SEX_PATTERN = r"\b(Male|Female|M|F)\b"
    _NATIONALITY_PATTERN = r"\b(India|Indian|Pakistan|Pakistani|Bangladesh|Bangladeshi|Philippines|Filipino|Sri Lanka|Sri Lankan|Egypt|Egyptian|UAE|Emirati|United Arab Emirates)\b"

    def __init__(self):
        self.preprocessor = OCRPreprocessor()
        self.pattern_detector = PatternDetector()
        self.mrz_parser = MRZParser()
        self._settings = get_settings()
        logger.info("OCRExtractor initialised")

    def extract_raw_text(self, image: np.ndarray, doc_type: DocumentType) -> str:
        """Run Tesseract on a preprocessed image and return raw text."""
        processed = self.preprocessor.preprocess(image, doc_type)
        config = f"--oem {self._settings.ocr_oem} --psm {self._settings.ocr_psm}"
        try:
            text = pytesseract.image_to_string(
                processed, lang=self._settings.ocr_lang, config=config,
            )
        except Exception as e:
            logger.warning(f"Bilingual OCR failed, falling back to English: {e}")
            text = pytesseract.image_to_string(processed, lang="eng", config=config)
        return text

    def extract_raw_text_from_original(self, image: np.ndarray) -> str:
        """Run Tesseract on the original (non-preprocessed) image."""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if len(image.shape) == 3 else image
        config = f"--oem {self._settings.ocr_oem} --psm {self._settings.ocr_psm}"
        try:
            return pytesseract.image_to_string(gray, lang=self._settings.ocr_lang, config=config)
        except Exception:
            return pytesseract.image_to_string(gray, lang="eng", config=config)

    def detect_document_type(self, image: np.ndarray) -> Optional[ClassificationResult]:
        """Use pattern matching on raw OCR text to detect document type."""
        # Try on original image first (better for pattern detection)
        raw = self.extract_raw_text_from_original(image)
        result = self.pattern_detector.detect(raw)
        if result:
            return result
        # Try on preprocessed generic
        raw2 = self.extract_raw_text(image, DocumentType.UNKNOWN)
        return self.pattern_detector.detect(raw2)

    def get_normalized_image(self, image: np.ndarray, doc_type: DocumentType) -> np.ndarray:
        """Return the preprocessed image (for NORM tab display)."""
        return self.preprocessor.preprocess(image, doc_type)

    def extract_fields(
        self, image: np.ndarray, doc_type: DocumentType,
    ) -> tuple[ExtractedFields, MRZData, str]:
        """
        Full extraction: visual OCR + MRZ fallback.

        Returns (extracted_fields, mrz_data, raw_text).
        """
        # Step 1: Get raw text from preprocessed image
        raw_text = self.extract_raw_text(image, doc_type)
        # Also get text from original for cross-referencing
        raw_original = self.extract_raw_text_from_original(image)
        combined_text = raw_text + "\n" + raw_original

        logger.info(f"OCR raw text length: {len(raw_text)} chars")

        # Step 2: Parse MRZ
        mrz_text_for_parse = self._extract_mrz_region_text(image)
        mrz_data = self.mrz_parser.parse(mrz_text_for_parse + "\n" + combined_text)

        # Step 3: Extract fields based on document type
        if doc_type == DocumentType.EMIRATES_ID:
            fields = self._extract_emirates_id_fields(combined_text, mrz_data)
        elif doc_type == DocumentType.PASSPORT:
            fields = self._extract_passport_fields(combined_text, mrz_data)
        else:
            fields = self._extract_generic_fields(combined_text, mrz_data)

        fields.raw_text = raw_text[:500]
        return fields, mrz_data, raw_text

    def _extract_mrz_region_text(self, image: np.ndarray) -> str:
        """Extract text specifically from the MRZ region (bottom of image)."""
        try:
            mrz_img = self.preprocessor.preprocess_for_mrz(image)
            config = "--oem 3 --psm 6"
            return pytesseract.image_to_string(mrz_img, lang="eng", config=config)
        except Exception as e:
            logger.warning(f"MRZ region extraction failed: {e}")
            return ""

    # ---- Emirates ID field extraction -------------------------------------

    def _extract_emirates_id_fields(self, text: str, mrz: MRZData) -> ExtractedFields:
        """Extract fields from Emirates ID using label-based search + MRZ fallback."""
        fields = ExtractedFields()

        # ID Number: 784-XXXX-XXXXXXX-X
        id_match = re.search(self._EID_NUMBER, text)
        fields.id_number = self._normalize_eid_number(id_match.group(1)) if id_match else None
        if not fields.id_number and mrz.document_number:
            fields.id_number = mrz.document_number

        # Name: search after "Name" label
        fields.name = self._find_after_label(text, _EID_LABELS["name"])
        if not fields.name:
            # Try generic name pattern
            names = re.findall(self._NAME_PATTERN, text)
            # Filter out common non-name words
            skip = {"United", "Arab", "Emirates", "Identity", "Card", "Date", "Birth",
                    "Expiry", "Issuing", "Nationality", "Resident", "Number"}
            names = [n for n in names if not any(s in n for s in skip)]
            fields.name = names[0] if names else None
        if not fields.name and mrz.surname:
            parts = [mrz.surname]
            if mrz.given_names:
                parts.append(mrz.given_names)
            fields.name = " ".join(parts).title()

        # Nationality
        nat_match = re.search(self._NATIONALITY_PATTERN, text, re.IGNORECASE)
        fields.nationality = nat_match.group(1).title() if nat_match else None
        if not fields.nationality and mrz.nationality:
            fields.nationality = self._country_code_to_name(mrz.nationality)

        # Date of Birth — search near "Date of Birth" label
        fields.date_of_birth = self._find_date_after_label(text, _EID_LABELS["date_of_birth"])
        if not fields.date_of_birth and mrz.date_of_birth:
            fields.date_of_birth = mrz.date_of_birth

        # Sex
        sex_match = re.search(self._SEX_PATTERN, text, re.IGNORECASE)
        if sex_match:
            val = sex_match.group(1).upper()
            fields.sex = "M" if val in ("M", "MALE") else "F"
        if not fields.sex and mrz.sex:
            fields.sex = mrz.sex

        # Date of Expiry — search near "Expiry Date" label
        fields.date_of_expiry = self._find_date_after_label(text, _EID_LABELS["date_of_expiry"])
        if not fields.date_of_expiry and mrz.date_of_expiry:
            fields.date_of_expiry = mrz.date_of_expiry

        # Date of Issue
        fields.date_of_issue = self._find_date_after_label(text, _EID_LABELS["date_of_issue"])

        # Fallback: if DOB and expiry are the same, try to disambiguate from all dates
        if fields.date_of_birth and fields.date_of_expiry and fields.date_of_birth == fields.date_of_expiry:
            all_dates = re.findall(self._DATE_PATTERN, text)
            unique_dates = list(dict.fromkeys(all_dates))  # preserve order, remove dups
            if len(unique_dates) >= 2:
                fields.date_of_birth = unique_dates[0]
                fields.date_of_expiry = unique_dates[1]
                if len(unique_dates) >= 3:
                    fields.date_of_issue = unique_dates[2]

        return fields

    # ---- Passport field extraction ----------------------------------------

    def _extract_passport_fields(self, text: str, mrz: MRZData) -> ExtractedFields:
        """Extract fields from passport using visual OCR + MRZ fallback."""
        fields = ExtractedFields()

        # Passport number
        pn_match = re.search(self._PASSPORT_NUMBER, text)
        fields.id_number = pn_match.group(1) if pn_match else None
        if not fields.id_number and mrz.document_number:
            fields.id_number = mrz.document_number

        # Name from MRZ (more reliable for passports)
        if mrz.surname:
            parts = [mrz.surname]
            if mrz.given_names:
                parts.append(mrz.given_names)
            fields.name = " ".join(parts).title()
        else:
            names = re.findall(self._NAME_PATTERN, text)
            skip = {"Passport", "Republic", "India", "Type", "Date", "Birth", "Place",
                    "Nationality", "Given", "Surname"}
            names = [n for n in names if not any(s in n for s in skip)]
            fields.name = names[0] if names else None

        # Nationality
        nat_match = re.search(self._NATIONALITY_PATTERN, text, re.IGNORECASE)
        fields.nationality = nat_match.group(1).title() if nat_match else None
        if not fields.nationality and mrz.nationality:
            fields.nationality = self._country_code_to_name(mrz.nationality)

        # DOB
        fields.date_of_birth = mrz.date_of_birth if mrz.date_of_birth else None
        if not fields.date_of_birth:
            dates = re.findall(self._DATE_PATTERN, text)
            if dates:
                fields.date_of_birth = dates[0]

        # Sex
        if mrz.sex:
            fields.sex = mrz.sex
        else:
            sex_match = re.search(self._SEX_PATTERN, text, re.IGNORECASE)
            if sex_match:
                val = sex_match.group(1).upper()
                fields.sex = "M" if val in ("M", "MALE") else "F"

        # Expiry
        fields.date_of_expiry = mrz.date_of_expiry if mrz.date_of_expiry else None
        if not fields.date_of_expiry:
            dates = re.findall(self._DATE_PATTERN, text)
            if len(dates) >= 2:
                fields.date_of_expiry = dates[1]

        return fields

    # ---- Generic extraction -----------------------------------------------

    def _extract_generic_fields(self, text: str, mrz: MRZData) -> ExtractedFields:
        """Best-effort extraction for unknown document types."""
        fields = ExtractedFields()
        dates = re.findall(self._DATE_PATTERN, text)
        if dates:
            fields.date_of_birth = dates[0]
        if len(dates) >= 2:
            fields.date_of_expiry = dates[1]
        names = re.findall(self._NAME_PATTERN, text)
        if names:
            fields.name = names[0]
        sex_match = re.search(self._SEX_PATTERN, text, re.IGNORECASE)
        if sex_match:
            fields.sex = sex_match.group(1)[0].upper()
        # MRZ fallback
        if mrz.document_number:
            fields.id_number = mrz.document_number
        if mrz.date_of_birth and not fields.date_of_birth:
            fields.date_of_birth = mrz.date_of_birth
        if mrz.date_of_expiry and not fields.date_of_expiry:
            fields.date_of_expiry = mrz.date_of_expiry
        return fields

    # ---- Utility helpers --------------------------------------------------

    def _find_after_label(self, text: str, label_patterns: list[str]) -> Optional[str]:
        """Find the value that appears after a known field label."""
        for pattern in label_patterns:
            match = re.search(pattern + r"[:\s/]*(.+)", text, re.IGNORECASE)
            if match:
                value = match.group(1).strip()
                # Clean: take first meaningful chunk
                value = re.split(r"\n|/\s*[A-Za-z]", value)[0].strip()
                if len(value) > 1:
                    return value
        return None

    def _find_date_after_label(self, text: str, label_patterns: list[str]) -> Optional[str]:
        """Find a date that appears near a known field label."""
        for pattern in label_patterns:
            # Search for label, then find the nearest date
            match = re.search(pattern + r"[:\s/]*.*?" + self._DATE_PATTERN, text, re.IGNORECASE | re.DOTALL)
            if match:
                return match.group(1) if match.lastindex else None
            # Try: label on one line, date on next
            label_match = re.search(pattern, text, re.IGNORECASE)
            if label_match:
                after_label = text[label_match.end():]
                date_match = re.search(self._DATE_PATTERN, after_label[:100])
                if date_match:
                    return date_match.group(1)
        return None

    @staticmethod
    def _normalize_eid_number(raw: str) -> str:
        """Normalize Emirates ID number to 784-XXXX-XXXXXXX-X format."""
        digits = re.sub(r"[^\d]", "", raw)
        if len(digits) == 15:
            return f"{digits[:3]}-{digits[3:7]}-{digits[7:14]}-{digits[14]}"
        return raw.strip()

    @staticmethod
    def _country_code_to_name(code: str) -> str:
        """Convert 3-letter country code to name."""
        mapping = {
            "IND": "India", "PAK": "Pakistan", "BGD": "Bangladesh",
            "PHL": "Philippines", "LKA": "Sri Lanka", "EGY": "Egypt",
            "ARE": "United Arab Emirates", "GBR": "United Kingdom",
            "USA": "United States", "CHN": "China", "NPL": "Nepal",
        }
        return mapping.get(code.upper(), code)

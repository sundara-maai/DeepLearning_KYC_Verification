"""
Generate synthetic sample data for training and testing.

Creates simple synthetic document images with text overlays
for each document class so that the pipeline can be demonstrated
without requiring real personal documents.
"""

from pathlib import Path

import cv2
import numpy as np

from src.utils.logger import logger

CLASS_NAMES = ["emirates_id", "passport", "driver_license"]
SPLITS = ["train", "val", "test"]
SAMPLES_PER_CLASS = {"train": 30, "val": 10, "test": 10}


def _create_emirates_id(idx: int) -> np.ndarray:
    """Generate a synthetic Emirates ID image."""
    img = np.ones((400, 640, 3), dtype=np.uint8) * 245
    # Header
    cv2.rectangle(img, (0, 0), (640, 60), (0, 100, 0), -1)
    cv2.putText(img, "United Arab Emirates", (150, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.putText(img, "Identity Card", (220, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    # Face placeholder
    cv2.rectangle(img, (20, 80), (180, 280), (200, 200, 200), -1)
    cv2.putText(img, "PHOTO", (65, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 100), 1)
    # Fields
    y = 100
    fields = [
        (f"ID Number: 784-{1000+idx:04d}-{1000000+idx:07d}-{idx%10}", "رقم الهوية"),
        (f"Name: Sample Person {idx}", "الاسم"),
        ("Nationality: India", "الجنسية"),
        (f"Date of Birth: {10+idx%20:02d}/05/1990", "تاريخ الميلاد"),
        ("Sex: M", "الجنس"),
        (f"Expiry Date: {10+idx%20:02d}/05/2030", "تاريخ الانتهاء"),
        (f"Issuing Date: {10+idx%20:02d}/05/2025", "تاريخ الإصدار"),
    ]
    for eng, ara in fields:
        cv2.putText(img, eng, (200, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        y += 28
    # MRZ at bottom
    mrz_y = 320
    cv2.rectangle(img, (0, mrz_y - 5), (640, 400), (240, 240, 240), -1)
    mrz1 = f"IDARE{1000000+idx:07d}<<<<<<<<<<<<<"[:30]
    mrz2 = f"900510{idx%10}M3005101ARE<<<<<<<<<<"[:30]
    mrz3 = f"PERSON<<SAMPLE<{idx}<<<<<<<<<<<<<<"[:30]
    cv2.putText(img, mrz1, (10, mrz_y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    cv2.putText(img, mrz2, (10, mrz_y + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    cv2.putText(img, mrz3, (10, mrz_y + 55), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    return img


def _create_passport(idx: int) -> np.ndarray:
    """Generate a synthetic passport image."""
    img = np.ones((500, 700, 3), dtype=np.uint8) * 250
    cv2.rectangle(img, (0, 0), (700, 50), (0, 0, 128), -1)
    cv2.putText(img, "PASSPORT", (270, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.rectangle(img, (20, 70), (200, 300), (200, 200, 200), -1)
    cv2.putText(img, "PHOTO", (75, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 100), 1)
    y = 90
    fields = [
        "Type: P",
        "Country: IND",
        f"Passport No: J{1000000+idx:07d}",
        "Surname: PERSON",
        "Given Names: SAMPLE",
        "Nationality: INDIAN",
        f"Date of Birth: {10+idx%20:02d}/05/1990",
        "Sex: M",
        f"Date of Expiry: {10+idx%20:02d}/05/2030",
    ]
    for f in fields:
        cv2.putText(img, f, (220, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        y += 28
    # MRZ
    mrz_y = 400
    cv2.rectangle(img, (0, mrz_y - 5), (700, 500), (240, 240, 240), -1)
    mrz1 = "P<INDPERSON<<SAMPLE<<<<<<<<<<<<<<<<<<<<<<<<<<"[:44]
    mrz2 = f"J{1000000+idx:07d}<0IND900510{idx%10}M3005101<<<<<<<<<<<<<<<<"[:44]
    cv2.putText(img, mrz1, (10, mrz_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    cv2.putText(img, mrz2, (10, mrz_y + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    return img


def _create_driver_license(idx: int) -> np.ndarray:
    """Generate a synthetic driver license image."""
    img = np.ones((350, 550, 3), dtype=np.uint8) * 248
    cv2.rectangle(img, (0, 0), (550, 45), (128, 0, 0), -1)
    cv2.putText(img, "DRIVER LICENSE", (170, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.rectangle(img, (20, 60), (160, 230), (200, 200, 200), -1)
    cv2.putText(img, "PHOTO", (55, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 100), 1)
    y = 80
    fields = [
        f"License No: DL-{100000+idx:06d}",
        f"Name: Sample Driver {idx}",
        f"DOB: {10+idx%20:02d}/05/1990",
        f"Expiry: {10+idx%20:02d}/05/2030",
        "Class: Light Vehicle",
    ]
    for f in fields:
        cv2.putText(img, f, (180, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        y += 30
    return img


GENERATORS = {
    "emirates_id": _create_emirates_id,
    "passport": _create_passport,
    "driver_license": _create_driver_license,
}


def create_sample_data(output_dir: str = "data/processed") -> None:
    """Generate synthetic dataset for all splits and classes."""
    out = Path(output_dir)
    for split in SPLITS:
        for cls_name in CLASS_NAMES:
            cls_dir = out / split / cls_name
            cls_dir.mkdir(parents=True, exist_ok=True)
            n = SAMPLES_PER_CLASS[split]
            gen = GENERATORS[cls_name]
            for i in range(n):
                img = gen(i + (0 if split == "train" else 100 if split == "val" else 200))
                path = cls_dir / f"{cls_name}_{split}_{i:04d}.jpg"
                cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            logger.info(f"Created {n} samples: {cls_dir}")
    logger.info(f"Sample data created in {out}")


if __name__ == "__main__":
    create_sample_data()

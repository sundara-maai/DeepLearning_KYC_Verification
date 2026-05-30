"""
Download and prepare real document images for training.

Data sources (multi-source hybrid approach):
  1. HuggingFace: Real Indian passport images from `akashsalmuthe/ind_passport`
  2. GitHub: Real passport images from `iAmmarTahir/MASK-RCNN-Dataset`
  3. Local templates: Emirates ID templates in `data/raw/emirates_id_templates/`
     augmented with rotation, brightness, noise to create training variety.
  4. Driver license: Fetched from GitHub public repos or manually placed in
     `data/raw/driver_license/`

This script:
  1. Fetches real passports from HuggingFace and GitHub
  2. Augments local Emirates ID templates to generate training samples
  3. Fetches or collects driver license images
  4. Splits into train/val/test (70/15/15) with deterministic seed
  5. Copies images into the folder layout expected by KYCDocumentDataset

Usage:
    python -m src.data.prepare_real_data
"""

import json
import random
import shutil
import urllib.request
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.config import get_settings
from src.utils.logger import logger

# Splits
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}


# ---------------------------------------------------------------------------
# Source 1: HuggingFace Passports
# ---------------------------------------------------------------------------

def _fetch_huggingface_passports(raw_dir: str) -> list[str]:
    """
    Fetch real Indian passport images from HuggingFace (akashsalmuthe/ind_passport).

    Returns list of saved image file paths.
    """
    saved_paths: list[str] = []
    dest_dir = Path(raw_dir) / "hf_passports"
    dest_dir.mkdir(parents=True, exist_ok=True)

    # Skip if already downloaded
    existing = list(dest_dir.glob("*.jpg"))
    if existing:
        logger.info(f"  HuggingFace passports already downloaded ({len(existing)} images)")
        return [str(p) for p in existing]

    try:
        from datasets import load_dataset
        logger.info("Fetching real passports from HuggingFace (akashsalmuthe/ind_passport)...")
        hf_dataset = load_dataset("akashsalmuthe/ind_passport", split="train")
        for i, item in enumerate(hf_dataset):
            img = item["image"].convert("RGB")
            img_array = np.array(img)
            save_path = str(dest_dir / f"hf_passport_{i:04d}.jpg")
            cv2.imwrite(save_path, cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR))
            saved_paths.append(save_path)
        logger.info(f"  Downloaded {len(saved_paths)} passport images from HuggingFace")
    except ImportError:
        logger.warning(
            "HuggingFace 'datasets' library not installed. "
            "Install with: uv pip install datasets\n"
            "Skipping HuggingFace passport source."
        )
    except Exception as e:
        logger.warning(f"Failed to fetch HuggingFace passports: {e}")

    return saved_paths


# ---------------------------------------------------------------------------
# Source 2: GitHub Passports
# ---------------------------------------------------------------------------

def _fetch_github_passports(raw_dir: str) -> list[str]:
    """
    Fetch real passport images from GitHub (iAmmarTahir/MASK-RCNN-Dataset).

    Returns list of saved image file paths.
    """
    saved_paths: list[str] = []
    dest_dir = Path(raw_dir) / "github_passports"
    dest_dir.mkdir(parents=True, exist_ok=True)

    # Skip if already downloaded
    existing = list(dest_dir.glob("*.jpg"))
    if existing:
        logger.info(f"  GitHub passports already downloaded ({len(existing)} images)")
        return [str(p) for p in existing]

    github_url = (
        "https://api.github.com/repos/iAmmarTahir/MASK-RCNN-Dataset/"
        "contents/IndPass/Original"
    )
    try:
        logger.info("Fetching real passports from GitHub (iAmmarTahir/MASK-RCNN-Dataset)...")
        req = urllib.request.Request(
            github_url, headers={"User-Agent": "KYC-Pipeline-Downloader"}
        )
        with urllib.request.urlopen(req, timeout=30) as response:
            data = json.loads(response.read().decode())
            for i, item in enumerate(data):
                if not item["name"].lower().endswith((".png", ".jpg", ".jpeg")):
                    continue
                try:
                    img_resp = urllib.request.urlopen(
                        item["download_url"], timeout=30
                    ).read()
                    save_path = str(dest_dir / f"github_passport_{i:04d}.jpg")
                    img_array = np.asarray(bytearray(img_resp), dtype=np.uint8)
                    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                    if img is not None:
                        cv2.imwrite(save_path, img)
                        saved_paths.append(save_path)
                except Exception:
                    pass
        logger.info(f"  Downloaded {len(saved_paths)} passport images from GitHub")
    except Exception as e:
        logger.warning(f"Failed to fetch GitHub passports: {e}")

    return saved_paths


# ---------------------------------------------------------------------------
# Source 3: Emirates ID Templates (Augmented)
# ---------------------------------------------------------------------------

def _augment_emirates_id_templates(raw_dir: str, target_count: int = 40) -> list[str]:
    """
    Augment local Emirates ID templates to create training variety.

    Reads images from raw_dir/emirates_id_templates/ and applies heavy
    augmentation (rotation, brightness, noise, perspective) to generate
    `target_count` augmented images.

    Returns list of saved augmented image file paths.
    """
    saved_paths: list[str] = []
    template_dir = Path(raw_dir) / "emirates_id_templates"

    if not template_dir.exists():
        logger.warning(
            "No Emirates ID templates found at data/raw/emirates_id_templates/\n"
            "Please place 3-5 real Emirates ID images there."
        )
        return saved_paths

    templates = [
        str(f) for f in sorted(template_dir.iterdir())
        if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    ]
    if not templates:
        logger.warning("No image files in emirates_id_templates/ — skipping")
        return saved_paths

    logger.info(f"Augmenting {len(templates)} Emirates ID templates → {target_count} images")

    dest_dir = Path(raw_dir) / "augmented_emirates_id"
    dest_dir.mkdir(parents=True, exist_ok=True)

    # Skip if already augmented
    existing = list(dest_dir.glob("*.jpg"))
    if len(existing) >= target_count:
        logger.info(f"  Emirates ID augmentation already done ({len(existing)} images)")
        return [str(p) for p in existing]

    random.seed(42)
    for i in range(target_count):
        # Pick a random template
        src_path = random.choice(templates)
        img = cv2.imread(src_path)
        if img is None:
            continue

        h, w = img.shape[:2]

        # 1. Random rotation (-12 to 12 degrees)
        angle = random.uniform(-12, 12)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

        # 2. Random brightness/contrast (colour jitter)
        alpha = random.uniform(0.75, 1.25)  # contrast
        beta = random.randint(-25, 25)  # brightness
        img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

        # 3. Random Gaussian noise
        if random.random() > 0.3:
            noise = np.random.normal(0, 12, img.shape).astype(np.int16)
            img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # 4. Random Gaussian blur
        if random.random() > 0.5:
            ksize = random.choice([3, 5])
            img = cv2.GaussianBlur(img, (ksize, ksize), 0)

        # 5. Random perspective warp (simulates camera angle)
        if random.random() > 0.4:
            pts1 = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
            offset = int(w * 0.05)
            pts2 = np.float32([
                [random.randint(0, offset), random.randint(0, offset)],
                [w - random.randint(0, offset), random.randint(0, offset)],
                [random.randint(0, offset), h - random.randint(0, offset)],
                [w - random.randint(0, offset), h - random.randint(0, offset)],
            ])
            M_persp = cv2.getPerspectiveTransform(pts1, pts2)
            img = cv2.warpPerspective(img, M_persp, (w, h), borderMode=cv2.BORDER_REPLICATE)

        save_path = str(dest_dir / f"emirates_id_aug_{i:04d}.jpg")
        cv2.imwrite(save_path, img)
        saved_paths.append(save_path)

    logger.info(f"  Generated {len(saved_paths)} augmented Emirates ID images")
    return saved_paths


# ---------------------------------------------------------------------------
# Source 4: Driver License Images
# ---------------------------------------------------------------------------

def _fetch_driver_license_images(raw_dir: str) -> list[str]:
    """
    Fetch driver license images from GitHub public sources or collect from local folder.

    Uses BangladeshiATM/Driving-License-Dataset on GitHub as a public source.
    Also checks data/raw/driver_license/ for manually placed images.

    Returns list of image file paths.
    """
    saved_paths: list[str] = []
    dest_dir = Path(raw_dir) / "fetched_driver_license"
    dest_dir.mkdir(parents=True, exist_ok=True)

    # Skip if already downloaded
    existing = list(dest_dir.glob("*.jpg"))
    if existing:
        logger.info(f"  Driver license images already downloaded ({len(existing)} images)")
        return [str(p) for p in existing]

    # Try fetching from GitHub — BangladeshiATM/Driving-License-Dataset
    github_urls = [
        "https://api.github.com/repos/BangladeshiATM/Driving-License-Dataset/contents/Training",
        "https://api.github.com/repos/BangladeshiATM/Driving-License-Dataset/contents/Testing",
    ]

    for github_url in github_urls:
        try:
            logger.info("Fetching driver license images from GitHub...")
            req = urllib.request.Request(
                github_url, headers={"User-Agent": "KYC-Pipeline-Downloader"}
            )
            with urllib.request.urlopen(req, timeout=30) as response:
                data = json.loads(response.read().decode())
                count = 0
                for item in data:
                    if not item["name"].lower().endswith((".png", ".jpg", ".jpeg")):
                        continue
                    if count >= 25:  # Limit to 25 per folder
                        break
                    try:
                        img_resp = urllib.request.urlopen(
                            item["download_url"], timeout=30
                        ).read()
                        idx = len(saved_paths)
                        save_path = str(dest_dir / f"driver_license_{idx:04d}.jpg")
                        img_array = np.asarray(bytearray(img_resp), dtype=np.uint8)
                        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                        if img is not None:
                            cv2.imwrite(save_path, img)
                            saved_paths.append(save_path)
                            count += 1
                    except Exception:
                        pass
        except Exception as e:
            logger.warning(f"Failed to fetch driver license from GitHub: {e}")

    if saved_paths:
        logger.info(f"  Downloaded {len(saved_paths)} driver license images from GitHub")
    else:
        logger.warning(
            "Could not fetch driver license images from GitHub.\n"
            "Please manually place 20-30 driver license images in:\n"
            "  data/raw/driver_license/"
        )

    return saved_paths


# ---------------------------------------------------------------------------
# Collect all images from folders
# ---------------------------------------------------------------------------

def _collect_all_images(raw_dir: str) -> dict[str, list[str]]:
    """
    Collect all images from the various sources into class buckets.

    Checks:
      - data/raw/emirates_id/ (manual)
      - data/raw/augmented_emirates_id/ (augmented templates)
      - data/raw/passport/ (manual)
      - data/raw/hf_passports/ (HuggingFace)
      - data/raw/github_passports/ (GitHub)
      - data/raw/driver_license/ (manual)
      - data/raw/fetched_driver_license/ (auto-fetched)
    """
    class_images: dict[str, list[str]] = {"emirates_id": [], "passport": [], "driver_license": []}
    raw_path = Path(raw_dir)
    extensions = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")

    # Emirates ID sources
    for subdir in ["emirates_id", "augmented_emirates_id"]:
        d = raw_path / subdir
        if d.exists():
            for img_path in sorted(d.iterdir()):
                if img_path.suffix.lower() in extensions:
                    class_images["emirates_id"].append(str(img_path))

    # Passport sources
    for subdir in ["passport", "hf_passports", "github_passports"]:
        d = raw_path / subdir
        if d.exists():
            for img_path in sorted(d.iterdir()):
                if img_path.suffix.lower() in extensions:
                    class_images["passport"].append(str(img_path))

    # Driver license sources
    for subdir in ["driver_license", "fetched_driver_license"]:
        d = raw_path / subdir
        if d.exists():
            for img_path in sorted(d.iterdir()):
                if img_path.suffix.lower() in extensions:
                    class_images["driver_license"].append(str(img_path))

    return class_images


# ---------------------------------------------------------------------------
# Split and copy
# ---------------------------------------------------------------------------

def _split_and_copy(
    class_images: dict[str, list[str]],
    output_dir: str,
    seed: int = 42,
) -> dict[str, dict[str, int]]:
    """
    Deterministically split images into train/val/test and copy to output_dir.

    Output layout:
        output_dir/train/emirates_id/*.jpg
        output_dir/train/passport/*.jpg
        ...
    """
    random.seed(seed)
    out = Path(output_dir)
    stats: dict[str, dict[str, int]] = {}

    for cls, images in class_images.items():
        if not images:
            logger.warning(f"No images for class '{cls}' — skipping")
            continue

        random.shuffle(images)
        n = len(images)
        n_train = max(1, int(n * SPLITS["train"]))
        n_val = max(1, int(n * SPLITS["val"]))
        # Rest goes to test
        splits = {
            "train": images[:n_train],
            "val": images[n_train:n_train + n_val],
            "test": images[n_train + n_val:],
        }

        stats[cls] = {}
        for split_name, split_images in splits.items():
            dest_dir = out / split_name / cls
            dest_dir.mkdir(parents=True, exist_ok=True)
            for i, src_path in enumerate(split_images):
                ext = Path(src_path).suffix.lower()
                dest_ext = ".jpg" if ext in (".tif", ".tiff", ".bmp") else ext
                dest_path = dest_dir / f"{cls}_{split_name}_{i:04d}{dest_ext}"
                shutil.copy2(src_path, str(dest_path))
            stats[cls][split_name] = len(split_images)
            logger.info(f"  {cls}/{split_name}: {len(split_images)} images")

    return stats


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def prepare_real_data(
    raw_dir: Optional[str] = None,
    output_dir: Optional[str] = None,
) -> dict[str, dict[str, int]]:
    """
    Main entry point: prepare real document images for training.

    Multi-source strategy:
      1. Fetch real passports from HuggingFace and GitHub
      2. Augment local Emirates ID templates
      3. Fetch driver license images from GitHub
      4. Collect all images from all sources
      5. Split into train/val/test and copy

    Args:
        raw_dir: Directory containing raw data.
        output_dir: Where to write the processed train/val/test splits.

    Returns:
        Dictionary of {class: {split: count}} statistics.
    """
    settings = get_settings()
    raw_dir = raw_dir or settings.raw_data_dir
    output_dir = output_dir or settings.processed_data_dir

    logger.info("=" * 60)
    logger.info("Preparing real document data for training")
    logger.info("Sources: HuggingFace + GitHub + Local Templates + Driver License")
    logger.info("=" * 60)

    # Step 1: Fetch real passports from online sources
    _fetch_huggingface_passports(raw_dir)
    _fetch_github_passports(raw_dir)

    # Step 2: Augment local Emirates ID templates
    _augment_emirates_id_templates(raw_dir, target_count=40)

    # Step 3: Fetch driver license images
    _fetch_driver_license_images(raw_dir)

    # Step 4: Collect all images
    class_images = _collect_all_images(raw_dir)

    total = sum(len(v) for v in class_images.values())
    if total == 0:
        logger.error(
            f"No images found in {raw_dir}.\n"
            f"Please place images in:\n"
            f"  {raw_dir}/emirates_id_templates/  (3+ Emirates ID images for augmentation)\n"
            f"  {raw_dir}/passport/               (optional — auto-fetched from HuggingFace)\n"
            f"  {raw_dir}/driver_license/          (optional — auto-fetched from GitHub)\n"
        )
        return {}

    logger.info(f"Total images collected: {total}")
    for cls, imgs in class_images.items():
        logger.info(f"  {cls}: {len(imgs)} images")

    # Step 5: Clean output directory
    out_path = Path(output_dir)
    if out_path.exists():
        shutil.rmtree(str(out_path))
    out_path.mkdir(parents=True, exist_ok=True)

    # Step 6: Split and copy
    stats = _split_and_copy(class_images, output_dir, seed=settings.random_seed)

    logger.info("=" * 60)
    logger.info("Data preparation complete!")
    for cls, splits in stats.items():
        logger.info(f"  {cls}: train={splits.get('train', 0)}, "
                     f"val={splits.get('val', 0)}, test={splits.get('test', 0)}")
    logger.info(f"Output directory: {output_dir}")
    logger.info("=" * 60)

    return stats


def main():
    """CLI entry point."""
    import argparse
    parser = argparse.ArgumentParser(description="Prepare real document data for training")
    parser.add_argument("--raw-dir", type=str, default=None, help="Raw data directory")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory")
    args = parser.parse_args()

    prepare_real_data(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()

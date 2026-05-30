"""
CLI Demo — runs the full KYC pipeline on a single image and prints structured JSON.

Usage:
    uv run python -m src.demo --image-path data/test_samples/sample.jpg --selfie-path data/test_samples/selfie.jpg
"""

import json
import sys
from pathlib import Path

import cv2
import typer

from src.pipeline import KYCPipeline
from src.utils.logger import logger

app = typer.Typer()


@app.command()
def demo(
    image_path: str = typer.Option("data/test_samples/sample.jpg", help="Path to document image"),
    selfie_path: str = typer.Option(..., help="Path to selfie image (REQUIRED for face matching + liveness)"),
    output_path: str = typer.Option("outputs/demo_result.json", help="Path to save JSON result"),
):
    """Run the KYC pipeline on a document image."""
    img_path = Path(image_path)
    if not img_path.exists():
        logger.error(
            f"Image not found: {image_path}\n"
            f"Please provide a real document image.\n"
            f"Example: python -m src.demo --image-path data/test_samples/my_id.jpg"
        )
        sys.exit(1)

    image = cv2.imread(str(img_path))
    if image is None:
        logger.error(f"Failed to read image: {image_path}")
        sys.exit(1)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    sp = Path(selfie_path)
    if not sp.exists():
        logger.error(
            f"Selfie not found: {selfie_path}\n"
            f"Selfie is REQUIRED for KYC verification (face matching + liveness).\n"
            f"Example: python -m src.demo --image-path my_id.jpg --selfie-path my_selfie.jpg"
        )
        sys.exit(1)
    selfie = cv2.cvtColor(cv2.imread(str(sp)), cv2.COLOR_BGR2RGB)

    # Run pipeline
    # Load best available checkpoint
    ckpt = None
    for name in ["best_resnet18_ft.pt", "best_resnet18.pt", "best_scratch.pt"]:
        candidate = Path("checkpoints") / name
        if candidate.exists():
            ckpt = str(candidate)
            break

    pipeline = KYCPipeline(classifier_weights=ckpt)
    result = pipeline.process(image, selfie)

    # Output
    result_dict = result.model_dump()
    result_json = json.dumps(result_dict, indent=2, default=str)

    logger.info("Pipeline Result:")
    logger.info(result_json)

    # Save
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        f.write(result_json)
    logger.info(f"Result saved to {out}")


if __name__ == "__main__":
    app()

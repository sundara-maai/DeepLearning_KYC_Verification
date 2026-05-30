# justfile — Task automation for KYC_DL_SUNDARA
# Run `just --list` to see all available recipes

set shell := ["bash", "-c"]

# Default recipe — show help
default:
    @just --list

# Install dependencies using uv (and system dependencies if on macOS)
install:
    @echo "Installing dependencies..."
    @if [ "$(uname)" = "Darwin" ]; then \
        if ! command -v tesseract >/dev/null 2>&1; then \
            echo "macOS detected: Installing Tesseract OCR via Homebrew..."; \
            brew install tesseract; \
        fi \
    fi
    uv sync
    @echo "Done. Run 'just prepare-data' to download and prepare training data."

# Download and prepare real training data (HuggingFace + GitHub + templates)
prepare-data:
    @echo "Fetching real document images and preparing training data..."
    uv run python -m src.data.prepare_real_data
    @echo "Data prepared in data/processed/"

# Train all 3 models (3-step comparison)
train:
    @echo "Running 3-step training comparison..."
    uv run python -m src.train
    @echo "Training completed. Checkpoints in checkpoints/, curves in outputs/"

# Train only Step 1 (from scratch)
train-scratch:
    @echo "Step 1: Training 5-layer CNN from scratch..."
    uv run python -m src.train --step 1
    @echo "Done."

# Train only Step 2 (transfer learning, frozen)
train-tl:
    @echo "Step 2: Transfer learning (frozen ResNet-18 backbone)..."
    uv run python -m src.train --step 2
    @echo "Done."

# Train only Step 3 (fine-tuning + augmentation)
train-ft:
    @echo "Step 3: Fine-tuning ResNet-18 (layer3+4 unfrozen) + augmentation..."
    uv run python -m src.train --step 3
    @echo "Done."

# Prepare liveness training data (requires NUAA or similar dataset)
# NOTE: The trained CNN is EXPERIMENTAL and not used in the main pipeline.
#       The pipeline uses Optical Flow (algorithmic, no training needed).
prepare-liveness:
    @echo "Preparing liveness (anti-spoofing) training data..."
    @echo "NOTE: Requires a real anti-spoofing dataset (e.g. NUAA from Kaggle)."
    @echo "      The main pipeline uses Optical Flow and does NOT need this."
    uv run python -m src.train_liveness --prepare
    @echo "Liveness data prepared in data/liveness/"

# Train liveness anti-spoofing CNN (3-step comparison) — EXPERIMENTAL
# Requires NUAA dataset. Not used in main pipeline (Optical Flow is used instead).
train-liveness:
    @echo "Running liveness 3-step training comparison (experimental)..."
    @echo "NOTE: This trains the CNN demo model. The pipeline uses Optical Flow."
    uv run python -m src.train_liveness
    @echo "Liveness training completed. Checkpoints in checkpoints/"

# Run Grad-CAM interpretability analysis
interpret:
    @echo "Generating Grad-CAM interpretability visualizations..."
    uv run python -m src.interpretability
    @echo "Grad-CAM outputs saved to outputs/interpretability/"

# Launch TensorBoard to view training logs
tensorboard:
    @echo "Launching TensorBoard on http://localhost:6006 ..."
    uv run tensorboard --logdir=runs/ --port=6006

# Run evaluation on test set for all models
evaluate:
    @echo "Running evaluation on all 3 models..."
    uv run python -m src.evaluate
    @echo "Evaluation completed. Results in outputs/"

# Explicitly compare models and open the comparison chart (Final Project Requirement)
compare: evaluate
    @echo "Opening comparison chart..."
    open outputs/evaluation_comparison.png

# Run a minimal end-to-end inference demo (CLI)
# Selfie is REQUIRED for face matching + liveness
demo image_path="data/test_samples/sample.jpg" selfie_path="data/test_samples/selfie.jpg":
    @echo "Running KYC pipeline demo..."
    uv run python -m src.demo --image-path {{image_path}} --selfie-path {{selfie_path}}

# Launch the Gradio web UI
ui:
    @echo "Launching Gradio UI on http://localhost:7860 ..."
    uv run python -m src.app

# Run the test suite
test:
    @echo "Running tests..."
    uv run pytest tests/ -v
    @echo "Tests completed."

# Clean generated artifacts
clean:
    @echo "Cleaning artifacts..."
    rm -rf logs/* outputs/* checkpoints/* runs/* .pytest_cache .ruff_cache htmlcov/
    rm -rf data/processed/* data/liveness/train data/liveness/val data/liveness/test
    find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
    find . -type f -name "*.pyc" -delete
    @echo "Cleanup completed."

# Lint code with ruff
lint:
    @echo "Linting code..."
    uv run ruff check src/ tests/
    @echo "Linting completed."

# Format code with ruff
format:
    @echo "Formatting code..."
    uv run ruff format src/ tests/
    @echo "Code formatted."

# Full pipeline: install → prepare data → train → evaluate → interpret
full-pipeline:
    @echo "Running full pipeline..."
    just install
    just prepare-data
    just train
    just evaluate
    just prepare-liveness
    just train-liveness
    just interpret
    @echo "Full pipeline completed."

# Show project status
status:
    @echo "=== KYC_DL_SUNDARA Project Status ==="
    @echo "Python version:"
    @python3 --version
    @echo ""
    @echo "Project structure:"
    @find . -maxdepth 2 -type d | grep -v __pycache__ | grep -v .git | grep -v .venv | sort
    @echo ""
    @echo "Data:"
    @ls -lh data/processed/ 2>/dev/null || echo "No processed data yet. Run: just prepare-data"
    @echo ""
    @echo "Checkpoints:"
    @ls -lh checkpoints/ 2>/dev/null || echo "No checkpoints yet. Run: just train"
    @echo ""
    @echo "Outputs:"
    @ls -lh outputs/ 2>/dev/null || echo "No outputs yet. Run: just evaluate"

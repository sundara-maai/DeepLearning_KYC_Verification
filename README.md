# KYC_using deep learning

**Intelligent KYC & Document Verification Pipeline with Multimodal Deep Learning**

A complete end-to-end pipeline for Know Your Customer (KYC) document verification, featuring document classification, OCR extraction, MRZ parsing, face matching, and liveness detection.
---

## Architecture

| Module | Description | Model/Method |
|---|---|---|
| Quality Gate | Blur detection via Laplacian variance | Threshold-based |
| Orientation | Rotation correction (0/90/180/270) | Custom CNN (trained from scratch) |
| Detection | Document, face, text region detection | YOLOv8 + heuristic fallback |
| Classification | Document type identification | 3-step comparison (see below) |
| OCR | Field extraction from documents | Tesseract (eng+ara) + CLAHE preprocessing |
| MRZ Parsing | Machine Readable Zone extraction | Regex-based TD1/TD3 parser |
| Face Matching | Document photo vs selfie comparison | FaceNet (InceptionResnetV1) |
| Liveness | Anti-spoofing (4 methods explored) | Optical Flow (pipeline) + 3 experimental |
| Interpretability | Model decision visualization | Grad-CAM heatmaps |

---

## Final Submission Instructions:


1. **Model Files:** The trained models (`best_scratch.pt`, `best_resnet18.pt`, `best_resnet18_ft.pt`) are located in the `checkpoints/` directory. These are generated deterministically and are included in the submission.
2. **Reproducibility:** You do not need to download a zip of the dataset. Simply run `just prepare-data`, and the pipeline will automatically fetch the real passport images from HuggingFace, driving licenses from GitHub, and augment local templates. After that, running `just train` will train the models and `just evaluate` will perfectly reproduce the reported metrics within ±0% (thanks to strict deterministic seeding).
3. **Constraints & Restrictions:** 
   - *Language:* OCR is currently constrained to **English** (`eng`).
   - *Input Format:* Images should be standard formats (`.jpg`, `.png`). For Liveness (Optical Flow), a short 2-3 second video is required. If only a single selfie frame is provided, the pipeline falls back to an instruction-based heuristic.

---

## 3-Step Training Comparison

Following the standard methodology for **DL with Limited Data**, the classifier is trained using a 3-step comparison:

| Step | Model | Strategy | Expected Outcome |
|---|---|---|---|
| 1 | SimpleDocumentClassifier (5-layer CNN) | Train from scratch, no augmentation | Struggles — small data not enough |
| 2 | ResNet-18 (frozen backbone) | Transfer learning, no augmentation | Overfits — high train acc, low test acc |
| 3 | ResNet-18 (layer3+4 unfrozen) | Fine-tuning + document-safe augmentation | Best results — correct approach |

### Document-Safe Augmentations

No horizontal/vertical flips (text would be mirrored). Instead:
- `RandomRotation(8)` — documents can be slightly tilted
- `RandomResizedCrop(224, scale=(0.9, 1.0))` — zoom variation
- `ColorJitter(brightness=0.15, contrast=0.15)` — lighting variation

Six augmentation levels are available: `none`, `basic`, `intermediate`, `intermediate_gentle` (default), `advanced`, `advanced_gentle`.

---

## Training Data

Training uses **real document images** from multiple public sources (no synthetic data):

| Source | Class | Description |
|---|---|---|
| HuggingFace (`akashsalmuthe/ind_passport`) | `passport` | Real Indian passport images |
| GitHub (`iAmmarTahir/MASK-RCNN-Dataset`) | `passport` | Additional real passport images |
| Local templates (augmented) | `emirates_id` | 3 real UAE Emirates IDs → 40+ augmented |
| GitHub (`BangladeshiATM/Driving-License-Dataset`) | `driver_license` | Real driving license images - descoped|

You can also place your own images in `data/raw/{emirates_id,passport,driver_license}/` for additional training data.

**Split:** 70% train / 15% val / 15% test (deterministic seed = 42)

---

## Liveness Detection — 4 Methods Explored

| Method | Type | Input | In Pipeline |
|---|---|---|---|
| Trained Anti-Spoofing CNN | ResNet-18 fine-tuned on NUAA | Single frame | No (dataset unavailable) |
| **Optical Flow (Farneback)** | Micro-movement analysis | 2-3s video | **Yes (Primary)** |
| **Instruction-Based** | Haar cascade challenge-response | Single frame | **Yes (Fallback)** |
| rPPG Pulse Detection | Green channel FFT | 3-5s video | No (demo only) |

**Design Decision:** While a trained anti-spoofing CNN would be ideal, the required NUAA dataset was unavailable. Therefore, we integrated **Dense Optical Flow** as the primary video-based liveness detector because it requires no training and effectively detects static screen/print attacks. We use a Haar cascade challenge-response heuristic as a fallback when only a single selfie frame is available.

---

## Quick Start

```bash
# 1. Install dependencies
just install

# 2. Prepare real training data (auto-fetches from HuggingFace + GitHub)
just prepare-data

# 3. Train all 3 models (3-step comparison)
just train

# 4. Evaluate on test set (confusion matrices, comparison charts)
just evaluate

# 5. Launch the Gradio web UI
just ui

just interpret       # Generate Grad-CAM visualizations
just tensorboard     # Launch TensorBoard (port 6006)
just compare         # Run evaluation and immediately open comparison charts
```

### Individual Training Steps

```bash
just train-scratch   # Step 1: CNN from scratch
just train-tl        # Step 2: Frozen ResNet-18
just train-ft        # Step 3: Fine-tuned ResNet-18 + augmentation
```


### Liveness Training - Descoped
```bash
just prepare-liveness   # Prepare anti-spoofing data
just train-liveness     # Train liveness CNN (3-step comparison)
just demo image_path=path/to/document.jpg  # CLI demo
just test            # Run 37 unit tests
just full-pipeline   # Everything end-to-end
```

---

## Project Structure

```
KYC_DL_SUNDARA/
├── pyproject.toml              # Dependencies (uv sync)
├── justfile                    # Task automation
├── .env.example                # Environment variables template
├── README.md
│
├── src/
│   ├── config.py               # Pydantic Settings (single source of truth)
│   ├── pipeline.py             # Unified pipeline orchestrator
│   ├── ocr_engine.py           # OCR with Emirates ID support + MRZ parsing
│   ├── train.py                # 3-step training comparison + TensorBoard
│   ├── train_liveness.py       # Liveness CNN training (3-step)
│   ├── evaluate.py             # Confusion matrix + comparison metrics
│   ├── interpretability.py     # Grad-CAM visualization
│   ├── demo.py                 # CLI demo
│   ├── app.py                  # Gradio UI (VIZ, NORM, MRZ, VERIF, JSON + LIVENESS)
│   │
│   ├── models/
│   │   ├── classifier.py       # SimpleDocumentClassifier + ResNet18Classifier (3 modes)
│   │   ├── orientation.py      # OrientationCNN (from scratch)
│   │   ├── detector.py         # YOLOv8 wrapper + heuristic fallback
│   │   ├── face_matcher.py     # FaceNet face matching
│   │   └── liveness.py         # 4 liveness methods (trained CNN + optical flow + instruction + rPPG)
│   │
│   ├── data/
│   │   ├── prepare_real_data.py  # Multi-source data download + preparation
│   │   ├── dataset.py           # PyTorch Dataset + DataLoader factory
│   │   └── transforms.py        # 6 augmentation levels (document-safe)
│   │
│   ├── schemas/
│   │   └── contracts.py         # Pydantic v2 data contracts
│   │
│   └── utils/
│       ├── logger.py            # Loguru structured logging
│       └── helpers.py           # Seed, device, directory utilities
│
├── tests/
│   ├── test_models.py           # Model creation + freeze/unfreeze tests
│   ├── test_contracts.py        # Pydantic schema tests
│   └── test_ocr.py              # OCR engine tests
│
├── data/
│   ├── raw/                     # Raw images (auto-fetched + manual)
│   │   └── emirates_id_templates/  # Your real Emirates ID images
│   ├── processed/               # Train/val/test splits (auto-generated)
│   └── test_samples/            # Sample images for demo
│
├── checkpoints/                 # Saved model weights
├── outputs/                     # Evaluation results, plots, JSON
├── runs/                        # TensorBoard logs
├── logs/                        # Loguru log files
└── docs/                        # Reports and documentation
```

---

## Outputs

After training and evaluation, the `outputs/` directory contains:

| File | Description |
|---|---|
| `training_curves_scratch.png` | Step 1 loss/accuracy curves |
| `training_curves_resnet18.png` | Step 2 loss/accuracy curves |
| `training_curves_resnet18_ft.png` | Step 3 loss/accuracy curves |
| `comparison_3step.png` | Side-by-side accuracy comparison |
| `confusion_matrix_scratch.png` | Step 1 confusion matrix |
| `confusion_matrix_resnet18.png` | Step 2 confusion matrix |
| `confusion_matrix_resnet18_ft.png` | Step 3 confusion matrix |
| `evaluation_comparison.png` | Bar chart comparing all metrics |
| `evaluation_comparison.json` | Full metrics in JSON |
| `interpretability/` | Grad-CAM heatmaps |

---

## Design Decisions

1. **No hardcoded values** — all parameters flow through `src/config.py` (Pydantic Settings)
2. **Real training data** — HuggingFace passports + GitHub driver licenses + augmented Emirates ID templates
3. **Document-safe augmentations** — no flips, gentle rotations only 
4. **Per-model checkpoints** — `best_scratch.pt`, `best_resnet18.pt`, `best_resnet18_ft.pt`
5. **Hybrid classification** — CNN + OCR pattern detection with confidence-based arbitration
6. **Structured logging** — Loguru replaces all `print()` statements
7. **Typed contracts** — all data flows through Pydantic v2 models
8. **Reproducibility** — deterministic seed, fixed splits, saved training history
9. **TensorBoard integration** — training metrics, activation stats, gradient flow 
10. **Grad-CAM interpretability** — visualize what the CNN looks at 
11. **CosineAnnealingWarmRestarts** — advanced LR scheduler 

---

## Configuration

All settings are in `src/config.py` and can be overridden via `.env` file:

```env
LEARNING_RATE=0.001
BATCH_SIZE=32
NUM_EPOCHS=10
AUGMENTATION_LEVEL=intermediate_gentle
IMAGE_SIZE=224
RANDOM_SEED=42
```

---

## Requirements

- Python >= 3.13
- [uv](https://docs.astral.sh/uv/) for dependency management
- [just](https://github.com/casey/just) for task automation
- Tesseract OCR (`brew install tesseract` on macOS)

---

## Author

Sundara Moorthy Jeyaprakash — MBZUAI

"""
Gradio UI for KYC Document Verification — 6-tab interface.

Tabs:
  VIZ      — Bounding boxes + highlighted extracted fields on the original image
  NORM     — Preprocessed/normalised image that OCR sees
  MRZ      — Machine Readable Zone structured data
  VERIF    — Validation results with pass/fail indicators
  JSON     — Full structured pipeline output
  LIVENESS — All 4 liveness detection methods (Optical Flow in pipeline, others demo-only)
"""

import json
from pathlib import Path
from typing import Optional

import cv2
import gradio as gr
import numpy as np

from src.models.liveness import LivenessDetector
from src.pipeline import KYCPipeline
from src.schemas.contracts import DocumentType, PipelineResult, VerificationStatus
from src.utils.logger import logger

# ---------------------------------------------------------------------------
# Global instances (lazy-loaded)
# ---------------------------------------------------------------------------
_pipeline: Optional[KYCPipeline] = None
_liveness: Optional[LivenessDetector] = None


def _get_pipeline() -> KYCPipeline:
    global _pipeline
    if _pipeline is None:
        ckpt = None
        for name in ["best_resnet18_ft.pt", "best_resnet18.pt", "best_scratch.pt", "best_model.pt"]:
            candidate = Path("checkpoints") / name
            if candidate.exists():
                ckpt = str(candidate)
                logger.info(f"Loading classifier weights from {ckpt}")
                break
        _pipeline = KYCPipeline(classifier_weights=ckpt)
    return _pipeline


def _get_liveness() -> LivenessDetector:
    global _liveness
    if _liveness is None:
        _liveness = LivenessDetector(device="cpu")
    return _liveness


# ---------------------------------------------------------------------------
# Visualisation helpers (existing tabs)
# ---------------------------------------------------------------------------

def _draw_viz(image: np.ndarray, result: PipelineResult) -> np.ndarray:
    """Draw bounding boxes and field annotations on the image (VIZ tab)."""
    viz = image.copy()

    # Draw detection boxes
    det = result.detection
    if det.doc_bbox:
        _draw_box(viz, det.doc_bbox, "Document", (0, 255, 0))
    if det.face_bbox:
        _draw_box(viz, det.face_bbox, "Face", (255, 165, 0))
    if det.text_bbox:
        _draw_box(viz, det.text_bbox, "Text Region", (0, 120, 255))

    # Overlay extracted fields as text
    fields = result.extracted_fields
    y_offset = 30
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 1

    # Classification badge
    doc_label = f"{result.classification.document_type.value} ({result.classification.confidence:.0%})"
    cv2.putText(viz, doc_label, (10, y_offset), font, 0.7, (0, 255, 0), 2)
    y_offset += 35

    # Field labels
    field_items = [
        ("ID", fields.id_number),
        ("Name", fields.name),
        ("Nationality", fields.nationality),
        ("DOB", fields.date_of_birth),
        ("Sex", fields.sex),
        ("Expiry", fields.date_of_expiry),
        ("Issue", fields.date_of_issue),
    ]
    for label, value in field_items:
        if value:
            text = f"{label}: {value}"
            (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
            cv2.rectangle(viz, (8, y_offset - th - 4), (12 + tw, y_offset + 4), (0, 0, 0), -1)
            cv2.putText(viz, text, (10, y_offset), font, font_scale, (255, 255, 255), thickness)
            y_offset += 25

    return viz


def _draw_box(img: np.ndarray, bbox: list[float], label: str, color: tuple):
    """Draw a labeled bounding box on the image."""
    x1, y1, x2, y2 = [int(c) for c in bbox]
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    cv2.putText(img, label, (x1, max(y1 - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)


def _get_norm_image(image: np.ndarray, doc_type: DocumentType) -> np.ndarray:
    """Get the preprocessed/normalised image for the NORM tab."""
    from src.ocr_engine import OCRExtractor
    ocr = OCRExtractor()
    norm = ocr.get_normalized_image(image, doc_type)
    if len(norm.shape) == 2:
        norm = cv2.cvtColor(norm, cv2.COLOR_GRAY2RGB)
    return norm


def _format_mrz(result: PipelineResult) -> str:
    """Format MRZ data for display."""
    mrz = result.mrz_data
    if not mrz.raw_lines:
        return "No MRZ detected in this document."

    lines = []
    lines.append(f"**MRZ Type:** {mrz.mrz_type or 'Unknown'}")
    lines.append("")
    lines.append("**Raw MRZ Lines:**")
    for i, line in enumerate(mrz.raw_lines, 1):
        lines.append(f"  Line {i}: `{line}`")
    lines.append("")
    lines.append("**Parsed Fields:**")
    lines.append(f"  Document Number: {mrz.document_number or chr(8212)}")
    lines.append(f"  Surname: {mrz.surname or chr(8212)}")
    lines.append(f"  Given Names: {mrz.given_names or chr(8212)}")
    lines.append(f"  Nationality: {mrz.nationality or chr(8212)}")
    lines.append(f"  Date of Birth: {mrz.date_of_birth or chr(8212)}")
    lines.append(f"  Sex: {mrz.sex or chr(8212)}")
    lines.append(f"  Date of Expiry: {mrz.date_of_expiry or chr(8212)}")
    lines.append(f"  Checksums Valid: {'Yes' if mrz.valid_checksums else 'No'}")
    return "\n".join(lines)


def _format_verif(result: PipelineResult) -> str:
    """Format verification results for the VERIF tab."""
    lines = []

    status = result.overall_result
    if status == VerificationStatus.PASS:
        badge = "PASS"
    elif status == VerificationStatus.REVIEW:
        badge = "REVIEW"
    else:
        badge = "FAIL"

    lines.append(f"## Overall: {badge}")
    lines.append(f"**Processing Time:** {result.processing_time_ms:.0f} ms")
    lines.append("")

    # Quality Gate
    qg = result.quality_gate
    lines.append(f"### Quality Gate: {'PASS' if qg.passed else 'FAIL'}")
    lines.append(f"  Blur Score: {qg.blur_score:.1f} (threshold: 100)")
    lines.append("")

    # Classification
    cls = result.classification
    lines.append("### Classification")
    lines.append(f"  Type: {cls.document_type.value}")
    lines.append(f"  Confidence: {cls.confidence:.2%}")
    lines.append(f"  Method: {cls.method}")
    lines.append("")

    # Fields Extracted
    lines.append(f"### Fields Extracted: {result.validation.fields_extracted}")
    fields = result.extracted_fields
    for label, val in [
        ("ID Number", fields.id_number),
        ("Name", fields.name),
        ("Nationality", fields.nationality),
        ("DOB", fields.date_of_birth),
        ("Sex", fields.sex),
        ("Expiry", fields.date_of_expiry),
        ("Issue Date", fields.date_of_issue),
    ]:
        status_icon = "Found" if val else "Missing"
        lines.append(f"  {label}: {val or chr(8212)} [{status_icon}]")
    lines.append("")

    # Validation
    val = result.validation
    lines.append(f"### Validation: {'PASS' if val.is_valid else 'FAIL'}")
    if val.errors:
        lines.append("  **Errors:**")
        for e in val.errors:
            lines.append(f"    - {e}")
    if val.warnings:
        lines.append("  **Warnings:**")
        for w in val.warnings:
            lines.append(f"    - {w}")
    lines.append("")

    # Face Match
    if result.face_match:
        fm = result.face_match
        lines.append("### Face Match")
        lines.append(f"  Doc Face: {'Detected' if fm.face_detected_doc else 'Not found'}")
        lines.append(f"  Selfie Face: {'Detected' if fm.face_detected_selfie else 'Not found'}")
        lines.append(f"  Similarity: {fm.similarity_score:.2%}")
        lines.append(f"  Match: {'Yes' if fm.is_match else 'No'}")
    lines.append("")

    # Liveness
    if result.liveness:
        lv = result.liveness
        lines.append("### Liveness")
        lines.append(f"  Result: {'LIVE' if lv.is_live else 'SPOOF'}")
        lines.append(f"  Confidence: {lv.confidence:.2%}")
        lines.append(f"  Details: {lv.message}")

    return "\n".join(lines)


def _format_json(result: PipelineResult) -> str:
    """Format full pipeline result as pretty JSON."""
    return json.dumps(result.model_dump(), indent=2, default=str)


# ---------------------------------------------------------------------------
# Main document processing function
# ---------------------------------------------------------------------------

def process_document(
    document_image: Optional[np.ndarray],
    selfie_video_path: Optional[str] = None,
):
    """Process a document image through the full KYC pipeline."""
    if document_image is None:
        empty = np.zeros((100, 300, 3), dtype=np.uint8)
        return empty, empty, "Upload a document image to begin.", "No document uploaded.", "{}", "", "", "", "", "", ""

    # Selfie is mandatory
    if selfie_video_path is None:
        empty = np.zeros((100, 300, 3), dtype=np.uint8)
        return (
            empty,
            empty,
            "Selfie is required.",
            "## Overall: FAIL\n\n**Error:** Selfie video is **mandatory** for KYC verification.\n\n"
            "Please upload a selfie video for face matching and liveness detection.",
            json.dumps({"overall_result": "FAIL", "error": "Selfie video is required"}, indent=2),
            "", "", "", "", "", ""
        )

    # Read frames from the video
    cap = cv2.VideoCapture(selfie_video_path)
    frames = []
    max_frames = 90
    while len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame_rgb)
    cap.release()

    if len(frames) == 0:
        empty = np.zeros((100, 300, 3), dtype=np.uint8)
        return (
            empty,
            empty,
            "Could not read selfie video.",
            "## Overall: FAIL\n\n**Error:** Failed to extract frames from the selfie video.",
            json.dumps({"overall_result": "FAIL", "error": "Bad video"}, indent=2),
            "", "", "", "", "", ""
        )

    selfie_image = frames[0]
    pipeline = _get_pipeline()

    # Ensure RGB
    if len(document_image.shape) == 2:
        document_image = cv2.cvtColor(document_image, cv2.COLOR_GRAY2RGB)

    # Run pipeline with video frames
    result = pipeline.process(document_image, selfie_image, video_frames=frames)

    # Generate tab outputs
    viz_image = _draw_viz(document_image, result)
    norm_image = _get_norm_image(document_image, result.classification.document_type)
    mrz_text = _format_mrz(result)
    verif_text = _format_verif(result)
    json_text = _format_json(result)

    # Form fields
    fields = result.extracted_fields
    name = fields.name or ""
    id_num = fields.id_number or ""
    dob = fields.date_of_birth or ""
    nationality = fields.nationality or ""
    sex = fields.sex or ""
    expiry = fields.date_of_expiry or ""

    return viz_image, norm_image, mrz_text, verif_text, json_text, name, id_num, dob, nationality, sex, expiry


# ---------------------------------------------------------------------------
# LIVENESS TAB — All 4 Methods
# ---------------------------------------------------------------------------

def _liveness_trained_cnn(face_image: Optional[np.ndarray]) -> str:
    """
    Method: Trained Anti-Spoofing CNN (ResNet-18 architecture).

    EXPERIMENTAL — requires NUAA dataset for training.
    Not integrated in the main pipeline. Demo-only.
    """
    if face_image is None:
        return "**Upload a face image to test the trained anti-spoofing CNN.**"

    if len(face_image.shape) == 2:
        face_image = cv2.cvtColor(face_image, cv2.COLOR_GRAY2RGB)

    liveness = _get_liveness()
    result = liveness.trained_detector.predict(face_image)

    lines = []
    lines.append("## Trained Anti-Spoofing CNN")
    lines.append("**(Experimental — requires NUAA dataset for training)**")
    lines.append("")
    lines.append("**Architecture:** ResNet-18 fine-tuned (layer3 + layer4 unfrozen)")
    lines.append("**Training:** 3-step comparison on NUAA Imposter Database")
    lines.append("**Input:** Single face crop (224x224)")
    lines.append("**Output:** Binary classification (Live vs. Spoof)")
    lines.append("")
    lines.append("> **Note:** This method is NOT integrated in the main KYC pipeline.")
    lines.append("> The pipeline uses **Optical Flow** as the primary liveness method.")
    lines.append("> This tab is provided for demonstration and comparison purposes only.")
    lines.append("")
    lines.append("---")
    lines.append("")

    if not liveness.trained_detector.is_available:
        lines.append("### Model Status: NOT LOADED")
        lines.append("")
        lines.append("The anti-spoofing CNN checkpoint (`checkpoints/best_antispoof.pt`) was not found.")
        lines.append("")
        lines.append("To train this model, you need the NUAA Imposter Database:")
        lines.append("1. Download NUAA from Kaggle: `kaggle datasets download -d olgabelitskaya/nuaaaa`")
        lines.append("2. Place data in `data/liveness/raw/{live,spoof}/`")
        lines.append("3. Run: `just prepare-liveness && just train-liveness`")
        lines.append("")
        lines.append("Alternative datasets: CelebA-Spoof (625K images), CASIA-FASD")
        lines.append("")
        lines.append("*Falling back to heuristic edge-density check...*")
        lines.append("")
        # Run heuristic fallback
        heuristic_result = liveness.check(face_image, challenge="front")
        lines.append(f"**Heuristic Result:** {'LIVE' if heuristic_result.is_live else 'SPOOF'}")
        lines.append(f"**Message:** {heuristic_result.message}")
    else:
        status = "LIVE" if result.is_live else "SPOOF"
        lines.append(f"### Result: {status}")
        lines.append(f"**Confidence:** {result.confidence:.2%}")
        lines.append(f"**Details:** {result.message}")

    return "\n".join(lines)


def _liveness_optical_flow(video_file) -> str:
    """
    Method: Dense Optical Flow (Farneback) Micro-Movement Analysis.

    This is the PRIMARY liveness method integrated in the KYC pipeline.
    """
    if video_file is None:
        return (
            "## Optical Flow Micro-Movement Analysis\n"
            "**(Primary pipeline liveness method)**\n\n"
            "**Upload a 2-3 second video** of a face to test optical flow liveness.\n\n"
            "**How it works:**\n"
            "- Computes Dense Optical Flow (Farneback) across consecutive frames\n"
            "- Analyses the face ROI for spatially non-uniform micro-movements\n"
            "- Real 3D faces produce depth parallax; flat photos produce uniform 2D motion\n\n"
            "**Detection capabilities:**\n"
            "- Print attacks (static or shaking a printed photo)\n"
            "- Screen replay (uniform 2D movement)\n"
            "- Completely static spoofs (zero flow)\n\n"
            "> **Pipeline integration:** When video frames are provided to the pipeline,\n"
            "> Optical Flow is used. When only a selfie image is available, the pipeline\n"
            "> falls back to a Haar cascade heuristic check.\n"
        )

    try:
        # Extract frames from video
        cap = cv2.VideoCapture(video_file)
        frames = []
        max_frames = 90  # ~3 seconds at 30fps

        while len(frames) < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
        cap.release()

        if len(frames) < 3:
            return "**Error:** Video too short. Please upload at least 2-3 seconds of video."

        liveness = _get_liveness()
        result = liveness.check_video(frames)

        lines = []
        lines.append("## Optical Flow Micro-Movement Analysis")
        lines.append("**(Primary pipeline liveness method)**")
        lines.append("")
        lines.append(f"**Frames analysed:** {len(frames)}")
        lines.append("**Algorithm:** Farneback Dense Optical Flow")
        lines.append("")
        lines.append("---")
        lines.append("")
        status = "LIVE" if result.is_live else "SPOOF"
        lines.append(f"### Result: {status}")
        lines.append(f"**Details:** {result.message}")
        lines.append("")
        lines.append("**How this works:**")
        lines.append("- Computes pixel-level motion vectors between consecutive frames")
        lines.append("- Measures average flow magnitude (should be > 0.05 for live)")
        lines.append("- Measures spatial variance of flow (should be > 0.25 for 3D face)")
        lines.append("- A flat photo has uniform flow; a 3D face has non-uniform depth parallax")
        return "\n".join(lines)

    except Exception as e:
        return f"**Error processing video:** {str(e)}"


def _liveness_instruction_based(
    face_image: Optional[np.ndarray],
    challenge: str = "front",
) -> str:
    """
    Method: Instruction-Based Challenge-Response Liveness.

    Demo only — not in main pipeline.
    """
    if face_image is None:
        return (
            "## Instruction-Based Challenge-Response\n"
            "**(Demo only — not in main pipeline)**\n\n"
            "**Upload a face image** and select a challenge to test.\n\n"
            "**How it works:**\n"
            "- Prompts the user to perform an action (turn head, smile)\n"
            "- Uses Haar cascade classifiers to verify the action was performed\n"
            "- Frontal face: `haarcascade_frontalface_default.xml`\n"
            "- Profile face: `haarcascade_profileface.xml`\n"
            "- Smile: `haarcascade_smile.xml`\n\n"
            "**Challenges available:**\n"
            "- **Front:** Verify a frontal face is present\n"
            "- **Left:** Verify head is turned left (profile detection)\n"
            "- **Right:** Verify head is turned right (flipped profile detection)\n"
            "- **Smile:** Verify a smile is detected in the lower face region\n\n"
            "**Limitations:**\n"
            "- Can be spoofed with a video replay showing the actions\n"
            "- Requires user cooperation (not passive)\n"
            "- Haar cascades have lower accuracy than CNN-based detectors\n"
        )

    if len(face_image.shape) == 2:
        face_image = cv2.cvtColor(face_image, cv2.COLOR_GRAY2RGB)

    liveness = _get_liveness()
    result = liveness.check(face_image, challenge=challenge.lower())

    lines = []
    lines.append("## Instruction-Based Challenge-Response")
    lines.append("**(Demo only — not in main pipeline)**")
    lines.append("")
    lines.append(f"**Challenge issued:** {challenge.upper()}")
    lines.append(f"**Detector:** Haar Cascade ({challenge} face)")
    lines.append("")
    lines.append("---")
    lines.append("")
    status = "PASS" if result.is_live else "FAIL"
    lines.append(f"### Result: {status}")
    lines.append(f"**Details:** {result.message}")
    lines.append("")
    lines.append("**How this works:**")
    lines.append(f"- Challenge '{challenge}' was issued to the user")
    if challenge.lower() in ("left", "right"):
        lines.append("- Haar cascade `haarcascade_profileface.xml` was used to detect a profile face")
        lines.append("- For 'right', the image is flipped horizontally before detection")
    elif challenge.lower() == "smile":
        lines.append("- Lower half of face ROI is searched for smile using `haarcascade_smile.xml`")
        lines.append("- Parameters: scaleFactor=1.7, minNeighbors=20, minSize=(25,25)")
    else:
        lines.append("- Frontal face detection with `haarcascade_frontalface_default.xml`")
        lines.append("- Additional anti-spoofing: edge density check (Canny) to detect printed photos")
    return "\n".join(lines)


def _liveness_rppg(video_file):
    """
    Bonus: rPPG (Remote Photoplethysmography) — Pulse Detection.

    Research demonstration — not in main pipeline.
    """
    if video_file is None:
        return (
            "## rPPG Pulse Detection\n"
            "**(Research demonstration — not in main pipeline)**\n\n"
            "**Upload a 3-5 second video** of a face (steady, well-lit) to detect pulse.\n\n"
            "**How it works:**\n"
            "- Extracts the forehead region across all frames\n"
            "- Measures average green channel intensity per frame\n"
            "- Green channel is most sensitive to hemoglobin absorption\n"
            "- Applies FFT to find periodic signal in 0.7-4.0 Hz range (42-240 BPM)\n"
            "- If clear periodic signal (SNR > 2.5) then LIVE (pulse detected)\n"
            "- If flat signal then SPOOF (no blood flow)\n\n"
            "**Requirements:**\n"
            "- At least 3 seconds of video at 30fps (90+ frames)\n"
            "- Subject should be relatively still\n"
            "- Good lighting on the face\n",
            None
        )

    try:
        cap = cv2.VideoCapture(video_file)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frames = []
        max_frames = 150  # ~5 seconds at 30fps

        while len(frames) < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
        cap.release()

        if len(frames) < 60:
            return f"**Error:** Video too short ({len(frames)} frames). Need at least 60 frames (2+ seconds).", None

        liveness = _get_liveness()
        result, plot_img = liveness.check_rppg(frames, fps=fps, return_plot=True)

        lines = []
        lines.append("## rPPG Pulse Detection")
        lines.append("**(Research demonstration — not in main pipeline)**")
        lines.append("")
        lines.append(f"**Frames analysed:** {len(frames)}")
        lines.append(f"**Video FPS:** {fps:.1f}")
        lines.append(f"**Duration:** {len(frames)/fps:.1f} seconds")
        lines.append("")
        lines.append("---")
        lines.append("")
        status = "LIVE (Pulse Detected)" if result.is_live else "SPOOF (No Pulse)"
        lines.append(f"### Result: {status}")
        lines.append(f"**Confidence:** {result.confidence:.2%}")
        lines.append(f"**Details:** {result.message}")
        lines.append("")
        lines.append("**Signal processing pipeline:**")
        lines.append("1. Extract forehead ROI (top 10-40% of face)")
        lines.append("2. Compute mean green channel intensity per frame")
        lines.append("3. Detrend signal (remove slow lighting drift)")
        lines.append("4. Apply FFT to find dominant frequency")
        lines.append("5. Bandpass filter: 0.7-4.0 Hz (42-240 BPM)")
        lines.append("6. Compute SNR (peak magnitude / average magnitude)")
        lines.append("7. If SNR > 2.5 and BPM in valid range then LIVE")
        return "\n".join(lines), plot_img

    except Exception as e:
        return f"**Error processing video:** {str(e)}", None


# ---------------------------------------------------------------------------
# Gradio Interface
# ---------------------------------------------------------------------------

def create_app() -> gr.Blocks:
    """Create the Gradio Blocks application with 6 tabs."""
    with gr.Blocks(
        title="KYC DeepLearning — Document Verification",
        theme=gr.themes.Soft(),
    ) as app:
        gr.Markdown(
            "# KYC DeepLearning — Intelligent Document Verification\n"
            "Upload a document image (Emirates ID, Passport, or Driver License) "
            "and a **mandatory selfie** for face matching and liveness detection."
        )

        # Document Verification Section
        with gr.Row():
            with gr.Column(scale=1):
                doc_input = gr.Image(label="Document Image", type="numpy")
                selfie_input = gr.Video(
                    label="Selfie Liveness Video (REQUIRED)",
                )
                process_btn = gr.Button("Verify Document", variant="primary", size="lg")

            with gr.Column(scale=2):
                with gr.Tabs():
                    with gr.TabItem("VIZ"):
                        viz_output = gr.Image(label="Visualisation — Bounding Boxes & Fields")
                    with gr.TabItem("FORM"):
                        gr.Markdown("### Extracted Data Form")
                        name_out = gr.Textbox(label="Name")
                        id_out = gr.Textbox(label="ID Number")
                        dob_out = gr.Textbox(label="Date of Birth")
                        nationality_out = gr.Textbox(label="Nationality")
                        sex_out = gr.Textbox(label="Sex")
                        expiry_out = gr.Textbox(label="Date of Expiry")
                    with gr.TabItem("NORM"):
                        norm_output = gr.Image(label="Normalised Image (OCR Input)")
                    with gr.TabItem("MRZ"):
                        mrz_output = gr.Markdown(label="Machine Readable Zone")
                    with gr.TabItem("VERIF"):
                        verif_output = gr.Markdown(label="Verification Results")
                    with gr.TabItem("JSON"):
                        json_output = gr.Code(label="Full JSON Output", language="json")

        process_btn.click(
            fn=process_document,
            inputs=[doc_input, selfie_input],
            outputs=[
                viz_output, norm_output, mrz_output, verif_output, json_output,
                name_out, id_out, dob_out, nationality_out, sex_out, expiry_out
            ],
        )

        # Liveness Detection Section
        gr.Markdown("---")
        gr.Markdown(
            "## Liveness Detection — 4 Methods Compared\n"
            "I explored 4 anti-spoofing approaches. **Optical Flow** is the primary method "
            "integrated in the main pipeline above. The other methods are experimental demonstrations."
        )

        with gr.Tabs():
            # Method 1: Optical Flow (PRIMARY)
            with gr.TabItem("1. Optical Flow (Pipeline)"):
                gr.Markdown(
                    "### Dense Optical Flow Micro-Movement Analysis\n"
                    "**This is the PRIMARY liveness method integrated in the KYC pipeline.** "
                    "Analyses a short video for 3D micro-movements using Farneback algorithm. "
                    "Real faces exhibit non-uniform depth parallax; flat photos move uniformly. "
                    "No training required — purely algorithmic."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        flow_video_input = gr.Video(
                            label="Upload 2-3 Second Video",
                        )
                        flow_btn = gr.Button("Analyse Optical Flow", variant="primary")
                    with gr.Column(scale=2):
                        flow_output = gr.Markdown(label="Optical Flow Result")

                flow_btn.click(
                    fn=_liveness_optical_flow,
                    inputs=[flow_video_input],
                    outputs=[flow_output],
                )

            # Method 2: Trained CNN (EXPERIMENTAL)
            with gr.TabItem("2. Trained CNN (Experimental)"):
                gr.Markdown(
                    "### Trained Anti-Spoofing CNN\n"
                    "Fine-tuned ResNet-18 architecture for binary live/spoof classification. "
                    "**Experimental — requires NUAA dataset for training** (official download is dead). "
                    "Single-frame inference — no video needed. "
                    "Not integrated in the main pipeline."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        cnn_face_input = gr.Image(
                            label="Upload Face Image",
                            type="numpy",
                        )
                        cnn_btn = gr.Button("Run Trained CNN", variant="secondary")
                    with gr.Column(scale=2):
                        cnn_output = gr.Markdown(label="CNN Anti-Spoofing Result")

                cnn_btn.click(
                    fn=_liveness_trained_cnn,
                    inputs=[cnn_face_input],
                    outputs=[cnn_output],
                )

            # Method 3: Instruction-Based
            with gr.TabItem("3. Instruction-Based (Demo)"):
                gr.Markdown(
                    "### Challenge-Response Liveness\n"
                    "Issues a challenge (turn head, smile) and verifies using Haar cascade detectors. "
                    "Simple but can be spoofed with video replay. Demo only."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        instr_face_input = gr.Image(
                            label="Upload Face Image",
                            type="numpy",
                        )
                        challenge_dropdown = gr.Dropdown(
                            choices=["front", "left", "right", "smile"],
                            value="front",
                            label="Select Challenge",
                        )
                        instr_btn = gr.Button("Run Challenge", variant="secondary")
                    with gr.Column(scale=2):
                        instr_output = gr.Markdown(label="Challenge-Response Result")

                instr_btn.click(
                    fn=_liveness_instruction_based,
                    inputs=[instr_face_input, challenge_dropdown],
                    outputs=[instr_output],
                )

            # Bonus: rPPG
            with gr.TabItem("4. rPPG Pulse (Research)"):
                gr.Markdown(
                    "### Remote Photoplethysmography (rPPG)\n"
                    "Detects blood flow pulse from subtle facial skin color changes. "
                    "Completely passive — no user cooperation needed. "
                    "Requires 3-5 seconds of steady video. Research demonstration only."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        rppg_video_input = gr.Video(
                            label="Upload 3-5 Second Video (steady, well-lit)",
                        )
                        rppg_btn = gr.Button("Detect Pulse", variant="secondary")
                    with gr.Column(scale=2):
                        rppg_output = gr.Markdown(label="rPPG Pulse Detection Result")
                        rppg_plot = gr.Image(label="rPPG Signal Visualization")

                rppg_btn.click(
                    fn=_liveness_rppg,
                    inputs=[rppg_video_input],
                    outputs=[rppg_output, rppg_plot],
                )

        # Comparison Table
        gr.Markdown(
            "---\n"
            "### Liveness Methods Comparison\n\n"
            "| Method | Input | Speed | Accuracy | Spoofing Resistance | In Pipeline |\n"
            "|--------|-------|-------|----------|--------------------|-----------|\n"
            "| **1. Optical Flow** | 2-3s video | ~200ms | Medium-High | Print (static/shaking) | **Yes** |\n"
            "| **2. Trained CNN** | Single frame | ~18ms | High (needs NUAA) | Print + Screen | No (experimental) |\n"
            "| **3. Instruction-Based** | Single frame | ~5ms | Low | None (video replay) | No (demo) |\n"
            "| **4. rPPG Pulse** | 3-5s video | ~500ms | Medium-High | Print + Screen | No (research) |\n\n"
            "**Design Decision:** Optical Flow was chosen for pipeline integration because:\n"
            "1. No training data required (algorithmic — works out of the box)\n"
            "2. Detects the most common attack: printed photo spoofing\n"
            "3. No user cooperation required (passive)\n"
            "4. More authentic for a KYC system than a CNN trained on unavailable data\n"
            "5. When only a selfie image is available (no video), the pipeline falls back to a Haar cascade heuristic\n"
        )

    return app


def main():
    """Launch the Gradio app."""
    app = create_app()
    app.launch(server_name="0.0.0.0", server_port=7860, share=False)


if __name__ == "__main__":
    main()

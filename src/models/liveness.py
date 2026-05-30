"""
Liveness Detection and Image Quality Gate.

Four-tier anti-spoofing system:

  Tier 1 — QualityGate: Pre-pipeline blur/quality check (Laplacian variance)
  Tier 2 — Dense Optical Flow (Farneback): **Primary pipeline method** — video-based,
           detects 3D micro-movements that distinguish live faces from flat spoofs.
           No training required (algorithmic).
  Tier 3 — Trained Anti-Spoofing CNN: Binary classifier (live vs. spoof)
           Fine-tuned ResNet-18 architecture. **Experimental / demo-only** — requires
           the NUAA dataset for training (official download is dead).
  Tier 4 — Additional methods (demo-only):
           a) Instruction-based challenge-response (Haar cascades)
           b) rPPG (Remote Photoplethysmography) — pulse signal from green channel

Pipeline integration:
  - The KYC pipeline uses Optical Flow (Tier 2) as the primary liveness method.
  - When only a single selfie frame is available (no video), the pipeline falls
    back to a Haar cascade heuristic check.
  - The trained CNN, instruction-based, and rPPG methods are available in the
    Gradio UI as standalone demonstrations.
"""

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models

from src.config import get_settings
from src.schemas.contracts import LivenessResult, QualityResult
from src.utils.logger import logger

# ─────────────────────────────────────────────────────────────────────────────
# Tier 1: Quality Gate
# ─────────────────────────────────────────────────────────────────────────────

class QualityGate:
    """Pre-pipeline gate: rejects blurry or low-quality images before heavy processing."""

    def __init__(self):
        self._settings = get_settings()

    def check(self, image: np.ndarray) -> QualityResult:
        """Check image quality using variance of Laplacian."""
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if len(image.shape) == 3 else image
            blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            passed = blur_score > self._settings.blur_threshold
            if not passed:
                logger.warning(f"Quality gate FAILED: blur={blur_score:.1f} < {self._settings.blur_threshold}")
            else:
                logger.info(f"Quality gate PASSED: blur={blur_score:.1f}")
            return QualityResult(passed=passed, blur_score=blur_score)
        except Exception as e:
            logger.error(f"Quality gate error: {e}")
            return QualityResult(passed=True, blur_score=999.0)


# ─────────────────────────────────────────────────────────────────────────────
# Tier 2: Trained Anti-Spoofing CNN
# ─────────────────────────────────────────────────────────────────────────────

class AntiSpoofingCNN(nn.Module):
    """
    Binary anti-spoofing classifier — fine-tuned ResNet-18.

    Trained on NUAA Imposter Database to distinguish:
      - Class 0: Spoof (printed photo, screen replay)
      - Class 1: Live (real human face)

    Architecture:
      - Backbone: ResNet-18 pretrained on ImageNet
      - Fine-tuning: layer3 + layer4 unfrozen (same as document classifier Step 3)
      - Head: FC(512 → 256) → ReLU → Dropout → FC(256 → 2)

    Input: 224×224 face crop (RGB, normalized with ImageNet stats)
    Output: 2 logits [spoof_score, live_score]
    """

    def __init__(self, pretrained: bool = True, freeze_backbone: bool = False):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.resnet18(weights=weights)

        if freeze_backbone:
            # Freeze all layers (Step 2: transfer learning)
            for param in self.backbone.parameters():
                param.requires_grad = False
        else:
            # Fine-tune: freeze early layers, unfreeze layer3 + layer4 (Step 3)
            for param in self.backbone.parameters():
                param.requires_grad = False
            for param in self.backbone.layer3.parameters():
                param.requires_grad = True
            for param in self.backbone.layer4.parameters():
                param.requires_grad = True

        # Replace classification head with anti-spoofing head
        in_features = self.backbone.fc.in_features  # 512
        self.backbone.fc = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 2),  # binary: [spoof, live]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class TrainedLivenessDetector:
    """
    Trained anti-spoofing model for single-frame liveness detection.

    Uses a fine-tuned ResNet-18 to classify face crops as live or spoof.
    Falls back to heuristic methods if no trained checkpoint is available.
    """

    SPOOF_CLASSES = ["spoof", "live"]

    def __init__(self, checkpoint_path: Optional[str] = None, device: str = "cpu"):
        self.device = torch.device(device)
        self.model: Optional[AntiSpoofingCNN] = None
        self._available = False

        # Try to load trained checkpoint
        if checkpoint_path is None:
            checkpoint_path = "checkpoints/best_antispoof.pt"

        ckpt_path = Path(checkpoint_path)
        if ckpt_path.exists():
            try:
                self.model = AntiSpoofingCNN(pretrained=False, freeze_backbone=False)
                ckpt = torch.load(str(ckpt_path), map_location=self.device, weights_only=True)
                self.model.load_state_dict(ckpt["model_state_dict"])
                self.model.to(self.device)
                self.model.eval()
                self._available = True
                logger.info(f"Anti-spoofing CNN loaded from {ckpt_path}")
            except Exception as e:
                logger.warning(f"Failed to load anti-spoofing model: {e}")
                self.model = None
        else:
            logger.info(
                f"No anti-spoofing checkpoint at {ckpt_path}. "
                f"Train with: python -m src.train_liveness"
            )

        # Face detector for cropping
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    @property
    def is_available(self) -> bool:
        return self._available

    def predict(self, image: np.ndarray) -> LivenessResult:
        """
        Run trained anti-spoofing CNN on a face image.

        Args:
            image: RGB numpy array (full image or face crop).

        Returns:
            LivenessResult with confidence score.
        """
        if not self._available or self.model is None:
            return LivenessResult(
                is_live=True,
                confidence=0.0,
                message="Anti-spoofing model not available (using heuristic fallback)",
            )

        try:
            # Detect and crop face
            face_crop = self._extract_face(image)
            if face_crop is None:
                return LivenessResult(is_live=False, confidence=0.0, message="No face detected")

            # Preprocess for model
            tensor = self._preprocess(face_crop)

            # Inference
            with torch.no_grad():
                logits = self.model(tensor)
                probs = torch.softmax(logits, dim=1)
                live_prob = probs[0, 1].item()  # Index 1 = live
                spoof_prob = probs[0, 0].item()  # Index 0 = spoof

            is_live = live_prob > 0.5
            confidence = live_prob if is_live else spoof_prob

            message = (
                f"CNN Anti-Spoofing: {'LIVE' if is_live else 'SPOOF'} "
                f"(live={live_prob:.3f}, spoof={spoof_prob:.3f})"
            )

            return LivenessResult(is_live=is_live, confidence=confidence, message=message)

        except Exception as e:
            logger.error(f"Anti-spoofing prediction error: {e}")
            return LivenessResult(is_live=True, confidence=0.0, message=f"Error: {e}")

    def _extract_face(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Detect and crop the largest face from the image."""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if len(image.shape) == 3 else image
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
        if len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
        # Add margin (20%) for context
        margin = int(0.2 * max(w, h))
        x1 = max(0, x - margin)
        y1 = max(0, y - margin)
        x2 = min(image.shape[1], x + w + margin)
        y2 = min(image.shape[0], y + h + margin)
        return image[y1:y2, x1:x2]

    def _preprocess(self, face_crop: np.ndarray) -> torch.Tensor:
        """Preprocess face crop for the anti-spoofing CNN."""
        import torchvision.transforms as T
        transform = T.Compose([
            T.ToPILImage(),
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        tensor = transform(face_crop).unsqueeze(0).to(self.device)
        return tensor


# ─────────────────────────────────────────────────────────────────────────────
# Tier 3a: Optical Flow Micro-Movement Analysis
# ─────────────────────────────────────────────────────────────────────────────

class LivenessDetector:
    """
    Multi-tier liveness detection combining:

    1. Static (single image): Haar cascade challenge-response + edge density anti-spoofing
    2. Trained CNN (single image): Fine-tuned ResNet-18 anti-spoofing classifier
    3. Video (frame sequence): Dense Optical Flow (Farneback) micro-movement analysis
    4. rPPG (frame sequence): Remote photoplethysmography pulse detection

    The combined system provides defence-in-depth against:
      - Print attacks (detected by CNN + optical flow)
      - Screen replay attacks (detected by CNN + rPPG)
      - 3D mask attacks (partially detected by challenge-response)
    """

    def __init__(self, device: str = "cpu"):
        self._settings = get_settings()

        # Haar cascades for challenge-response
        try:
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            self.profile_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_profileface.xml"
            )
            self.smile_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_smile.xml"
            )
            self._cascades_available = True
        except Exception as e:
            logger.warning(f"Haar cascade init failed: {e}")
            self._cascades_available = False

        # Trained anti-spoofing CNN
        self.trained_detector = TrainedLivenessDetector(device=device)

        logger.info(
            f"LivenessDetector initialized | "
            f"Cascades: {self._cascades_available} | "
            f"Trained CNN: {self.trained_detector.is_available}"
        )

    @property
    def is_available(self) -> bool:
        return self._cascades_available

    # ------------------------------------------------------------------
    # Mode 1: Static (single image) challenge-response
    # ------------------------------------------------------------------

    def check(self, image: np.ndarray, challenge: str = "front") -> LivenessResult:
        """
        Run static liveness check on a single image.

        Combines:
          1. Haar cascade challenge-response (front, left, right, smile)
          2. Anti-spoofing edge density heuristic
          3. Trained CNN prediction (if available)

        Args:
            image: RGB numpy array.
            challenge: One of 'front', 'left', 'right', 'smile'.
        """
        if not self._cascades_available:
            return LivenessResult(is_live=True, message="Liveness bypassed (detector unavailable)")

        try:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if len(image.shape) == 3 else image

            # Profile challenges
            if challenge in ("left", "right"):
                check_img = cv2.flip(gray, 1) if challenge == "right" else gray
                profiles = self.profile_cascade.detectMultiScale(check_img, 1.1, 4, minSize=(30, 30))
                if len(profiles) > 0:
                    return LivenessResult(is_live=True, message=f"Liveness verified: turned {challenge}")
                return LivenessResult(is_live=False, message=f"Please turn your head to the {challenge}")

            # Frontal face detection
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
            if len(faces) == 0:
                return LivenessResult(is_live=False, message="No face detected")

            largest = max(faces, key=lambda r: r[2] * r[3])
            x, y, w, h = largest
            face_ratio = (w * h) / (image.shape[0] * image.shape[1])
            if face_ratio < 0.05:
                return LivenessResult(is_live=False, message="Face too small — move closer")

            # Anti-spoofing: edge density check (heuristic)
            face_roi = gray[y:y + h, x:x + w]
            edges = cv2.Canny(face_roi, 100, 200)
            edge_density = np.sum(edges > 0) / (w * h)
            if edge_density > 0.15:
                return LivenessResult(is_live=False, message="Suspected printed image or ID card")

            # Trained CNN check (if available)
            if self.trained_detector.is_available:
                cnn_result = self.trained_detector.predict(image)
                if not cnn_result.is_live:
                    return cnn_result

            # Smile challenge
            if challenge == "smile":
                lower_roi = face_roi[h // 2:, :]
                smiles = self.smile_cascade.detectMultiScale(lower_roi, 1.7, 20, minSize=(25, 25))
                if len(smiles) > 0:
                    return LivenessResult(is_live=True, message="Liveness verified: smile detected")
                return LivenessResult(is_live=False, message="Please smile for the camera")

            return LivenessResult(is_live=True, message="Liveness verified: frontal face detected")

        except Exception as e:
            logger.error(f"Liveness error: {e}")
            return LivenessResult(is_live=False, message=f"Liveness check failed: {e}")

    # ------------------------------------------------------------------
    # Mode 2: Video-based passive liveness via Dense Optical Flow
    # ------------------------------------------------------------------

    def check_video(self, frames: list[np.ndarray]) -> LivenessResult:
        """
        Run optical-flow-based liveness detection on a sequence of video frames.

        Computes Dense Optical Flow (Farneback algorithm) over the face region
        across consecutive frames. A live 3D human face produces spatially
        non-uniform micro-movements (blinking, breathing, depth parallax),
        while a flat printed photo or screen replay produces either:
          - Zero flow (completely static)
          - Uniform flow (2D plane translation — every pixel moves identically)
          - Erratic flow (shaking a phone/paper)

        Args:
            frames: List of RGB numpy arrays (at least 3 frames, ideally 2-3 seconds
                    of video at 15+ fps).

        Returns:
            LivenessResult with is_live flag and diagnostic message.
        """
        if not self._cascades_available:
            return LivenessResult(is_live=True, message="Liveness bypassed (detector unavailable)")

        if not frames or len(frames) < 3:
            return LivenessResult(
                is_live=False,
                message="Video too short. Please record a 2-3 second video.",
            )

        try:
            # Convert all frames to grayscale
            gray_frames = [
                cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) if len(f.shape) == 3 else f
                for f in frames
            ]

            # Detect face in the first frame to localise the ROI
            faces = self.face_cascade.detectMultiScale(gray_frames[0], 1.1, 5, minSize=(30, 30))
            if len(faces) == 0:
                return LivenessResult(is_live=False, message="No face detected in video")

            x, y, w, h = max(faces, key=lambda r: r[2] * r[3])

            flow_magnitudes: list[float] = []
            spatial_variances: list[float] = []

            # Compute Dense Optical Flow across consecutive frames (cap at 45)
            max_frames = min(len(gray_frames), 45)
            for i in range(1, max_frames):
                prev_roi = gray_frames[i - 1][y:y + h, x:x + w]
                curr_roi = gray_frames[i][y:y + h, x:x + w]

                # Farneback dense optical flow
                flow = cv2.calcOpticalFlowFarneback(
                    prev_roi, curr_roi, None,
                    pyr_scale=0.5, levels=3, winsize=15,
                    iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
                )
                mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])

                flow_magnitudes.append(float(np.mean(mag)))
                # Spatial variance: measures whether all pixels move uniformly (2D)
                # or non-uniformly (3D depth parallax)
                spatial_variances.append(float(np.std(mag)))

            avg_flow = float(np.mean(flow_magnitudes))
            avg_spatial_std = float(np.mean(spatial_variances))

            logger.info(
                f"Optical flow liveness: avg_flow={avg_flow:.3f}, "
                f"spatial_std={avg_spatial_std:.3f}"
            )

            # Decision thresholds
            # 1. Completely static: printed photo held perfectly still
            if avg_flow < 0.1:
                return LivenessResult(
                    is_live=False,
                    message="Spoof detected: Completely static (printed photo)",
                )

            # 2. Uniform 2D movement: printed photo being shaken or panned
            if avg_spatial_std < 0.25:
                return LivenessResult(
                    is_live=False,
                    message=(
                        f"Spoof detected: 2D plane movement "
                        f"(spatial variance: {avg_spatial_std:.2f})"
                    ),
                )

            # 3. Erratic movement: phone/paper being rapidly shaken
            if avg_flow > 5.0:
                return LivenessResult(
                    is_live=False,
                    message="Spoof detected: Too much erratic movement",
                )

            # Passed all checks — natural 3D micro-movements detected
            return LivenessResult(
                is_live=True,
                message=(
                    f"Liveness verified via 3D Optical Flow "
                    f"(avg flow: {avg_flow:.2f}, 3D variance: {avg_spatial_std:.2f})"
                ),
            )

        except Exception as e:
            logger.error(f"Optical flow liveness error: {e}")
            return LivenessResult(is_live=False, message=f"Liveness calculation failed: {e}")

    # ------------------------------------------------------------------
    # Mode 3: rPPG (Remote Photoplethysmography) — Pulse Detection
    # ------------------------------------------------------------------

    def check_rppg(self, frames: list[np.ndarray], fps: float = 30.0, return_plot: bool = False):
        """
        Detect pulse signal from facial skin using rPPG (green channel analysis).

        Theory:
          Blood flow causes subtle periodic color changes in facial skin.
          The green channel is most sensitive to hemoglobin absorption changes.
          By extracting the average green intensity across frames and applying
          a bandpass filter (0.7-4 Hz = 42-240 BPM), we can detect a pulse
          signal in live faces that is absent in printed photos or screens.

        Args:
            frames: List of RGB numpy arrays (at least 90 frames = 3 seconds at 30fps).
            fps: Frames per second of the video.
            return_plot: If True, returns a tuple (LivenessResult, plot_image).

        Returns:
            LivenessResult with pulse detection status (or tuple if return_plot=True).
        """
        def _ret(res, plot=None):
            return (res, plot) if return_plot else res

        if not frames or len(frames) < 60:
            return _ret(LivenessResult(
                is_live=False,
                message="rPPG requires at least 3 seconds of video (90+ frames at 30fps).",
            ))

        try:
            # Detect face ROI in first frame
            gray = cv2.cvtColor(frames[0], cv2.COLOR_RGB2GRAY) if len(frames[0].shape) == 3 else frames[0]
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
            if len(faces) == 0:
                return _ret(LivenessResult(is_live=False, message="No face detected for rPPG"))

            x, y, w, h = max(faces, key=lambda r: r[2] * r[3])

            # Extract forehead region (top 30% of face — less occluded by hair/glasses)
            forehead_y1 = y + int(0.1 * h)
            forehead_y2 = y + int(0.4 * h)
            forehead_x1 = x + int(0.2 * w)
            forehead_x2 = x + int(0.8 * w)

            # Extract green channel signal across all frames
            green_signal = []
            for frame in frames:
                roi = frame[forehead_y1:forehead_y2, forehead_x1:forehead_x2]
                if roi.size == 0:
                    continue
                # Average green channel intensity in the ROI
                if len(roi.shape) == 3:
                    green_mean = float(np.mean(roi[:, :, 1]))  # Green channel
                else:
                    green_mean = float(np.mean(roi))
                green_signal.append(green_mean)

            if len(green_signal) < 60:
                return _ret(LivenessResult(
                    is_live=False,
                    message="Insufficient frames for rPPG analysis",
                ))

            green_signal = np.array(green_signal, dtype=np.float64)

            # Detrend: remove slow drift (lighting changes)
            green_signal = green_signal - np.convolve(
                green_signal, np.ones(15) / 15, mode="same"
            )

            # Apply FFT to find dominant frequency
            n = len(green_signal)
            fft_vals = np.fft.rfft(green_signal)
            fft_freqs = np.fft.rfftfreq(n, d=1.0 / fps)
            magnitudes = np.abs(fft_vals)

            # Bandpass: only consider frequencies in heart rate range
            # 0.7 Hz (42 BPM) to 4.0 Hz (240 BPM)
            valid_mask = (fft_freqs >= 0.7) & (fft_freqs <= 4.0)
            if not np.any(valid_mask):
                return _ret(LivenessResult(
                    is_live=False,
                    message="No valid frequency components in rPPG signal",
                ))

            valid_magnitudes = magnitudes[valid_mask]
            valid_freqs = fft_freqs[valid_mask]

            # Find dominant frequency (peak)
            peak_idx = np.argmax(valid_magnitudes)
            peak_freq = valid_freqs[peak_idx]
            peak_magnitude = valid_magnitudes[peak_idx]
            estimated_bpm = peak_freq * 60.0

            # Signal-to-noise ratio: peak vs. average
            avg_magnitude = np.mean(valid_magnitudes)
            snr = peak_magnitude / (avg_magnitude + 1e-8)

            logger.info(
                f"rPPG analysis: peak_freq={peak_freq:.2f}Hz, "
                f"BPM={estimated_bpm:.0f}, SNR={snr:.2f}"
            )

            # Generate plot if requested
            plot_img = None
            if return_plot:
                import matplotlib
                matplotlib.use("Agg")
                import io

                import matplotlib.pyplot as plt

                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6))

                # Time domain
                time_axis = np.arange(len(green_signal)) / fps
                ax1.plot(time_axis, green_signal, color='green')
                ax1.set_title("Detrended Green Channel Signal (Pulse Waveform)")
                ax1.set_xlabel("Time (s)")
                ax1.set_ylabel("Intensity Variance")
                ax1.grid(True)

                # Frequency domain (plot up to 5 Hz)
                plot_mask = fft_freqs <= 5.0
                ax2.plot(fft_freqs[plot_mask], magnitudes[plot_mask], color='blue')
                ax2.axvline(x=peak_freq, color='red', linestyle='--', label=f'Peak: {estimated_bpm:.0f} BPM')
                ax2.axvspan(0.7, 4.0, color='gray', alpha=0.2, label='Valid Range (42-240 BPM)')
                ax2.set_title("Frequency Spectrum (FFT)")
                ax2.set_xlabel("Frequency (Hz)")
                ax2.set_ylabel("Magnitude")
                ax2.legend()
                ax2.grid(True)

                plt.tight_layout()
                buf = io.BytesIO()
                fig.savefig(buf, format="png")
                buf.seek(0)
                plot_img = cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8), -1)
                plot_img = cv2.cvtColor(plot_img, cv2.COLOR_BGR2RGB)
                plt.close(fig)

            # Decision: SNR > 2.5 indicates a clear periodic signal (pulse)
            if snr > 2.5 and 42 <= estimated_bpm <= 200:
                res = LivenessResult(
                    is_live=True,
                    confidence=min(1.0, snr / 10.0),
                    message=(
                        f"rPPG pulse detected: {estimated_bpm:.0f} BPM "
                        f"(SNR: {snr:.1f}) — LIVE"
                    ),
                )
            else:
                res = LivenessResult(
                    is_live=False,
                    confidence=1.0 - min(1.0, snr / 10.0),
                    message=(
                        f"No clear pulse signal (SNR: {snr:.1f}, "
                        f"freq: {peak_freq:.2f}Hz) — possible SPOOF"
                    ),
                )
            return _ret(res, plot_img)

        except Exception as e:
            logger.error(f"rPPG analysis error: {e}")
            return _ret(LivenessResult(is_live=False, message=f"rPPG failed: {e}"))

    # ------------------------------------------------------------------
    # Combined Multi-Tier Liveness Check
    # ------------------------------------------------------------------

    def check_comprehensive(
        self,
        image: Optional[np.ndarray] = None,
        frames: Optional[list[np.ndarray]] = None,
        fps: float = 30.0,
    ) -> LivenessResult:
        """
        Run all available liveness tiers and combine results.

        Decision logic:
          - If trained CNN says SPOOF with high confidence → SPOOF
          - If optical flow says SPOOF → SPOOF
          - If rPPG detects pulse → strong LIVE signal
          - Combine all signals for final decision

        Args:
            image: Single RGB frame (for static checks).
            frames: Video frames (for temporal checks).
            fps: Video frame rate.
        """
        results = []

        # Tier 1: Trained CNN (single frame)
        if image is not None and self.trained_detector.is_available:
            cnn_result = self.trained_detector.predict(image)
            results.append(("CNN", cnn_result))
            if not cnn_result.is_live and cnn_result.confidence > 0.85:
                return LivenessResult(
                    is_live=False,
                    confidence=cnn_result.confidence,
                    message=f"SPOOF (CNN high-confidence): {cnn_result.message}",
                )

        # Tier 2: Optical Flow (video)
        if frames and len(frames) >= 3:
            flow_result = self.check_video(frames)
            results.append(("OpticalFlow", flow_result))
            if not flow_result.is_live:
                return flow_result

        # Tier 3: rPPG (video, needs more frames)
        if frames and len(frames) >= 60:
            rppg_result = self.check_rppg(frames, fps)
            results.append(("rPPG", rppg_result))

        # Combine results
        if not results:
            # Fallback to heuristic static check
            if image is not None:
                return self.check(image, challenge="front")
            return LivenessResult(is_live=True, message="No liveness data available")

        # Count votes
        live_votes = sum(1 for _, r in results if r.is_live)
        total_votes = len(results)

        if live_votes > total_votes / 2:
            messages = [f"{name}: LIVE" for name, r in results if r.is_live]
            return LivenessResult(
                is_live=True,
                confidence=live_votes / total_votes,
                message=f"Liveness verified ({live_votes}/{total_votes} tiers passed: {', '.join(messages)})",
            )
        else:
            messages = [f"{name}: {r.message}" for name, r in results if not r.is_live]
            return LivenessResult(
                is_live=False,
                confidence=1.0 - (live_votes / total_votes),
                message=f"Spoof detected ({total_votes - live_votes}/{total_votes} tiers failed: {'; '.join(messages)})",
            )

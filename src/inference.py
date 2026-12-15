"""Unified Multi-Task Inference Engine for Streamlit and CLI screening.

Supports:
1. PyTorch checkpoint inference (`models/best_multitask_dr.pt`) + true Grad-CAM
2. ONNX Runtime inference (`models/best_multitask_dr.onnx`) for fast CPU deployment
3. Clear untrained-preview fallback when no trained model weights exist yet (never fakes accuracy)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from config.config import (
    BACKBONE_NAME,
    BEST_CHECKPOINT_PATH,
    BEST_ONNX_PATH,
    CLASS_DESCRIPTIONS,
    CLASS_NAMES,
    CLINICAL_REFERRAL_GUIDANCE,
    DEFAULT_PREPROCESS_MODE,
    IMAGE_SIZE,
    MODEL_METADATA_PATH,
    NUM_LESION_CLASSES,
    SEG_THRESHOLD,
)
from src.gradcam import (
    GradCAMExtractor,
    compute_cam_lesion_alignment,
    overlay_heatmap_on_image,
    overlay_lesion_masks_on_image,
)
from src.preprocessing import preprocess_fundus_image, to_model_tensor
from src.quality import QualityReport, validate_image_array


@dataclass
class ScreeningResult:
    """Complete multi-task prediction output for a single retinal fundus image."""

    model_loaded: bool
    backend_mode: str  # "pytorch", "onnx", or "untrained_preview"
    quality_report: QualityReport
    natural_cropped_rgb: np.ndarray
    preprocessed_rgb: np.ndarray
    dr_detected: bool | None
    det_head_probability: float | None
    derived_dr_probability: float | None
    predicted_grade: int | None
    predicted_grade_name: str
    grade_description: str
    referral_guidance: str
    grade_probabilities: dict[str, float]
    gradcam_overlay_rgb: np.ndarray | None
    lesion_overlay_rgb: np.ndarray | None
    lesion_stats: dict[str, dict[str, float]]
    cam_lesion_alignment: dict[str, float]
    status_message: str


def _softmax_np(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / np.sum(e)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


class DRScreeningEngine:
    """Loads trained Multi-Task DR weights (PyTorch or ONNX) and runs 3-task inference."""

    def __init__(
        self,
        checkpoint_path: Path = BEST_CHECKPOINT_PATH,
        onnx_path: Path = BEST_ONNX_PATH,
        metadata_path: Path = MODEL_METADATA_PATH,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.onnx_path = Path(onnx_path)
        self.metadata_path = Path(metadata_path)
        self.metadata: dict[str, Any] = self._load_metadata()

        self.image_size = tuple(self.metadata.get("image_size", IMAGE_SIZE))
        self.preprocess_mode = str(self.metadata.get("preprocess_mode", DEFAULT_PREPROCESS_MODE))
        self.backbone_name = str(self.metadata.get("backbone_name", BACKBONE_NAME))

        self.backend_mode = "untrained_preview"
        self.torch_model: Any = None
        self.onnx_session: Any = None
        self.device: Any = None
        self.load_error: str | None = None
        self._load_backend()

    @property
    def model_loaded(self) -> bool:
        """Return True when PyTorch or ONNX weights are active."""
        return self.backend_mode != "untrained_preview"

    def _load_metadata(self) -> dict[str, Any]:
        if self.metadata_path.exists():
            try:
                with open(self.metadata_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}

    def _load_backend(self) -> None:
        # 1. Try PyTorch checkpoint first (supports Grad-CAM natively)
        if self.checkpoint_path.exists():
            try:
                import torch
                from src.model import build_model

                ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
                backbone = ckpt.get("backbone_name", self.backbone_name)
                use_seg = bool(ckpt.get("use_segmentation", True))
                self.image_size = tuple(ckpt.get("image_size", self.image_size))
                self.preprocess_mode = str(ckpt.get("preprocess_mode", self.preprocess_mode))

                model = build_model(
                    backbone_name=backbone,
                    pretrained=False,
                    use_segmentation=use_seg,
                )
                model.load_state_dict(ckpt["state_dict"])
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                model.to(self.device).eval()
                self.torch_model = model
                self.backend_mode = "pytorch"
                return
            except Exception as exc:
                self.load_error = f"PyTorch backend unavailable ({exc})"

        # 2. Try ONNX Runtime fallback
        if self.onnx_path.exists():
            try:
                import onnxruntime as ort

                self.onnx_session = ort.InferenceSession(
                    str(self.onnx_path),
                    providers=["CPUExecutionProvider"],
                )
                self.backend_mode = "onnx"
                return
            except Exception as exc:
                self.load_error = f"ONNX backend unavailable ({exc})"

    def predict(
        self,
        rgb_image: np.ndarray,
        preprocess_mode_override: str | None = None,
        seg_threshold: float = SEG_THRESHOLD,
        gradcam_target_task: str = "severity",
    ) -> ScreeningResult:
        """Validate image, preprocess fundus, and run 3-task inference + explainability."""
        quality = validate_image_array(rgb_image)
        mode = preprocess_mode_override or self.preprocess_mode
        enhanced_rgb, cropped_rgb, _ = preprocess_fundus_image(
            rgb_image,
            image_size=self.image_size,
            mode=mode,
        )

        if self.backend_mode == "untrained_preview":
            msg = (
                "No trained model weights found in models/. Showing fundus quality validation "
                "and Ben Graham/CLAHE preprocessing preview only. Train the model using "
                "notebooks/train_colab_multitask_dr.ipynb and place best_multitask_dr.pt "
                "(or .onnx) into models/ to enable predictions."
            )
            if self.load_error:
                msg = f"{self.load_error}. {msg}"
            return ScreeningResult(
                model_loaded=False,
                backend_mode="untrained_preview",
                quality_report=quality,
                natural_cropped_rgb=cropped_rgb,
                preprocessed_rgb=enhanced_rgb,
                dr_detected=None,
                det_head_probability=None,
                derived_dr_probability=None,
                predicted_grade=None,
                predicted_grade_name="Model Not Loaded",
                grade_description="Trained weights are required for DR severity prediction.",
                referral_guidance="Load trained weights to generate screening guidance.",
                grade_probabilities={name: 0.0 for name in CLASS_NAMES.values()},
                gradcam_overlay_rgb=None,
                lesion_overlay_rgb=None,
                lesion_stats={},
                cam_lesion_alignment={},
                status_message=msg,
            )

        chw = to_model_tensor(enhanced_rgb, as_torch=False)[None, ...]  # (1, 3, H, W)
        cam_map: np.ndarray | None = None

        if self.backend_mode == "pytorch":
            import torch

            tensor_in = torch.from_numpy(chw).to(self.device)
            target_layer = self.torch_model.get_cam_target_layer()
            if target_layer is not None:
                extractor = GradCAMExtractor(self.torch_model, target_layer)
                try:
                    cam_map, info = extractor.generate(tensor_in, target_task=gradcam_target_task)
                    outputs = info["outputs"]
                finally:
                    extractor.close()
            else:
                with torch.no_grad():
                    outputs = {k: v.cpu() for k, v in self.torch_model(tensor_in).items()}

            det_logit = float(outputs["det_logits"][0].item())
            grade_logits = outputs["grade_logits"][0].numpy()
            seg_logits = outputs["seg_logits"][0].numpy()
        else:
            # ONNX Runtime inference
            input_name = self.onnx_session.get_inputs()[0].name
            det_out, grade_out, seg_out = self.onnx_session.run(None, {input_name: chw})
            det_logit = float(det_out[0])
            grade_logits = grade_out[0]
            seg_logits = seg_out[0]

        det_prob = float(_sigmoid_np(np.array(det_logit)))
        grade_probs = _softmax_np(grade_logits)
        derived_dr_prob = float(1.0 - grade_probs[0])
        pred_grade = int(np.argmax(grade_probs))
        dr_detected = bool(det_prob >= 0.5 or pred_grade > 0)

        seg_probs = _sigmoid_np(seg_logits) if seg_logits.shape[0] == NUM_LESION_CLASSES else np.zeros(
            (NUM_LESION_CLASSES, *self.image_size), dtype=np.float32
        )

        lesion_overlay, lesion_stats = overlay_lesion_masks_on_image(
            cropped_rgb, seg_probs, threshold=seg_threshold
        )

        gradcam_overlay = (
            overlay_heatmap_on_image(cropped_rgb, cam_map) if cam_map is not None else None
        )
        alignment = (
            compute_cam_lesion_alignment(cam_map, seg_probs, lesion_threshold=seg_threshold)
            if cam_map is not None
            else {}
        )

        return ScreeningResult(
            model_loaded=True,
            backend_mode=self.backend_mode,
            quality_report=quality,
            natural_cropped_rgb=cropped_rgb,
            preprocessed_rgb=enhanced_rgb,
            dr_detected=dr_detected,
            det_head_probability=round(det_prob, 4),
            derived_dr_probability=round(derived_dr_prob, 4),
            predicted_grade=pred_grade,
            predicted_grade_name=CLASS_NAMES[pred_grade],
            grade_description=CLASS_DESCRIPTIONS[pred_grade],
            referral_guidance=CLINICAL_REFERRAL_GUIDANCE[pred_grade],
            grade_probabilities={
                CLASS_NAMES[idx]: round(float(grade_probs[idx]), 4) for idx in range(len(CLASS_NAMES))
            },
            gradcam_overlay_rgb=gradcam_overlay,
            lesion_overlay_rgb=lesion_overlay,
            lesion_stats=lesion_stats,
            cam_lesion_alignment=alignment,
            status_message=f"Inference completed via {self.backend_mode.upper()} backend.",
        )

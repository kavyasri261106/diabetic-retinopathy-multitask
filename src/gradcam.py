"""Explainability utilities: Grad-CAM and Retinal Lesion Mask Visualization.

Provides:
1. True Grad-CAM on the shared EfficientNet-B3 encoder's final convolutional block.
2. Color-coded 4-lesion segmentation overlay (MA, HE, EX, SE) + lesion coverage stats.
3. Complementary Explainability Analysis comparing Grad-CAM attention with U-Net masks.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from config.config import LESION_CLASSES, LESION_COLORS_RGB, SEG_THRESHOLD


class GradCAMExtractor:
    """Compute Grad-CAM heatmaps on a MultiTaskDRModel target convolutional layer."""

    def __init__(self, model: Any, target_layer: Any) -> None:
        self.model = model
        self.target_layer = target_layer
        self._activations: Any = None
        self._gradients: Any = None
        self._handles: list[Any] = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        def forward_hook(_module: Any, _inputs: Any, output: Any) -> None:
            self._activations = output.detach()

        def backward_hook(_module: Any, _grad_in: Any, grad_out: Any) -> None:
            self._gradients = grad_out[0].detach()

        self._handles.append(self.target_layer.register_forward_hook(forward_hook))
        self._handles.append(self.target_layer.register_full_backward_hook(backward_hook))

    def close(self) -> None:
        """Detach forward/backward hooks to prevent memory leaks."""
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def generate(
        self,
        input_tensor: Any,
        target_task: str = "severity",
        target_class: int | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Run forward + backward pass and return normalized (H, W) Grad-CAM heatmap."""
        import torch

        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        x = input_tensor.clone().detach().requires_grad_(True)
        outputs = self.model(x)

        if target_task == "detection":
            score = outputs["det_logits"][0]
            chosen_class = 1
        else:
            logits = outputs["grade_logits"][0]
            chosen_class = int(torch.argmax(logits).item()) if target_class is None else int(target_class)
            score = logits[chosen_class]

        score.backward()

        if self._activations is None or self._gradients is None:
            h, w = input_tensor.shape[2], input_tensor.shape[3]
            return np.zeros((h, w), dtype=np.float32), outputs

        acts = self._activations[0]  # (C, h, w)
        grads = self._gradients[0]  # (C, h, w)
        weights = grads.mean(dim=(1, 2), keepdim=True)
        cam = (weights * acts).sum(dim=0)
        cam = torch.relu(cam).cpu().numpy()

        cam_max = float(cam.max())
        if cam_max > 1e-8:
            cam = cam / cam_max
        else:
            cam = np.zeros_like(cam)

        target_hw = (input_tensor.shape[3], input_tensor.shape[2])  # (W, H)
        cam_resized = cv2.resize(cam.astype(np.float32), target_hw, interpolation=cv2.INTER_CUBIC)
        cam_resized = np.clip(cam_resized, 0.0, 1.0)
        return cam_resized, {
            "target_task": target_task,
            "target_class": chosen_class,
            "outputs": {k: v.detach().cpu() for k, v in outputs.items()},
        }


def overlay_heatmap_on_image(
    rgb_img: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.42,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """Blend a normalized [0, 1] Grad-CAM heatmap onto an RGB retinal image."""
    h, w = rgb_img.shape[:2]
    if heatmap.shape[:2] != (h, w):
        heatmap = cv2.resize(heatmap.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

    heat_u8 = np.uint8(np.clip(heatmap, 0.0, 1.0) * 255)
    bgr_map = cv2.applyColorMap(heat_u8, colormap)
    rgb_map = cv2.cvtColor(bgr_map, cv2.COLOR_BGR2RGB)

    # Mask out black background corners so overlay stays cleanly inside the fundus circle
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
    fov = (gray > 8)[:, :, None].astype(np.float32)

    blended = rgb_img.astype(np.float32) * (1.0 - alpha * fov) + rgb_map.astype(np.float32) * (
        alpha * fov
    )
    return np.clip(blended, 0, 255).astype(np.uint8)


def overlay_lesion_masks_on_image(
    rgb_img: np.ndarray,
    lesion_probs: np.ndarray,
    threshold: float = SEG_THRESHOLD,
    alpha: float = 0.55,
) -> tuple[np.ndarray, dict[str, dict[str, float]]]:
    """Overlay color-coded 4-lesion segmentation masks on the retinal fundus image.

    Args:
        rgb_img: Natural RGB image (H, W, 3).
        lesion_probs: Probability map (4, H, W) or (H, W, 4) in [0, 1].
        threshold: Binary mask threshold.
        alpha: Overlay opacity.

    Returns:
        overlay_rgb: Annotated RGB image with translucent fills & contours.
        lesion_stats: Coverage % and max confidence for each lesion type.
    """
    h, w = rgb_img.shape[:2]
    if lesion_probs.ndim == 3 and lesion_probs.shape[0] == len(LESION_CLASSES):
        probs_hwc = np.transpose(lesion_probs, (1, 2, 0))
    else:
        probs_hwc = lesion_probs

    if probs_hwc.shape[:2] != (h, w):
        probs_hwc = cv2.resize(probs_hwc.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
    fov_pixels = max(1, int(np.sum(gray > 8)))

    canvas = rgb_img.astype(np.float32).copy()
    lesion_stats: dict[str, dict[str, float]] = {}

    for idx, lesion_name in enumerate(LESION_CLASSES):
        p_map = probs_hwc[:, :, idx]
        binary = (p_map >= threshold).astype(np.uint8)
        pixel_count = int(np.sum(binary))
        coverage_pct = 100.0 * pixel_count / fov_pixels
        max_conf = float(np.max(p_map)) if p_map.size > 0 else 0.0

        lesion_stats[lesion_name] = {
            "pixel_count": pixel_count,
            "fov_coverage_pct": round(coverage_pct, 3),
            "max_confidence": round(max_conf, 4),
            "detected": bool(pixel_count > 0),
        }

        if pixel_count == 0:
            continue

        color = np.array(LESION_COLORS_RGB[lesion_name], dtype=np.float32)
        mask_3d = binary[:, :, None].astype(np.float32)
        canvas = canvas * (1.0 - alpha * mask_3d) + color[None, None, :] * (alpha * mask_3d)

        # Draw crisp contour outlines so tiny microaneurysms remain visible
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, tuple(int(c) for c in color), thickness=1)

    return np.clip(canvas, 0, 255).astype(np.uint8), lesion_stats


def compute_cam_lesion_alignment(
    cam_heatmap: np.ndarray,
    lesion_probs: np.ndarray,
    cam_threshold: float = 0.5,
    lesion_threshold: float = SEG_THRESHOLD,
) -> dict[str, float]:
    """Quantify spatial agreement between Grad-CAM hot regions and predicted lesion masks."""
    if lesion_probs.ndim == 3 and lesion_probs.shape[0] == len(LESION_CLASSES):
        probs_hwc = np.transpose(lesion_probs, (1, 2, 0))
    else:
        probs_hwc = lesion_probs

    union_lesion = np.max(probs_hwc, axis=2) >= lesion_threshold
    if cam_heatmap.shape[:2] != union_lesion.shape[:2]:
        cam_heatmap = cv2.resize(
            cam_heatmap.astype(np.float32),
            (union_lesion.shape[1], union_lesion.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )

    cam_hot = cam_heatmap >= cam_threshold
    lesion_pixels = int(np.sum(union_lesion))
    cam_pixels = int(np.sum(cam_hot))
    overlap = int(np.sum(cam_hot & union_lesion))
    union = int(np.sum(cam_hot | union_lesion))

    return {
        "lesion_recall_by_cam": round(overlap / lesion_pixels, 4) if lesion_pixels > 0 else 0.0,
        "cam_precision_on_lesions": round(overlap / cam_pixels, 4) if cam_pixels > 0 else 0.0,
        "cam_lesion_iou": round(overlap / union, 4) if union > 0 else 0.0,
    }

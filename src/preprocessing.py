"""Retinal fundus preprocessing, mask alignment, augmentation, and PyTorch Dataset.

Implements standard ophthalmic preprocessing techniques:
1. Automatic dark-border cropping around the retinal Field of View (FOV)
2. Ben Graham's local-average Gaussian subtraction for cross-camera illumination normalization
3. CLAHE contrast enhancement on the LAB luminance channel
4. Hybrid Ben Graham + CLAHE blending to preserve subtle hemorrhages and exudates
5. Pixel-aligned geometric/photometric augmentations for images + 4-channel lesion masks
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from config.config import (
    DEFAULT_PREPROCESS_MODE,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    NUM_LESION_CLASSES,
)


def load_rgb_image(image_path: str | Path) -> np.ndarray:
    """Read an image from disk as an RGB uint8 numpy array."""
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_lesion_masks(
    mask_paths: list[str | Path | None],
    target_hw: tuple[int, int] | None = None,
) -> np.ndarray:
    """Load 4-channel binary lesion masks (H, W, 4) float32 in {0.0, 1.0}.

    Missing mask paths yield all-zero channels so partial annotations work cleanly.
    """
    if target_hw is None:
        # Infer from first valid mask
        for p in mask_paths:
            if p and str(p).strip() and Path(str(p)).exists():
                m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                if m is not None:
                    target_hw = m.shape[:2]
                    break
    if target_hw is None:
        target_hw = IMAGE_SIZE

    h, w = target_hw
    masks = np.zeros((h, w, NUM_LESION_CLASSES), dtype=np.float32)

    for idx in range(min(len(mask_paths), NUM_LESION_CLASSES)):
        p = mask_paths[idx]
        if not p or not str(p).strip():
            continue
        path = Path(str(p))
        if not path.exists():
            continue
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            # Handle multi-channel TIF masks if needed
            color_m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if color_m is None:
                continue
            gray = color_m[..., 0] if color_m.ndim == 3 else color_m
        if gray.shape[:2] != (h, w):
            gray = cv2.resize(gray, (w, h), interpolation=cv2.INTER_NEAREST)
        masks[:, :, idx] = (gray > 0).astype(np.float32)

    return masks


def crop_black_borders(
    rgb_img: np.ndarray,
    masks: np.ndarray | None = None,
    tol: int = 7,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Crop black margins surrounding the circular retinal fundus image."""
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
    fg_mask = gray > tol
    if not np.any(fg_mask):
        return rgb_img, masks

    rows = np.any(fg_mask, axis=1)
    cols = np.any(fg_mask, axis=0)
    y_min, y_max = np.where(rows)[0][[0, -1]]
    x_min, x_max = np.where(cols)[0][[0, -1]]

    # Guard against degenerate crops
    if (y_max - y_min) < 16 or (x_max - x_min) < 16:
        return rgb_img, masks

    cropped_img = rgb_img[y_min : y_max + 1, x_min : x_max + 1]
    cropped_masks = masks[y_min : y_max + 1, x_min : x_max + 1] if masks is not None else None
    return cropped_img, cropped_masks


def apply_circular_fov_mask(rgb_img: np.ndarray, radius_scale: float = 0.96) -> np.ndarray:
    """Zero out outer corner artifacts outside the circular retinal field of view."""
    h, w = rgb_img.shape[:2]
    center = (w // 2, h // 2)
    radius = int(min(h, w) * 0.5 * radius_scale)
    circle = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(circle, center, radius, 1, thickness=-1)
    return rgb_img * circle[:, :, None]


def apply_ben_graham(rgb_img: np.ndarray, sigma_ratio: float = 0.05) -> np.ndarray:
    """Apply Ben Graham's local-average Gaussian subtraction filter."""
    h, w = rgb_img.shape[:2]
    sigma = max(3.0, min(h, w) * sigma_ratio)
    blurred = cv2.GaussianBlur(rgb_img, (0, 0), sigmaX=sigma, sigmaY=sigma)
    enhanced = cv2.addWeighted(rgb_img, 4.0, blurred, -4.0, 128.0)
    return apply_circular_fov_mask(np.clip(enhanced, 0, 255).astype(np.uint8))


def apply_clahe_rgb(
    rgb_img: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply CLAHE contrast enhancement on the LAB L-channel."""
    lab = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge((l_eq, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def preprocess_fundus_image(
    rgb_img: np.ndarray,
    image_size: tuple[int, int] = IMAGE_SIZE,
    mode: str = DEFAULT_PREPROCESS_MODE,
    masks: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Full fundus preprocessing pipeline returning (enhanced_rgb, cropped_rgb, masks).

    Args:
        rgb_img: Input uint8 RGB image.
        image_size: Target (height, width).
        mode: One of "standard", "clahe", "ben_graham", or "hybrid".
        masks: Optional (H, W, C) lesion masks aligned with rgb_img.

    Returns:
        enhanced_rgb: Preprocessed uint8 RGB image at target size.
        cropped_rgb: Border-cropped, resized natural RGB image for UI visualization.
        resized_masks: Resized masks at target size, or None.
    """
    cropped, cropped_masks = crop_black_borders(rgb_img, masks=masks)
    target_h, target_w = image_size
    resized_cropped = cv2.resize(cropped, (target_w, target_h), interpolation=cv2.INTER_AREA)

    resized_masks: np.ndarray | None = None
    if cropped_masks is not None:
        resized_masks = cv2.resize(
            cropped_masks, (target_w, target_h), interpolation=cv2.INTER_NEAREST
        )
        if resized_masks.ndim == 2:
            resized_masks = resized_masks[:, :, None]

    mode_norm = mode.lower().strip()
    if mode_norm == "standard":
        enhanced = resized_cropped.copy()
    elif mode_norm == "clahe":
        enhanced = apply_clahe_rgb(resized_cropped)
    elif mode_norm == "ben_graham":
        enhanced = apply_ben_graham(resized_cropped)
    elif mode_norm == "hybrid":
        clahe_img = apply_clahe_rgb(resized_cropped, clip_limit=2.0)
        bg_img = apply_ben_graham(clahe_img)
        # Blend preserves both natural lesion color cues and normalized local contrast
        enhanced = cv2.addWeighted(clahe_img, 0.45, bg_img, 0.55, 0.0)
    else:
        raise ValueError(
            f"Unknown preprocess mode '{mode}'. Choose from standard, clahe, ben_graham, hybrid."
        )

    return enhanced.astype(np.uint8), resized_cropped.astype(np.uint8), resized_masks


def to_model_tensor(rgb_uint8: np.ndarray, as_torch: bool = False) -> Any:
    """Convert uint8 RGB image (H, W, 3) to ImageNet-normalized CHW float32 array/tensor."""
    img = rgb_uint8.astype(np.float32) / 255.0
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    norm = (img - mean) / std
    chw = np.transpose(norm, (2, 0, 1)).astype(np.float32)

    if as_torch:
        import torch

        return torch.from_numpy(chw)
    return chw


def augment_image_and_masks(
    rgb_uint8: np.ndarray,
    masks: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Apply synchronized ophthalmic augmentations to fundus image and lesion masks."""
    if rng is None:
        rng = np.random.default_rng()

    img = rgb_uint8.copy()
    m = masks.copy() if masks is not None else None
    h, w = img.shape[:2]

    # Random horizontal & vertical flips
    if rng.random() < 0.5:
        img = np.fliplr(img)
        if m is not None:
            m = np.fliplr(m)
    if rng.random() < 0.5:
        img = np.flipud(img)
        if m is not None:
            m = np.flipud(m)

    # Random full-circle rotation + mild scale/shift (retinal fundus is rotation-invariant)
    angle = float(rng.uniform(-180.0, 180.0))
    scale = float(rng.uniform(0.92, 1.08))
    tx = float(rng.uniform(-0.04, 0.04) * w)
    ty = float(rng.uniform(-0.04, 0.04) * h)
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    matrix[0, 2] += tx
    matrix[1, 2] += ty

    img = cv2.warpAffine(
        img, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )
    if m is not None:
        m = cv2.warpAffine(
            m, matrix, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )
        if m.ndim == 2:
            m = m[:, :, None]

    # Photometric jitter (image only, never masks)
    if rng.random() < 0.7:
        alpha = float(rng.uniform(0.88, 1.12))  # contrast
        beta = float(rng.uniform(-14.0, 14.0))  # brightness
        img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    return np.ascontiguousarray(img), (np.ascontiguousarray(m) if m is not None else None)


class RetinalMultiTaskDataset:
    """PyTorch-compatible dataset supporting partial supervision across APTOS and IDRiD."""

    def __init__(
        self,
        manifest: pd.DataFrame | str | Path,
        image_size: tuple[int, int] = IMAGE_SIZE,
        preprocess_mode: str = DEFAULT_PREPROCESS_MODE,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.df = pd.read_csv(manifest) if not isinstance(manifest, pd.DataFrame) else manifest.copy()
        self.image_size = image_size
        self.preprocess_mode = preprocess_mode
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        import torch

        row = self.df.iloc[idx]
        rgb = load_rgb_image(row["image_path"])

        has_seg = bool(row.get("has_seg_mask", False))
        mask_cols = ["mask_ma_path", "mask_he_path", "mask_ex_path", "mask_se_path"]
        raw_masks: np.ndarray | None = None
        if has_seg:
            mask_paths = [row.get(col, "") for col in mask_cols]
            raw_masks = load_lesion_masks(mask_paths, target_hw=rgb.shape[:2])

        enhanced, _, resized_masks = preprocess_fundus_image(
            rgb,
            image_size=self.image_size,
            mode=self.preprocess_mode,
            masks=raw_masks,
        )

        if resized_masks is None:
            resized_masks = np.zeros((*self.image_size, NUM_LESION_CLASSES), dtype=np.float32)

        if self.augment:
            enhanced, aug_masks = augment_image_and_masks(enhanced, resized_masks, rng=self.rng)
            if aug_masks is not None:
                resized_masks = aug_masks

        image_tensor = to_model_tensor(enhanced, as_torch=True)
        mask_chw = np.transpose(resized_masks, (2, 0, 1)).astype(np.float32)

        severity_label = int(row.get("severity_label", -1))
        dr_label = int(row.get("dr_label", -1))
        if dr_label < 0 and severity_label >= 0:
            dr_label = int(severity_label > 0)

        return {
            "image": image_tensor,
            "dr_label": torch.tensor(dr_label, dtype=torch.float32),
            "severity_label": torch.tensor(severity_label, dtype=torch.long),
            "lesion_mask": torch.from_numpy(mask_chw),
            "has_seg_mask": torch.tensor(has_seg, dtype=torch.bool),
            "dataset": str(row.get("dataset", "unknown")),
            "image_id": str(row.get("image_id", idx)),
        }

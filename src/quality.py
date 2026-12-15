"""Retinal fundus image quality validation utilities.

Checks file readability, resolution, exposure (brightness), contrast,
sharpness (Laplacian variance), and circular field-of-view coverage before
running model inference.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from config.config import (
    MAX_BRIGHTNESS,
    MIN_BLUR_LAPLACIAN_VAR,
    MIN_BRIGHTNESS,
    MIN_CONTRAST_STD,
    MIN_IMAGE_HEIGHT,
    MIN_IMAGE_WIDTH,
    SUPPORTED_EXTENSIONS,
)


@dataclass
class QualityReport:
    """Structured quality assessment for an input retinal image."""

    passed: bool
    width: int
    height: int
    brightness: float
    contrast: float
    blur_score: float
    fov_coverage: float
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert report to a JSON-serializable dictionary."""
        return asdict(self)


def validate_image_array(rgb_image: np.ndarray) -> QualityReport:
    """Validate an RGB uint8 fundus image array for quality and integrity."""
    errors: list[str] = []
    warnings: list[str] = []

    if rgb_image is None or not isinstance(rgb_image, np.ndarray) or rgb_image.ndim != 3:
        return QualityReport(
            passed=False,
            width=0,
            height=0,
            brightness=0.0,
            contrast=0.0,
            blur_score=0.0,
            fov_coverage=0.0,
            errors=["Invalid image array: expected 3-channel RGB image."],
        )

    height, width, channels = rgb_image.shape
    if channels not in (3, 4):
        errors.append(f"Unsupported channel count ({channels}); expected 3 RGB channels.")

    if width < MIN_IMAGE_WIDTH or height < MIN_IMAGE_HEIGHT:
        errors.append(
            f"Resolution {width}x{height} is below minimum {MIN_IMAGE_WIDTH}x{MIN_IMAGE_HEIGHT}."
        )

    rgb = rgb_image[:, :, :3]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Measure retinal FOV coverage (pixels above dark background threshold)
    fov_mask = gray > 10
    fov_coverage = float(np.mean(fov_mask))

    # Measure brightness/contrast inside FOV when available so black borders don't skew metrics
    active_pixels = gray[fov_mask] if np.any(fov_mask) else gray.ravel()
    brightness = float(np.mean(active_pixels))
    contrast = float(np.std(active_pixels))
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    if fov_coverage < 0.12:
        errors.append(
            f"Retinal field-of-view coverage is too low ({fov_coverage:.1%}); image appears mostly blank."
        )
    if brightness < MIN_BRIGHTNESS:
        errors.append(f"Image is severely underexposed (brightness={brightness:.1f}).")
    elif brightness < 25.0:
        warnings.append(f"Image appears dark (brightness={brightness:.1f}); accuracy may drop.")

    if brightness > MAX_BRIGHTNESS:
        errors.append(f"Image is severely overexposed (brightness={brightness:.1f}).")

    if contrast < MIN_CONTRAST_STD:
        errors.append(f"Image contrast is too low (std={contrast:.1f}).")

    if blur_score < MIN_BLUR_LAPLACIAN_VAR:
        warnings.append(
            f"Image may be blurry (Laplacian variance={blur_score:.1f} < {MIN_BLUR_LAPLACIAN_VAR})."
        )

    return QualityReport(
        passed=len(errors) == 0,
        width=int(width),
        height=int(height),
        brightness=round(brightness, 2),
        contrast=round(contrast, 2),
        blur_score=round(blur_score, 2),
        fov_coverage=round(fov_coverage, 4),
        errors=errors,
        warnings=warnings,
    )


def validate_image_file(image_path: str | Path) -> QualityReport:
    """Load an image file from disk and run quality validation."""
    path = Path(image_path)
    if not path.exists():
        return QualityReport(
            passed=False,
            width=0,
            height=0,
            brightness=0.0,
            contrast=0.0,
            blur_score=0.0,
            fov_coverage=0.0,
            errors=[f"File does not exist: {path}"],
        )

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        return QualityReport(
            passed=False,
            width=0,
            height=0,
            brightness=0.0,
            contrast=0.0,
            blur_score=0.0,
            fov_coverage=0.0,
            errors=[f"Unsupported file extension '{path.suffix}'. Supported: {SUPPORTED_EXTENSIONS}"],
        )

    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        return QualityReport(
            passed=False,
            width=0,
            height=0,
            brightness=0.0,
            contrast=0.0,
            blur_score=0.0,
            fov_coverage=0.0,
            errors=[f"Failed to decode image file: {path}"],
        )

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return validate_image_array(rgb)

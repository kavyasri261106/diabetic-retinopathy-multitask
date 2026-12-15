"""Central configuration for the Multi-Task Diabetic Retinopathy Framework.

All shared constants—paths, 5-stage DR severity labels, 4-lesion segmentation
classes, image dimensions, quality check thresholds, preprocessing settings, and
training hyperparameters—live here so that training, evaluation, Grad-CAM, and
Streamlit inference stay consistent.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
APTOS_DIR: Path = RAW_DATA_DIR / "aptos2019"
IDRID_DIR: Path = RAW_DATA_DIR / "idrid"
EYEPACS_DIR: Path = RAW_DATA_DIR / "eyepacs"
MESSIDOR_DIR: Path = RAW_DATA_DIR / "messidor"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
MANIFESTS_DIR: Path = PROCESSED_DATA_DIR / "manifests"

MODELS_DIR: Path = PROJECT_ROOT / "models"
CHECKPOINTS_DIR: Path = MODELS_DIR / "checkpoints"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
ASSETS_DIR: Path = PROJECT_ROOT / "assets"

# ---------------------------------------------------------------------------
# Task 1 & 2: Binary DR Detection & 5-Stage Severity Classes (ICDR Scale)
# ---------------------------------------------------------------------------
BINARY_DR_NAMES: dict[int, str] = {
    0: "No DR",
    1: "DR Detected",
}

CLASS_NAMES: dict[int, str] = {
    0: "No DR",
    1: "Mild DR",
    2: "Moderate DR",
    3: "Severe DR",
    4: "Proliferative DR",
}

CLASS_DESCRIPTIONS: dict[int, str] = {
    0: "No visible signs of diabetic retinopathy in the retinal fundus image.",
    1: "Early stage NPDR: microaneurysms only.",
    2: "Moderate NPDR: more than microaneurysms, but less than severe DR.",
    3: "Severe NPDR: extensive intraretinal hemorrhages or venous beading.",
    4: "Proliferative DR: neovascularization or vitreous/preretinal hemorrhage.",
}

CLINICAL_REFERRAL_GUIDANCE: dict[int, str] = {
    0: "Routine annual retinal screening recommended (academic reference).",
    1: "Follow-up retinal monitoring within 6-12 months (academic reference).",
    2: "Ophthalmologist evaluation recommended within 3-6 months (academic reference).",
    3: "Prompt specialist referral recommended (academic reference).",
    4: "Urgent ophthalmologist referral required (academic reference).",
}

NUM_CLASSES: int = len(CLASS_NAMES)

# ---------------------------------------------------------------------------
# Task 3: Retinal Lesion Segmentation Classes (IDRiD 4-Lesion Standard)
# ---------------------------------------------------------------------------
LESION_CLASSES: list[str] = [
    "Microaneurysms",
    "Hemorrhages",
    "Hard Exudates",
    "Soft Exudates",
]

LESION_SHORT_CODES: list[str] = ["MA", "HE", "EX", "SE"]
NUM_LESION_CLASSES: int = len(LESION_CLASSES)

# RGB colors for lesion overlays
LESION_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "Microaneurysms": (255, 65, 54),    # Bright Red
    "Hemorrhages": (255, 133, 27),      # Orange
    "Hard Exudates": (255, 220, 0),     # Yellow
    "Soft Exudates": (0, 212, 255),     # Cyan
}

# IDRiD canonical folder/keyword mapping for automatic mask discovery
IDRID_LESION_FOLDER_HINTS: dict[str, tuple[str, ...]] = {
    "Microaneurysms": ("microaneurysms", "1. microaneurysms", "_ma"),
    "Hemorrhages": ("haemorrhages", "hemorrhages", "2. haemorrhages", "_he"),
    "Hard Exudates": ("hard exudates", "3. hard exudates", "_ex"),
    "Soft Exudates": ("soft exudates", "4. soft exudates", "_se"),
}

# ---------------------------------------------------------------------------
# Reproducibility & Dataset Splitting
# ---------------------------------------------------------------------------
RANDOM_SEED: int = 42
TRAIN_RATIO: float = 0.80
VAL_RATIO: float = 0.0
TEST_RATIO: float = 0.20
# Internal validation slice carved from the 80% training pool for early stopping
# without touching the strictly held-out 20% test set.
INTERNAL_VAL_RATIO_FROM_TRAIN: float = 0.10

# ---------------------------------------------------------------------------
# Image Preprocessing & Quality Validation
# ---------------------------------------------------------------------------
# 384x384 is divisible by 32 (required for EfficientNet-B3 U-Net skip levels)
# and preserves fine microaneurysm detail better than 224x224.
IMAGE_SIZE: tuple[int, int] = (384, 384)
IMAGE_CHANNELS: int = 3
INPUT_SHAPE: tuple[int, int, int] = (IMAGE_CHANNELS, *IMAGE_SIZE)

DEFAULT_PREPROCESS_MODE: str = "hybrid"  # "ben_graham", "clahe", "hybrid", or "standard"
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

SUPPORTED_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".tif", ".tiff")
MIN_IMAGE_WIDTH: int = 128
MIN_IMAGE_HEIGHT: int = 128
MIN_BRIGHTNESS: float = 8.0
MAX_BRIGHTNESS: float = 245.0
MIN_CONTRAST_STD: float = 8.0
MIN_BLUR_LAPLACIAN_VAR: float = 12.0

# ---------------------------------------------------------------------------
# Model & Training Hyperparameters
# ---------------------------------------------------------------------------
BACKBONE_NAME: str = "efficientnet_b3"
SUPPORTED_BACKBONES: tuple[str, ...] = (
    "efficientnet_b3",
    "efficientnet_b0",
    "resnet50",
    "vit_base_patch16_384",
)

BATCH_SIZE: int = 16
NUM_WORKERS: int = 0 if os.name == "nt" else 2
WARMUP_EPOCHS: int = 6
FINETUNE_EPOCHS: int = 30
WARMUP_LR: float = 1e-3
ENCODER_LR: float = 1.5e-4
HEAD_LR: float = 5e-4
WEIGHT_DECAY: float = 1e-4
EARLY_STOPPING_PATIENCE: int = 7
GRAD_CLIP_NORM: float = 1.0
USE_EMA: bool = True
EMA_DECAY: float = 0.999

# Multi-task loss weights
LAMBDA_DET: float = 0.5
LAMBDA_GRADE: float = 1.0
LAMBDA_SEG: float = 1.2
FOCAL_GAMMA: float = 2.0
LABEL_SMOOTHING: float = 0.05
SEG_THRESHOLD: float = 0.45

# ---------------------------------------------------------------------------
# Saved Artifact Paths
# ---------------------------------------------------------------------------
BEST_CHECKPOINT_PATH: Path = MODELS_DIR / "best_multitask_dr.pt"
BEST_ONNX_PATH: Path = MODELS_DIR / "best_multitask_dr.onnx"
BASELINE_CHECKPOINT_PATH: Path = MODELS_DIR / "baseline_cls_dr.pt"
MODEL_METADATA_PATH: Path = MODELS_DIR / "model_metadata.json"
CLASS_MAPPING_PATH: Path = MODELS_DIR / "class_mapping.json"

# ---------------------------------------------------------------------------
# Medical Disclaimer
# ---------------------------------------------------------------------------
MEDICAL_DISCLAIMER: str = (
    "ACADEMIC PROTOTYPE DISCLAIMER: This system is an explainable multi-task deep "
    "learning research prototype for Diabetic Retinopathy detection, severity grading, "
    "and retinal lesion localization. It is NOT a clinically validated diagnostic tool. "
    "Outputs, Grad-CAM heatmaps, and lesion masks must NOT be used for clinical "
    "diagnosis or treatment decisions. Always consult a qualified ophthalmologist."
)

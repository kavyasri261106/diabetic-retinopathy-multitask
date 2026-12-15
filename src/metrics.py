"""Evaluation metrics for DR Detection, 5-Stage Grading, and Lesion Localization.

Includes:
- Quadratic Weighted Kappa (QWK), Accuracy, Balanced Accuracy, Macro F1, Confusion Matrix
- Binary Detection Head vs Derived Detection (1 - P(Grade 0)) comparative metrics
- Per-lesion Dice Coefficient, IoU (Jaccard), and Pixel Sensitivity
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from config.config import CLASS_NAMES, LESION_CLASSES, SEG_THRESHOLD


def compute_qwk(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Quadratic Weighted Kappa for ordinal DR severity grading."""
    if len(y_true) == 0:
        return 0.0
    # Guard against single-class edge case in tiny batches
    if len(np.unique(y_true)) < 2 and len(np.unique(y_pred)) < 2:
        return 1.0 if np.array_equal(y_true, y_pred) else 0.0
    return float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))


def compute_grading_metrics(
    y_true: np.ndarray,
    grade_probs: np.ndarray,
) -> dict[str, Any]:
    """Compute comprehensive 5-stage DR severity grading metrics."""
    valid = y_true >= 0
    y_t = y_true[valid].astype(int)
    probs = grade_probs[valid]
    if len(y_t) == 0:
        return {"count": 0, "accuracy": 0.0, "qwk": 0.0, "macro_f1": 0.0}

    y_pred = np.argmax(probs, axis=1)
    labels = list(range(len(CLASS_NAMES)))
    target_names = [CLASS_NAMES[i] for i in labels]

    cm = confusion_matrix(y_t, y_pred, labels=labels)
    report = classification_report(
        y_t,
        y_pred,
        labels=labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )

    return {
        "count": int(len(y_t)),
        "accuracy": float(accuracy_score(y_t, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_t, y_pred)),
        "macro_f1": float(f1_score(y_t, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_t, y_pred, average="weighted", zero_division=0)),
        "precision_macro": float(precision_score(y_t, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_t, y_pred, average="macro", zero_division=0)),
        "qwk": compute_qwk(y_t, y_pred),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }


def _binary_stats(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    has_both = len(np.unique(y_true)) == 2
    roc_auc = float(roc_auc_score(y_true, probs)) if has_both else 0.0
    pr_auc = float(average_precision_score(y_true, probs)) if has_both else 0.0

    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }


def compare_binary_vs_derived_detection(
    y_bin_true: np.ndarray,
    det_head_probs: np.ndarray,
    grade_probs: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compare dedicated DR detection head vs derived 1 - P(Grade 0) probability."""
    valid = y_bin_true >= 0
    y_t = y_bin_true[valid].astype(int)
    if len(y_t) == 0:
        return {"count": 0, "binary_head": {}, "derived_from_grading": {}}

    det_p = det_head_probs[valid]
    derived_p = 1.0 - grade_probs[valid, 0]

    head_metrics = _binary_stats(y_t, det_p, threshold=threshold)
    derived_metrics = _binary_stats(y_t, derived_p, threshold=threshold)

    return {
        "count": int(len(y_t)),
        "binary_head": head_metrics,
        "derived_from_grading": derived_metrics,
        "auc_delta_head_minus_derived": round(
            head_metrics["roc_auc"] - derived_metrics["roc_auc"], 4
        ),
    }


def compute_segmentation_metrics(
    pred_probs: np.ndarray,
    true_masks: np.ndarray,
    has_seg_mask: np.ndarray | None = None,
    threshold: float = SEG_THRESHOLD,
) -> dict[str, Any]:
    """Compute per-lesion Dice, IoU, and pixel sensitivity on segmentation-labeled samples."""
    if has_seg_mask is not None:
        mask_idx = np.asarray(has_seg_mask, dtype=bool)
        pred_probs = pred_probs[mask_idx]
        true_masks = true_masks[mask_idx]

    if len(pred_probs) == 0:
        return {"count": 0, "mean_dice": 0.0, "mean_iou": 0.0, "per_lesion": {}}

    preds = (pred_probs >= threshold).astype(np.float32)
    targets = (true_masks > 0.5).astype(np.float32)

    per_lesion: dict[str, dict[str, float]] = {}
    dices: list[float] = []
    ious: list[float] = []

    eps = 1e-6
    for ch_idx, lesion_name in enumerate(LESION_CLASSES):
        p_ch = preds[:, ch_idx]
        t_ch = targets[:, ch_idx]

        # Evaluate across images where the lesion or prediction is present, plus overall micro Dice
        tp = float(np.sum(p_ch * t_ch))
        fp = float(np.sum(p_ch * (1.0 - t_ch)))
        fn = float(np.sum((1.0 - p_ch) * t_ch))

        dice = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)
        iou = (tp + eps) / (tp + fp + fn + eps)
        sensitivity = (tp + eps) / (tp + fn + eps)

        per_lesion[lesion_name] = {
            "dice": round(dice, 4),
            "iou": round(iou, 4),
            "pixel_sensitivity": round(sensitivity, 4),
        }
        dices.append(dice)
        ious.append(iou)

    return {
        "count": int(len(pred_probs)),
        "mean_dice": round(float(np.mean(dices)), 4),
        "mean_iou": round(float(np.mean(ious)), 4),
        "per_lesion": per_lesion,
    }

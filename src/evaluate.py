"""Evaluation visualization and cross-dataset benchmarking utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import roc_curve

from config.config import CLASS_NAMES, FIGURES_DIR


def plot_training_history(history: list[dict[str, Any]], out_path: Path) -> Path | None:
    """Plot training/validation loss, accuracy, QWK, and segmentation Dice."""
    if not history:
        return None
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    axes[0].plot(epochs, [h["train_loss"] for h in history], label="Train Loss", marker="o", ms=3)
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="Val Loss", marker="s", ms=3)
    axes[0].set_title("Multi-Task Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [h["val_accuracy"] for h in history], label="Val Accuracy", marker="o", ms=3)
    axes[1].plot(epochs, [h["val_qwk"] for h in history], label="Val QWK", marker="^", ms=3)
    axes[1].set_title("Severity Grading Performance")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(epochs, [h["val_det_auc"] for h in history], label="Val Binary ROC-AUC", marker="o", ms=3)
    axes[2].plot(epochs, [h["val_mean_dice"] for h in history], label="Val Lesion Dice", marker="d", ms=3)
    axes[2].set_title("Detection AUC & Lesion Dice")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylim(0.0, 1.05)
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_confusion_matrix(cm: np.ndarray | list[list[int]], out_path: Path) -> Path | None:
    """Save normalized + raw count 5-class DR confusion matrix."""
    cm_arr = np.asarray(cm, dtype=np.float64)
    if cm_arr.size == 0:
        return None

    row_sums = cm_arr.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm_arr, np.where(row_sums == 0, 1.0, row_sums))
    labels = [CLASS_NAMES[i] for i in range(len(CLASS_NAMES))]

    annot = np.empty_like(cm_arr, dtype=object)
    for r in range(cm_arr.shape[0]):
        for c in range(cm_arr.shape[1]):
            annot[r, c] = f"{int(cm_arr[r, c])}\n({cm_norm[r, c]:.1%})"

    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=True,
        ax=ax,
    )
    ax.set_xlabel("Predicted Severity Grade")
    ax.set_ylabel("True Severity Grade")
    ax.set_title("5-Stage DR Severity Confusion Matrix")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_binary_vs_derived_roc(
    y_dr: np.ndarray,
    det_probs: np.ndarray,
    grade_probs: np.ndarray,
    det_summary: dict[str, Any],
    out_path: Path,
) -> Path | None:
    """Plot ROC curves comparing Dedicated Binary Head vs Derived 1 - P(Grade 0)."""
    valid = y_dr >= 0
    y_t = y_dr[valid].astype(int)
    if len(y_t) == 0 or len(np.unique(y_t)) < 2:
        return None

    det_p = det_probs[valid]
    derived_p = 1.0 - grade_probs[valid, 0]

    fpr_h, tpr_h, _ = roc_curve(y_t, det_p)
    fpr_d, tpr_d, _ = roc_curve(y_t, derived_p)
    auc_h = det_summary.get("binary_head", {}).get("roc_auc", 0.0)
    auc_d = det_summary.get("derived_from_grading", {}).get("roc_auc", 0.0)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot(fpr_h, tpr_h, label=f"Dedicated Binary Head (AUC = {auc_h:.4f})", lw=2.2)
    ax.plot(fpr_d, tpr_d, label=f"Derived 1 - P(Grade 0) (AUC = {auc_d:.4f})", lw=2.2, linestyle="--")
    ax.plot([0, 1], [0, 1], "k:", alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("DR Detection: Dedicated Head vs Derived Grading")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_lesion_metrics(seg_metrics: dict[str, Any], out_path: Path) -> Path | None:
    """Plot per-lesion Dice and IoU scores for MA, HE, EX, and SE."""
    per_lesion = seg_metrics.get("per_lesion", {})
    if not per_lesion:
        return None

    names = list(per_lesion.keys())
    dices = [per_lesion[n]["dice"] for n in names]
    ious = [per_lesion[n]["iou"] for n in names]

    x = np.arange(len(names))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(x - width / 2, dices, width, label="Dice Score", color="#1f77b4")
    ax.bar(x + width / 2, ious, width, label="IoU", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("4-Lesion Segmentation Performance (U-Net Decoder)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def generate_all_report_figures(
    history: list[dict[str, Any]],
    eval_results: dict[str, Any],
    output_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Generate and save all training and evaluation plots."""
    saved: list[Path] = []
    p1 = plot_training_history(history, output_dir / "training_curves.png")
    if p1:
        saved.append(p1)

    cm = eval_results.get("grading", {}).get("confusion_matrix")
    if cm:
        p2 = plot_confusion_matrix(cm, output_dir / "confusion_matrix.png")
        if p2:
            saved.append(p2)

    raw = eval_results.get("raw_arrays", {})
    if "y_dr" in raw and "det_probs" in raw and "grade_probs" in raw:
        p3 = plot_binary_vs_derived_roc(
            raw["y_dr"],
            raw["det_probs"],
            raw["grade_probs"],
            eval_results.get("detection", {}),
            output_dir / "binary_vs_derived_roc.png",
        )
        if p3:
            saved.append(p3)

    p4 = plot_lesion_metrics(eval_results.get("segmentation", {}), output_dir / "lesion_metrics.png")
    if p4:
        saved.append(p4)

    return saved

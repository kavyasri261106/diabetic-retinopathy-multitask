"""Partial-supervision multi-task losses for DR Detection, Grading, and Lesion Segmentation.

Handles heterogeneous datasets seamlessly:
- APTOS 2019 / IDRiD Grading: supervises binary detection & 5-class severity grading.
- IDRiD Segmentation: supervises 4-lesion U-Net segmentation (and grading if available).
Samples missing a task label (label < 0 or has_seg_mask == False) are masked cleanly
from that task's loss term without affecting gradients.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from config.config import FOCAL_GAMMA, LABEL_SMOOTHING, LAMBDA_DET, LAMBDA_GRADE, LAMBDA_SEG


class FocalLabelSmoothedLoss(nn.Module):
    """Multi-class Focal Loss with optional class weights and label smoothing."""

    def __init__(
        self,
        class_weights: torch.Tensor | None = None,
        gamma: float = FOCAL_GAMMA,
        label_smoothing: float = LABEL_SMOOTHING,
    ) -> None:
        super().__init__()
        self.register_buffer("class_weights", class_weights)
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.numel() == 0:
            return logits.sum() * 0.0

        weight = self.class_weights.to(logits.device) if self.class_weights is not None else None
        ce = F.cross_entropy(
            logits,
            targets,
            weight=weight,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        probs = F.softmax(logits, dim=1)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp(1e-6, 1.0)
        focal_factor = (1.0 - pt) ** self.gamma
        return (focal_factor * ce).mean()


class SoftDiceBCELoss(nn.Module):
    """Combined Soft Dice + BCEWithLogits loss for multi-label lesion masks."""

    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5, smooth: float = 1.0) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.numel() == 0:
            return logits.sum() * 0.0

        bce = F.binary_cross_entropy_with_logits(logits, targets)
        probs = torch.sigmoid(logits)

        # Compute Dice per sample and per lesion channel, then average
        dims = (2, 3)
        intersection = (probs * targets).sum(dim=dims)
        union = probs.sum(dim=dims) + targets.sum(dim=dims)
        dice_score = (2.0 * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1.0 - dice_score.mean()

        return self.bce_weight * bce + self.dice_weight * dice_loss


class MultiTaskDRLoss(nn.Module):
    """Combined masked loss across Detection, 5-Stage Severity Grading, and Lesion Segmentation."""

    def __init__(
        self,
        class_weights: torch.Tensor | None = None,
        pos_weight: float | None = None,
        lambda_det: float = LAMBDA_DET,
        lambda_grade: float = LAMBDA_GRADE,
        lambda_seg: float = LAMBDA_SEG,
        ordinal_mse_weight: float = 0.25,
    ) -> None:
        super().__init__()
        self.lambda_det = lambda_det
        self.lambda_grade = lambda_grade
        self.lambda_seg = lambda_seg
        self.ordinal_mse_weight = ordinal_mse_weight

        pw = torch.tensor([pos_weight], dtype=torch.float32) if pos_weight is not None else None
        self.register_buffer("pos_weight", pw)
        self.grade_focal = FocalLabelSmoothedLoss(class_weights=class_weights)
        self.seg_loss_fn = SoftDiceBCELoss()

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        dr_labels: torch.Tensor,
        severity_labels: torch.Tensor,
        lesion_masks: torch.Tensor,
        has_seg_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        device = outputs["grade_logits"].device
        zero = outputs["grade_logits"].sum() * 0.0

        # 1. Binary DR Detection Loss
        det_valid = dr_labels >= 0
        if torch.any(det_valid):
            pw = self.pos_weight.to(device) if self.pos_weight is not None else None
            loss_det = F.binary_cross_entropy_with_logits(
                outputs["det_logits"][det_valid],
                dr_labels[det_valid].float(),
                pos_weight=pw,
            )
        else:
            loss_det = zero

        # 2. 5-Stage Severity Grading Loss (Focal + QWK-aligned ordinal expected-grade MSE)
        grade_valid = severity_labels >= 0
        if torch.any(grade_valid):
            g_logits = outputs["grade_logits"][grade_valid]
            g_targets = severity_labels[grade_valid].long()
            focal_val = self.grade_focal(g_logits, g_targets)

            # Expected severity penalty encourages ordinal consistency (improves QWK)
            probs = F.softmax(g_logits, dim=1)
            ranks = torch.arange(g_logits.shape[1], device=device, dtype=probs.dtype)
            expected_grade = (probs * ranks).sum(dim=1)
            ordinal_mse = F.mse_loss(expected_grade / 4.0, g_targets.float() / 4.0)
            loss_grade = focal_val + self.ordinal_mse_weight * ordinal_mse
        else:
            loss_grade = zero

        # 3. 4-Lesion Segmentation Loss (only on samples with pixel masks)
        if torch.any(has_seg_mask) and self.lambda_seg > 0:
            seg_logits = outputs["seg_logits"][has_seg_mask]
            seg_targets = lesion_masks[has_seg_mask].float()
            loss_seg = self.seg_loss_fn(seg_logits, seg_targets)
        else:
            loss_seg = zero

        total = (
            self.lambda_det * loss_det
            + self.lambda_grade * loss_grade
            + self.lambda_seg * loss_seg
        )
        breakdown = {
            "total": float(total.detach().item()),
            "det": float(loss_det.detach().item()),
            "grade": float(loss_grade.detach().item()),
            "seg": float(loss_seg.detach().item()),
        }
        return total, breakdown

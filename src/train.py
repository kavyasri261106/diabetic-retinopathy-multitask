"""Two-stage Multi-Task training pipeline for DR Detection, Grading, and Lesion Localization.

Key accuracy & generalization features:
- Stage 1: Encoder-frozen warmup of classification heads and U-Net lesion decoder
- Stage 2: Full fine-tuning with differential learning rates & CosineAnnealingLR
- Oversampling of segmentation-annotated images (IDRiD) so U-Net learns crisp masks
- Inverse-frequency smoothed class weights + Focal/Ordinal loss + SoftDice+BCE loss
- Mixed-precision training (AMP) on GPU and 4x Test-Time Augmentation (TTA)
- Automatic ONNX export + model_metadata.json + publication-ready evaluation plots
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - optional progress bar
    class _NoOpProgress:
        def __init__(self, iterable: Any, **_kwargs: Any) -> None:
            self._iterable = iterable

        def __iter__(self) -> Any:
            return iter(self._iterable)

        def set_postfix(self, **_kwargs: Any) -> None:
            return None

    tqdm = _NoOpProgress

from config.config import (
    BACKBONE_NAME,
    BATCH_SIZE,
    BEST_CHECKPOINT_PATH,
    BEST_ONNX_PATH,
    CHECKPOINTS_DIR,
    CLASS_MAPPING_PATH,
    CLASS_NAMES,
    DEFAULT_PREPROCESS_MODE,
    EARLY_STOPPING_PATIENCE,
    EMA_DECAY,
    ENCODER_LR,
    FIGURES_DIR,
    FINETUNE_EPOCHS,
    GRAD_CLIP_NORM,
    HEAD_LR,
    IMAGE_SIZE,
    INTERNAL_VAL_RATIO_FROM_TRAIN,
    LESION_CLASSES,
    MANIFESTS_DIR,
    MODEL_METADATA_PATH,
    MODELS_DIR,
    NUM_CLASSES,
    NUM_WORKERS,
    RANDOM_SEED,
    REPORTS_DIR,
    USE_EMA,
    WARMUP_EPOCHS,
    WARMUP_LR,
    WEIGHT_DECAY,
)
from src.evaluate import generate_all_report_figures
from src.losses import MultiTaskDRLoss
from src.metrics import (
    compare_binary_vs_derived_detection,
    compute_grading_metrics,
    compute_segmentation_metrics,
)
from src.model import MultiTaskDRModel, ONNXExportWrapper, build_model
from src.preprocessing import RetinalMultiTaskDataset


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ModelEMA:
    """Exponential Moving Average of model weights to stabilize and boost accuracy."""

    def __init__(self, model: MultiTaskDRModel, decay: float = EMA_DECAY) -> None:
        self.decay = decay
        self.ema_model = copy.deepcopy(model).eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: MultiTaskDRModel) -> None:
        msd = model.state_dict()
        for k, ema_v in self.ema_model.state_dict().items():
            model_v = msd[k].detach()
            if ema_v.dtype.is_floating_point:
                ema_v.mul_(self.decay).add_(model_v, alpha=1.0 - self.decay)
            else:
                ema_v.copy_(model_v)


def compute_class_weights_from_manifest(df: pd.DataFrame) -> tuple[torch.Tensor, float]:
    """Compute smoothed inverse-frequency 5-class weights and binary pos_weight."""
    graded = df[df["severity_label"] >= 0]["severity_label"].astype(int)
    counts = np.ones(NUM_CLASSES, dtype=np.float32)
    for k, v in graded.value_counts().items():
        if 0 <= int(k) < NUM_CLASSES:
            counts[int(k)] = float(v)

    # Square-root inverse frequency balances rare classes without exploding gradients
    inv = 1.0 / np.sqrt(counts)
    weights = inv / inv.mean()

    det_df = df[df["dr_label"] >= 0]["dr_label"].astype(int)
    neg = max(1, int((det_df == 0).sum()))
    pos = max(1, int((det_df == 1).sum()))
    pos_weight = float(np.sqrt(neg / pos))
    return torch.tensor(weights, dtype=torch.float32), pos_weight


def build_balanced_train_loader(
    dataset: RetinalMultiTaskDataset,
    batch_size: int,
    num_workers: int,
    seg_oversample_factor: float = 4.0,
) -> DataLoader:
    """Create a DataLoader that balances rare DR grades and oversamples IDRiD mask images."""
    df = dataset.df
    graded = df["severity_label"].fillna(-1).astype(int)
    valid_counts = graded[graded >= 0].value_counts().to_dict()

    sample_weights = []
    for _, row in df.iterrows():
        grade = int(row.get("severity_label", -1))
        w = 1.0 / np.sqrt(max(1, valid_counts.get(grade, 100))) if grade >= 0 else 0.05
        if bool(row.get("has_seg_mask", False)):
            w *= seg_oversample_factor
        sample_weights.append(float(w))

    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=len(dataset) >= batch_size,
    )


@torch.no_grad()
def evaluate_model(
    model: MultiTaskDRModel,
    loader: DataLoader,
    criterion: MultiTaskDRLoss,
    device: torch.device,
    use_tta: bool = False,
) -> dict[str, Any]:
    """Evaluate all 3 tasks (and optional 4x flip TTA) on a DataLoader."""
    model.eval()
    total_loss = 0.0
    n_batches = 0

    all_dr_labels: list[np.ndarray] = []
    all_sev_labels: list[np.ndarray] = []
    all_has_seg: list[np.ndarray] = []
    all_det_probs: list[np.ndarray] = []
    all_grade_probs: list[np.ndarray] = []
    all_seg_probs: list[np.ndarray] = []
    all_true_masks: list[np.ndarray] = []

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        dr_labels = batch["dr_label"].to(device, non_blocking=True)
        sev_labels = batch["severity_label"].to(device, non_blocking=True)
        lesion_masks = batch["lesion_mask"].to(device, non_blocking=True)
        has_seg = batch["has_seg_mask"].to(device, non_blocking=True)

        outputs = model(images)
        loss, _ = criterion(outputs, dr_labels, sev_labels, lesion_masks, has_seg)
        total_loss += float(loss.item())
        n_batches += 1

        if use_tta:
            # 8x Dihedral Test-Time Augmentation (flips + 90/180/270 rotations)
            det_p_list = [torch.sigmoid(outputs["det_logits"])]
            grade_p_list = [torch.softmax(outputs["grade_logits"], dim=1)]
            seg_p_list = [torch.sigmoid(outputs["seg_logits"])]

            for flip_dims in ([3], [2], [2, 3]):
                aug_in = torch.flip(images, dims=flip_dims)
                aug_out = model(aug_in)
                det_p_list.append(torch.sigmoid(aug_out["det_logits"]))
                grade_p_list.append(torch.softmax(aug_out["grade_logits"], dim=1))
                seg_p_list.append(torch.flip(torch.sigmoid(aug_out["seg_logits"]), dims=flip_dims))

            for k_rot in (1, 3):
                rot_in = torch.rot90(images, k=k_rot, dims=(2, 3))
                rot_out = model(rot_in)
                det_p_list.append(torch.sigmoid(rot_out["det_logits"]))
                grade_p_list.append(torch.softmax(rot_out["grade_logits"], dim=1))
                seg_p_list.append(torch.rot90(torch.sigmoid(rot_out["seg_logits"]), k=-k_rot, dims=(2, 3)))

                rot_flip_in = torch.flip(rot_in, dims=[3])
                rf_out = model(rot_flip_in)
                det_p_list.append(torch.sigmoid(rf_out["det_logits"]))
                grade_p_list.append(torch.softmax(rf_out["grade_logits"], dim=1))
                unflipped = torch.flip(torch.sigmoid(rf_out["seg_logits"]), dims=[3])
                seg_p_list.append(torch.rot90(unflipped, k=-k_rot, dims=(2, 3)))

            det_probs = torch.stack(det_p_list, dim=0).mean(dim=0)
            grade_probs = torch.stack(grade_p_list, dim=0).mean(dim=0)
            seg_probs = torch.stack(seg_p_list, dim=0).mean(dim=0)
        else:
            det_probs = torch.sigmoid(outputs["det_logits"])
            grade_probs = torch.softmax(outputs["grade_logits"], dim=1)
            seg_probs = torch.sigmoid(outputs["seg_logits"])

        all_dr_labels.append(dr_labels.cpu().numpy())
        all_sev_labels.append(sev_labels.cpu().numpy())
        all_has_seg.append(has_seg.cpu().numpy())
        all_det_probs.append(det_probs.cpu().numpy())
        all_grade_probs.append(grade_probs.cpu().numpy())

        # Store masks only for seg-labeled items to keep memory light on large datasets
        seg_np = has_seg.cpu().numpy().astype(bool)
        if np.any(seg_np):
            all_seg_probs.append(seg_probs.cpu().numpy()[seg_np])
            all_true_masks.append(lesion_masks.cpu().numpy()[seg_np])

    y_dr = np.concatenate(all_dr_labels) if all_dr_labels else np.array([])
    y_sev = np.concatenate(all_sev_labels) if all_sev_labels else np.array([])
    det_p = np.concatenate(all_det_probs) if all_det_probs else np.array([])
    grade_p = np.concatenate(all_grade_probs) if all_grade_probs else np.zeros((0, NUM_CLASSES))

    grading_metrics = compute_grading_metrics(y_sev, grade_p)
    detection_comparison = compare_binary_vs_derived_detection(y_dr, det_p, grade_p)

    if all_seg_probs:
        seg_p_cat = np.concatenate(all_seg_probs, axis=0)
        true_m_cat = np.concatenate(all_true_masks, axis=0)
        seg_metrics = compute_segmentation_metrics(seg_p_cat, true_m_cat)
    else:
        seg_metrics = {"count": 0, "mean_dice": 0.0, "mean_iou": 0.0, "per_lesion": {}}

    return {
        "loss": round(total_loss / max(1, n_batches), 4),
        "grading": grading_metrics,
        "detection": detection_comparison,
        "segmentation": seg_metrics,
        "raw_arrays": {
            "y_dr": y_dr,
            "y_sev": y_sev,
            "det_probs": det_p,
            "grade_probs": grade_p,
        },
    }


def export_to_onnx(
    model: MultiTaskDRModel,
    onnx_path: Path,
    image_size: tuple[int, int] = IMAGE_SIZE,
) -> bool:
    """Export trained MultiTaskDRModel to ONNX for fast cross-platform inference."""
    try:
        model_cpu = model.to("cpu").eval()
        wrapper = ONNXExportWrapper(model_cpu)
        dummy = torch.randn(1, 3, image_size[0], image_size[1], dtype=torch.float32)
        onnx_path.parent.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(
            wrapper,
            dummy,
            str(onnx_path),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["image"],
            output_names=["det_logits", "grade_logits", "seg_logits"],
            dynamic_axes={
                "image": {0: "batch"},
                "det_logits": {0: "batch"},
                "grade_logits": {0: "batch"},
                "seg_logits": {0: "batch"},
            },
        )
        return True
    except Exception as exc:
        print(f"[WARN] ONNX export skipped/failed: {exc}")
        return False


def _split_internal_val_from_train(
    train_df: pd.DataFrame,
    val_ratio: float = INTERNAL_VAL_RATIO_FROM_TRAIN,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carve a stratified early-stopping validation slice from the 80% training split."""
    if len(train_df) < 10:
        return train_df.copy(), train_df.copy()

    strat_col = train_df["severity_label"].astype(str)
    if (strat_col.value_counts() < 2).any():
        strat_col = train_df["dr_label"].astype(str)

    n_classes = int(strat_col.nunique())
    val_n = int(round(len(train_df) * val_ratio))
    if (strat_col.value_counts() < 2).any() or val_n < n_classes or (len(train_df) - val_n) < n_classes:
        val_n = max(1, val_n)
        shuffled = train_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        return shuffled.iloc[val_n:].reset_index(drop=True), shuffled.iloc[:val_n].reset_index(drop=True)

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    tr_idx, val_idx = next(splitter.split(train_df, strat_col))
    return train_df.iloc[tr_idx].reset_index(drop=True), train_df.iloc[val_idx].reset_index(drop=True)


def train_pipeline(
    train_manifest: Path,
    val_manifest: Path | None = None,
    test_manifest: Path | None = None,
    backbone_name: str = BACKBONE_NAME,
    image_size: tuple[int, int] = IMAGE_SIZE,
    preprocess_mode: str = DEFAULT_PREPROCESS_MODE,
    batch_size: int = BATCH_SIZE,
    warmup_epochs: int = WARMUP_EPOCHS,
    finetune_epochs: int = FINETUNE_EPOCHS,
    use_segmentation: bool = True,
    pretrained: bool = True,
    use_tta: bool = True,
    use_ema: bool = USE_EMA,
    checkpoint_out: Path = BEST_CHECKPOINT_PATH,
    onnx_out: Path = BEST_ONNX_PATH,
    metadata_out: Path = MODEL_METADATA_PATH,
    figures_dir: Path = FIGURES_DIR,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Run full 2-stage training, validation selection, test evaluation, and artifact export."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training MultiTaskDRModel ({backbone_name}) on device: {device}")

    full_train_df = pd.read_csv(train_manifest)
    if val_manifest is not None and Path(val_manifest).exists() and Path(val_manifest) != Path(train_manifest):
        train_df = full_train_df
        val_df = pd.read_csv(val_manifest)
    else:
        train_df, val_df = _split_internal_val_from_train(full_train_df, seed=seed)
        print(
            f"Using 80/20 split with internal validation carved from train pool: "
            f"fit={len(train_df)} | internal_val={len(val_df)}"
        )

    train_ds = RetinalMultiTaskDataset(
        train_df, image_size=image_size, preprocess_mode=preprocess_mode, augment=True, seed=seed
    )
    val_ds = RetinalMultiTaskDataset(
        val_df, image_size=image_size, preprocess_mode=preprocess_mode, augment=False, seed=seed
    )
    test_ds = (
        RetinalMultiTaskDataset(
            test_manifest, image_size=image_size, preprocess_mode=preprocess_mode, augment=False, seed=seed
        )
        if test_manifest and Path(test_manifest).exists()
        else None
    )

    train_loader = build_balanced_train_loader(train_ds, batch_size=batch_size, num_workers=NUM_WORKERS)
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )

    class_weights, pos_weight = compute_class_weights_from_manifest(train_ds.df)
    model = build_model(
        backbone_name=backbone_name,
        pretrained=pretrained,
        use_segmentation=use_segmentation,
    ).to(device)

    criterion = MultiTaskDRLoss(
        class_weights=class_weights,
        pos_weight=pos_weight,
        lambda_seg=(1.2 if model.use_segmentation else 0.0),
    ).to(device)

    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
    ema = ModelEMA(model, decay=EMA_DECAY) if use_ema else None
    history: list[dict[str, Any]] = []
    best_score = -1.0
    patience_counter = 0

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_out.parent.mkdir(parents=True, exist_ok=True)

    def _run_stage(stage_name: str, epochs: int, optimizer: torch.optim.Optimizer, scheduler: Any) -> None:
        nonlocal best_score, patience_counter
        for epoch in range(1, epochs + 1):
            model.train()
            train_loss = 0.0
            train_batches = 0

            pbar = tqdm(train_loader, desc=f"{stage_name} Epoch {epoch}/{epochs}", leave=False)
            for batch in pbar:
                images = batch["image"].to(device, non_blocking=True)
                dr_labels = batch["dr_label"].to(device, non_blocking=True)
                sev_labels = batch["severity_label"].to(device, non_blocking=True)
                lesion_masks = batch["lesion_mask"].to(device, non_blocking=True)
                has_seg = batch["has_seg_mask"].to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                    outputs = model(images)
                    loss, breakdown = criterion(outputs, dr_labels, sev_labels, lesion_masks, has_seg)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
                scaler.step(optimizer)
                scaler.update()
                if ema is not None:
                    ema.update(model)

                train_loss += breakdown["total"]
                train_batches += 1
                pbar.set_postfix(loss=f"{breakdown['total']:.3f}")

            scheduler.step()
            eval_target = ema.ema_model if (ema is not None and stage_name == "Finetune") else model
            val_res = evaluate_model(eval_target, val_loader, criterion, device, use_tta=False)
            qwk = val_res["grading"].get("qwk", 0.0)
            acc = val_res["grading"].get("accuracy", 0.0)
            dice = val_res["segmentation"].get("mean_dice", 0.0)
            det_auc = val_res["detection"].get("binary_head", {}).get("roc_auc", 0.0)

            has_val_seg = val_res["segmentation"].get("count", 0) > 0 and model.use_segmentation
            composite = (
                0.60 * qwk + 0.25 * acc + 0.15 * dice
                if has_val_seg
                else 0.70 * qwk + 0.30 * acc
            )

            epoch_record = {
                "stage": stage_name,
                "epoch": len(history) + 1,
                "train_loss": round(train_loss / max(1, train_batches), 4),
                "val_loss": val_res["loss"],
                "val_accuracy": round(acc, 4),
                "val_qwk": round(qwk, 4),
                "val_macro_f1": round(val_res["grading"].get("macro_f1", 0.0), 4),
                "val_det_auc": round(det_auc, 4),
                "val_mean_dice": round(dice, 4),
                "composite_score": round(composite, 4),
            }
            history.append(epoch_record)
            print(
                f"[{stage_name} {epoch}/{epochs}] "
                f"train_loss={epoch_record['train_loss']:.4f} | "
                f"val_acc={acc:.4f} | val_qwk={qwk:.4f} | val_dice={dice:.4f}"
            )

            if composite > best_score:
                best_score = composite
                patience_counter = 0
                torch.save(
                    {
                        "state_dict": eval_target.state_dict(),
                        "backbone_name": backbone_name,
                        "image_size": list(image_size),
                        "preprocess_mode": preprocess_mode,
                        "use_segmentation": model.use_segmentation,
                        "best_composite_score": best_score,
                    },
                    checkpoint_out,
                )
            else:
                patience_counter += 1
                if stage_name == "Finetune" and patience_counter >= EARLY_STOPPING_PATIENCE:
                    print(f"Early stopping triggered at Finetune epoch {epoch}.")
                    break

    # Stage 1: Warmup heads & U-Net decoder
    if warmup_epochs > 0:
        model.freeze_encoder()
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        opt_warmup = torch.optim.AdamW(trainable_params, lr=WARMUP_LR, weight_decay=WEIGHT_DECAY)
        sched_warmup = torch.optim.lr_scheduler.CosineAnnealingLR(opt_warmup, T_max=warmup_epochs)
        _run_stage("Warmup", warmup_epochs, opt_warmup, sched_warmup)

    # Stage 2: Full differential-LR fine-tuning
    if finetune_epochs > 0:
        model.unfreeze_encoder()
        patience_counter = 0
        param_groups = [
            {"params": model.encoder.parameters(), "lr": ENCODER_LR},
            {"params": model.dr_det_head.parameters(), "lr": HEAD_LR},
            {"params": model.severity_head.parameters(), "lr": HEAD_LR},
        ]
        if model.unet_decoder is not None:
            param_groups.append({"params": model.unet_decoder.parameters(), "lr": HEAD_LR})

        opt_ft = torch.optim.AdamW(param_groups, weight_decay=WEIGHT_DECAY)
        sched_ft = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ft, T_max=finetune_epochs)
        _run_stage("Finetune", finetune_epochs, opt_ft, sched_ft)

    # Reload best checkpoint for final evaluation
    if checkpoint_out.exists():
        ckpt = torch.load(checkpoint_out, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["state_dict"])

    eval_loader = (
        DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=torch.cuda.is_available(),
        )
        if test_ds is not None
        else val_loader
    )
    eval_split_name = "test" if test_ds is not None else "val"
    final_eval = evaluate_model(model, eval_loader, criterion, device, use_tta=use_tta)

    # Save class mapping & metadata
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(CLASS_MAPPING_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "severity_classes": {str(k): v for k, v in CLASS_NAMES.items()},
                "lesion_classes": LESION_CLASSES,
            },
            f,
            indent=2,
        )

    onnx_exported = export_to_onnx(model, onnx_out, image_size=image_size)
    # Strip raw numpy arrays before saving metadata JSON
    serializable_eval = {k: v for k, v in final_eval.items() if k != "raw_arrays"}
    metadata = {
        "framework": "PyTorch Multi-Task DR Framework",
        "backbone_name": backbone_name,
        "use_segmentation": model.use_segmentation,
        "image_size": list(image_size),
        "preprocess_mode": preprocess_mode,
        "tta_enabled": use_tta,
        "onnx_exported": onnx_exported,
        "eval_split": eval_split_name,
        "eval_metrics": serializable_eval,
        "history": history,
    }
    with open(metadata_out, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    # Generate evaluation figures
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    generate_all_report_figures(
        history=history,
        eval_results=final_eval,
        output_dir=figures_dir,
    )

    print(
        f"\nTraining complete! ({eval_split_name} Accuracy={final_eval['grading'].get('accuracy', 0):.4f}, "
        f"QWK={final_eval['grading'].get('qwk', 0):.4f}, "
        f"Mean Dice={final_eval['segmentation'].get('mean_dice', 0):.4f})"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Multi-Task Diabetic Retinopathy Model")
    parser.add_argument("--train-manifest", type=Path, default=MANIFESTS_DIR / "train.csv")
    parser.add_argument("--val-manifest", type=Path, default=None)
    parser.add_argument("--test-manifest", type=Path, default=MANIFESTS_DIR / "test.csv")
    parser.add_argument("--backbone", type=str, default=BACKBONE_NAME)
    parser.add_argument("--preprocess-mode", type=str, default=DEFAULT_PREPROCESS_MODE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--epochs-warmup", type=int, default=WARMUP_EPOCHS)
    parser.add_argument("--epochs-finetune", type=int, default=FINETUNE_EPOCHS)
    parser.add_argument("--no-segmentation", action="store_true", help="Run classification-only ablation")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-tta", action="store_true")
    args = parser.parse_args()

    train_pipeline(
        train_manifest=args.train_manifest,
        val_manifest=args.val_manifest,
        test_manifest=args.test_manifest,
        backbone_name=args.backbone,
        preprocess_mode=args.preprocess_mode,
        batch_size=args.batch_size,
        warmup_epochs=args.epochs_warmup,
        finetune_epochs=args.epochs_finetune,
        use_segmentation=not args.no_segmentation,
        pretrained=not args.no_pretrained,
        use_tta=not args.no_tta,
    )


if __name__ == "__main__":
    main()

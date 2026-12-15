"""Automated unit and integration tests for the Multi-Task DR Framework."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from config.config import IMAGE_SIZE, LESION_CLASSES, NUM_CLASSES
from src.data_loader import (
    _classify_idrid_lesion,
    _extract_idrid_key,
    build_unified_manifests,
    create_synthetic_smoke_dataset,
)
from src.gradcam import (
    compute_cam_lesion_alignment,
    overlay_heatmap_on_image,
    overlay_lesion_masks_on_image,
)
from src.inference import DRScreeningEngine
from src.metrics import (
    compare_binary_vs_derived_detection,
    compute_grading_metrics,
    compute_qwk,
    compute_segmentation_metrics,
)
from src.preprocessing import (
    augment_image_and_masks,
    load_lesion_masks,
    load_rgb_image,
    preprocess_fundus_image,
    to_model_tensor,
)
from src.quality import validate_image_array


def _make_torch_available() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except Exception:
        return False


TORCH_AVAILABLE = _make_torch_available()


class TestQualityAndPreprocessing(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="dr_test_"))
        self.manifest_path = create_synthetic_smoke_dataset(self.tmp_dir, num_samples=10)
        self.df = pd.read_csv(self.manifest_path)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_quality_validation_passes_valid_fundus_and_rejects_blank(self) -> None:
        valid_img = load_rgb_image(self.df.iloc[1]["image_path"])
        qr_valid = validate_image_array(valid_img)
        self.assertTrue(qr_valid.passed)
        self.assertGreater(qr_valid.fov_coverage, 0.2)

        blank = np.zeros((256, 256, 3), dtype=np.uint8)
        qr_blank = validate_image_array(blank)
        self.assertFalse(qr_blank.passed)
        self.assertTrue(len(qr_blank.errors) > 0)

    def test_preprocessing_and_mask_alignment(self) -> None:
        row = self.df.iloc[2]  # grade=2, has_seg_mask=True
        rgb = load_rgb_image(row["image_path"])
        masks = load_lesion_masks(
            [row["mask_ma_path"], row["mask_he_path"], row["mask_ex_path"], row["mask_se_path"]],
            target_hw=rgb.shape[:2],
        )
        self.assertEqual(masks.shape[2], len(LESION_CLASSES))

        for mode in ("standard", "clahe", "ben_graham", "hybrid"):
            enhanced, cropped, resized_masks = preprocess_fundus_image(
                rgb, image_size=IMAGE_SIZE, mode=mode, masks=masks
            )
            self.assertEqual(enhanced.shape, (*IMAGE_SIZE, 3))
            self.assertEqual(cropped.shape, (*IMAGE_SIZE, 3))
            self.assertIsNotNone(resized_masks)
            self.assertEqual(resized_masks.shape, (*IMAGE_SIZE, len(LESION_CLASSES)))

        aug_img, aug_masks = augment_image_and_masks(enhanced, resized_masks)
        self.assertEqual(aug_img.shape, (*IMAGE_SIZE, 3))
        self.assertEqual(aug_masks.shape, (*IMAGE_SIZE, len(LESION_CLASSES)))

        chw = to_model_tensor(enhanced, as_torch=False)
        self.assertEqual(chw.shape, (3, *IMAGE_SIZE))
        self.assertEqual(chw.dtype, np.float32)


class TestDataLoaderAndMetrics(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="dr_dl_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_idrid_helpers(self) -> None:
        self.assertEqual(_extract_idrid_key("IDRiD_07_MA.tif"), "idrid_07")
        self.assertEqual(
            _classify_idrid_lesion(Path("A. Segmentation/1. Microaneurysms/IDRiD_01_MA.tif")),
            "Microaneurysms",
        )
        self.assertEqual(
            _classify_idrid_lesion(Path("A. Segmentation/4. Soft Exudates/IDRiD_01_SE.tif")),
            "Soft Exudates",
        )

    def test_build_unified_manifests_with_aptos_layout(self) -> None:
        aptos_dir = self.tmp_dir / "aptos"
        idrid_dir = self.tmp_dir / "idrid"
        smoke_dir = self.tmp_dir / "smoke"
        manifest = pd.read_csv(create_synthetic_smoke_dataset(smoke_dir, num_samples=25))

        (aptos_dir / "train_images").mkdir(parents=True)
        rows = []
        for idx, row in manifest.iterrows():
            src = Path(row["image_path"])
            stem = f"img_{idx:03d}"
            shutil.copy(src, aptos_dir / "train_images" / f"{stem}.png")
            rows.append({"id_code": stem, "diagnosis": int(row["severity_label"])})
        pd.DataFrame(rows).to_csv(aptos_dir / "train.csv", index=False)

        out_manifests = self.tmp_dir / "manifests"
        splits = build_unified_manifests(
            aptos_dir=aptos_dir, idrid_dir=idrid_dir, output_dir=out_manifests
        )
        self.assertEqual(len(splits["all"]), 25)
        self.assertEqual(len(splits["train"]), 20)  # 80% training
        self.assertEqual(len(splits["test"]), 5)    # 20% testing
        self.assertEqual(len(splits["train"]) + len(splits["test"]), 25)

    def test_metrics_grading_detection_and_segmentation(self) -> None:
        y_true = np.array([0, 1, 2, 3, 4, 0, 2, 4])
        grade_probs = np.zeros((len(y_true), NUM_CLASSES), dtype=np.float32)
        for i, y in enumerate(y_true):
            grade_probs[i, y] = 0.85
            grade_probs[i, (y + 1) % NUM_CLASSES] = 0.15

        gm = compute_grading_metrics(y_true, grade_probs)
        self.assertAlmostEqual(gm["accuracy"], 1.0)
        self.assertAlmostEqual(gm["qwk"], 1.0)
        self.assertEqual(compute_qwk(y_true, y_true), 1.0)

        y_bin = (y_true > 0).astype(int)
        det_probs = np.where(y_bin == 1, 0.9, 0.1)
        comp = compare_binary_vs_derived_detection(y_bin, det_probs, grade_probs)
        self.assertAlmostEqual(comp["binary_head"]["roc_auc"], 1.0)
        self.assertAlmostEqual(comp["derived_from_grading"]["roc_auc"], 1.0)

        masks = np.zeros((2, 4, 32, 32), dtype=np.float32)
        masks[:, :, 8:16, 8:16] = 1.0
        seg_m = compute_segmentation_metrics(masks, masks)
        self.assertAlmostEqual(seg_m["mean_dice"], 1.0, places=4)
        self.assertAlmostEqual(seg_m["mean_iou"], 1.0, places=4)


class TestGradCAMAndInferenceEngine(unittest.TestCase):
    def test_overlay_and_untrained_preview_engine(self) -> None:
        rgb = np.full((256, 256, 3), 120, dtype=np.uint8)
        cam = np.zeros((256, 256), dtype=np.float32)
        cam[64:128, 64:128] = 1.0
        heat_rgb = overlay_heatmap_on_image(rgb, cam)
        self.assertEqual(heat_rgb.shape, (256, 256, 3))

        lesion_probs = np.zeros((4, 256, 256), dtype=np.float32)
        lesion_probs[0, 64:128, 64:128] = 0.9
        lesion_rgb, stats = overlay_lesion_masks_on_image(rgb, lesion_probs)
        self.assertEqual(lesion_rgb.shape, (256, 256, 3))
        self.assertTrue(stats["Microaneurysms"]["detected"])

        align = compute_cam_lesion_alignment(cam, lesion_probs)
        self.assertGreater(align["cam_lesion_iou"], 0.9)

        # Ensure inference engine handles missing weights gracefully
        engine = DRScreeningEngine(
            checkpoint_path=Path("nonexistent_ckpt.pt"),
            onnx_path=Path("nonexistent_model.onnx"),
            metadata_path=Path("nonexistent_meta.json"),
        )
        self.assertFalse(engine.model_loaded)
        res = engine.predict(rgb)
        self.assertFalse(res.model_loaded)
        self.assertEqual(res.backend_mode, "untrained_preview")
        self.assertEqual(res.preprocessed_rgb.shape, (*IMAGE_SIZE, 3))

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch DLLs unavailable on this host")
    def test_pytorch_multitask_forward_and_loss(self) -> None:
        import torch
        from src.losses import MultiTaskDRLoss
        from src.model import build_model

        model = build_model("efficientnet_b0", pretrained=False, use_segmentation=True)
        x = torch.randn(2, 3, 128, 128)
        out = model(x)
        self.assertEqual(out["det_logits"].shape, (2,))
        self.assertEqual(out["grade_logits"].shape, (2, 5))
        self.assertEqual(out["seg_logits"].shape, (2, 4, 128, 128))

        loss_fn = MultiTaskDRLoss()
        dr_labels = torch.tensor([0.0, 1.0])
        sev_labels = torch.tensor([0, 3])
        masks = torch.zeros(2, 4, 128, 128)
        has_seg = torch.tensor([False, True])
        loss, breakdown = loss_fn(out, dr_labels, sev_labels, masks, has_seg)
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("total", breakdown)


if __name__ == "__main__":
    unittest.main()

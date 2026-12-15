"""Dataset ingestion, IDRiD mask matching, and stratified manifest generation.

Supports:
- APTOS 2019 Blindness Detection (Kaggle CLI download + train.csv parsing)
- IDRiD (Disease Grading + 4-Lesion Segmentation mask matching)
- Optional EyePACS / Messidor manifests for cross-dataset generalization testing
- Unified stratified train / val / test manifests under data/processed/manifests/
"""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from config.config import (
    APTOS_DIR,
    IDRID_DIR,
    IDRID_LESION_FOLDER_HINTS,
    LESION_SHORT_CODES,
    MANIFESTS_DIR,
    RANDOM_SEED,
    SUPPORTED_EXTENSIONS,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)


def _find_image_by_stem(directory: Path, stem: str) -> Path | None:
    """Locate an image matching stem across supported extensions."""
    for ext in SUPPORTED_EXTENSIONS:
        candidate = directory / f"{stem}{ext}"
        if candidate.exists():
            return candidate
        candidate_upper = directory / f"{stem}{ext.upper()}"
        if candidate_upper.exists():
            return candidate_upper
    return None


def download_aptos2019(output_dir: Path = APTOS_DIR) -> bool:
    """Download and unzip APTOS 2019 Blindness Detection from Kaggle."""
    output_dir.mkdir(parents=True, exist_ok=True)
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        print(
            "[ERROR] Kaggle API credentials not found at ~/.kaggle/kaggle.json.\n"
            "1. Log in to Kaggle -> Account -> Create New Token to download kaggle.json.\n"
            f"2. Place it at: {kaggle_json}\n"
            "3. Accept the competition rules at: https://www.kaggle.com/c/aptos2019-blindness-detection"
        )
        return False

    cmd = [
        "kaggle",
        "competitions",
        "download",
        "-c",
        "aptos2019-blindness-detection",
        "-p",
        str(output_dir),
    ]
    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        print("[ERROR] Kaggle download failed. Check network access and competition rules acceptance.")
        return False

    zip_files = list(output_dir.glob("*.zip"))
    for zf in zip_files:
        print(f"Extracting {zf.name}...")
        import zipfile

        with zipfile.ZipFile(zf, "r") as archive:
            archive.extractall(output_dir)
    print(f"APTOS 2019 extracted to {output_dir}")
    return True


def discover_aptos2019(aptos_dir: Path = APTOS_DIR) -> pd.DataFrame:
    """Parse APTOS 2019 train.csv and resolve retinal image paths."""
    csv_candidates = [aptos_dir / "train.csv", aptos_dir / "trainLabels.csv"]
    csv_path = next((p for p in csv_candidates if p.exists()), None)
    if csv_path is None:
        return pd.DataFrame()

    img_dir_candidates = [
        aptos_dir / "train_images",
        aptos_dir / "train",
        aptos_dir,
    ]
    img_dir = next((d for d in img_dir_candidates if d.exists()), aptos_dir)

    df = pd.read_csv(csv_path)
    id_col = "id_code" if "id_code" in df.columns else df.columns[0]
    label_col = "diagnosis" if "diagnosis" in df.columns else df.columns[1]

    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        stem = str(row[id_col]).strip()
        img_path = _find_image_by_stem(img_dir, stem)
        if img_path is None:
            continue
        severity = int(row[label_col])
        records.append(
            {
                "image_id": f"aptos_{stem}",
                "image_path": str(img_path.resolve()),
                "dataset": "aptos2019",
                "severity_label": severity,
                "dr_label": int(severity > 0),
                "has_seg_mask": False,
                "mask_ma_path": "",
                "mask_he_path": "",
                "mask_ex_path": "",
                "mask_se_path": "",
            }
        )
    return pd.DataFrame(records)


def _extract_idrid_key(filename: str) -> str:
    """Extract canonical IDRiD identifier such as 'idrid_01' from filenames."""
    match = re.search(r"(idrid_\d+)", filename.lower())
    if match:
        return match.group(1)
    return Path(filename).stem.lower()


def _classify_idrid_lesion(path: Path) -> str | None:
    """Identify which of the 4 IDRiD lesion types a mask file belongs to."""
    full_lower = str(path).lower()
    for lesion_name, hints in IDRID_LESION_FOLDER_HINTS.items():
        if any(hint in full_lower for hint in hints):
            return lesion_name
    return None


def discover_idrid(idrid_dir: Path = IDRID_DIR) -> pd.DataFrame:
    """Discover IDRiD grading labels and 4-lesion segmentation masks recursively."""
    if not idrid_dir.exists():
        return pd.DataFrame()

    # 1. Index grading labels from any IDRiD grading CSV
    grading_map: dict[str, int] = {}
    for csv_path in idrid_dir.rglob("*.csv"):
        if "grading" not in csv_path.name.lower() and "label" not in csv_path.name.lower():
            continue
        try:
            gdf = pd.read_csv(csv_path)
        except Exception:
            continue
        if len(gdf.columns) < 2:
            continue
        id_col = next((c for c in gdf.columns if "image" in c.lower() or "id" in c.lower()), gdf.columns[0])
        grade_col = next(
            (c for c in gdf.columns if "retinopathy" in c.lower() or "grade" in c.lower() or "diagnosis" in c.lower()),
            gdf.columns[1],
        )
        for _, row in gdf.iterrows():
            val = row[grade_col]
            if pd.isna(val):
                continue
            key = _extract_idrid_key(str(row[id_col]))
            try:
                grading_map[key] = int(val)
            except (TypeError, ValueError):
                continue

    # 2. Index segmentation masks and original fundus images
    seg_masks_by_key: dict[str, dict[str, str]] = {}
    image_paths_by_key: dict[str, Path] = {}

    for file_path in idrid_dir.rglob("*"):
        if not file_path.is_file() or file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        key = _extract_idrid_key(file_path.stem)
        lesion_type = _classify_idrid_lesion(file_path)

        # Exclude optic disc masks unless needed
        if "optic disc" in str(file_path).lower() or "_od" in file_path.stem.lower():
            continue

        if lesion_type is not None:
            seg_masks_by_key.setdefault(key, {})[lesion_type] = str(file_path.resolve())
        elif "groundtruth" not in str(file_path).lower() and "mask" not in str(file_path).lower():
            # Prefer segmentation original image path if multiple exist
            if key not in image_paths_by_key or "segmentation" in str(file_path).lower():
                image_paths_by_key[key] = file_path

    # 3. Combine into unified rows
    records: list[dict[str, Any]] = []
    all_keys = sorted(set(image_paths_by_key.keys()))
    for key in all_keys:
        img_path = image_paths_by_key[key]
        masks_dict = seg_masks_by_key.get(key, {})
        has_seg = len(masks_dict) > 0
        severity = grading_map.get(key, -1)
        dr_label = int(severity > 0) if severity >= 0 else (1 if has_seg else -1)

        # Skip orphan images with neither grading nor segmentation
        if severity < 0 and not has_seg:
            continue

        records.append(
            {
                "image_id": f"idrid_{key}",
                "image_path": str(img_path.resolve()),
                "dataset": "idrid",
                "severity_label": severity,
                "dr_label": dr_label,
                "has_seg_mask": has_seg,
                "mask_ma_path": masks_dict.get("Microaneurysms", ""),
                "mask_he_path": masks_dict.get("Hemorrhages", ""),
                "mask_ex_path": masks_dict.get("Hard Exudates", ""),
                "mask_se_path": masks_dict.get("Soft Exudates", ""),
            }
        )

    return pd.DataFrame(records)


def build_unified_manifests(
    aptos_dir: Path = APTOS_DIR,
    idrid_dir: Path = IDRID_DIR,
    output_dir: Path = MANIFESTS_DIR,
    seed: int = RANDOM_SEED,
) -> dict[str, pd.DataFrame]:
    """Build stratified train/val/test CSV manifests combining APTOS 2019 and IDRiD."""
    aptos_df = discover_aptos2019(aptos_dir)
    idrid_df = discover_idrid(idrid_dir)

    frames = [df for df in (aptos_df, idrid_df) if not df.empty]
    if not frames:
        raise FileNotFoundError(
            f"No dataset images found under {aptos_dir} or {idrid_dir}. "
            "Run --download-aptos or place APTOS/IDRiD files under data/raw/."
        )

    full_df = pd.concat(frames, ignore_index=True)
    # Stratify jointly by dataset + severity_label + has_seg_mask when counts permit
    strat_key = (
        full_df["dataset"].astype(str)
        + "_"
        + full_df["severity_label"].astype(str)
        + "_"
        + full_df["has_seg_mask"].astype(str)
    )
    # Collapse rare strata (<3 samples) to severity_label alone so StratifiedShuffleSplit never fails
    counts = strat_key.value_counts()
    rare_keys = counts[counts < 3].index
    strat_key = strat_key.where(~strat_key.isin(rare_keys), full_df["severity_label"].astype(str))
    counts2 = strat_key.value_counts()
    if (counts2 < 2).any():
        strat_key = full_df["dr_label"].astype(str)

    splitter_1 = StratifiedShuffleSplit(
        n_splits=1, test_size=(VAL_RATIO + TEST_RATIO), random_state=seed
    )
    train_idx, temp_idx = next(splitter_1.split(full_df, strat_key))
    train_df = full_df.iloc[train_idx].reset_index(drop=True)
    temp_df = full_df.iloc[temp_idx].reset_index(drop=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    if VAL_RATIO > 0.0:
        temp_strat = strat_key.iloc[temp_idx]
        val_prop_of_temp = VAL_RATIO / (VAL_RATIO + TEST_RATIO)
        if (temp_strat.value_counts() < 2).any():
            temp_strat = temp_df["dr_label"].astype(str)

        splitter_2 = StratifiedShuffleSplit(
            n_splits=1, test_size=(1.0 - val_prop_of_temp), random_state=seed
        )
        val_rel_idx, test_rel_idx = next(splitter_2.split(temp_df, temp_strat))
        val_df = temp_df.iloc[val_rel_idx].reset_index(drop=True)
        test_df = temp_df.iloc[test_rel_idx].reset_index(drop=True)
        val_df.to_csv(output_dir / "val.csv", index=False)
    else:
        val_df = pd.DataFrame(columns=full_df.columns)
        test_df = temp_df
        stale_val = output_dir / "val.csv"
        if stale_val.exists():
            stale_val.unlink()

    train_df.to_csv(output_dir / "train.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)
    full_df.to_csv(output_dir / "all_samples.csv", index=False)

    return {"train": train_df, "val": val_df, "test": test_df, "all": full_df}


def create_synthetic_smoke_dataset(
    output_dir: Path,
    num_samples: int = 20,
    image_size: tuple[int, int] = (256, 256),
    seed: int = RANDOM_SEED,
) -> Path:
    """Create a tiny synthetic fundus-like dataset solely for automated pipeline unit tests."""
    rng = np.random.default_rng(seed)
    img_dir = output_dir / "images"
    mask_dir = output_dir / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    h, w = image_size
    rows: list[dict[str, Any]] = []
    for i in range(num_samples):
        grade = i % 5
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        cv2.circle(canvas, (w // 2, h // 2), int(min(h, w) * 0.44), (175, 85, 45), -1)
        # Bright optic disc
        cv2.circle(canvas, (int(w * 0.36), int(h * 0.48)), 16, (235, 195, 120), -1)

        mask_paths: dict[str, str] = {code: "" for code in LESION_SHORT_CODES}
        has_seg = grade > 0
        for c_idx, code in enumerate(LESION_SHORT_CODES):
            m = np.zeros((h, w), dtype=np.uint8)
            if has_seg and c_idx < grade:
                for _ in range(grade + 1):
                    cx = int(rng.integers(int(w * 0.25), int(w * 0.75)))
                    cy = int(rng.integers(int(h * 0.25), int(h * 0.75)))
                    r = 3 if code == "MA" else 6
                    color = (120, 20, 20) if code in ("MA", "HE") else (245, 230, 120)
                    cv2.circle(canvas, (cx, cy), r, color, -1)
                    cv2.circle(m, (cx, cy), r, 255, -1)
            mp = mask_dir / f"sample_{i:03d}_{code}.png"
            cv2.imwrite(str(mp), m)
            mask_paths[code] = str(mp.resolve())

        img_path = img_dir / f"sample_{i:03d}.png"
        cv2.imwrite(str(img_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
        rows.append(
            {
                "image_id": f"smoke_{i:03d}",
                "image_path": str(img_path.resolve()),
                "dataset": "synthetic_smoke",
                "severity_label": grade,
                "dr_label": int(grade > 0),
                "has_seg_mask": has_seg,
                "mask_ma_path": mask_paths["MA"],
                "mask_he_path": mask_paths["HE"],
                "mask_ex_path": mask_paths["EX"],
                "mask_se_path": mask_paths["SE"],
            }
        )

    manifest_path = output_dir / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest_path, index=False)
    return manifest_path


def print_dataset_summary() -> None:
    """Print discovered dataset counts and manifest statistics."""
    aptos_df = discover_aptos2019()
    idrid_df = discover_idrid()
    print(f"APTOS 2019 images discovered: {len(aptos_df)}")
    if not aptos_df.empty:
        print(aptos_df["severity_label"].value_counts().sort_index().to_dict())

    print(f"IDRiD images discovered: {len(idrid_df)}")
    if not idrid_df.empty:
        print("  Segmentation mask samples:", int(idrid_df["has_seg_mask"].sum()))
        graded = idrid_df[idrid_df["severity_label"] >= 0]
        if not graded.empty:
            print("  Grading distribution:", graded["severity_label"].value_counts().sort_index().to_dict())


def main() -> None:
    parser = argparse.ArgumentParser(description="Diabetic Retinopathy Dataset Manager")
    parser.add_argument("--download-aptos", action="store_true", help="Download APTOS 2019 via Kaggle CLI")
    parser.add_argument("--build-manifests", action="store_true", help="Create train/val/test CSV manifests")
    parser.add_argument("--summary", action="store_true", help="Print discovered dataset summary")
    args = parser.parse_args()

    if args.download_aptos:
        download_aptos2019()
    if args.build_manifests:
        manifests = build_unified_manifests()
        for split, df in manifests.items():
            if split != "all":
                print(
                    f"Saved {split}: {len(df)} samples "
                    f"(seg masks: {int(df['has_seg_mask'].sum())})"
                )
    if args.summary or (not args.download_aptos and not args.build_manifests):
        print_dataset_summary()


if __name__ == "__main__":
    main()

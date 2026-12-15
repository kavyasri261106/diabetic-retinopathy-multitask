# Dataset Directory

Datasets are excluded from Git version control due to file size and redistribution policies.

## 1. APTOS 2019 Blindness Detection (Severity Grading)
- **Source:** Kaggle (`aptos2019-blindness-detection`)
- **Expected folder:** `data/raw/aptos2019/`
  - `train.csv` (`id_code`, `diagnosis`)
  - `train_images/*.png`
- **Auto-download (requires `~/.kaggle/kaggle.json`):**
  ```powershell
  python -m src.data_loader --download-aptos
  ```

## 2. IDRiD — Indian Diabetic Retinopathy Image Dataset
- **Expected folder:** `data/raw/idrid/`
- Supports both:
  - **B. Disease Grading:** `a. IDRiD_Disease Grading_Training Labels.csv`, `b. IDRiD_Disease Grading_Testing Labels.csv`, and corresponding images.
  - **A. Segmentation (4 Lesions):** original images + ground-truth masks for:
    - `1. Microaneurysms`
    - `2. Haemorrhages`
    - `3. Hard Exudates`
    - `4. Soft Exudates`

## 3. Optional Cross-Dataset Evaluation
- **EyePACS:** `data/raw/eyepacs/`
- **Messidor:** `data/raw/messidor/`

## Generate Unified Manifests
```powershell
python -m src.data_loader --build-manifests
```
This creates stratified `train.csv`, `val.csv`, and `test.csv` manifests under `data/processed/manifests/` with lesion mask paths linked wherever available.

# An Explainable Multi-Task Deep Learning Framework for Diabetic Retinopathy Detection, Severity Grading and Retinal Lesion Localization

An end-to-end, research-oriented deep learning system that accepts a retinal fundus image and performs three simultaneous tasks alongside explainable visual outputs:

1. **DR Detection (Binary):** Screening decision (`No DR` vs. `DR Detected`), with direct comparison between a dedicated binary head and the grade-derived probability `1 - P(Grade 0)`.
2. **Severity Grading (5-Class ICDR):** `0: No DR`, `1: Mild`, `2: Moderate`, `3: Severe`, `4: Proliferative DR`.
3. **Lesion Localization (4-Class U-Net Segmentation):** Pixel-level segmentation masks for:
   - `MA`: Microaneurysms
   - `HE`: Hemorrhages
   - `EX`: Hard Exudates
   - `SE`: Soft Exudates (Cotton Wool Spots)
4. **Dual Explainability:** Grad-CAM attention overlays compared side-by-side with predicted retinal lesion masks.

> **Medical Disclaimer:** This is an academic research prototype. It is **not** a clinically validated diagnostic tool and must not be used for medical decision-making.

---

## Architecture Overview

```text
Retinal Fundus Image (384x384)
        │
        ▼
Circle Crop + Hybrid Ben Graham / CLAHE Preprocessing
        │
        ▼
Shared EfficientNet-B3 Encoder (Multi-Scale Feature Pyramid)
   ├──► Branch 1: Binary DR Detection Head (GAP + Dropout + Linear -> 1 logit)
   ├──► Branch 2: 5-Stage Severity Grading Head (GAP + Dropout + Linear -> 5 logits)
   └──► Branch 3: U-Net Attention Decoder (Skip Connections -> 4 Lesion Masks)
        │
        ▼
Grad-CAM + Lesion Overlay + Streamlit Screening Report
```

---

## Project Structure

```text
diabetic-retinopathy-project/
├── app.py                                   # Streamlit clinical-style screening & visualization app
├── requirements.txt                         # Project dependencies
├── config/
│   └── config.py                            # Central paths, classes, preprocessing & hyperparameters
├── data/
│   └── README.md                            # Dataset placement instructions (APTOS 2019, IDRiD, EyePACS, Messidor)
├── notebooks/
│   └── train_colab_multitask_dr.ipynb       # Complete GPU training & evaluation notebook for Google Colab
├── src/
│   ├── __init__.py
│   ├── data_loader.py                       # Kaggle/IDRiD ingestion, mask matching & stratified manifest splits
│   ├── quality.py                           # Fundus image quality checks (resolution, blur, exposure, contrast)
│   ├── preprocessing.py                     # FOV circular crop, Ben Graham filtering, CLAHE, PyTorch datasets
│   ├── model.py                             # Multi-Task EfficientNet-B3 + U-Net + ViT/ResNet comparison models
│   ├── losses.py                            # Partial-supervision multi-task loss (Focal + QWK-friendly + Dice/BCE)
│   ├── metrics.py                           # QWK, Macro F1, ROC-AUC, Binary vs Derived comparison, Dice & IoU
│   ├── gradcam.py                           # Grad-CAM extractor & complementary Grad-CAM vs Lesion Mask visualizer
│   ├── train.py                             # Two-stage AMP trainer, TTA evaluator, ONNX exporter, ablation runner
│   ├── evaluate.py                          # Cross-dataset evaluation & publication-ready figures
│   └── inference.py                         # Unified inference engine (PyTorch / ONNX / heuristic preview fallback)
├── models/                                  # Trained weights (.pt / .onnx) and model_metadata.json
├── reports/                                 # Evaluation curves, confusion matrices, and research metrics
├── assets/                                  # UI and documentation assets
└── tests/                                   # Automated unit & integration tests
```

---

## Quick Start

### 1. Setup Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
*(On Windows, if PyTorch raises a DLL load error for `c10.dll`, install the Microsoft Visual C++ 2015–2022 Redistributable x64.)*

### 2. Prepare Datasets (APTOS 2019 + IDRiD)
1. **APTOS 2019** (Kaggle `aptos2019-blindness-detection`):
   Place `kaggle.json` in `~/.kaggle/kaggle.json` and run:
   ```powershell
   python -m src.data_loader --download-aptos
   ```
2. **IDRiD** (Disease Grading + Segmentation):
   Download IDRiD from IEEE DataPort / official source and extract into `data/raw/idrid/`.
3. **Build Unified Stratified Manifests:**
   ```powershell
   python -m src.data_loader --build-manifests
   ```

### 3. Train for High Accuracy (Recommended: Google Colab GPU)
Open `notebooks/train_colab_multitask_dr.ipynb` in Google Colab with a T4/A100/L4 GPU runtime:
- Runs Ben Graham + CLAHE fundus preprocessing
- Trains in 2 stages (warmup + differential-LR fine-tuning with AMP & cosine annealing)
- Evaluates with 4x Test-Time Augmentation (TTA), QWK, Macro F1, Binary Head vs Derived `1 - P(Grade 0)`, and Lesion Dice/IoU
- Runs research ablations (Multi-Task vs Classification-Only, EfficientNet-B3 vs ViT)
- Exports `best_multitask_dr.pt`, `best_multitask_dr.onnx`, and `model_metadata.json` for `models/`

Or train locally via CLI:
```powershell
python -m src.train --epochs-warmup 6 --epochs-finetune 24 --batch-size 16
```

### 4. Run the Streamlit Screening App
```powershell
streamlit run app.py
```

### 5. Run Automated Tests
```powershell
python -m unittest discover -s tests -v
```

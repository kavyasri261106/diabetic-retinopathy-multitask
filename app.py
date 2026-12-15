"""Streamlit Web Application for the Explainable Multi-Task DR Framework.

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

from config.config import (
    ASSETS_DIR,
    CLASS_DESCRIPTIONS,
    CLASS_NAMES,
    DEFAULT_PREPROCESS_MODE,
    FIGURES_DIR,
    LESION_CLASSES,
    LESION_COLORS_RGB,
    MEDICAL_DISCLAIMER,
    MODEL_METADATA_PATH,
    SEG_THRESHOLD,
)
from src.inference import DRScreeningEngine

st.set_page_config(
    page_title="Multi-Task DR Screening & Lesion Localization",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_engine() -> DRScreeningEngine:
    """Cache the loaded model backend across Streamlit reruns."""
    return DRScreeningEngine()


def _render_image(container: object, image: object, caption: str) -> None:
    """Render an image cleanly across Streamlit 1.39 (use_column_width) and 1.40+ (use_container_width)."""
    params = inspect.signature(container.image).parameters  # type: ignore[attr-defined]
    if "use_container_width" in params:
        container.image(image, caption=caption, use_container_width=True)  # type: ignore[attr-defined]
    else:
        container.image(image, caption=caption, use_column_width=True)  # type: ignore[attr-defined]


def _generate_demo_fundus(seed: int = 42) -> np.ndarray:
    """Create a synthetic fundus-like preview image solely for UI testing."""
    rng = np.random.default_rng(seed)
    h, w = 512, 512
    img = np.zeros((h, w, 3), dtype=np.uint8)
    cv2.circle(img, (w // 2, h // 2), 220, (182, 88, 44), -1)
    # Optic disc
    cv2.circle(img, (185, 250), 34, (242, 205, 130), -1)
    # Simulated vessels
    for pts in [
        [(185, 250), (260, 180), (350, 145)],
        [(185, 250), (275, 320), (370, 360)],
        [(185, 250), (140, 170), (110, 120)],
    ]:
        cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, (125, 40, 25), 4)
    # Simulated microaneurysms & hard exudates
    for _ in range(8):
        cx, cy = int(rng.integers(150, 370)), int(rng.integers(150, 370))
        cv2.circle(img, (cx, cy), 4, (105, 15, 15), -1)
    for _ in range(6):
        cx, cy = int(rng.integers(200, 360)), int(rng.integers(180, 340))
        cv2.circle(img, (cx, cy), 6, (245, 228, 115), -1)
    return img


def main() -> None:
    engine = get_engine()

    st.title("👁️ Explainable Multi-Task Diabetic Retinopathy Framework")
    st.caption(
        "DR Detection • 5-Stage Severity Grading • 4-Lesion U-Net Localization • Grad-CAM Explainability"
    )
    st.warning(MEDICAL_DISCLAIMER)

    # Sidebar Controls
    with st.sidebar:
        st.header("⚙️ Configuration")
        if engine.model_loaded:
            st.success(f"Model Active ({engine.backend_mode.upper()} | {engine.backbone_name})")
        else:
            st.info("Preview Mode (No trained weights found in `models/` yet)")

        preprocess_mode = st.selectbox(
            "Fundus Preprocessing Mode",
            options=["hybrid", "ben_graham", "clahe", "standard"],
            index=["hybrid", "ben_graham", "clahe", "standard"].index(
                engine.preprocess_mode
                if engine.preprocess_mode in ("hybrid", "ben_graham", "clahe", "standard")
                else DEFAULT_PREPROCESS_MODE
            ),
        )
        seg_threshold = st.slider(
            "Lesion Mask Threshold",
            min_value=0.15,
            max_value=0.85,
            value=float(SEG_THRESHOLD),
            step=0.05,
        )
        gradcam_target = st.radio(
            "Grad-CAM Target Branch",
            options=["severity", "detection"],
            format_func=lambda x: "5-Stage Severity Head" if x == "severity" else "Binary DR Detection Head",
        )

        st.divider()
        st.subheader("Lesion Color Legend")
        for lesion_name in LESION_CLASSES:
            r, g, b = LESION_COLORS_RGB[lesion_name]
            st.markdown(
                f"<span style='display:inline-block;width:12px;height:12px;"
                f"background-color:rgb({r},{g},{b});border-radius:2px;margin-right:8px;'></span>"
                f"**{lesion_name}**",
                unsafe_allow_html=True,
            )

    tab_screen, tab_eval, tab_arch = st.tabs(
        ["🔬 Screening & Localization", "📊 Evaluation & Benchmarks", "🧠 Architecture & Scale"]
    )

    # ------------------------------------------------------------------
    # TAB 1: Screening & Lesion Localization
    # ------------------------------------------------------------------
    with tab_screen:
        col_up, col_demo = st.columns([2.5, 1.5])
        with col_up:
            uploaded = st.file_uploader(
                "Upload a retinal fundus image (PNG, JPG, JPEG, TIF)",
                type=["png", "jpg", "jpeg", "tif", "tiff"],
            )
        sample_dir = ASSETS_DIR / "sample_images"
        sample_files = sorted(
            p for p in sample_dir.glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")
        ) if sample_dir.exists() else []
        with col_demo:
            sample_options = [p.name for p in sample_files] + ["Synthetic UI preview"]
            chosen_sample = st.selectbox(
                "Or test a built-in sample image",
                options=sample_options,
                index=0,
            )

        rgb_img: np.ndarray | None = None
        if uploaded is not None:
            pil_img = Image.open(uploaded).convert("RGB")
            rgb_img = np.array(pil_img)
        elif chosen_sample == "Synthetic UI preview":
            rgb_img = _generate_demo_fundus()
            st.caption("Showing a synthetic fundus-like image for UI & preprocessing demonstration.")
        else:
            sample_path = sample_dir / chosen_sample
            rgb_img = np.array(Image.open(sample_path).convert("RGB"))
            st.caption(f"Loaded public-domain sample fundus image: `{chosen_sample}`")

        if rgb_img is None:
            st.info("Upload a retinal fundus photograph above to begin screening.")
        else:
            result = engine.predict(
                rgb_img,
                preprocess_mode_override=preprocess_mode,
                seg_threshold=seg_threshold,
                gradcam_target_task=gradcam_target,
            )

            # Quality Check Banner
            qr = result.quality_report
            with st.expander(
                f"📋 Image Quality Check: {'PASSED' if qr.passed else 'FAILED'} "
                f"({qr.width}x{qr.height}, FOV={qr.fov_coverage:.1%})",
                expanded=not qr.passed,
            ):
                q1, q2, q3, q4 = st.columns(4)
                q1.metric("Resolution", f"{qr.width}×{qr.height}")
                q2.metric("FOV Brightness", f"{qr.brightness:.1f}")
                q3.metric("Contrast (Std)", f"{qr.contrast:.1f}")
                q4.metric("Sharpness (Lap. Var)", f"{qr.blur_score:.1f}")
                for err in qr.errors:
                    st.error(err)
                for warn in qr.warnings:
                    st.warning(warn)

            if not result.model_loaded:
                st.warning(result.status_message)

            # Visual Panels
            st.subheader("Retinal Image & Explainability Panels")
            vis_cols = st.columns(4 if result.model_loaded else 2)
            _render_image(vis_cols[0], result.natural_cropped_rgb, "1. FOV-Cropped Natural Fundus")
            _render_image(vis_cols[1], result.preprocessed_rgb, f"2. Preprocessed ({preprocess_mode})")
            if result.model_loaded:
                if result.gradcam_overlay_rgb is not None:
                    _render_image(vis_cols[2], result.gradcam_overlay_rgb, "3. Grad-CAM Attention Overlay")
                else:
                    vis_cols[2].info("Grad-CAM requires the PyTorch backend.")

                if result.lesion_overlay_rgb is not None:
                    _render_image(vis_cols[3], result.lesion_overlay_rgb, "4. 4-Lesion U-Net Localization")

            # Multi-Task Report
            if result.model_loaded and result.predicted_grade is not None:
                st.divider()
                st.subheader("Multi-Task Screening Report")

                m1, m2, m3, m4 = st.columns(4)
                m1.metric(
                    "Task 1: DR Detection",
                    "DR Detected" if result.dr_detected else "No DR",
                )
                m2.metric("Binary Head P(DR)", f"{result.det_head_probability:.1%}")
                m3.metric("Derived 1 - P(Grade 0)", f"{result.derived_dr_probability:.1%}")
                m4.metric("Task 2: Severity Grade", result.predicted_grade_name)

                left_rep, right_rep = st.columns([1.2, 1.0])
                with left_rep:
                    prob_df = pd.DataFrame(
                        {
                            "Severity Stage": list(result.grade_probabilities.keys()),
                            "Probability": list(result.grade_probabilities.values()),
                        }
                    )
                    fig = px.bar(
                        prob_df,
                        x="Probability",
                        y="Severity Stage",
                        orientation="h",
                        range_x=[0, 1],
                        text=prob_df["Probability"].map(lambda v: f"{v:.1%}"),
                        title="5-Stage Severity Probability Distribution",
                    )
                    fig.update_layout(height=310, yaxis={"categoryorder": "array", "categoryarray": list(CLASS_NAMES.values())[::-1]})
                    st.plotly_chart(fig, use_container_width=True)
                    st.info(f"**Clinical Summary:** {result.grade_description}\n\n**Reference Guidance:** {result.referral_guidance}")

                with right_rep:
                    st.markdown("#### Task 3: Retinal Lesion Breakdown")
                    if result.lesion_stats:
                        lesion_rows = [
                            {
                                "Lesion": name,
                                "Detected": "Yes" if stats["detected"] else "No",
                                "FOV Area (%)": stats["fov_coverage_pct"],
                                "Max Confidence": f"{stats['max_confidence']:.1%}",
                            }
                            for name, stats in result.lesion_stats.items()
                        ]
                        st.dataframe(pd.DataFrame(lesion_rows), use_container_width=True, hide_index=True)

                    if result.cam_lesion_alignment:
                        st.markdown("#### Grad-CAM vs Lesion Mask Alignment")
                        a1, a2, a3 = st.columns(3)
                        a1.metric("Lesion Recall by CAM", f"{result.cam_lesion_alignment['lesion_recall_by_cam']:.1%}")
                        a2.metric("CAM Precision on Lesions", f"{result.cam_lesion_alignment['cam_precision_on_lesions']:.1%}")
                        a3.metric("CAM–Lesion IoU", f"{result.cam_lesion_alignment['cam_lesion_iou']:.3f}")

    # ------------------------------------------------------------------
    # TAB 2: Evaluation & Research Benchmarks
    # ------------------------------------------------------------------
    with tab_eval:
        if MODEL_METADATA_PATH.exists():
            meta = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
            em = meta.get("eval_metrics", {})
            grading = em.get("grading", {})
            det = em.get("detection", {})
            seg = em.get("segmentation", {})

            st.subheader(
                f"Evaluation Summary ({meta.get('backbone_name', 'efficientnet_b3')} | "
                f"Split: {meta.get('eval_split', 'test')})"
            )
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Grading Accuracy", f"{grading.get('accuracy', 0):.2%}")
            c2.metric("Quadratic Weighted Kappa", f"{grading.get('qwk', 0):.4f}")
            c3.metric("Binary Head ROC-AUC", f"{det.get('binary_head', {}).get('roc_auc', 0):.4f}")
            c4.metric("Mean Lesion Dice", f"{seg.get('mean_dice', 0):.4f}")

            st.markdown("#### Dedicated Binary Detection Head vs Derived `1 - P(Grade 0)`")
            comp_rows = []
            for label, key in [("Dedicated Binary Head", "binary_head"), ("Derived 1 - P(Grade 0)", "derived_from_grading")]:
                d = det.get(key, {})
                if d:
                    comp_rows.append({"Method": label, **d})
            if comp_rows:
                st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

            fig_paths = sorted(Path(FIGURES_DIR).glob("*.png")) if Path(FIGURES_DIR).exists() else []
            if fig_paths:
                st.subheader("Generated Training & Evaluation Figures")
                for i in range(0, len(fig_paths), 2):
                    cols = st.columns(2)
                    _render_image(cols[0], str(fig_paths[i]), fig_paths[i].stem.replace("_", " ").title())
                    if i + 1 < len(fig_paths):
                        _render_image(cols[1], str(fig_paths[i + 1]), fig_paths[i + 1].stem.replace("_", " ").title())
        else:
            st.info(
                "No evaluation metadata found yet (`models/model_metadata.json`). "
                "Run `notebooks/train_colab_multitask_dr.ipynb` on Google Colab GPU and copy the "
                "generated `models/` and `reports/figures/` folders here to populate live benchmarks."
            )

    # ------------------------------------------------------------------
    # TAB 3: Architecture & Grading Scale
    # ------------------------------------------------------------------
    with tab_arch:
        st.subheader("Multi-Task Architecture")
        st.markdown(
            """
            1. **Preprocessing:** Retinal FOV circular border cropping + Hybrid CLAHE & Ben Graham illumination normalization (`384×384`).
            2. **Shared Backbone:** `EfficientNet-B3` multi-scale feature pyramid.
            3. **Branch 1 (DR Detection):** Avg+Max pooling MLP head for binary DR screening.
            4. **Branch 2 (Severity Grading):** Avg+Max pooling MLP head trained with class-weighted Focal + QWK-aligned ordinal loss.
            5. **Branch 3 (Lesion Localization):** 5-stage Attention U-Net decoder with scSE blocks predicting 4 pixel-level lesion masks.
            """
        )

        st.subheader("ICDR 5-Stage Diabetic Retinopathy Grading Scale")
        scale_df = pd.DataFrame(
            [
                {"Grade": k, "Category": CLASS_NAMES[k], "Clinical Description": CLASS_DESCRIPTIONS[k]}
                for k in sorted(CLASS_NAMES.keys())
            ]
        )
        st.dataframe(scale_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()

"""
Phase 8 — Streamlit interactive demo and evaluation dashboard.

FAST-NUCES Karachi · Generative AI Project · Fall 2026
Group Members:
- Usman Khalid (23K-0516)
- Ali Aamir Khan (23K-0844)

Run:
    cd E:\\genaiproj
    .\\venvs\\cgan\\Scripts\\streamlit run app.py
"""

import sys
import os
import tempfile
from pathlib import Path
from io import BytesIO

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "src"))

MASKER_PATH = REPO_ROOT / "config" / "release-github-v1" / "model" / "masker"
PAINTER_PATH = REPO_ROOT / "config" / "release-github-v1" / "model" / "painter"
RESULTS_DIR = REPO_ROOT / "results"
INFERENCES_DIR = RESULTS_DIR / "inferences"
OVERLAYS_DIR = RESULTS_DIR / "overlays"
BEST_DIR = RESULTS_DIR / "best_5"
WORST_DIR = RESULTS_DIR / "worst_5"
RAW_DIR = REPO_ROOT / "data" / "raw_web"
EVAL_IMAGES = REPO_ROOT / "data" / "eval" / "images"
EVAL_MASKS = REPO_ROOT / "data" / "eval" / "masks"

DISCLAIMER = "AI-generated flood scenario — not a forecast"


# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ClimateGAN — Flood Scenario Visualiser",
    page_icon="🌊",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Red Top Banner — strictly required on all views
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div style="background:#b30000;color:white;padding:12px 18px;
                border-radius:6px;font-size:1.15rem;font-weight:bold;text-align:center;margin-bottom:15px;">
        ⚠️ {DISCLAIMER}
    </div>
    """,
    unsafe_allow_html=True,
)

st.title("🌊 ClimateGAN: Pretrained Masker & Painter Inference")
st.caption(
    "National University of Computer & Emerging Sciences (FAST-NUCES), Karachi Campus · "
    "CS Dept · Generative AI Project (Fall 2026) · "
    "Usman Khalid (23K-0516) & Ali Aamir Khan (23K-0844)"
)

# ---------------------------------------------------------------------------
# Model caching
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading ClimateGAN weights on CPU …")
def load_model():
    """Load and cache infer module functions. Returns (run_masker, run_painter, error)."""
    masker_ckpt = MASKER_PATH / "checkpoints" / "latest_ckpt.pth"
    painter_ckpt = PAINTER_PATH / "checkpoints" / "latest_ckpt.pth"
    if not masker_ckpt.exists() or not painter_ckpt.exists():
        return None, None, (
            f"Model weights not found.\n"
            f"Expected:\n  {masker_ckpt}\n  {painter_ckpt}\n"
        )
    try:
        from infer import run_masker, run_painter
        return run_masker, run_painter, None
    except Exception as e:
        return None, None, str(e)


# ---------------------------------------------------------------------------
# Main Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🚀 Live Inference Demo",
    "🖼️ Inferences Gallery (20 Scenes)",
    "📊 Quantitative Metrics (IoU / Precision / Recall)",
    "📋 Painter Rubric & Agreement",
    "✏️ Ground-Truth Annotator",
    "📖 Project Overview & Ethics",
])


# ===========================================================================
# TAB 1: Live Inference Demo
# ===========================================================================
with tab1:
    st.subheader("Upload Street Photo for Flood Scenario Visualisation")
    st.markdown(
        "Upload a dry daylight street photograph (JPEG or PNG). "
        "The **Masker** will detect flood-plausible ground regions, "
        "and the **Painter** will synthesise water textures and reflections."
    )

    with st.expander("ℹ️ Hardware & Model Notice"):
        st.info(
            "⚡ Running on CPU (PyTorch 2.2 CPU-only; no CUDA discrete GPU). "
            "Inference typically takes 30–90 seconds per image. "
            "Model: Schmidt et al., ICLR 2022 (cc-ai/climategan)."
        )

    run_masker_fn, run_painter_fn, model_err = load_model()
    if model_err:
        st.error(f"Cannot run live inference: {model_err}")
    else:
        col_ctrl1, col_ctrl2 = st.columns([2, 1])
        with col_ctrl1:
            uploaded = st.file_uploader(
                "Select a dry street photograph",
                type=["jpg", "jpeg", "png"],
                key="uploader_tab1"
            )
        with col_ctrl2:
            threshold = st.slider(
                "Mask binarisation threshold", 0.1, 0.9, 0.5, 0.05,
                help="Pixels with probability above this threshold are flooded."
            )

        if uploaded is not None:
            suffix = Path(uploaded.name).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded.read())
                tmp_path = tmp.name

            try:
                prog = st.empty()
                prog.info("⏳ Running Masker … (estimating plausible water surface)")
                with st.spinner("Running Masker …"):
                    mask = run_masker_fn(tmp_path)

                prog.info("⏳ Running Painter … (synthesising water texture and reflections)")
                with st.spinner("Running Painter …"):
                    flooded_pil = run_painter_fn(tmp_path, mask)

                prog.success("✅ Inference completed!")

                # Prepare visuals
                input_pil = Image.open(tmp_path).convert("RGB")
                mask_bin = (mask > threshold).astype(np.float32)
                mask_vis = Image.fromarray((mask_bin * 255).astype(np.uint8)).convert("RGB")

                st.markdown("### Results (3-Panel View)")
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.markdown("**1. Original Input**")
                    st.image(input_pil, use_container_width=True)
                with c2:
                    st.markdown("**2. Predicted Mask**")
                    st.image(mask_vis, use_container_width=True)
                with c3:
                    st.markdown("**3. Flooded Scenario**")
                    st.image(flooded_pil, use_container_width=True)

                st.markdown(
                    f"<p style='text-align:center;color:#b30000;font-weight:bold;font-size:1.1rem;'>{DISCLAIMER}</p>",
                    unsafe_allow_html=True,
                )

                # Burned-in watermark image for download
                W, H = input_pil.width, input_pil.height
                download_img = Image.new("RGB", (W * 3, H + 40), (25, 25, 25))
                download_img.paste(input_pil.resize((W, H)), (0, 40))
                download_img.paste(mask_vis.resize((W, H)), (W, 40))
                download_img.paste(flooded_pil.resize((W, H)), (W * 2, 40))
                draw = ImageDraw.Draw(download_img)
                try:
                    font = ImageFont.truetype("arial.ttf", 20)
                except Exception:
                    font = ImageFont.load_default()
                draw.text((12, 10), DISCLAIMER, fill=(240, 60, 60), font=font)

                buf = BytesIO()
                download_img.save(buf, format="JPEG", quality=90)
                st.download_button(
                    "⬇️ Download Scenario Strip (with burned-in disclaimer)",
                    data=buf.getvalue(),
                    file_name=f"{Path(uploaded.name).stem}_flood_scenario.jpg",
                    mime="image/jpeg",
                )

            finally:
                try:
                    os.unlink(tmp_path)
                except Exception:
                    pass


# ===========================================================================
# TAB 2: Inferences Gallery
# ===========================================================================
with tab2:
    st.subheader("Precomputed Flood Inferences on 20 Pakistani Street Scenes")
    st.markdown(
        "Explore the 20 street photographs from Wikimedia Commons (Karachi, Lahore, Rawalpindi, Peshawar, Islamabad) "
        "processed through the pretrained ClimateGAN Masker and Painter."
    )

    contact_sheet = RESULTS_DIR / "contact_sheet_20_inferences.jpg"
    if contact_sheet.exists():
        with st.expander("👁️ View Full 20-Scene Contact Sheet", expanded=False):
            st.image(str(contact_sheet), use_container_width=True)

    comparisons = sorted(INFERENCES_DIR.glob("*_comparison.jpg"))
    if not comparisons:
        st.warning("No precomputed inference comparisons found in results/inferences/.")
    else:
        st.markdown(f"**Found {len(comparisons)} precomputed scene comparisons:**")
        selected_stem = st.selectbox(
            "Select an image to inspect:",
            [p.stem.replace("_comparison", "") for p in comparisons]
        )
        if selected_stem:
            comp_path = INFERENCES_DIR / f"{selected_stem}_comparison.jpg"
            mask_path = INFERENCES_DIR / f"{selected_stem}_mask.png"
            flood_path = INFERENCES_DIR / f"{selected_stem}_flooded.png"

            if comp_path.exists():
                st.image(str(comp_path), caption=f"{selected_stem} — Input | Mask | Flooded", use_container_width=True)

            c_sub1, c_sub2 = st.columns(2)
            with c_sub1:
                if mask_path.exists():
                    st.caption("Raw Predicted Mask PNG")
                    st.image(str(mask_path), use_container_width=True)
            with c_sub2:
                if flood_path.exists():
                    st.caption("Full Flooded Visualisation PNG")
                    st.image(str(flood_path), use_container_width=True)


# ===========================================================================
# TAB 3: Quantitative Metrics
# ===========================================================================
with tab3:
    st.subheader("Quantitative Evaluation — IoU, Precision, and Recall")
    st.markdown(
        "Evaluated on **N=20** benchmark street photographs against manually annotated reference masks "
        "following the author conventions and `docs/ANNOTATION_GUIDE.md`."
    )

    summary_csv = RESULTS_DIR / "metrics_summary.csv"
    per_img_csv = RESULTS_DIR / "metrics_per_image.csv"

    if summary_csv.exists() and per_img_csv.exists():
        df_sum = pd.read_csv(summary_csv)
        df_per = pd.read_csv(per_img_csv)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Evaluated Images (N)", int(df_sum["N"].iloc[0]))
        m2.metric("Mean IoU", f"{df_sum['iou_mean'].iloc[0]:.4f} ± {df_sum['iou_std'].iloc[0]:.4f}")
        m3.metric("Mean Precision", f"{df_sum['precision_mean'].iloc[0]:.4f} ± {df_sum['precision_std'].iloc[0]:.4f}")
        m4.metric("Mean Recall", f"{df_sum['recall_mean'].iloc[0]:.4f} ± {df_sum['recall_std'].iloc[0]:.4f}")

        st.markdown("#### Per-Image Metric Breakdown")
        st.dataframe(
            df_per[["image_id", "iou", "precision", "recall", "tp", "fp", "fn"]].sort_values("iou", ascending=False),
            use_container_width=True
        )

        st.markdown("---")
        st.markdown("#### Best 5 and Worst 5 Performing Scenes")
        col_b, col_w = st.columns(2)

        with col_b:
            st.markdown("##### 🏆 Best 5 Scenes (Highest IoU)")
            best_files = list(BEST_DIR.glob("*.jpg"))
            for b_file in best_files:
                st.image(str(b_file), caption=b_file.stem.replace("_overlay", ""), use_container_width=True)

        with col_w:
            st.markdown("##### ⚠️ Worst 5 Scenes (Failure Cases)")
            worst_files = list(WORST_DIR.glob("*.jpg"))
            for w_file in worst_files:
                st.image(str(w_file), caption=w_file.stem.replace("_overlay", ""), use_container_width=True)
    else:
        st.info("Metrics not computed yet. Run `python src/evaluate.py` to populate.")


# ===========================================================================
# TAB 4: Painter Rubric & Agreement
# ===========================================================================
with tab4:
    st.subheader("Painter Visual Coherence Evaluation & Inter-Rater Agreement")
    st.markdown(
        "Structured qualitative evaluation across 4 criteria (1–5 scale): "
        "**Water Realism**, **Reflections**, **Mask Boundary Quality**, and **Scene Consistency**."
    )

    merged_rubric = RESULTS_DIR / "painter_rubric_merged.csv"
    if merged_rubric.exists():
        df_rubric = pd.read_csv(merged_rubric)

        st.markdown("#### Overall Mean Scores across Raters (Usman Khalid & Ali Aamir Khan)")
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Water Realism", f"{df_rubric['water_realism_mean'].mean():.2f} / 5.0")
        r2.metric("Reflections Quality", f"{df_rubric['reflections_mean'].mean():.2f} / 5.0")
        r3.metric("Boundary Quality", f"{df_rubric['mask_boundary_quality_mean'].mean():.2f} / 5.0")
        r4.metric("Scene Consistency", f"{df_rubric['scene_consistency_mean'].mean():.2f} / 5.0")

        st.markdown("#### Inter-Rater Agreement (Mean Absolute Difference — lower is better)")
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Realism MAD", f"{df_rubric['water_realism_abs_diff'].mean():.2f}")
        a2.metric("Reflections MAD", f"{df_rubric['reflections_abs_diff'].mean():.2f}")
        a3.metric("Boundary MAD", f"{df_rubric['mask_boundary_quality_abs_diff'].mean():.2f}")
        a4.metric("Consistency MAD", f"{df_rubric['scene_consistency_abs_diff'].mean():.2f}")

        st.markdown("#### Complete Rubric Review Table")
        st.dataframe(df_rubric, use_container_width=True)
    else:
        st.info("Rubric files not merged yet. Run `python src/rubric.py --merge ...`.")


# ===========================================================================
# TAB 5: Ground-Truth Annotator
# ===========================================================================
with tab5:
    st.subheader("Ground-Truth Road Mask Annotation Tool")
    st.markdown(
        "Inspect ground-truth reference masks exported in `data/eval/masks/` "
        "or create/modify polygon masks according to `docs/ANNOTATION_GUIDE.md`."
    )

    eval_pairs = sorted(EVAL_IMAGES.glob("*.*"))
    if eval_pairs:
        st.markdown(f"**Currently available evaluation images ({len(eval_pairs)}):**")
        chosen = st.selectbox("Select evaluation image to inspect:", [p.stem for p in eval_pairs])
        if chosen:
            chosen_img = next(EVAL_IMAGES.glob(f"{chosen}.*"))
            chosen_mask = EVAL_MASKS / f"{chosen}.png"

            col_ann1, col_ann2 = st.columns(2)
            with col_ann1:
                st.caption("Street Image (data/eval/images/)")
                st.image(str(chosen_img), use_container_width=True)
            with col_ann2:
                if chosen_mask.exists():
                    st.caption("Reference Ground-Truth Mask (data/eval/masks/)")
                    st.image(str(chosen_mask), use_container_width=True)
                else:
                    st.warning("No corresponding mask in data/eval/masks/.")
    else:
        st.info("No images in data/eval/images/. Run `python src/annotate.py --export-all` to export.")


# ===========================================================================
# TAB 6: Project Overview & Academic Ethics
# ===========================================================================
with tab6:
    st.subheader("About ClimateGAN Reproduction & Scientific Ethics")
    st.markdown(
        """
        ### FAST-NUCES Karachi · Generative AI Project (Fall 2026)
        **Course Project Members:**
        - **Usman Khalid** (23K-0516)
        - **Ali Aamir Khan** (23K-0844)

        ### Academic Reference
        - **Paper:** Victor Schmidt, Alexandra Luccioni, S. Éric Kahou, M. A. Rostamzadeh, Antoine Dura, 
          Christopher Pal, Yoshua Bengio, *“ClimateGAN: Raising Climate Change Awareness by Generating Images of Floods”*, 
          International Conference on Learning Representations (**ICLR 2022**).
        - **Upstream Code:** `github.com/cc-ai/climategan` (GPL-3.0 License).

        ### Project Objectives & Reproduction Scope
        1. **Inference Only:** We reproduce inference with the authors' released pretrained Masker and Painter checkpoints. 
           We do **not** claim to reproduce full model training.
        2. **Educational Scenario Tool:** Visualisations generated by this system illustrate potential street-level scenarios 
           for climate communication and awareness. They are **not flood forecasts**, do not compute flood depth, 
           and must never be used for real-world flood warning or emergency planning.
        3. **Quantitative Evaluation:** The Masker was quantitatively evaluated on real street scenes using IoU, Precision, 
           and Recall against human-annotated ground-truth road masks.
        4. **Qualitative Rubric:** The Painter's visual coherence was independently reviewed across 20 scenes by two raters, 
           evaluating water realism, reflections, boundaries, and scene consistency.

        ### Critical Limitations & Domain Transfer Gaps
        - **Viewpoint Sensitivity:** The Masker's spatial depth prior assumes standard street-level camera height (~1.5 m). 
          High-angle or steep upward shots (e.g., `Habib_Bank`, clock towers) fail due to perspective distortion.
        - **South Asian Street Clutter:** Street vendors, blankets, irregular kerbs, and close motorcycle congestion 
          present domain transfer challenges compared to the Western suburban scenes in the training set.
        - **Hallucinated Details:** The Painter synthesises reflections and water coloration through GauGAN SPADE blocks; 
          these details are artistic simulations rather than physical hydrodynamic models.
        """
    )

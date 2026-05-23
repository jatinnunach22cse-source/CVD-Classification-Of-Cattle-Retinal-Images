from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from PIL import Image

from retina_pipeline import (
    BEST_BENCHMARK_MODEL_NAME,
    CLASS_NAMES,
    get_best_benchmark_config,
    get_device,
    load_checkpoint_model,
    predict_pil_image,
)


PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CHECKPOINT_PATH = OUTPUTS_DIR / "checkpoints" / "resnet50.pt"
FINAL_RESULTS_PATH = OUTPUTS_DIR / "final_results_summary.csv"
THRESHOLD_PATH = OUTPUTS_DIR / "final_threshold_decisions.csv"
FIGURE_DIR = OUTPUTS_DIR / "figures"


@st.cache_data
def load_results_table() -> pd.DataFrame:
    return pd.read_csv(FINAL_RESULTS_PATH)


@st.cache_data
def load_threshold() -> float:
    threshold_df = pd.read_csv(THRESHOLD_PATH)
    row = threshold_df[threshold_df["level"] == "image"].iloc[0]
    return float(row["threshold"])


@st.cache_resource
def load_inference_model() -> tuple[torch.nn.Module, torch.device]:
    device = get_device()
    model = load_checkpoint_model(
        model_name=BEST_BENCHMARK_MODEL_NAME,
        checkpoint_path=CHECKPOINT_PATH,
        device=device,
    )
    return model, device


def render_project_overview(results_df: pd.DataFrame) -> None:
    best_test_row = results_df[results_df["model"] == "ResNet50 (test)"].iloc[0]
    st.title("Cattle Retina CVD Classification")
    st.caption("Benchmark inference UI for the final ResNet50 model.")

    st.markdown(
        """
        This project classifies retinal images associated with CVD status versus Non-CVD status in cattle.
        The current app loads the best benchmark checkpoint from this repository and runs single-image inference.

        The model should be interpreted as a research benchmark and screening-support prototype.
        It is not a clinical diagnostic system.
        """
    )

    metric_cols = st.columns(4)
    metric_cols[0].metric("Test Accuracy", f"{best_test_row['image_accuracy']:.3f}")
    metric_cols[1].metric("Test F1", f"{best_test_row['image_f1']:.3f}")
    metric_cols[2].metric("Test AUROC", f"{best_test_row['image_roc_auc']:.3f}")
    metric_cols[3].metric("Test AUPRC", f"{best_test_row['image_auprc']:.3f}")

    with st.expander("Project Summary", expanded=True):
        st.markdown(
            """
            - Dataset: `animalbiometry/cvd-vs-noncvd-retinal-images-of-cattle`
            - Task: binary retinal image classification (`0 = Non-CVD`, `1 = CVD`)
            - Best benchmark model: `ResNet50`
            - Preprocessing: `CLAHE`
            - Augmentation: preset `C`
            - Final image-level decision threshold: validation-selected and locked before test evaluation
            """
        )


def render_reference_figures() -> None:
    st.subheader("Reference Evaluation Figures")
    figure_map = {
        "ROC Curve": FIGURE_DIR / "roc_curve.png",
        "PR Curve": FIGURE_DIR / "pr_curve.png",
        "Confusion Matrix": FIGURE_DIR / "confusion_matrix.png",
        "Grad-CAM Panel": FIGURE_DIR / "gradcam_panel.png",
    }
    for title, path in figure_map.items():
        if path.exists():
            st.markdown(f"**{title}**")
            st.image(str(path), use_container_width=True)


def main() -> None:
    st.set_page_config(page_title="Cattle Retina CVD Classifier", layout="wide")

    if not CHECKPOINT_PATH.exists():
        st.error(f"Missing checkpoint: {CHECKPOINT_PATH}")
        st.stop()

    results_df = load_results_table()
    threshold = load_threshold()
    render_project_overview(results_df)

    config = get_best_benchmark_config(PROJECT_ROOT)
    model, device = load_inference_model()

    st.subheader("Run Inference")
    uploaded_file = st.file_uploader("Upload a retinal image", type=["jpg", "jpeg", "png"])

    left_col, right_col = st.columns(2)
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        prediction = predict_pil_image(
            image=image,
            model=model,
            model_name=BEST_BENCHMARK_MODEL_NAME,
            config=config,
            device=device,
        )
        probability_cvd = float(prediction["probability_cvd"])
        predicted_label = int(probability_cvd >= threshold)

        with left_col:
            st.markdown("**Uploaded Image**")
            st.image(image, use_container_width=True)

        with right_col:
            st.markdown("**Preprocessed View (CLAHE)**")
            st.image(prediction["preprocessed_image"], use_container_width=True)

        st.markdown("**Inference Output**")
        out_cols = st.columns(4)
        out_cols[0].metric("Predicted Class", CLASS_NAMES[predicted_label])
        out_cols[1].metric("CVD Probability", f"{probability_cvd:.3f}")
        out_cols[2].metric("Non-CVD Probability", f"{1.0 - probability_cvd:.3f}")
        out_cols[3].metric("Decision Threshold", f"{threshold:.2f}")
        st.progress(min(max(probability_cvd, 0.0), 1.0))

    st.subheader("Saved Benchmark Results")
    st.dataframe(results_df, use_container_width=True)
    render_reference_figures()


if __name__ == "__main__":
    main()

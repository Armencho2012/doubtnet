"""Interactive Clinical Triage Workstation (Streamlit) for DoubtNet.

Launch with:
    streamlit run app/triage_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

BACKBONE_RUN_DIRS = {
    "resnet18": ROOT_DIR / "results/runs/resnet18_baseline",
    "resnet50": ROOT_DIR / "results/runs/resnet50_main",
    "efficientnet_b0": ROOT_DIR / "results/runs/efficientnet_b0",
}

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image

from src.data.prepare_figshare import CLASS_NAMES, generate_synthetic_dataset
from src.data.preprocess import letterbox_pad, slice_to_tensor
from src.explain.gradcam import GradCAMPlusPlus, compute_mask_alignment_metrics
from src.models.registry import build_model, enable_mc_dropout, get_gradcam_target_layer
from src.uncertainty.metrics import (
    clinical_triage_simulation,
    predictive_entropy,
    risk_coverage_curve,
    softmax_np,
    uncertainty_decomposition,
)

st.set_page_config(page_title="DoubtNet Clinical Triage", layout="wide")

st.title("DoubtNet — Uncertainty-Aware Brain Tumor MRI Triage")
st.warning(
    "**Research prototype only.** Not a clinical diagnostic tool and does not replace a radiologist. "
    "This classifier cannot detect healthy/no-tumor scans; its classes assume a tumor is already present."
)


@st.cache_resource
def load_demo_or_checkpoint_models(run_root_str: str, backbone: str) -> tuple[list[torch.nn.Module], float]:
    run_root = Path(run_root_str)
    ckpts = sorted(run_root.glob("seed_*/checkpoints/best.pt"))
    loaded: list[torch.nn.Module] = []
    for cp in ckpts:
        state = torch.load(cp, map_location="cpu", weights_only=False)
        m = build_model(backbone=backbone, num_classes=len(CLASS_NAMES), dropout_p=0.3, pretrained=False)
        m.load_state_dict(state["model_state_dict"])
        m.eval()
        loaded.append(m)

    if not loaded:
        expected = run_root / "seed_*/checkpoints/best.pt"
        raise FileNotFoundError(f"No trained checkpoint found. Expected weights matching: {expected}")

    summary_path = run_root / "tables" / "results_summary.json"
    temp = 1.0
    if summary_path.exists():
        rep = json.loads(summary_path.read_text(encoding="utf-8"))
        temps = rep.get("temperatures_val", [])
        if temps:
            temp = float(np.mean(temps))
    return loaded, temp


def load_test_predictions_if_available(run_root: Path) -> Dict[str, Any] | None:
    npz_files = sorted(run_root.glob("seed_*/test_predictions.npz"))
    if not npz_files:
        return None
    probs_list = [softmax_np(np.load(f, allow_pickle=False)["logits"]) for f in npz_files]
    labels = np.load(npz_files[0], allow_pickle=False)["labels"]
    decomp = uncertainty_decomposition(np.stack(probs_list, axis=0))
    return {
        "probs": decomp["mean_probs"],
        "uncertainty": decomp["predictive_entropy"],
        "labels": labels,
    }


with st.sidebar:
    st.header("Configuration")
    backbone_input = st.selectbox(
        "Backbone", options=["resnet18", "resnet50", "efficientnet_b0"], index=0
    )
    run_root = BACKBONE_RUN_DIRS[backbone_input]
    st.caption(f"Run directory: `{run_root.relative_to(ROOT_DIR)}`")
    mc_passes = st.slider("MC Dropout passes (if single model)", min_value=5, max_value=30, value=15)
    auto_thresh = st.slider(
        "AUTO-READ threshold (entropy)",
        min_value=0.05,
        max_value=0.80,
        value=0.51,
        step=0.01,
        help="Default 0.51 was selected on the validation set and is reported in the project document.",
    )
    esc_thresh = st.slider(
        "ESCALATE / ABSTAIN threshold (entropy)",
        min_value=auto_thresh,
        max_value=1.10,
        value=max(auto_thresh, 0.5732),
        step=0.0001,
        help="Default 0.5732 was selected on the validation set and is reported in the project document.",
    )

try:
    models_list, val_temp = load_demo_or_checkpoint_models(str(run_root), backbone_input)
except FileNotFoundError as exc:
    st.error(f"Trained weights for {backbone_input} are missing.")
    st.info(f"Download the trained run artifacts into `{run_root.relative_to(ROOT_DIR)}` and restart the app.")
    st.caption(str(exc))
    st.stop()

# Prepare sample list (either split.csv test rows or synthetic demo slices)
sample_sources = (
    (Path("data/subset_10mb/split.csv"), Path("data/subset_10mb")),
    (Path("data/split.csv"), Path("data/processed")),
)
data_root = Path("data/subset_10mb")
sample_rows: List[Dict[str, Any]] = []
using_synthetic_samples = False
sample_source = ""
for split_csv, candidate_root in sample_sources:
    if not split_csv.is_file() or not candidate_root.is_dir():
        continue
    df_split = pd.read_csv(split_csv)
    test_df = df_split[df_split["split"] == "test"]
    available_mask = test_df["image"].map(
        lambda image_rel: (candidate_root / str(image_rel)).is_file()
    )
    sample_rows = test_df[available_mask].head(20).to_dict(orient="records")
    if sample_rows:
        data_root = candidate_root
        sample_source = str(candidate_root)
        break

if not sample_rows:
    demo_dir = Path("results/smoke_test/demo_samples")
    if not (demo_dir / "metadata.csv").exists():
        generate_synthetic_dataset(
            out_dir=demo_dir,
            metadata_out=demo_dir / "metadata.csv",
            audit_out=demo_dir / "audit.json",
            patients_per_class=2,
            slices_per_patient=1,
            image_size=128,
            seed=42,
        )
    data_root = demo_dir
    sample_rows = pd.read_csv(demo_dir / "metadata.csv").to_dict(orient="records")
    using_synthetic_samples = True

if using_synthetic_samples:
    st.info(
        "No prepared Figshare sample images were found on this machine. "
        "The sample picker is using synthetic MRI-like demo images; uploaded images still work."
    )
else:
    st.caption(f"Preloaded samples: real Figshare MRI slices from `{sample_source}`.")

col_left, col_right = st.columns([1.1, 1.0])

with col_left:
    st.subheader("1. Select MRI Slice or Upload")
    uploaded = st.file_uploader("Upload MRI slice (PNG/JPG/WEBP)", type=["png", "jpg", "jpeg", "webp"])
    img_np: np.ndarray
    mask_np: np.ndarray | None = None
    true_label_str = "Unknown"

    if uploaded is not None:
        with Image.open(uploaded) as im:
            img_np = np.asarray(im.convert("L"), dtype=np.float32)
    else:
        labels_list = [f"{i}: {r['label']} ({r['pid']})" for i, r in enumerate(sample_rows)]
        choice_idx = st.selectbox("Preloaded sample", options=range(len(labels_list)), format_func=lambda i: labels_list[i])
        rec = sample_rows[choice_idx]
        true_label_str = str(rec["label"])
        with Image.open(data_root / str(rec["image"])) as im:
            img_np = np.asarray(im.convert("L"), dtype=np.float32)
        if rec.get("mask_path") and (data_root / str(rec["mask_path"])).exists():
            with Image.open(data_root / str(rec["mask_path"])) as mm:
                mask_np = letterbox_pad((np.asarray(mm.convert("L")) > 0).astype(np.uint8), target_size=224, is_mask=True)

    inp_tensor = slice_to_tensor(img_np, target_size=224).unsqueeze(0)

    # Inference (Deep Ensemble if multiple seeds, else MC Dropout)
    member_probs: list[np.ndarray] = []
    if len(models_list) > 1:
        with torch.no_grad():
            for m in models_list:
                logits = m(inp_tensor) / val_temp
                member_probs.append(F.softmax(logits, dim=1).numpy()[0])
    else:
        m = models_list[0]
        enable_mc_dropout(m)
        with torch.no_grad():
            for _ in range(mc_passes):
                logits = m(inp_tensor) / val_temp
                member_probs.append(F.softmax(logits, dim=1).numpy()[0])
        m.eval()

    decomp = uncertainty_decomposition(np.asarray(member_probs)[:, None, :])
    mean_p = decomp["mean_probs"][0]
    total_u = float(decomp["predictive_entropy"][0])
    aleatoric_u = float(decomp["expected_entropy"][0])
    epistemic_u = float(decomp["mutual_information"][0])
    pred_id = int(np.argmax(mean_p))
    pred_name = CLASS_NAMES[pred_id]

    # Grad-CAM++ explanation
    cam_engine = GradCAMPlusPlus(models_list[0], get_gradcam_target_layer(models_list[0], backbone_input))
    cam_map, _, _ = cam_engine(inp_tensor, target_class=pred_id)
    cam_engine.remove_hooks()

    show_cam = st.checkbox("Overlay Grad-CAM++ heatmap", value=True)
    show_mask = st.checkbox("Overlay Ground-Truth Tumor Mask (if available)", value=mask_np is not None)

    disp_slice = letterbox_pad(img_np, target_size=224)
    lo, hi = float(disp_slice.min()), float(disp_slice.max())
    if hi - lo > 1e-6:
        disp_slice = (disp_slice - lo) / (hi - lo)

    fig_img, ax_img = plt.subplots(figsize=(5, 5))
    ax_img.imshow(disp_slice, cmap="gray")
    if show_cam:
        ax_img.imshow(cam_map, cmap="viridis", alpha=0.5)
    if show_mask and mask_np is not None:
        ax_img.contour(mask_np, levels=[0.5], colors=["#00FF88"], linewidths=1.5)
    ax_img.set_axis_off()
    st.pyplot(fig_img)
    plt.close(fig_img)

    if mask_np is not None:
        align = compute_mask_alignment_metrics(cam_map, mask_np)
        st.caption(
            f"True label: **{true_label_str}** | Energy inside mask: "
            f"**{align['energy_inside_mask']:.2f}** | Pointing-Game Hit: **{int(align['pointing_game_hit'])}** | "
            f"CAM-vs-Mask IoU: **{align['cam_mask_iou']:.2f}**"
        )

with col_right:
    st.subheader("2. Clinical Triage Decision")
    if total_u <= auto_thresh:
        st.success(f"### AUTO-READ — Predicted: {pred_name.upper()} ({mean_p[pred_id]*100:.1f}%)")
    elif total_u <= esc_thresh:
        st.warning(f"### STANDARD REVIEW — Predicted: {pred_name.upper()} ({mean_p[pred_id]*100:.1f}%)")
    else:
        st.error(f"### ESCALATE / ABSTAIN — High Doubt ({pred_name.upper()} {mean_p[pred_id]*100:.1f}%)")

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Uncertainty", f"{total_u:.3f}")
    m2.metric("Aleatoric (Noise)", f"{aleatoric_u:.3f}")
    m3.metric("Epistemic (Model Doubt)", f"{epistemic_u:.3f}")

    st.write("**Calibrated Class Probabilities**")
    prob_df = pd.DataFrame({"Class": CLASS_NAMES, "Probability": mean_p}).set_index("Class")
    st.bar_chart(prob_df)
    st.dataframe(
        pd.DataFrame(
            {"Class": CLASS_NAMES, "Probability (%)": mean_p * 100.0}
        ).set_index("Class").style.format({"Probability (%)": "{:.1f}%"}),
        use_container_width=True,
    )

    st.subheader("3. Live Risk–Coverage Trade-off")
    test_pred_data = load_test_predictions_if_available(run_root)
    if test_pred_data is not None:
        rc = risk_coverage_curve(
            test_pred_data["probs"], test_pred_data["labels"], uncertainty=test_pred_data["uncertainty"]
        )
        triage = clinical_triage_simulation(
            test_pred_data["probs"],
            test_pred_data["labels"],
            test_pred_data["uncertainty"],
            auto_thresh,
            esc_thresh,
        )
        kept = test_pred_data["uncertainty"] <= esc_thresh
        cov_pct = float(kept.mean() * 100.0)
        err_pct = (
            float((np.argmax(test_pred_data["probs"][kept], axis=1) != test_pred_data["labels"][kept]).mean() * 100.0)
            if kept.any()
            else 0.0
        )
        st.write(f"At abstention threshold **{esc_thresh:.2f}**: **Coverage = {cov_pct:.1f}%**, **Error Rate = {err_pct:.2f}%** (AURC = {rc['aurc']:.4f})")
        fig_rc, ax_rc = plt.subplots(figsize=(5.5, 3.3))
        ax_rc.plot(rc["coverages"] * 100.0, rc["risks"] * 100.0, color="#0072B2", linewidth=2)
        ax_rc.scatter([cov_pct], [err_pct], color="#D55E00", s=70, zorder=5, label="Current threshold")
        ax_rc.set_xlabel("Coverage (%)")
        ax_rc.set_ylabel("Error Rate (%)")
        ax_rc.legend(frameon=False)
        ax_rc.grid(alpha=0.25)
        st.pyplot(fig_rc)
        plt.close(fig_rc)
    else:
        st.caption("Run evaluation on Colab/Kaggle and place test_predictions.npz into the run directory to plot live Risk–Coverage.")

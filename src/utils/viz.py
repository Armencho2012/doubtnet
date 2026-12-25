"""Publication-grade 300-DPI figures for DoubtNet (colorblind-safe Okabe-Ito palette)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

from src.uncertainty.metrics import expected_calibration_error, risk_coverage_curve

# Colorblind-safe Okabe-Ito palette
OKABE_ITO = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "yellow": "#E69F00",
    "sky": "#56B4E9",
    "black": "#111111",
    "gray": "#888888",
}


def _apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )


def plot_reliability_diagram(
    methods_probs: Dict[str, np.ndarray],
    labels: np.ndarray,
    out_path: Path,
    n_bins: int = 10,
) -> Path:
    """Plot calibration reliability curves comparing methods (with ECE annotations)."""
    _apply_pub_style()
    fig, ax = plt.subplots(figsize=(6.0, 5.2))
    ax.plot([0, 1], [0, 1], linestyle="--", color=OKABE_ITO["gray"], label="Perfect calibration")

    colors = [
        OKABE_ITO["orange"],
        OKABE_ITO["blue"],
        OKABE_ITO["green"],
        OKABE_ITO["purple"],
        OKABE_ITO["yellow"],
    ]
    for idx, (name, probs) in enumerate(methods_probs.items()):
        ece, stats = expected_calibration_error(probs, labels, n_bins=n_bins, adaptive=False)
        non_empty = stats["bin_counts"] > 0
        ax.plot(
            stats["bin_confs"][non_empty],
            stats["bin_accs"][non_empty],
            marker="o",
            linewidth=2,
            color=colors[idx % len(colors)],
            label=f"{name} (ECE={ece:.3f})",
        )

    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title("Confidence Calibration (Reliability Diagram)")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.02)
    ax.legend(frameon=False, loc="lower right")
    ax.grid(alpha=0.25)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_risk_coverage_curve(
    methods_data: Dict[str, Dict[str, np.ndarray]],
    labels: np.ndarray,
    out_path: Path,
) -> Path:
    """Plot Risk vs. Coverage curves across uncertainty methods with AURC scores."""
    _apply_pub_style()
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    colors = [
        OKABE_ITO["orange"],
        OKABE_ITO["blue"],
        OKABE_ITO["green"],
        OKABE_ITO["purple"],
    ]
    for idx, (name, payload) in enumerate(methods_data.items()):
        rc = risk_coverage_curve(
            payload["probs"], labels, uncertainty=payload.get("uncertainty")
        )
        ax.plot(
            rc["coverages"] * 100.0,
            rc["risks"] * 100.0,
            linewidth=2,
            color=colors[idx % len(colors)],
            label=f"{name} (AURC={rc['aurc']:.4f})",
        )

    ax.axvline(80.0, color=OKABE_ITO["gray"], linestyle=":", label="80% coverage operating point")
    ax.set_xlabel("Case Coverage (%)")
    ax.set_ylabel("Selective Risk / Error Rate (%)")
    ax.set_title("Risk–Coverage Curve for Automated Triage")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.25)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_uncertainty_separation_kde(
    probs: np.ndarray,
    labels: np.ndarray,
    uncertainty: np.ndarray,
    error_auroc: float,
    out_path: Path,
) -> Path:
    """Plot uncertainty distribution comparing Correct vs. Incorrect predictions."""
    _apply_pub_style()
    preds = np.argmax(probs, axis=1)
    is_err = preds != np.asarray(labels, dtype=np.int64)
    u_corr = uncertainty[~is_err]
    u_err = uncertainty[is_err]

    fig, ax = plt.subplots(figsize=(6.2, 4.5))
    lo = float(np.min(uncertainty))
    hi = float(np.max(uncertainty))
    grid = np.linspace(lo, hi + 1e-6, 200)

    for grp, color, lbl in (
        (u_corr, OKABE_ITO["green"], f"Correct (n={len(u_corr)})"),
        (u_err, OKABE_ITO["orange"], f"Errors (n={len(u_err)})"),
    ):
        if len(grp) >= 3 and np.std(grp) > 1e-6:
            kde = gaussian_kde(grp)
            y_vals = kde(grid)
            ax.plot(grid, y_vals, color=color, linewidth=2, label=lbl)
            ax.fill_between(grid, y_vals, color=color, alpha=0.2)
        elif len(grp) > 0:
            ax.hist(grp, bins=max(3, min(10, len(grp))), density=True, color=color, alpha=0.4, label=lbl)

    auc_txt = "nan" if np.isnan(error_auroc) else f"{error_auroc:.3f}"
    ax.set_xlabel("Predictive Uncertainty (Entropy)")
    ax.set_ylabel("Density")
    ax.set_title(f"Uncertainty Separation: Correct vs. Errors (AUROC={auc_txt})")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_gradcam_vs_mask_grid(
    samples: Sequence[Dict[str, Any]],
    out_path: Path,
) -> Path:
    """Plot grid of MRI slice | True Tumor Mask | Grad-CAM++ Overlay with Pointing-Game score."""
    _apply_pub_style()
    n = len(samples)
    if n == 0:
        raise ValueError("samples list cannot be empty.")

    fig, axes = plt.subplots(n, 3, figsize=(9.5, 3.0 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = ("MRI Slice", "Ground-Truth Tumor Mask", "Grad-CAM++ Attribution")
    for r, item in enumerate(samples):
        img = np.asarray(item["image"], dtype=np.float32)
        mask = np.asarray(item["mask"], dtype=np.float32)
        cam = np.asarray(item["cam"], dtype=np.float32)
        title_meta = (
            f"True: {item['true_label']} | Pred: {item['pred_label']}\n"
            f"E_mask={item['energy_inside_mask']:.2f} | Hit={int(item['pointing_game_hit'])} | IoU={item['iou']:.2f}"
        )

        axes[r, 0].imshow(img, cmap="gray")
        axes[r, 0].set_ylabel(title_meta, fontsize=8.5)
        axes[r, 1].imshow(img, cmap="gray")
        axes[r, 1].imshow(mask, cmap="Greens", alpha=0.45 * (mask > 0))
        axes[r, 2].imshow(img, cmap="gray")
        axes[r, 2].imshow(cam, cmap="viridis", alpha=0.55)

        for c in range(3):
            if r == 0:
                axes[r, c].set_title(col_titles[c], fontsize=10.5)
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_confusion_and_triage_matrix(
    cm: np.ndarray,
    class_names: Sequence[str],
    triage_summary: Dict[str, Any],
    out_path: Path,
) -> Path:
    """Plot normalized confusion matrix alongside 3-tier clinical triage breakdown."""
    _apply_pub_style()
    cm_arr = np.asarray(cm, dtype=np.float64)
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm_arr, row_sums, out=np.zeros_like(cm_arr), where=row_sums > 0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3))

    im = ax1.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax1.set_xticks(range(len(class_names)))
    ax1.set_yticks(range(len(class_names)))
    ax1.set_xticklabels(class_names, rotation=20)
    ax1.set_yticklabels(class_names)
    ax1.set_xlabel("Predicted Class")
    ax1.set_ylabel("True Class")
    ax1.set_title("Normalized Confusion Matrix")
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            val = cm_norm[i, j]
            cnt = int(cm_arr[i, j])
            ax1.text(
                j,
                i,
                f"{val:.2f}\n({cnt})",
                ha="center",
                va="center",
                color="white" if val > 0.55 else "black",
                fontsize=8.5,
            )
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    tier_names = ("AUTO-READ", "STANDARD REVIEW", "ESCALATE / ABSTAIN")
    tier_colors = [OKABE_ITO["green"], OKABE_ITO["yellow"], OKABE_ITO["orange"]]
    fractions = [triage_summary["tiers"][t]["fraction"] * 100.0 for t in tier_names]
    accs = [triage_summary["tiers"][t]["accuracy"] for t in tier_names]

    bars = ax2.bar(tier_names, fractions, color=tier_colors, edgecolor="#222222", linewidth=0.6)
    ax2.set_ylabel("Share of Cases (%)")
    ax2.set_ylim(0, 105)
    ax2.set_title("Clinical Triage Routing Breakdown")
    ax2.tick_params(axis="x", rotation=12)
    for bar, acc_val in zip(bars, accs):
        acc_str = "n/a" if np.isnan(acc_val) else f"Acc {acc_val*100:.1f}%"
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2.0,
            f"{bar.get_height():.1f}%\n({acc_str})",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path

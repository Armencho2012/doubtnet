"""Tests for uncertainty metrics, Temperature Scaling, Grad-CAM++, and 300-DPI figures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.explain.gradcam import (
    GradCAMPlusPlus,
    compute_mask_alignment_metrics,
    mask_deletion_confidence_drop,
)
from src.models.registry import build_model, get_gradcam_target_layer
from src.uncertainty.calibrate import compare_uncertainty_methods, fit_temperature
from src.uncertainty.metrics import (
    compute_all_metrics,
    expected_calibration_error,
    nll_score,
    risk_coverage_curve,
    softmax_np,
    uncertainty_decomposition,
)
from src.utils.viz import (
    plot_confusion_and_triage_matrix,
    plot_gradcam_vs_mask_grid,
    plot_reliability_diagram,
    plot_risk_coverage_curve,
    plot_uncertainty_separation_kde,
)


def test_uncertainty_decomposition_and_metrics() -> None:
    rng = np.random.default_rng(42)
    # 5 ensemble members, 30 samples, 3 classes
    member_logits = rng.normal(0, 2.0, size=(5, 30, 3))
    member_probs = softmax_np(member_logits)
    decomp = uncertainty_decomposition(member_probs)

    assert decomp["mean_probs"].shape == (30, 3)
    assert np.all(decomp["predictive_entropy"] >= 0.0)
    assert np.all(decomp["expected_entropy"] >= 0.0)
    assert np.all(decomp["mutual_information"] >= 0.0)
    assert np.allclose(
        decomp["predictive_entropy"],
        decomp["expected_entropy"] + decomp["mutual_information"],
        atol=1e-6,
    )

    labels = rng.integers(0, 3, size=30)
    metrics = compute_all_metrics(
        decomp["mean_probs"],
        labels,
        class_names=("glioma", "meningioma", "pituitary"),
        uncertainty=decomp["predictive_entropy"],
    )
    assert 0.0 <= metrics["ece_equal"] <= 1.0
    assert 0.0 <= metrics["ece_adaptive"] <= 1.0
    assert metrics["aurc"] >= 0.0
    assert metrics["e_aurc"] >= 0.0

    rc = risk_coverage_curve(decomp["mean_probs"], labels, uncertainty=decomp["predictive_entropy"])
    assert rc["coverages"][-1] == 1.0


def test_temperature_scaling_reduces_val_nll_and_compares_seeds(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    # Overconfident logits (multiplied by 6.0)
    true_y = rng.integers(0, 3, size=60)
    val_logits = rng.normal(0, 1.0, size=(60, 3))
    val_logits[np.arange(60), true_y] += 1.5
    val_logits *= 6.0

    raw_nll = nll_score(softmax_np(val_logits, temperature=1.0), true_y)
    t_opt = fit_temperature(val_logits, true_y)
    cal_nll = nll_score(softmax_np(val_logits, temperature=t_opt), true_y)
    assert t_opt > 1.0
    assert cal_nll <= raw_nll + 1e-6

    # Build two synthetic seed run folders
    seed_dirs = []
    for seed in (42, 123):
        rdir = tmp_path / f"seed_{seed}"
        rdir.mkdir(parents=True)
        for sp in ("val", "test"):
            sp_y = rng.integers(0, 3, size=24) if sp == "val" else np.arange(24) % 3
            sp_logits = rng.normal(0, 1.0, size=(24, 3))
            sp_logits[np.arange(24), sp_y] += 1.8
            mc_logits = sp_logits[None, :, :] + rng.normal(0, 0.3, size=(4, 24, 3))
            np.savez_compressed(
                rdir / f"{sp}_predictions.npz",
                logits=sp_logits,
                mc_logits=mc_logits,
                labels=sp_y,
                pids=np.array([f"P{i}" for i in range(24)]),
                images=np.array([f"img_{i}.png" for i in range(24)]),
            )
        seed_dirs.append(rdir)

    report = compare_uncertainty_methods(
        seed_dirs,
        class_names=("glioma", "meningioma", "pituitary"),
        out_summary_json=tmp_path / "results_summary.json",
        out_table_md=tmp_path / "results_table.md",
    )
    assert report["num_seeds"] == 2
    assert (tmp_path / "results_summary.json").exists()
    assert (tmp_path / "results_table.md").exists()


def test_gradcam_plusplus_pointing_game_and_plots(tmp_path: Path) -> None:
    model = build_model("resnet18", num_classes=3, dropout_p=0.3, pretrained=False)
    target_layer = get_gradcam_target_layer(model, "resnet18")
    cam_engine = GradCAMPlusPlus(model, target_layer)

    x = torch.randn(1, 3, 64, 64)
    cam, pred_cls, conf = cam_engine(x)
    cam_engine.remove_hooks()

    assert cam.shape == (64, 64)
    assert 0.0 <= float(cam.min()) <= float(cam.max()) <= 1.0
    assert pred_cls in (0, 1, 2)
    assert 0.0 <= conf <= 1.0

    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[16:48, 16:48] = 1
    align = compute_mask_alignment_metrics(cam, mask)
    assert 0.0 <= align["energy_inside_mask"] <= 1.0
    assert align["pointing_game_hit"] in (0.0, 1.0)
    assert 0.0 <= align["mask_area_fraction"] <= 1.0
    assert 0.0 <= align["cam_mask_iou"] <= 1.0

    del_res = mask_deletion_confidence_drop(model, x, mask, target_class=pred_cls)
    assert "confidence_drop" in del_res

    # Verify all 5 publication plots render cleanly without errors
    rng = np.random.default_rng(11)
    probs1 = softmax_np(rng.normal(0, 1.5, size=(40, 3)))
    probs2 = softmax_np(rng.normal(0, 0.9, size=(40, 3)))
    y = rng.integers(0, 3, size=40)
    u = 1.0 - np.max(probs2, axis=1)

    p1 = plot_reliability_diagram({"Softmax": probs1, "Calibrated": probs2}, y, tmp_path / "rel.png")
    p2 = plot_risk_coverage_curve(
        {"Softmax": {"probs": probs1}, "Calibrated": {"probs": probs2, "uncertainty": u}},
        y,
        tmp_path / "rc.png",
    )
    p3 = plot_uncertainty_separation_kde(probs2, y, u, 0.72, tmp_path / "kde.png")
    p4 = plot_gradcam_vs_mask_grid(
        [
            {
                "image": rng.uniform(0, 1, size=(64, 64)),
                "mask": mask,
                "cam": cam,
                "true_label": "glioma",
                "pred_label": "glioma",
                "energy_inside_mask": align["energy_inside_mask"],
                "pointing_game_hit": align["pointing_game_hit"],
                "iou": align["cam_mask_iou"],
            }
        ],
        tmp_path / "gradcam_grid.png",
    )
    m = compute_all_metrics(probs2, y, ("glioma", "meningioma", "pituitary"), uncertainty=u)
    p5 = plot_confusion_and_triage_matrix(
        np.array(m["confusion_matrix"]),
        ("glioma", "meningioma", "pituitary"),
        m["triage"],
        tmp_path / "cm_triage.png",
    )
    for fig_path in (p1, p2, p3, p4, p5):
        assert fig_path.exists() and fig_path.stat().st_size > 1000

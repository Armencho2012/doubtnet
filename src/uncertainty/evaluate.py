"""Full multi-seed evaluation, Grad-CAM++ mask audit, failure gallery, and 300-DPI figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
import yaml

from src.data.dataset import BrainTumorDataset
from src.data.prepare_figshare import CLASS_NAMES
from src.explain.gradcam import (
    GradCAMPlusPlus,
    compute_mask_alignment_metrics,
    mask_deletion_confidence_drop,
)
from src.models.registry import build_model, get_gradcam_target_layer
from src.uncertainty.calibrate import compare_uncertainty_methods
from src.uncertainty.metrics import (
    compute_all_metrics,
    predictive_entropy,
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


def _select_gallery_indices(
    probs: np.ndarray,
    labels: np.ndarray,
    uncertainty: np.ndarray,
    max_samples: int = 6,
) -> List[int]:
    """Select representative samples: 1 per class + highest-confidence errors + most uncertain."""
    preds = np.argmax(probs, axis=1)
    confs = np.max(probs, axis=1)
    chosen: list[int] = []

    # 1. One sample per true class (preferring lowest uncertainty correct if available)
    for cls_id in sorted(set(int(x) for x in labels)):
        cls_indices = np.where(labels == cls_id)[0]
        if len(cls_indices) > 0:
            best_i = int(cls_indices[np.argmin(uncertainty[cls_indices])])
            if best_i not in chosen:
                chosen.append(best_i)

    # 2. Top overconfident errors
    err_indices = np.where(preds != labels)[0]
    if len(err_indices) > 0:
        err_sorted = err_indices[np.argsort(-confs[err_indices])]
        for idx in err_sorted[:2]:
            if int(idx) not in chosen:
                chosen.append(int(idx))

    # 3. Highest uncertainty cases
    unc_sorted = np.argsort(-uncertainty)
    for idx in unc_sorted:
        if len(chosen) >= max_samples:
            break
        if int(idx) not in chosen:
            chosen.append(int(idx))

    return chosen[:max_samples]


def evaluate_run_directory(
    run_root: Path,
    split_csv: Path,
    data_root: Path,
    cfg: Dict[str, Any],
    out_figures_dir: Path | None = None,
    out_tables_dir: Path | None = None,
    smoke_test: bool = False,
) -> Dict[str, Any]:
    """Evaluate all seed_* runs under run_root, run Grad-CAM++ forensics, and render 5 plots."""
    seed_dirs = sorted(
        [p for p in run_root.glob("seed_*") if p.is_dir() and (p / "test_predictions.npz").exists()]
    )
    if not seed_dirs:
        raise FileNotFoundError(f"No completed seed_* directories found under {run_root}")

    class_names: Sequence[str] = cfg["model"].get("class_names", CLASS_NAMES)
    unc_cfg = cfg.get("uncertainty", {})
    auto_t = float(unc_cfg.get("triage_auto_threshold", 0.25))
    esc_t = float(unc_cfg.get("triage_escalate_threshold", 0.65))

    figures_dir = out_figures_dir or (run_root / "figures")
    tables_dir = out_tables_dir or (run_root / "tables")
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    summary_json = tables_dir / "results_summary.json"
    table_md = tables_dir / "results_table.md"
    report = compare_uncertainty_methods(
        seed_run_dirs=seed_dirs,
        class_names=class_names,
        auto_threshold=auto_t,
        escalate_threshold=esc_t,
        out_summary_json=summary_json,
        out_table_md=table_md,
    )

    # Reconstruct array outputs for plotting across methods
    temps = report["temperatures_val"]
    raw_probs_list, ts_probs_list, mc_probs_list = [], [], []
    test_labels_ref: np.ndarray | None = None
    for idx, sdir in enumerate(seed_dirs):
        tz = np.load(sdir / "test_predictions.npz", allow_pickle=False)
        if test_labels_ref is None:
            test_labels_ref = tz["labels"]
        raw_probs_list.append(softmax_np(tz["logits"], temperature=1.0))
        ts_probs_list.append(softmax_np(tz["logits"], temperature=float(temps[idx])))
        mc_probs_list.append(np.mean(softmax_np(tz["mc_logits"], temperature=1.0), axis=0))

    assert test_labels_ref is not None
    ens_decomp = uncertainty_decomposition(np.stack(ts_probs_list, axis=0))
    ens_probs = ens_decomp["mean_probs"]
    ens_unc = ens_decomp["predictive_entropy"]
    ens_metrics = report["methods"]["deep_ensemble_ts"]["metrics"]

    # Render plots 1, 2, 3, 5
    plot_reliability_diagram(
        {
            "Single Softmax": raw_probs_list[0],
            "Temp. Scaling": ts_probs_list[0],
            "MC Dropout": mc_probs_list[0],
            "Deep Ensemble + TS": ens_probs,
        },
        test_labels_ref,
        figures_dir / "reliability_diagram.png",
    )
    plot_risk_coverage_curve(
        {
            "Single Softmax": {
                "probs": raw_probs_list[0],
                "uncertainty": predictive_entropy(raw_probs_list[0]),
            },
            "MC Dropout": {
                "probs": mc_probs_list[0],
                "uncertainty": predictive_entropy(mc_probs_list[0]),
            },
            "Deep Ensemble + TS": {
                "probs": ens_probs,
                "uncertainty": ens_unc,
            },
        },
        test_labels_ref,
        figures_dir / "risk_coverage_curve.png",
    )
    plot_uncertainty_separation_kde(
        ens_probs,
        test_labels_ref,
        ens_unc,
        float(ens_metrics["error_detection_auroc"]),
        figures_dir / "uncertainty_separation_kde.png",
    )
    plot_confusion_and_triage_matrix(
        np.array(ens_metrics["confusion_matrix"]),
        class_names,
        ens_metrics["triage"],
        figures_dir / "confusion_and_triage_matrix.png",
    )

    # Grad-CAM++ & mask alignment on first seed checkpoint
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = cfg["model"]["backbone"]
    model = build_model(
        backbone=backbone,
        num_classes=len(class_names),
        dropout_p=float(cfg["model"].get("dropout_p", 0.3)),
        pretrained=False,
    ).to(device)
    best_ckpt = seed_dirs[0] / "checkpoints" / "best.pt"
    if best_ckpt.exists():
        state = torch.load(best_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])

    image_size = 64 if smoke_test else int(cfg["data"]["image_size"])
    test_ds = BrainTumorDataset(
        split_csv=split_csv,
        data_root=data_root,
        split="test",
        image_size=image_size,
        clip_percentiles=tuple(cfg["data"]["clip_percentiles"]),
        augment=False,
        foreground_only=bool(cfg["data"].get("foreground_only", False)),
    )

    cam_engine = GradCAMPlusPlus(model, get_gradcam_target_layer(model, backbone))
    gallery_idxs = set(_select_gallery_indices(ens_probs, test_labels_ref, ens_unc, max_samples=6))
    gallery_samples: list[dict[str, Any]] = []
    e_mask_scores, hit_scores, area_fracs, iou_scores, del_drops = [], [], [], [], []

    try:
        for i in range(len(test_ds)):
            img_t, lbl_id, meta = test_ds[i]
            inp = img_t.unsqueeze(0).to(device)
            cam, pred_cls, _ = cam_engine(inp)
            mask_np = meta["mask"][0].numpy()
            align = compute_mask_alignment_metrics(cam, mask_np)
            if meta["has_mask"]:
                e_mask_scores.append(align["energy_inside_mask"])
                hit_scores.append(align["pointing_game_hit"])
                area_fracs.append(align["mask_area_fraction"])
                iou_scores.append(align["cam_mask_iou"])

            if i in gallery_idxs:
                del_info = mask_deletion_confidence_drop(model, inp, mask_np, target_class=pred_cls)
                if meta["has_mask"]:
                    del_drops.append(del_info["confidence_drop"])

                disp_img = img_t[0].numpy()
                lo, hi = float(disp_img.min()), float(disp_img.max())
                if hi - lo > 1e-6:
                    disp_img = (disp_img - lo) / (hi - lo)

                gallery_samples.append(
                    {
                        "image": disp_img,
                        "mask": mask_np,
                        "cam": cam,
                        "true_label": class_names[lbl_id],
                        "pred_label": class_names[pred_cls],
                        "energy_inside_mask": align["energy_inside_mask"],
                        "pointing_game_hit": align["pointing_game_hit"],
                        "iou": align["cam_mask_iou"],
                        "confidence_drop": del_info["confidence_drop"],
                    }
                )
    finally:
        cam_engine.remove_hooks()

    plot_gradcam_vs_mask_grid(gallery_samples, figures_dir / "gradcam_vs_mask_grid.png")

    explain_summary = {
        "num_eval_slices": len(e_mask_scores),
        "num_gallery_samples": len(gallery_samples),
        "energy_inside_mask_mean": float(np.mean(e_mask_scores)) if e_mask_scores else float("nan"),
        "energy_inside_mask_std": float(np.std(e_mask_scores)) if e_mask_scores else float("nan"),
        "pointing_game_hit_rate": float(np.mean(hit_scores)) if hit_scores else float("nan"),
        "mask_area_fraction_mean": float(np.mean(area_fracs)) if area_fracs else float("nan"),
        "cam_mask_iou_mean": float(np.mean(iou_scores)) if iou_scores else float("nan"),
        "mask_deletion_drop_mean": float(np.mean(del_drops)) if del_drops else float("nan"),
    }
    (tables_dir / "explainability_summary.json").write_text(
        json.dumps(explain_summary, indent=2), encoding="utf-8"
    )
    report["explainability"] = explain_summary
    summary_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate DoubtNet runs and generate 300-DPI plots.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, default=None)
    parser.add_argument("--split-csv", type=Path, default=Path("data/split.csv"))
    parser.add_argument("--data-root", type=Path, default=Path("data/processed"))
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    run_root = args.run_root or Path(cfg["paths"]["results_dir"])
    report = evaluate_run_directory(
        run_root=run_root,
        split_csv=args.split_csv,
        data_root=args.data_root,
        cfg=cfg,
        smoke_test=args.smoke_test,
    )
    ens = report["methods"]["deep_ensemble_ts"]["metrics"]
    print(
        f"Evaluated {report['num_seeds']} seeds | Deep Ensemble+TS Acc={ens['accuracy']:.4f}, "
        f"Macro-F1={ens['macro_f1']:.4f}, ECE={ens['ece_equal']:.4f}, AURC={ens['aurc']:.4f}"
    )


if __name__ == "__main__":
    main()

"""Temperature Scaling (fit on val only) and multi-seed Deep Ensemble comparison."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
from scipy.optimize import minimize

from src.uncertainty.metrics import (
    compute_all_metrics,
    nll_score,
    predictive_entropy,
    softmax_np,
    uncertainty_decomposition,
)


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Optimize scalar temperature T > 0 minimizing NLL strictly on the validation set."""
    logits = np.asarray(val_logits, dtype=np.float64)
    labels = np.asarray(val_labels, dtype=np.int64)

    def objective(log_t: np.ndarray) -> float:
        t = float(np.exp(log_t[0]))
        probs = softmax_np(logits, temperature=t)
        return nll_score(probs, labels)

    res = minimize(
        objective,
        x0=np.array([0.0]),
        method="L-BFGS-B",
        bounds=[(-3.0, 3.0)],  # T in [exp(-3), exp(3)] ≈ [0.05, 20.1]
    )
    return float(np.exp(res.x[0]))


def _aggregate_seed_dicts(seed_metrics: List[Dict[str, Any]]) -> Dict[str, Any]:
    scalar_keys = (
        "accuracy",
        "macro_f1",
        "macro_auroc",
        "brier_score",
        "nll",
        "ece_equal",
        "ece_adaptive",
        "aurc",
        "e_aurc",
        "error_detection_auroc",
    )
    agg: Dict[str, Any] = {}
    for k in scalar_keys:
        vals = [float(m[k]) for m in seed_metrics if not np.isnan(m[k])]
        if vals:
            agg[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0))}
        else:
            agg[k] = {"mean": float("nan"), "std": float("nan")}
    return agg


def compare_uncertainty_methods(
    seed_run_dirs: Sequence[Path],
    class_names: Sequence[str],
    auto_threshold: float = 0.25,
    escalate_threshold: float = 0.65,
    out_summary_json: Path | None = None,
    out_table_md: Path | None = None,
) -> Dict[str, Any]:
    """Compare Softmax, Temperature Scaling, MC Dropout, and Deep Ensemble (+ TS).

    Fits Temperature Scaling strictly on each seed's val_predictions.npz, never on test.
    """
    if not seed_run_dirs:
        raise ValueError("seed_run_dirs cannot be empty.")

    softmax_seeds: list[dict[str, Any]] = []
    ts_seeds: list[dict[str, Any]] = []
    mc_seeds: list[dict[str, Any]] = []
    temperatures: list[float] = []

    ens_raw_probs: list[np.ndarray] = []
    ens_ts_probs: list[np.ndarray] = []
    test_labels_ref: np.ndarray | None = None

    for rdir in seed_run_dirs:
        val_npz = np.load(rdir / "val_predictions.npz", allow_pickle=False)
        test_npz = np.load(rdir / "test_predictions.npz", allow_pickle=False)

        val_logits = val_npz["logits"]
        val_labels = val_npz["labels"]
        test_logits = test_npz["logits"]
        test_labels = test_npz["labels"]
        mc_test_logits = test_npz["mc_logits"]  # (T, N, C)

        if test_labels_ref is None:
            test_labels_ref = test_labels
        elif not np.array_equal(test_labels_ref, test_labels):
            raise ValueError("Test label ordering mismatch across seed runs.")

        # 1. Single-model naive Softmax
        p_soft = softmax_np(test_logits, temperature=1.0)
        softmax_seeds.append(
            compute_all_metrics(
                p_soft,
                test_labels,
                class_names,
                uncertainty=predictive_entropy(p_soft),
                auto_threshold=auto_threshold,
                escalate_threshold=escalate_threshold,
            )
        )
        ens_raw_probs.append(p_soft)

        # 2. Temperature Scaling (fit strictly on val)
        t_opt = fit_temperature(val_logits, val_labels)
        temperatures.append(t_opt)
        p_ts = softmax_np(test_logits, temperature=t_opt)
        ts_seeds.append(
            compute_all_metrics(
                p_ts,
                test_labels,
                class_names,
                uncertainty=predictive_entropy(p_ts),
                auto_threshold=auto_threshold,
                escalate_threshold=escalate_threshold,
            )
        )
        ens_ts_probs.append(p_ts)

        # 3. MC Dropout (epistemic + total uncertainty)
        mc_probs = softmax_np(mc_test_logits, temperature=1.0)
        decomp_mc = uncertainty_decomposition(mc_probs)
        mc_seeds.append(
            compute_all_metrics(
                decomp_mc["mean_probs"],
                test_labels,
                class_names,
                uncertainty=decomp_mc["predictive_entropy"],
                auto_threshold=auto_threshold,
                escalate_threshold=escalate_threshold,
            )
        )

    assert test_labels_ref is not None

    # 4. Deep Ensemble (uncalibrated members)
    ens_stack = np.stack(ens_raw_probs, axis=0)
    decomp_ens = uncertainty_decomposition(ens_stack)
    ens_metrics = compute_all_metrics(
        decomp_ens["mean_probs"],
        test_labels_ref,
        class_names,
        uncertainty=decomp_ens["predictive_entropy"],
        auto_threshold=auto_threshold,
        escalate_threshold=escalate_threshold,
    )

    # 5. Deep Ensemble + Temperature Scaling (gold standard)
    ens_ts_stack = np.stack(ens_ts_probs, axis=0)
    decomp_ens_ts = uncertainty_decomposition(ens_ts_stack)
    ens_ts_metrics = compute_all_metrics(
        decomp_ens_ts["mean_probs"],
        test_labels_ref,
        class_names,
        uncertainty=decomp_ens_ts["predictive_entropy"],
        auto_threshold=auto_threshold,
        escalate_threshold=escalate_threshold,
    )

    report: Dict[str, Any] = {
        "num_seeds": len(seed_run_dirs),
        "temperatures_val": temperatures,
        "methods": {
            "softmax": {"per_seed": softmax_seeds, "summary": _aggregate_seed_dicts(softmax_seeds)},
            "temperature_scaling": {"per_seed": ts_seeds, "summary": _aggregate_seed_dicts(ts_seeds)},
            "mc_dropout": {"per_seed": mc_seeds, "summary": _aggregate_seed_dicts(mc_seeds)},
            "deep_ensemble": {"metrics": ens_metrics},
            "deep_ensemble_ts": {"metrics": ens_ts_metrics},
        },
    }

    if out_summary_json is not None:
        out_summary_json.parent.mkdir(parents=True, exist_ok=True)
        out_summary_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if out_table_md is not None:
        out_table_md.parent.mkdir(parents=True, exist_ok=True)
        out_table_md.write_text(format_benchmark_markdown(report), encoding="utf-8")

    return report


def _fmt(val: Any) -> str:
    if isinstance(val, dict) and "mean" in val:
        m, s = val["mean"], val["std"]
        return "nan" if np.isnan(m) else f"{m:.4f} ± {s:.4f}"
    f = float(val)
    return "nan" if np.isnan(f) else f"{f:.4f}"


def format_benchmark_markdown(report: Dict[str, Any]) -> str:
    """Format mean ± std comparison table across uncertainty methods."""
    lines = [
        f"# DoubtNet Uncertainty Benchmark ({report['num_seeds']} seeds)",
        "",
        "| Method | Accuracy | Macro-F1 | ECE (↓) | Brier (↓) | NLL (↓) | AURC (↓) | Error AUROC (↑) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    methods = report["methods"]
    for label, key, is_agg in (
        ("Single Softmax", "softmax", True),
        ("Temperature Scaling", "temperature_scaling", True),
        ("MC Dropout", "mc_dropout", True),
        ("Deep Ensemble", "deep_ensemble", False),
        ("Deep Ensemble + TS", "deep_ensemble_ts", False),
    ):
        src = methods[key]["summary"] if is_agg else methods[key]["metrics"]
        lines.append(
            f"| {label} | {_fmt(src['accuracy'])} | {_fmt(src['macro_f1'])} | "
            f"{_fmt(src['ece_equal'])} | {_fmt(src['brier_score'])} | {_fmt(src['nll'])} | "
            f"{_fmt(src['aurc'])} | {_fmt(src['error_detection_auroc'])} |"
        )
    return "\n".join(lines) + "\n"

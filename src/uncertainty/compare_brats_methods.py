"""Post-hoc paired comparisons from frozen BraTS prediction exports."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.uncertainty.eval_brats import (
    DEFAULT_SEEDS,
    _metrics,
    _patient_bootstrap_indices,
)
from src.uncertainty.metrics import predictive_entropy, softmax_np

METRIC_KEYS = (
    "accuracy",
    "macro_f1_gli_men",
    "pituitary_false_positive_rate",
    "ece_equal",
    "aurc",
    "error_detection_auroc",
    "per_class_recall.glioma",
    "per_class_recall.meningioma",
)
METHODS = ("softmax_baseline", "temperature_scaling", "mc_dropout", "deep_ensemble")


def _metric_value(metrics: dict[str, Any], key: str) -> float:
    if key.startswith("per_class_recall."):
        return float(metrics["per_class_recall"][key.split(".", 1)[1]])
    return float(metrics[key])


def _metric_summary(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
    }


def compare_backbone(
    backbone: str,
    prediction_dir: Path,
    bootstrap_replicates: int = 1000,
    bootstrap_seed: int = 4027,
) -> dict[str, Any]:
    raw_by_seed: list[np.ndarray] = []
    ts_by_seed: list[np.ndarray] = []
    mc_by_seed: list[np.ndarray] = []
    labels_ref: np.ndarray | None = None
    patients_ref: np.ndarray | None = None

    for seed in DEFAULT_SEEDS:
        path = prediction_dir / f"{backbone}_seed_{seed}_predictions.npz"
        with np.load(path, allow_pickle=False) as stored:
            logits = np.asarray(stored["logits"], dtype=np.float32)
            mc_logits = np.asarray(stored["mc_logits"], dtype=np.float32)
            labels = np.asarray(stored["labels"], dtype=np.int64)
            patients = np.asarray(stored["patient_ids"], dtype=str)
            temperature = float(stored["temperature_val"])

        if labels_ref is None:
            labels_ref, patients_ref = labels, patients
        elif not np.array_equal(labels, labels_ref) or not np.array_equal(patients, patients_ref):
            raise ValueError(f"Prediction rows differ across seeds for {backbone}")
        raw_by_seed.append(softmax_np(logits, 1.0))
        ts_by_seed.append(softmax_np(logits, temperature))
        mc_by_seed.append(np.mean(softmax_np(mc_logits, 1.0), axis=0))

    assert labels_ref is not None and patients_ref is not None
    raw_stack = np.stack(raw_by_seed)
    method_probs = {
        "temperature_scaling": np.mean(np.stack(ts_by_seed), axis=0),
        "mc_dropout": np.mean(np.stack(mc_by_seed), axis=0),
        "deep_ensemble": np.mean(raw_stack, axis=0),
    }

    def summarize_probs(probs: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
        return _metrics(probs, labels, predictive_entropy(probs))

    baseline_seed_metrics = [
        summarize_probs(probabilities, labels_ref) for probabilities in raw_by_seed
    ]
    point_metrics: dict[str, dict[str, Any]] = {
        "softmax_baseline": {
            key: (
                {"mean": float(np.mean([_metric_value(row, key) for row in baseline_seed_metrics])),
                 "std": float(np.std([_metric_value(row, key) for row in baseline_seed_metrics], ddof=1))}
            )
            for key in METRIC_KEYS
        }
    }
    for method, probs in method_probs.items():
        metrics = summarize_probs(probs, labels_ref)
        point_metrics[method] = {key: _metric_value(metrics, key) for key in METRIC_KEYS}

    row_draws = _patient_bootstrap_indices(
        labels_ref, patients_ref, bootstrap_replicates, bootstrap_seed
    )
    bootstrap_values = {method: {key: [] for key in METRIC_KEYS} for method in METHODS}
    for rows in row_draws:
        sampled_labels = labels_ref[rows]
        baseline_reps = [
            summarize_probs(probs[rows], sampled_labels) for probs in raw_by_seed
        ]
        for key in METRIC_KEYS:
            bootstrap_values["softmax_baseline"][key].append(
                float(np.mean([_metric_value(rep, key) for rep in baseline_reps]))
            )
        for method, probs in method_probs.items():
            rep = summarize_probs(probs[rows], sampled_labels)
            for key in METRIC_KEYS:
                bootstrap_values[method][key].append(_metric_value(rep, key))

    method_cis: dict[str, dict[str, dict[str, float]]] = {}
    for method in METHODS:
        method_cis[method] = {}
        for key, samples in bootstrap_values[method].items():
            values = np.asarray(samples, dtype=np.float64)
            method_cis[method][key] = {
                "ci95_low": float(np.percentile(values, 2.5)),
                "ci95_high": float(np.percentile(values, 97.5)),
            }

    paired: dict[str, dict[str, dict[str, float]]] = {}
    for method_a, method_b in itertools.combinations(METHODS, 2):
        comparison = f"{method_a} - {method_b}"
        paired[comparison] = {}
        for key in METRIC_KEYS:
            delta = np.asarray(bootstrap_values[method_a][key]) - np.asarray(
                bootstrap_values[method_b][key]
            )
            paired[comparison][key] = {
                "mean_delta": float(np.mean(delta)),
                "ci95_low": float(np.percentile(delta, 2.5)),
                "ci95_high": float(np.percentile(delta, 97.5)),
                "bootstrap_prob_delta_gt_zero": float(np.mean(delta > 0)),
            }

    return {
        "backbone": backbone,
        "num_slices": int(len(labels_ref)),
        "num_patients": int(len(np.unique(patients_ref))),
        "seeds": list(DEFAULT_SEEDS),
        "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_seed": bootstrap_seed,
        "softmax_baseline_definition": (
            "Uncalibrated per-seed softmax; report the mean of the three seed-level metrics "
            "(not pooled predictions), and bootstrap the mean using identical patient draws."
        ),
        "point_metrics": point_metrics,
        "patient_bootstrap_95ci": method_cis,
        "paired_patient_bootstrap_differences": paired,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=1000)
    args = parser.parse_args()
    report = {
        backbone: compare_backbone(backbone, args.prediction_dir, args.replicates)
        for backbone in ("resnet18", "resnet50", "efficientnet_b0")
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved softmax baseline and paired patient bootstrap comparisons to {args.output}")


if __name__ == "__main__":
    main()

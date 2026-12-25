"""Uncertainty quantification metrics, decomposition, and clinical triage rules."""

from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

EPS = 1e-12
_TRAPEZOID = getattr(np, "trapezoid", None) or getattr(np, "trapz")


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax along the last axis with optional temperature."""
    if temperature <= 0:
        raise ValueError(f"Temperature must be > 0, got {temperature}")
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def predictive_entropy(probs: np.ndarray) -> np.ndarray:
    """Shannon entropy H(p) in nats for each sample, shape (N,)."""
    p = np.clip(np.asarray(probs, dtype=np.float64), EPS, 1.0)
    return -np.sum(p * np.log(p), axis=-1)


def uncertainty_decomposition(member_probs: np.ndarray) -> Dict[str, np.ndarray]:
    """Decompose ensemble / MC Dropout probabilities (M, N, C) into:
      - mean_probs: (N, C)
      - predictive_entropy: total uncertainty H[E[p]]
      - expected_entropy: aleatoric / data noise E[H[p]]
      - mutual_information: epistemic / model ignorance H[E[p]] - E[H[p]]
    """
    mp = np.clip(np.asarray(member_probs, dtype=np.float64), EPS, 1.0)
    if mp.ndim != 3:
        raise ValueError(f"Expected 3D (M, N, C) array, got shape {mp.shape}")
    mean_probs = np.mean(mp, axis=0)
    total_ent = predictive_entropy(mean_probs)
    member_ents = predictive_entropy(mp)  # (M, N)
    aleatoric = np.mean(member_ents, axis=0)
    epistemic = np.maximum(0.0, total_ent - aleatoric)
    return {
        "mean_probs": mean_probs,
        "predictive_entropy": total_ent,
        "expected_entropy": aleatoric,
        "mutual_information": epistemic,
    }


def expected_calibration_error(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
    adaptive: bool = False,
) -> Tuple[float, Dict[str, np.ndarray]]:
    """Compute ECE with equal-width or adaptive quantile bins and return bin stats."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    confs = np.max(p, axis=1)
    preds = np.argmax(p, axis=1)
    correct = (preds == y).astype(np.float64)

    if adaptive:
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.quantile(confs, quantiles)
        edges[0] = 0.0
        edges[-1] = 1.0
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)

    bin_accs = np.zeros(n_bins, dtype=np.float64)
    bin_confs = np.zeros(n_bins, dtype=np.float64)
    bin_counts = np.zeros(n_bins, dtype=np.int64)

    ece = 0.0
    n = max(1, len(y))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == 0:
            mask = (confs >= lo) & (confs <= hi)
        else:
            mask = (confs > lo) & (confs <= hi)
        cnt = int(mask.sum())
        bin_counts[i] = cnt
        if cnt > 0:
            acc_i = float(correct[mask].mean())
            conf_i = float(confs[mask].mean())
            bin_accs[i] = acc_i
            bin_confs[i] = conf_i
            ece += (cnt / n) * abs(acc_i - conf_i)

    return float(ece), {
        "bin_edges": edges,
        "bin_accs": bin_accs,
        "bin_confs": bin_confs,
        "bin_counts": bin_counts,
    }


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """Multi-class Brier score."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    one_hot = np.zeros_like(p)
    one_hot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))


def nll_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """Mean Negative Log-Likelihood."""
    p = np.clip(np.asarray(probs, dtype=np.float64), EPS, 1.0)
    y = np.asarray(labels, dtype=np.int64)
    return float(-np.mean(np.log(p[np.arange(len(y)), y])))


def risk_coverage_curve(
    probs: np.ndarray,
    labels: np.ndarray,
    uncertainty: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Compute Risk-Coverage curve, AURC, and Excess AURC (E-AURC)."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    preds = np.argmax(p, axis=1)
    errors = (preds != y).astype(np.float64)

    if uncertainty is None:
        uncertainty = 1.0 - np.max(p, axis=1)
    else:
        uncertainty = np.asarray(uncertainty, dtype=np.float64)

    order = np.argsort(uncertainty, kind="mergesort")
    sorted_err = errors[order]
    n = len(sorted_err)
    k = np.arange(1, n + 1, dtype=np.float64)
    coverages = k / n
    risks = np.cumsum(sorted_err) / k

    aurc = float(_TRAPEZOID(risks, coverages))
    oracle_err = np.sort(errors)
    oracle_risks = np.cumsum(oracle_err) / k
    oracle_aurc = float(_TRAPEZOID(oracle_risks, coverages))
    e_aurc = float(max(0.0, aurc - oracle_aurc))

    return {
        "coverages": coverages,
        "risks": risks,
        "accuracies": 1.0 - risks,
        "aurc": aurc,
        "oracle_aurc": oracle_aurc,
        "e_aurc": e_aurc,
    }


def error_detection_auroc(
    probs: np.ndarray, labels: np.ndarray, uncertainty: np.ndarray
) -> float:
    """AUROC for distinguishing wrong predictions (1) from correct predictions (0)."""
    preds = np.argmax(probs, axis=1)
    is_error = (preds != np.asarray(labels, dtype=np.int64)).astype(np.int64)
    if len(np.unique(is_error)) < 2:
        return float("nan")
    return float(roc_auc_score(is_error, uncertainty))


def clinical_triage_simulation(
    probs: np.ndarray,
    labels: np.ndarray,
    uncertainty: np.ndarray,
    auto_threshold: float,
    escalate_threshold: float,
) -> Dict[str, Any]:
    """Simulate 3-tier hospital triage routing:
      - uncertainty <= auto_threshold       -> AUTO-READ
      - auto_threshold < u <= escalate      -> STANDARD REVIEW
      - uncertainty > escalate_threshold    -> ESCALATE / ABSTAIN
    """
    if escalate_threshold < auto_threshold:
        raise ValueError("escalate_threshold must be >= auto_threshold")

    u = np.asarray(uncertainty, dtype=np.float64)
    preds = np.argmax(probs, axis=1)
    y = np.asarray(labels, dtype=np.int64)
    correct = preds == y
    n = max(1, len(y))

    auto_mask = u <= auto_threshold
    esc_mask = u > escalate_threshold
    rev_mask = ~(auto_mask | esc_mask)

    tiers = {}
    for name, mask in (
        ("AUTO-READ", auto_mask),
        ("STANDARD REVIEW", rev_mask),
        ("ESCALATE / ABSTAIN", esc_mask),
    ):
        cnt = int(mask.sum())
        tiers[name] = {
            "count": cnt,
            "fraction": float(cnt / n),
            "accuracy": float(correct[mask].mean()) if cnt > 0 else float("nan"),
        }

    return {
        "auto_threshold": float(auto_threshold),
        "escalate_threshold": float(escalate_threshold),
        "tiers": tiers,
    }


def compute_all_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    class_names: Sequence[str],
    uncertainty: np.ndarray | None = None,
    auto_threshold: float = 0.25,
    escalate_threshold: float = 0.65,
) -> Dict[str, Any]:
    """Compute comprehensive classification, calibration, and selective-triage metrics."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    preds = np.argmax(p, axis=1)
    if uncertainty is None:
        uncertainty = predictive_entropy(p)
    else:
        uncertainty = np.asarray(uncertainty, dtype=np.float64)

    num_classes = len(class_names)
    acc = float(accuracy_score(y, preds))
    macro_f1 = float(f1_score(y, preds, average="macro", zero_division=0))

    per_class_recall: Dict[str, float] = {}
    per_class_auroc: Dict[str, float] = {}
    auroc_vals: list[float] = []

    for c_idx, c_name in enumerate(class_names):
        c_mask = y == c_idx
        per_class_recall[c_name] = float((preds[c_mask] == c_idx).mean()) if c_mask.any() else float("nan")
        y_bin = c_mask.astype(np.int64)
        if len(np.unique(y_bin)) == 2:
            auc_c = float(roc_auc_score(y_bin, p[:, c_idx]))
            per_class_auroc[c_name] = auc_c
            auroc_vals.append(auc_c)
        else:
            per_class_auroc[c_name] = float("nan")

    macro_auroc = float(np.mean(auroc_vals)) if auroc_vals else float("nan")
    ece_eq, _ = expected_calibration_error(p, y, n_bins=15, adaptive=False)
    ece_ad, _ = expected_calibration_error(p, y, n_bins=15, adaptive=True)
    rc = risk_coverage_curve(p, y, uncertainty=uncertainty)
    err_auc = error_detection_auroc(p, y, uncertainty=uncertainty)
    triage = clinical_triage_simulation(p, y, uncertainty, auto_threshold, escalate_threshold)
    cm = confusion_matrix(y, preds, labels=list(range(num_classes)))

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "macro_auroc": macro_auroc,
        "per_class_recall": per_class_recall,
        "per_class_auroc": per_class_auroc,
        "brier_score": brier_score(p, y),
        "nll": nll_score(p, y),
        "ece_equal": ece_eq,
        "ece_adaptive": ece_ad,
        "aurc": rc["aurc"],
        "e_aurc": rc["e_aurc"],
        "error_detection_auroc": err_auc,
        "triage": triage,
        "confusion_matrix": cm.tolist(),
    }

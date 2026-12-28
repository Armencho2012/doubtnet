"""Frozen, no-training BraTS external evaluation for the saved Figshare models."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score

from src.data.prepare_figshare import CLASS_NAMES, CLASS_TO_ID
from src.data.preprocess import slice_to_tensor
from src.models.registry import build_model
from src.uncertainty.metrics import (
    error_detection_auroc,
    expected_calibration_error,
    predictive_entropy,
    risk_coverage_curve,
    softmax_np,
)

DEFAULT_SEEDS = (42, 123, 2027)
DEFAULT_MC_PASSES = 30


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _model_features(model: torch.nn.Module, backbone: str, xb: torch.Tensor) -> torch.Tensor:
    """Run only the image backbone, leaving the stochastic classifier head separate."""
    if backbone in ("resnet18", "resnet50"):
        x = model.conv1(xb)
        x = model.bn1(x)
        x = model.relu(x)
        x = model.maxpool(x)
        x = model.layer1(x)
        x = model.layer2(x)
        x = model.layer3(x)
        x = model.layer4(x)
        return torch.flatten(model.avgpool(x), 1)
    if backbone == "efficientnet_b0":
        x = model.features(xb)
        return torch.flatten(model.avgpool(x), 1)
    raise ValueError(f"Unsupported frozen evaluation backbone: {backbone}")


def _head_and_dropout(model: torch.nn.Module, backbone: str) -> tuple[torch.nn.Module, torch.nn.Module]:
    head = model.fc if backbone.startswith("resnet") else model.classifier
    dropouts = [m for m in head.modules() if isinstance(m, torch.nn.Dropout)]
    if len(dropouts) != 1:
        raise ValueError(f"Expected one dropout layer in {backbone} head, found {len(dropouts)}")
    return head, dropouts[0]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_checkpoint_load(path: Path, device: torch.device) -> dict[str, Any]:
    """Load trusted project checkpoints with weights_only and narrow NumPy allowlists."""
    numpy_core = getattr(np, "_core", None) or np.core
    safe_types: list[Any] = [numpy_core.multiarray._reconstruct, np.ndarray, np.dtype]
    numpy_dtypes = getattr(np, "dtypes", None)
    uint32_dtype = getattr(numpy_dtypes, "UInt32DType", None)
    if uint32_dtype is not None:
        safe_types.append(uint32_dtype)
    with torch.serialization.safe_globals(safe_types):
        state = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(state, dict) or "model_state_dict" not in state:
        raise ValueError(f"Unexpected checkpoint schema in {path}")
    return state


def _load_saved_temperatures(run_root: Path, seeds: Sequence[int]) -> dict[int, float]:
    summary_path = run_root / "tables" / "results_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Saved validation temperature file is missing: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    temperatures = summary.get("temperatures_val")
    if not isinstance(temperatures, list) or len(temperatures) != len(seeds):
        raise ValueError(f"Expected {len(seeds)} saved validation temperatures in {summary_path}")
    # evaluate.py builds this list from sorted(seed_*) paths, which is lexical
    # (seed_123, seed_2027, seed_42), not numeric order.
    summary_seed_order = sorted((int(seed) for seed in seeds), key=lambda seed: f"seed_{seed}")
    values = {seed: float(temp) for seed, temp in zip(summary_seed_order, temperatures)}
    if any(not np.isfinite(temp) or temp <= 0 for temp in values.values()):
        raise ValueError(f"Invalid saved validation temperatures in {summary_path}: {values}")
    return values


def _patient_bootstrap_indices(
    labels: np.ndarray,
    patient_ids: np.ndarray,
    replicates: int,
    seed: int,
) -> list[np.ndarray]:
    """Stratified patient-cluster bootstrap; every sampled patient contributes all slices."""
    rows_by_patient: dict[str, np.ndarray] = {}
    label_by_patient: dict[str, int] = {}
    for patient in np.unique(patient_ids):
        rows = np.flatnonzero(patient_ids == patient)
        row_labels = np.unique(labels[rows])
        if len(row_labels) != 1:
            raise ValueError(f"Patient {patient} maps to multiple labels: {row_labels.tolist()}")
        rows_by_patient[str(patient)] = rows
        label_by_patient[str(patient)] = int(row_labels[0])

    patients_by_label = {
        int(label): np.asarray(
            [patient for patient, patient_label in label_by_patient.items() if patient_label == label],
            dtype=str,
        )
        for label in np.unique(labels)
    }
    if len(patients_by_label) < 2:
        raise ValueError("Patient bootstrap requires both external classes")

    rng = np.random.default_rng(seed)
    draws: list[np.ndarray] = []
    for _ in range(replicates):
        sampled_rows = []
        for patients in patients_by_label.values():
            sampled = rng.choice(patients, size=len(patients), replace=True)
            sampled_rows.extend(rows_by_patient[str(patient)] for patient in sampled)
        draws.append(np.concatenate(sampled_rows).astype(np.int64, copy=False))
    return draws


def _metrics(probs: np.ndarray, labels: np.ndarray, uncertainty: np.ndarray) -> dict[str, Any]:
    preds = np.argmax(probs, axis=1)
    ece, _ = expected_calibration_error(probs, labels, n_bins=15, adaptive=False)
    risk = risk_coverage_curve(probs, labels, uncertainty=uncertainty)
    recalls: dict[str, float] = {}
    for name in ("glioma", "meningioma"):
        class_id = CLASS_TO_ID[name]
        selected = labels == class_id
        recalls[name] = float(np.mean(preds[selected] == class_id)) if np.any(selected) else float("nan")
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1_gli_men": float(
            f1_score(labels, preds, labels=[CLASS_TO_ID["glioma"], CLASS_TO_ID["meningioma"]],
                     average="macro", zero_division=0)
        ),
        "per_class_recall": recalls,
        "pituitary_false_positive_rate": float(np.mean(preds == CLASS_TO_ID["pituitary"])),
        "ece_equal": float(ece),
        "aurc": float(risk["aurc"]),
        "error_detection_auroc": float(error_detection_auroc(probs, labels, uncertainty)),
    }


def _bootstrap_ci(
    probs: np.ndarray,
    labels: np.ndarray,
    uncertainty: np.ndarray,
    row_draws: Sequence[np.ndarray],
) -> dict[str, Any]:
    scalar_keys = ("accuracy", "macro_f1_gli_men", "pituitary_false_positive_rate", "ece_equal", "aurc", "error_detection_auroc")
    values = {key: [] for key in scalar_keys}
    recalls = {name: [] for name in ("glioma", "meningioma")}
    for rows in row_draws:
        rep = _metrics(probs[rows], labels[rows], uncertainty[rows])
        for key in scalar_keys:
            values[key].append(float(rep[key]))
        for name in recalls:
            recalls[name].append(float(rep["per_class_recall"][name]))

    ci: dict[str, Any] = {}
    for key, samples in values.items():
        finite = np.asarray(samples, dtype=np.float64)
        finite = finite[np.isfinite(finite)]
        ci[key] = {
            "ci95_low": float(np.percentile(finite, 2.5)) if finite.size else float("nan"),
            "ci95_high": float(np.percentile(finite, 97.5)) if finite.size else float("nan"),
        }
    ci["per_class_recall"] = {}
    for name, samples in recalls.items():
        finite = np.asarray(samples, dtype=np.float64)
        finite = finite[np.isfinite(finite)]
        ci["per_class_recall"][name] = {
            "ci95_low": float(np.percentile(finite, 2.5)) if finite.size else float("nan"),
            "ci95_high": float(np.percentile(finite, 97.5)) if finite.size else float("nan"),
        }
    return ci


@torch.inference_mode()
def evaluate_backbone_on_brats(
    backbone: str,
    run_root: Path,
    brats_meta_csv: Path,
    brats_data_root: Path,
    output_dir: Path,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    image_size: int = 224,
    batch_size: int = 64,
    mc_passes: int = DEFAULT_MC_PASSES,
    bootstrap_replicates: int = 1000,
    bootstrap_seed: int = 4027,
    foreground_only: bool | None = None,
) -> dict[str, Any]:
    """Save per-seed frozen logits and compare TS, head-only MC Dropout, and ensemble."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if foreground_only is None:
        cfg_path = run_root / f"seed_{int(seeds[0])}" / "config_used.yaml"
        if cfg_path.is_file():
            cfg_used = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            foreground_only = bool(cfg_used.get("data", {}).get("foreground_only", False))
        else:
            foreground_only = False
    df = pd.read_csv(brats_meta_csv)
    required_columns = {"image", "label", "pid"}
    if df.empty or not required_columns.issubset(df.columns):
        raise ValueError(f"BraTS metadata must contain {sorted(required_columns)} and rows")
    labels = np.asarray([CLASS_TO_ID[str(label)] for label in df["label"]], dtype=np.int64)
    patient_ids = np.asarray(df["pid"].astype(str).tolist(), dtype=str)
    image_paths = df["image"].astype(str).tolist()
    temperatures = _load_saved_temperatures(run_root, seeds)
    output_dir.mkdir(parents=True, exist_ok=True)

    n_rows = len(df)
    n_classes = len(CLASS_NAMES)
    logits_by_seed: list[np.ndarray] = []
    mc_logits_by_seed: list[np.ndarray] = []
    checkpoint_hashes: dict[str, str] = {}

    for seed in seeds:
        torch.manual_seed(int(seed) + 90_000)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed) + 90_000)
        checkpoint = run_root / f"seed_{seed}" / "checkpoints" / "best.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing frozen checkpoint: {checkpoint}")
        checkpoint_hashes[str(seed)] = _sha256(checkpoint)
        model = build_model(backbone, num_classes=n_classes, dropout_p=0.3, pretrained=False).to(device)
        state = _safe_checkpoint_load(checkpoint, device)
        model.load_state_dict(state["model_state_dict"])
        model.eval()
        head, dropout = _head_and_dropout(model, backbone)
        logits = np.empty((n_rows, n_classes), dtype=np.float32)
        mc_logits = np.empty((mc_passes, n_rows, n_classes), dtype=np.float32)

        for start in range(0, n_rows, batch_size):
            stop = min(start + batch_size, n_rows)
            images = []
            for relative_path in image_paths[start:stop]:
                with Image.open(brats_data_root / relative_path) as image:
                    images.append(
                        slice_to_tensor(
                            np.asarray(image.convert("L"), dtype=np.float32),
                            target_size=image_size,
                            foreground_only=foreground_only,
                        )
                    )
            xb = torch.stack(images).to(device, non_blocking=True)

            # One backbone call per batch. Dropout is enabled only in the classifier head.
            features = _model_features(model, backbone, xb)
            head.eval()
            logits[start:stop] = head(features).float().cpu().numpy()
            dropout.train()
            for pass_index in range(mc_passes):
                mc_logits[pass_index, start:stop] = head(features).float().cpu().numpy()
            head.eval()

        seed_path = output_dir / f"{backbone}_seed_{seed}_predictions.npz"
        np.savez_compressed(
            seed_path,
            logits=logits,
            mc_logits=mc_logits,
            labels=labels,
            patient_ids=patient_ids,
            image_paths=np.asarray(image_paths, dtype=str),
            temperature_val=np.asarray(temperatures[int(seed)], dtype=np.float32),
        )
        logits_by_seed.append(logits)
        mc_logits_by_seed.append(mc_logits)
        print(
            f"{backbone} seed {seed}: saved logits and {mc_passes} head-only MC passes "
            f"({n_rows} slices, T_val={temperatures[int(seed)]:.6f})",
            flush=True,
        )
        del model, state

    raw_member_probs = np.stack([softmax_np(logits, 1.0) for logits in logits_by_seed])
    ts_member_probs = np.stack(
        [softmax_np(logits, temperatures[int(seed)]) for seed, logits in zip(seeds, logits_by_seed)]
    )
    mc_member_pass_probs = np.stack(
        [softmax_np(logits, 1.0) for logits in mc_logits_by_seed]
    )  # (seed, pass, row, class)

    method_probs = {
        "temperature_scaling": np.mean(ts_member_probs, axis=0),
        "mc_dropout": np.mean(mc_member_pass_probs, axis=(0, 1)),
        "deep_ensemble": np.mean(raw_member_probs, axis=0),
    }
    method_uncertainty = {
        "temperature_scaling": predictive_entropy(method_probs["temperature_scaling"]),
        "mc_dropout": predictive_entropy(method_probs["mc_dropout"]),
        "deep_ensemble": predictive_entropy(method_probs["deep_ensemble"]),
    }
    bootstrap_rows = _patient_bootstrap_indices(labels, patient_ids, bootstrap_replicates, bootstrap_seed)

    methods: dict[str, Any] = {}
    for method, probs in method_probs.items():
        uncertainty = method_uncertainty[method]
        methods[method] = {
            "metrics": _metrics(probs, labels, uncertainty),
            "patient_bootstrap_95ci": _bootstrap_ci(probs, labels, uncertainty, bootstrap_rows),
            "bootstrap_unit": "patient_id, stratified by glioma/meningioma; all slices of each sampled patient",
        }

    per_seed = []
    for index, seed in enumerate(seeds):
        t_probs = ts_member_probs[index]
        mc_probs = np.mean(mc_member_pass_probs[index], axis=0)
        per_seed.append(
            {
                "seed": int(seed),
                "temperature_val": float(temperatures[int(seed)]),
                "temperature_scaling": _metrics(t_probs, labels, predictive_entropy(t_probs)),
                "mc_dropout": _metrics(mc_probs, labels, predictive_entropy(mc_probs)),
            }
        )

    seed_mean_std: dict[str, Any] = {}
    for method in ("temperature_scaling", "mc_dropout"):
        rows = [seed_row[method] for seed_row in per_seed]
        aggregate: dict[str, Any] = {}
        scalar_keys = (
            "accuracy", "macro_f1_gli_men", "pituitary_false_positive_rate", "ece_equal", "aurc",
            "error_detection_auroc",
        )
        for key in scalar_keys:
            values = np.asarray([row[key] for row in rows], dtype=np.float64)
            aggregate[key] = {
                "mean": float(np.nanmean(values)),
                "std": float(np.nanstd(values, ddof=1)),
            }
        aggregate["per_class_recall"] = {}
        for class_name in ("glioma", "meningioma"):
            values = np.asarray([row["per_class_recall"][class_name] for row in rows], dtype=np.float64)
            aggregate["per_class_recall"][class_name] = {
                "mean": float(np.nanmean(values)),
                "std": float(np.nanstd(values, ddof=1)),
            }
        seed_mean_std[method] = aggregate

    report = {
        "backbone": backbone,
        "num_slices": int(n_rows),
        "num_patients": int(len(np.unique(patient_ids))),
        "seeds": [int(seed) for seed in seeds],
        "mc_passes": int(mc_passes),
        "inference_device": str(device),
        "backbone_calls_per_seed_batch": 1,
        "patient_bootstrap_replicates": int(bootstrap_replicates),
        "checkpoint_sha256": checkpoint_hashes,
        "saved_validation_temperatures": {str(seed): temperatures[int(seed)] for seed in seeds},
        "temperature_source_seed_order": sorted((int(seed) for seed in seeds), key=lambda seed: f"seed_{seed}"),
        "methods": methods,
        "per_seed_metrics": per_seed,
        "seed_mean_std": seed_mean_std,
    }
    safe_report = _json_safe(report)
    (output_dir / f"{backbone}_summary.json").write_text(
        json.dumps(safe_report, indent=2, allow_nan=False), encoding="utf-8"
    )
    return safe_report

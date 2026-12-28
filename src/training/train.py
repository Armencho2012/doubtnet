"""Resumable, mixed-precision, multi-seed training engine for DoubtNet.

Safety rules enforced in code:
  - Never uses test labels to choose checkpoints or hyperparameters (val macro-F1 only).
  - Saves resumable last.pt & best.pt (model, optimizer, scheduler, scaler, epoch, RNG states).
  - Refuses full non-smoke training on CPU-only laptops unless --allow-cpu is explicitly passed.
  - Records Python version and exact pip freeze alongside every run.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from src.data.dataset import BrainTumorDataset, compute_class_weights
from src.data.make_split import check_no_patient_leakage
from src.models.registry import build_model, enable_mc_dropout
from src.utils.seed import set_seed


def _capture_rng_state() -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: Dict[str, Any]) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch_rng = state["torch"].detach().to(device="cpu", dtype=torch.uint8)
        torch.set_rng_state(torch_rng)
    if "cuda" in state and torch.cuda.is_available():
        cuda_rngs = [t.detach().to(device="cpu", dtype=torch.uint8) for t in state["cuda"]]
        torch.cuda.set_rng_state_all(cuda_rngs)


def save_environment_info(out_dir: Path) -> None:
    """Save Python version, PyTorch/CUDA info, and exact pip freeze for reproducibility."""
    try:
        freeze_out = subprocess.check_output(
            [sys.executable, "-m", "pip", "freeze"],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=15,
        )
    except Exception as exc:
        freeze_out = f"pip freeze unavailable: {exc}"

    info = {
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "pip_freeze": freeze_out.splitlines(),
    }
    (out_dir / "env_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


@torch.no_grad()
def predict_logits(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> Dict[str, Any]:
    """Run deterministic eval() inference and return logits, labels, pids, images."""
    model.eval()
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_pids: list[str] = []
    all_images: list[str] = []

    for x, y, meta in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        all_logits.append(logits.detach().cpu().numpy())
        all_labels.append(np.asarray(y))
        all_pids.extend(meta["pid"])
        all_images.extend(meta["image"])

    return {
        "logits": np.concatenate(all_logits, axis=0),
        "labels": np.concatenate(all_labels, axis=0),
        "pids": np.array(all_pids),
        "images": np.array(all_images),
    }


@torch.no_grad()
def mc_dropout_predict_logits(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    mc_passes: int = 30,
) -> Dict[str, Any]:
    """Run T stochastic forward passes with only Dropout active (BatchNorm in eval)."""
    enable_mc_dropout(model)
    passes: list[np.ndarray] = []
    labels_ref: np.ndarray | None = None
    pids_ref: np.ndarray | None = None
    images_ref: np.ndarray | None = None

    for _ in range(mc_passes):
        pass_logits: list[np.ndarray] = []
        pass_labels: list[np.ndarray] = []
        pass_pids: list[str] = []
        pass_images: list[str] = []
        for x, y, meta in loader:
            x = x.to(device, non_blocking=True)
            logits = model(x)
            pass_logits.append(logits.detach().cpu().numpy())
            if labels_ref is None:
                pass_labels.append(np.asarray(y))
                pass_pids.extend(meta["pid"])
                pass_images.extend(meta["image"])
        passes.append(np.concatenate(pass_logits, axis=0))
        if labels_ref is None:
            labels_ref = np.concatenate(pass_labels, axis=0)
            pids_ref = np.array(pass_pids)
            images_ref = np.array(pass_images)

    model.eval()
    return {
        "mc_logits": np.stack(passes, axis=0),  # (T, N, C)
        "labels": labels_ref,
        "pids": pids_ref,
        "images": images_ref,
    }


def _evaluate_split(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, float, Dict[str, Any]]:
    model.eval()
    total_loss = 0.0
    total_n = 0
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_pids: list[str] = []
    all_images: list[str] = []

    with torch.no_grad():
        for x, y, meta in loader:
            x = x.to(device, non_blocking=True)
            y_dev = torch.as_tensor(y, dtype=torch.long, device=device)
            logits = model(x)
            loss = criterion(logits, y_dev)
            bs = x.size(0)
            total_loss += float(loss.item()) * bs
            total_n += bs
            all_logits.append(logits.detach().cpu().numpy())
            all_labels.append(y_dev.detach().cpu().numpy())
            all_pids.extend(meta["pid"])
            all_images.extend(meta["image"])

    logits_np = np.concatenate(all_logits, axis=0)
    labels_np = np.concatenate(all_labels, axis=0)
    preds_np = logits_np.argmax(axis=1)
    avg_loss = total_loss / max(1, total_n)
    macro_f1 = float(f1_score(labels_np, preds_np, average="macro", zero_division=0))
    acc = float(accuracy_score(labels_np, preds_np))
    payload = {
        "logits": logits_np,
        "labels": labels_np,
        "pids": np.array(all_pids),
        "images": np.array(all_images),
    }
    return avg_loss, macro_f1, acc, payload


def _build_scheduler(
    optimizer: torch.optim.Optimizer, cfg: Dict[str, Any], epochs: int
) -> torch.optim.lr_scheduler.LRScheduler:
    sched_type = cfg["training"].get("scheduler", "cosine").lower()
    if sched_type == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    if sched_type == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=2
        )
    raise ValueError(f"Unsupported scheduler: {sched_type!r}")


def train_one_seed(
    cfg: Dict[str, Any],
    split_csv: Path,
    data_root: Path,
    out_dir: Path,
    seed: int,
    resume: bool = False,
    smoke_test: bool = False,
    allow_cpu: bool = False,
) -> Dict[str, Any]:
    """Train one seed, save resumable checkpoints, and evaluate best.pt on val and test."""
    import pandas as pd

    if not torch.cuda.is_available() and not smoke_test and not allow_cpu:
        raise RuntimeError(
            "CUDA GPU is not available. Per DoubtNet Cloud Training Rules, full training "
            "must NOT run on a CPU-only laptop. Use --smoke-test for synthetic verification, "
            "or run on Google Colab / Kaggle GPU."
        )

    split_df = pd.read_csv(split_csv)
    check_no_patient_leakage(split_df)

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg["training"].get("use_amp", True) and device.type == "cuda")

    run_dir = out_dir / f"seed_{seed}"
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_environment_info(run_dir)
    (run_dir / "config_used.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")

    data_cfg = cfg["data"]
    train_cfg = cfg["training"]
    model_cfg = cfg["model"]

    image_size = 64 if smoke_test else int(data_cfg["image_size"])
    batch_size = min(4, int(train_cfg["batch_size"])) if smoke_test else int(train_cfg["batch_size"])
    epochs = min(2, int(train_cfg["epochs"])) if smoke_test else int(train_cfg["epochs"])
    num_workers = 0 if smoke_test else int(data_cfg.get("num_workers", 2))

    datasets = {
        sp: BrainTumorDataset(
            split_csv=split_csv,
            data_root=data_root,
            split=sp,
            image_size=image_size,
            clip_percentiles=tuple(data_cfg["clip_percentiles"]),
            augment=(sp == "train"),
            foreground_only=bool(data_cfg.get("foreground_only", False)),
            augment_profile=str(data_cfg.get("augment_profile", "basic")),
        )
        for sp in ("train", "val", "test")
    }
    loaders = {
        sp: DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(sp == "train"),
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
        )
        for sp, ds in datasets.items()
    }

    model = build_model(
        backbone=model_cfg["backbone"],
        num_classes=int(model_cfg["num_classes"]),
        dropout_p=float(model_cfg.get("dropout_p", 0.3)),
        pretrained=False if smoke_test else bool(model_cfg.get("pretrained", True)),
    ).to(device)

    if train_cfg.get("class_weighted_loss", True):
        weights = compute_class_weights(split_csv, num_classes=int(model_cfg["num_classes"])).to(
            device
        )
        criterion = nn.CrossEntropyLoss(weight=weights)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    scheduler = _build_scheduler(optimizer, cfg, epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 0
    best_val_f1 = -1.0
    epochs_without_improve = 0
    patience = int(train_cfg.get("early_stopping_patience", 7))
    history: list[dict[str, Any]] = []

    last_ckpt = ckpt_dir / "last.pt"
    best_ckpt = ckpt_dir / "best.pt"

    if resume and last_ckpt.exists():
        ckpt = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if use_amp and "scaler_state_dict" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_f1 = float(ckpt["best_val_macro_f1"])
        epochs_without_improve = int(ckpt.get("epochs_without_improve", 0))
        history = list(ckpt.get("history", []))
        _restore_rng_state(ckpt.get("rng_state", {}))

    for epoch in range(start_epoch, epochs):
        model.train()
        train_loss = 0.0
        train_n = 0

        for x, y, _ in loaders["train"]:
            x = x.to(device, non_blocking=True)
            y_dev = torch.as_tensor(y, dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y_dev)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bs = x.size(0)
            train_loss += float(loss.item()) * bs
            train_n += bs

        avg_train_loss = train_loss / max(1, train_n)
        val_loss, val_f1, val_acc, _ = _evaluate_split(model, loaders["val"], criterion, device)

        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_f1)
        else:
            scheduler.step()

        history.append(
            {
                "epoch": epoch,
                "train_loss": avg_train_loss,
                "val_loss": val_loss,
                "val_macro_f1": val_f1,
                "val_accuracy": val_acc,
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )

        improved = val_f1 > best_val_f1
        if improved:
            best_val_f1 = val_f1
            epochs_without_improve = 0
        else:
            epochs_without_improve += 1

        state_payload = {
            "epoch": epoch,
            "seed": seed,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_val_macro_f1": best_val_f1,
            "epochs_without_improve": epochs_without_improve,
            "history": history,
            "config": cfg,
            "rng_state": _capture_rng_state(),
        }
        torch.save(state_payload, last_ckpt)
        if improved:
            torch.save(state_payload, best_ckpt)

        if epochs_without_improve >= patience:
            break

    # Load best validation checkpoint for final frozen evaluation on val and test
    if best_ckpt.exists():
        best_state = torch.load(best_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(best_state["model_state_dict"])

    val_loss, val_f1, val_acc, val_payload = _evaluate_split(
        model, loaders["val"], criterion, device
    )
    test_loss, test_f1, test_acc, test_payload = _evaluate_split(
        model, loaders["test"], criterion, device
    )

    mc_passes = min(4, int(cfg["uncertainty"].get("mc_passes", 30))) if smoke_test else int(
        cfg["uncertainty"].get("mc_passes", 30)
    )
    val_mc = mc_dropout_predict_logits(model, loaders["val"], device, mc_passes=mc_passes)
    test_mc = mc_dropout_predict_logits(model, loaders["test"], device, mc_passes=mc_passes)

    np.savez_compressed(
        run_dir / "val_predictions.npz",
        logits=val_payload["logits"],
        mc_logits=val_mc["mc_logits"],
        labels=val_payload["labels"],
        pids=val_payload["pids"],
        images=val_payload["images"],
    )
    np.savez_compressed(
        run_dir / "test_predictions.npz",
        logits=test_payload["logits"],
        mc_logits=test_mc["mc_logits"],
        labels=test_payload["labels"],
        pids=test_payload["pids"],
        images=test_payload["images"],
    )
    (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    summary = {
        "seed": seed,
        "backbone": model_cfg["backbone"],
        "best_val_macro_f1": float(best_val_f1),
        "val_loss": float(val_loss),
        "val_accuracy": float(val_acc),
        "val_macro_f1": float(val_f1),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_acc),
        "test_macro_f1": float(test_f1),
        "epochs_completed": len(history),
        "smoke_test": smoke_test,
    }
    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DoubtNet resumable multi-seed trainer.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config.")
    parser.add_argument("--split-csv", type=Path, default=Path("data/split.csv"))
    parser.add_argument("--data-root", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=None, help="Override single seed.")
    parser.add_argument("--resume", action="store_true", help="Resume from last.pt if present.")
    parser.add_argument("--smoke-test", action="store_true", help="Fast synthetic CPU smoke check.")
    parser.add_argument("--allow-cpu", action="store_true", help="Explicitly allow CPU run.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    out_dir = args.output_dir or Path(cfg["paths"]["results_dir"])
    seeds = [args.seed] if args.seed is not None else [int(s) for s in cfg.get("seeds", [cfg["seed"]])]

    results = []
    for s in seeds:
        res = train_one_seed(
            cfg=cfg,
            split_csv=args.split_csv,
            data_root=args.data_root,
            out_dir=out_dir,
            seed=s,
            resume=args.resume,
            smoke_test=args.smoke_test,
            allow_cpu=args.allow_cpu,
        )
        results.append(res)
        print(
            f"[seed={s}] val_f1={res['val_macro_f1']:.4f} test_f1={res['test_macro_f1']:.4f}"
        )


if __name__ == "__main__":
    main()

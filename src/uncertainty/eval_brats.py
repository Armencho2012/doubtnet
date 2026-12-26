"""Zero-training external evaluation script for DoubtNet on BraTS 2023 (GLI & MEN).

Evaluates pre-trained Figshare checkpoints (ResNet-18, ResNet-50, EfficientNet-B0)
on BraTS 2-class external test (glioma, meningioma). No training or tuning.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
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
    uncertainty_decomposition,
)


@torch.no_grad()
def evaluate_backbone_on_brats(
    backbone: str,
    run_root: Path,
    brats_meta_csv: Path,
    brats_data_root: Path,
    seeds: List[int] = [42, 123, 2027],
    image_size: int = 224,
) -> Dict[str, Any]:
    """Run frozen 3-seed Deep Ensemble inference on BraTS slices."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(brats_meta_csv)
    if df.empty:
        raise ValueError(f"Empty BraTS metadata: {brats_meta_csv}")

    labels = np.array([CLASS_TO_ID[str(lbl)] for lbl in df["label"]], dtype=np.int64)
    batch_size = 64
    logits_by_seed = [np.empty((len(df), len(CLASS_NAMES)), dtype=np.float32) for _ in seeds]
    models = []
    for s in seeds:
        cp = run_root / f"seed_{s}" / "checkpoints" / "best.pt"
        model = build_model(backbone=backbone, num_classes=len(CLASS_NAMES), dropout_p=0.3, pretrained=False).to(device)
        state = torch.load(cp, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        model.eval()
        models.append(model)

    # Load only one image batch at a time. A full 3D external cohort can contain
    # tens of thousands of PNG slices and should not be stacked in host RAM.
    image_paths = df["image"].astype(str).tolist()
    for start in range(0, len(image_paths), batch_size):
        stop = min(start + batch_size, len(image_paths))
        tensors = []
        for img_rel in image_paths[start:stop]:
            with Image.open(brats_data_root / img_rel) as im:
                tensors.append(
                    slice_to_tensor(
                        np.asarray(im.convert("L"), dtype=np.float32), target_size=image_size
                    )
                )
        xb = torch.stack(tensors, dim=0).to(device, non_blocking=True)
        for logits, model in zip(logits_by_seed, models):
            logits[start:stop] = model(xb).detach().cpu().numpy()
        if stop == len(image_paths) or (start // batch_size + 1) % 25 == 0:
            print(f"{backbone}: inferred {stop}/{len(image_paths)} slices")

    member_probs = [softmax_np(logits, temperature=1.0) for logits in logits_by_seed]
    del models

    decomp = uncertainty_decomposition(np.stack(member_probs, axis=0))
    probs = decomp["mean_probs"]
    unc = decomp["predictive_entropy"]
    preds = np.argmax(probs, axis=1)

    per_class_recall = {}
    for cls_name in ("glioma", "meningioma"):
        cid = CLASS_TO_ID[cls_name]
        mask = labels == cid
        per_class_recall[cls_name] = float((preds[mask] == cid).mean()) if mask.any() else float("nan")

    ece_val, _ = expected_calibration_error(probs, labels, n_bins=15, adaptive=False)
    rc = risk_coverage_curve(probs, labels, uncertainty=unc)
    return {
        "backbone": backbone,
        "num_slices": int(len(df)),
        "accuracy_3class": float(accuracy_score(labels, preds)),
        "macro_f1_gli_men": float(f1_score(labels, preds, labels=[0, 1], average="macro", zero_division=0)),
        "per_class_recall": per_class_recall,
        "pituitary_false_positive_rate": float((preds == CLASS_TO_ID["pituitary"]).mean()),
        "ece_equal": float(ece_val),
        "aurc": float(rc["aurc"]),
        "error_detection_auroc": float(error_detection_auroc(probs, labels, unc)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained DoubtNet models on BraTS (no training).")
    parser.add_argument("--brats-meta", type=Path, required=True)
    parser.add_argument("--brats-root", type=Path, required=True)
    parser.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    parser.add_argument("--out-json", type=Path, default=Path("results/tables/brats_external_eval.json"))
    args = parser.parse_args()

    results = {}
    for backbone, folder in (
        ("resnet18", "resnet18_baseline"),
        ("resnet50", "resnet50_main"),
        ("efficientnet_b0", "efficientnet_b0"),
    ):
        rdir = args.runs_dir / folder
        if (rdir / "seed_42" / "checkpoints" / "best.pt").exists():
            results[backbone] = evaluate_backbone_on_brats(backbone, rdir, args.brats_meta, args.brats_root)
            print(backbone, json.dumps(results[backbone]))

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

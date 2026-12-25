"""Tests for DoubtNet model registry, MC Dropout BN isolation, and resumable training."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn
import yaml

from src.data.make_split import make_patient_split
from src.data.prepare_figshare import generate_synthetic_dataset
from src.models.registry import build_model, enable_mc_dropout, get_gradcam_target_layer
from src.training.train import train_one_seed


@pytest.mark.parametrize(
    "backbone", ["resnet18", "resnet50", "efficientnet_b0", "convnext_tiny"]
)
def test_model_registry_and_gradcam_layer(backbone: str) -> None:
    model = build_model(backbone=backbone, num_classes=3, dropout_p=0.3, pretrained=False)
    x = torch.randn(2, 3, 64, 64)
    out = model(x)
    assert out.shape == (2, 3)

    target_layer = get_gradcam_target_layer(model, backbone)
    assert isinstance(target_layer, nn.Module)


def test_mc_dropout_keeps_batchnorm_in_eval() -> None:
    model = build_model(backbone="resnet18", num_classes=3, dropout_p=0.5, pretrained=False)
    # Run one forward in train mode so BatchNorm stats exist
    model.train()
    _ = model(torch.randn(4, 3, 64, 64))

    dropout_count = enable_mc_dropout(model)
    assert dropout_count >= 1

    for mod in model.modules():
        if isinstance(mod, nn.Dropout):
            assert mod.training is True
        if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            assert mod.training is False

    # Same input must produce stochastic predictions across MC Dropout passes
    x = torch.randn(2, 3, 64, 64)
    p1 = model(x)
    p2 = model(x)
    assert not torch.allclose(p1, p2)


def test_cpu_guard_blocks_non_smoke_training(tmp_path: Path) -> None:
    if torch.cuda.is_available():
        pytest.skip("Test specifically verifies CPU-only safety guard.")
    cfg = yaml.safe_load(Path("configs/smoke_test.yaml").read_text(encoding="utf-8"))
    with pytest.raises(RuntimeError, match="Cloud Training Rules"):
        train_one_seed(
            cfg=cfg,
            split_csv=tmp_path / "split.csv",
            data_root=tmp_path,
            out_dir=tmp_path / "out",
            seed=42,
            smoke_test=False,
            allow_cpu=False,
        )


def test_resumable_smoke_training_and_artifacts(tmp_path: Path) -> None:
    proc_dir = tmp_path / "processed"
    meta_out = proc_dir / "metadata.csv"
    audit_out = tmp_path / "data_audit.json"
    df = generate_synthetic_dataset(
        out_dir=proc_dir,
        metadata_out=meta_out,
        audit_out=audit_out,
        patients_per_class=5,
        slices_per_patient=2,
        image_size=48,
        seed=42,
    )
    split_df = make_patient_split(df, seed=42, method="stratified_group")
    split_csv = tmp_path / "split.csv"
    split_df.to_csv(split_csv, index=False)

    cfg = yaml.safe_load(Path("configs/smoke_test.yaml").read_text(encoding="utf-8"))
    cfg["training"]["epochs"] = 1
    out_dir = tmp_path / "runs"

    res1 = train_one_seed(
        cfg=cfg,
        split_csv=split_csv,
        data_root=proc_dir,
        out_dir=out_dir,
        seed=42,
        resume=False,
        smoke_test=True,
    )
    seed_dir = out_dir / "seed_42"
    assert res1["epochs_completed"] == 1
    assert (seed_dir / "checkpoints" / "last.pt").exists()
    assert (seed_dir / "checkpoints" / "best.pt").exists()
    assert (seed_dir / "env_info.json").exists()
    assert (seed_dir / "val_predictions.npz").exists()
    assert (seed_dir / "test_predictions.npz").exists()
    assert (seed_dir / "metrics.json").exists()

    # Now bump epochs to 2 and resume from epoch 0 checkpoint
    cfg["training"]["epochs"] = 2
    res2 = train_one_seed(
        cfg=cfg,
        split_csv=split_csv,
        data_root=proc_dir,
        out_dir=out_dir,
        seed=42,
        resume=True,
        smoke_test=True,
    )
    assert res2["epochs_completed"] == 2

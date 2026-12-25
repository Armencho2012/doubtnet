"""Tests for patient-level splitting and seed reproducibility (synthetic data only)."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.make_split import (
    check_no_patient_leakage,
    main as split_main,
    make_patient_split,
)
from src.utils.seed import set_seed


def build_synthetic_metadata(
    patients_per_class: int = 20,
    images_per_patient: int = 3,
) -> pd.DataFrame:
    """Create fake metadata with glioma, meningioma, and pituitary classes."""
    rows = []
    classes = ("glioma", "meningioma", "pituitary")
    pid_counter = 1
    for cls in classes:
        for _ in range(patients_per_class):
            pid = f"P{pid_counter:04d}"
            pid_counter += 1
            for img_idx in range(images_per_patient):
                rows.append(
                    {
                        "image": f"{cls}_{pid}_{img_idx:02d}.png",
                        "label": cls,
                        "pid": pid,
                    }
                )
    return pd.DataFrame(rows)


def test_no_patient_in_multiple_splits() -> None:
    df = build_synthetic_metadata()
    split_df = make_patient_split(df, seed=42)

    train_pids = set(split_df.loc[split_df["split"] == "train", "pid"])
    val_pids = set(split_df.loc[split_df["split"] == "val", "pid"])
    test_pids = set(split_df.loc[split_df["split"] == "test", "pid"])

    assert train_pids.isdisjoint(val_pids)
    assert train_pids.isdisjoint(test_pids)
    assert val_pids.isdisjoint(test_pids)

    # Helper should also pass without raising
    check_no_patient_leakage(split_df)


def test_same_seed_gives_same_split() -> None:
    df = build_synthetic_metadata()
    split_a = make_patient_split(df, seed=123)
    split_b = make_patient_split(df, seed=123)

    pd.testing.assert_frame_equal(split_a, split_b)


def test_every_image_assigned_once() -> None:
    df = build_synthetic_metadata()
    split_df = make_patient_split(df, seed=7)

    assert len(split_df) == len(df)
    assert set(split_df["image"]) == set(df["image"])
    assert split_df["image"].is_unique
    assert set(split_df["split"].unique()) == {"train", "val", "test"}


def test_missing_pid_raises() -> None:
    df = build_synthetic_metadata(patients_per_class=5, images_per_patient=2)
    df.loc[0, "pid"] = None

    with pytest.raises(ValueError, match="pid"):
        make_patient_split(df, seed=42)


def test_duplicate_image_raises() -> None:
    df = build_synthetic_metadata(patients_per_class=5, images_per_patient=2)
    df.loc[1, "image"] = df.loc[0, "image"]

    with pytest.raises(ValueError, match="duplicate"):
        make_patient_split(df, seed=42)


def test_cli_writes_split_and_prints_counts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    meta_path = tmp_path / "metadata.csv"
    out_path = tmp_path / "split.csv"
    df = build_synthetic_metadata(patients_per_class=10, images_per_patient=2)
    df.to_csv(meta_path, index=False)

    split_main(["--input", str(meta_path), "--output", str(out_path), "--seed", "42"])

    assert out_path.exists()
    written = pd.read_csv(out_path)
    assert len(written) == len(df)
    assert set(written["split"].unique()) == {"train", "val", "test"}

    stdout = capsys.readouterr().out
    assert "train" in stdout and "val" in stdout and "test" in stdout
    assert "patients" in stdout and "images" in stdout


def test_set_seed_reproducibility() -> None:
    set_seed(99)
    r1 = random.random()
    n1 = np.random.rand(4)
    t1 = torch.rand(4)

    set_seed(99)
    r2 = random.random()
    n2 = np.random.rand(4)
    t2 = torch.rand(4)

    assert r1 == r2
    np.testing.assert_array_equal(n1, n2)
    assert torch.equal(t1, t2)

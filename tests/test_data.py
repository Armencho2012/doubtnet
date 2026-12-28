"""Unit tests for DoubtNet data preprocessing, Figshare .mat parsing, leakage audit, and splitting."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.io
import torch

from src.data.dataset import BrainTumorDataset, compute_class_weights
from src.data.make_split import check_no_patient_leakage, make_patient_split
from src.data.make_subset import create_balanced_subset
from src.data.prepare_figshare import (
    find_cross_patient_duplicates,
    generate_synthetic_dataset,
    load_figshare_mat,
    prepare_figshare_dataset,
)
from src.data.preprocess import letterbox_pad, robust_intensity_normalize, slice_to_tensor


def test_robust_intensity_normalize_handles_outliers_and_constants() -> None:
    arr = np.linspace(10.0, 100.0, 100, dtype=np.float32).reshape(10, 10)
    arr[0, 0] = 50000.0  # scanner hot-pixel outlier
    normed = robust_intensity_normalize(arr, low_pct=1.0, high_pct=99.0, zscore=True)
    assert normed.shape == (10, 10)
    assert np.isfinite(normed).all()
    assert abs(float(normed.mean())) < 1e-4

    blank = np.full((8, 8), 42.0, dtype=np.float32)
    blank_norm = robust_intensity_normalize(blank)
    assert np.all(blank_norm == 0.0)


def test_letterbox_pad_preserves_aspect_ratio_and_mask() -> None:
    img = np.ones((100, 200), dtype=np.float32)
    padded = letterbox_pad(img, target_size=64, fill_value=0.0, is_mask=False)
    assert padded.shape == (64, 64)
    # Top and bottom padding bars should be zeros while middle strip is 1.0
    assert float(padded[0, 32]) == 0.0
    assert float(padded[32, 32]) == pytest.approx(1.0)
    assert float(padded[-1, 32]) == 0.0

    mask = np.zeros((100, 200), dtype=np.uint8)
    mask[40:60, 80:120] = 1
    mask_pad = letterbox_pad(mask, target_size=64, is_mask=True)
    assert set(np.unique(mask_pad)).issubset({0, 1})
    assert mask_pad.sum() > 0


def test_load_figshare_mat_v73_hdf5_and_v7(tmp_path: Path) -> None:
    img = np.arange(12 * 16, dtype=np.float32).reshape(12, 16)
    mask = np.zeros((12, 16), dtype=np.uint8)
    mask[3:6, 4:8] = 1

    # 1. Synthetic MATLAB v7.3 HDF5 file (arrays stored transposed; PID as uint16 codes)
    h5_path = tmp_path / "sample_h5.mat"
    with h5py.File(h5_path, "w") as f:
        g = f.create_group("cjdata")
        g.create_dataset("image", data=img.T)
        g.create_dataset("tumorMask", data=mask.T)
        g.create_dataset("label", data=np.array([[2]], dtype=np.float64))  # glioma
        g.create_dataset("PID", data=np.array([[ord(c)] for c in "P901"], dtype=np.uint16))

    s1 = load_figshare_mat(h5_path)
    assert s1.label == "glioma"
    assert s1.pid == "P901"
    assert s1.image.shape == (12, 16)
    assert np.allclose(s1.image, img)
    assert s1.mask is not None and np.array_equal(s1.mask, mask)

    # 2. Synthetic MATLAB v5/v7 file via scipy.io.savemat
    mat_path = tmp_path / "sample_v7.mat"
    scipy.io.savemat(
        mat_path,
        {
            "cjdata": {
                "image": img,
                "tumorMask": mask,
                "label": 1,  # meningioma
                "PID": "P902",
            }
        },
    )
    s2 = load_figshare_mat(mat_path)
    assert s2.label == "meningioma"
    assert s2.pid == "P902"
    assert s2.image.shape == (12, 16)


def test_prepare_figshare_and_duplicate_audit(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    rng = np.random.default_rng(1)
    shared_slice = rng.uniform(0, 255, size=(32, 32)).astype(np.float32)
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[8:16, 8:16] = 1

    # Write two different patients with the exact same slice to verify duplicate detection
    for idx, (pid, lbl) in enumerate([("PA", 1), ("PB", 1), ("PC", 2), ("PD", 3)]):
        arr = shared_slice if pid in ("PA", "PB") else rng.uniform(0, 255, size=(32, 32)).astype(np.float32)
        with h5py.File(raw_dir / f"{idx}.mat", "w") as f:
            g = f.create_group("cjdata")
            g.create_dataset("image", data=arr.T)
            g.create_dataset("tumorMask", data=mask.T)
            g.create_dataset("label", data=np.array([[lbl]]))
            g.create_dataset("PID", data=np.array([[ord(c)] for c in pid], dtype=np.uint16))

    proc_dir = tmp_path / "processed"
    meta_out = proc_dir / "metadata.csv"
    audit_out = tmp_path / "data_audit.json"
    df = prepare_figshare_dataset(raw_dir, proc_dir, meta_out, audit_out, target_size=32)

    assert len(df) == 4
    assert meta_out.exists() and audit_out.exists()
    audit = json.loads(audit_out.read_text(encoding="utf-8"))
    assert audit["duplicate_audit"]["exact_duplicate_count"] == 1
    assert audit["duplicate_audit"]["near_duplicate_count"] >= 1


def test_stratified_group_split_and_dataset(tmp_path: Path) -> None:
    proc_dir = tmp_path / "processed"
    meta_out = proc_dir / "metadata.csv"
    audit_out = tmp_path / "data_audit.json"
    df = generate_synthetic_dataset(
        out_dir=proc_dir,
        metadata_out=meta_out,
        audit_out=audit_out,
        patients_per_class=10,
        slices_per_patient=2,
        image_size=48,
        seed=42,
    )

    split_df = make_patient_split(df, seed=42, method="stratified_group")
    check_no_patient_leakage(split_df)

    # StratifiedGroupKFold should preserve all 3 classes in train, val, and test
    for split_name in ("train", "val", "test"):
        classes_present = set(split_df.loc[split_df["split"] == split_name, "label"])
        assert classes_present == {"glioma", "meningioma", "pituitary"}

    split_csv = tmp_path / "split.csv"
    split_df.to_csv(split_csv, index=False)

    weights = compute_class_weights(split_csv, num_classes=3)
    assert weights.shape == (3,)
    assert torch.all(weights > 0)

    val_ds = BrainTumorDataset(
        split_csv=split_csv,
        data_root=proc_dir,
        split="val",
        image_size=64,
        augment=False,
    )
    img_t, label_id, meta = val_ds[0]
    assert img_t.shape == (3, 64, 64)
    assert label_id in (0, 1, 2)
    assert meta["has_mask"] is True
    assert meta["mask"].shape == (1, 64, 64)

    t_direct = slice_to_tensor(np.ones((40, 60), dtype=np.float32), target_size=64)
    assert t_direct.shape == (3, 64, 64)


def test_create_balanced_subset_preserves_classes_and_budget(tmp_path: Path) -> None:
    proc_dir = tmp_path / "processed"
    meta_out = proc_dir / "metadata.csv"
    audit_out = tmp_path / "data_audit.json"
    generate_synthetic_dataset(
        out_dir=proc_dir,
        metadata_out=meta_out,
        audit_out=audit_out,
        patients_per_class=6,
        slices_per_patient=2,
        image_size=48,
        seed=42,
    )
    sub_dir = tmp_path / "subset"
    split_df = create_balanced_subset(
        metadata_csv=meta_out,
        data_root=proc_dir,
        out_dir=sub_dir,
        max_mb=0.05,  # tight cap to ensure round-robin budget logic executes
        seed=42,
    )
    check_no_patient_leakage(split_df)
    counts = split_df.groupby("label")["pid"].nunique().to_dict()
    assert len(counts) == 3
    assert len(set(counts.values())) == 1  # equal patient count per class
    assert (sub_dir / "split.csv").exists()


def test_foreground_only_normalization_and_domain_shift_train_only(tmp_path: Path) -> None:
    # Dark-background image (80% zeros, 20% foreground in [100, 200])
    img = np.zeros((48, 48), dtype=np.float32)
    img[16:32, 16:32] = np.linspace(100.0, 200.0, 256, dtype=np.float32).reshape(16, 16)

    bg_included = robust_intensity_normalize(img, zscore=False, foreground_only=False)
    fg_only = robust_intensity_normalize(img, zscore=False, foreground_only=True)
    # With background included, lo=0 so min foreground stays >= 0.5; foreground-only stretches min to 0.0
    assert float(bg_included[16, 16]) > 0.45
    assert float(fg_only[16, 16]) < 0.05
    assert float(fg_only[0, 0]) == 0.0

    proc_dir = tmp_path / "processed"
    meta_out = proc_dir / "metadata.csv"
    audit_out = tmp_path / "data_audit.json"
    df = generate_synthetic_dataset(
        out_dir=proc_dir,
        metadata_out=meta_out,
        audit_out=audit_out,
        patients_per_class=6,
        slices_per_patient=2,
        image_size=48,
        seed=7,
    )
    split_df = make_patient_split(df, seed=7, method="stratified_group")
    split_csv = tmp_path / "split.csv"
    split_df.to_csv(split_csv, index=False)

    train_ds = BrainTumorDataset(
        split_csv=split_csv,
        data_root=proc_dir,
        split="train",
        image_size=64,
        augment=True,
        foreground_only=True,
        augment_profile="domain_shift",
    )
    val_ds = BrainTumorDataset(
        split_csv=split_csv,
        data_root=proc_dir,
        split="val",
        image_size=64,
        augment=True,  # must still stay disabled on val
        foreground_only=True,
        augment_profile="domain_shift",
    )
    t1, _, _ = train_ds[0]
    t2, _, _ = train_ds[0]
    assert t1.shape == (3, 64, 64)
    assert not torch.allclose(t1, t2)

    v1, _, _ = val_ds[0]
    v2, _, _ = val_ds[0]
    assert torch.allclose(v1, v2)


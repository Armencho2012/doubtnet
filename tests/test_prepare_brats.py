"""Synthetic unit tests for src/data/prepare_brats.py (no real NIfTI or nibabel install needed)."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

from src.data.prepare_brats import prepare_brats_dir


class _FakeNiftiImage:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr
        self.shape = arr.shape
        self.affine = np.eye(4, dtype=np.float64)

    def get_fdata(self, dtype: np.dtype | None = None) -> np.ndarray:
        return self._arr.astype(dtype) if dtype is not None else self._arr


def test_prepare_brats_three_planes_mask_alignment_and_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Build a synthetic 3D volume (40, 48, 36) with a bright tumor block matching seg
    vol = np.full((40, 48, 36), 50.0, dtype=np.float32)
    seg = np.zeros((40, 48, 36), dtype=np.uint8)
    seg[12:22, 16:28, 14:24] = 1
    vol[seg > 0] = 220.0

    case_dir = tmp_path / "brats_raw" / "BraTS-GLI-00001-000"
    case_dir.mkdir(parents=True)
    t1c_path = case_dir / "BraTS-GLI-00001-000-t1c.nii.gz"
    seg_path = case_dir / "BraTS-GLI-00001-000-seg.nii.gz"
    t1c_path.write_bytes(b"fake")
    seg_path.write_bytes(b"fake")

    fake_nib = types.SimpleNamespace(
        load=lambda p: _FakeNiftiImage(seg if "seg" in str(p) else vol),
        aff2axcodes=lambda affine: ("R", "A", "S"),
        as_closest_canonical=lambda image: image,
    )
    monkeypatch.setitem(sys.modules, "nibabel", fake_nib)

    out_dir = tmp_path / "out"
    df = prepare_brats_dir(
        brats_root=tmp_path / "brats_raw",
        label="glioma",
        out_dir=out_dir,
        target_size=64,
        max_slices_per_plane=2,
        delete_nii=True,
    )

    # All 3 planes extracted, 2 slices each = 6 rows
    assert len(df) == 6
    assert set(df["plane"].unique()) == {"axial", "coronal", "sagittal"}

    # Every image & mask output exists and mask is non-empty
    for _, row in df.iterrows():
        assert (out_dir / row["image"]).exists()
        assert (out_dir / row["mask_path"]).exists()
        assert row["tumor_area_frac"] > 0.0

    # Original fake NIfTI files deleted only after outputs were written
    assert not t1c_path.exists()
    assert not seg_path.exists()

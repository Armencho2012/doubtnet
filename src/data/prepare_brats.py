"""BraTS 2023 (GLI & MEN) T1c slice extractor and Figshare perceptual-hash leakage check.

Designed to run on Kaggle/Colab (not the local laptop) so large 3D NIfTI volumes
are processed one patient at a time and deleted immediately if --delete-nii is set.

Expected BraTS filenames inside each case folder:
  - *t1c.nii.gz  (T1-weighted contrast-enhanced)
  - *seg.nii.gz  (tumor segmentation mask)
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import zipfile
from pathlib import Path
from pathlib import PurePosixPath
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
from PIL import Image

from src.data.preprocess import (
    array_to_uint8,
    compute_image_hashes,
    letterbox_pad,
    robust_intensity_normalize,
)

PLANES = ("axial", "coronal", "sagittal")


def load_canonical_case(t1c_path: Path, seg_path: Path) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], tuple[str, ...]]:
    """Load a matched T1c/seg pair in canonical RAS voxel orientation."""
    import nibabel as nib  # imported lazily so local CPU env doesn't require nibabel

    t1_img = nib.load(str(t1c_path))
    seg_img = nib.load(str(seg_path))
    if t1_img.shape != seg_img.shape:
        raise ValueError(f"Shape mismatch: T1c {t1_img.shape} vs seg {seg_img.shape}")
    if not np.allclose(t1_img.affine, seg_img.affine, atol=1e-5):
        raise ValueError("T1c/seg affine mismatch")

    raw_codes = tuple(str(code) for code in nib.aff2axcodes(t1_img.affine))
    canonical_t1 = nib.as_closest_canonical(t1_img)
    canonical_seg = nib.as_closest_canonical(seg_img)
    if canonical_t1.shape != canonical_seg.shape:
        raise ValueError(
            f"Canonical shape mismatch: T1c {canonical_t1.shape} vs seg {canonical_seg.shape}"
        )
    if not np.allclose(canonical_t1.affine, canonical_seg.affine, atol=1e-5):
        raise ValueError("Canonical T1c/seg affine mismatch")

    volume = np.asarray(canonical_t1.get_fdata(dtype=np.float32), dtype=np.float32)
    mask = np.asarray(canonical_seg.get_fdata(dtype=np.float32) > 0, dtype=bool)
    canonical_codes = tuple(str(code) for code in nib.aff2axcodes(canonical_t1.affine))
    if volume.ndim != 3 or mask.ndim != 3:
        raise ValueError(f"Expected 3D T1c/seg volumes, got {volume.shape} and {mask.shape}")
    if not np.isfinite(volume).all():
        raise ValueError("T1c volume contains non-finite values")
    return volume, mask, raw_codes, canonical_codes


def orient_plane_slice(
    image_slice: np.ndarray, mask_slice: np.ndarray, plane: str
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate each canonical-RAS slice and mask together for display/model input."""
    if plane not in PLANES:
        raise ValueError(f"Unsupported plane {plane!r}; expected one of {PLANES}")
    if image_slice.shape != mask_slice.shape or image_slice.ndim != 2:
        raise ValueError(
            f"Image/mask slice mismatch for {plane}: {image_slice.shape} vs {mask_slice.shape}"
        )
    image_slice = np.rot90(image_slice, k=1)
    mask_slice = np.rot90(mask_slice, k=1)
    if plane == "sagittal":
        image_slice = np.fliplr(image_slice)
        mask_slice = np.fliplr(mask_slice)
    return np.ascontiguousarray(image_slice), np.ascontiguousarray(mask_slice)


def _extract_case_slices(
    t1c_path: Path,
    seg_path: Path,
    label: str,
    case_id: str,
    out_dir: Path,
    target_size: int = 224,
    min_tumor_pixels: int = 25,
    max_slices_per_plane: int = 3,
    planes: Sequence[str] = PLANES,
    save_masks: bool = True,
) -> List[Dict[str, Any]]:
    """Extract top tumor-containing T1c slices per plane from one 3D NIfTI case."""
    try:
        vol, seg, _, _ = load_canonical_case(t1c_path, seg_path)
    except ValueError as exc:
        raise ValueError(f"Invalid NIfTI pair for {case_id}: {exc}") from exc

    rows: List[Dict[str, Any]] = []
    for plane in planes:
        axis = {"axial": 2, "coronal": 1, "sagittal": 0}[plane]
        areas = seg.sum(axis=tuple(i for i in range(3) if i != axis))
        candidates = np.where(areas >= min_tumor_pixels)[0]
        if len(candidates) == 0:
            continue
        # Pick evenly spaced tumor-containing indices prioritized around the largest slice
        ranked = candidates[np.argsort(-areas[candidates])][:max_slices_per_plane]
        for idx in sorted(int(i) for i in ranked):
            img_2d, mask_2d = orient_plane_slice(
                np.take(vol, idx, axis=axis),
                np.take(seg, idx, axis=axis),
                plane,
            )

            img_u8 = array_to_uint8(img_2d)
            img_lb = letterbox_pad(
                robust_intensity_normalize(img_2d, zscore=False),
                target_size=target_size,
                fill_value=0.0,
                is_mask=False,
            )
            img_lb_u8 = np.clip(np.round(img_lb * 255.0), 0, 255).astype(np.uint8)
            mask_lb = letterbox_pad(mask_2d, target_size=target_size, is_mask=True)

            stem = f"{label}_{case_id}_{plane}_{idx:03d}"
            img_rel = f"images/{stem}.png"
            mask_rel = f"masks/{stem}_mask.png"
            Image.fromarray(img_lb_u8, mode="L").save(out_dir / img_rel)
            if save_masks:
                Image.fromarray(mask_lb * 255, mode="L").save(out_dir / mask_rel)

            md5_hex, phash_hex = compute_image_hashes(img_u8)
            rows.append(
                {
                    "image": img_rel,
                    "mask_path": mask_rel if save_masks else "",
                    "label": label,
                    "pid": case_id,
                    "plane": plane,
                    "slice_idx": idx,
                    "md5": md5_hex,
                    "phash": phash_hex,
                    "tumor_area_frac": float(mask_lb.mean()),
                }
            )
    return rows


def check_figshare_brats_leakage(
    figshare_meta_csv: Path,
    brats_df: pd.DataFrame,
    out_json: Path,
    max_phash_distance: int = 4,
) -> Dict[str, Any]:
    """Compare perceptual hashes (pHash) and MD5 between Figshare and BraTS slices."""
    fig_df = pd.read_csv(figshare_meta_csv)
    fig_md5 = set(fig_df["md5"].astype(str))
    exact_overlap = brats_df[brats_df["md5"].astype(str).isin(fig_md5)]

    fig_values = np.fromiter((int(str(h), 16) for h in fig_df["phash"]), dtype=np.uint64)
    brats_values = np.fromiter((int(str(h), 16) for h in brats_df["phash"]), dtype=np.uint64)
    bit_count = np.fromiter((i.bit_count() for i in range(256)), dtype=np.uint8)
    near_match_count = 0
    near_matches: List[Dict[str, Any]] = []
    fig_images = fig_df["image"].astype(str).to_numpy()
    brats_images = brats_df["image"].astype(str).to_numpy()
    # Compare in small vectorized blocks: much faster than tens of millions of
    # Python-level imagehash subtraction calls, with bounded temporary memory.
    block_size = 128
    for start in range(0, len(brats_values), block_size):
        stop = min(start + block_size, len(brats_values))
        xor = np.bitwise_xor(brats_values[start:stop, None], fig_values[None, :])
        distances = bit_count[xor.view(np.uint8).reshape(stop - start, len(fig_values), 8)].sum(axis=2)
        for bi, fi in np.argwhere(distances <= max_phash_distance):
            near_match_count += 1
            if len(near_matches) < 200:
                near_matches.append(
                    {
                        "brats_image": str(brats_images[start + int(bi)]),
                        "figshare_image": str(fig_images[int(fi)]),
                        "phash_distance": int(distances[bi, fi]),
                    }
                )

    report = {
        "figshare_count": int(len(fig_df)),
        "brats_count": int(len(brats_df)),
        "exact_md5_overlaps": int(len(exact_overlap)),
        "near_phash_overlaps": near_match_count,
        "max_phash_distance": max_phash_distance,
        "matches": near_matches[:200],
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def prepare_brats_dir(
    brats_root: Path,
    label: str,
    out_dir: Path,
    target_size: int = 224,
    max_slices_per_plane: int = 3,
    delete_nii: bool = False,
) -> pd.DataFrame:
    """Process all case folders under brats_root (one label: 'glioma' or 'meningioma')."""
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "masks").mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    for case_dir in sorted(p for p in brats_root.iterdir() if p.is_dir()):
        t1c_hits = sorted(case_dir.glob("*t1c.nii*"))
        seg_hits = sorted(case_dir.glob("*seg.nii*"))
        if not t1c_hits or not seg_hits:
            continue
        rows.extend(
            _extract_case_slices(
                t1c_path=t1c_hits[0],
                seg_path=seg_hits[0],
                label=label,
                case_id=case_dir.name,
                out_dir=out_dir,
                target_size=target_size,
                max_slices_per_plane=max_slices_per_plane,
            )
        )
        if delete_nii:
            for nii in list(t1c_hits) + list(seg_hits):
                nii.unlink(missing_ok=True)

    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / f"brats_{label}_metadata.csv"
    df.to_csv(meta_path, index=False)
    return df


def prepare_brats_zip(
    zip_path: Path,
    label: str,
    out_dir: Path,
    target_size: int = 224,
    max_slices_per_plane: int = 3,
) -> pd.DataFrame:
    """Process one case at a time from a BraTS archive to cap temporary disk use.

    The outer archive stays in place, but only one case's T1c and segmentation
    files are expanded at once. This avoids extracting thousands of NIfTI files
    beside already-prepared PNG slices on disk-limited Kaggle workers.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "masks").mkdir(parents=True, exist_ok=True)

    case_files: Dict[str, Dict[str, str]] = {}
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.namelist():
            if member.endswith("/"):
                continue
            filename = PurePosixPath(member).name.lower()
            kind = None
            if filename.endswith(("t1c.nii.gz", "t1c.nii")):
                kind = "t1c"
            elif filename.endswith(("seg.nii.gz", "seg.nii")):
                kind = "seg"
            if kind is not None:
                case_key = str(PurePosixPath(member).parent)
                case_files.setdefault(case_key, {})[kind] = member

        complete_cases = [
            (case_key, files)
            for case_key, files in sorted(case_files.items())
            if "t1c" in files and "seg" in files
        ]
        if not complete_cases:
            raise ValueError(f"No paired T1c/seg cases found in {zip_path}")

        rows: List[Dict[str, Any]] = []
        with tempfile.TemporaryDirectory(prefix=f"brats_{label}_", dir=out_dir.parent) as temp_name:
            temp_root = Path(temp_name)
            for case_index, (case_key, files) in enumerate(complete_cases, start=1):
                case_id = PurePosixPath(case_key).name
                case_tmp = temp_root / f"case_{case_index:05d}"
                case_tmp.mkdir()
                paths: Dict[str, Path] = {}
                for kind in ("t1c", "seg"):
                    member = files[kind]
                    case_file = case_tmp / PurePosixPath(member).name
                    with archive.open(member) as source, case_file.open("wb") as destination:
                        shutil.copyfileobj(source, destination, length=1024 * 1024)
                    paths[kind] = case_file

                rows.extend(
                    _extract_case_slices(
                        t1c_path=paths["t1c"],
                        seg_path=paths["seg"],
                        label=label,
                        case_id=case_id,
                        out_dir=out_dir,
                        target_size=target_size,
                        max_slices_per_plane=max_slices_per_plane,
                        save_masks=False,
                    )
                )
                shutil.rmtree(case_tmp)
                if case_index % 50 == 0 or case_index == len(complete_cases):
                    print(f"{label}: processed {case_index}/{len(complete_cases)} cases")

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"No tumor-containing slices extracted from {zip_path}")
    df.to_csv(out_dir / f"brats_{label}_metadata.csv", index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract BraTS 2023 T1c slices (cloud use).")
    parser.add_argument("--brats-root", type=Path, required=True)
    parser.add_argument("--label", choices=("glioma", "meningioma"), required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("data/brats_processed"))
    parser.add_argument("--target-size", type=int, default=224)
    parser.add_argument("--max-slices-per-plane", type=int, default=3)
    parser.add_argument("--delete-nii", action="store_true")
    parser.add_argument("--figshare-metadata", type=Path, default=None)
    parser.add_argument(
        "--leakage-out", type=Path, default=Path("results/tables/brats_figshare_leakage.json")
    )
    args = parser.parse_args()

    df = prepare_brats_dir(
        brats_root=args.brats_root,
        label=args.label,
        out_dir=args.out_dir,
        target_size=args.target_size,
        max_slices_per_plane=args.max_slices_per_plane,
        delete_nii=args.delete_nii,
    )
    print(f"Extracted {len(df)} slices from {df['pid'].nunique() if not df.empty else 0} cases.")

    if args.figshare_metadata is not None and not df.empty:
        rep = check_figshare_brats_leakage(args.figshare_metadata, df, args.leakage_out)
        print(
            f"Leakage audit vs Figshare: {rep['exact_md5_overlaps']} exact MD5, "
            f"{rep['near_phash_overlaps']} near pHash overlaps."
        )


if __name__ == "__main__":
    main()

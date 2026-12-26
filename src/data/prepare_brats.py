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
from pathlib import Path
from typing import Any, Dict, List, Sequence

import imagehash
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
) -> List[Dict[str, Any]]:
    """Extract top tumor-containing T1c slices per plane from one 3D NIfTI case."""
    import nibabel as nib  # imported lazily so local CPU env doesn't require nibabel

    vol = np.asarray(nib.load(str(t1c_path)).get_fdata(), dtype=np.float32)
    seg = np.asarray(nib.load(str(seg_path)).get_fdata(), dtype=np.uint8) > 0
    if vol.shape != seg.shape:
        raise ValueError(f"Shape mismatch for {case_id}: {vol.shape} vs {seg.shape}")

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
            img_2d = np.take(vol, idx, axis=axis)
            mask_2d = np.take(seg, idx, axis=axis).astype(np.uint8)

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
            Image.fromarray(mask_lb * 255, mode="L").save(out_dir / mask_rel)

            md5_hex, phash_hex = compute_image_hashes(img_u8)
            rows.append(
                {
                    "image": img_rel,
                    "mask_path": mask_rel,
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

    fig_hashes = [imagehash.hex_to_hash(h) for h in fig_df["phash"]]
    brats_hashes = [imagehash.hex_to_hash(h) for h in brats_df["phash"]]
    near_matches: List[Dict[str, Any]] = []
    for bi, bh in enumerate(brats_hashes):
        for fi, fh in enumerate(fig_hashes):
            dist = int(bh - fh)
            if dist <= max_phash_distance:
                near_matches.append(
                    {
                        "brats_image": str(brats_df.iloc[bi]["image"]),
                        "figshare_image": str(fig_df.iloc[fi]["image"]),
                        "phash_distance": dist,
                    }
                )

    report = {
        "figshare_count": int(len(fig_df)),
        "brats_count": int(len(brats_df)),
        "exact_md5_overlaps": int(len(exact_overlap)),
        "near_phash_overlaps": int(len(near_matches)),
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

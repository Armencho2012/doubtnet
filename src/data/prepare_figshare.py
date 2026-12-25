"""Automated Figshare .mat ingestion, leakage audit, and data report generation.

Supports both MATLAB v7 (.mat via scipy.io.loadmat) and MATLAB v7.3 HDF5 (.mat via h5py).
Can also generate a synthetic dataset (--synthetic) for end-to-end smoke testing without
downloading any real patient data.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import h5py
import imagehash
import numpy as np
import pandas as pd
import scipy.io
from PIL import Image

from src.data.preprocess import (
    array_to_uint8,
    compute_image_hashes,
    letterbox_pad,
    robust_intensity_normalize,
)

CLASS_NAMES = ("glioma", "meningioma", "pituitary")
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}
FIGSHARE_LABEL_MAP = {1: "meningioma", 2: "glioma", 3: "pituitary"}
FIGSHARE_ARTICLE_ID = 1512427


@dataclass
class MatSample:
    """Parsed contents of a single Figshare cjdata .mat file."""

    image: np.ndarray
    mask: np.ndarray | None
    label: str
    pid: str


def _decode_h5_pid(raw_pid: Any) -> str:
    arr = np.asarray(raw_pid).squeeze()
    if arr.dtype.kind in ("U", "S"):
        return "".join(str(x) for x in arr.flat).strip("\x00 ")
    if np.issubdtype(arr.dtype, np.integer):
        return "".join(chr(int(c)) for c in arr.flat if int(c) > 0).strip()
    return str(arr.item() if arr.ndim == 0 else arr).strip()


def load_figshare_mat(mat_path: Path) -> MatSample:
    """Read a Figshare cjdata .mat file (MATLAB v7.3 HDF5 or legacy v7)."""
    try:
        with h5py.File(mat_path, "r") as f:
            cj = f["cjdata"]
            raw_label = int(np.asarray(cj["label"]).squeeze())
            if raw_label not in FIGSHARE_LABEL_MAP:
                raise ValueError(f"Unknown Figshare label {raw_label} in {mat_path}")
            # MATLAB HDF5 stores arrays transposed compared to NumPy row-major
            image = np.asarray(cj["image"], dtype=np.float32).T
            mask = np.asarray(cj["tumorMask"], dtype=np.uint8).T if "tumorMask" in cj else None
            pid = _decode_h5_pid(cj["PID"])
            return MatSample(
                image=image,
                mask=mask,
                label=FIGSHARE_LABEL_MAP[raw_label],
                pid=pid,
            )
    except OSError:
        # Fallback for MATLAB v5/v7 non-HDF5 .mat files (useful for scipy.io tests too)
        mat = scipy.io.loadmat(mat_path, squeeze_me=True, struct_as_record=False)
        cj = mat["cjdata"]
        raw_label = int(cj.label if hasattr(cj, "label") else cj["label"])
        if raw_label not in FIGSHARE_LABEL_MAP:
            raise ValueError(f"Unknown Figshare label {raw_label} in {mat_path}")
        image = np.asarray(cj.image if hasattr(cj, "image") else cj["image"], dtype=np.float32)
        raw_mask = cj.tumorMask if hasattr(cj, "tumorMask") else cj.get("tumorMask")
        mask = np.asarray(raw_mask, dtype=np.uint8) if raw_mask is not None else None
        raw_pid = cj.PID if hasattr(cj, "PID") else cj["PID"]
        pid = str(raw_pid).strip()
        return MatSample(
            image=image,
            mask=mask,
            label=FIGSHARE_LABEL_MAP[raw_label],
            pid=pid,
        )


def download_figshare(raw_dir: Path, article_id: int = FIGSHARE_ARTICLE_ID) -> list[Path]:
    """Download Figshare dataset zip archives via the official Figshare v2 API.

    Note: Per AGENTS.md Rule 8, only invoke after confirming required approvals.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    api_url = f"https://api.figshare.com/v2/articles/{article_id}"
    req = urllib.request.Request(api_url, headers={"User-Agent": "DoubtNet/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        info = json.loads(resp.read().decode("utf-8"))

    downloaded: list[Path] = []
    for fmeta in info.get("files", []):
        name = fmeta["name"]
        url = fmeta["download_url"]
        dest = raw_dir / name
        if not dest.exists():
            urllib.request.urlretrieve(url, dest)
        downloaded.append(dest)
        if dest.suffix == ".zip":
            with zipfile.ZipFile(dest, "r") as zf:
                zf.extractall(raw_dir / dest.stem)
    return downloaded


def find_cross_patient_duplicates(
    df: pd.DataFrame, max_phash_distance: int = 4
) -> Dict[str, Any]:
    """Audit exact MD5 and perceptual pHash collisions between distinct patient IDs."""
    exact_dups: list[dict[str, Any]] = []
    for md5_val, group in df.groupby("md5"):
        pids = sorted(group["pid"].astype(str).unique())
        if len(pids) > 1:
            exact_dups.append({"md5": md5_val, "pids": pids, "images": group["image"].tolist()})

    hashes = [imagehash.hex_to_hash(h) for h in df["phash"]]
    pids = df["pid"].astype(str).tolist()
    img_names = df["image"].tolist()
    near_dups: list[dict[str, Any]] = []

    n = len(df)
    for i in range(n):
        for j in range(i + 1, n):
            if pids[i] == pids[j]:
                continue
            dist = int(hashes[i] - hashes[j])
            if dist <= max_phash_distance:
                near_dups.append(
                    {
                        "image_a": img_names[i],
                        "pid_a": pids[i],
                        "image_b": img_names[j],
                        "pid_b": pids[j],
                        "phash_distance": dist,
                    }
                )

    return {
        "exact_cross_patient_duplicates": exact_dups,
        "near_cross_patient_duplicates": near_dups,
        "exact_duplicate_count": len(exact_dups),
        "near_duplicate_count": len(near_dups),
        "max_phash_distance": max_phash_distance,
    }


def build_data_audit(df: pd.DataFrame, max_phash_distance: int = 4) -> Dict[str, Any]:
    """Summarize class counts, patient slice counts, intensity stats, and duplicate audit."""
    slices_per_patient = df.groupby("pid").size()
    dup_report = find_cross_patient_duplicates(df, max_phash_distance=max_phash_distance)
    return {
        "num_images": int(len(df)),
        "num_patients": int(df["pid"].astype(str).nunique()),
        "class_image_counts": {k: int(v) for k, v in df["label"].value_counts().items()},
        "class_patient_counts": {
            k: int(v) for k, v in df.groupby("label")["pid"].nunique().items()
        },
        "slices_per_patient": {
            "min": int(slices_per_patient.min()),
            "median": float(slices_per_patient.median()),
            "max": int(slices_per_patient.max()),
        },
        "mean_intensity_avg": float(df["mean_intensity"].mean()),
        "tumor_area_frac_avg": float(df["tumor_area_frac"].mean()),
        "duplicate_audit": dup_report,
    }


def extract_local_zips(raw_dir: Path) -> list[Path]:
    """Extract any .zip archives in raw_dir (including inner zips from Figshare 'Download all')."""
    extracted: list[Path] = []
    # Pass 1: top-level archives; Pass 2: inner archives if 'Download all' wrapped them
    for _pass in range(2):
        found_new = False
        for zpath in sorted(raw_dir.rglob("*.zip")):
            dest_dir = zpath.parent / zpath.stem
            if not dest_dir.exists() or not any(dest_dir.iterdir()):
                dest_dir.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(zpath, "r") as zf:
                    zf.extractall(dest_dir)
                extracted.append(dest_dir)
                found_new = True
        if not found_new:
            break
    return extracted


def prepare_figshare_dataset(
    raw_dir: Path,
    processed_dir: Path,
    metadata_out: Path,
    audit_out: Path,
    target_size: int = 224,
) -> pd.DataFrame:
    """Parse all .mat files in raw_dir (extracting local .zips first), preprocess to PNGs."""
    extract_local_zips(raw_dir)
    mat_files = sorted(
        p for p in raw_dir.rglob("*.mat") if p.name.lower() != "cvind.mat"
    )
    if not mat_files:
        raise FileNotFoundError(f"No .mat files found under {raw_dir}")

    img_dir = processed_dir / "images"
    mask_dir = processed_dir / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    for idx, mat_path in enumerate(mat_files):
        sample = load_figshare_mat(mat_path)
        img_uint8 = array_to_uint8(sample.image)
        img_lb = letterbox_pad(
            robust_intensity_normalize(sample.image, zscore=False),
            target_size=target_size,
            fill_value=0.0,
            is_mask=False,
        )
        img_lb_u8 = np.clip(np.round(img_lb * 255.0), 0, 255).astype(np.uint8)

        stem = f"{sample.label}_{sample.pid}_{mat_path.stem}_{idx:04d}"
        img_rel = f"images/{stem}.png"
        Image.fromarray(img_lb_u8, mode="L").save(processed_dir / img_rel)

        mask_rel = ""
        tumor_frac = 0.0
        if sample.mask is not None:
            mask_lb = letterbox_pad(sample.mask, target_size=target_size, is_mask=True)
            mask_rel = f"masks/{stem}_mask.png"
            Image.fromarray(mask_lb * 255, mode="L").save(processed_dir / mask_rel)
            tumor_frac = float(mask_lb.mean())

        md5_hex, phash_hex = compute_image_hashes(img_uint8)
        rows.append(
            {
                "image": img_rel,
                "mask_path": mask_rel,
                "label": sample.label,
                "label_id": CLASS_TO_ID[sample.label],
                "pid": sample.pid,
                "md5": md5_hex,
                "phash": phash_hex,
                "height": int(sample.image.shape[0]),
                "width": int(sample.image.shape[1]),
                "tumor_area_frac": tumor_frac,
                "mean_intensity": float(np.mean(sample.image)),
                "std_intensity": float(np.std(sample.image)),
            }
        )

    df = pd.DataFrame(rows)
    metadata_out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(metadata_out, index=False)

    audit = build_data_audit(df)
    audit_out.parent.mkdir(parents=True, exist_ok=True)
    audit_out.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return df


def generate_synthetic_dataset(
    out_dir: Path,
    metadata_out: Path,
    audit_out: Path,
    patients_per_class: int = 8,
    slices_per_patient: int = 3,
    image_size: int = 64,
    seed: int = 42,
) -> pd.DataFrame:
    """Create synthetic MRI-like slices + masks for smoke testing (NO real data)."""
    rng = np.random.default_rng(seed)
    img_dir = out_dir / "images"
    mask_dir = out_dir / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    yy, xx = np.ogrid[:image_size, :image_size]
    center = image_size // 2
    brain_mask = ((yy - center) ** 2 + (xx - center) ** 2) <= (image_size * 0.40) ** 2

    pid_num = 1
    for cls in CLASS_NAMES:
        for _ in range(patients_per_class):
            pid = f"SYN_{pid_num:04d}"
            pid_num += 1
            for s in range(slices_per_patient):
                slice_arr = rng.normal(loc=10.0, scale=4.0, size=(image_size, image_size)).astype(
                    np.float32
                )
                slice_arr[brain_mask] += 70.0 + rng.normal(0, 6.0, size=brain_mask.sum())

                # Give each synthetic class a distinct anatomical/intensity pattern
                if cls == "glioma":
                    cy, cx, r = center - 8, center - 8, max(5, image_size // 9)
                    tumor = ((yy - cy) ** 2 + (xx - cx) ** 2) <= r**2
                    slice_arr[tumor] += 130.0
                elif cls == "meningioma":
                    cy, cx, r = center - 12, center + 12, max(5, image_size // 10)
                    tumor = ((yy - cy) ** 2 + (xx - cx) ** 2) <= r**2
                    slice_arr[tumor] += 155.0
                else:  # pituitary
                    cy, cx, r = center + 10, center, max(4, image_size // 11)
                    tumor = ((yy - cy) ** 2 + (xx - cx) ** 2) <= r**2
                    slice_arr[tumor] += 110.0

                slice_arr = np.clip(slice_arr, 0.0, 255.0)
                mask_u8 = tumor.astype(np.uint8)

                stem = f"{cls}_{pid}_{s:02d}"
                img_rel = f"images/{stem}.png"
                mask_rel = f"masks/{stem}_mask.png"

                img_u8 = array_to_uint8(slice_arr)
                Image.fromarray(img_u8, mode="L").save(out_dir / img_rel)
                Image.fromarray(mask_u8 * 255, mode="L").save(out_dir / mask_rel)

                md5_hex, phash_hex = compute_image_hashes(img_u8)
                rows.append(
                    {
                        "image": img_rel,
                        "mask_path": mask_rel,
                        "label": cls,
                        "label_id": CLASS_TO_ID[cls],
                        "pid": pid,
                        "md5": md5_hex,
                        "phash": phash_hex,
                        "height": image_size,
                        "width": image_size,
                        "tumor_area_frac": float(mask_u8.mean()),
                        "mean_intensity": float(slice_arr.mean()),
                        "std_intensity": float(slice_arr.std()),
                    }
                )

    df = pd.DataFrame(rows)
    metadata_out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(metadata_out, index=False)

    audit = build_data_audit(df)
    audit_out.parent.mkdir(parents=True, exist_ok=True)
    audit_out.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return df


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare Figshare or synthetic MRI dataset.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/figshare"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--metadata-out", type=Path, default=Path("data/processed/metadata.csv"))
    parser.add_argument("--audit-out", type=Path, default=Path("results/tables/data_audit.json"))
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--download", action="store_true", help="Download Figshare via API first.")
    parser.add_argument("--synthetic", action="store_true", help="Generate synthetic smoke dataset.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.synthetic:
        df = generate_synthetic_dataset(
            out_dir=args.processed_dir,
            metadata_out=args.metadata_out,
            audit_out=args.audit_out,
            seed=args.seed,
        )
        print(f"Generated synthetic dataset: {len(df)} images, {df['pid'].nunique()} patients")
        return

    if args.download:
        download_figshare(args.raw_dir)

    df = prepare_figshare_dataset(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        metadata_out=args.metadata_out,
        audit_out=args.audit_out,
        target_size=args.image_size,
    )
    print(f"Prepared Figshare dataset: {len(df)} images, {df['pid'].nunique()} patients")


if __name__ == "__main__":
    main()

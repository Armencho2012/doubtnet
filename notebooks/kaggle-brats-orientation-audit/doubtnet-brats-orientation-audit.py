"""CPU-only BraTS orientation preview. Does not train or evaluate a model."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "synapseclient", "nibabel"],
    check=True,
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from kaggle_secrets import UserSecretsClient
import synapseclient


WORK_DIR = Path("/kaggle/working")
INPUT_DIR = Path("/kaggle/input")
LABELS = ("glioma", "meningioma")
DISPLAY_PLANES = (("axial", 2), ("coronal", 1), ("sagittal", 0))
TARGET_CASES = 5


def find_figshare_metadata() -> Path:
    for meta_path in sorted(INPUT_DIR.rglob("metadata.csv")):
        try:
            columns = set(pd.read_csv(meta_path, nrows=1).columns)
        except Exception:
            continue
        if {"image", "mask_path", "label", "pid"}.issubset(columns):
            return meta_path
    raise FileNotFoundError("Figshare metadata.csv with image/mask/label/pid columns not found")


def locate_figshare_file(meta_path: Path, relative_path: str) -> Path:
    rel = Path(relative_path)
    candidates = [meta_path.parent / rel]
    candidates.extend(root / rel for root in INPUT_DIR.iterdir() if root.is_dir())
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    hits = list(INPUT_DIR.rglob(rel.name))
    if hits:
        return hits[0]
    raise FileNotFoundError(f"Figshare sample file is missing: {relative_path}")


def sample_figshare_rows(meta_path: Path) -> dict[str, list[dict[str, str]]]:
    frame = pd.read_csv(meta_path)
    frame["mask_path"] = frame["mask_path"].fillna("").astype(str)
    frame = frame[frame["mask_path"].str.len() > 0].copy()
    samples = {}
    for label in LABELS:
        eligible = (
            frame[frame["label"] == label]
            .sort_values(["pid", "image"])
            .drop_duplicates("pid", keep="first")
        )
        if len(eligible) < TARGET_CASES:
            raise ValueError(f"Need 5 Figshare patients with masks for {label}; found {len(eligible)}")
        chosen = eligible.sample(n=TARGET_CASES, random_state=42).sort_values(["pid", "image"])
        samples[label] = chosen[["pid", "image", "mask_path"]].to_dict("records")
    return samples


def paired_members(archive: zipfile.ZipFile) -> list[tuple[str, dict[str, str]]]:
    cases: dict[str, dict[str, str]] = {}
    for member in archive.namelist():
        if member.endswith("/"):
            continue
        name = PurePosixPath(member).name.lower()
        if name.endswith(("t1c.nii.gz", "t1c.nii")):
            kind = "t1c"
        elif name.endswith(("seg.nii.gz", "seg.nii")):
            kind = "seg"
        else:
            continue
        cases.setdefault(str(PurePosixPath(member).parent), {})[kind] = member
    return [
        (case, pair)
        for case, pair in sorted(cases.items())
        if "t1c" in pair and "seg" in pair
    ]


def normalize_display(image: np.ndarray) -> np.ndarray:
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        return np.zeros(image.shape, dtype=np.float32)
    low, high = np.percentile(finite, (1.0, 99.0))
    if high <= low:
        return np.zeros(image.shape, dtype=np.float32)
    return np.clip((image - low) / (high - low), 0.0, 1.0).astype(np.float32)


def largest_tumor_slice(
    volume: np.ndarray, mask: np.ndarray, axis: int
) -> tuple[np.ndarray, np.ndarray, int]:
    reduce_axes = tuple(i for i in range(3) if i != axis)
    areas = mask.sum(axis=reduce_axes)
    index = int(np.argmax(areas))
    return np.take(volume, index, axis=axis), np.take(mask, index, axis=axis), index


def draw_image_mask(ax, image: np.ndarray, mask: np.ndarray, title: str) -> None:
    ax.imshow(normalize_display(image), cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
    if np.any(mask):
        ax.contour(mask.astype(np.uint8), levels=[0.5], colors=["#ff4545"], linewidths=0.65)
    ax.set_title(title, fontsize=7, pad=2)
    ax.axis("off")


def draw_figshare_reference(ax, meta_path: Path, row: dict[str, str], label: str) -> None:
    image_path = locate_figshare_file(meta_path, row["image"])
    mask_path = locate_figshare_file(meta_path, row["mask_path"])
    from PIL import Image

    with Image.open(image_path) as image_file:
        image = np.asarray(image_file.convert("L"), dtype=np.float32)
    with Image.open(mask_path) as mask_file:
        mask = np.asarray(mask_file.convert("L"), dtype=np.uint8) > 0
    draw_image_mask(ax, image, mask, f"Figshare {label}")


def draw_brats_case(
    axes: np.ndarray,
    archive: zipfile.ZipFile,
    case_key: str,
    pair: dict[str, str],
    label: str,
    figshare_row: dict[str, str],
    meta_path: Path,
    temp_root: Path,
) -> dict:
    case_id = PurePosixPath(case_key).name
    case_dir = temp_root / (label + "_" + case_id)
    case_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for kind in ("t1c", "seg"):
        member = pair[kind]
        destination = case_dir / PurePosixPath(member).name
        with archive.open(member) as source, destination.open("wb") as target:
            shutil.copyfileobj(source, target, length=1024 * 1024)
        paths[kind] = destination

    t1_img = nib.load(str(paths["t1c"]))
    seg_img = nib.load(str(paths["seg"]))
    raw_codes = tuple(str(code) for code in nib.aff2axcodes(t1_img.affine))
    raw_volume = t1_img.get_fdata(dtype=np.float32, caching="unchanged")
    raw_mask = seg_img.get_fdata(dtype=np.float32, caching="unchanged") > 0
    if raw_volume.shape != raw_mask.shape:
        raise ValueError(f"T1c/seg shape mismatch for {case_id}: {raw_volume.shape} vs {raw_mask.shape}")
    if not np.allclose(t1_img.affine, seg_img.affine):
        raise ValueError(f"T1c/seg affine mismatch for {case_id}")
    if not np.any(raw_mask):
        raise ValueError(f"No positive segmentation voxels for {case_id}")

    canonical_t1 = nib.as_closest_canonical(t1_img)
    canonical_seg = nib.as_closest_canonical(seg_img)
    if not np.allclose(canonical_t1.affine, canonical_seg.affine):
        raise ValueError(f"Canonical T1c/seg affine mismatch for {case_id}")
    canonical_volume = canonical_t1.get_fdata(dtype=np.float32, caching="unchanged")
    canonical_mask = canonical_seg.get_fdata(dtype=np.float32, caching="unchanged") > 0

    draw_figshare_reference(axes[0], meta_path, figshare_row, label)
    for col, (plane, axis) in enumerate(DISPLAY_PLANES, start=1):
        image_slice, mask_slice, index = largest_tumor_slice(raw_volume, raw_mask, axis)
        draw_image_mask(axes[col], image_slice, mask_slice, f"Raw {plane} · axis {axis} · {index}")
    for col, (plane, axis) in enumerate(DISPLAY_PLANES, start=4):
        image_slice, mask_slice, index = largest_tumor_slice(canonical_volume, canonical_mask, axis)
        draw_image_mask(axes[col], image_slice, mask_slice, f"RAS {plane} · axis {axis} · {index}")

    shutil.rmtree(case_dir, ignore_errors=True)
    return {
        "label": label,
        "case_id": case_id,
        "figshare_pid": str(figshare_row["pid"]),
        "figshare_image": str(figshare_row["image"]),
        "raw_affine_axcodes": raw_codes,
        "canonical_affine_axcodes": tuple(str(code) for code in nib.aff2axcodes(canonical_t1.affine)),
        "raw_shape": tuple(int(x) for x in raw_volume.shape),
        "canonical_shape": tuple(int(x) for x in canonical_volume.shape),
        "canonical_affine": canonical_t1.affine.tolist(),
    }


def main() -> None:
    meta_path = find_figshare_metadata()
    figshare_samples = sample_figshare_rows(meta_path)
    token = UserSecretsClient().get_secret("SYNAPSE_AUTH_TOKEN")
    syn = synapseclient.Synapse()
    syn.login(authToken=token, silent=True)

    fig, grid = plt.subplots(10, 7, figsize=(22, 29), squeeze=False)
    headers = (
        "Figshare reference\nimage + mask",
        "Current/raw\naxis 2",
        "Current/raw\naxis 1",
        "Current/raw\naxis 0",
        "Proposed RAS\naxial",
        "Proposed RAS\ncoronal",
        "Proposed RAS\nsagittal",
    )
    for col, header in enumerate(headers):
        grid[0, col].set_title(header, fontsize=10, pad=8)
    fig.suptitle(
        "Orientation audit: current raw-array views vs proposed canonical RAS\n"
        "Red outline = tumor mask; no model training or evaluation",
        fontsize=14,
        y=0.995,
    )

    audit_rows = []
    with tempfile.TemporaryDirectory(prefix="brats_orientation_audit_") as download_root:
        for label, syn_id, row_start in (
            ("glioma", "syn51514132", 0),
            ("meningioma", "syn51514055", 5),
        ):
            entity = syn.get(syn_id, downloadLocation=download_root)
            archive_path = Path(entity.path)
            with zipfile.ZipFile(archive_path) as archive:
                cases = paired_members(archive)
                written = 0
                for case_key, pair in cases:
                    row_idx = row_start + written
                    try:
                        audit_row = draw_brats_case(
                            axes=grid[row_idx],
                            archive=archive,
                            case_key=case_key,
                            pair=pair,
                            label=label,
                            figshare_row=figshare_samples[label][written],
                            meta_path=meta_path,
                            temp_root=Path(download_root),
                        )
                    except ValueError as exc:
                        print(f"Skipping {case_key}: {exc}", flush=True)
                        continue
                    grid[row_idx, 0].set_ylabel(
                        f"{label}\n{audit_row['case_id']}", rotation=0, ha="right", va="center", fontsize=8
                    )
                    audit_rows.append(audit_row)
                    written += 1
                    print(f"Audited {label} {written}/{TARGET_CASES}: {audit_row['case_id']}", flush=True)
                    if written == TARGET_CASES:
                        break
                if written != TARGET_CASES:
                    raise RuntimeError(f"Only found {written}/{TARGET_CASES} usable {label} cases")
            archive_path.unlink(missing_ok=True)

    fig.tight_layout(rect=(0.04, 0.01, 1.0, 0.97), h_pad=0.45, w_pad=0.25)
    grid_path = WORK_DIR / "brats_orientation_audit.png"
    fig.savefig(grid_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    audit_path = WORK_DIR / "brats_orientation_audit.json"
    audit_path.write_text(
        json.dumps(
            {
                "title": "Current raw axes vs proposed nibabel canonical RAS orientation",
                "training_performed": False,
                "model_evaluation_performed": False,
                "cases_per_class": TARGET_CASES,
                "planes": [name for name, _ in DISPLAY_PLANES],
                "mask_overlay": "red contour",
                "figshare_metadata": str(meta_path),
                "cases": audit_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    env = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (WORK_DIR / "environment.txt").write_text(
        f"Python {sys.version}\n\n{env}", encoding="utf-8"
    )
    print(f"Saved {grid_path} and {audit_path}", flush=True)


if __name__ == "__main__":
    main()

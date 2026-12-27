"""GPU-preferred, frozen post-orientation BraTS evaluation; no training or tuning."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from kaggle_secrets import UserSecretsClient

WORK_DIR = Path("/kaggle/working")
REPO_DIR = WORK_DIR / "doubtnet"
if REPO_DIR.exists():
    shutil.rmtree(REPO_DIR)
subprocess.run(
    ["git", "clone", "--depth", "1", "https://github.com/Armencho2012/doubtnet.git", str(REPO_DIR)],
    check=True,
)
os.chdir(REPO_DIR)
sys.path.insert(0, str(REPO_DIR))
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "synapseclient", "nibabel", "imagehash", "pyyaml"],
    check=True,
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import synapseclient
import torch
from PIL import Image

from src.data.prepare_brats import (
    PLANES,
    check_figshare_brats_leakage,
    load_canonical_case,
    orient_plane_slice,
    prepare_brats_zip,
)
from src.uncertainty.eval_brats import evaluate_backbone_on_brats

EXPECTED_AUDIT_CASES = {
    "glioma": (
        ("BraTS-GLI-00000-000", "88670", "images/glioma_88670_792_2856.png"),
        ("BraTS-GLI-00002-000", "MR029209G", "images/glioma_MR029209G_2216_1449.png"),
        ("BraTS-GLI-00003-000", "MR040240", "images/glioma_MR040240_2196_1429.png"),
        ("BraTS-GLI-00005-000", "MR048294", "images/glioma_MR048294_1841_1074.png"),
        ("BraTS-GLI-00006-000", "MR048944", "images/glioma_MR048944_1862_1095.png"),
    ),
    "meningioma": (
        ("BraTS-MEN-00004-000", "100360", "images/meningioma_100360_1_0000.png"),
        ("BraTS-MEN-00008-000", "103673", "images/meningioma_103673_254_0172.png"),
        ("BraTS-MEN-00010-000", "104695", "images/meningioma_104695_514_0461.png"),
        ("BraTS-MEN-00012-000", "106665", "images/meningioma_106665_299_0221.png"),
        ("BraTS-MEN-00016-000", "106720", "images/meningioma_106720_304_0228.png"),
    ),
}
AXIS_BY_PLANE = {"axial": 2, "coronal": 1, "sagittal": 0}
MC_PASSES = 30
BOOTSTRAP_REPLICATES = 1000


def find_figshare_metadata() -> Path:
    paths = [Path("/kaggle/input/doubtnet-figshare-processed/metadata.csv")]
    paths.extend(Path("/kaggle/input").rglob("metadata.csv"))
    for path in paths:
        if not path.is_file():
            continue
        columns = set(pd.read_csv(path, nrows=1).columns)
        if {"image", "mask_path", "label", "pid"}.issubset(columns):
            return path
    raise FileNotFoundError("Figshare metadata.csv with image/mask/label/pid columns is missing")


def find_figshare_row(meta_path: Path, label: str, pid: str, image_path: str) -> dict[str, str]:
    frame = pd.read_csv(meta_path, dtype={"pid": str})
    frame["mask_path"] = frame["mask_path"].fillna("").astype(str)
    match = frame[(frame["label"] == label) & (frame["pid"] == pid) & (frame["image"] == image_path)]
    if len(match) != 1 or not str(match.iloc[0]["mask_path"]):
        raise ValueError(f"Pinned v14 Figshare case mismatch: {label} / {pid} / {image_path}")
    return match.iloc[0].to_dict()


def find_pairs(archive: zipfile.ZipFile) -> dict[str, dict[str, str]]:
    pairs: dict[str, dict[str, str]] = {}
    for member in archive.namelist():
        if member.endswith("/"):
            continue
        filename = PurePosixPath(member).name.lower()
        kind = "t1c" if filename.endswith(("t1c.nii.gz", "t1c.nii")) else None
        if filename.endswith(("seg.nii.gz", "seg.nii")):
            kind = "seg"
        if kind:
            case_id = PurePosixPath(member).parent.name
            pairs.setdefault(case_id, {})[kind] = member
    return {case: pair for case, pair in pairs.items() if set(pair) == {"t1c", "seg"}}


def display_image(ax, image: np.ndarray, mask: np.ndarray, title: str) -> None:
    values = image[np.isfinite(image)]
    low, high = np.percentile(values, (1, 99)) if values.size else (0, 1)
    shown = np.clip((image - low) / max(float(high - low), 1e-8), 0, 1)
    ax.imshow(shown, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    if np.any(mask):
        ax.contour(mask.astype(np.uint8), levels=[0.5], colors=["#ff4545"], linewidths=0.7)
    ax.set_title(title, fontsize=7)
    ax.axis("off")


def locate_input_file(meta_path: Path, relative_path: str) -> Path:
    candidates = [meta_path.parent / relative_path]
    candidates.extend(Path("/kaggle/input").glob(f"*/{relative_path}"))
    for path in candidates:
        if path.is_file():
            return path
    matches = list(Path("/kaggle/input").rglob(PurePosixPath(relative_path).name))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Pinned Figshare image/mask is missing: {relative_path}")


def verify_orientation_archive(
    zip_path: Path,
    label: str,
    figshare_meta: Path,
    grid_axes: np.ndarray,
    output_json: Path,
) -> list[dict]:
    """Read the exact v14 5+5 NIfTIs and stop on any case/geometry/transform mismatch."""
    verified: list[dict] = []
    try:
        with zipfile.ZipFile(zip_path) as archive, tempfile.TemporaryDirectory(prefix="brats_orientation_verify_") as temp:
            pairs = find_pairs(archive)
            expected = EXPECTED_AUDIT_CASES[label]
            missing = [case_id for case_id, _, _ in expected if case_id not in pairs]
            if missing:
                raise ValueError(f"{label}: v14 NIfTI cases missing from archive: {missing}")
            for row_index, (case_id, figshare_pid, figshare_image) in enumerate(expected):
                case_dir = Path(temp) / case_id
                case_dir.mkdir(parents=True)
                paths = {}
                for kind, member in pairs[case_id].items():
                    destination = case_dir / PurePosixPath(member).name
                    with archive.open(member) as source, destination.open("wb") as target:
                        shutil.copyfileobj(source, target, length=1024 * 1024)
                    paths[kind] = destination
                volume, mask, raw_codes, canonical_codes = load_canonical_case(paths["t1c"], paths["seg"])
                if raw_codes != ("L", "P", "S") or canonical_codes != ("R", "A", "S"):
                    raise ValueError(
                        f"{case_id}: orientation mismatch, got {raw_codes} -> {canonical_codes}; "
                        "v14 expected L/P/S -> R/A/S"
                    )
                if not np.any(mask):
                    raise ValueError(f"{case_id}: NIfTI tumor mask is empty")

                case_record = {
                    "label": label,
                    "case_id": case_id,
                    "figshare_pid": figshare_pid,
                    "figshare_image": figshare_image,
                    "raw_axcodes": list(raw_codes),
                    "canonical_axcodes": list(canonical_codes),
                    "canonical_shape": list(volume.shape),
                    "planes": {},
                }
                fig_row = find_figshare_row(figshare_meta, label, figshare_pid, figshare_image)
                image_path = locate_input_file(figshare_meta, fig_row["image"])
                mask_path = locate_input_file(figshare_meta, fig_row["mask_path"])
                with Image.open(image_path) as im:
                    ref_image = np.asarray(im.convert("L"), dtype=np.float32)
                with Image.open(mask_path) as im:
                    ref_mask = np.asarray(im.convert("L"), dtype=np.uint8) > 0
                display_image(grid_axes[row_index, 0], ref_image, ref_mask, f"Figshare {label}")

                for column, plane in enumerate(PLANES, start=1):
                    axis = AXIS_BY_PLANE[plane]
                    areas = mask.sum(axis=tuple(i for i in range(3) if i != axis))
                    index = int(np.argmax(areas))
                    before_img = np.take(volume, index, axis=axis)
                    before_mask = np.take(mask, index, axis=axis)
                    image_slice, mask_slice = orient_plane_slice(before_img, before_mask, plane)
                    expected_img = np.rot90(before_img, k=1)
                    expected_mask = np.rot90(before_mask, k=1)
                    if plane == "sagittal":
                        expected_img = np.fliplr(expected_img)
                        expected_mask = np.fliplr(expected_mask)
                    if not np.array_equal(image_slice, expected_img) or not np.array_equal(mask_slice, expected_mask):
                        raise ValueError(f"{case_id} {plane}: production transform differs from approved transform")
                    if int(mask_slice.sum()) != int(before_mask.sum()):
                        raise ValueError(f"{case_id} {plane}: mask pixels changed during orientation")
                    case_record["planes"][plane] = {
                        "slice_index": index,
                        "display_shape": list(image_slice.shape),
                        "mask_pixels": int(mask_slice.sum()),
                    }
                    display_image(grid_axes[row_index, column], image_slice, mask_slice, f"BraTS {plane}")
                grid_axes[row_index, 0].set_ylabel(
                    f"{label}\n{case_id}", rotation=0, ha="right", va="center", fontsize=7
                )
                verified.append(case_record)
                print(f"NIfTI orientation verified {len(verified)}/10: {case_id}", flush=True)
        return verified
    except Exception as exc:
        output_json.write_text(
            json.dumps({"status": "failed", "verified_before_failure": verified, "error": str(exc)}, indent=2),
            encoding="utf-8",
        )
        raise


def resolve_run_root(path: str) -> Path:
    root = Path(path)
    matches = [root] if (root / "seed_42/checkpoints/best.pt").is_file() else list(root.rglob("seed_42/checkpoints/best.pt"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one mounted seed_42 checkpoint under {root}, found {len(matches)}")
    return matches[0].parents[2]


def main() -> None:
    if torch.cuda.is_available():
        device_label = torch.cuda.get_device_name(0)
        print(f"GPU: {device_label}", flush=True)
    else:
        device_label = "CPU (CUDA unavailable)"
        print("GPU unavailable; frozen evaluation will use CPU.", flush=True)

    output_dir = WORK_DIR / "brats_external_eval_postfix"
    output_dir.mkdir(parents=True, exist_ok=True)
    env = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (output_dir / "environment_postfix.txt").write_text(
        f"Python {sys.version}\nCUDA {torch.version.cuda}\nDevice {device_label}\n\n{env}",
        encoding="utf-8",
    )
    fig_meta = find_figshare_metadata()
    token = UserSecretsClient().get_secret("SYNAPSE_AUTH_TOKEN")
    syn = synapseclient.Synapse()
    syn.login(authToken=token, silent=True)
    print("Synapse login OK; starting exact 10-case orientation gate.", flush=True)

    audit_fig, audit_axes = plt.subplots(10, 4, figsize=(15, 32), squeeze=False)
    for col, name in enumerate(("Figshare reference", "BraTS axial", "BraTS coronal", "BraTS sagittal")):
        audit_axes[0, col].set_title(name, fontsize=9)
    audit_fig.suptitle(
        "NIfTI orientation verification: canonical RAS + rot90(k=1); sagittal also fliplr\n"
        "Same 5 GLI + 5 MEN cases from v14; no training or model evaluation in this gate",
        fontsize=13,
    )

    verified_cases: list[dict] = []
    brats_out = WORK_DIR / "brats_slices_postfix"
    if brats_out.exists():
        shutil.rmtree(brats_out)
    brats_out.mkdir(parents=True)
    all_dfs = []
    for label, syn_id in (("glioma", "syn51514132"), ("meningioma", "syn51514055")):
        with tempfile.TemporaryDirectory(prefix=f"brats_{label}_download_") as download_dir:
            print(f"=== Downloading and verifying {label} ({syn_id}) ===", flush=True)
            entity = syn.get(syn_id, downloadLocation=download_dir)
            zip_path = Path(entity.path)
            gate_path = output_dir / f"{label}_orientation_gate_postfix.json"
            verified_cases.extend(
                verify_orientation_archive(zip_path, label, fig_meta, audit_axes[len(verified_cases):len(verified_cases)+5], gate_path)
            )
            audit_fig.tight_layout(rect=(0.04, 0.02, 0.99, 0.95), h_pad=0.55, w_pad=0.2)
            audit_fig.savefig(output_dir / "brats_orientation_verification_postfix.png", dpi=150, bbox_inches="tight")
            if len(verified_cases) == 10:
                exact = {(r["label"], r["case_id"]) for r in verified_cases}
                expected_exact = {
                    (label_name, case_id)
                    for label_name, entries in EXPECTED_AUDIT_CASES.items()
                    for case_id, _, _ in entries
                }
                if exact != expected_exact:
                    raise RuntimeError(f"Verified case set mismatch: missing={expected_exact-exact}, extra={exact-expected_exact}")
                report = {
                    "status": "passed",
                    "source": "direct NIfTI volumes",
                    "orientation": "as_closest_canonical then np.rot90(k=1) per image and mask slice; sagittal also np.fliplr",
                    "training_performed": False,
                    "model_evaluation_performed": False,
                    "cases": verified_cases,
                }
                (output_dir / "brats_orientation_verification_postfix.json").write_text(
                    json.dumps(report, indent=2), encoding="utf-8"
                )
                print("Exact 10-case NIfTI gate passed; evaluation may proceed.", flush=True)

            print(f"=== Preparing all {label} cases with approved orientation ===", flush=True)
            all_dfs.append(
                prepare_brats_zip(
                    zip_path=zip_path,
                    label=label,
                    out_dir=brats_out,
                    target_size=224,
                    max_slices_per_plane=2,
                )
            )
            print(f"Prepared {len(all_dfs[-1])} {label} slices.", flush=True)
    plt.close(audit_fig)

    if len(verified_cases) != 10:
        raise RuntimeError(f"Orientation gate verified {len(verified_cases)}/10 cases")
    brats_df = pd.concat(all_dfs, ignore_index=True)
    brats_meta_csv = output_dir / "brats_metadata_postfix.csv"
    brats_df.to_csv(brats_meta_csv, index=False)
    leakage = check_figshare_brats_leakage(
        fig_meta, brats_df, output_dir / "brats_figshare_leakage_postfix.json"
    )
    print(
        "Leakage check: " + json.dumps({
            "exact_md5_overlaps": leakage["exact_md5_overlaps"],
            "near_phash_overlaps": leakage["near_phash_overlaps"],
            "brats_count": leakage["brats_count"],
        }),
        flush=True,
    )

    run_roots = {
        "resnet18": resolve_run_root("/kaggle/input/doubtnet-resnet18-baseline"),
        "resnet50": resolve_run_root("/kaggle/input/doubtnet-resnet50-main"),
        "efficientnet_b0": resolve_run_root("/kaggle/input/doubtnet-efficientnet-b0"),
    }
    eval_results = {}
    for backbone, run_root in run_roots.items():
        print(f"=== Frozen post-fix inference: {backbone} ===", flush=True)
        eval_results[backbone] = evaluate_backbone_on_brats(
            backbone=backbone,
            run_root=run_root,
            brats_meta_csv=brats_meta_csv,
            brats_data_root=brats_out,
            output_dir=output_dir / "predictions",
            mc_passes=MC_PASSES,
            bootstrap_replicates=BOOTSTRAP_REPLICATES,
            bootstrap_seed=4027,
        )
        (output_dir / "brats_external_eval_postfix.json").write_text(
            json.dumps(eval_results, indent=2, allow_nan=False), encoding="utf-8"
        )
        print(json.dumps(eval_results[backbone], indent=2, allow_nan=False), flush=True)

    (output_dir / "run_config_postfix.json").write_text(
        json.dumps(
            {
                "training_performed": False,
                "tuning_performed": False,
                "inference_device": device_label,
                "seeds": [42, 123, 2027],
                "mc_dropout_passes": MC_PASSES,
                "mc_seed_offset": 90000,
                "patient_bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "slice_selection_per_plane": 2,
                "approved_orientation": "canonical RAS; np.rot90(k=1) on image and mask; sagittal additionally np.fliplr",
                "old_results_preserved_under_pre_fix_names": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"DONE: post-fix outputs are in {output_dir}; pre-fix results were not touched.", flush=True)


if __name__ == "__main__":
    main()

"""Frozen BraTS external evaluation kernel; run on Kaggle with GPU enabled."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from kaggle_secrets import UserSecretsClient

WORK_DIR = Path("/kaggle/working")
REPO_DIR = WORK_DIR / "doubtnet"
if REPO_DIR.exists():
    shutil.rmtree(REPO_DIR)
subprocess.run(
    [
        "git",
        "clone",
        "--depth",
        "1",
        "https://github.com/Armencho2012/doubtnet.git",
        str(REPO_DIR),
    ],
    check=True,
)
os.chdir(REPO_DIR)
sys.path.insert(0, str(REPO_DIR))

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "synapseclient", "nibabel", "imagehash", "pyyaml"],
    check=True,
)

import pandas as pd
import synapseclient

from src.data.prepare_brats import check_figshare_brats_leakage, prepare_brats_zip
from src.uncertainty.eval_brats import evaluate_backbone_on_brats


def main() -> None:
    fig_meta = Path("/kaggle/input/doubtnet-figshare-processed/metadata.csv")
    if not fig_meta.exists():
        candidates = list(Path("/kaggle/input").rglob("metadata.csv"))
        if not candidates:
            raise FileNotFoundError("Figshare metadata.csv is missing from Kaggle inputs")
        fig_meta = candidates[0]

    token = UserSecretsClient().get_secret("SYNAPSE_AUTH_TOKEN")
    syn = synapseclient.Synapse()
    syn.login(authToken=token, silent=True)
    print("Synapse login OK.", flush=True)

    brats_out = WORK_DIR / "brats_slices"
    if brats_out.exists():
        shutil.rmtree(brats_out)
    brats_out.mkdir(parents=True, exist_ok=True)
    all_dfs = []

    for label, syn_id in (("glioma", "syn51514132"), ("meningioma", "syn51514055")):
        with tempfile.TemporaryDirectory(prefix="brats_download_") as download_dir:
            print(f"=== Downloading {label} ({syn_id}) ===", flush=True)
            entity = syn.get(syn_id, downloadLocation=download_dir)
            zip_path = Path(entity.path)
            print(f"Downloaded {zip_path.name}; streaming paired cases from archive.", flush=True)
            df_part = prepare_brats_zip(
                zip_path=zip_path,
                label=label,
                out_dir=brats_out,
                target_size=224,
                max_slices_per_plane=2,
            )
            all_dfs.append(df_part)
            print(f"Prepared {len(df_part)} {label} slices.", flush=True)

    brats_df = pd.concat(all_dfs, ignore_index=True)
    brats_meta_csv = brats_out / "brats_metadata.csv"
    brats_df.to_csv(brats_meta_csv, index=False)

    leakage_path = WORK_DIR / "brats_figshare_leakage.json"
    leakage = check_figshare_brats_leakage(fig_meta, brats_df, leakage_path)
    print(
        "Leakage check:",
        json.dumps(
            {
                "exact_md5_overlaps": leakage["exact_md5_overlaps"],
                "near_phash_overlaps": leakage["near_phash_overlaps"],
                "brats_count": leakage["brats_count"],
            }
        ),
        flush=True,
    )

    eval_path = WORK_DIR / "brats_external_eval.json"
    eval_results = {}
    run_roots = {
        "resnet18": "/kaggle/input/doubtnet-resnet18-baseline",
        "resnet50": "/kaggle/input/doubtnet-resnet50-main",
        "efficientnet_b0": "/kaggle/input/doubtnet-efficientnet-b0",
    }
    for backbone, root in run_roots.items():
        run_root = Path(root)
        if not (run_root / "seed_42/checkpoints/best.pt").exists():
            matches = list(run_root.rglob("seed_42/checkpoints/best.pt"))
            if not matches:
                raise FileNotFoundError(f"No seed_42 best.pt found under {run_root}")
            run_root = matches[0].parents[2]
        print(f"=== Frozen 3-seed inference: {backbone} ===", flush=True)
        eval_results[backbone] = evaluate_backbone_on_brats(
            backbone=backbone,
            run_root=run_root,
            brats_meta_csv=brats_meta_csv,
            brats_data_root=brats_out,
        )
        eval_path.write_text(json.dumps(eval_results, indent=2), encoding="utf-8")
        print(json.dumps(eval_results[backbone]), flush=True)

    shutil.rmtree(brats_out, ignore_errors=True)
    print("DONE: brats_external_eval.json and brats_figshare_leakage.json are ready.", flush=True)


if __name__ == "__main__":
    main()

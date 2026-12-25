"""Self-contained Cloud GPU Runner for Google Colab and Kaggle.

Usage (on Google Colab / Kaggle GPU):
    python notebooks/doubtnet_gpu_runner.py --config configs/resnet18_baseline.yaml --download-figshare

Before closing the cloud session, download `doubtnet_gpu_artifacts.zip`, which bundles
all weights, checkpoints, logs, metrics, predictions, configs, figures, and env_info.json.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

from src.data.make_split import format_split_summary, make_patient_split
from src.data.prepare_figshare import download_figshare, prepare_figshare_dataset
from src.training.train import train_one_seed
from src.uncertainty.evaluate import evaluate_run_directory
from src.utils.export_report import format_latex_table, update_docx_copy


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="DoubtNet Cloud GPU end-to-end runner.")
    parser.add_argument("--config", type=Path, default=Path("configs/resnet18_baseline.yaml"))
    parser.add_argument("--download-figshare", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--zip-out", type=Path, default=Path("doubtnet_gpu_artifacts.zip"))
    args = parser.parse_args(argv)

    # 1. Verify zero-leakage tests pass BEFORE touching real training
    subprocess.run([sys.executable, "-m", "pytest", "-v"], check=True)

    raw_dir = Path("data/raw/figshare")
    proc_dir = Path("data/processed")
    meta_csv = proc_dir / "metadata.csv"
    split_csv = Path("data/split.csv")
    audit_json = Path("results/tables/data_audit.json")

    if args.download_figshare:
        download_figshare(raw_dir)

    if not meta_csv.exists():
        prepare_figshare_dataset(raw_dir, proc_dir, meta_csv, audit_json, target_size=224)

    import pandas as pd

    if not split_csv.exists():
        df_meta = pd.read_csv(meta_csv)
        split_df = make_patient_split(df_meta, seed=42, method="stratified_group")
        split_df.to_csv(split_csv, index=False)
        print(format_split_summary(split_df))

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    run_root = Path(cfg["paths"]["results_dir"])

    for seed in cfg["seeds"]:
        train_one_seed(
            cfg=cfg,
            split_csv=split_csv,
            data_root=proc_dir,
            out_dir=run_root,
            seed=int(seed),
            resume=args.resume,
            smoke_test=False,
        )

    report = evaluate_run_directory(
        run_root=run_root,
        split_csv=split_csv,
        data_root=proc_dir,
        cfg=cfg,
        smoke_test=False,
    )

    tables_dir = run_root / "tables"
    figures_dir = run_root / "figures"
    (tables_dir / "results_table.tex").write_text(format_latex_table(report), encoding="utf-8")

    src_docx = Path("docs/submission/ASSF2027_Annex2_2_Project_Outline_hy.docx")
    dst_docx = run_root / "ASSF2027_Annex2_2_Project_Outline_hy_UPDATED.docx"
    if src_docx.exists():
        update_docx_copy(
            src_docx,
            dst_docx,
            tables_dir / "results_summary.json",
            figure_paths=sorted(figures_dir.glob("*.png")),
        )

    # Package all artifacts (weights, logs, metrics, predictions, configs, figures, split)
    bundle_root = Path("results/cloud_bundle_staging")
    if bundle_root.exists():
        shutil.rmtree(bundle_root)
    bundle_root.mkdir(parents=True)
    shutil.copytree(run_root, bundle_root / run_root.name)
    shutil.copy2(split_csv, bundle_root / "split.csv")
    if audit_json.exists():
        shutil.copy2(audit_json, bundle_root / "data_audit.json")

    zip_stem = args.zip_out.with_suffix("")
    archive = shutil.make_archive(str(zip_stem), "zip", root_dir=bundle_root)
    print(f"Cloud artifacts packaged at: {archive}")


if __name__ == "__main__":
    main()

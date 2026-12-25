"""End-to-end synthetic smoke test verifying data -> split -> 2-seed train -> eval -> 5 plots -> .docx copy -> app syntax."""

from __future__ import annotations

import json
import py_compile
import zipfile
from pathlib import Path

import yaml

from src.data.make_split import check_no_patient_leakage, make_patient_split
from src.data.prepare_figshare import generate_synthetic_dataset
from src.training.train import train_one_seed
from src.uncertainty.evaluate import evaluate_run_directory
from src.utils.export_report import format_latex_table, update_docx_copy


def test_full_end_to_end_smoke_pipeline(tmp_path: Path) -> None:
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
        seed=42,
    )

    split_df = make_patient_split(df, seed=42, method="stratified_group")
    check_no_patient_leakage(split_df)
    split_csv = tmp_path / "split.csv"
    split_df.to_csv(split_csv, index=False)

    cfg = yaml.safe_load(Path("configs/smoke_test.yaml").read_text(encoding="utf-8"))
    cfg["training"]["epochs"] = 1
    run_root = tmp_path / "runs"

    for s in (42, 123):
        train_one_seed(
            cfg=cfg,
            split_csv=split_csv,
            data_root=proc_dir,
            out_dir=run_root,
            seed=s,
            resume=False,
            smoke_test=True,
        )

    report = evaluate_run_directory(
        run_root=run_root,
        split_csv=split_csv,
        data_root=proc_dir,
        cfg=cfg,
        smoke_test=True,
    )

    figures_dir = run_root / "figures"
    expected_figs = (
        "reliability_diagram.png",
        "risk_coverage_curve.png",
        "uncertainty_separation_kde.png",
        "gradcam_vs_mask_grid.png",
        "confusion_and_triage_matrix.png",
    )
    for fname in expected_figs:
        fpath = figures_dir / fname
        assert fpath.exists() and fpath.stat().st_size > 1000

    tables_dir = run_root / "tables"
    assert (tables_dir / "results_summary.json").exists()
    assert (tables_dir / "results_table.md").exists()
    assert (tables_dir / "explainability_summary.json").exists()

    latex_txt = format_latex_table(report)
    assert r"\begin{tabular}" in latex_txt

    src_docx = Path("docs/submission/ASSF2027_Annex2_2_Project_Outline_hy.docx")
    if src_docx.exists():
        orig_bytes = src_docx.read_bytes()
        updated_docx = tmp_path / "ASSF2027_Annex2_2_Project_Outline_hy_UPDATED.docx"
        update_docx_copy(
            source_docx=src_docx,
            dest_docx=updated_docx,
            summary_json=tables_dir / "results_summary.json",
            figure_paths=[figures_dir / f for f in expected_figs],
        )
        assert updated_docx.exists()
        assert src_docx.read_bytes() == orig_bytes
        with zipfile.ZipFile(updated_docx) as zf:
            names = zf.namelist()
            assert "word/document.xml" in names
            assert any(n.startswith("word/media/fig_") for n in names)


def test_triage_app_and_gpu_runner_compile() -> None:
    py_compile.compile("app/triage_app.py", doraise=True)
    py_compile.compile("notebooks/doubtnet_gpu_runner.py", doraise=True)

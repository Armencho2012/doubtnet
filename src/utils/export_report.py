"""Export LaTeX/Markdown benchmark tables and safely populate a copy of ASSF 2027 .docx."""

from __future__ import annotations

import argparse
import html
import json
import zipfile
from pathlib import Path
from typing import Any, Dict, Sequence
import xml.etree.ElementTree as ET


def format_latex_table(report: Dict[str, Any]) -> str:
    """Format a publication-ready LaTeX table from results_summary.json."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{DoubtNet Uncertainty Quantification Benchmark.}",
        r"\begin{tabular}{lcccccc}",
        r"\hline",
        r"Method & Acc $\uparrow$ & Macro-F1 $\uparrow$ & ECE $\downarrow$ & Brier $\downarrow$ & AURC $\downarrow$ & Error AUROC $\uparrow$ \\",
        r"\hline",
    ]
    methods = report["methods"]

    def _cell(v: Any) -> str:
        if isinstance(v, dict) and "mean" in v:
            return f"{v['mean']:.3f} $\\pm$ {v['std']:.3f}"
        return f"{float(v):.3f}"

    for label, key, is_agg in (
        ("Single Softmax", "softmax", True),
        ("Temperature Scaling", "temperature_scaling", True),
        ("MC Dropout", "mc_dropout", True),
        ("Deep Ensemble", "deep_ensemble", False),
        ("Deep Ensemble + TS", "deep_ensemble_ts", False),
    ):
        src = methods[key]["summary"] if is_agg else methods[key]["metrics"]
        lines.append(
            f"{label} & {_cell(src['accuracy'])} & {_cell(src['macro_f1'])} & "
            f"{_cell(src['ece_equal'])} & {_cell(src['brier_score'])} & "
            f"{_cell(src['aurc'])} & {_cell(src['error_detection_auroc'])} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def _make_inline_drawing_xml(rid: str, pic_id: int, name: str, cx: int = 5400000, cy: int = 3600000) -> str:
    return (
        f'<w:p xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
        f'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        f'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
        f'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        f'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        f'<w:r><w:drawing>'
        f'<wp:inline distT="0" distB="0" distL="0" distR="0">'
        f'<wp:extent cx="{cx}" cy="{cy}"/>'
        f'<wp:docPr id="{pic_id}" name="{html.escape(name)}"/>'
        f'<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        f'<pic:pic>'
        f'<pic:nvPicPr><pic:cNvPr id="{pic_id}" name="{html.escape(name)}"/><pic:cNvPicPr/></pic:nvPicPr>'
        f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
        f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
        f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
        f'</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>'
    )


def update_docx_copy(
    source_docx: Path,
    dest_docx: Path,
    summary_json: Path,
    figure_paths: Sequence[Path] = (),
) -> Path:
    """Create a populated copy of source_docx with real metrics and embedded PNG figures.

    Never modifies source_docx in place.
    """
    if source_docx.resolve() == dest_docx.resolve():
        raise ValueError("dest_docx must differ from source_docx to avoid overwriting original.")

    report = json.loads(summary_json.read_text(encoding="utf-8"))
    methods = report["methods"]
    ens = methods["deep_ensemble_ts"]["metrics"]
    soft = methods["softmax"]["summary"]
    mc = methods["mc_dropout"]["summary"]
    ts = methods["temperature_scaling"]["summary"]
    explain = report.get("explainability", {})

    def _pct(val: float) -> str:
        return f"{val * 100:.1f}"

    replacements = {
        "[TBD]% macro-F1": f"{_pct(ens['macro_f1'])}% macro-F1",
        "ECE = [TBD]": f"ECE = {ens['ece_equal']:.3f}",
        "AUROC = [TBD]": f"AUROC = {ens['error_detection_auroc']:.3f}",
        "[TBD]%`-ը կենտրոնացած է ուռուցքի տիրույթում": f"{_pct(explain.get('energy_inside_mask_mean', 0.0))}%`-ը կենտրոնացած է ուռուցքի տիրույթում",
        "[TBD]%`": f"{_pct(ens['accuracy'])}%`",
    }

    with zipfile.ZipFile(source_docx, "r") as zin:
        doc_xml = zin.read("word/document.xml").decode("utf-8")
        rels_xml = zin.read("word/_rels/document.xml.rels").decode("utf-8")
        types_xml = zin.read("[Content_Types].xml").decode("utf-8")
        other_files = {
            name: zin.read(name)
            for name in zin.namelist()
            if name not in ("word/document.xml", "word/_rels/document.xml.rels", "[Content_Types].xml")
        }

    for k, v in replacements.items():
        doc_xml = doc_xml.replace(html.escape(k), html.escape(v))

    # Append a concise verified-metrics appendix + embedded high-DPI figures before </w:body>
    w_ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    appendix_blocks = [
        f'<w:p xmlns:w="{w_ns}"><w:r><w:br w:type="page"/></w:r></w:p>',
        f'<w:p xmlns:w="{w_ns}"><w:r><w:rPr><w:b/><w:sz w:val="26"/></w:rPr>'
        f'<w:t>Հավելյալ Ամփոփում (Ավտոմատ արտահանված իրական չափումներ · {report["num_seeds"]} seed)</w:t></w:r></w:p>',
        f'<w:p xmlns:w="{w_ns}"><w:r><w:rPr><w:sz w:val="21"/></w:rPr>'
        f'<w:t xml:space="preserve">• Single Softmax: Acc = {soft["accuracy"]["mean"]:.4f} ± {soft["accuracy"]["std"]:.4f}, '
        f'ECE = {soft["ece_equal"]["mean"]:.4f}, AURC = {soft["aurc"]["mean"]:.4f}</w:t></w:r></w:p>',
        f'<w:p xmlns:w="{w_ns}"><w:r><w:rPr><w:sz w:val="21"/></w:rPr>'
        f'<w:t xml:space="preserve">• Temperature Scaling: ECE = {ts["ece_equal"]["mean"]:.4f} ± {ts["ece_equal"]["std"]:.4f}</w:t></w:r></w:p>',
        f'<w:p xmlns:w="{w_ns}"><w:r><w:rPr><w:sz w:val="21"/></w:rPr>'
        f'<w:t xml:space="preserve">• MC Dropout: Macro-F1 = {mc["macro_f1"]["mean"]:.4f} ± {mc["macro_f1"]["std"]:.4f}, '
        f'Error AUROC = {mc["error_detection_auroc"]["mean"]:.4f}</w:t></w:r></w:p>',
        f'<w:p xmlns:w="{w_ns}"><w:r><w:rPr><w:sz w:val="21"/></w:rPr>'
        f'<w:t xml:space="preserve">• Deep Ensemble + TS: Acc = {ens["accuracy"]:.4f}, Macro-F1 = {ens["macro_f1"]:.4f}, '
        f'ECE = {ens["ece_equal"]:.4f}, AURC = {ens["aurc"]:.4f}, Error AUROC = {ens["error_detection_auroc"]:.4f}</w:t></w:r></w:p>',
    ]

    media_blobs: dict[str, bytes] = {}
    rels_root = ET.fromstring(rels_xml)
    rel_ns = "http://schemas.openxmlformats.org/package/2006/relationships"
    ET.register_namespace("", rel_ns)
    existing_ids = [rel.attrib.get("Id", "") for rel in rels_root]
    next_idx = len(existing_ids) + 10

    for fig_i, fig_path in enumerate(figure_paths, start=1):
        if not fig_path.exists():
            continue
        rid = f"rId{next_idx}"
        next_idx += 1
        media_name = f"media/fig_{fig_i}_{fig_path.name}"
        media_blobs[f"word/{media_name}"] = fig_path.read_bytes()

        rel_el = ET.SubElement(rels_root, f"{{{rel_ns}}}Relationship")
        rel_el.set("Id", rid)
        rel_el.set(
            "Type",
            "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image",
        )
        rel_el.set("Target", media_name)

        appendix_blocks.append(
            f'<w:p xmlns:w="{w_ns}"><w:r><w:rPr><w:b/><w:sz w:val="20"/></w:rPr>'
            f'<w:t>{html.escape(fig_path.stem)}</w:t></w:r></w:p>'
        )
        appendix_blocks.append(_make_inline_drawing_xml(rid, fig_i + 100, fig_path.name))

    if media_blobs and 'Extension="png"' not in types_xml:
        types_xml = types_xml.replace(
            "</Types>",
            '<Default Extension="png" ContentType="image/png"/></Types>',
        )

    doc_xml = doc_xml.replace("</w:body>", "".join(appendix_blocks) + "</w:body>")
    new_rels_xml = ET.tostring(rels_root, encoding="utf-8", xml_declaration=True).decode("utf-8")

    dest_docx.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest_docx, "w", zipfile.ZIP_DEFLATED) as zout:
        for name, data in other_files.items():
            zout.writestr(name, data)
        for name, data in media_blobs.items():
            zout.writestr(name, data)
        zout.writestr("word/document.xml", doc_xml.encode("utf-8"))
        zout.writestr("word/_rels/document.xml.rels", new_rels_xml.encode("utf-8"))
        zout.writestr("[Content_Types].xml", types_xml.encode("utf-8"))

    return dest_docx


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export LaTeX table and updated ASSF 2027 .docx copy.")
    parser.add_argument("--summary-json", type=Path, required=True)
    parser.add_argument("--latex-out", type=Path, default=Path("results/tables/results_table.tex"))
    parser.add_argument(
        "--source-docx",
        type=Path,
        default=Path("docs/submission/ASSF2027_Annex2_2_Project_Outline_hy.docx"),
    )
    parser.add_argument(
        "--dest-docx",
        type=Path,
        default=Path("docs/submission/ASSF2027_Annex2_2_Project_Outline_hy_UPDATED.docx"),
    )
    parser.add_argument("--figures-dir", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    report = json.loads(args.summary_json.read_text(encoding="utf-8"))
    args.latex_out.parent.mkdir(parents=True, exist_ok=True)
    args.latex_out.write_text(format_latex_table(report), encoding="utf-8")

    figs = sorted(args.figures_dir.glob("*.png")) if args.figures_dir and args.figures_dir.exists() else []
    if args.source_docx.exists():
        update_docx_copy(args.source_docx, args.dest_docx, args.summary_json, figure_paths=figs)
        print(f"Created updated copy: {args.dest_docx} ({len(figs)} figures embedded)")


if __name__ == "__main__":
    main()

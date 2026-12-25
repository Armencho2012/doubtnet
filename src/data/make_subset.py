"""Create a balanced, patient-level ~10 MB subset from prepared Figshare or synthetic data.

Balances classes equally by patient count (and caps total PNG/mask disk size <= max_mb),
then splits strictly by patient ID (pid) into train / val / test with zero leakage.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Dict, List

import pandas as pd

from src.data.make_split import check_no_patient_leakage, format_split_summary, make_patient_split


def create_balanced_subset(
    metadata_csv: Path,
    data_root: Path,
    out_dir: Path,
    max_mb: float = 10.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Copy a class-balanced, patient-level subset capped at max_mb into out_dir."""
    df = pd.read_csv(metadata_csv)
    if df.empty:
        raise ValueError(f"Metadata CSV is empty: {metadata_csv}")

    classes = sorted(df["label"].astype(str).unique())
    max_bytes = int(max_mb * 1024 * 1024)

    # Group patients per class deterministically
    rng_seed = seed
    class_pid_queues: Dict[str, List[str]] = {}
    for idx, cls in enumerate(classes):
        cls_pids = (
            df.loc[df["label"].astype(str) == cls, "pid"]
            .astype(str)
            .drop_duplicates()
            .sample(frac=1.0, random_state=rng_seed + idx)
            .tolist()
        )
        class_pid_queues[cls] = cls_pids

    # Round-robin one patient per class until byte budget or shortest class queue ends
    max_rounds = min(len(q) for q in class_pid_queues.values())
    selected_pids: list[str] = []
    used_bytes = 0

    for round_idx in range(max_rounds):
        round_pids = [class_pid_queues[cls][round_idx] for cls in classes]
        round_rows = df[df["pid"].astype(str).isin(round_pids)]
        round_bytes = 0
        for _, row in round_rows.iterrows():
            img_p = data_root / str(row["image"])
            if img_p.exists():
                round_bytes += img_p.stat().st_size
            m_rel = row.get("mask_path", "")
            if pd.notna(m_rel) and str(m_rel).strip():
                mp = data_root / str(m_rel)
                if mp.exists():
                    round_bytes += mp.stat().st_size

        if used_bytes > 0 and (used_bytes + round_bytes) > max_bytes:
            break
        selected_pids.extend(round_pids)
        used_bytes += round_bytes

    if not selected_pids:
        raise ValueError("Could not select any patients within the size budget.")

    sub_df = df[df["pid"].astype(str).isin(selected_pids)].copy().reset_index(drop=True)

    # Copy selected images and masks cleanly into out_dir
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "masks").mkdir(parents=True, exist_ok=True)

    for _, row in sub_df.iterrows():
        src_img = data_root / str(row["image"])
        dst_img = out_dir / str(row["image"])
        dst_img.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_img, dst_img)

        m_rel = row.get("mask_path", "")
        if pd.notna(m_rel) and str(m_rel).strip():
            src_m = data_root / str(m_rel)
            if src_m.exists():
                dst_m = out_dir / str(m_rel)
                dst_m.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_m, dst_m)

    sub_meta_path = out_dir / "metadata.csv"
    sub_df.to_csv(sub_meta_path, index=False)

    # Choose stratified_group if >=3 patients per class, else group_shuffle
    min_cls_pids = int(sub_df.groupby("label")["pid"].nunique().min())
    split_method = "stratified_group" if min_cls_pids >= 3 else "group_shuffle"
    split_df = make_patient_split(sub_df, seed=seed, method=split_method)
    check_no_patient_leakage(split_df)
    split_df.to_csv(out_dir / "split.csv", index=False)

    return split_df


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a balanced, patient-level ~10 MB subset from prepared data."
    )
    parser.add_argument("--metadata", type=Path, default=Path("data/processed/metadata.csv"))
    parser.add_argument("--data-root", type=Path, default=Path("data/processed"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/subset_10mb"))
    parser.add_argument("--max-mb", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    split_df = create_balanced_subset(
        metadata_csv=args.metadata,
        data_root=args.data_root,
        out_dir=args.out_dir,
        max_mb=args.max_mb,
        seed=args.seed,
    )
    total_bytes = sum(p.stat().st_size for p in args.out_dir.rglob("*") if p.is_file())
    print(format_split_summary(split_df))
    print(
        f"Saved balanced subset to {args.out_dir} "
        f"({len(split_df)} images, {split_df['pid'].nunique()} patients, "
        f"{total_bytes / (1024 * 1024):.2f} MB)"
    )


if __name__ == "__main__":
    main()

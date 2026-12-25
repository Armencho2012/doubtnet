"""Patient-level train / val / test split with StratifiedGroupKFold or GroupShuffleSplit.

Expected input columns:
    image: unique image identifier or relative path
    label: class label (e.g. glioma, meningioma, pituitary)
    pid:   patient identifier (required so no patient leaks across splits)

Every patient ID (pid) is assigned to exactly one of: train, val, or test.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

REQUIRED_COLUMNS = ("image", "label", "pid")


def validate_metadata(df: pd.DataFrame) -> None:
    """Check that metadata has required columns and no missing/duplicate keys."""
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Metadata CSV is missing required columns: {missing_cols}")

    if df.empty:
        raise ValueError("Metadata CSV is empty.")

    for col in REQUIRED_COLUMNS:
        if df[col].isna().any() or (df[col].astype(str).str.strip() == "").any():
            raise ValueError(f"Column '{col}' contains missing or empty values.")

    if df["image"].duplicated().any():
        dup_count = int(df["image"].duplicated().sum())
        raise ValueError(f"Column 'image' contains {dup_count} duplicate entries.")


def check_no_patient_leakage(split_df: pd.DataFrame) -> None:
    """Raise ValueError if any patient ID appears in more than one split."""
    splits = ("train", "val", "test")
    pid_sets = {
        s: set(split_df.loc[split_df["split"] == s, "pid"].astype(str)) for s in splits
    }

    for i, s1 in enumerate(splits):
        for s2 in splits[i + 1 :]:
            overlap = pid_sets[s1] & pid_sets[s2]
            if overlap:
                sample = sorted(overlap)[:5]
                raise ValueError(
                    f"Patient leakage detected between '{s1}' and '{s2}': {sample}"
                )


def _split_group_shuffle(
    out: pd.DataFrame, seed: int, train_size: float, val_size: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    test_size = 1.0 - train_size - val_size
    groups = out["pid"].astype(str)
    temp_size = val_size + test_size

    gss_train = GroupShuffleSplit(n_splits=1, test_size=temp_size, random_state=seed)
    train_idx, temp_idx = next(gss_train.split(out, out["label"], groups=groups))

    relative_test_size = test_size / temp_size
    temp_df = out.iloc[temp_idx]
    gss_val_test = GroupShuffleSplit(
        n_splits=1, test_size=relative_test_size, random_state=seed
    )
    val_rel_idx, test_rel_idx = next(
        gss_val_test.split(temp_df, temp_df["label"], groups=temp_df["pid"].astype(str))
    )
    return train_idx, temp_idx[val_rel_idx], temp_idx[test_rel_idx]


def _split_stratified_group(
    out: pd.DataFrame, seed: int, train_size: float, val_size: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Use StratifiedGroupKFold so splits are patient-disjoint AND class-stratified."""
    groups = out["pid"].astype(str)
    # Count unique patients per class to choose a feasible number of folds
    patient_classes = out.groupby("pid")["label"].first().value_counts()
    min_patients_per_class = int(patient_classes.min())
    if min_patients_per_class < 3:
        raise ValueError(
            f"StratifiedGroupKFold needs at least 3 patients per class, got {min_patients_per_class}"
        )

    # Prefer 20 folds (14/3/3 = 70/15/15) or 7 folds (5/1/1 ≈ 71.4/14.3/14.3)
    if min_patients_per_class >= 20:
        n_splits = 20
        n_val_folds = max(1, round(val_size * n_splits))
        n_test_folds = max(1, round((1.0 - train_size - val_size) * n_splits))
    else:
        n_splits = min(min_patients_per_class, 7)
        n_val_folds = max(1, round(val_size * n_splits))
        n_test_folds = max(1, round((1.0 - train_size - val_size) * n_splits))
        while n_val_folds + n_test_folds >= n_splits:
            if n_val_folds >= n_test_folds and n_val_folds > 1:
                n_val_folds -= 1
            elif n_test_folds > 1:
                n_test_folds -= 1
            else:
                break

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = [test_idx for _, test_idx in sgkf.split(out, out["label"], groups=groups)]

    val_idx = np.concatenate(folds[:n_val_folds])
    test_idx = np.concatenate(folds[n_val_folds : n_val_folds + n_test_folds])
    train_idx = np.concatenate(folds[n_val_folds + n_test_folds :])
    return train_idx, val_idx, test_idx


def make_patient_split(
    df: pd.DataFrame,
    seed: int = 42,
    train_size: float = 0.70,
    val_size: float = 0.15,
    method: Literal["group_shuffle", "stratified_group"] = "group_shuffle",
) -> pd.DataFrame:
    """Split metadata by patient ID into train, val, and test (~70/15/15).

    Supports:
      - ``group_shuffle``: two GroupShuffleSplit passes (default for compatibility)
      - ``stratified_group``: StratifiedGroupKFold preserving class balance across splits
    """
    validate_metadata(df)

    test_size = 1.0 - train_size - val_size
    if not (0 < train_size < 1 and 0 < val_size < 1 and 0 < test_size < 1):
        raise ValueError(
            f"Invalid split sizes: train={train_size}, val={val_size}, test={test_size}"
        )

    out = df.copy().reset_index(drop=True)

    if method == "group_shuffle":
        train_idx, val_idx, test_idx = _split_group_shuffle(out, seed, train_size, val_size)
    elif method == "stratified_group":
        train_idx, val_idx, test_idx = _split_stratified_group(out, seed, train_size, val_size)
    else:
        raise ValueError(f"Unknown split method: {method!r}")

    out["split"] = ""
    out.loc[train_idx, "split"] = "train"
    out.loc[val_idx, "split"] = "val"
    out.loc[test_idx, "split"] = "test"

    if (out["split"] == "").any():
        raise ValueError("Some images were not assigned to any split.")

    check_no_patient_leakage(out)
    return out


def format_split_summary(split_df: pd.DataFrame) -> str:
    """Format patient and image counts per split and class."""
    lines: list[str] = ["Split summary (patients / images per class):"]
    classes = sorted(split_df["label"].astype(str).unique())

    for split_name in ("train", "val", "test"):
        sub = split_df[split_df["split"] == split_name]
        total_imgs = len(sub)
        total_pids = sub["pid"].astype(str).nunique()
        parts = []
        for cls in classes:
            cls_sub = sub[sub["label"].astype(str) == cls]
            parts.append(
                f"{cls}: {cls_sub['pid'].astype(str).nunique()} patients, {len(cls_sub)} images"
            )
        details = "; ".join(parts)
        lines.append(
            f"  {split_name:<5} | total: {total_pids} patients, {total_imgs} images | {details}"
        )

    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split metadata CSV by patient ID (pid) into train/val/test."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to input metadata CSV with columns: image, label, pid.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Path to write output split CSV.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42).",
    )
    parser.add_argument(
        "--method",
        choices=("group_shuffle", "stratified_group"),
        default="stratified_group",
        help="Splitting method (default: stratified_group).",
    )
    parser.add_argument(
        "--train-size",
        type=float,
        default=0.70,
        help="Target fraction of patients for train (default: 0.70).",
    )
    parser.add_argument(
        "--val-size",
        type=float,
        default=0.15,
        help="Target fraction of patients for val (default: 0.15).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    df = pd.read_csv(args.input)
    split_df = make_patient_split(
        df,
        seed=args.seed,
        train_size=args.train_size,
        val_size=args.val_size,
        method=args.method,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    split_df.to_csv(args.output, index=False)
    print(format_split_summary(split_df))
    print(f"Saved split CSV to: {args.output}")


if __name__ == "__main__":
    main()

"""Load NSL-KDD style traffic records and map labels to binary anomaly flags."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from secflow.config import (
    CATEGORICAL,
    DATA_RAW,
    DATA_SAMPLE,
    NSL_KDD_COLUMNS,
    TARGET,
)


def _read_nsl_csv(path: Path) -> pd.DataFrame:
    """Read comma-separated NSL-KDD without header."""
    df = pd.read_csv(path, header=None)
    # Some files append a difficulty score as the last column
    if df.shape[1] == len(NSL_KDD_COLUMNS) + 1:
        df = df.iloc[:, :-1]
    if df.shape[1] != len(NSL_KDD_COLUMNS):
        raise ValueError(
            f"{path} has {df.shape[1]} columns, expected {len(NSL_KDD_COLUMNS)} "
            f"(or +1 difficulty). Check the file format."
        )
    df.columns = NSL_KDD_COLUMNS
    return df


def map_binary_label(series: pd.Series) -> pd.Series:
    """normal -> 0 (benign), everything else -> 1 (attack/anomaly)."""
    return (series.astype(str).str.lower() != "normal").astype(int)


def load_dataset(dataset: str = "sample", binary: bool = True) -> pd.DataFrame:
    """
    Load a dataset by name.

    - sample: bundled small CSV (always available, for demo / CI)
    - nsl_kdd: expects data/raw/KDDTrain+.txt and optionally KDDTest+.txt
    """
    dataset = dataset.lower()
    if dataset == "sample":
        path = DATA_SAMPLE / "nsl_kdd_sample.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"Sample data missing: {path}. Run: python -m secflow make-sample"
            )
        df = pd.read_csv(path)
    elif dataset == "nsl_kdd":
        train_path = DATA_RAW / "KDDTrain+.txt"
        test_path = DATA_RAW / "KDDTest+.txt"
        if not train_path.exists():
            raise FileNotFoundError(
                f"NSL-KDD not found at {train_path}.\n"
                "Download from a public mirror, e.g.\n"
                "  https://github.com/defcom17/NSL_KDD (raw files)\n"
                "or University of New Brunswick NSL-KDD page,\n"
                "then place KDDTrain+.txt / KDDTest+.txt under data/raw/.\n"
                "Or start with: python -m secflow train --dataset sample"
            )
        parts = [_read_nsl_csv(train_path)]
        if test_path.exists():
            parts.append(_read_nsl_csv(test_path))
        df = pd.concat(parts, ignore_index=True)
    else:
        raise ValueError(f"Unknown dataset: {dataset}. Use 'sample' or 'nsl_kdd'.")

    if TARGET not in df.columns:
        raise ValueError(f"Column '{TARGET}' not found in data.")

    df = df.copy()
    if binary:
        df["y"] = map_binary_label(df[TARGET])
    else:
        df["y"] = df[TARGET].astype(str)

    # Basic sanitation
    for col in CATEGORICAL:
        if col in df.columns:
            df[col] = df[col].astype(str).fillna("unknown")
    num_cols = [c for c in df.columns if c not in CATEGORICAL + [TARGET, "y"]]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan).fillna(0)

    return df


def attack_rate(df: pd.DataFrame) -> float:
    if "y" not in df.columns:
        return float("nan")
    y = df["y"]
    if y.dtype == object:
        return float((y.str.lower() != "normal").mean())
    return float(y.mean())

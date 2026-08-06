"""Unit tests for label mapping and metrics."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from secflow.evaluate import metrics_for_model  # noqa: E402
from secflow.ingest import map_binary_label  # noqa: E402


def test_map_binary_label():
    s = pd.Series(["normal", "Normal", "neptune", "ipsweep", "normal"])
    y = map_binary_label(s)
    assert list(y) == [0, 0, 1, 1, 0]


def test_metrics_perfect():
    y = np.array([0, 0, 1, 1])
    m = metrics_for_model(y, y)
    assert m["accuracy"] == 1.0
    assert m["f1"] == 1.0


def test_metrics_all_benign_pred():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 0, 0])
    m = metrics_for_model(y_true, y_pred)
    assert m["recall"] == 0.0
    assert m["precision"] == 0.0

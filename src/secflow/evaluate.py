"""Evaluation metrics and confusion-matrix figures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from secflow.config import FIGURES
from secflow.features import SplitData


def metrics_for_model(y_true, y_pred) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def evaluate_models(
    models: dict[str, Any],
    split: SplitData,
    figures_dir: Path | None = None,
) -> pd.DataFrame:
    figures_dir = figures_dir or FIGURES
    figures_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for name, model in models.items():
        y_pred = model.predict(split.X_test)
        m = metrics_for_model(split.y_test, y_pred)
        m["model"] = name
        rows.append(m)

        cm = confusion_matrix(split.y_test, y_pred)
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"Confusion Matrix — {name}")
        fig.tight_layout()
        fig.savefig(figures_dir / f"cm_{name}.png", dpi=120)
        plt.close(fig)

    df = pd.DataFrame(rows).set_index("model")
    return df[["accuracy", "precision", "recall", "f1"]]


def best_model_name(metrics: pd.DataFrame, by: str = "f1") -> str:
    return str(metrics[by].idxmax())


def classification_text(model, split: SplitData) -> str:
    y_pred = model.predict(split.X_test)
    return classification_report(
        split.y_test, y_pred, target_names=["benign", "attack"], zero_division=0
    )

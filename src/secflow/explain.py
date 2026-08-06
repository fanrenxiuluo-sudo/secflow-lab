"""Offline explanation helpers: feature contribution + prompt template."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def top_feature_contributions(
    model: Any,
    feature_names: list[str],
    row: pd.Series | np.ndarray,
    k: int = 8,
) -> list[tuple[str, float]]:
    """
    Approximate local contribution:
    - tree/forest: feature_importances_ * |x|
    - linear: |coef * x|
    - else: |x| ranked (fallback)
    """
    x = np.asarray(row, dtype=float).ravel()
    names = feature_names
    if hasattr(model, "feature_importances_"):
        score = model.feature_importances_ * np.abs(x)
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float).ravel()
        if coef.size != x.size:
            coef = np.resize(coef, x.size)
        score = np.abs(coef * x)
    else:
        score = np.abs(x)

    idx = np.argsort(score)[::-1][:k]
    return [(names[i], float(score[i])) for i in idx]


def build_analyst_prompt(
    *,
    model_name: str,
    prediction: int,
    probability: float | None,
    top_feats: list[tuple[str, float]],
) -> str:
    """Prompt template for LLM-assisted alert triage (offline string; no API key required)."""
    label = "ATTACK / anomalous" if prediction == 1 else "BENIGN / normal"
    prob_s = f"{probability:.2%}" if probability is not None else "n/a"
    feat_lines = "\n".join(f"- {n}: contribution≈{v:.4f}" for n, v in top_feats)
    return f"""You are a junior SOC analyst assistant.
A classical ML model ({model_name}) scored a network-flow record as: {label} (confidence {prob_s}).

Top contributing features (heuristic, not SHAP):
{feat_lines}

Write in Chinese:
1) 两句话说明为什么这条记录可疑或正常
2) 建议的下一步核查动作（2–3 条，可操作）
3) 需要额外哪些日志才能确认（如 DNS、HTTP、主机进程）
Avoid claiming certainty; flag uncertainty.
"""


def explain_batch(
    model: Any,
    model_name: str,
    X: pd.DataFrame,
    y_pred: np.ndarray,
    proba: np.ndarray | None = None,
    max_items: int = 3,
) -> list[dict]:
    """Explain up to max_items predicted attacks."""
    attack_idx = np.where(y_pred == 1)[0]
    if attack_idx.size == 0:
        attack_idx = np.arange(min(max_items, len(X)))
    chosen = attack_idx[:max_items]
    out = []
    for i in chosen:
        row = X.iloc[i]
        feats = top_feature_contributions(model, list(X.columns), row)
        p = float(proba[i, 1]) if proba is not None and proba.ndim == 2 else None
        prompt = build_analyst_prompt(
            model_name=model_name,
            prediction=int(y_pred[i]),
            probability=p,
            top_feats=feats,
        )
        out.append(
            {
                "row_index": int(i),
                "prediction": int(y_pred[i]),
                "probability_attack": p,
                "top_features": feats,
                "llm_prompt": prompt,
            }
        )
    return out

"""Markdown report generation for a training run."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from secflow.config import REPORTS
from secflow.evaluate import best_model_name
from secflow.train import MODEL_NOTES


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Minimal markdown table without tabulate dependency."""
    cols = list(df.columns)
    header = "| model | " + " | ".join(cols) + " |"
    sep = "| --- | " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for idx, row in df.iterrows():
        cells = " | ".join(str(row[c]) for c in cols)
        lines.append(f"| {idx} | {cells} |")
    return "\n".join(lines)


def write_report(
    metrics: pd.DataFrame,
    *,
    dataset: str,
    n_rows: int,
    attack_ratio: float,
    notes: dict[str, str] | None = None,
    extra_sections: list[str] | None = None,
    out_dir: Path | None = None,
) -> Path:
    out_dir = out_dir or REPORTS
    out_dir.mkdir(parents=True, exist_ok=True)
    notes = notes or MODEL_NOTES
    best = best_model_name(metrics, by="f1")
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    lines = [
        "# SecFlow Lab — Run Report",
        "",
        f"- Generated: **{ts}**",
        f"- Dataset: **{dataset}**",
        f"- Samples used: **{n_rows}**",
        f"- Attack ratio (label=1): **{attack_ratio:.2%}**",
        f"- Best model by F1: **{best}**",
        "",
        "## Why these metrics",
        "",
        "- **Recall**：漏报攻击的代价通常更高，安全场景优先关注。",
        "- **Precision**：误报会消耗分析师时间，需要与召回权衡。",
        "- **F1**：综合精确率与召回，作为默认选型指标。",
        "- **Accuracy**：类别不平衡时可能虚高，只作参考。",
        "",
        "## Model comparison",
        "",
        _df_to_markdown(metrics.round(4)),
        "",
        "## Model notes",
        "",
    ]
    for name, text in notes.items():
        if name in metrics.index:
            lines.append(f"- **{name}**: {text}")
    lines.extend(
        [
            "",
            "## Confusion matrices",
            "",
            "See `reports/figures/cm_*.png` for each model.",
            "",
            "## Limitations (honest)",
            "",
            "- 公开基准集 ≠ 真实生产流量；上线前需域适配与持续标注。",
            "- 本仓库是**教学/预研级工作台**，不是商用 IDS。",
            "- 特征为 NSL-KDD 经典字段；现代加密流量需另做特征工程。",
            "",
            "## Reproducibility",
            "",
            "```bash",
            f"python -m secflow train --dataset {dataset}",
            "python -m secflow report",
            "```",
            "",
        ]
    )
    if extra_sections:
        lines.extend(extra_sections)

    report_path = out_dir / "run_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    payload = {
        "generated_at": ts,
        "dataset": dataset,
        "n_rows": n_rows,
        "attack_ratio": attack_ratio,
        "best_model_f1": best,
        "metrics": metrics.round(6).to_dict(orient="index"),
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report_path

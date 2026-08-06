"""Command-line entry for SecFlow Lab."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np

from secflow import __version__
from secflow.config import (
    DATA_SAMPLE,
    DEFAULT_MAX_TRAIN_ROWS,
    DEFAULT_RANDOM_STATE,
    FIGURES,
    MODELS,
    REPORTS,
)
from secflow.evaluate import classification_text, evaluate_models
from secflow.explain import explain_batch
from secflow.features import make_split
from secflow.ingest import attack_rate, load_dataset
from secflow.report import write_report
from secflow.train import train_all


def _ensure_dirs() -> None:
    for p in (DATA_SAMPLE, REPORTS, FIGURES, MODELS):
        p.mkdir(parents=True, exist_ok=True)


def cmd_make_sample(_: argparse.Namespace) -> int:
    """Create a tiny but realistic NSL-KDD-like sample for offline demo."""
    _ensure_dirs()
    # Hand-crafted rows covering normal + several attack families
    rows = []
    protocols = ["tcp", "udp", "icmp"]
    services = ["http", "smtp", "ftp", "domain_u", "private", "eco_i"]
    flags = ["SF", "S0", "REJ", "RSTR"]

    rng = np.random.default_rng(42)
    # normal (with mild overlap so metrics are not artificially perfect)
    for _ in range(160):
        noisy_fail = int(rng.random() < 0.08)
        rows.append(
            {
                "duration": int(rng.integers(0, 80)),
                "protocol_type": protocols[int(rng.integers(0, 2))],
                "service": services[int(rng.integers(0, 4))],
                "flag": flags[int(rng.integers(0, 2))] if rng.random() < 0.12 else "SF",
                "src_bytes": int(rng.integers(20, 4000)),
                "dst_bytes": int(rng.integers(20, 8000)),
                "land": 0,
                "wrong_fragment": int(rng.random() < 0.02),
                "urgent": 0,
                "hot": int(rng.integers(0, 2)),
                "num_failed_logins": noisy_fail,
                "logged_in": int(rng.random() > 0.15),
                "num_compromised": 0,
                "root_shell": 0,
                "su_attempted": 0,
                "num_root": 0,
                "num_file_creations": int(rng.random() < 0.05),
                "num_shells": 0,
                "num_access_files": 0,
                "num_outbound_cmds": 0,
                "is_host_login": 0,
                "is_guest_login": int(rng.random() < 0.05),
                "count": int(rng.integers(1, 40)),
                "srv_count": int(rng.integers(1, 40)),
                "serror_rate": float(rng.random() * 0.15),
                "srv_serror_rate": float(rng.random() * 0.15),
                "rerror_rate": float(rng.random() * 0.12),
                "srv_rerror_rate": float(rng.random() * 0.12),
                "same_srv_rate": float(0.55 + rng.random() * 0.45),
                "diff_srv_rate": float(rng.random() * 0.25),
                "srv_diff_host_rate": float(rng.random() * 0.2),
                "dst_host_count": int(rng.integers(20, 255)),
                "dst_host_srv_count": int(rng.integers(10, 255)),
                "dst_host_same_srv_rate": float(0.5 + rng.random() * 0.5),
                "dst_host_diff_srv_rate": float(rng.random() * 0.3),
                "dst_host_same_src_port_rate": float(rng.random() * 0.5),
                "dst_host_srv_diff_host_rate": float(rng.random() * 0.2),
                "dst_host_serror_rate": float(rng.random() * 0.15),
                "dst_host_srv_serror_rate": float(rng.random() * 0.15),
                "dst_host_rerror_rate": float(rng.random() * 0.12),
                "dst_host_srv_rerror_rate": float(rng.random() * 0.12),
                "label": "normal",
            }
        )
    # dos-like (some milder samples to create hard negatives/positives)
    for _ in range(70):
        mild = rng.random() < 0.25
        rows.append(
            {
                "duration": 0 if not mild else int(rng.integers(0, 5)),
                "protocol_type": "tcp",
                "service": "private",
                "flag": "S0" if not mild else flags[int(rng.integers(0, 3))],
                "src_bytes": 0 if not mild else int(rng.integers(0, 200)),
                "dst_bytes": 0 if not mild else int(rng.integers(0, 200)),
                "land": 0,
                "wrong_fragment": 0,
                "urgent": 0,
                "hot": 0,
                "num_failed_logins": 0,
                "logged_in": 0,
                "num_compromised": 0,
                "root_shell": 0,
                "su_attempted": 0,
                "num_root": 0,
                "num_file_creations": 0,
                "num_shells": 0,
                "num_access_files": 0,
                "num_outbound_cmds": 0,
                "is_host_login": 0,
                "is_guest_login": 0,
                "count": int(rng.integers(40, 300) if mild else rng.integers(100, 300)),
                "srv_count": int(rng.integers(40, 300) if mild else rng.integers(100, 300)),
                "serror_rate": float((0.4 if mild else 0.8) + rng.random() * 0.2),
                "srv_serror_rate": float((0.4 if mild else 0.8) + rng.random() * 0.2),
                "rerror_rate": float(rng.random() * 0.1),
                "srv_rerror_rate": float(rng.random() * 0.1),
                "same_srv_rate": float(rng.random() * 0.35),
                "diff_srv_rate": float(0.35 + rng.random() * 0.65),
                "srv_diff_host_rate": float(rng.random() * 0.1),
                "dst_host_count": 255,
                "dst_host_srv_count": int(rng.integers(1, 40)),
                "dst_host_same_srv_rate": float(rng.random() * 0.35),
                "dst_host_diff_srv_rate": float(0.35 + rng.random() * 0.65),
                "dst_host_same_src_port_rate": float(rng.random()),
                "dst_host_srv_diff_host_rate": float(rng.random() * 0.05),
                "dst_host_serror_rate": float((0.4 if mild else 0.8) + rng.random() * 0.2),
                "dst_host_srv_serror_rate": float((0.4 if mild else 0.8) + rng.random() * 0.2),
                "dst_host_rerror_rate": float(rng.random() * 0.1),
                "dst_host_srv_rerror_rate": float(rng.random() * 0.1),
                "label": "neptune",
            }
        )
    # probe-like
    for _ in range(30):
        rows.append(
            {
                "duration": 0,
                "protocol_type": "icmp",
                "service": "eco_i",
                "flag": "SF",
                "src_bytes": 8,
                "dst_bytes": 0,
                "land": 0,
                "wrong_fragment": 0,
                "urgent": 0,
                "hot": 0,
                "num_failed_logins": 0,
                "logged_in": 0,
                "num_compromised": 0,
                "root_shell": 0,
                "su_attempted": 0,
                "num_root": 0,
                "num_file_creations": 0,
                "num_shells": 0,
                "num_access_files": 0,
                "num_outbound_cmds": 0,
                "is_host_login": 0,
                "is_guest_login": 0,
                "count": int(rng.integers(1, 5)),
                "srv_count": int(rng.integers(1, 5)),
                "serror_rate": 0.0,
                "srv_serror_rate": 0.0,
                "rerror_rate": 0.0,
                "srv_rerror_rate": 0.0,
                "same_srv_rate": 1.0,
                "diff_srv_rate": 0.0,
                "srv_diff_host_rate": 0.0,
                "dst_host_count": 1,
                "dst_host_srv_count": 1,
                "dst_host_same_srv_rate": 1.0,
                "dst_host_diff_srv_rate": 0.0,
                "dst_host_same_src_port_rate": 1.0,
                "dst_host_srv_diff_host_rate": 0.0,
                "dst_host_serror_rate": 0.0,
                "dst_host_srv_serror_rate": 0.0,
                "dst_host_rerror_rate": 0.0,
                "dst_host_srv_rerror_rate": 0.0,
                "label": "ipsweep",
            }
        )
    # r2l-like
    for _ in range(20):
        rows.append(
            {
                "duration": int(rng.integers(10, 200)),
                "protocol_type": "tcp",
                "service": "ftp",
                "flag": "SF",
                "src_bytes": int(rng.integers(100, 1000)),
                "dst_bytes": int(rng.integers(100, 2000)),
                "land": 0,
                "wrong_fragment": 0,
                "urgent": 0,
                "hot": int(rng.integers(1, 5)),
                "num_failed_logins": int(rng.integers(1, 4)),
                "logged_in": 0,
                "num_compromised": 0,
                "root_shell": 0,
                "su_attempted": 0,
                "num_root": 0,
                "num_file_creations": 0,
                "num_shells": 0,
                "num_access_files": 0,
                "num_outbound_cmds": 0,
                "is_host_login": 0,
                "is_guest_login": 1,
                "count": 1,
                "srv_count": 1,
                "serror_rate": 0.0,
                "srv_serror_rate": 0.0,
                "rerror_rate": 0.0,
                "srv_rerror_rate": 0.0,
                "same_srv_rate": 1.0,
                "diff_srv_rate": 0.0,
                "srv_diff_host_rate": 0.0,
                "dst_host_count": int(rng.integers(1, 10)),
                "dst_host_srv_count": int(rng.integers(1, 10)),
                "dst_host_same_srv_rate": 1.0,
                "dst_host_diff_srv_rate": 0.0,
                "dst_host_same_src_port_rate": float(rng.random()),
                "dst_host_srv_diff_host_rate": 0.0,
                "dst_host_serror_rate": 0.0,
                "dst_host_srv_serror_rate": 0.0,
                "dst_host_rerror_rate": 0.0,
                "dst_host_srv_rerror_rate": 0.0,
                "label": "guess_passwd",
            }
        )

    import pandas as pd

    df = pd.DataFrame(rows)
    out = DATA_SAMPLE / "nsl_kdd_sample.csv"
    df.to_csv(out, index=False)
    print(f"[ok] wrote sample dataset: {out} ({len(df)} rows)")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    _ensure_dirs()
    sample_path = DATA_SAMPLE / "nsl_kdd_sample.csv"
    if args.dataset == "sample" and not sample_path.exists():
        cmd_make_sample(args)

    print(f"[info] loading dataset={args.dataset}")
    df = load_dataset(args.dataset, binary=True)
    print(f"[info] rows={len(df)} attack_ratio={attack_rate(df):.2%}")

    max_rows = args.max_rows
    split = make_split(
        df,
        test_size=args.test_size,
        random_state=args.seed,
        max_train_rows=max_rows,
    )
    print(
        f"[info] train={len(split.X_train)} test={len(split.X_test)} "
        f"features={len(split.feature_names)}"
    )

    trained = train_all(split, random_state=args.seed)
    print("[info] evaluating …")
    metrics = evaluate_models(trained.models, split, figures_dir=FIGURES)
    print(metrics.round(4).to_string())

    # persist
    MODELS.mkdir(parents=True, exist_ok=True)
    artifact = {
        "models": trained.models,
        "preprocessor": split.preprocessor,
        "feature_names": split.feature_names,
        "dataset": args.dataset,
        "notes": trained.notes,
    }
    joblib.dump(artifact, MODELS / "latest.joblib")
    # also keep a small split snapshot for explain
    joblib.dump(
        {
            "X_test": split.X_test,
            "y_test": split.y_test,
        },
        MODELS / "latest_split.joblib",
    )

    report_path = write_report(
        metrics,
        dataset=args.dataset,
        n_rows=len(split.X_train) + len(split.X_test),
        attack_ratio=float(split.y_train.mean()) if len(split.y_train) else 0.0,
        notes=trained.notes,
    )
    print(f"[ok] models -> {MODELS / 'latest.joblib'}")
    print(f"[ok] report -> {report_path}")

    # short classification report for best model
    best = metrics["f1"].idxmax()
    print(f"\n[best={best}] classification report:\n")
    print(classification_text(trained.models[best], split))
    return 0


def cmd_report(_: argparse.Namespace) -> int:
    metrics_path = REPORTS / "metrics.json"
    report_path = REPORTS / "run_report.md"
    if not report_path.exists():
        print("No report yet. Run: python -m secflow train --dataset sample", file=sys.stderr)
        return 1
    print(report_path.read_text(encoding="utf-8"))
    if metrics_path.exists():
        print("\n--- metrics.json ---")
        print(metrics_path.read_text(encoding="utf-8"))
    return 0


def cmd_explain(args: argparse.Namespace) -> int:
    model_path = MODELS / "latest.joblib"
    split_path = MODELS / "latest_split.joblib"
    if not model_path.exists() or not split_path.exists():
        print("Train first: python -m secflow train --dataset sample", file=sys.stderr)
        return 1
    artifact = joblib.load(model_path)
    split = joblib.load(split_path)
    name = args.model or max(
        artifact["models"],
        key=lambda n: 0,  # placeholder; prefer random_forest if present
    )
    if args.model:
        name = args.model
    elif "random_forest" in artifact["models"]:
        name = "random_forest"
    else:
        name = next(iter(artifact["models"]))

    model = artifact["models"][name]
    X = split["X_test"]
    y_pred = model.predict(X)
    proba = model.predict_proba(X) if hasattr(model, "predict_proba") else None
    items = explain_batch(model, name, X, y_pred, proba=proba, max_items=args.top)
    out = REPORTS / "explanations.json"
    # make JSON friendly
    serializable = []
    for it in items:
        serializable.append(
            {
                **it,
                "top_features": [[n, v] for n, v in it["top_features"]],
            }
        )
    out.write_text(json.dumps(serializable, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ok] wrote {out}")
    print("\n=== Example analyst prompt (first item) ===\n")
    print(items[0]["llm_prompt"])
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="secflow",
        description="SecFlow Lab — traffic/security-log anomaly detection workbench",
    )
    p.add_argument("--version", action="version", version=f"secflow {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("make-sample", help="Generate bundled sample dataset")
    s.set_defaults(func=cmd_make_sample)

    t = sub.add_parser("train", help="Train and evaluate model zoo")
    t.add_argument(
        "--dataset",
        default="sample",
        choices=["sample", "nsl_kdd"],
        help="sample (bundled) or nsl_kdd (data/raw/KDDTrain+.txt)",
    )
    t.add_argument("--test-size", type=float, default=0.2)
    t.add_argument("--seed", type=int, default=DEFAULT_RANDOM_STATE)
    t.add_argument(
        "--max-rows",
        type=int,
        default=DEFAULT_MAX_TRAIN_ROWS,
        help="Subsample size before split (0 = use all). Default 20000.",
    )
    t.set_defaults(func=cmd_train)

    r = sub.add_parser("report", help="Print last run report")
    r.set_defaults(func=cmd_report)

    e = sub.add_parser("explain", help="Export prompts for top anomalous rows")
    e.add_argument("--model", default=None, help="Model key, e.g. random_forest")
    e.add_argument("--top", type=int, default=3)
    e.set_defaults(func=cmd_explain)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))

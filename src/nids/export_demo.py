"""Export lightweight, reproducible Phase 6 demo artifacts for the Streamlit app.

Produces inside ``artifacts/demo/``:
- ``demo_bundle.joblib``: compressed bundle containing train-fit Rung 1 RandomForest,
  benign-only BenignIsolationForest, and benign-only BenignPCAReconstruction.
- ``meta.json``: feature list, validation-only FPR thresholds (1e-3, 1e-2), commit hash,
  daily alert-rate anchors, and verified Streamlit Community Cloud limits.
- ``sample_real_flows.csv``: a small seeded sample of strictly REAL held-out flows
  drawn ONLY from ``split == "test"`` and ``split == "open_world_only"`` (zero train/val
  rows, zero synthetic rows, zero raw captures or IP/port identifiers).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.nids.config import REPO_ROOT, load_yaml, resolve_path
from src.nids.metrics import (
    MEAN_BENIGN_FLOWS_PER_DAY,
    MEAN_TOTAL_FLOWS_PER_DAY,
    evaluate_binary_scores,
    select_threshold_at_fpr,
)
from src.nids.pipeline_utils import extract_benign_only_rows, load_derived_dataset
from src.nids.unsupervised import BenignIsolationForest, BenignPCAReconstruction


def _get_git_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "-c", f"safe.directory={REPO_ROOT.as_posix()}", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def export_demo_artifacts(
    derived_dir: str | Path = "data_derived",
    experiments_config_path: str | Path = "configs/experiments.yaml",
    output_dir: str | Path = "artifacts/demo",
    use_dev_sample: bool = True,
    seed: int = 42,
    rf_n_estimators: int = 100,
    if_n_estimators: int = 100,
    benign_sample_n: int = 200,
    per_attack_sample_n: int = 25,
) -> dict[str, Any]:
    """Fit demo models on train, tune thresholds strictly on val, and export artifacts."""
    exp_cfg = load_yaml(experiments_config_path)
    target_fprs = [float(x) for x in exp_cfg["protocol"]["p3_target_fprs"]]

    out_path = resolve_path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    X_df, meta_df, feature_cols = load_derived_dataset(derived_dir=derived_dir, use_dev_sample=use_dev_sample)

    tr_mask = (meta_df["split"] == "train").to_numpy()
    va_mask = (meta_df["split"] == "val").to_numpy()
    te_mask = (meta_df["split"] == "test").to_numpy()
    ow_mask = (meta_df["split"] == "open_world_only").to_numpy()

    X_train = X_df.loc[tr_mask].to_numpy(dtype=np.float32)
    y_train = meta_df.loc[tr_mask, "y_binary"].to_numpy(dtype=np.int8)
    X_val = X_df.loc[va_mask].to_numpy(dtype=np.float32)
    y_val = meta_df.loc[va_mask, "y_binary"].to_numpy(dtype=np.int8)
    X_test = X_df.loc[te_mask].to_numpy(dtype=np.float32)
    y_test = meta_df.loc[te_mask, "y_binary"].to_numpy(dtype=np.int8)

    # 1. Fit Rung 1 RandomForest strictly on train
    rf_clf = RandomForestClassifier(
        n_estimators=rf_n_estimators,
        max_depth=None,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=seed,
    )
    rf_clf.fit(X_train, y_train)

    # 2. Fit benign-only unsupervised detectors strictly on benign train rows
    X_tr_benign = extract_benign_only_rows(X_train, y_train)
    y_tr_benign = np.zeros(len(X_tr_benign), dtype=np.int8)
    if_det = BenignIsolationForest(
        n_estimators=if_n_estimators,
        max_samples=2048,
        random_state=seed,
    ).fit(X_tr_benign, y_tr_benign)
    pca_det = BenignPCAReconstruction(
        n_components=15,
        random_state=seed,
    ).fit(X_tr_benign, y_tr_benign)

    # 3. Select validation-only thresholds (Protocol P3) and log single-touch test metrics
    model_scores = {
        "rung1_rf": (
            rf_clf.predict_proba(X_val)[:, 1].astype(np.float64),
            rf_clf.predict_proba(X_test)[:, 1].astype(np.float64),
        ),
        "unsup_if": (if_det.score(X_val), if_det.score(X_test)),
        "unsup_pca": (pca_det.score(X_val), pca_det.score(X_test)),
    }

    thresholds_meta: dict[str, dict[str, Any]] = {}
    eval_summary: dict[str, Any] = {}
    for mkey, (val_s, test_s) in model_scores.items():
        thresholds_meta[mkey] = {}
        tau_map: dict[float, float] = {}
        for tfpr in target_fprs:
            tinfo = select_threshold_at_fpr(y_val, val_s, tfpr)
            thresholds_meta[mkey][f"fpr_{tfpr:g}"] = tinfo
            tau_map[tfpr] = tinfo["threshold"]
        eval_summary[mkey] = evaluate_binary_scores(y_test, test_s, tau_map)

    # 4. Save compressed model bundle
    bundle_path = out_path / "demo_bundle.joblib"
    joblib.dump(
        {
            "rung1_rf": rf_clf,
            "unsup_if": if_det,
            "unsup_pca": pca_det,
            "feature_columns": feature_cols,
        },
        bundle_path,
        compress=3,
    )

    # 5. Export small seeded sample of strictly REAL held-out rows (test + open_world_only ONLY)
    rng = np.random.default_rng(seed)
    chosen_idx: list[np.ndarray] = []

    te_meta = meta_df.loc[te_mask]
    te_benign_idx = te_meta.index[te_meta["y_binary"] == 0].to_numpy()
    chosen_idx.append(rng.choice(te_benign_idx, size=min(benign_sample_n, len(te_benign_idx)), replace=False))

    te_attack_meta = te_meta.loc[te_meta["y_binary"] == 1]
    for _, grp in te_attack_meta.groupby("label_clean", sort=True):
        idx = grp.index.to_numpy()
        chosen_idx.append(rng.choice(idx, size=min(per_attack_sample_n, len(idx)), replace=False))

    # Include all 151 real tiny open_world_only rows (or up to per_attack_sample_n per tiny family)
    ow_meta = meta_df.loc[ow_mask]
    for _, grp in ow_meta.groupby("label_clean", sort=True):
        idx = grp.index.to_numpy()
        chosen_idx.append(rng.choice(idx, size=min(per_attack_sample_n, len(idx)), replace=False))

    sample_idx = np.sort(np.concatenate(chosen_idx))
    assert set(meta_df.loc[sample_idx, "split"].unique()).issubset({"test", "open_world_only"})

    safe_meta_cols = ["row_uid", "day", "label_clean", "lofo_family", "y_binary", "split", "is_tiny_class"]
    sample_df = pd.concat(
        [
            meta_df.loc[sample_idx, safe_meta_cols].reset_index(drop=True),
            X_df.loc[sample_idx, feature_cols].reset_index(drop=True),
        ],
        axis=1,
    )
    sample_path = out_path / "sample_real_flows.csv"
    sample_df.to_csv(sample_path, index=False)

    # 6. Write meta.json
    meta_out: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _get_git_commit(),
        "dataset_name": "CIC-IDS2017 Improved (KU Leuven DistriNet, IEEE CNS 2022)",
        "dataset_release": "corrected",
        "dataset_mode": "dev_15pct" if use_dev_sample else "full",
        "seed": seed,
        "feature_count": len(feature_cols),
        "feature_columns": feature_cols,
        "daily_flow_rates": {
            "mean_benign_flows_per_day": MEAN_BENIGN_FLOWS_PER_DAY,
            "mean_total_flows_per_day": MEAN_TOTAL_FLOWS_PER_DAY,
        },
        "thresholds": thresholds_meta,
        "test_metrics_summary": eval_summary,
        "artifacts": {
            "demo_bundle.joblib": {
                "size_bytes": int(bundle_path.stat().st_size),
                "size_mb": round(bundle_path.stat().st_size / (1024 * 1024), 2),
                "sha256": _sha256_file(bundle_path),
            },
            "sample_real_flows.csv": {
                "rows": int(len(sample_df)),
                "size_bytes": int(sample_path.stat().st_size),
                "size_kb": round(sample_path.stat().st_size / 1024, 1),
                "sha256": _sha256_file(sample_path),
                "splits_included": sorted(sample_df["split"].unique().tolist()),
                "class_counts": {k: int(v) for k, v in sample_df["label_clean"].value_counts().sort_index().items()},
            },
        },
        "streamlit_community_cloud_limits_verified_2026_12_03": {
            "source": "Official Streamlit Documentation (docs.streamlit.io)",
            "ram_approx": "~690 MB-1 GB baseline up to ~2.7 GB ceiling (shared pool)",
            "cpu_approx": "0.078 to 2 cores",
            "storage_approx": "Up to 50 GB",
            "python_default": "3.12 (active security-supported versions selectable in Advanced Settings)",
        },
    }
    meta_path = out_path / "meta.json"
    meta_path.write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    return meta_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Phase 6 Streamlit demo artifacts.")
    parser.add_argument("--derived-dir", default="data_derived")
    parser.add_argument("--output-dir", default="artifacts/demo")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    meta = export_demo_artifacts(
        derived_dir=args.derived_dir,
        output_dir=args.output_dir,
        use_dev_sample=not args.full,
        seed=args.seed,
    )
    b = meta["artifacts"]["demo_bundle.joblib"]
    s = meta["artifacts"]["sample_real_flows.csv"]
    print(f"Exported demo_bundle.joblib: {b['size_mb']} MB (SHA256={b['sha256'][:16]}...)")
    print(f"Exported sample_real_flows.csv: {s['rows']} real held-out rows ({s['size_kb']} KB, splits={s['splits_included']})")


if __name__ == "__main__":
    main()

"""Reusable leak-free pipeline utilities enforcing Protocol P1-P4.

Used directly by Phases 3-5 training/evaluation modules and verified by
real-row unit tests in ``tests/test_leakage.py``.
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from src.nids.config import resolve_path


FORBIDDEN_FEATURE_COLUMNS: frozenset[str] = frozenset(
    {
        "row_uid",
        "id",
        "Flow ID",
        "Src IP",
        "Src Port",
        "Dst IP",
        "Dst Port",
        "Timestamp",
        "Label",
        "Attempted Category",
        "raw_label",
        "attempted_category",
        "label_clean",
        "lofo_family",
        "y_binary",
        "split",
        "oof_block",
        "is_tiny_class",
        "day",
        "day_order",
        "feat_hash_h1",
        "feat_hash_h2",
    }
)

FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "flow id",
    "src ip",
    "dst ip",
    "src port",
    "dst port",
    "timestamp",
    "label",
    "attempted",
    "row_uid",
    "oof_block",
)


def assert_feature_hygiene(feature_columns: list[str]) -> None:
    """Enforce Protocol P1: forbid identifiers, timestamps, ports, IPs, and labels in X."""
    bad = [c for c in feature_columns if c in FORBIDDEN_FEATURE_COLUMNS]
    if bad:
        raise ValueError(f"Protocol P1 violation: forbidden columns in feature set: {bad}")
    for c in feature_columns:
        low = c.strip().lower()
        if low == "id" or any(sub in low for sub in FORBIDDEN_SUBSTRINGS):
            raise ValueError(f"Protocol P1 violation: identifier-like column in feature set: {c!r}")


def load_derived_dataset(
    derived_dir: str | Path = "data_derived",
    use_dev_sample: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Load separated feature and metadata Parquet tables with strict alignment checks."""
    base = resolve_path(derived_dir)
    prefix = "dev_sample_15pct" if use_dev_sample else "full"
    feat_path = base / f"{prefix}_features.parquet"
    meta_path = base / f"{prefix}_metadata.parquet"

    feat_df = pd.read_parquet(feat_path)
    meta_df = pd.read_parquet(meta_path)

    if len(feat_df) != len(meta_df):
        raise ValueError(f"Row count mismatch between {feat_path.name} ({len(feat_df)}) and {meta_path.name} ({len(meta_df)})")
    if not np.array_equal(feat_df["row_uid"].to_numpy(), meta_df["row_uid"].to_numpy()):
        raise ValueError("row_uid alignment mismatch between features and metadata Parquet tables!")

    feature_cols = [c for c in feat_df.columns if c != "row_uid"]
    assert_feature_hygiene(feature_cols)

    X_df = feat_df[feature_cols]
    return X_df, meta_df, feature_cols


def fit_train_only_scaler(
    X_train: np.ndarray,
    X_val: np.ndarray | None = None,
    X_test: np.ndarray | None = None,
) -> tuple[StandardScaler, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Enforce Protocol P2: fit StandardScaler strictly on X_train and transform val/test read-only."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32, copy=False)
    X_val_scaled = scaler.transform(X_val).astype(np.float32, copy=False) if X_val is not None else None
    X_test_scaled = scaler.transform(X_test).astype(np.float32, copy=False) if X_test is not None else None
    return scaler, X_train_scaled, X_val_scaled, X_test_scaled


def assert_benign_only_labels(y_binary: np.ndarray) -> None:
    """Enforce Protocol P4: unsupervised detectors must be fit on BENIGN (0) training rows only."""
    arr = np.asarray(y_binary)
    n_attack = int(np.sum(arr != 0))
    if n_attack > 0:
        raise ValueError(f"Protocol P4 violation: unsupervised fit received {n_attack} non-benign rows!")


def extract_benign_only_rows(X: np.ndarray, y_binary: np.ndarray) -> np.ndarray:
    """Filter a training fold down to BENIGN-only rows with an explicit non-empty check."""
    mask = np.asarray(y_binary) == 0
    if not np.any(mask):
        raise ValueError("Cannot fit benign-only unsupervised model: zero benign rows in training fold.")
    X_benign = X[mask]
    assert_benign_only_labels(np.asarray(y_binary)[mask])
    return X_benign


def generate_group_oof_scores(
    estimator_factory: Callable[[], Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups: np.ndarray,
    benign_only_fit: bool = False,
    score_fn: Callable[[Any, np.ndarray], np.ndarray] | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Generate leak-free out-of-fold scores via GroupKFold over chronological time blocks.

    Avoids ``cross_val_predict`` with ``TimeSeriesSplit`` (which fails on non-partitions)
    and verifies on every fold that no row or time-block group overlaps between fold-train
    and fold-val.
    """
    X_arr = np.asarray(X_train)
    y_arr = np.asarray(y_train)
    g_arr = np.asarray(groups)

    unique_groups = np.unique(g_arr)
    if len(unique_groups) < 2:
        raise ValueError(f"Need at least 2 distinct OOF groups, found {len(unique_groups)}")
    if np.any(g_arr < 0):
        raise ValueError("Found negative oof_block values; pass training rows only (oof_block >= 0).")

    gkf = GroupKFold(n_splits=len(unique_groups))
    oof_scores = np.full(len(X_arr), np.nan, dtype=np.float64)
    scored_counts = np.zeros(len(X_arr), dtype=np.int32)
    fold_audit: list[dict[str, Any]] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(X_arr, y_arr, g_arr)):
        tr_set = set(tr_idx.tolist())
        va_set = set(va_idx.tolist())
        if not tr_set.isdisjoint(va_set):
            raise AssertionError(f"OOF fold {fold_idx} leaked row indices between train and val!")

        tr_groups = set(np.unique(g_arr[tr_idx]).tolist())
        va_groups = set(np.unique(g_arr[va_idx]).tolist())
        if not tr_groups.isdisjoint(va_groups):
            raise AssertionError(f"OOF fold {fold_idx} leaked groups between train and val: {tr_groups & va_groups}")

        est = estimator_factory()
        if benign_only_fit:
            X_fit = extract_benign_only_rows(X_arr[tr_idx], y_arr[tr_idx])
            est.fit(X_fit)
            fit_rows = int(len(X_fit))
        else:
            est.fit(X_arr[tr_idx], y_arr[tr_idx])
            fit_rows = int(len(tr_idx))

        if score_fn is not None:
            preds = np.asarray(score_fn(est, X_arr[va_idx]), dtype=np.float64)
        elif hasattr(est, "predict_proba"):
            preds = est.predict_proba(X_arr[va_idx])[:, 1].astype(np.float64)
        elif hasattr(est, "decision_function"):
            preds = np.asarray(est.decision_function(X_arr[va_idx]), dtype=np.float64)
        else:
            preds = np.asarray(est.predict(X_arr[va_idx]), dtype=np.float64)

        oof_scores[va_idx] = preds
        scored_counts[va_idx] += 1
        fold_audit.append(
            {
                "fold": fold_idx,
                "train_groups": sorted(tr_groups),
                "val_groups": sorted(va_groups),
                "train_rows": int(len(tr_idx)),
                "fit_rows": fit_rows,
                "val_rows": int(len(va_idx)),
                "benign_only_fit": benign_only_fit,
            }
        )
        del est
        gc.collect()

    if not np.all(scored_counts == 1):
        raise AssertionError("OOF invariant violated: every training row must be scored exactly once!")
    if not np.isfinite(oof_scores).all():
        raise AssertionError("OOF invariant violated: non-finite OOF scores produced!")

    return oof_scores, fold_audit

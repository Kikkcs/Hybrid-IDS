"""Phase 3 real-row unit tests for metrics, validation thresholding, and baseline hygiene.

Hard Constraint 3 honored: 100% real rows from ``data_derived/dev_sample_15pct_*.parquet``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from src.nids.baselines import _score_threshold_rule, tune_model_on_val
from src.nids.metrics import (
    bounded_partial_roc_auc,
    evaluate_binary_scores,
    evaluate_dedup_diagnostics,
    evaluate_per_class_at_threshold,
    select_threshold_at_fpr,
    wilson_ci,
)
from src.nids.pipeline_utils import load_derived_dataset


@pytest.fixture(scope="module")
def real_splits() -> dict[str, object]:
    X_df, meta_df, feature_cols = load_derived_dataset("data_derived", use_dev_sample=True)
    tr = (meta_df["split"] == "train").to_numpy()
    va = (meta_df["split"] == "val").to_numpy()
    te = (meta_df["split"] == "test").to_numpy()
    return {
        "X_train": X_df.loc[tr].to_numpy(dtype=np.float32),
        "y_train": meta_df.loc[tr, "y_binary"].to_numpy(dtype=np.int8),
        "meta_train": meta_df.loc[tr].reset_index(drop=True),
        "X_val": X_df.loc[va].to_numpy(dtype=np.float32),
        "y_val": meta_df.loc[va, "y_binary"].to_numpy(dtype=np.int8),
        "X_test": X_df.loc[te].to_numpy(dtype=np.float32),
        "y_test": meta_df.loc[te, "y_binary"].to_numpy(dtype=np.int8),
        "meta_test": meta_df.loc[te].reset_index(drop=True),
        "feature_cols": feature_cols,
    }


def test_val_threshold_selection_respects_target_fpr_with_ties(real_splits: dict[str, object]) -> None:
    # Fit a shallow DecisionTree on real train rows (produces discrete tied probabilities)
    clf = DecisionTreeClassifier(max_depth=6, min_samples_leaf=50, class_weight="balanced", random_state=42)
    clf.fit(real_splits["X_train"], real_splits["y_train"])
    val_scores = clf.predict_proba(real_splits["X_val"])[:, 1]
    y_val = real_splits["y_val"]

    for target_fpr in (1e-3, 1e-2):
        info = select_threshold_at_fpr(y_val=y_val, val_scores=val_scores, target_fpr=target_fpr)
        assert info["val_fpr"] <= target_fpr + 1e-12
        assert np.isfinite(info["threshold"])
        # Re-verify directly against benign validation rows
        empirical = float(np.mean(val_scores[y_val == 0] >= info["threshold"]))
        assert np.isclose(empirical, info["val_fpr"])
        assert empirical <= target_fpr + 1e-12


def test_threshold_rule_tuning_and_metrics_on_real_rows(real_splits: dict[str, object]) -> None:
    cfg = tune_model_on_val(
        model_name="threshold_rule",
        tune_seed=42,
        X_train=real_splits["X_train"],
        y_train=real_splits["y_train"],
        X_val=real_splits["X_val"],
        y_val=real_splits["y_val"],
        feature_cols=real_splits["feature_cols"],
    )
    assert cfg["feature_name"] in real_splits["feature_cols"]
    assert cfg["sign"] in (-1, 1)

    val_s = _score_threshold_rule(real_splits["X_val"], cfg)
    test_s = _score_threshold_rule(real_splits["X_test"], cfg)

    t1 = select_threshold_at_fpr(real_splits["y_val"], val_s, 1e-3)["threshold"]
    t2 = select_threshold_at_fpr(real_splits["y_val"], val_s, 1e-2)["threshold"]

    res = evaluate_binary_scores(real_splits["y_test"], test_s, {1e-3: t1, 1e-2: t2})
    assert 0.0 <= res["pr_auc"] <= 1.0
    assert 0.0 <= res["bounded_roc_auc_1e2_norm"] <= 1.0
    assert res["operating_points"]["fpr_0.001"]["fp_alerts_per_day"] >= 0.0

    b_auc = bounded_partial_roc_auc(real_splits["y_test"], test_s, max_fpr=0.01)
    assert np.isclose(b_auc["bounded_roc_auc_norm"], res["bounded_roc_auc_1e2_norm"])

    per_cls = evaluate_per_class_at_threshold(
        real_splits["y_test"], test_s, real_splits["meta_test"]["label_clean"], t1
    )
    classes_present = {r["class"] for r in per_cls}
    assert "BENIGN" in classes_present
    assert "DoS Hulk" in classes_present
    for r in per_cls:
        assert 0.0 <= r["wilson_ci_low"] <= r["recall_or_tnr"] <= r["wilson_ci_high"] <= 1.0

    tr_meta = real_splits["meta_train"]
    train_hashes = set(zip(tr_meta["feat_hash_h1"].tolist(), tr_meta["feat_hash_h2"].tolist()))
    diag = evaluate_dedup_diagnostics(
        y_test=real_splits["y_test"],
        test_scores=test_s,
        meta_test=real_splits["meta_test"],
        train_feat_hashes=train_hashes,
        thresholds_by_fpr={1e-3: t1, 1e-2: t2},
    )
    assert 0.0 < diag["pct_test_rows_unseen_in_train"] < 100.0
    assert 0.0 < diag["pct_test_rows_unique_within_test"] < 100.0


def test_wilson_ci_bounds() -> None:
    lo, hi = wilson_ci(0, 11)
    assert lo == 0.0 and 0.0 < hi < 0.35
    lo2, hi2 = wilson_ci(11, 11)
    assert 0.65 < lo2 < 1.0 and hi2 == 1.0

"""Phase 4 real-row unit tests for benign-only unsupervised detectors and OOF stacking.

Hard Constraint 3 honored: 100% real rows from ``data_derived/dev_sample_15pct_*.parquet``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.nids.pipeline_utils import load_derived_dataset
from src.nids.stacking import ABLATION_SYSTEM_ORDER, run_stacking_pipeline_for_split
from src.nids.unsupervised import BenignIsolationForest, BenignPCAReconstruction


@pytest.fixture(scope="module")
def real_slice() -> dict[str, np.ndarray]:
    X_df, meta_df, _ = load_derived_dataset("data_derived", use_dev_sample=True)

    # Real stratified slice covering all 5 chronological oof_blocks in train + real val & test slices
    tr_meta = meta_df.loc[meta_df["split"] == "train"]
    tr_parts = [grp.iloc[:120] for _, grp in tr_meta.groupby(["oof_block", "y_binary"], sort=True)]
    tr_sub = pd.concat(tr_parts, axis=0)

    va_meta = meta_df.loc[meta_df["split"] == "val"]
    va_sub = pd.concat([grp.iloc[:200] for _, grp in va_meta.groupby("y_binary", sort=True)], axis=0)

    te_meta = meta_df.loc[meta_df["split"] == "test"]
    te_sub = pd.concat([grp.iloc[:200] for _, grp in te_meta.groupby("y_binary", sort=True)], axis=0)

    return {
        "X_train": X_df.loc[tr_sub.index].to_numpy(dtype=np.float32),
        "y_train": tr_sub["y_binary"].to_numpy(dtype=np.int8),
        "oof_groups": tr_sub["oof_block"].to_numpy(dtype=np.int16),
        "X_val": X_df.loc[va_sub.index].to_numpy(dtype=np.float32),
        "y_val": va_sub["y_binary"].to_numpy(dtype=np.int8),
        "X_test": X_df.loc[te_sub.index].to_numpy(dtype=np.float32),
        "y_test": te_sub["y_binary"].to_numpy(dtype=np.int8),
    }


def test_unsupervised_detectors_reject_attack_labels_and_score_real_rows(real_slice: dict[str, np.ndarray]) -> None:
    X_tr = real_slice["X_train"]
    y_tr = real_slice["y_train"]

    with pytest.raises(ValueError, match="Protocol P4 violation"):
        BenignIsolationForest(n_estimators=10, max_samples=128, random_state=42).fit(X_tr, y_tr)
    with pytest.raises(ValueError, match="Protocol P4 violation"):
        BenignPCAReconstruction(n_components=5, random_state=42).fit(X_tr, y_tr)

    benign_mask = y_tr == 0
    X_b = X_tr[benign_mask]
    y_b = y_tr[benign_mask]

    if_det = BenignIsolationForest(n_estimators=20, max_samples=256, random_state=42).fit(X_b, y_b)
    pca_det = BenignPCAReconstruction(n_components=8, random_state=42).fit(X_b, y_b)

    assert if_det.fit_rows_ == int(benign_mask.sum())
    assert pca_det.fit_rows_ == int(benign_mask.sum())

    s_if = if_det.score(real_slice["X_val"])
    s_pca = pca_det.score(real_slice["X_val"])
    assert np.isfinite(s_if).all() and np.isfinite(s_pca).all()
    assert set(np.unique(if_det.predict_binary(s_if)).tolist()).issubset({0.0, 1.0})
    assert set(np.unique(pca_det.predict_binary(s_pca)).tolist()).issubset({0.0, 1.0})


def test_stacking_pipeline_oof_isolation_and_all_rungs(real_slice: dict[str, np.ndarray]) -> None:
    out = run_stacking_pipeline_for_split(
        X_train=real_slice["X_train"],
        y_train=real_slice["y_train"],
        oof_groups=real_slice["oof_groups"],
        X_val=real_slice["X_val"],
        y_val=real_slice["y_val"],
        X_test=real_slice["X_test"],
        seed=42,
        rf_n_estimators=15,
        gbdt_n_estimators=20,
        if_n_estimators=15,
        if_max_samples=256,
        pca_n_components=8,
    )

    # All 7 ablation systems must emit finite val & test scores of exact length
    for sys_name in ABLATION_SYSTEM_ORDER:
        assert sys_name in out["scores"]
        vs = out["scores"][sys_name]["val"]
        ts = out["scores"][sys_name]["test"]
        assert len(vs) == len(real_slice["X_val"]) and np.isfinite(vs).all()
        assert len(ts) == len(real_slice["X_test"]) and np.isfinite(ts).all()

    # Verify benign-only fit counts and disjoint OOF groups on every unsupervised fold
    y_tr = real_slice["y_train"]
    g_tr = real_slice["oof_groups"]
    assert len(out["unsup_fold_audit"]) == 5
    for info in out["unsup_fold_audit"]:
        assert set(info["train_groups"]).isdisjoint(info["val_groups"])
        expected_benign = int(np.sum((y_tr == 0) & np.isin(g_tr, info["train_groups"])))
        assert info["benign_fit_rows"] == expected_benign

    # Verify disjoint OOF groups on every supervised base learner fold
    for bname, audits in out["sup_fold_audit"].items():
        assert len(audits) == 5, f"Expected 5 OOF folds for {bname}"
        for info in audits:
            assert set(info["train_groups"]).isdisjoint(info["val_groups"])

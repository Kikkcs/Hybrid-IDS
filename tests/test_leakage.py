"""Phase 2 leakage unit tests — strictly on real rows cut from CIC-IDS2017 Improved.

Hard Constraint 3 honored: zero hand-built toy arrays or synthetic rows.
Every test operates on real rows from ``data_derived/dev_sample_15pct_*.parquet``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.nids.pipeline_utils import (
    FORBIDDEN_FEATURE_COLUMNS,
    assert_benign_only_labels,
    assert_feature_hygiene,
    fit_train_only_scaler,
    generate_group_oof_scores,
    load_derived_dataset,
)


@pytest.fixture(scope="module")
def dev_dataset() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Load the seeded 15% real-row derived dataset once per test module."""
    return load_derived_dataset("data_derived", use_dev_sample=True)


def test_no_identifiers_in_features_and_finite_float32(dev_dataset: tuple[pd.DataFrame, pd.DataFrame, list[str]]) -> None:
    X_df, meta_df, feature_cols = dev_dataset

    assert len(feature_cols) == 82
    assert set(feature_cols).isdisjoint(FORBIDDEN_FEATURE_COLUMNS)
    assert all(dt == np.float32 for dt in X_df.dtypes)
    assert np.isfinite(X_df.to_numpy()).all(), "Derived float32 features must contain zero NaN/Inf."

    # Verify the hygiene guard rejects real metadata columns if mistakenly added to X
    for real_meta_col in ["Src IP", "Dst IP", "Src Port", "Dst Port", "Flow ID", "Timestamp"]:
        assert real_meta_col in meta_df.columns
        with pytest.raises(ValueError, match="Protocol P1 violation"):
            assert_feature_hygiene(feature_cols + [real_meta_col])


def test_no_row_or_flow_overlap_between_splits(dev_dataset: tuple[pd.DataFrame, pd.DataFrame, list[str]]) -> None:
    _, meta_df, _ = dev_dataset

    split_names = ["train", "val", "test", "open_world_only"]
    assert set(meta_df["split"].unique()) == set(split_names)

    uid_sets = {s: set(meta_df.loc[meta_df["split"] == s, "row_uid"].tolist()) for s in split_names}
    day_id_sets = {
        s: set(zip(meta_df.loc[meta_df["split"] == s, "day"], meta_df.loc[meta_df["split"] == s, "id"]))
        for s in split_names
    }
    flow_ts_sets = {
        s: set(zip(meta_df.loc[meta_df["split"] == s, "Flow ID"], meta_df.loc[meta_df["split"] == s, "Timestamp"]))
        for s in split_names
    }

    for i, s1 in enumerate(split_names):
        assert len(uid_sets[s1]) > 0
        for s2 in split_names[i + 1 :]:
            assert uid_sets[s1].isdisjoint(uid_sets[s2]), f"row_uid overlap between {s1} and {s2}"
            assert day_id_sets[s1].isdisjoint(day_id_sets[s2]), f"(day, id) overlap between {s1} and {s2}"
            assert flow_ts_sets[s1].isdisjoint(flow_ts_sets[s2]), f"(Flow ID, Timestamp) overlap between {s1} and {s2}"


def test_strict_chronological_order_within_every_stratum(dev_dataset: tuple[pd.DataFrame, pd.DataFrame, list[str]]) -> None:
    _, meta_df, _ = dev_dataset

    known_df = meta_df.loc[~meta_df["is_tiny_class"]]
    for (day, lbl), grp in known_df.groupby(["day", "label_clean"], sort=True):
        tr = grp.loc[grp["split"] == "train"]
        va = grp.loc[grp["split"] == "val"]
        te = grp.loc[grp["split"] == "test"]

        assert len(tr) > 0 and len(va) > 0 and len(te) > 0, f"Missing split in ({day}, {lbl})"
        assert tr["Timestamp"].max() < va["Timestamp"].min(), f"train/val timestamp overlap in ({day}, {lbl})"
        assert va["Timestamp"].max() < te["Timestamp"].min(), f"val/test timestamp overlap in ({day}, {lbl})"

        # Verify strict chronological separation across OOF blocks inside train
        blocks = sorted(tr["oof_block"].unique().tolist())
        assert blocks == [0, 1, 2, 3, 4], f"Expected OOF blocks 0..4 in ({day}, {lbl}), got {blocks}"
        for b in range(4):
            ts_prev_max = tr.loc[tr["oof_block"] == b, "Timestamp"].max()
            ts_next_min = tr.loc[tr["oof_block"] == b + 1, "Timestamp"].min()
            assert ts_prev_max < ts_next_min, f"OOF block {b}/{b+1} timestamp overlap in ({day}, {lbl})"


def test_no_binary_label_conflicts_remain(dev_dataset: tuple[pd.DataFrame, pd.DataFrame, list[str]]) -> None:
    _, meta_df, _ = dev_dataset

    n_unique_y = meta_df.groupby(["feat_hash_h1", "feat_hash_h2"])["y_binary"].nunique()
    conflicts = int((n_unique_y > 1).sum())
    assert conflicts == 0, f"Found {conflicts} binary BENIGN-vs-ATTACK feature conflicts after cleaning!"

    # Regression guard against silent hash collapse across CSV chunks
    chunk_ids = (meta_df["id"] - 1) // 100_000
    per_chunk_uniq = meta_df.groupby([meta_df["day"], chunk_ids])["feat_hash_h1"].nunique()
    assert (per_chunk_uniq > 100).all(), f"Suspicious hash collapse detected: {per_chunk_uniq[per_chunk_uniq <= 100].to_dict()}"


def test_tiny_classes_isolated_in_open_world_only(dev_dataset: tuple[pd.DataFrame, pd.DataFrame, list[str]]) -> None:
    _, meta_df, _ = dev_dataset

    expected_tiny = {
        "Heartbleed",
        "Infiltration",
        "Web Attack - Brute Force",
        "Web Attack - SQL Injection",
        "Web Attack - XSS",
    }
    actual_tiny = set(meta_df.loc[meta_df["is_tiny_class"], "label_clean"].unique().tolist())
    assert actual_tiny == expected_tiny

    # Zero tiny-class rows may appear in known-attack train/val/test
    known_labels = set(meta_df.loc[meta_df["split"].isin(["train", "val", "test"]), "label_clean"].unique().tolist())
    assert expected_tiny.isdisjoint(known_labels)

    # All tiny-class rows must reside in open_world_only
    assert set(meta_df.loc[meta_df["is_tiny_class"], "split"].unique().tolist()) == {"open_world_only"}


def test_lofo_portscan_merge_prevents_cross_day_leak(dev_dataset: tuple[pd.DataFrame, pd.DataFrame, list[str]]) -> None:
    _, meta_df, _ = dev_dataset

    ps_mask = meta_df["label_clean"].isin(["Portscan", "Infiltration - Portscan"])
    assert ps_mask.sum() > 0
    assert set(meta_df.loc[ps_mask, "lofo_family"].unique().tolist()) == {"Portscan_All"}


def test_scaler_fit_on_train_only_no_val_test_snooping(dev_dataset: tuple[pd.DataFrame, pd.DataFrame, list[str]]) -> None:
    X_df, meta_df, _ = dev_dataset

    # Slice real rows from train, val, and test (contiguous slices preserving chronological order)
    tr_idx = meta_df.index[meta_df["split"] == "train"][:5000]
    va_idx = meta_df.index[meta_df["split"] == "val"][:2000]
    te_idx = meta_df.index[meta_df["split"] == "test"][:2000]

    X_tr = X_df.loc[tr_idx].to_numpy(dtype=np.float32)
    X_va = X_df.loc[va_idx].to_numpy(dtype=np.float32)
    X_te = X_df.loc[te_idx].to_numpy(dtype=np.float32)

    scaler, X_tr_s, X_va_s, X_te_s = fit_train_only_scaler(X_tr, X_va, X_te)
    assert X_va_s is not None and X_te_s is not None
    assert scaler.n_samples_seen_ == len(X_tr)

    # Exact match with independent train-only StandardScaler
    ref_scaler = StandardScaler().fit(X_tr)
    assert np.allclose(scaler.mean_, ref_scaler.mean_, rtol=0, atol=1e-7)
    assert np.allclose(scaler.scale_, ref_scaler.scale_, rtol=0, atol=1e-7)

    # Must strictly differ from a leaky scaler fit on train + val together
    leaky_scaler = StandardScaler().fit(np.vstack([X_tr, X_va]))
    assert not np.allclose(scaler.mean_, leaky_scaler.mean_, rtol=0, atol=1e-6)


def test_oof_no_row_scored_by_model_trained_on_it(dev_dataset: tuple[pd.DataFrame, pd.DataFrame, list[str]]) -> None:
    X_df, meta_df, _ = dev_dataset

    # Take a balanced real slice of unique-feature training rows spanning all 5 chronological oof_blocks
    tr_meta = meta_df.loc[meta_df["split"] == "train"].drop_duplicates(subset=["feat_hash_h1", "feat_hash_h2"])
    picked_parts = []
    for (_, _), grp in tr_meta.groupby(["oof_block", "y_binary"], sort=True):
        picked_parts.append(grp.iloc[:200])
    sub_meta = pd.concat(picked_parts, axis=0)
    sub_X = X_df.loc[sub_meta.index].to_numpy(dtype=np.float32)
    sub_y = sub_meta["y_binary"].to_numpy(dtype=np.int8)
    sub_groups = sub_meta["oof_block"].to_numpy(dtype=np.int16)

    # Spy estimator wraps a real DecisionTreeClassifier and hashes every row seen in fit()
    # to prove ZERO rows scored in predict_proba() were in that fold's training matrix.
    fold_overlap_checks: list[tuple[int, int]] = []

    class _RowOverlapSpyTree:
        def __init__(self) -> None:
            self._clf = DecisionTreeClassifier(max_depth=3, random_state=42)
            self._train_row_signatures: set[bytes] = set()

        def fit(self, X: np.ndarray, y: np.ndarray) -> "_RowOverlapSpyTree":
            self._train_row_signatures = {row.tobytes() for row in X}
            self._clf.fit(X, y)
            self._train_n = len(X)
            return self

        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            val_sigs = {row.tobytes() for row in X}
            assert self._train_row_signatures.isdisjoint(val_sigs), "OOF row was scored by a model that trained on it!"
            fold_overlap_checks.append((self._train_n, len(X)))
            return self._clf.predict_proba(X)

    oof_scores, fold_audit = generate_group_oof_scores(
        estimator_factory=_RowOverlapSpyTree,
        X_train=sub_X,
        y_train=sub_y,
        groups=sub_groups,
        benign_only_fit=False,
    )

    assert len(oof_scores) == len(sub_X)
    assert np.isfinite(oof_scores).all()
    assert len(fold_audit) == 5
    assert sum(va_n for _, va_n in fold_overlap_checks) == len(sub_X)

    # Every fold must have completely disjoint train_groups and val_groups, covering all 5 blocks
    val_groups_seen = []
    for info in fold_audit:
        assert set(info["train_groups"]).isdisjoint(info["val_groups"])
        assert info["train_rows"] + info["val_rows"] == len(sub_X)
        val_groups_seen.extend(info["val_groups"])
    assert sorted(val_groups_seen) == [0, 1, 2, 3, 4]


def test_benign_only_unsupervised_oof_and_guard(dev_dataset: tuple[pd.DataFrame, pd.DataFrame, list[str]]) -> None:
    X_df, meta_df, _ = dev_dataset

    tr_meta = meta_df.loc[meta_df["split"] == "train"]
    picked_parts = []
    for (_, _), grp in tr_meta.groupby(["oof_block", "y_binary"], sort=True):
        picked_parts.append(grp.iloc[:150])
    sub_meta = pd.concat(picked_parts, axis=0)
    sub_X = X_df.loc[sub_meta.index].to_numpy(dtype=np.float32)
    sub_y = sub_meta["y_binary"].to_numpy(dtype=np.int8)
    sub_groups = sub_meta["oof_block"].to_numpy(dtype=np.int16)

    # Confirm the Protocol P4 guard rejects real slices containing attack rows
    with pytest.raises(ValueError, match="Protocol P4 violation"):
        assert_benign_only_labels(sub_y)

    # Run real PCA reconstruction error with benign_only_fit=True across all 5 OOF blocks
    def _pca_recon_error(est: tuple[StandardScaler, PCA], X_eval: np.ndarray) -> np.ndarray:
        scaler, pca = est
        Xs = scaler.transform(X_eval)
        recon = pca.inverse_transform(pca.transform(Xs))
        return np.mean((Xs - recon) ** 2, axis=1)

    class _BenignPCADetector:
        def fit(self, X: np.ndarray) -> "_BenignPCADetector":
            self.scaler = StandardScaler().fit(X)
            Xs = self.scaler.transform(X)
            self.pca = PCA(n_components=5, random_state=42).fit(Xs)
            return self

        def score(self, X: np.ndarray) -> np.ndarray:
            return _pca_recon_error((self.scaler, self.pca), X)

    oof_scores, fold_audit = generate_group_oof_scores(
        estimator_factory=_BenignPCADetector,
        X_train=sub_X,
        y_train=sub_y,
        groups=sub_groups,
        benign_only_fit=True,
        score_fn=lambda est, Xv: est.score(Xv),
    )

    assert len(oof_scores) == len(sub_X)
    assert np.isfinite(oof_scores).all()
    for info in fold_audit:
        assert info["benign_only_fit"] is True
        # Since each block has 150 benign + 150 attack, 4 train blocks = 600 benign out of 1200 train rows
        expected_benign = int(np.sum((sub_y == 0) & np.isin(sub_groups, info["train_groups"])))
        assert info["fit_rows"] == expected_benign
        assert info["fit_rows"] < info["train_rows"]

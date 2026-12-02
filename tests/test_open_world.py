"""Phase 5 real-row unit tests for Protocol P5 Leave-One-Family-Out isolation.

Hard Constraint 3 honored: 100% real rows from ``data_derived/dev_sample_15pct_*.parquet``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.nids.open_world import build_lofo_masks
from src.nids.pipeline_utils import load_derived_dataset


@pytest.fixture(scope="module")
def dev_meta() -> pd.DataFrame:
    _, meta_df, _ = load_derived_dataset("data_derived", use_dev_sample=True)
    return meta_df


def test_lofo_masks_strictly_exclude_held_out_family_from_train_and_val(dev_meta: pd.DataFrame) -> None:
    major_families = sorted(
        dev_meta.loc[(dev_meta["split"] == "test") & (dev_meta["y_binary"] == 1), "lofo_family"].unique().tolist()
    )
    assert len(major_families) == 9
    assert "Portscan_All" in major_families

    for fam in major_families:
        masks = build_lofo_masks(dev_meta, held_out_family=fam)

        tr_meta = dev_meta.loc[masks["train"]]
        va_meta = dev_meta.loc[masks["val"]]
        te_b_meta = dev_meta.loc[masks["test_benign"]]
        te_f_meta = dev_meta.loc[masks["test_family"]]

        # Zero rows of held_out_family in train or val
        assert fam not in set(tr_meta["lofo_family"].unique())
        assert fam not in set(va_meta["lofo_family"].unique())

        # Zero tiny classes in train or val
        assert not tr_meta["is_tiny_class"].any()
        assert not va_meta["is_tiny_class"].any()

        # Disjoint row_uids across train, val, and test
        tr_uids = set(tr_meta["row_uid"].tolist())
        va_uids = set(va_meta["row_uid"].tolist())
        te_uids = set(dev_meta.loc[masks["test"], "row_uid"].tolist())
        assert tr_uids.isdisjoint(va_uids)
        assert tr_uids.isdisjoint(te_uids)
        assert va_uids.isdisjoint(te_uids)

        # Verify Portscan_All holds out BOTH Thursday and Friday portscan subtypes
        if fam == "Portscan_All":
            assert "Portscan" not in set(tr_meta["label_clean"].unique())
            assert "Infiltration - Portscan" not in set(tr_meta["label_clean"].unique())
            assert "Portscan" not in set(va_meta["label_clean"].unique())
            assert "Infiltration - Portscan" not in set(va_meta["label_clean"].unique())
            assert set(te_f_meta["label_clean"].unique()) == {"Portscan", "Infiltration - Portscan"}

        # Test benign is strictly BENIGN and non-empty
        assert set(te_b_meta["y_binary"].unique().tolist()) == {0}
        assert set(te_f_meta["y_binary"].unique().tolist()) == {1}


def test_lofo_rejects_benign_holdout(dev_meta: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Cannot hold out BENIGN"):
        build_lofo_masks(dev_meta, held_out_family="BENIGN")

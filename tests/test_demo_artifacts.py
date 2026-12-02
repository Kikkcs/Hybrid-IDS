"""Phase 6 real-row unit tests verifying demo artifacts and zero train/val leakage."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.nids.pipeline_utils import FORBIDDEN_FEATURE_COLUMNS, assert_feature_hygiene


DEMO_DIR = Path("artifacts/demo")


def test_demo_artifacts_exist_and_stay_compact() -> None:
    bundle_path = DEMO_DIR / "demo_bundle.joblib"
    meta_path = DEMO_DIR / "meta.json"
    sample_path = DEMO_DIR / "sample_real_flows.csv"

    assert bundle_path.exists()
    assert meta_path.exists()
    assert sample_path.exists()

    # Ensure bundle stays lightweight for Streamlit Community Cloud
    assert bundle_path.stat().st_size < 25 * 1024 * 1024, "Demo bundle exceeds 25 MB!"


def test_demo_sample_contains_only_real_held_out_splits_and_scores_cleanly() -> None:
    meta = json.loads((DEMO_DIR / "meta.json").read_text(encoding="utf-8"))
    bundle = joblib.load(DEMO_DIR / "demo_bundle.joblib")
    sample_df = pd.read_csv(DEMO_DIR / "sample_real_flows.csv")

    feature_cols = meta["feature_columns"]
    assert len(feature_cols) == 82
    assert_feature_hygiene(feature_cols)
    assert set(feature_cols).isdisjoint(FORBIDDEN_FEATURE_COLUMNS)

    # Zero train or val rows allowed in the demo sample
    splits = set(sample_df["split"].unique().tolist())
    assert splits.issubset({"test", "open_world_only"}), f"Unexpected splits in demo sample: {splits}"
    assert "train" not in splits and "val" not in splits

    # Score all real demo rows cleanly with all 3 bundled models
    X_eval = sample_df[feature_cols].to_numpy(dtype=np.float32)
    assert np.isfinite(X_eval).all()

    rf_s = bundle["rung1_rf"].predict_proba(X_eval)[:, 1]
    if_s = bundle["unsup_if"].score(X_eval)
    pca_s = bundle["unsup_pca"].score(X_eval)
    assert np.isfinite(rf_s).all() and np.isfinite(if_s).all() and np.isfinite(pca_s).all()


def test_streamlit_app_renders_all_tabs_without_errors() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file("app.py", default_timeout=30)
    at.run()
    assert not at.exception, f"Streamlit app raised exception: {at.exception}"
    assert len(at.tabs) == 4
    assert len(at.dataframe) >= 6

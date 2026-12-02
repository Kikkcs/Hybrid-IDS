"""Streamlit Demo — Leak-Free Mixed-Algorithm NIDS Benchmark & Artifact Explorer.

Reads ONLY saved, versioned artifacts from ``artifacts/`` (zero training at runtime,
zero raw captures, zero synthetic rows). Automatically displays full-dataset Colab
results if present under ``artifacts/phase*_full/``, otherwise displays the verified
local 15% real-row dev results with an explicit scope banner.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st


REPO_ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
DEMO_DIR = ARTIFACTS_DIR / "demo"


st.set_page_config(
    page_title="Leak-Free NIDS Benchmark & Explorer",
    layout="wide",
)


@st.cache_resource
def load_demo_bundle() -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame]:
    meta = json.loads((DEMO_DIR / "meta.json").read_text(encoding="utf-8"))
    bundle = joblib.load(DEMO_DIR / "demo_bundle.joblib")
    sample_df = pd.read_csv(DEMO_DIR / "sample_real_flows.csv")
    return bundle, meta, sample_df


@st.cache_data
def load_phase_tables(phase_prefix: str) -> tuple[str, Path | None]:
    full_dir = ARTIFACTS_DIR / f"{phase_prefix}_full"
    dev_dir = ARTIFACTS_DIR / f"{phase_prefix}_dev"
    if full_dir.exists() and any(full_dir.glob("*.csv")):
        return "full (2.1M rows, Colab)", full_dir
    if dev_dir.exists() and any(dev_dir.glob("*.csv")):
        return "dev_15pct (15% real-row sample, 314,719 rows)", dev_dir
    return "missing", None


def main() -> None:
    bundle, meta, sample_df = load_demo_bundle()

    p3_scope, p3_dir = load_phase_tables("phase3_baselines")
    p4_scope, p4_dir = load_phase_tables("phase4_stacking")
    p5_scope, p5_dir = load_phase_tables("phase5_open_world")

    st.title("Leak-Free Mixed-Algorithm NIDS — Benchmark & Artifact Explorer")
    st.caption(
        f"Dataset: **{meta['dataset_name']}** (`{meta['dataset_release']}`) | "
        f"Demo artifact commit: `{meta['git_commit']}` | "
        f"Features: `{meta['feature_count']}` flow stats (zero IPs, ports, timestamps, or Flow IDs)"
    )

    with st.sidebar:
        st.header("Provenance & Scope")
        st.markdown(
            f"- **Phase 3 Baselines**: `{p3_scope}`\n"
            f"- **Phase 4 Stacking**: `{p4_scope}`\n"
            f"- **Phase 5 Open-World LOFO**: `{p5_scope}`\n"
            f"- **Protocol P8 (Cross-Dataset)**: `NOT RUN`\n"
            f"- **Perturbation / Robustness**: `NOT APPROVED`"
        )
        st.divider()
        st.header("Operational Alert Budget")
        op_choice = st.radio(
            "Validation-chosen FPR target",
            options=["fpr_0.001", "fpr_0.01"],
            format_func=lambda x: "FPR = 1e-3 (0.1% — ~317 FP/day budget)" if x == "fpr_0.001" else "FPR = 1e-2 (1.0% — ~3,165 FP/day budget)",
        )
        daily_benign = st.number_input(
            "Assumed benign flows / day",
            min_value=1_000,
            max_value=50_000_000,
            value=int(round(meta["daily_flow_rates"]["mean_benign_flows_per_day"])),
            step=10_000,
            help="Default = Phase 1 verified dataset mean (316,513 benign flows/day).",
        )
        st.caption(
            "Thresholds are fixed strictly on validation benign rows (Protocol P3). "
            "All tables are shown verbatim from logged runs."
        )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Known-Attack Baselines (Phase 3)",
            "2. Stacking & Ablation (Phase 4)",
            "3. Open-World LOFO (Phase 5)",
            "4. Live Real-Flow Inspector",
        ]
    )

    # ------------------------------------------------------------------
    # Tab 1: Phase 3 Baselines
    # ------------------------------------------------------------------
    with tab1:
        st.subheader(f"Phase 3 — Protocol P7 Baselines (`{p3_scope}`)")
        if p3_dir is None:
            st.warning("No Phase 3 artifact CSVs found.")
        else:
            p3_sum = pd.read_csv(p3_dir / "baselines_summary.csv")
            p3_cls = pd.read_csv(p3_dir / "baselines_per_class_summary.csv")

            suffix = "1e3" if op_choice == "fpr_0.001" else "1e2"
            disp = pd.DataFrame(
                {
                    "Model": p3_sum["model"],
                    "Seeds": p3_sum["n_seeds"],
                    "Test PR-AUC": p3_sum["test_pr_auc_mean"].round(4),
                    "Bounded AUC (<=1e-2)": p3_sum["test_bounded_roc_auc_1e2_norm_mean"].round(4),
                    f"TPR @{suffix}": p3_sum[f"test_tpr_at_{suffix}_mean"].round(4),
                    f"FPR @{suffix}": p3_sum[f"test_fpr_at_{suffix}_mean"].round(5),
                    f"Precision @{suffix}": p3_sum[f"test_prec_at_{suffix}_mean"].round(4),
                    f"MCC @{suffix}": p3_sum[f"test_mcc_at_{suffix}_mean"].round(4),
                    "Est. FP Alerts / Day": (p3_sum[f"test_fpr_at_{suffix}_mean"] * daily_benign).round(1),
                    "Unseen-in-Train PR-AUC": p3_sum["unseen_test_pr_auc_mean"].round(4),
                }
            )
            st.dataframe(disp, use_container_width=True, hide_index=True)

            st.markdown(f"**Per-Class Recall / Specificity at `{op_choice}` (5-seed mean)**")
            sub_cls = p3_cls.loc[p3_cls["operating_point"] == op_choice]
            piv = sub_cls.pivot(index="class", columns="model", values="recall_or_tnr_mean").round(4)
            support_map = sub_cls.groupby("class")["support"].first()
            piv.insert(0, "Test Support", support_map)
            st.dataframe(piv, use_container_width=True)

    # ------------------------------------------------------------------
    # Tab 2: Phase 4 Stacking & Ablation
    # ------------------------------------------------------------------
    with tab2:
        st.subheader(f"Phase 4 — Protocol P4/P9 Stacking & Ablation Ladder (`{p4_scope}`)")
        if p4_dir is None:
            st.warning("No Phase 4 artifact CSVs found.")
        else:
            p4_sum = pd.read_csv(p4_dir / "ablation_summary.csv")
            p4_del = pd.read_csv(p4_dir / "ablation_deltas_vs_rung1.csv")

            suffix = "1e3" if op_choice == "fpr_0.001" else "1e2"
            disp4 = pd.DataFrame(
                {
                    "System": p4_sum["system"],
                    "Seeds": p4_sum["n_seeds"],
                    "Test PR-AUC": p4_sum["test_pr_auc_mean"].round(4),
                    "Bounded AUC (<=1e-2)": p4_sum["test_bounded_roc_auc_1e2_norm_mean"].round(4),
                    f"TPR @{suffix}": p4_sum[f"test_tpr_at_{suffix}_mean"].round(4),
                    f"FPR @{suffix}": p4_sum[f"test_fpr_at_{suffix}_mean"].round(5),
                    f"MCC @{suffix}": p4_sum[f"test_mcc_at_{suffix}_mean"].round(4),
                    "Est. FP Alerts / Day": (p4_sum[f"test_fpr_at_{suffix}_mean"] * daily_benign).round(1),
                }
            )
            st.dataframe(disp4, use_container_width=True, hide_index=True)

            st.markdown("**Paired Deltas vs. `rung1_single_best_tree` (Negative values = worse than Rung 1)**")
            st.dataframe(p4_del.round(5), use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # Tab 3: Phase 5 Open-World LOFO
    # ------------------------------------------------------------------
    with tab3:
        st.subheader(f"Phase 5 — Protocol P5 Open-World Leave-One-Family-Out (`{p5_scope}`)")
        st.info(
            "Each attack family is held out across the ENTIRE pipeline (absent from base learners, "
            "meta-learners, and validation threshold selection). Protocol P8 (Cross-Dataset) = **NOT RUN**; "
            "Perturbation / Robustness = **NOT APPROVED**."
        )
        if p5_dir is None:
            st.warning("No Phase 5 artifact CSVs found.")
        else:
            p5_agg = pd.read_csv(p5_dir / "lofo_aggregate_by_system.csv")
            p5_fam = pd.read_csv(p5_dir / "lofo_per_family_summary.csv")
            p5_wil = pd.read_csv(p5_dir / "lofo_wilcoxon_vs_rung1.csv")

            scope_pick = st.selectbox(
                "Family Cohort",
                options=["major_lofo_9", "tiny_open_world_5", "all_unseen_14"],
                format_func=lambda x: {
                    "major_lofo_9": "9 Major LOFO Families",
                    "tiny_open_world_5": "5 Tiny open_world_only Families (<100 rows)",
                    "all_unseen_14": "All 14 Unseen Attack Families Combined",
                }[x],
            )
            st.dataframe(
                p5_agg.loc[p5_agg["scope"] == scope_pick].round(4),
                use_container_width=True,
                hide_index=True,
            )

            rec_col = "recall_at_1e3_mean" if op_choice == "fpr_0.001" else "recall_at_1e2_mean"
            st.markdown(f"**Per-Family Unseen Recall Matrix (`{op_choice}`)**")
            piv5 = p5_fam.pivot(index=["cohort", "held_out_family", "support"], columns="system", values=rec_col).round(4)
            st.dataframe(piv5, use_container_width=True)

            st.markdown("**Paired Wilcoxon Signed-Rank Tests vs. `rung1_single_best_tree`**")
            st.dataframe(p5_wil.round(5), use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # Tab 4: Live Real-Flow Inspector (Saved Bundle on Real Held-Out Rows)
    # ------------------------------------------------------------------
    with tab4:
        st.subheader("Live Offline Scoring on Real Held-Out Flows (`artifacts/demo/sample_real_flows.csv`)")
        st.caption(
            f"Loaded `{len(sample_df)}` strictly real rows drawn ONLY from `test` and `open_world_only` "
            f"(zero train/val rows, zero synthetic rows). Models loaded from `demo_bundle.joblib` "
            f"(`{meta['artifacts']['demo_bundle.joblib']['size_mb']} MB`)."
        )

        split_filter = st.multiselect(
            "Filter by split",
            options=sorted(sample_df["split"].unique().tolist()),
            default=sorted(sample_df["split"].unique().tolist()),
        )
        cls_options = sorted(sample_df.loc[sample_df["split"].isin(split_filter), "label_clean"].unique().tolist())
        selected_classes = st.multiselect(
            "Filter by true class (try selecting BENIGN + Heartbleed or Infiltration to compare RF vs. IsolationForest)",
            options=cls_options,
            default=[c for c in ["BENIGN", "DoS Hulk", "DoS Slowhttptest", "Heartbleed", "Infiltration"] if c in cls_options],
        )

        sub_df = sample_df.loc[
            sample_df["split"].isin(split_filter) & sample_df["label_clean"].isin(selected_classes)
        ].reset_index(drop=True)

        if sub_df.empty:
            st.warning("Select at least one split and class above to score real flows.")
        else:
            feat_cols: list[str] = meta["feature_columns"]
            X_eval = sub_df[feat_cols].to_numpy(dtype=np.float32)

            rf_s = bundle["rung1_rf"].predict_proba(X_eval)[:, 1]
            if_s = bundle["unsup_if"].score(X_eval)
            pca_s = bundle["unsup_pca"].score(X_eval)

            tau_rf = float(meta["thresholds"]["rung1_rf"][op_choice]["threshold"])
            tau_if = float(meta["thresholds"]["unsup_if"][op_choice]["threshold"])
            tau_pca = float(meta["thresholds"]["unsup_pca"][op_choice]["threshold"])

            rf_alert = rf_s >= tau_rf
            if_alert = if_s >= tau_if
            pca_alert = pca_s >= tau_pca

            scored = pd.DataFrame(
                {
                    "row_uid": sub_df["row_uid"],
                    "day": sub_df["day"],
                    "split": sub_df["split"],
                    "true_label": sub_df["label_clean"],
                    "rf_score": np.round(rf_s, 4),
                    "rf_alert": rf_alert,
                    "if_score": np.round(if_s, 4),
                    "if_alert": if_alert,
                    "pca_score": np.round(pca_s, 4),
                    "pca_alert": pca_alert,
                }
            )

            # Per-class detection rate summary on selected real rows
            grp_rows = []
            for lbl, grp in scored.groupby("true_label", sort=True):
                grp_rows.append(
                    {
                        "True Class": lbl,
                        "Rows": len(grp),
                        "Rung1 RF Flag Rate": round(float(grp["rf_alert"].mean()), 4),
                        "Unsup IsolationForest Flag Rate": round(float(grp["if_alert"].mean()), 4),
                        "Unsup PCA Flag Rate": round(float(grp["pca_alert"].mean()), 4),
                    }
                )
            st.markdown(f"**Detection / Flag Rate Summary at `{op_choice}`**")
            st.dataframe(pd.DataFrame(grp_rows), use_container_width=True, hide_index=True)

            st.markdown("**Per-Flow Scores (first 100 selected real flows)**")
            st.dataframe(scored.head(100), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()

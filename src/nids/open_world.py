"""Phase 5 Open-World Leave-One-Family-Out (LOFO) evaluation enforcing Protocol P5.

Protocol enforcement:
- P5: Holds out each attack family (``lofo_family``, with ``Portscan`` + ``Infiltration - Portscan``
  merged into ``Portscan_All``) across the ENTIRE pipeline: absent from supervised base learners,
  unsupervised detectors, stacking meta-learners, and validation threshold selection.
- Tiny classes (<100 confirmed rows: Heartbleed, Infiltration, Web Attack Brute Force / SQLi / XSS)
  reside exclusively in ``open_world_only`` (never in train or val) and are evaluated with exact
  sample counts and Wilson 95% confidence intervals.
- P6: Reports unseen-family recall + Wilson 95% CIs at validation-chosen FPR=1e-3 and 1e-2,
  unseen-vs-test-benign PR-AUC / ROC-AUC / bounded ROC-AUC, and paired Wilcoxon signed-rank tests
  across attack families against ``rung1_single_best_tree``.
- P8 (Cross-Dataset): Explicitly logged as ``NOT_RUN`` (no second dataset supplied).
- Perturbation / Robustness: Explicitly logged as ``NOT_APPROVED`` (not run).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import time
from typing import Any

import numpy as np
import pandas as pd

from src.nids.config import REPO_ROOT, load_yaml, resolve_path
from src.nids.metrics import (
    evaluate_binary_scores,
    paired_wilcoxon,
    select_threshold_at_fpr,
    wilson_ci,
)
from src.nids.pipeline_utils import load_derived_dataset
from src.nids.stacking import (
    ABLATION_SYSTEM_ORDER,
    _available_supervised_base_names,
    run_stacking_pipeline_for_split,
)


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


def _slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def build_lofo_masks(
    meta_df: pd.DataFrame,
    held_out_family: str,
    benign_label: str = "BENIGN",
) -> dict[str, np.ndarray]:
    """Construct strictly leak-free train, val, and test masks for holding out ``held_out_family``.

    Guarantees:
    - ``held_out_family`` is 100% absent from ``train`` and ``val`` (and tiny classes remain excluded).
    - ``test`` contains strictly chronological ``split == "test"`` BENIGN rows + ``split == "test"``
      rows of ``held_out_family``.
    """
    if held_out_family == benign_label:
        raise ValueError("Cannot hold out BENIGN as an attack family.")

    fam_col = meta_df["lofo_family"].to_numpy()
    split_col = meta_df["split"].to_numpy()
    is_tiny = meta_df["is_tiny_class"].to_numpy()

    train_mask = (split_col == "train") & (~is_tiny) & (fam_col != held_out_family)
    val_mask = (split_col == "val") & (~is_tiny) & (fam_col != held_out_family)
    test_benign_mask = (split_col == "test") & (fam_col == benign_label)
    test_family_mask = (split_col == "test") & (fam_col == held_out_family)
    test_mask = test_benign_mask | test_family_mask

    # Hard Protocol P5 zero-leakage assertions
    if np.any(fam_col[train_mask] == held_out_family):
        raise AssertionError(f"Protocol P5 violation: {held_out_family} leaked into LOFO train!")
    if np.any(fam_col[val_mask] == held_out_family):
        raise AssertionError(f"Protocol P5 violation: {held_out_family} leaked into LOFO val!")
    if np.any(is_tiny[train_mask]) or np.any(is_tiny[val_mask]):
        raise AssertionError("Protocol P5 violation: tiny open_world_only rows leaked into train/val!")
    if not np.any(test_family_mask):
        raise ValueError(f"Held-out family {held_out_family!r} has zero rows in split=='test'.")
    if not np.any(test_benign_mask):
        raise ValueError("Zero test BENIGN rows available for LOFO evaluation.")

    return {
        "train": train_mask,
        "val": val_mask,
        "test": test_mask,
        "test_benign": test_benign_mask,
        "test_family": test_family_mask,
    }


def _evaluate_unseen_family_scores(
    y_val: np.ndarray,
    val_scores: np.ndarray,
    test_benign_scores: np.ndarray,
    test_family_scores: np.ndarray,
    target_fprs: list[float],
) -> dict[str, Any]:
    """Evaluate a single system on one unseen attack family vs. chronological test benign."""
    val_thresholds: dict[str, Any] = {}
    thresholds_by_fpr: dict[float, float] = {}
    for tfpr in target_fprs:
        tinfo = select_threshold_at_fpr(y_val, val_scores, tfpr)
        val_thresholds[f"fpr_{tfpr:g}"] = tinfo
        thresholds_by_fpr[tfpr] = tinfo["threshold"]

    y_eval = np.concatenate(
        [
            np.zeros(len(test_benign_scores), dtype=np.int8),
            np.ones(len(test_family_scores), dtype=np.int8),
        ]
    )
    s_eval = np.concatenate([test_benign_scores, test_family_scores]).astype(np.float64)
    bin_metrics = evaluate_binary_scores(y_eval, s_eval, thresholds_by_fpr)

    # Exact Wilson 95% CIs for unseen-family recall at each validation-chosen operating point
    n_fam = int(len(test_family_scores))
    wilson_by_op: dict[str, Any] = {}
    for tfpr in target_fprs:
        op_key = f"fpr_{tfpr:g}"
        tau = thresholds_by_fpr[tfpr]
        k_det = int(np.sum(test_family_scores >= tau))
        lo, hi = wilson_ci(k_det, n_fam)
        wilson_by_op[op_key] = {
            "support": n_fam,
            "detected": k_det,
            "missed": n_fam - k_det,
            "recall": float(k_det / n_fam) if n_fam > 0 else float("nan"),
            "wilson_ci_low": lo,
            "wilson_ci_high": hi,
        }

    return {
        "val_thresholds": val_thresholds,
        "unseen_vs_benign_metrics": bin_metrics,
        "unseen_family_recall": wilson_by_op,
    }


def _aggregate_open_world(
    checkpoints_dir: Path,
    output_dir: Path,
    major_families: list[str],
    seeds: list[int],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Aggregate per-family, cross-family summary, and paired Wilcoxon tables from checkpoints."""
    rows: list[dict[str, Any]] = []

    for seed in seeds:
        # 1. Load 9 major LOFO family checkpoints
        for fam in major_families:
            ckpt = checkpoints_dir / f"lofo_{_slugify(fam)}_seed{seed}.json"
            if not ckpt.exists():
                continue
            blob = json.loads(ckpt.read_text(encoding="utf-8"))
            for sys_name in ABLATION_SYSTEM_ORDER:
                if sys_name not in blob["systems"]:
                    continue
                srec = blob["systems"][sys_name]
                ub = srec["unseen_vs_benign_metrics"]
                r3 = srec["unseen_family_recall"]["fpr_0.001"]
                r2 = srec["unseen_family_recall"]["fpr_0.01"]
                op3 = ub["operating_points"]["fpr_0.001"]
                op2 = ub["operating_points"]["fpr_0.01"]
                rows.append(
                    {
                        "seed": seed,
                        "cohort": "major_lofo",
                        "held_out_family": fam,
                        "system": sys_name,
                        "support": r3["support"],
                        "unseen_vs_benign_pr_auc": ub["pr_auc"],
                        "unseen_vs_benign_roc_auc": ub["roc_auc"],
                        "unseen_vs_benign_bounded_auc_1e2": ub["bounded_roc_auc_1e2_norm"],
                        "recall_at_1e3": r3["recall"],
                        "detected_at_1e3": r3["detected"],
                        "wilson_low_1e3": r3["wilson_ci_low"],
                        "wilson_high_1e3": r3["wilson_ci_high"],
                        "test_benign_fpr_at_1e3": op3["fpr"],
                        "fp_alerts_day_at_1e3": op3["fp_alerts_per_day"],
                        "recall_at_1e2": r2["recall"],
                        "detected_at_1e2": r2["detected"],
                        "wilson_low_1e2": r2["wilson_ci_low"],
                        "wilson_high_1e2": r2["wilson_ci_high"],
                        "test_benign_fpr_at_1e2": op2["fpr"],
                        "fp_alerts_day_at_1e2": op2["fp_alerts_per_day"],
                    }
                )

        # 2. Load 5 tiny open_world_only family checkpoints
        tiny_ckpt = checkpoints_dir / f"tiny_families_seed{seed}.json"
        if tiny_ckpt.exists():
            tblob = json.loads(tiny_ckpt.read_text(encoding="utf-8"))
            for fam, fam_sys in sorted(tblob["tiny_families"].items()):
                for sys_name in ABLATION_SYSTEM_ORDER:
                    if sys_name not in fam_sys:
                        continue
                    srec = fam_sys[sys_name]
                    ub = srec["unseen_vs_benign_metrics"]
                    r3 = srec["unseen_family_recall"]["fpr_0.001"]
                    r2 = srec["unseen_family_recall"]["fpr_0.01"]
                    op3 = ub["operating_points"]["fpr_0.001"]
                    op2 = ub["operating_points"]["fpr_0.01"]
                    rows.append(
                        {
                            "seed": seed,
                            "cohort": "tiny_open_world_only",
                            "held_out_family": fam,
                            "system": sys_name,
                            "support": r3["support"],
                            "unseen_vs_benign_pr_auc": ub["pr_auc"],
                            "unseen_vs_benign_roc_auc": ub["roc_auc"],
                            "unseen_vs_benign_bounded_auc_1e2": ub["bounded_roc_auc_1e2_norm"],
                            "recall_at_1e3": r3["recall"],
                            "detected_at_1e3": r3["detected"],
                            "wilson_low_1e3": r3["wilson_ci_low"],
                            "wilson_high_1e3": r3["wilson_ci_high"],
                            "test_benign_fpr_at_1e3": op3["fpr"],
                            "fp_alerts_day_at_1e3": op3["fp_alerts_per_day"],
                            "recall_at_1e2": r2["recall"],
                            "detected_at_1e2": r2["detected"],
                            "wilson_low_1e2": r2["wilson_ci_low"],
                            "wilson_high_1e2": r2["wilson_ci_high"],
                            "test_benign_fpr_at_1e2": op2["fpr"],
                            "fp_alerts_day_at_1e2": op2["fp_alerts_per_day"],
                        }
                    )

    per_seed_df = pd.DataFrame(rows)
    per_seed_df.to_csv(output_dir / "lofo_per_family_per_seed.csv", index=False)

    # Per-(cohort, held_out_family, system) summary across seeds
    fam_summary_rows: list[dict[str, Any]] = []
    if not per_seed_df.empty:
        for (cohort, fam, sys_name), grp in per_seed_df.groupby(
            ["cohort", "held_out_family", "system"], sort=True
        ):
            r3_vals = grp["recall_at_1e3"].to_numpy(dtype=np.float64)
            r2_vals = grp["recall_at_1e2"].to_numpy(dtype=np.float64)
            pr_vals = grp["unseen_vs_benign_pr_auc"].to_numpy(dtype=np.float64)
            roc_vals = grp["unseen_vs_benign_roc_auc"].to_numpy(dtype=np.float64)
            fam_summary_rows.append(
                {
                    "cohort": cohort,
                    "held_out_family": fam,
                    "system": sys_name,
                    "support": int(grp["support"].iloc[0]),
                    "n_seeds": int(len(grp)),
                    "recall_at_1e3_mean": float(np.mean(r3_vals)),
                    "recall_at_1e3_std": float(np.std(r3_vals, ddof=1)) if len(r3_vals) > 1 else 0.0,
                    "wilson_low_1e3_seed0": float(grp["wilson_low_1e3"].iloc[0]),
                    "wilson_high_1e3_seed0": float(grp["wilson_high_1e3"].iloc[0]),
                    "recall_at_1e2_mean": float(np.mean(r2_vals)),
                    "recall_at_1e2_std": float(np.std(r2_vals, ddof=1)) if len(r2_vals) > 1 else 0.0,
                    "wilson_low_1e2_seed0": float(grp["wilson_low_1e2"].iloc[0]),
                    "wilson_high_1e2_seed0": float(grp["wilson_high_1e2"].iloc[0]),
                    "unseen_pr_auc_mean": float(np.mean(pr_vals)),
                    "unseen_pr_auc_std": float(np.std(pr_vals, ddof=1)) if len(pr_vals) > 1 else 0.0,
                    "unseen_roc_auc_mean": float(np.mean(roc_vals)),
                    "test_benign_fpr_at_1e3_mean": float(grp["test_benign_fpr_at_1e3"].mean()),
                    "test_benign_fpr_at_1e2_mean": float(grp["test_benign_fpr_at_1e2"].mean()),
                }
            )
    fam_summary_df = pd.DataFrame(fam_summary_rows)
    fam_summary_df.to_csv(output_dir / "lofo_per_family_summary.csv", index=False)

    # Cross-family aggregate by system (separately for major_lofo (9) and all_14_unseen)
    agg_rows: list[dict[str, Any]] = []
    if not fam_summary_df.empty:
        for scope_name, scope_df in [
            ("major_lofo_9", fam_summary_df.loc[fam_summary_df["cohort"] == "major_lofo"]),
            ("tiny_open_world_5", fam_summary_df.loc[fam_summary_df["cohort"] == "tiny_open_world_only"]),
            ("all_unseen_14", fam_summary_df),
        ]:
            if scope_df.empty:
                continue
            for sys_name in ABLATION_SYSTEM_ORDER:
                sub = scope_df.loc[scope_df["system"] == sys_name]
                if sub.empty:
                    continue
                r3 = sub["recall_at_1e3_mean"].to_numpy(dtype=np.float64)
                r2 = sub["recall_at_1e2_mean"].to_numpy(dtype=np.float64)
                pr = sub["unseen_pr_auc_mean"].to_numpy(dtype=np.float64)
                agg_rows.append(
                    {
                        "scope": scope_name,
                        "system": sys_name,
                        "n_families": int(len(sub)),
                        "mean_recall_at_1e3": float(np.mean(r3)),
                        "median_recall_at_1e3": float(np.median(r3)),
                        "min_recall_at_1e3": float(np.min(r3)),
                        "max_recall_at_1e3": float(np.max(r3)),
                        "zero_recall_families_at_1e3": int(np.sum(r3 == 0.0)),
                        "mean_recall_at_1e2": float(np.mean(r2)),
                        "median_recall_at_1e2": float(np.median(r2)),
                        "zero_recall_families_at_1e2": int(np.sum(r2 == 0.0)),
                        "mean_unseen_pr_auc": float(np.mean(pr)),
                        "mean_test_benign_fpr_at_1e3": float(sub["test_benign_fpr_at_1e3_mean"].mean()),
                        "mean_test_benign_fpr_at_1e2": float(sub["test_benign_fpr_at_1e2_mean"].mean()),
                    }
                )
    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(output_dir / "lofo_aggregate_by_system.csv", index=False)

    # Paired Wilcoxon signed-rank tests across families vs rung1_single_best_tree
    wilcox_rows: list[dict[str, Any]] = []
    if not fam_summary_df.empty and "rung1_single_best_tree" in fam_summary_df["system"].values:
        for scope_name, scope_df in [
            ("major_lofo_9", fam_summary_df.loc[fam_summary_df["cohort"] == "major_lofo"]),
            ("all_unseen_14", fam_summary_df),
        ]:
            r1 = scope_df.loc[scope_df["system"] == "rung1_single_best_tree"].set_index("held_out_family")
            if r1.empty:
                continue
            for sys_name in ABLATION_SYSTEM_ORDER:
                if sys_name == "rung1_single_best_tree":
                    continue
                sub = scope_df.loc[scope_df["system"] == sys_name].set_index("held_out_family")
                common = r1.index.intersection(sub.index)
                if len(common) == 0:
                    continue
                for metric_col in ("recall_at_1e3_mean", "recall_at_1e2_mean", "unseen_pr_auc_mean"):
                    w = paired_wilcoxon(sub.loc[common, metric_col].to_numpy(), r1.loc[common, metric_col].to_numpy())
                    wilcox_rows.append(
                        {
                            "scope": scope_name,
                            "system": sys_name,
                            "vs": "rung1_single_best_tree",
                            "metric": metric_col,
                            **w,
                        }
                    )
    wilcox_df = pd.DataFrame(wilcox_rows)
    wilcox_df.to_csv(output_dir / "lofo_wilcoxon_vs_rung1.csv", index=False)

    return fam_summary_df, agg_df, wilcox_df


def run_phase5_open_world(
    derived_dir: str | Path = "data_derived",
    experiments_config_path: str | Path = "configs/experiments.yaml",
    output_dir: str | Path = "artifacts/phase5_open_world_dev",
    use_dev_sample: bool = True,
    seeds: list[int] | None = None,
    families: list[str] | None = None,
    rf_n_estimators: int = 80,
    gbdt_n_estimators: int = 300,
    if_n_estimators: int = 100,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run full-pipeline Phase 5 Open-World LOFO evaluation with per-family checkpointing."""
    exp_cfg = load_yaml(experiments_config_path)
    run_seeds = list(seeds) if seeds is not None else [int(s) for s in exp_cfg["seeds"]]
    target_fprs = [float(x) for x in exp_cfg["protocol"]["p3_target_fprs"]]

    out_path = resolve_path(output_dir)
    ckpt_dir = out_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    X_df, meta_df, feature_cols = load_derived_dataset(derived_dir=derived_dir, use_dev_sample=use_dev_sample)
    X_all = X_df.to_numpy(dtype=np.float32)
    y_all = meta_df["y_binary"].to_numpy(dtype=np.int8)
    oof_all = meta_df["oof_block"].to_numpy(dtype=np.int16)

    all_major_families = sorted(
        meta_df.loc[(meta_df["split"] == "test") & (meta_df["y_binary"] == 1), "lofo_family"].unique().tolist()
    )
    run_families = list(families) if families is not None else all_major_families
    tiny_families = sorted(meta_df.loc[meta_df["is_tiny_class"], "label_clean"].unique().tolist())

    git_commit = _get_git_commit()

    for seed in run_seeds:
        print(
            f"\n================ Phase 5 Open-World LOFO: seed={seed} "
            f"(mode={'dev_15pct' if use_dev_sample else 'full'}) ================",
            flush=True,
        )

        # Part A: 9 Major LOFO families (hold out each entire lofo_family through full pipeline)
        for fam in run_families:
            ckpt_file = ckpt_dir / f"lofo_{_slugify(fam)}_seed{seed}.json"
            if ckpt_file.exists() and not overwrite:
                print(f"  [resume] Skipping completed {ckpt_file.name}", flush=True)
                continue

            t0 = time.perf_counter()
            masks = build_lofo_masks(meta_df, held_out_family=fam)
            X_tr, y_tr, g_tr = X_all[masks["train"]], y_all[masks["train"]], oof_all[masks["train"]]
            X_va, y_va = X_all[masks["val"]], y_all[masks["val"]]
            X_te_benign = X_all[masks["test_benign"]]
            X_te_fam = X_all[masks["test_family"]]
            X_te_combined = np.vstack([X_te_benign, X_te_fam])
            n_te_b = len(X_te_benign)

            pipe_out = run_stacking_pipeline_for_split(
                X_train=X_tr,
                y_train=y_tr,
                oof_groups=g_tr,
                X_val=X_va,
                y_val=y_va,
                X_test=X_te_combined,
                seed=seed,
                rf_n_estimators=rf_n_estimators,
                gbdt_n_estimators=gbdt_n_estimators,
                if_n_estimators=if_n_estimators,
            )

            systems_eval: dict[str, Any] = {}
            for sys_name in ABLATION_SYSTEM_ORDER:
                val_s = pipe_out["scores"][sys_name]["val"]
                te_s = pipe_out["scores"][sys_name]["test"]
                systems_eval[sys_name] = _evaluate_unseen_family_scores(
                    y_val=y_va,
                    val_scores=val_s,
                    test_benign_scores=te_s[:n_te_b],
                    test_family_scores=te_s[n_te_b:],
                    target_fprs=target_fprs,
                )

            elapsed = round(time.perf_counter() - t0, 2)
            blob = {
                "seed": seed,
                "git_commit": git_commit,
                "dataset_mode": "dev_15pct" if use_dev_sample else "full",
                "cohort": "major_lofo",
                "held_out_family": fam,
                "train_rows": int(len(X_tr)),
                "val_rows": int(len(X_va)),
                "test_benign_rows": int(n_te_b),
                "test_family_rows": int(len(X_te_fam)),
                "elapsed_sec": elapsed,
                "meta_details": pipe_out["meta_details"],
                "systems": systems_eval,
            }
            ckpt_file.write_text(json.dumps(blob, indent=2), encoding="utf-8")

            r1_rec3 = systems_eval["rung1_single_best_tree"]["unseen_family_recall"]["fpr_0.001"]["recall"]
            r1_rec2 = systems_eval["rung1_single_best_tree"]["unseen_family_recall"]["fpr_0.01"]["recall"]
            b2_rec3 = systems_eval["rung3_varB2_oof_with_passthrough"]["unseen_family_recall"]["fpr_0.001"]["recall"]
            b2_rec2 = systems_eval["rung3_varB2_oof_with_passthrough"]["unseen_family_recall"]["fpr_0.01"]["recall"]
            pca_rec2 = systems_eval["unsup_pca_recon"]["unseen_family_recall"]["fpr_0.01"]["recall"]
            print(
                f"  [LOFO: {fam:18s} n={len(X_te_fam):5d}] {elapsed:5.1f}s | "
                f"Rung1 rec@1e-3={r1_rec3:.3f}, @1e-2={r1_rec2:.3f} | "
                f"VarB2 rec@1e-3={b2_rec3:.3f}, @1e-2={b2_rec2:.3f} | PCA @1e-2={pca_rec2:.3f}",
                flush=True,
            )

        # Part B: 5 Tiny open_world_only families (already 100% absent from standard train & val!)
        tiny_ckpt = ckpt_dir / f"tiny_families_seed{seed}.json"
        if tiny_ckpt.exists() and not overwrite:
            print(f"  [resume] Skipping completed {tiny_ckpt.name}", flush=True)
        else:
            t0 = time.perf_counter()
            tr_mask = (meta_df["split"] == "train").to_numpy()
            va_mask = (meta_df["split"] == "val").to_numpy()
            te_b_mask = (meta_df["split"] == "test").to_numpy() & (meta_df["y_binary"] == 0).to_numpy()
            ow_mask = (meta_df["split"] == "open_world_only").to_numpy()

            # Verify zero tiny classes in train/val
            assert not np.any(meta_df.loc[tr_mask, "is_tiny_class"].to_numpy())
            assert not np.any(meta_df.loc[va_mask, "is_tiny_class"].to_numpy())

            X_tr, y_tr, g_tr = X_all[tr_mask], y_all[tr_mask], oof_all[tr_mask]
            X_va, y_va = X_all[va_mask], y_all[va_mask]
            X_te_benign = X_all[te_b_mask]
            X_ow = X_all[ow_mask]
            ow_labels = meta_df.loc[ow_mask, "label_clean"].to_numpy()
            n_te_b = len(X_te_benign)

            pipe_out = run_stacking_pipeline_for_split(
                X_train=X_tr,
                y_train=y_tr,
                oof_groups=g_tr,
                X_val=X_va,
                y_val=y_va,
                X_test=np.vstack([X_te_benign, X_ow]),
                seed=seed,
                rf_n_estimators=rf_n_estimators,
                gbdt_n_estimators=gbdt_n_estimators,
                if_n_estimators=if_n_estimators,
            )

            tiny_results: dict[str, dict[str, Any]] = {}
            for tfam in tiny_families:
                fmask = ow_labels == tfam
                tiny_results[tfam] = {}
                for sys_name in ABLATION_SYSTEM_ORDER:
                    val_s = pipe_out["scores"][sys_name]["val"]
                    te_s = pipe_out["scores"][sys_name]["test"]
                    tiny_results[tfam][sys_name] = _evaluate_unseen_family_scores(
                        y_val=y_va,
                        val_scores=val_s,
                        test_benign_scores=te_s[:n_te_b],
                        test_family_scores=te_s[n_te_b:][fmask],
                        target_fprs=target_fprs,
                    )

            elapsed = round(time.perf_counter() - t0, 2)
            tblob = {
                "seed": seed,
                "git_commit": git_commit,
                "dataset_mode": "dev_15pct" if use_dev_sample else "full",
                "cohort": "tiny_open_world_only",
                "elapsed_sec": elapsed,
                "meta_details": pipe_out["meta_details"],
                "tiny_families": tiny_results,
            }
            tiny_ckpt.write_text(json.dumps(tblob, indent=2), encoding="utf-8")
            print(f"  [Tiny open_world_only (5 families, n=151)] {elapsed:5.1f}s saved to {tiny_ckpt.name}", flush=True)

    fam_summary_df, agg_df, wilcox_df = _aggregate_open_world(
        checkpoints_dir=ckpt_dir,
        output_dir=out_path,
        major_families=all_major_families,
        seeds=run_seeds,
    )

    run_meta = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "dataset_mode": "dev_15pct" if use_dev_sample else "full",
        "derived_dir": str(resolve_path(derived_dir)),
        "feature_count": len(feature_cols),
        "supervised_base_pool": _available_supervised_base_names(),
        "major_lofo_families": all_major_families,
        "tiny_open_world_families": tiny_families,
        "seeds": run_seeds,
        "target_fprs": target_fprs,
        "rf_n_estimators": rf_n_estimators,
        "gbdt_n_estimators": gbdt_n_estimators,
        "if_n_estimators": if_n_estimators,
        "cross_dataset_p8": {
            "status": "NOT_RUN",
            "reason": "No second dataset supplied by user (Hard Constraint 2).",
        },
        "perturbation_robustness": {
            "status": "NOT_APPROVED",
            "reason": "Modifies rows; not run without explicit user approval.",
        },
    }
    (out_path / "run_metadata.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
    return {
        "run_metadata": run_meta,
        "aggregate_rows": agg_df.to_dict(orient="records"),
        "wilcoxon_rows": wilcox_df.to_dict(orient="records"),
        "per_family_count": int(len(fam_summary_df)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 5 Open-World Leave-One-Family-Out evaluation.")
    parser.add_argument("--derived-dir", default="data_derived", help="Directory containing Parquet files")
    parser.add_argument("--config", default="configs/experiments.yaml", help="Path to experiments.yaml")
    parser.add_argument("--output-dir", default="artifacts/phase5_open_world_dev", help="Output directory")
    parser.add_argument("--full", action="store_true", help="Run on full dataset instead of 15% dev sample")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Override seeds list")
    parser.add_argument("--families", nargs="+", default=None, help="Subset of major LOFO families to run")
    parser.add_argument("--rf-n-estimators", type=int, default=80, help="Trees per RF base/meta model")
    parser.add_argument("--gbdt-n-estimators", type=int, default=300, help="Trees per GBDT base/meta model")
    parser.add_argument("--if-n-estimators", type=int, default=100, help="Trees per IsolationForest detector")
    parser.add_argument("--overwrite", action="store_true", help="Re-run even if checkpoints exist")
    args = parser.parse_args()

    run_phase5_open_world(
        derived_dir=args.derived_dir,
        experiments_config_path=args.config,
        output_dir=args.output_dir,
        use_dev_sample=not args.full,
        seeds=args.seeds,
        families=args.families,
        rf_n_estimators=args.rf_n_estimators,
        gbdt_n_estimators=args.gbdt_n_estimators,
        if_n_estimators=args.if_n_estimators,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()

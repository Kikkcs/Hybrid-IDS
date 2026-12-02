"""Phase 3 baseline training, validation-only tuning, and single-touch test evaluation.

Implements all 6 approved Protocol P7 baselines:
1. ``threshold_rule`` (1-feature rule; Arp et al. 2022 sanity check)
2. ``logistic_regression`` (with train-only StandardScaler)
3. ``decision_tree``
4. ``random_forest``
5. ``xgboost`` (lazy import; runs in Colab or if installed)
6. ``lightgbm`` (lazy import; runs in Colab or if installed)

Protocol enforcement:
- P1: Uses ``load_derived_dataset`` (82 float32 flow features only, zero identifiers).
- P2: Fits all scalers and models strictly on ``train``; touches ``test`` once per finalized (model, seed).
- P3: Selects hyperparameters and FPR=1e-3 / 1e-2 thresholds strictly on ``val``.
- P6: Logs PR-AUC, ROC-AUC, bounded ROC-AUC, MCC, TPR/FPR/Precision/F1, daily alerts,
  per-class Wilson 95% CIs, and deduplicated / unseen-in-train feature diagnostics across seeds.
- Colab resilience: Checkpoints every (model, seed) run to disk so interrupted sessions resume cleanly.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from src.nids.config import REPO_ROOT, load_yaml, resolve_path
from src.nids.metrics import (
    evaluate_binary_scores,
    evaluate_dedup_diagnostics,
    evaluate_per_class_at_threshold,
    select_threshold_at_fpr,
)
from src.nids.pipeline_utils import fit_train_only_scaler, load_derived_dataset


ALL_BASELINES: tuple[str, ...] = (
    "threshold_rule",
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "xgboost",
    "lightgbm",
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


def _tune_threshold_rule(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    feature_cols: list[str],
    top_k_from_train: int = 12,
) -> dict[str, Any]:
    """Select a single feature + sign strictly using train screening and val PR-AUC."""
    # Screen all 82 features on train only via fast ROC-AUC
    train_candidates: list[tuple[float, int, int]] = []
    for j in range(X_train.shape[1]):
        col = X_train[:, j]
        if np.nanmin(col) == np.nanmax(col):
            continue
        auc_pos = float(roc_auc_score(y_train, col))
        if auc_pos >= 0.5:
            train_candidates.append((auc_pos, j, 1))
        else:
            train_candidates.append((1.0 - auc_pos, j, -1))

    train_candidates.sort(key=lambda t: t[0], reverse=True)
    shortlist = train_candidates[:top_k_from_train]

    best_score = -1.0
    best_cfg: dict[str, Any] = {}
    val_trials: list[dict[str, Any]] = []
    for train_auc, j, sign in shortlist:
        val_s = sign * X_val[:, j].astype(np.float64)
        val_pr = float(average_precision_score(y_val, val_s))
        val_trials.append(
            {
                "feature_index": j,
                "feature_name": feature_cols[j],
                "sign": sign,
                "train_roc_auc": round(train_auc, 6),
                "val_pr_auc": round(val_pr, 6),
            }
        )
        if val_pr > best_score:
            best_score = val_pr
            best_cfg = {
                "feature_index": j,
                "feature_name": feature_cols[j],
                "sign": sign,
                "selection_val_pr_auc": val_pr,
            }
    best_cfg["val_trials"] = val_trials
    return best_cfg


def _score_threshold_rule(X: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    j = int(params["feature_index"])
    sign = int(params["sign"])
    return (sign * X[:, j]).astype(np.float64)


def _fit_and_score_model(
    model_name: str,
    params: dict[str, Any],
    seed: int,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray | None = None,
    X_train_scaled: np.ndarray | None = None,
    X_val_scaled: np.ndarray | None = None,
    X_test_scaled: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    """Fit a single baseline model strictly on train and return (val_scores, test_scores, extra_info)."""
    extra: dict[str, Any] = {}

    if model_name == "threshold_rule":
        val_s = _score_threshold_rule(X_val, params)
        test_s = _score_threshold_rule(X_test, params) if X_test is not None else None
        return val_s, test_s, extra

    if model_name == "logistic_regression":
        if X_train_scaled is None or X_val_scaled is None:
            _, X_tr_s, X_va_s, X_te_s = fit_train_only_scaler(X_train, X_val, X_test)
        else:
            X_tr_s, X_va_s, X_te_s = X_train_scaled, X_val_scaled, X_test_scaled
        clf = LogisticRegression(
            C=float(params["C"]),
            class_weight="balanced",
            solver="lbfgs",
            max_iter=int(params.get("max_iter", 300)),
            random_state=seed,
        )
        clf.fit(X_tr_s, y_train)
        # Use raw log-odds (decision_function) rather than predict_proba to avoid float64 sigmoid
        # saturation at exact 1.0 in the FPR=1e-3 tail (strictly monotonic with predicted probability).
        val_s = clf.decision_function(X_va_s).astype(np.float64)
        test_s = clf.decision_function(X_te_s).astype(np.float64) if X_te_s is not None else None
        extra["n_iter"] = int(np.max(clf.n_iter_))
        extra["score_type"] = "log_odds_decision_function"
        return val_s, test_s, extra

    if model_name == "decision_tree":
        clf = DecisionTreeClassifier(
            max_depth=params["max_depth"],
            min_samples_leaf=int(params["min_samples_leaf"]),
            class_weight="balanced",
            random_state=seed,
        )
        clf.fit(X_train, y_train)
        val_s = clf.predict_proba(X_val)[:, 1].astype(np.float64)
        test_s = clf.predict_proba(X_test)[:, 1].astype(np.float64) if X_test is not None else None
        extra["tree_depth"] = int(clf.get_depth())
        extra["n_leaves"] = int(clf.get_n_leaves())
        return val_s, test_s, extra

    if model_name == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=int(params["n_estimators"]),
            max_depth=params["max_depth"],
            min_samples_leaf=int(params["min_samples_leaf"]),
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        )
        clf.fit(X_train, y_train)
        val_s = clf.predict_proba(X_val)[:, 1].astype(np.float64)
        test_s = clf.predict_proba(X_test)[:, 1].astype(np.float64) if X_test is not None else None
        return val_s, test_s, extra

    if model_name == "xgboost":
        try:
            import xgboost as xgb
        except ImportError as exc:
            raise ImportError(
                "xgboost is not installed in this Python environment. "
                "Run Phase 3 xgboost on Google Colab (where requirements.txt installs it) or install xgboost explicitly."
            ) from exc

        n_pos = int(np.sum(y_train == 1))
        n_neg = int(np.sum(y_train == 0))
        spw = float(n_neg / max(1, n_pos))

        clf = xgb.XGBClassifier(
            n_estimators=int(params.get("n_estimators", 500)),
            max_depth=int(params["max_depth"]),
            learning_rate=float(params["learning_rate"]),
            min_child_weight=float(params["min_child_weight"]),
            subsample=float(params.get("subsample", 0.8)),
            colsample_bytree=float(params.get("colsample_bytree", 0.8)),
            scale_pos_weight=spw,
            tree_method="hist",
            eval_metric="aucpr",
            early_stopping_rounds=int(params.get("early_stopping_rounds", 30)),
            n_jobs=-1,
            random_state=seed,
        )
        clf.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        val_s = clf.predict_proba(X_val)[:, 1].astype(np.float64)
        test_s = clf.predict_proba(X_test)[:, 1].astype(np.float64) if X_test is not None else None
        extra["best_iteration"] = int(getattr(clf, "best_iteration", params.get("n_estimators", 500)))
        extra["scale_pos_weight"] = spw
        return val_s, test_s, extra

    if model_name == "lightgbm":
        try:
            import lightgbm as lgb
        except ImportError as exc:
            raise ImportError(
                "lightgbm is not installed in this Python environment. "
                "Run Phase 3 lightgbm on Google Colab (where requirements.txt installs it) or install lightgbm explicitly."
            ) from exc

        n_pos = int(np.sum(y_train == 1))
        n_neg = int(np.sum(y_train == 0))
        spw = float(n_neg / max(1, n_pos))

        clf = lgb.LGBMClassifier(
            n_estimators=int(params.get("n_estimators", 500)),
            num_leaves=int(params["num_leaves"]),
            learning_rate=float(params["learning_rate"]),
            min_child_samples=int(params["min_child_samples"]),
            subsample=float(params.get("subsample", 0.8)),
            subsample_freq=1,
            colsample_bytree=float(params.get("colsample_bytree", 0.8)),
            scale_pos_weight=spw,
            n_jobs=-1,
            random_state=seed,
            verbose=-1,
        )
        clf.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            eval_metric="average_precision",
            callbacks=[lgb.early_stopping(int(params.get("early_stopping_rounds", 30)), verbose=False)],
        )
        val_s = clf.predict_proba(X_val)[:, 1].astype(np.float64)
        test_s = clf.predict_proba(X_test)[:, 1].astype(np.float64) if X_test is not None else None
        extra["best_iteration"] = int(getattr(clf, "best_iteration_", params.get("n_estimators", 500)))
        extra["scale_pos_weight"] = spw
        return val_s, test_s, extra

    raise ValueError(f"Unknown baseline model: {model_name!r}")


def _get_param_grid(model_name: str, rf_n_estimators: int = 150) -> list[dict[str, Any]]:
    """Return compact, pre-specified hyperparameter grids for validation-only tuning."""
    if model_name == "logistic_regression":
        return [{"C": c, "max_iter": 300} for c in (0.01, 0.1, 1.0, 10.0)]
    if model_name == "decision_tree":
        return [
            {"max_depth": d, "min_samples_leaf": m}
            for d in (6, 10, 16, None)
            for m in (10, 50)
        ]
    if model_name == "random_forest":
        return [
            {"n_estimators": rf_n_estimators, "max_depth": d, "min_samples_leaf": m}
            for d in (12, 20, None)
            for m in (5, 20)
        ]
    if model_name == "xgboost":
        return [
            {
                "n_estimators": 500,
                "max_depth": d,
                "learning_rate": lr,
                "min_child_weight": mcw,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "early_stopping_rounds": 30,
            }
            for d in (6, 10)
            for lr in (0.05, 0.1)
            for mcw in (5, 20)
        ]
    if model_name == "lightgbm":
        return [
            {
                "n_estimators": 500,
                "num_leaves": nl,
                "learning_rate": lr,
                "min_child_samples": mcs,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "early_stopping_rounds": 30,
            }
            for nl in (31, 127)
            for lr in (0.05, 0.1)
            for mcs in (20, 100)
        ]
    raise ValueError(f"No grid defined for {model_name!r}")


def tune_model_on_val(
    model_name: str,
    tune_seed: int,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    feature_cols: list[str],
    X_train_scaled: np.ndarray | None = None,
    X_val_scaled: np.ndarray | None = None,
    rf_n_estimators: int = 150,
) -> dict[str, Any]:
    """Select best hyperparameters strictly on validation PR-AUC (test is NEVER passed here)."""
    if model_name == "threshold_rule":
        return _tune_threshold_rule(X_train, y_train, X_val, y_val, feature_cols)

    grid = _get_param_grid(model_name, rf_n_estimators=rf_n_estimators)
    best_pr = -1.0
    best_params: dict[str, Any] = {}
    trials: list[dict[str, Any]] = []

    for cand in grid:
        t0 = time.perf_counter()
        val_s, _, extra = _fit_and_score_model(
            model_name=model_name,
            params=cand,
            seed=tune_seed,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            X_test=None,  # Explicitly never touch test during tuning!
            X_train_scaled=X_train_scaled,
            X_val_scaled=X_val_scaled,
            X_test_scaled=None,
        )
        val_pr = float(average_precision_score(y_val, val_s))
        elapsed = round(time.perf_counter() - t0, 2)
        trials.append({"params": cand, "val_pr_auc": val_pr, "extra": extra, "elapsed_sec": elapsed})
        if val_pr > best_pr:
            best_pr = val_pr
            best_params = dict(cand)

    return {
        "best_params": best_params,
        "best_val_pr_auc": best_pr,
        "tune_seed": tune_seed,
        "trials": trials,
    }


def _flatten_seed_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Flatten a per-(model, seed) checkpoint JSON into a single table row."""
    t = rec["test_metrics"]
    v = rec["val_metrics"]
    op_1e3 = t["operating_points"]["fpr_0.001"]
    op_1e2 = t["operating_points"]["fpr_0.01"]
    dedup = rec["dedup_diagnostics"]["dedup_test_unique_features"]
    unseen = rec["dedup_diagnostics"]["unseen_in_train_features"]
    return {
        "model": rec["model"],
        "seed": rec["seed"],
        "val_pr_auc": v["pr_auc"],
        "test_pr_auc": t["pr_auc"],
        "test_roc_auc": t["roc_auc"],
        "test_bounded_roc_auc_1e2_std": t["bounded_roc_auc_1e2_std"],
        "test_bounded_roc_auc_1e2_norm": t["bounded_roc_auc_1e2_norm"],
        "tau_1e3": op_1e3["threshold"],
        "test_tpr_at_1e3": op_1e3["tpr"],
        "test_fpr_at_1e3": op_1e3["fpr"],
        "test_prec_at_1e3": op_1e3["precision"],
        "test_f1_at_1e3": op_1e3["f1"],
        "test_mcc_at_1e3": op_1e3["mcc"],
        "fp_alerts_day_at_1e3": op_1e3["fp_alerts_per_day"],
        "tau_1e2": op_1e2["threshold"],
        "test_tpr_at_1e2": op_1e2["tpr"],
        "test_fpr_at_1e2": op_1e2["fpr"],
        "test_prec_at_1e2": op_1e2["precision"],
        "test_f1_at_1e2": op_1e2["f1"],
        "test_mcc_at_1e2": op_1e2["mcc"],
        "fp_alerts_day_at_1e2": op_1e2["fp_alerts_per_day"],
        "dedup_test_pr_auc": dedup["pr_auc"],
        "dedup_test_tpr_at_1e3": dedup["operating_points"]["fpr_0.001"]["tpr"],
        "unseen_test_pr_auc": unseen["pr_auc"],
        "unseen_test_tpr_at_1e3": unseen["operating_points"]["fpr_0.001"]["tpr"],
        "unseen_test_tpr_at_1e2": unseen["operating_points"]["fpr_0.01"]["tpr"],
        "elapsed_sec": rec["elapsed_sec"],
    }


def _aggregate_tables(
    checkpoints_dir: Path,
    output_dir: Path,
    models: list[str],
    seeds: list[int],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build per-seed, mean+/-std summary, and per-class summary CSVs from checkpoints."""
    seed_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []

    for m in models:
        for s in seeds:
            ckpt = checkpoints_dir / f"{m}_seed{s}.json"
            if not ckpt.exists():
                continue
            rec = json.loads(ckpt.read_text(encoding="utf-8"))
            seed_rows.append(_flatten_seed_record(rec))
            for op_key, cls_list in rec["per_class_test"].items():
                for cinfo in cls_list:
                    per_class_rows.append(
                        {
                            "model": m,
                            "seed": s,
                            "operating_point": op_key,
                            **cinfo,
                        }
                    )

    per_seed_df = pd.DataFrame(seed_rows)
    per_class_df = pd.DataFrame(per_class_rows)

    metric_cols = [
        "val_pr_auc",
        "test_pr_auc",
        "test_roc_auc",
        "test_bounded_roc_auc_1e2_norm",
        "test_tpr_at_1e3",
        "test_fpr_at_1e3",
        "test_prec_at_1e3",
        "test_f1_at_1e3",
        "test_mcc_at_1e3",
        "fp_alerts_day_at_1e3",
        "test_tpr_at_1e2",
        "test_fpr_at_1e2",
        "test_prec_at_1e2",
        "test_f1_at_1e2",
        "test_mcc_at_1e2",
        "fp_alerts_day_at_1e2",
        "dedup_test_pr_auc",
        "unseen_test_pr_auc",
        "unseen_test_tpr_at_1e3",
        "unseen_test_tpr_at_1e2",
    ]

    summary_rows: list[dict[str, Any]] = []
    if not per_seed_df.empty:
        for m in models:
            sub = per_seed_df.loc[per_seed_df["model"] == m]
            if sub.empty:
                continue
            row: dict[str, Any] = {"model": m, "n_seeds": int(len(sub))}
            for col in metric_cols:
                vals = sub[col].to_numpy(dtype=np.float64)
                row[f"{col}_mean"] = float(np.mean(vals))
                row[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)

    per_class_summary_rows: list[dict[str, Any]] = []
    if not per_class_df.empty:
        for (m, op_key, cls_name), grp in per_class_df.groupby(["model", "operating_point", "class"], sort=True):
            vals = grp["recall_or_tnr"].to_numpy(dtype=np.float64)
            per_class_summary_rows.append(
                {
                    "model": m,
                    "operating_point": op_key,
                    "class": cls_name,
                    "is_attack": bool(grp["is_attack"].iloc[0]),
                    "support": int(grp["support"].iloc[0]),
                    "n_seeds": int(len(grp)),
                    "recall_or_tnr_mean": float(np.mean(vals)),
                    "recall_or_tnr_std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    "wilson_ci_low_seed0": float(grp["wilson_ci_low"].iloc[0]),
                    "wilson_ci_high_seed0": float(grp["wilson_ci_high"].iloc[0]),
                    "binary_precision_context_mean": float(grp["binary_precision_context"].mean()),
                    "binary_f1_context_mean": float(grp["binary_f1_context"].mean()),
                }
            )
    per_class_summary_df = pd.DataFrame(per_class_summary_rows)

    per_seed_df.to_csv(output_dir / "baselines_per_seed.csv", index=False)
    summary_df.to_csv(output_dir / "baselines_summary.csv", index=False)
    per_class_summary_df.to_csv(output_dir / "baselines_per_class_summary.csv", index=False)
    return per_seed_df, summary_df, per_class_summary_df


def run_baselines(
    derived_dir: str | Path = "data_derived",
    experiments_config_path: str | Path = "configs/experiments.yaml",
    output_dir: str | Path = "artifacts/phase3_baselines_dev",
    use_dev_sample: bool = True,
    models: list[str] | None = None,
    seeds: list[int] | None = None,
    rf_n_estimators: int = 150,
    save_scores: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run Phase 3 baselines with validation-only tuning, checkpointing, and single-touch test."""
    exp_cfg = load_yaml(experiments_config_path)
    run_seeds = list(seeds) if seeds is not None else [int(s) for s in exp_cfg["seeds"]]
    target_fprs = [float(x) for x in exp_cfg["protocol"]["p3_target_fprs"]]
    run_models = list(models) if models is not None else list(exp_cfg["models"]["baselines_p7"])

    out_path = resolve_path(output_dir)
    ckpt_dir = out_path / "checkpoints"
    scores_dir = out_path / "scores"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if save_scores:
        scores_dir.mkdir(parents=True, exist_ok=True)

    X_df, meta_df, feature_cols = load_derived_dataset(derived_dir=derived_dir, use_dev_sample=use_dev_sample)

    # Strictly filter to known-attack chronological splits (tiny open_world_only rows excluded in Phase 3)
    tr_mask = (meta_df["split"] == "train").to_numpy()
    va_mask = (meta_df["split"] == "val").to_numpy()
    te_mask = (meta_df["split"] == "test").to_numpy()

    X_train = X_df.loc[tr_mask].to_numpy(dtype=np.float32)
    y_train = meta_df.loc[tr_mask, "y_binary"].to_numpy(dtype=np.int8)
    X_val = X_df.loc[va_mask].to_numpy(dtype=np.float32)
    y_val = meta_df.loc[va_mask, "y_binary"].to_numpy(dtype=np.int8)
    X_test = X_df.loc[te_mask].to_numpy(dtype=np.float32)
    y_test = meta_df.loc[te_mask, "y_binary"].to_numpy(dtype=np.int8)
    meta_test = meta_df.loc[te_mask].reset_index(drop=True)

    # Precompute train feature hash set once for the unseen-in-train test diagnostic
    tr_meta = meta_df.loc[tr_mask]
    train_feat_hashes = set(
        zip(tr_meta["feat_hash_h1"].to_numpy().tolist(), tr_meta["feat_hash_h2"].to_numpy().tolist())
    )

    # Precompute train-only scaled views once if logistic_regression is requested
    X_train_scaled = X_val_scaled = X_test_scaled = None
    if "logistic_regression" in run_models:
        _, X_train_scaled, X_val_scaled, X_test_scaled = fit_train_only_scaler(X_train, X_val, X_test)

    git_commit = _get_git_commit()
    completed_models: list[str] = []
    skipped_models: dict[str, str] = {}

    for model_name in run_models:
        print(f"\n=== Baseline: {model_name} (mode={'dev_15pct' if use_dev_sample else 'full'}) ===", flush=True)
        params_file = ckpt_dir / f"{model_name}_best_params.json"

        try:
            if params_file.exists() and not overwrite:
                tuning_result = json.loads(params_file.read_text(encoding="utf-8"))
                print(f"  [resume] Loaded locked val-tuned params from {params_file.name}", flush=True)
            else:
                t_tune = time.perf_counter()
                tuning_result = tune_model_on_val(
                    model_name=model_name,
                    tune_seed=run_seeds[0],
                    X_train=X_train,
                    y_train=y_train,
                    X_val=X_val,
                    y_val=y_val,
                    feature_cols=feature_cols,
                    X_train_scaled=X_train_scaled,
                    X_val_scaled=X_val_scaled,
                    rf_n_estimators=rf_n_estimators,
                )
                tuning_result["tune_elapsed_sec"] = round(time.perf_counter() - t_tune, 2)
                params_file.write_text(json.dumps(tuning_result, indent=2), encoding="utf-8")
                print(
                    f"  [tuned on val] elapsed={tuning_result['tune_elapsed_sec']}s | "
                    f"best={tuning_result.get('best_params', tuning_result.get('feature_name'))}",
                    flush=True,
                )
        except ImportError as exc:
            print(f"  [skipped] {exc}", flush=True)
            skipped_models[model_name] = str(exc)
            continue

        locked_params = tuning_result if model_name == "threshold_rule" else tuning_result["best_params"]

        for seed in run_seeds:
            ckpt_file = ckpt_dir / f"{model_name}_seed{seed}.json"
            if ckpt_file.exists() and not overwrite:
                print(f"  [resume] Skipping completed {ckpt_file.name}", flush=True)
                continue

            t0 = time.perf_counter()
            val_scores, test_scores, extra = _fit_and_score_model(
                model_name=model_name,
                params=locked_params,
                seed=seed,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                X_test=X_test,
                X_train_scaled=X_train_scaled,
                X_val_scaled=X_val_scaled,
                X_test_scaled=X_test_scaled,
            )
            assert test_scores is not None

            # Protocol P3: Choose thresholds strictly on validation benign scores
            val_threshold_info = {}
            thresholds_by_fpr: dict[float, float] = {}
            for tfpr in target_fprs:
                tinfo = select_threshold_at_fpr(y_val=y_val, val_scores=val_scores, target_fpr=tfpr)
                val_threshold_info[f"fpr_{tfpr:g}"] = tinfo
                thresholds_by_fpr[tfpr] = tinfo["threshold"]

            val_metrics = evaluate_binary_scores(y_val, val_scores, thresholds_by_fpr)
            test_metrics = evaluate_binary_scores(y_test, test_scores, thresholds_by_fpr)
            dedup_diag = evaluate_dedup_diagnostics(
                y_test=y_test,
                test_scores=test_scores,
                meta_test=meta_test,
                train_feat_hashes=train_feat_hashes,
                thresholds_by_fpr=thresholds_by_fpr,
            )
            per_class_test = {
                f"fpr_{tfpr:g}": evaluate_per_class_at_threshold(
                    y_true=y_test,
                    scores=test_scores,
                    label_clean=meta_test["label_clean"],
                    threshold=thresholds_by_fpr[tfpr],
                )
                for tfpr in target_fprs
            }
            elapsed = round(time.perf_counter() - t0, 2)

            record = {
                "model": model_name,
                "seed": seed,
                "git_commit": git_commit,
                "dataset_mode": "dev_15pct" if use_dev_sample else "full",
                "locked_params": locked_params if model_name != "threshold_rule" else {
                    "feature_index": locked_params["feature_index"],
                    "feature_name": locked_params["feature_name"],
                    "sign": locked_params["sign"],
                },
                "extra": extra,
                "elapsed_sec": elapsed,
                "val_thresholds": val_threshold_info,
                "val_metrics": val_metrics,
                "test_metrics": test_metrics,
                "dedup_diagnostics": dedup_diag,
                "per_class_test": per_class_test,
            }
            ckpt_file.write_text(json.dumps(record, indent=2), encoding="utf-8")

            if save_scores:
                np.savez_compressed(
                    scores_dir / f"{model_name}_seed{seed}_scores.npz",
                    val_scores=val_scores.astype(np.float32),
                    test_scores=test_scores.astype(np.float32),
                )

            op3 = test_metrics["operating_points"]["fpr_0.001"]
            op2 = test_metrics["operating_points"]["fpr_0.01"]
            print(
                f"  [seed={seed}] {elapsed}s | PR-AUC={test_metrics['pr_auc']:.4f} | "
                f"TPR@1e-3={op3['tpr']:.4f} (FPR={op3['fpr']:.5f}, MCC={op3['mcc']:.4f}) | "
                f"TPR@1e-2={op2['tpr']:.4f} (FPR={op2['fpr']:.5f}) | "
                f"Unseen PR-AUC={dedup_diag['unseen_in_train_features']['pr_auc']:.4f}",
                flush=True,
            )

        completed_models.append(model_name)

    # Aggregate across all models present in checkpoints_dir (supports incremental/resumed runs)
    models_with_ckpts = [
        m for m in ALL_BASELINES if any((ckpt_dir / f"{m}_seed{s}.json").exists() for s in run_seeds)
    ]
    per_seed_df, summary_df, _ = _aggregate_tables(
        checkpoints_dir=ckpt_dir,
        output_dir=out_path,
        models=models_with_ckpts,
        seeds=run_seeds,
    )

    run_meta = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "dataset_mode": "dev_15pct" if use_dev_sample else "full",
        "derived_dir": str(resolve_path(derived_dir)),
        "feature_count": len(feature_cols),
        "split_sizes": {
            "train": int(len(X_train)),
            "val": int(len(X_val)),
            "test": int(len(X_test)),
        },
        "seeds": run_seeds,
        "target_fprs": target_fprs,
        "completed_models": completed_models,
        "skipped_models": skipped_models,
        "rf_n_estimators": rf_n_estimators,
    }
    (out_path / "run_metadata.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
    return {
        "run_metadata": run_meta,
        "summary_rows": summary_df.to_dict(orient="records"),
        "per_seed_count": int(len(per_seed_df)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 Protocol P7 baselines.")
    parser.add_argument("--derived-dir", default="data_derived", help="Directory containing Parquet files")
    parser.add_argument("--config", default="configs/experiments.yaml", help="Path to experiments.yaml")
    parser.add_argument("--output-dir", default="artifacts/phase3_baselines_dev", help="Output directory")
    parser.add_argument("--full", action="store_true", help="Run on full dataset instead of 15% dev sample")
    parser.add_argument("--models", nargs="+", default=None, help="Subset of baselines to run")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Override seeds list")
    parser.add_argument("--rf-n-estimators", type=int, default=150, help="Number of trees for Random Forest")
    parser.add_argument("--save-scores", action="store_true", help="Save compressed val/test score arrays")
    parser.add_argument("--overwrite", action="store_true", help="Re-run even if checkpoints exist")
    args = parser.parse_args()

    res = run_baselines(
        derived_dir=args.derived_dir,
        experiments_config_path=args.config,
        output_dir=args.output_dir,
        use_dev_sample=not args.full,
        models=args.models,
        seeds=args.seeds,
        rf_n_estimators=args.rf_n_estimators,
        save_scores=args.save_scores,
        overwrite=args.overwrite,
    )
    print("\nCompleted models:", res["run_metadata"]["completed_models"])
    if res["run_metadata"]["skipped_models"]:
        print("Skipped models:", list(res["run_metadata"]["skipped_models"].keys()))


if __name__ == "__main__":
    main()

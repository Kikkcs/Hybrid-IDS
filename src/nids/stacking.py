"""Phase 4 leak-free OOF stacking and Protocol P9 ablation ladder.

Protocol enforcement:
- P1: Uses ``load_derived_dataset`` (82 float32 flow features only; zero identifiers).
- P2: Fits all scalers, base models, unsupervised detectors, and meta-learners strictly on ``train``;
  single-touch test evaluation per finalized seed.
- P3: Tunes meta-learner regularization and selects FPR=1e-3 / 1e-2 thresholds strictly on ``val``.
- P4: Generates all training meta-features out-of-fold via ``GroupKFold`` over chronological
  ``oof_block`` groups; fits unsupervised detectors on BENIGN-only rows inside every fold
  and on BENIGN-only full train for test inference.
- P9: Evaluates the full ablation ladder (Rung 1 single best tree -> Rung 2 tree + unsupervised
  scores -> Rung 3 Variants A, B1, B2) plus standalone unsupervised detectors and logs deltas
  vs. Rung 1 verbatim (including negative results).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import subprocess
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.nids.config import REPO_ROOT, load_yaml, resolve_path
from src.nids.metrics import (
    evaluate_binary_scores,
    evaluate_dedup_diagnostics,
    evaluate_per_class_at_threshold,
    select_threshold_at_fpr,
)
from src.nids.pipeline_utils import (
    extract_benign_only_rows,
    fit_train_only_scaler,
    generate_group_oof_scores,
    load_derived_dataset,
)
from src.nids.unsupervised import (
    BenignIsolationForest,
    BenignPCAReconstruction,
    UNSUP_META_FEATURE_NAMES,
    assemble_unsup_meta_matrix,
)


ABLATION_SYSTEM_ORDER: tuple[str, ...] = (
    "unsup_isolation_forest",
    "unsup_pca_recon",
    "rung1_single_best_tree",
    "rung2_tree_plus_unsup_scores",
    "rung3_varA_unsup_to_sup_meta",
    "rung3_varB1_oof_no_passthrough",
    "rung3_varB2_oof_with_passthrough",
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


def _optional_import(pkg_name: str) -> Any | None:
    try:
        return __import__(pkg_name)
    except ImportError:
        return None


def _available_supervised_base_names() -> list[str]:
    names = ["logistic_regression", "decision_tree", "random_forest"]
    if _optional_import("xgboost") is not None:
        names.append("xgboost")
    if _optional_import("lightgbm") is not None:
        names.append("lightgbm")
    return names


def _make_supervised_estimator(
    name: str,
    seed: int,
    y_train_ref: np.ndarray,
    rf_n_estimators: int = 100,
    gbdt_n_estimators: int = 300,
) -> tuple[Any, Any]:
    """Create a fresh base estimator + scoring function for fold-safe OOF & full refit."""
    if name == "logistic_regression":
        # Fold-internal StandardScaler prevents any fold-val scaling leakage inside OOF!
        est = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=10.0,
                        class_weight="balanced",
                        solver="lbfgs",
                        max_iter=500,
                        random_state=seed,
                    ),
                ),
            ]
        )
        return est, (lambda m, X: m.decision_function(X).astype(np.float64))

    if name == "decision_tree":
        est = DecisionTreeClassifier(
            max_depth=None,
            min_samples_leaf=50,
            class_weight="balanced",
            random_state=seed,
        )
        return est, (lambda m, X: m.predict_proba(X)[:, 1].astype(np.float64))

    if name == "random_forest":
        est = RandomForestClassifier(
            n_estimators=rf_n_estimators,
            max_depth=20,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        )
        return est, (lambda m, X: m.predict_proba(X)[:, 1].astype(np.float64))

    n_pos = int(np.sum(y_train_ref == 1))
    n_neg = int(np.sum(y_train_ref == 0))
    spw = float(n_neg / max(1, n_pos))

    if name == "xgboost":
        xgb = _optional_import("xgboost")
        assert xgb is not None
        est = xgb.XGBClassifier(
            n_estimators=gbdt_n_estimators,
            max_depth=8,
            learning_rate=0.05,
            min_child_weight=10,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=spw,
            tree_method="hist",
            n_jobs=-1,
            random_state=seed,
        )
        return est, (lambda m, X: m.predict_proba(X)[:, 1].astype(np.float64))

    if name == "lightgbm":
        lgb = _optional_import("lightgbm")
        assert lgb is not None
        est = lgb.LGBMClassifier(
            n_estimators=gbdt_n_estimators,
            num_leaves=63,
            learning_rate=0.05,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            scale_pos_weight=spw,
            n_jobs=-1,
            random_state=seed,
            verbose=-1,
        )
        return est, (lambda m, X: m.predict_proba(X)[:, 1].astype(np.float64))

    raise ValueError(f"Unknown base estimator: {name!r}")


def _make_tree_meta_learner(
    best_tree_name: str,
    seed: int,
    y_train: np.ndarray,
    rf_n_estimators: int = 100,
    gbdt_n_estimators: int = 300,
) -> tuple[Any, Any]:
    """Use the same strong tree family as Rung 1 for tree-based meta-learners (Variant A & B2)."""
    return _make_supervised_estimator(
        name=best_tree_name,
        seed=seed,
        y_train_ref=y_train,
        rf_n_estimators=rf_n_estimators,
        gbdt_n_estimators=gbdt_n_estimators,
    )


def _generate_unsupervised_oof_and_refit(
    X_train: np.ndarray,
    y_train: np.ndarray,
    oof_groups: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    seed: int,
    if_n_estimators: int = 100,
    if_max_samples: int = 2048,
    pca_n_components: int = 15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Build leak-free 5-col unsupervised meta-features for train (OOF), val, and test (benign refit)."""
    unique_groups = np.unique(oof_groups)
    gkf = GroupKFold(n_splits=len(unique_groups))

    n_tr = len(X_train)
    oof_if_s = np.full(n_tr, np.nan, dtype=np.float64)
    oof_pca_s = np.full(n_tr, np.nan, dtype=np.float64)
    oof_if_b = np.full(n_tr, np.nan, dtype=np.float32)
    oof_pca_b = np.full(n_tr, np.nan, dtype=np.float32)
    scored_counts = np.zeros(n_tr, dtype=np.int32)
    fold_audit: list[dict[str, Any]] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(X_train, y_train, oof_groups)):
        tr_groups = set(np.unique(oof_groups[tr_idx]).tolist())
        va_groups = set(np.unique(oof_groups[va_idx]).tolist())
        if not tr_groups.isdisjoint(va_groups):
            raise AssertionError(f"Unsupervised OOF fold {fold_idx} leaked groups!")

        X_tr_benign = extract_benign_only_rows(X_train[tr_idx], y_train[tr_idx])
        y_tr_benign = np.zeros(len(X_tr_benign), dtype=np.int8)

        if_det = BenignIsolationForest(
            n_estimators=if_n_estimators,
            max_samples=if_max_samples,
            random_state=seed + fold_idx,
        ).fit(X_tr_benign, y_tr_benign)
        pca_det = BenignPCAReconstruction(
            n_components=pca_n_components,
            random_state=seed + fold_idx,
        ).fit(X_tr_benign, y_tr_benign)

        s_if = if_det.score(X_train[va_idx])
        s_pca = pca_det.score(X_train[va_idx])
        oof_if_s[va_idx] = s_if
        oof_pca_s[va_idx] = s_pca
        oof_if_b[va_idx] = if_det.predict_binary(s_if)
        oof_pca_b[va_idx] = pca_det.predict_binary(s_pca)
        scored_counts[va_idx] += 1

        fold_audit.append(
            {
                "fold": fold_idx,
                "train_groups": sorted(tr_groups),
                "val_groups": sorted(va_groups),
                "benign_fit_rows": int(len(X_tr_benign)),
                "val_rows": int(len(va_idx)),
            }
        )
        del X_tr_benign, y_tr_benign, if_det, pca_det
        gc.collect()
        print(f"    [unsup OOF] fold {fold_idx + 1}/{len(unique_groups)} done", flush=True)

    if not np.all(scored_counts == 1):
        raise AssertionError("Unsupervised OOF invariant failed: every train row must be scored once!")

    U_oof = assemble_unsup_meta_matrix(oof_if_s, oof_pca_s, oof_if_b, oof_pca_b)

    # Refit strictly on ALL benign-only rows of full training split for val/test inference
    X_all_benign = extract_benign_only_rows(X_train, y_train)
    y_all_benign = np.zeros(len(X_all_benign), dtype=np.int8)

    if_full = BenignIsolationForest(
        n_estimators=if_n_estimators,
        max_samples=if_max_samples,
        random_state=seed,
    ).fit(X_all_benign, y_all_benign)
    pca_full = BenignPCAReconstruction(
        n_components=pca_n_components,
        random_state=seed,
    ).fit(X_all_benign, y_all_benign)
    del X_all_benign, y_all_benign
    gc.collect()

    val_if_s = if_full.score(X_val)
    val_pca_s = pca_full.score(X_val)
    U_val = assemble_unsup_meta_matrix(
        val_if_s, val_pca_s, if_full.predict_binary(val_if_s), pca_full.predict_binary(val_pca_s)
    )

    test_if_s = if_full.score(X_test)
    test_pca_s = pca_full.score(X_test)
    U_test = assemble_unsup_meta_matrix(
        test_if_s, test_pca_s, if_full.predict_binary(test_if_s), pca_full.predict_binary(test_pca_s)
    )
    del if_full, pca_full
    gc.collect()

    return U_oof, U_val, U_test, fold_audit


def _fit_val_tuned_logreg_meta(
    M_train: np.ndarray,
    y_train: np.ndarray,
    M_val: np.ndarray,
    y_val: np.ndarray,
    M_test: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Train a regularized LogisticRegression meta-learner (C tuned strictly on val PR-AUC)."""
    _, M_tr_s, M_va_s, M_te_s = fit_train_only_scaler(M_train, M_val, M_test)
    assert M_va_s is not None and M_te_s is not None

    best_pr = -1.0
    best_c = 1.0
    best_clf: LogisticRegression | None = None
    best_val_s: np.ndarray | None = None

    for c_val in (0.01, 0.1, 1.0, 10.0):
        clf = LogisticRegression(
            C=c_val,
            class_weight="balanced",
            solver="lbfgs",
            max_iter=500,
            random_state=seed,
        )
        clf.fit(M_tr_s, y_train)
        vs = clf.decision_function(M_va_s).astype(np.float64)
        pr = float(average_precision_score(y_val, vs))
        if pr > best_pr:
            best_pr = pr
            best_c = c_val
            best_clf = clf
            best_val_s = vs

    assert best_clf is not None and best_val_s is not None
    test_s = best_clf.decision_function(M_te_s).astype(np.float64)
    return best_val_s, test_s, {
        "best_C": best_c,
        "best_val_pr_auc": best_pr,
        "coef": [float(x) for x in best_clf.coef_.ravel().tolist()],
        "intercept": float(best_clf.intercept_[0]),
    }


def run_stacking_pipeline_for_split(
    X_train: np.ndarray,
    y_train: np.ndarray,
    oof_groups: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    seed: int,
    rf_n_estimators: int = 100,
    gbdt_n_estimators: int = 300,
    if_n_estimators: int = 100,
    if_max_samples: int = 2048,
    pca_n_components: int = 15,
) -> dict[str, Any]:
    """Run the full leak-free P4/P9 stacking & ablation pipeline on a single (train, val, test) split.

    Reusable directly by both Phase 4 (known-attack chronological split) and Phase 5 (LOFO).
    """
    t_start = time.perf_counter()
    sup_names = _available_supervised_base_names()

    # 1. Leak-free benign-only unsupervised OOF + full benign refit
    print("  [step 1/4] Unsupervised OOF + benign refit (IsolationForest, PCA)...", flush=True)
    U_oof, U_val, U_test, unsup_audit = _generate_unsupervised_oof_and_refit(
        X_train=X_train,
        y_train=y_train,
        oof_groups=oof_groups,
        X_val=X_val,
        X_test=X_test,
        seed=seed,
        if_n_estimators=if_n_estimators,
        if_max_samples=if_max_samples,
        pca_n_components=pca_n_components,
    )

    # 2. Leak-free supervised base OOF + full train refit
    S_oof_cols: list[np.ndarray] = []
    S_val_cols: list[np.ndarray] = []
    S_test_cols: list[np.ndarray] = []
    sup_val_pr_aucs: dict[str, float] = {}
    sup_audit: dict[str, list[dict[str, Any]]] = {}

    for idx_b, bname in enumerate(sup_names, start=1):
        tb = time.perf_counter()
        print(f"  [step 2/4] Supervised OOF + refit ({idx_b}/{len(sup_names)}): {bname}...", flush=True)
        _, score_fn = _make_supervised_estimator(
            bname, seed, y_train, rf_n_estimators=rf_n_estimators, gbdt_n_estimators=gbdt_n_estimators
        )
        oof_s, fa = generate_group_oof_scores(
            estimator_factory=lambda bn=bname: _make_supervised_estimator(
                bn, seed, y_train, rf_n_estimators=rf_n_estimators, gbdt_n_estimators=gbdt_n_estimators
            )[0],
            X_train=X_train,
            y_train=y_train,
            groups=oof_groups,
            benign_only_fit=False,
            score_fn=score_fn,
        )
        sup_audit[bname] = fa

        full_est, full_score_fn = _make_supervised_estimator(
            bname, seed, y_train, rf_n_estimators=rf_n_estimators, gbdt_n_estimators=gbdt_n_estimators
        )
        full_est.fit(X_train, y_train)
        val_s = full_score_fn(full_est, X_val)
        test_s = full_score_fn(full_est, X_test)
        del full_est
        gc.collect()

        S_oof_cols.append(oof_s.astype(np.float32))
        S_val_cols.append(val_s.astype(np.float32))
        S_test_cols.append(test_s.astype(np.float32))
        sup_val_pr_aucs[bname] = float(average_precision_score(y_val, val_s))
        print(
            f"    -> {bname} done in {time.perf_counter() - tb:.1f}s (val PR-AUC={sup_val_pr_aucs[bname]:.4f})",
            flush=True,
        )

    S_oof = np.column_stack(S_oof_cols).astype(np.float32)
    S_val = np.column_stack(S_val_cols).astype(np.float32)
    S_test = np.column_stack(S_test_cols).astype(np.float32)

    # Select Rung 1 single best tree strictly on validation PR-AUC
    tree_candidates = [m for m in sup_names if m in ("random_forest", "xgboost", "lightgbm")]
    best_tree_name = max(tree_candidates, key=lambda m: sup_val_pr_aucs[m])
    best_tree_idx = sup_names.index(best_tree_name)

    scores: dict[str, dict[str, np.ndarray]] = {}
    meta_details: dict[str, Any] = {
        "supervised_base_pool": sup_names,
        "supervised_base_val_pr_auc": sup_val_pr_aucs,
        "rung1_best_tree_selected_on_val": best_tree_name,
        "unsupervised_meta_columns": list(UNSUP_META_FEATURE_NAMES),
    }

    # Standalone unsupervised detectors
    scores["unsup_isolation_forest"] = {
        "val": U_val[:, 0].astype(np.float64),
        "test": U_test[:, 0].astype(np.float64),
    }
    scores["unsup_pca_recon"] = {
        "val": U_val[:, 1].astype(np.float64),
        "test": U_test[:, 1].astype(np.float64),
    }

    # Rung 1: Single best tree model
    scores["rung1_single_best_tree"] = {
        "val": S_val[:, best_tree_idx].astype(np.float64),
        "test": S_test[:, best_tree_idx].astype(np.float64),
    }

    # Rung 2: Single best tree OOF score + benign-only unsupervised scores [tree, IF, PCA]
    r2_tr = np.column_stack([S_oof[:, best_tree_idx], U_oof[:, 0], U_oof[:, 1]]).astype(np.float32)
    r2_va = np.column_stack([S_val[:, best_tree_idx], U_val[:, 0], U_val[:, 1]]).astype(np.float32)
    r2_te = np.column_stack([S_test[:, best_tree_idx], U_test[:, 0], U_test[:, 1]]).astype(np.float32)
    r2_val_s, r2_test_s, r2_info = _fit_val_tuned_logreg_meta(r2_tr, y_train, r2_va, y_val, r2_te, seed=seed)
    scores["rung2_tree_plus_unsup_scores"] = {"val": r2_val_s, "test": r2_test_s}
    meta_details["rung2_meta"] = r2_info

    # Rung 3 Variant A (Protocol P4a): Unsupervised base -> supervised tree meta on [X_orig + U_oof]
    print(f"  [step 3/4] Fitting Rung 3A meta ({best_tree_name} on [X + unsup])...", flush=True)
    varA_tr = np.hstack([X_train, U_oof]).astype(np.float32)
    varA_va = np.hstack([X_val, U_val]).astype(np.float32)
    varA_te = np.hstack([X_test, U_test]).astype(np.float32)
    varA_est, varA_score_fn = _make_tree_meta_learner(
        best_tree_name, seed + 101, y_train, rf_n_estimators=rf_n_estimators, gbdt_n_estimators=gbdt_n_estimators
    )
    varA_est.fit(varA_tr, y_train)
    scores["rung3_varA_unsup_to_sup_meta"] = {
        "val": varA_score_fn(varA_est, varA_va),
        "test": varA_score_fn(varA_est, varA_te),
    }
    del varA_tr, varA_va, varA_te, varA_est
    gc.collect()

    # Rung 3 Variant B1 (Protocol P4b without passthrough): [S_oof + U_oof] -> LogisticRegression meta
    varB1_tr = np.hstack([S_oof, U_oof]).astype(np.float32)
    varB1_va = np.hstack([S_val, U_val]).astype(np.float32)
    varB1_te = np.hstack([S_test, U_test]).astype(np.float32)
    b1_val_s, b1_test_s, b1_info = _fit_val_tuned_logreg_meta(varB1_tr, y_train, varB1_va, y_val, varB1_te, seed=seed)
    scores["rung3_varB1_oof_no_passthrough"] = {"val": b1_val_s, "test": b1_test_s}
    meta_details["rung3_varB1_meta"] = b1_info
    del varB1_tr, varB1_va, varB1_te
    gc.collect()

    # Rung 3 Variant B2 (Protocol P4b with passthrough): [X_orig + S_oof + U_oof] -> tree meta
    print(f"  [step 4/4] Fitting Rung 3B2 passthrough meta ({best_tree_name} on [X + sup + unsup])...", flush=True)
    varB2_tr = np.hstack([X_train, S_oof, U_oof]).astype(np.float32)
    varB2_va = np.hstack([X_val, S_val, U_val]).astype(np.float32)
    varB2_te = np.hstack([X_test, S_test, U_test]).astype(np.float32)
    varB2_est, varB2_score_fn = _make_tree_meta_learner(
        best_tree_name, seed + 202, y_train, rf_n_estimators=rf_n_estimators, gbdt_n_estimators=gbdt_n_estimators
    )
    varB2_est.fit(varB2_tr, y_train)
    scores["rung3_varB2_oof_with_passthrough"] = {
        "val": varB2_score_fn(varB2_est, varB2_va),
        "test": varB2_score_fn(varB2_est, varB2_te),
    }
    del varB2_tr, varB2_va, varB2_te, varB2_est
    gc.collect()

    return {
        "scores": scores,
        "meta_details": meta_details,
        "unsup_fold_audit": unsup_audit,
        "sup_fold_audit": sup_audit,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
    }


def _flatten_system_row(seed: int, system_name: str, rec: dict[str, Any]) -> dict[str, Any]:
    t = rec["test_metrics"]
    v = rec["val_metrics"]
    op3 = t["operating_points"]["fpr_0.001"]
    op2 = t["operating_points"]["fpr_0.01"]
    dedup = rec["dedup_diagnostics"]["dedup_test_unique_features"]
    unseen = rec["dedup_diagnostics"]["unseen_in_train_features"]
    return {
        "system": system_name,
        "seed": seed,
        "val_pr_auc": v["pr_auc"],
        "test_pr_auc": t["pr_auc"],
        "test_roc_auc": t["roc_auc"],
        "test_bounded_roc_auc_1e2_norm": t["bounded_roc_auc_1e2_norm"],
        "test_tpr_at_1e3": op3["tpr"],
        "test_fpr_at_1e3": op3["fpr"],
        "test_prec_at_1e3": op3["precision"],
        "test_f1_at_1e3": op3["f1"],
        "test_mcc_at_1e3": op3["mcc"],
        "fp_alerts_day_at_1e3": op3["fp_alerts_per_day"],
        "test_tpr_at_1e2": op2["tpr"],
        "test_fpr_at_1e2": op2["fpr"],
        "test_prec_at_1e2": op2["precision"],
        "test_f1_at_1e2": op2["f1"],
        "test_mcc_at_1e2": op2["mcc"],
        "fp_alerts_day_at_1e2": op2["fp_alerts_per_day"],
        "dedup_test_pr_auc": dedup["pr_auc"],
        "unseen_test_pr_auc": unseen["pr_auc"],
        "unseen_test_tpr_at_1e3": unseen["operating_points"]["fpr_0.001"]["tpr"],
        "unseen_test_tpr_at_1e2": unseen["operating_points"]["fpr_0.01"]["tpr"],
    }


def _aggregate_ablation(checkpoints_dir: Path, output_dir: Path, seeds: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_seed_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []

    for s in seeds:
        ckpt = checkpoints_dir / f"stacking_seed{s}.json"
        if not ckpt.exists():
            continue
        blob = json.loads(ckpt.read_text(encoding="utf-8"))
        for sys_name in ABLATION_SYSTEM_ORDER:
            if sys_name not in blob["systems"]:
                continue
            srec = blob["systems"][sys_name]
            per_seed_rows.append(_flatten_system_row(s, sys_name, srec))
            for op_key, cls_list in srec["per_class_test"].items():
                for cinfo in cls_list:
                    per_class_rows.append(
                        {"system": sys_name, "seed": s, "operating_point": op_key, **cinfo}
                    )

    per_seed_df = pd.DataFrame(per_seed_rows)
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
    for sys_name in ABLATION_SYSTEM_ORDER:
        sub = per_seed_df.loc[per_seed_df["system"] == sys_name] if not per_seed_df.empty else pd.DataFrame()
        if sub.empty:
            continue
        row: dict[str, Any] = {"system": sys_name, "n_seeds": int(len(sub))}
        for col in metric_cols:
            vals = sub[col].to_numpy(dtype=np.float64)
            row[f"{col}_mean"] = float(np.mean(vals))
            row[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        summary_rows.append(row)
    summary_df = pd.DataFrame(summary_rows)

    # Explicit deltas vs Rung 1 (Protocol P9: does each rung earn its place?)
    delta_rows: list[dict[str, Any]] = []
    if not per_seed_df.empty and "rung1_single_best_tree" in per_seed_df["system"].values:
        r1 = per_seed_df.loc[per_seed_df["system"] == "rung1_single_best_tree"].set_index("seed")
        delta_metrics = [
            "test_pr_auc",
            "test_bounded_roc_auc_1e2_norm",
            "test_tpr_at_1e3",
            "test_mcc_at_1e3",
            "fp_alerts_day_at_1e3",
            "test_tpr_at_1e2",
            "unseen_test_pr_auc",
        ]
        for sys_name in ABLATION_SYSTEM_ORDER:
            if sys_name == "rung1_single_best_tree":
                continue
            sub = per_seed_df.loc[per_seed_df["system"] == sys_name].set_index("seed")
            common = r1.index.intersection(sub.index)
            if len(common) == 0:
                continue
            drow: dict[str, Any] = {"system": sys_name, "vs": "rung1_single_best_tree", "n_paired_seeds": int(len(common))}
            for col in delta_metrics:
                diffs = (sub.loc[common, col] - r1.loc[common, col]).to_numpy(dtype=np.float64)
                drow[f"delta_{col}_mean"] = float(np.mean(diffs))
                drow[f"delta_{col}_std"] = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
            delta_rows.append(drow)
    delta_df = pd.DataFrame(delta_rows)

    per_class_summary_rows: list[dict[str, Any]] = []
    if not per_class_df.empty:
        for (sys_name, op_key, cls_name), grp in per_class_df.groupby(["system", "operating_point", "class"], sort=True):
            vals = grp["recall_or_tnr"].to_numpy(dtype=np.float64)
            per_class_summary_rows.append(
                {
                    "system": sys_name,
                    "operating_point": op_key,
                    "class": cls_name,
                    "is_attack": bool(grp["is_attack"].iloc[0]),
                    "support": int(grp["support"].iloc[0]),
                    "n_seeds": int(len(grp)),
                    "recall_or_tnr_mean": float(np.mean(vals)),
                    "recall_or_tnr_std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    "wilson_ci_low_seed0": float(grp["wilson_ci_low"].iloc[0]),
                    "wilson_ci_high_seed0": float(grp["wilson_ci_high"].iloc[0]),
                }
            )
    per_class_summary_df = pd.DataFrame(per_class_summary_rows)

    per_seed_df.to_csv(output_dir / "ablation_per_seed.csv", index=False)
    summary_df.to_csv(output_dir / "ablation_summary.csv", index=False)
    delta_df.to_csv(output_dir / "ablation_deltas_vs_rung1.csv", index=False)
    per_class_summary_df.to_csv(output_dir / "ablation_per_class_summary.csv", index=False)
    return summary_df, delta_df


def run_phase4_stacking(
    derived_dir: str | Path = "data_derived",
    experiments_config_path: str | Path = "configs/experiments.yaml",
    output_dir: str | Path = "artifacts/phase4_stacking_dev",
    use_dev_sample: bool = True,
    seeds: list[int] | None = None,
    rf_n_estimators: int = 100,
    gbdt_n_estimators: int = 300,
    if_n_estimators: int = 100,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run Phase 4 stacking & ablation across all fixed seeds with per-seed checkpointing."""
    exp_cfg = load_yaml(experiments_config_path)
    run_seeds = list(seeds) if seeds is not None else [int(s) for s in exp_cfg["seeds"]]
    target_fprs = [float(x) for x in exp_cfg["protocol"]["p3_target_fprs"]]

    out_path = resolve_path(output_dir)
    ckpt_dir = out_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    X_df, meta_df, feature_cols = load_derived_dataset(derived_dir=derived_dir, use_dev_sample=use_dev_sample)

    tr_mask = (meta_df["split"] == "train").to_numpy()
    va_mask = (meta_df["split"] == "val").to_numpy()
    te_mask = (meta_df["split"] == "test").to_numpy()

    X_train = X_df.loc[tr_mask].to_numpy(dtype=np.float32)
    y_train = meta_df.loc[tr_mask, "y_binary"].to_numpy(dtype=np.int8)
    oof_groups = meta_df.loc[tr_mask, "oof_block"].to_numpy(dtype=np.int16)

    X_val = X_df.loc[va_mask].to_numpy(dtype=np.float32)
    y_val = meta_df.loc[va_mask, "y_binary"].to_numpy(dtype=np.int8)

    X_test = X_df.loc[te_mask].to_numpy(dtype=np.float32)
    y_test = meta_df.loc[te_mask, "y_binary"].to_numpy(dtype=np.int8)
    meta_test = meta_df.loc[te_mask].reset_index(drop=True)

    tr_meta = meta_df.loc[tr_mask]
    train_feat_hashes = set(
        zip(tr_meta["feat_hash_h1"].to_numpy().tolist(), tr_meta["feat_hash_h2"].to_numpy().tolist())
    )
    # Free full DataFrames immediately (~1.5 GB RAM saved before fitting models on Colab)
    del X_df, meta_df, tr_meta, tr_mask, va_mask, te_mask
    gc.collect()

    git_commit = _get_git_commit()

    for seed in run_seeds:
        ckpt_file = ckpt_dir / f"stacking_seed{seed}.json"
        if ckpt_file.exists() and not overwrite:
            print(f"[resume] Skipping completed {ckpt_file.name}", flush=True)
            continue

        print(f"\n=== Phase 4 Stacking & Ablation: seed={seed} (mode={'dev_15pct' if use_dev_sample else 'full'}) ===", flush=True)
        pipe_out = run_stacking_pipeline_for_split(
            X_train=X_train,
            y_train=y_train,
            oof_groups=oof_groups,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            seed=seed,
            rf_n_estimators=rf_n_estimators,
            gbdt_n_estimators=gbdt_n_estimators,
            if_n_estimators=if_n_estimators,
        )

        systems_eval: dict[str, Any] = {}
        for sys_name in ABLATION_SYSTEM_ORDER:
            val_s = pipe_out["scores"][sys_name]["val"]
            test_s = pipe_out["scores"][sys_name]["test"]

            val_thresholds = {}
            thresholds_by_fpr: dict[float, float] = {}
            for tfpr in target_fprs:
                tinfo = select_threshold_at_fpr(y_val, val_s, tfpr)
                val_thresholds[f"fpr_{tfpr:g}"] = tinfo
                thresholds_by_fpr[tfpr] = tinfo["threshold"]

            val_metrics = evaluate_binary_scores(y_val, val_s, thresholds_by_fpr)
            test_metrics = evaluate_binary_scores(y_test, test_s, thresholds_by_fpr)
            dedup_diag = evaluate_dedup_diagnostics(
                y_test=y_test,
                test_scores=test_s,
                meta_test=meta_test,
                train_feat_hashes=train_feat_hashes,
                thresholds_by_fpr=thresholds_by_fpr,
            )
            per_class_test = {
                f"fpr_{tfpr:g}": evaluate_per_class_at_threshold(
                    y_true=y_test,
                    scores=test_s,
                    label_clean=meta_test["label_clean"],
                    threshold=thresholds_by_fpr[tfpr],
                )
                for tfpr in target_fprs
            }
            systems_eval[sys_name] = {
                "val_thresholds": val_thresholds,
                "val_metrics": val_metrics,
                "test_metrics": test_metrics,
                "dedup_diagnostics": dedup_diag,
                "per_class_test": per_class_test,
            }
            op3 = test_metrics["operating_points"]["fpr_0.001"]
            op2 = test_metrics["operating_points"]["fpr_0.01"]
            print(
                f"  {sys_name:34s} | PR-AUC={test_metrics['pr_auc']:.4f} | "
                f"TPR@1e-3={op3['tpr']:.4f} (FPR={op3['fpr']:.5f}, MCC={op3['mcc']:.4f}) | "
                f"TPR@1e-2={op2['tpr']:.4f}",
                flush=True,
            )

        blob = {
            "seed": seed,
            "git_commit": git_commit,
            "dataset_mode": "dev_15pct" if use_dev_sample else "full",
            "elapsed_sec": pipe_out["elapsed_sec"],
            "meta_details": pipe_out["meta_details"],
            "unsup_fold_audit": pipe_out["unsup_fold_audit"],
            "sup_fold_audit": pipe_out["sup_fold_audit"],
            "systems": systems_eval,
        }
        ckpt_file.write_text(json.dumps(blob, indent=2), encoding="utf-8")
        print(f"  [checkpoint saved] {ckpt_file.name} ({pipe_out['elapsed_sec']}s)", flush=True)

    summary_df, delta_df = _aggregate_ablation(ckpt_dir, out_path, run_seeds)

    run_meta = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "dataset_mode": "dev_15pct" if use_dev_sample else "full",
        "derived_dir": str(resolve_path(derived_dir)),
        "feature_count": len(feature_cols),
        "supervised_base_pool": _available_supervised_base_names(),
        "seeds": run_seeds,
        "target_fprs": target_fprs,
        "rf_n_estimators": rf_n_estimators,
        "gbdt_n_estimators": gbdt_n_estimators,
        "if_n_estimators": if_n_estimators,
    }
    (out_path / "run_metadata.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
    return {
        "run_metadata": run_meta,
        "summary_rows": summary_df.to_dict(orient="records"),
        "delta_rows": delta_df.to_dict(orient="records"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 leak-free OOF stacking and ablation ladder.")
    parser.add_argument("--derived-dir", default="data_derived", help="Directory containing Parquet files")
    parser.add_argument("--config", default="configs/experiments.yaml", help="Path to experiments.yaml")
    parser.add_argument("--output-dir", default="artifacts/phase4_stacking_dev", help="Output directory")
    parser.add_argument("--full", action="store_true", help="Run on full dataset instead of 15% dev sample")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Override seeds list")
    parser.add_argument("--rf-n-estimators", type=int, default=100, help="Trees per RF base/meta model")
    parser.add_argument("--gbdt-n-estimators", type=int, default=300, help="Trees per GBDT base/meta model")
    parser.add_argument("--if-n-estimators", type=int, default=100, help="Trees per IsolationForest detector")
    parser.add_argument("--overwrite", action="store_true", help="Re-run even if checkpoints exist")
    args = parser.parse_args()

    run_phase4_stacking(
        derived_dir=args.derived_dir,
        experiments_config_path=args.config,
        output_dir=args.output_dir,
        use_dev_sample=not args.full,
        seeds=args.seeds,
        rf_n_estimators=args.rf_n_estimators,
        gbdt_n_estimators=args.gbdt_n_estimators,
        if_n_estimators=args.if_n_estimators,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()

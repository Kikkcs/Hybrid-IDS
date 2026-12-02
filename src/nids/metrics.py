"""Protocol P3 & P6 evaluation metrics, validation-only FPR thresholding, and diagnostics.

All operating-point thresholds are selected strictly on validation benign scores.
Operational daily alert rates are anchored to the Phase 1 verified dataset rates
(316,513.2 mean benign flows/day; 419,995.2 mean total flows/day).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    matthews_corrcoef,
    roc_auc_score,
    roc_curve,
)


# Verified Phase 1 audit daily flow rates (commit efc241b, artifacts/phase1_audit/audit_summary.json)
MEAN_BENIGN_FLOWS_PER_DAY: float = 316513.2
MEAN_TOTAL_FLOWS_PER_DAY: float = 419995.2


def wilson_ci(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Compute exact Wilson score confidence interval for binomial proportion k / n."""
    if n <= 0:
        return (float("nan"), float("nan"))
    z = float(stats.norm.ppf(1.0 - (1.0 - confidence) / 2.0))
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    margin = (z / denom) * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))
    lo = 0.0 if k == 0 else max(0.0, center - margin)
    hi = 1.0 if k == n else min(1.0, center + margin)
    return (lo, hi)


def select_threshold_at_fpr(
    y_val: np.ndarray,
    val_scores: np.ndarray,
    target_fpr: float,
) -> dict[str, float]:
    """Select an alert threshold strictly on validation benign scores (Protocol P3).

    Guarantees empirical validation FPR (``mean(neg_scores >= threshold)``) is
    ``<= target_fpr``, even when discrete score ties occur (e.g., decision trees
    or 1-feature rules).
    """
    y_arr = np.asarray(y_val)
    s_arr = np.asarray(val_scores, dtype=np.float64)
    neg_scores = np.sort(s_arr[y_arr == 0])
    n_neg = len(neg_scores)
    if n_neg == 0:
        raise ValueError("Cannot select validation threshold: zero benign rows in validation set.")

    k_max = int(math.floor(target_fpr * n_neg))
    if k_max <= 0:
        tau = float(np.nextafter(neg_scores[-1], np.inf))
    else:
        idx = n_neg - k_max
        cand = float(neg_scores[idx])
        # If benign rows below idx share the exact same score, advance past the tie
        # so empirical val FPR does not silently exceed target_fpr.
        if idx > 0 and neg_scores[idx - 1] == cand:
            nxt = int(np.searchsorted(neg_scores, cand, side="right"))
            if nxt >= n_neg:
                tau = float(np.nextafter(neg_scores[-1], np.inf))
            else:
                tau = float(neg_scores[nxt])
        else:
            tau = cand

    actual_val_fpr = float(np.mean(neg_scores >= tau))
    pos_scores = s_arr[y_arr == 1]
    actual_val_tpr = float(np.mean(pos_scores >= tau)) if len(pos_scores) > 0 else float("nan")
    return {
        "target_fpr": float(target_fpr),
        "threshold": tau,
        "val_fpr": actual_val_fpr,
        "val_tpr": actual_val_tpr,
    }


def bounded_partial_roc_auc(
    y_true: np.ndarray,
    scores: np.ndarray,
    max_fpr: float = 0.01,
) -> dict[str, float]:
    """Compute both standardized and normalized partial ROC-AUC over FPR in [0, max_fpr]."""
    y_arr = np.asarray(y_true, dtype=np.int8)
    s_arr = np.asarray(scores, dtype=np.float64)
    if len(np.unique(y_arr)) < 2:
        return {"bounded_roc_auc_std": float("nan"), "bounded_roc_auc_norm": float("nan")}

    std_auc = float(roc_auc_score(y_arr, s_arr, max_fpr=max_fpr))

    fpr, tpr, _ = roc_curve(y_arr, s_arr)
    # Clip ROC curve cleanly at max_fpr with linear interpolation at the boundary
    stop_idx = int(np.searchsorted(fpr, max_fpr, side="right"))
    fpr_sub = fpr[:stop_idx]
    tpr_sub = tpr[:stop_idx]
    if len(fpr_sub) == 0 or fpr_sub[-1] < max_fpr:
        tpr_at_max = float(np.interp(max_fpr, fpr, tpr))
        fpr_sub = np.append(fpr_sub, max_fpr)
        tpr_sub = np.append(tpr_sub, tpr_at_max)
    raw_area = float(np.trapezoid(tpr_sub, fpr_sub))
    norm_auc = raw_area / float(max_fpr)
    return {
        "bounded_roc_auc_std": std_auc,
        "bounded_roc_auc_norm": norm_auc,
    }


def evaluate_operating_point(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    target_fpr: float,
    mean_benign_flows_per_day: float = MEAN_BENIGN_FLOWS_PER_DAY,
    mean_total_flows_per_day: float = MEAN_TOTAL_FLOWS_PER_DAY,
) -> dict[str, Any]:
    """Compute binary classification and daily alert-volume metrics at a fixed threshold."""
    y_arr = np.asarray(y_true, dtype=np.int8)
    s_arr = np.asarray(scores, dtype=np.float64)
    y_pred = (s_arr >= threshold).astype(np.int8)

    tp = int(np.sum((y_arr == 1) & (y_pred == 1)))
    fp = int(np.sum((y_arr == 0) & (y_pred == 1)))
    tn = int(np.sum((y_arr == 0) & (y_pred == 0)))
    fn = int(np.sum((y_arr == 1) & (y_pred == 0)))

    n_pos = tp + fn
    n_neg = tn + fp
    n_tot = len(y_arr)

    tpr = float(tp / n_pos) if n_pos > 0 else float("nan")
    fpr = float(fp / n_neg) if n_neg > 0 else float("nan")
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    f1 = float(2.0 * precision * tpr / (precision + tpr)) if (precision + tpr) > 0 else 0.0
    mcc = float(matthews_corrcoef(y_arr, y_pred)) if (len(np.unique(y_arr)) == 2 and len(np.unique(y_pred)) == 2) else 0.0

    # Operational alert rates anchored to Phase 1 verified daily flow volume
    fp_alerts_per_day = float(fpr * mean_benign_flows_per_day) if not math.isnan(fpr) else float("nan")
    total_alerts_per_day = float(((tp + fp) / n_tot) * mean_total_flows_per_day) if n_tot > 0 else float("nan")

    return {
        "target_fpr": float(target_fpr),
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "tpr": tpr,
        "fpr": fpr,
        "precision": precision,
        "f1": f1,
        "mcc": mcc,
        "fp_alerts_per_day": fp_alerts_per_day,
        "total_alerts_per_day": total_alerts_per_day,
    }


def evaluate_per_class_at_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    label_clean: np.ndarray | pd.Series,
    threshold: float,
    benign_label: str = "BENIGN",
) -> list[dict[str, Any]]:
    """Compute per-class recall/specificity, precision context, F1, and Wilson 95% CIs."""
    y_arr = np.asarray(y_true, dtype=np.int8)
    s_arr = np.asarray(scores, dtype=np.float64)
    lbl_arr = np.asarray(label_clean, dtype=object)
    y_pred = (s_arr >= threshold).astype(np.int8)

    # Overall binary precisions (used as precision context for binary detectors)
    total_tp = int(np.sum((y_arr == 1) & (y_pred == 1)))
    total_fp = int(np.sum((y_arr == 0) & (y_pred == 1)))
    total_tn = int(np.sum((y_arr == 0) & (y_pred == 0)))
    total_fn = int(np.sum((y_arr == 1) & (y_pred == 0)))

    attack_prec = float(total_tp / (total_tp + total_fp)) if (total_tp + total_fp) > 0 else 0.0
    benign_prec = float(total_tn / (total_tn + total_fn)) if (total_tn + total_fn) > 0 else 0.0

    rows: list[dict[str, Any]] = []
    for cls_name in sorted(np.unique(lbl_arr).tolist()):
        mask = lbl_arr == cls_name
        n = int(np.sum(mask))
        if cls_name == benign_label:
            correct = int(np.sum(y_pred[mask] == 0))
            rate = float(correct / n) if n > 0 else float("nan")
            ci_lo, ci_hi = wilson_ci(correct, n)
            prec = benign_prec
            f1 = float(2.0 * prec * rate / (prec + rate)) if (prec + rate) > 0 else 0.0
            rows.append(
                {
                    "class": cls_name,
                    "is_attack": False,
                    "support": n,
                    "correct": correct,
                    "missed_or_fp": n - correct,
                    "recall_or_tnr": rate,
                    "wilson_ci_low": ci_lo,
                    "wilson_ci_high": ci_hi,
                    "binary_precision_context": prec,
                    "binary_f1_context": f1,
                }
            )
        else:
            detected = int(np.sum(y_pred[mask] == 1))
            recall = float(detected / n) if n > 0 else float("nan")
            ci_lo, ci_hi = wilson_ci(detected, n)
            prec = attack_prec
            f1 = float(2.0 * prec * recall / (prec + recall)) if (prec + recall) > 0 else 0.0
            rows.append(
                {
                    "class": cls_name,
                    "is_attack": True,
                    "support": n,
                    "correct": detected,
                    "missed_or_fp": n - detected,
                    "recall_or_tnr": recall,
                    "wilson_ci_low": ci_lo,
                    "wilson_ci_high": ci_hi,
                    "binary_precision_context": prec,
                    "binary_f1_context": f1,
                }
            )
    return rows


def evaluate_binary_scores(
    y_true: np.ndarray,
    scores: np.ndarray,
    thresholds_by_fpr: dict[float, float],
    max_fpr_bounded: float = 0.01,
) -> dict[str, Any]:
    """Evaluate threshold-free metrics and all validation-selected operating points."""
    y_arr = np.asarray(y_true, dtype=np.int8)
    s_arr = np.asarray(scores, dtype=np.float64)

    has_both = len(np.unique(y_arr)) == 2
    pr_auc = float(average_precision_score(y_arr, s_arr)) if has_both else float("nan")
    roc_auc = float(roc_auc_score(y_arr, s_arr)) if has_both else float("nan")
    b_auc = bounded_partial_roc_auc(y_arr, s_arr, max_fpr=max_fpr_bounded)

    out: dict[str, Any] = {
        "n_rows": int(len(y_arr)),
        "n_attack": int(np.sum(y_arr == 1)),
        "n_benign": int(np.sum(y_arr == 0)),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "bounded_roc_auc_1e2_std": b_auc["bounded_roc_auc_std"],
        "bounded_roc_auc_1e2_norm": b_auc["bounded_roc_auc_norm"],
        "operating_points": {},
    }
    for target_fpr, tau in sorted(thresholds_by_fpr.items()):
        key = f"fpr_{target_fpr:g}"
        out["operating_points"][key] = evaluate_operating_point(
            y_true=y_arr,
            scores=s_arr,
            threshold=tau,
            target_fpr=target_fpr,
        )
    return out


def evaluate_dedup_diagnostics(
    y_test: np.ndarray,
    test_scores: np.ndarray,
    meta_test: pd.DataFrame,
    train_feat_hashes: set[tuple[int, int]],
    thresholds_by_fpr: dict[float, float],
) -> dict[str, Any]:
    """Diagnose generalization vs. memorization of repeated feature vectors on test.

    Computes Protocol P6 metrics on:
    1. ``dedup_test_unique_features``: one row per unique 82-feature vector in test.
    2. ``unseen_in_train_features``: only test rows whose feature vector never appeared in train.
    """
    h1 = meta_test["feat_hash_h1"].to_numpy()
    h2 = meta_test["feat_hash_h2"].to_numpy()

    # 1. Deduplicate unique feature vectors within test (keep first chronological occurrence)
    dedup_mask = ~meta_test.duplicated(subset=["feat_hash_h1", "feat_hash_h2"], keep="first").to_numpy()

    # 2. Keep only test rows whose feature vector never appeared in train
    unseen_mask = np.array(
        [(a, b) not in train_feat_hashes for a, b in zip(h1.tolist(), h2.tolist())],
        dtype=bool,
    )

    return {
        "dedup_test_unique_features": evaluate_binary_scores(
            y_true=y_test[dedup_mask],
            scores=test_scores[dedup_mask],
            thresholds_by_fpr=thresholds_by_fpr,
        ),
        "unseen_in_train_features": evaluate_binary_scores(
            y_true=y_test[unseen_mask],
            scores=test_scores[unseen_mask],
            thresholds_by_fpr=thresholds_by_fpr,
        ),
        "pct_test_rows_unseen_in_train": float(100.0 * np.mean(unseen_mask)),
        "pct_test_rows_unique_within_test": float(100.0 * np.mean(dedup_mask)),
    }


def paired_wilcoxon(values_a: list[float] | np.ndarray, values_b: list[float] | np.ndarray) -> dict[str, Any]:
    """Run paired Wilcoxon signed-rank test when sample count and non-zero diffs permit."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if len(a) != len(b):
        raise ValueError("Paired arrays must have equal length.")
    diffs = a - b
    non_zero = diffs[diffs != 0.0]
    if len(non_zero) < 6:
        return {
            "n_pairs": int(len(a)),
            "n_nonzero_diffs": int(len(non_zero)),
            "mean_diff": float(np.mean(diffs)) if len(diffs) > 0 else float("nan"),
            "statistic": None,
            "p_value": None,
            "note": "Insufficient non-zero paired differences (need >= 6) for Wilcoxon signed-rank test.",
        }
    stat, p_val = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return {
        "n_pairs": int(len(a)),
        "n_nonzero_diffs": int(len(non_zero)),
        "mean_diff": float(np.mean(diffs)),
        "statistic": float(stat),
        "p_value": float(p_val),
        "note": "ok",
    }

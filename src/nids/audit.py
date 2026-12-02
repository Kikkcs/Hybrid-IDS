"""Read-only Phase 1 data audit for CIC-IDS2017 Improved CSV files.

This module inspects the raw CSV files strictly read-only and produces
reproducible audit summaries (JSON + CSV tables) in ``artifacts/phase1_audit/``.
It never modifies raw files and never generates, augments, or fabricates rows.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import pandas as pd

from src.nids.config import REPO_ROOT, load_yaml, resolve_path


def _get_git_commit() -> str:
    """Return the short HEAD commit hash if available, else 'unknown'."""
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


def _hash_128(df: pd.DataFrame) -> np.ndarray:
    """Compute a fast, deterministic 128-bit pair hash (two uint64 halves) per row.

    Splitting columns into two halves and hashing each with pandas' C-level
    ``hash_pandas_object`` gives 128 bits of entropy (negligible birthday
    collision risk at 2.1M rows) while running in seconds.
    """
    cols = list(df.columns)
    mid = max(1, len(cols) // 2)
    h1 = pd.util.hash_pandas_object(df[cols[:mid]], index=False).to_numpy(dtype=np.uint64)
    if mid < len(cols):
        h2 = pd.util.hash_pandas_object(df[cols[mid:]], index=False).to_numpy(dtype=np.uint64)
    else:
        h2 = np.zeros_like(h1)
    # Pack as structured array of two uint64 values for fast numpy/dict ops.
    out = np.empty(len(df), dtype=[("h1", np.uint64), ("h2", np.uint64)])
    out["h1"] = h1
    out["h2"] = h2
    return out


def _normalize_label_relabel_benign(label: str, attempted_cat: Any, benign_label: str) -> str:
    """Apply the proposed Liu et al. (2022) policy: relabel Attempted flows as BENIGN."""
    if str(label).endswith(" - Attempted") or (pd.notna(attempted_cat) and int(attempted_cat) != -1):
        return benign_label
    return str(label)


def run_audit(
    dataset_config_path: str | Path = "configs/dataset.yaml",
    output_dir: str | Path = "artifacts/phase1_audit",
    chunksize: int = 100_000,
) -> dict[str, Any]:
    """Run a comprehensive read-only audit across all chronological raw CSVs."""
    cfg = load_yaml(dataset_config_path)
    ds_cfg = cfg["dataset"]
    schema_cfg = cfg["schema"]

    raw_dir = resolve_path(ds_cfg["raw_dir_local"])
    files: list[str] = list(ds_cfg["files_chronological"])
    metadata_cols: list[str] = list(schema_cfg["metadata_columns"])
    label_col: str = schema_cfg["label_column"]
    attempted_col: str = schema_cfg["attempted_column"]
    benign_label: str = schema_cfg["benign_label"]

    out_path = resolve_path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Verify schema consistency across files first (header-only read).
    headers: dict[str, list[str]] = {}
    for fname in files:
        fpath = raw_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Expected raw file not found: {fpath}")
        headers[fname] = list(pd.read_csv(fpath, nrows=0).columns)

    ref_header = headers[files[0]]
    all_headers_identical = all(h == ref_header for h in headers.values())
    if not all_headers_identical:
        raise ValueError("Raw CSV headers differ across files; inspect manually before auditing.")

    excluded = set(metadata_cols) | {label_col, attempted_col}
    feature_cols = [c for c in ref_header if c not in excluded]
    non_id_cols = [c for c in ref_header if c != "id"]

    # Global accumulators
    per_file_stats: list[dict[str, Any]] = []
    per_day_class_rows: list[dict[str, Any]] = []

    # Per-column quality stats for features
    col_nan = Counter({c: 0 for c in feature_cols})
    col_posinf = Counter({c: 0 for c in feature_cols})
    col_neginf = Counter({c: 0 for c in feature_cols})
    col_non_numeric = Counter({c: 0 for c in feature_cols})
    col_neg = Counter({c: 0 for c in feature_cols})
    col_min: dict[str, float] = {c: float("inf") for c in feature_cols}
    col_max: dict[str, float] = {c: float("-inf") for c in feature_cols}
    # Track up to 3 distinct finite values per column to identify exact constants cleanly
    col_distinct_sample: dict[str, set[float]] = {c: set() for c in feature_cols}
    meta_nan = Counter({c: 0 for c in metadata_cols + [label_col, attempted_col]})

    # Row-level NaN/Inf counters
    total_rows = 0
    rows_any_nan = 0
    rows_any_inf = 0
    rows_any_nan_or_inf = 0
    bad_rows_by_label: Counter[str] = Counter()

    # Global duplicate & label-conflict tracking using compact 128-bit hashes
    # Maps hash -> int count or bitmask/set of labels
    full_row_no_id_counts: Counter[tuple[int, int]] = Counter()
    full_row_with_id_counts: Counter[tuple[int, int]] = Counter()

    # For feature-only duplicates & label conflicts:
    # Store hash -> [count, set_of_raw_labels, set_of_norm_labels, set_of_days]
    feat_hash_count: Counter[tuple[int, int]] = Counter()
    feat_hash_raw_labels: dict[tuple[int, int], set[str]] = defaultdict(set)
    feat_hash_norm_labels: dict[tuple[int, int], set[str]] = defaultdict(set)
    feat_hash_days: dict[tuple[int, int], set[str]] = defaultdict(set)

    # Host IP tracking
    day_src_ips: dict[str, set[str]] = {}
    day_dst_ips: dict[str, set[str]] = {}
    day_all_ips: dict[str, set[str]] = {}
    family_src_ips: dict[str, Counter[str]] = defaultdict(Counter)
    family_dst_ips: dict[str, Counter[str]] = defaultdict(Counter)
    family_ts_min: dict[str, pd.Timestamp] = {}
    family_ts_max: dict[str, pd.Timestamp] = {}
    family_days: dict[str, set[str]] = defaultdict(set)
    family_counts_confirmed: Counter[str] = Counter()
    family_counts_attempted: Counter[str] = Counter()

    # Also track per-file feature duplicates for within-day vs cross-day breakdown
    within_file_dup_summary: dict[str, dict[str, int]] = {}

    for fname in files:
        day_name = Path(fname).stem  # monday .. friday
        fpath = raw_dir / fname

        file_rows = 0
        file_nan_rows = 0
        file_inf_rows = 0
        file_nan_or_inf_rows = 0
        file_nat_ts = 0
        file_ts_min: pd.Timestamp | None = None
        file_ts_max: pd.Timestamp | None = None
        file_out_of_order_steps = 0
        prev_last_ts: pd.Timestamp | None = None

        file_class_counter: Counter[tuple[str, int]] = Counter()
        file_src_set: set[str] = set()
        file_dst_set: set[str] = set()
        file_feat_seen: set[tuple[int, int]] = set()
        file_feat_dup_rows = 0
        file_exact_no_id_seen: set[tuple[int, int]] = set()
        file_exact_no_id_dup_rows = 0

        for chunk in pd.read_csv(fpath, chunksize=chunksize, low_memory=False):
            n = len(chunk)
            file_rows += n
            total_rows += n

            # Metadata NaN audit
            for mc in metadata_cols + [label_col, attempted_col]:
                meta_nan[mc] += int(chunk[mc].isna().sum())

            # Timestamp parsing and monotonicity audit
            ts = pd.to_datetime(chunk["Timestamp"], errors="coerce")
            nat_count = int(ts.isna().sum())
            file_nat_ts += nat_count
            valid_ts = ts.dropna()
            if len(valid_ts) > 0:
                cmin = valid_ts.min()
                cmax = valid_ts.max()
                file_ts_min = cmin if file_ts_min is None else min(file_ts_min, cmin)
                file_ts_max = cmax if file_ts_max is None else max(file_ts_max, cmax)

                # Count strict backward steps within valid timestamps
                ts_vals = valid_ts.to_numpy()
                if prev_last_ts is not None and ts_vals[0] < prev_last_ts.to_numpy():
                    file_out_of_order_steps += 1
                if len(ts_vals) > 1:
                    file_out_of_order_steps += int(np.sum(ts_vals[1:] < ts_vals[:-1]))
                prev_last_ts = valid_ts.iloc[-1]

            # Labels & Attempted Category breakdown
            labels_str = chunk[label_col].astype(str)
            att_vals = pd.to_numeric(chunk[attempted_col], errors="coerce").fillna(-999).astype(int)
            for (lbl, att), cnt in Counter(zip(labels_str, att_vals)).items():
                file_class_counter[(lbl, att)] += cnt

            # Host IP & family timestamp tracking
            src_ips = chunk["Src IP"].astype(str)
            dst_ips = chunk["Dst IP"].astype(str)
            file_src_set.update(src_ips.unique())
            file_dst_set.update(dst_ips.unique())

            # Group by raw label inside chunk for per-family IP & timestamp windows
            chunk_meta = pd.DataFrame(
                {
                    "label": labels_str,
                    "att": att_vals,
                    "src": src_ips,
                    "dst": dst_ips,
                    "ts": ts,
                }
            )
            for lbl, grp in chunk_meta.groupby("label", sort=False):
                is_attempted = lbl.endswith(" - Attempted")
                base_fam = lbl[: -len(" - Attempted")] if is_attempted else lbl
                if is_attempted:
                    family_counts_attempted[base_fam] += len(grp)
                else:
                    family_counts_confirmed[base_fam] += len(grp)

                # Track IPs & timestamps for confirmed labels (and BENIGN)
                if not is_attempted:
                    family_days[base_fam].add(day_name)
                    family_src_ips[base_fam].update(grp["src"].value_counts().to_dict())
                    family_dst_ips[base_fam].update(grp["dst"].value_counts().to_dict())
                    g_ts = grp["ts"].dropna()
                    if len(g_ts) > 0:
                        gmin, gmax = g_ts.min(), g_ts.max()
                        family_ts_min[base_fam] = gmin if base_fam not in family_ts_min else min(family_ts_min[base_fam], gmin)
                        family_ts_max[base_fam] = gmax if base_fam not in family_ts_max else max(family_ts_max[base_fam], gmax)

            # Feature quality audit (convert to numeric safely to catch hidden strings)
            feat_df = chunk[feature_cols].copy()
            chunk_nan_mask = np.zeros(n, dtype=bool)
            chunk_inf_mask = np.zeros(n, dtype=bool)

            for c in feature_cols:
                s_raw = feat_df[c]
                if not pd.api.types.is_numeric_dtype(s_raw):
                    s_num = pd.to_numeric(s_raw, errors="coerce")
                    new_nans = int(s_num.isna().sum() - s_raw.isna().sum())
                    col_non_numeric[c] += max(0, new_nans)
                    feat_df[c] = s_num
                else:
                    s_num = s_raw

                arr = s_num.to_numpy(dtype=np.float64, copy=False)
                is_nan = np.isnan(arr)
                is_posinf = np.isposinf(arr)
                is_neginf = np.isneginf(arr)
                is_inf = is_posinf | is_neginf

                col_nan[c] += int(is_nan.sum())
                col_posinf[c] += int(is_posinf.sum())
                col_neginf[c] += int(is_neginf.sum())
                chunk_nan_mask |= is_nan
                chunk_inf_mask |= is_inf

                finite_vals = arr[~(is_nan | is_inf)]
                if finite_vals.size > 0:
                    col_neg[c] += int(np.sum(finite_vals < 0))
                    cmin_v = float(finite_vals.min())
                    cmax_v = float(finite_vals.max())
                    if cmin_v < col_min[c]:
                        col_min[c] = cmin_v
                    if cmax_v > col_max[c]:
                        col_max[c] = cmax_v
                    if len(col_distinct_sample[c]) < 3:
                        for v in np.unique(finite_vals)[:3]:
                            col_distinct_sample[c].add(float(v))
                            if len(col_distinct_sample[c]) >= 3:
                                break

            c_nan_rows = int(chunk_nan_mask.sum())
            c_inf_rows = int(chunk_inf_mask.sum())
            c_bad_mask = chunk_nan_mask | chunk_inf_mask
            c_bad_rows = int(c_bad_mask.sum())
            file_nan_rows += c_nan_rows
            file_inf_rows += c_inf_rows
            file_nan_or_inf_rows += c_bad_rows
            rows_any_nan += c_nan_rows
            rows_any_inf += c_inf_rows
            rows_any_nan_or_inf += c_bad_rows
            if c_bad_rows > 0:
                bad_rows_by_label.update(labels_str[c_bad_mask].value_counts().to_dict())

            # Exact row duplicate hashing (with id & without id)
            h_with_id = _hash_128(chunk)
            for h1, h2 in zip(h_with_id["h1"].tolist(), h_with_id["h2"].tolist()):
                full_row_with_id_counts[(h1, h2)] += 1

            h_no_id = _hash_128(chunk[non_id_cols])
            for h1, h2 in zip(h_no_id["h1"].tolist(), h_no_id["h2"].tolist()):
                key = (h1, h2)
                full_row_no_id_counts[key] += 1
                if key in file_exact_no_id_seen:
                    file_exact_no_id_dup_rows += 1
                else:
                    file_exact_no_id_seen.add(key)

            # Feature-only duplicate & label-conflict hashing
            # Canonicalize -0.0 -> +0.0 via pure NumPy IEEE-754 (+ 0.0) to avoid pandas/numexpr df.where issues
            feat_arr = feat_df.to_numpy(dtype=np.float64, copy=True) + 0.0
            feat_canon = pd.DataFrame(feat_arr, columns=feature_cols)
            h_feat = _hash_128(feat_canon)

            norm_labels = [
                _normalize_label_relabel_benign(lbl, att, benign_label)
                for lbl, att in zip(labels_str.tolist(), att_vals.tolist())
            ]
            raw_labels_list = labels_str.tolist()

            for key, raw_l, norm_l in zip(
                zip(h_feat["h1"].tolist(), h_feat["h2"].tolist()),
                raw_labels_list,
                norm_labels,
            ):
                if key in file_feat_seen:
                    file_feat_dup_rows += 1
                else:
                    file_feat_seen.add(key)
                feat_hash_count[key] += 1
                feat_hash_raw_labels[key].add(raw_l)
                feat_hash_norm_labels[key].add(norm_l)
                feat_hash_days[key].add(day_name)

        # Finalize per-file stats
        day_src_ips[day_name] = file_src_set
        day_dst_ips[day_name] = file_dst_set
        day_all_ips[day_name] = file_src_set | file_dst_set
        within_file_dup_summary[day_name] = {
            "rows": file_rows,
            "within_file_exact_dup_rows_no_id": file_exact_no_id_dup_rows,
            "within_file_feature_dup_rows": file_feat_dup_rows,
            "within_file_unique_feature_vectors": len(file_feat_seen),
        }

        benign_rows_file = sum(cnt for (lbl, _), cnt in file_class_counter.items() if lbl == benign_label)
        attempted_rows_file = sum(cnt for (lbl, att), cnt in file_class_counter.items() if lbl.endswith(" - Attempted") or att != -1)
        confirmed_attack_rows_file = file_rows - benign_rows_file - attempted_rows_file

        span_hours = (
            float((file_ts_max - file_ts_min).total_seconds() / 3600.0)
            if (file_ts_min is not None and file_ts_max is not None)
            else None
        )
        per_file_stats.append(
            {
                "day": day_name,
                "file": fname,
                "rows": file_rows,
                "benign_rows": benign_rows_file,
                "confirmed_attack_rows": confirmed_attack_rows_file,
                "attempted_rows": attempted_rows_file,
                "nan_rows": file_nan_rows,
                "inf_rows": file_inf_rows,
                "nan_or_inf_rows": file_nan_or_inf_rows,
                "nat_timestamps": file_nat_ts,
                "ts_min": str(file_ts_min) if file_ts_min is not None else None,
                "ts_max": str(file_ts_max) if file_ts_max is not None else None,
                "capture_span_hours": round(span_hours, 4) if span_hours is not None else None,
                "flows_per_hour": round(file_rows / span_hours, 2) if (span_hours and span_hours > 0) else None,
                "out_of_order_ts_steps": file_out_of_order_steps,
                "unique_src_ips": len(file_src_set),
                "unique_dst_ips": len(file_dst_set),
                "unique_all_ips": len(file_src_set | file_dst_set),
                "within_file_exact_dup_rows_no_id": file_exact_no_id_dup_rows,
                "within_file_feature_dup_rows": file_feat_dup_rows,
            }
        )

        for (lbl, att), cnt in sorted(file_class_counter.items()):
            per_day_class_rows.append(
                {
                    "day": day_name,
                    "file": fname,
                    "label": lbl,
                    "attempted_category": att,
                    "is_attempted": lbl.endswith(" - Attempted") or att != -1,
                    "rows": cnt,
                    "pct_of_day": round(100.0 * cnt / file_rows, 4),
                }
            )

    # Global duplicate & label-conflict summaries
    exact_with_id_dup_rows = sum(c - 1 for c in full_row_with_id_counts.values() if c > 1)
    exact_no_id_dup_rows = sum(c - 1 for c in full_row_no_id_counts.values() if c > 1)

    unique_feat_vectors = len(feat_hash_count)
    feat_dup_rows_global = total_rows - unique_feat_vectors
    feat_vectors_with_dups = sum(1 for c in feat_hash_count.values() if c > 1)
    cross_day_feat_vectors = sum(1 for days in feat_hash_days.values() if len(days) > 1)
    cross_day_feat_rows = sum(feat_hash_count[k] for k, days in feat_hash_days.items() if len(days) > 1)

    # Conflict analysis under raw labels, normalized (relabel_as_benign), and binary
    raw_conflict_vectors = 0
    raw_conflict_rows = 0
    raw_conflict_pairs: Counter[str] = Counter()

    norm_conflict_vectors = 0
    norm_conflict_rows = 0
    norm_conflict_pairs: Counter[str] = Counter()

    binary_norm_conflict_vectors = 0
    binary_norm_conflict_rows = 0

    for k, cnt in feat_hash_count.items():
        r_set = feat_hash_raw_labels[k]
        if len(r_set) > 1:
            raw_conflict_vectors += 1
            raw_conflict_rows += cnt
            raw_conflict_pairs[" | ".join(sorted(r_set))] += cnt

        n_set = feat_hash_norm_labels[k]
        if len(n_set) > 1:
            norm_conflict_vectors += 1
            norm_conflict_rows += cnt
            norm_conflict_pairs[" | ".join(sorted(n_set))] += cnt
            has_benign = benign_label in n_set
            has_attack = any(x != benign_label for x in n_set)
            if has_benign and has_attack:
                binary_norm_conflict_vectors += 1
                binary_norm_conflict_rows += cnt

    # Column quality summary table
    col_quality_rows: list[dict[str, Any]] = []
    constant_cols: list[str] = []
    cols_with_nan: list[str] = []
    cols_with_inf: list[str] = []
    cols_with_neg: list[str] = []

    for c in feature_cols:
        n_nan = col_nan[c]
        n_pinf = col_posinf[c]
        n_ninf = col_neginf[c]
        n_nonnum = col_non_numeric[c]
        n_neg = col_neg[c]
        c_min = None if col_min[c] == float("inf") else col_min[c]
        c_max = None if col_max[c] == float("-inf") else col_max[c]
        is_constant = len(col_distinct_sample[c]) <= 1 and n_pinf == 0 and n_ninf == 0
        if is_constant:
            constant_cols.append(c)
        if n_nan > 0:
            cols_with_nan.append(c)
        if (n_pinf + n_ninf) > 0:
            cols_with_inf.append(c)
        if n_neg > 0:
            cols_with_neg.append(c)
        col_quality_rows.append(
            {
                "column": c,
                "nan_count": n_nan,
                "posinf_count": n_pinf,
                "neginf_count": n_ninf,
                "non_numeric_count": n_nonnum,
                "negative_count": n_neg,
                "min_finite": c_min,
                "max_finite": c_max,
                "is_constant": is_constant,
                "constant_value": next(iter(col_distinct_sample[c])) if (is_constant and len(col_distinct_sample[c]) == 1) else None,
            }
        )

    # Host IP overlap matrix across days
    day_names = [Path(f).stem for f in files]
    host_overlap_matrix: dict[str, dict[str, int]] = {}
    for d1 in day_names:
        host_overlap_matrix[d1] = {}
        for d2 in day_names:
            host_overlap_matrix[d1][d2] = len(day_all_ips[d1] & day_all_ips[d2])

    # Per-family host & timestamp summary (confirmed labels + BENIGN)
    benign_all_ips = set(family_src_ips[benign_label].keys()) | set(family_dst_ips[benign_label].keys())
    all_families = sorted(set(family_counts_confirmed.keys()) | set(family_counts_attempted.keys()))
    family_summary_rows: list[dict[str, Any]] = []
    for fam in all_families:
        conf_n = family_counts_confirmed[fam]
        att_n = family_counts_attempted[fam]
        src_counter = family_src_ips[fam]
        dst_counter = family_dst_ips[fam]
        fam_all_ips = set(src_counter.keys()) | set(dst_counter.keys())
        overlap_with_benign = len(fam_all_ips & benign_all_ips) if fam != benign_label else len(fam_all_ips)
        tmin = family_ts_min.get(fam)
        tmax = family_ts_max.get(fam)
        dur_min = round((tmax - tmin).total_seconds() / 60.0, 2) if (tmin is not None and tmax is not None) else None
        family_summary_rows.append(
            {
                "family": fam,
                "days_present": ",".join(sorted(family_days[fam])),
                "confirmed_rows": conf_n,
                "attempted_rows": att_n,
                "total_family_rows": conf_n + att_n,
                "tiny_class_lt_100": (fam != benign_label) and (conf_n < 100),
                "ts_min": str(tmin) if tmin is not None else None,
                "ts_max": str(tmax) if tmax is not None else None,
                "active_span_minutes": dur_min,
                "unique_src_ips": len(src_counter),
                "unique_dst_ips": len(dst_counter),
                "ips_shared_with_benign": overlap_with_benign,
                "top_src_ips": "; ".join(f"{ip}({cnt})" for ip, cnt in src_counter.most_common(3)),
                "top_dst_ips": "; ".join(f"{ip}({cnt})" for ip, cnt in dst_counter.most_common(3)),
            }
        )

    # Operational daily flow rates (Protocol P3/P6 alerts/day reference)
    daily_flow_counts = [d["rows"] for d in per_file_stats]
    daily_benign_counts = [d["benign_rows"] for d in per_file_stats]
    mean_flows_per_day = float(np.mean(daily_flow_counts))
    median_flows_per_day = float(np.median(daily_flow_counts))
    mean_benign_per_day = float(np.mean(daily_benign_counts))

    summary: dict[str, Any] = {
        "audit_metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": _get_git_commit(),
            "raw_dir": str(raw_dir),
            "dataset_name": ds_cfg["name"],
            "release_type": ds_cfg["release_type"],
            "total_files": len(files),
            "total_columns": len(ref_header),
            "metadata_columns_count": len(metadata_cols),
            "feature_columns_count": len(feature_cols),
            "all_headers_identical": all_headers_identical,
            "total_rows": total_rows,
        },
        "per_file_summary": per_file_stats,
        "daily_flow_rates": {
            "mean_total_flows_per_day": round(mean_flows_per_day, 2),
            "median_total_flows_per_day": round(median_flows_per_day, 2),
            "min_total_flows_per_day": int(min(daily_flow_counts)),
            "max_total_flows_per_day": int(max(daily_flow_counts)),
            "mean_benign_flows_per_day": round(mean_benign_per_day, 2),
            "implied_alerts_per_day_at_fpr_1e_3_on_mean_benign": round(mean_benign_per_day * 1e-3, 2),
            "implied_alerts_per_day_at_fpr_1e_2_on_mean_benign": round(mean_benign_per_day * 1e-2, 2),
        },
        "quality_issues": {
            "metadata_nan_counts": dict(meta_nan),
            "rows_with_any_feature_nan": rows_any_nan,
            "rows_with_any_feature_inf": rows_any_inf,
            "rows_with_any_feature_nan_or_inf": rows_any_nan_or_inf,
            "pct_rows_nan_or_inf": round(100.0 * rows_any_nan_or_inf / total_rows, 5),
            "nan_or_inf_rows_by_raw_label": dict(bad_rows_by_label.most_common()),
            "columns_with_nan": cols_with_nan,
            "columns_with_inf": cols_with_inf,
            "constant_feature_columns": constant_cols,
            "constant_feature_count": len(constant_cols),
            "columns_with_negative_values_count": len(cols_with_neg),
        },
        "duplicates_and_conflicts": {
            "exact_full_row_duplicates_with_id": exact_with_id_dup_rows,
            "exact_full_row_duplicates_without_id": exact_no_id_dup_rows,
            "unique_feature_vectors_global": unique_feat_vectors,
            "feature_only_duplicate_rows_global": feat_dup_rows_global,
            "pct_feature_only_duplicate_rows": round(100.0 * feat_dup_rows_global / total_rows, 4),
            "feature_vectors_appearing_gt1_time": feat_vectors_with_dups,
            "cross_day_shared_feature_vectors": cross_day_feat_vectors,
            "cross_day_shared_feature_rows": cross_day_feat_rows,
            "raw_label_conflict_unique_vectors": raw_conflict_vectors,
            "raw_label_conflict_total_rows": raw_conflict_rows,
            "raw_label_conflict_top_pairs": dict(raw_conflict_pairs.most_common(15)),
            "relabel_benign_conflict_unique_vectors": norm_conflict_vectors,
            "relabel_benign_conflict_total_rows": norm_conflict_rows,
            "relabel_benign_conflict_top_pairs": dict(norm_conflict_pairs.most_common(15)),
            "binary_relabel_benign_conflict_unique_vectors": binary_norm_conflict_vectors,
            "binary_relabel_benign_conflict_total_rows": binary_norm_conflict_rows,
            "within_file_duplicate_summary": within_file_dup_summary,
        },
        "host_overlap_matrix_all_ips": host_overlap_matrix,
        "tiny_classes_lt_100_confirmed": [
            {"family": r["family"], "confirmed_rows": r["confirmed_rows"], "attempted_rows": r["attempted_rows"]}
            for r in family_summary_rows
            if r["tiny_class_lt_100"]
        ],
    }

    # Write reproducible summary artifacts (never raw rows)
    (out_path / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(per_file_stats).to_csv(out_path / "per_file_summary.csv", index=False)
    pd.DataFrame(per_day_class_rows).to_csv(out_path / "per_day_class_counts.csv", index=False)
    pd.DataFrame(col_quality_rows).to_csv(out_path / "feature_quality.csv", index=False)
    pd.DataFrame(family_summary_rows).to_csv(out_path / "family_summary.csv", index=False)
    pd.DataFrame(host_overlap_matrix).to_csv(out_path / "host_overlap_matrix.csv")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1 read-only data audit on CIC-IDS2017 Improved CSVs.")
    parser.add_argument("--config", default="configs/dataset.yaml", help="Path to dataset.yaml")
    parser.add_argument("--output-dir", default="artifacts/phase1_audit", help="Output directory for audit summaries")
    parser.add_argument("--chunksize", type=int, default=100_000, help="CSV read chunk size")
    args = parser.parse_args()

    summary = run_audit(dataset_config_path=args.config, output_dir=args.output_dir, chunksize=args.chunksize)
    meta = summary["audit_metadata"]
    q = summary["quality_issues"]
    d = summary["duplicates_and_conflicts"]
    print(f"Audit complete (commit={meta['git_commit']}): {meta['total_rows']:,} rows across {meta['total_files']} files.")
    print(f"NaN/Inf rows: {q['rows_with_any_feature_nan_or_inf']:,} ({q['pct_rows_nan_or_inf']}%) | Constant features: {q['constant_feature_count']}")
    print(
        f"Exact dups (no id): {d['exact_full_row_duplicates_without_id']:,} | "
        f"Feature-only dups: {d['feature_only_duplicate_rows_global']:,} ({d['pct_feature_only_duplicate_rows']}%)"
    )
    print(
        f"Label conflicts (raw): {d['raw_label_conflict_total_rows']:,} rows ({d['raw_label_conflict_unique_vectors']:,} vectors) | "
        f"(relabel_as_benign): {d['relabel_benign_conflict_total_rows']:,} rows ({d['relabel_benign_conflict_unique_vectors']:,} vectors)"
    )


if __name__ == "__main__":
    main()

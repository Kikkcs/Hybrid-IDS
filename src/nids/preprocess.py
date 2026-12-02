"""Phase 2 deterministic cleaning, chronological splitting, and Parquet export.

Reads raw CIC-IDS2017 Improved CSVs strictly read-only and writes:
- ``data_derived/full_features.parquet`` (row_uid + 82 float32 flow features ONLY)
- ``data_derived/full_metadata.parquet`` (row_uid + identifiers, timestamps, labels, splits)
- ``data_derived/dev_sample_15pct_features.parquet`` (seeded 15% real-row dev sample)
- ``data_derived/dev_sample_15pct_metadata.parquet`` (seeded 15% real-row dev metadata)
- ``artifacts/phase2_prep/prep_manifest.json`` & ``split_summary.csv`` (provenance & SHA-256)

Hard constraints honored:
- Zero synthetic, augmented, simulated, or modified feature rows.
- Raw CSV directory is never modified.
- Strict separation between model features (X) and metadata/identifiers (Protocol P1).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import pandas as pd

from src.nids.audit import _hash_128
from src.nids.config import REPO_ROOT, load_yaml, resolve_path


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


def _sha256_file(path: Path, buf_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(buf_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().upper()


def _advance_past_ts_ties(ts_ns: np.ndarray, idx: int, min_idx: int, max_idx: int) -> int:
    """Adjust a split cutpoint so identical timestamps never straddle a boundary."""
    n = len(ts_ns)
    idx = max(min_idx, min(idx, max_idx))
    if 0 < idx < n and ts_ns[idx] == ts_ns[idx - 1]:
        fwd = idx
        while fwd < max_idx and ts_ns[fwd] == ts_ns[fwd - 1]:
            fwd += 1
        if fwd < max_idx and ts_ns[fwd] != ts_ns[fwd - 1]:
            return fwd
        bwd = idx - 1
        while bwd > min_idx and ts_ns[bwd] == ts_ns[bwd - 1]:
            bwd -= 1
        if bwd > min_idx and ts_ns[bwd] != ts_ns[bwd - 1]:
            return bwd
        raise ValueError(f"Cannot find strict timestamp boundary near index {idx} in range [{min_idx}, {max_idx}]")
    return idx


def _assign_chronological_splits(
    meta: pd.DataFrame,
    train_frac: float,
    val_frac: float,
    oof_n_blocks: int,
    tiny_min_rows: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Assign split, oof_block, and is_tiny_class on a globally timestamp-sorted metadata table."""
    n = len(meta)
    splits = np.full(n, "", dtype=object)
    oof_blocks = np.full(n, -1, dtype=np.int16)
    is_tiny = np.zeros(n, dtype=bool)

    # Identify tiny confirmed attack classes (< tiny_min_rows)
    attack_mask = meta["y_binary"].to_numpy() == 1
    attack_counts = meta.loc[attack_mask, "label_clean"].value_counts()
    tiny_labels = set(attack_counts[attack_counts < tiny_min_rows].index.tolist())

    tiny_mask = meta["label_clean"].isin(tiny_labels).to_numpy()
    is_tiny[tiny_mask] = True
    splits[tiny_mask] = "open_world_only"

    stratum_logs: list[dict[str, Any]] = []
    ts_all_ns = meta["Timestamp"].astype("int64").to_numpy()

    # Log tiny-class strata first
    for (day, lbl), grp in meta.loc[tiny_mask].groupby(["day", "label_clean"], sort=True):
        idx_arr = grp.index.to_numpy()
        stratum_logs.append(
            {
                "day": day,
                "label_clean": lbl,
                "is_tiny_class": True,
                "total_rows": int(len(idx_arr)),
                "train_rows": 0,
                "val_rows": 0,
                "test_rows": 0,
                "open_world_only_rows": int(len(idx_arr)),
                "train_ts_max": None,
                "val_ts_min": None,
                "val_ts_max": None,
                "test_ts_min": None,
                "strict_ts_order_verified": True,
            }
        )

    # Split every non-tiny (day, label_clean) stratum chronologically
    non_tiny_df = meta.loc[~tiny_mask]
    for (day, lbl), grp in non_tiny_df.groupby(["day", "label_clean"], sort=True):
        idx_arr = grp.index.to_numpy()
        # grp preserves global chronological sort order; verify monotonically non-decreasing
        ts_ns = ts_all_ns[idx_arr]
        if len(ts_ns) > 1 and np.any(ts_ns[1:] < ts_ns[:-1]):
            raise AssertionError(f"Stratum ({day}, {lbl}) is not sorted chronologically!")

        m = len(idx_arr)
        raw_c1 = int(round(m * train_frac))
        raw_c2 = int(round(m * (train_frac + val_frac)))

        c1 = _advance_past_ts_ties(ts_ns, raw_c1, min_idx=oof_n_blocks, max_idx=m - 2)
        c2 = _advance_past_ts_ties(ts_ns, raw_c2, min_idx=c1 + 1, max_idx=m - 1)

        train_idx = idx_arr[:c1]
        val_idx = idx_arr[c1:c2]
        test_idx = idx_arr[c2:]

        if len(train_idx) == 0 or len(val_idx) == 0 or len(test_idx) == 0:
            raise AssertionError(f"Empty split produced for ({day}, {lbl}): {len(train_idx)}/{len(val_idx)}/{len(test_idx)}")

        # Strict timestamp separation assertion
        if not (ts_all_ns[train_idx[-1]] < ts_all_ns[val_idx[0]] and ts_all_ns[val_idx[-1]] < ts_all_ns[test_idx[0]]):
            raise AssertionError(f"Timestamp overlap detected across train/val/test in ({day}, {lbl})!")

        splits[train_idx] = "train"
        splits[val_idx] = "val"
        splits[test_idx] = "test"

        # Assign chronological OOF time blocks (0 .. oof_n_blocks-1) inside train_idx
        train_ts_ns = ts_all_ns[train_idx]
        tm = len(train_idx)
        cuts = [0]
        prev_cut = 0
        for b in range(1, oof_n_blocks):
            raw_b = int(round(tm * (b / oof_n_blocks)))
            remaining_blocks = oof_n_blocks - b
            cut_b = _advance_past_ts_ties(train_ts_ns, raw_b, min_idx=prev_cut + 1, max_idx=tm - remaining_blocks)
            cuts.append(cut_b)
            prev_cut = cut_b
        cuts.append(tm)

        for b in range(oof_n_blocks):
            b_slice = train_idx[cuts[b] : cuts[b + 1]]
            if len(b_slice) == 0:
                raise AssertionError(f"Empty OOF block {b} in ({day}, {lbl})")
            oof_blocks[b_slice] = b
            if b > 0:
                prev_slice = train_idx[cuts[b - 1] : cuts[b]]
                if not (ts_all_ns[prev_slice[-1]] < ts_all_ns[b_slice[0]]):
                    raise AssertionError(f"OOF block timestamp overlap between {b-1} and {b} in ({day}, {lbl})!")

        stratum_logs.append(
            {
                "day": day,
                "label_clean": lbl,
                "is_tiny_class": False,
                "total_rows": int(m),
                "train_rows": int(len(train_idx)),
                "val_rows": int(len(val_idx)),
                "test_rows": int(len(test_idx)),
                "open_world_only_rows": 0,
                "train_ts_max": str(meta.loc[train_idx[-1], "Timestamp"]),
                "val_ts_min": str(meta.loc[val_idx[0], "Timestamp"]),
                "val_ts_max": str(meta.loc[val_idx[-1], "Timestamp"]),
                "test_ts_min": str(meta.loc[test_idx[0], "Timestamp"]),
                "strict_ts_order_verified": True,
            }
        )

    if np.any(splits == ""):
        raise AssertionError("Unassigned rows remain in split vector!")

    return splits, oof_blocks, is_tiny, stratum_logs


def _build_dev_sample_indices(meta: pd.DataFrame, fraction: float, seed: int) -> np.ndarray:
    """Subsample real rows deterministically, stratified by (day, label_clean, split, oof_block).

    Tiny open_world_only classes (<100 rows total) are retained in full (151 real rows total)
    so local Phase 5 LOFO tests have real positive rows for every class.
    """
    rng = np.random.default_rng(seed)
    chosen: list[np.ndarray] = []

    tiny_idx = meta.index[meta["is_tiny_class"]].to_numpy()
    if len(tiny_idx) > 0:
        chosen.append(tiny_idx)

    non_tiny = meta.loc[~meta["is_tiny_class"]]
    for _, grp in non_tiny.groupby(["day", "label_clean", "split", "oof_block"], sort=True):
        idx = grp.index.to_numpy()
        k = max(1, int(round(len(idx) * fraction)))
        k = min(k, len(idx))
        picked = rng.choice(idx, size=k, replace=False)
        chosen.append(picked)

    all_idx = np.sort(np.concatenate(chosen))
    return all_idx


def run_preprocess(
    dataset_config_path: str | Path = "configs/dataset.yaml",
    manifest_dir: str | Path = "artifacts/phase2_prep",
    chunksize: int = 100_000,
) -> dict[str, Any]:
    """Execute Phase 2 cleaning, chronological splitting, and Parquet export."""
    cfg = load_yaml(dataset_config_path)
    ds_cfg = cfg["dataset"]
    schema_cfg = cfg["schema"]
    clean_cfg = cfg["cleaning"]
    split_cfg = cfg["splits"]
    dev_cfg = cfg["dev_sample"]

    raw_dir = resolve_path(ds_cfg["raw_dir_local"])
    derived_dir = resolve_path(ds_cfg["derived_dir_local"])
    derived_dir.mkdir(parents=True, exist_ok=True)
    out_manifest_dir = resolve_path(manifest_dir)
    out_manifest_dir.mkdir(parents=True, exist_ok=True)

    files: list[str] = list(ds_cfg["files_chronological"])
    metadata_cols: list[str] = list(schema_cfg["metadata_columns"])
    label_col: str = schema_cfg["label_column"]
    attempted_col: str = schema_cfg["attempted_column"]
    benign_label: str = schema_cfg["benign_label"]
    lofo_merges: dict[str, str] = dict(clean_cfg.get("lofo_family_merges", {}))

    ref_header = list(pd.read_csv(raw_dir / files[0], nrows=0).columns)
    excluded = set(metadata_cols) | {label_col, attempted_col}
    feature_cols = [c for c in ref_header if c not in excluded]
    non_id_cols = [c for c in ref_header if c != "id"]

    # ------------------------------------------------------------------
    # Pass 1: Identify exact duplicates (no id) & binary label conflicts
    # ------------------------------------------------------------------
    feat_binary_sets: dict[tuple[int, int], set[int]] = defaultdict(set)
    total_raw_rows = 0
    raw_nan_inf_rows = 0
    raw_attempted_relabelled = 0

    for fname in files:
        print(f"[Pass 1] Scanning {fname}...", flush=True)
        fpath = raw_dir / fname
        for chunk in pd.read_csv(fpath, chunksize=chunksize, low_memory=False):
            total_raw_rows += len(chunk)
            labels_str = chunk[label_col].astype(str)
            att_vals = pd.to_numeric(chunk[attempted_col], errors="coerce").fillna(-1).astype(int)
            is_att = labels_str.str.endswith(" - Attempted") | (att_vals != -1)
            raw_attempted_relabelled += int(is_att.sum())

            y_bin = np.where(is_att | (labels_str == benign_label), 0, 1).astype(np.int8)

            feat_f64 = chunk[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
            finite_mask = np.isfinite(feat_f64).all(axis=1)
            raw_nan_inf_rows += int((~finite_mask).sum())

            if not np.any(finite_mask):
                continue

            # Canonicalize -0.0 -> +0.0 in pure NumPy (+ 0.0) to avoid pandas/numexpr df.where issues
            feat_finite_arr = np.ascontiguousarray(feat_f64[finite_mask], dtype=np.float64) + 0.0
            feat_finite_df = pd.DataFrame(feat_finite_arr, columns=feature_cols)
            h_feat = _hash_128(feat_finite_df)
            if len(feat_finite_arr) >= 100 and len(np.unique(h_feat["h1"])) <= 1:
                raise RuntimeError(f"Feature hash collapse detected in Pass 1 on {fname}!")
            y_finite = y_bin[finite_mask]

            for h1, h2, yb in zip(h_feat["h1"].tolist(), h_feat["h2"].tolist(), y_finite.tolist()):
                feat_binary_sets[(h1, h2)].add(yb)

    binary_conflict_hashes = {k for k, s in feat_binary_sets.items() if len(s) > 1}
    del feat_binary_sets

    # ------------------------------------------------------------------
    # Pass 2: Filter, cast to float32, keep metadata separate, assemble
    # ------------------------------------------------------------------
    seen_exact_no_id: set[tuple[int, int]] = set()
    dropped_exact_dups = 0
    dropped_binary_conflicts = 0
    dropped_nan_inf = 0

    feat_chunks: list[pd.DataFrame] = []
    meta_chunks: list[pd.DataFrame] = []

    for day_order, fname in enumerate(files):
        print(f"[Pass 2] Cleaning {fname}...", flush=True)
        day_name = Path(fname).stem
        fpath = raw_dir / fname
        for chunk in pd.read_csv(fpath, chunksize=chunksize, low_memory=False):
            labels_str = chunk[label_col].astype(str)
            att_vals = pd.to_numeric(chunk[attempted_col], errors="coerce").fillna(-1).astype(int)
            is_att = labels_str.str.endswith(" - Attempted") | (att_vals != -1)
            label_clean = np.where(is_att, benign_label, labels_str.to_numpy())
            y_bin = np.where(label_clean == benign_label, 0, 1).astype(np.int8)

            # 1. Drop NaN/Inf in features
            feat_f64 = chunk[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
            keep_mask = np.isfinite(feat_f64).all(axis=1)
            dropped_nan_inf += int((~keep_mask).sum())

            if not np.any(keep_mask):
                continue

            sub_chunk = chunk.loc[keep_mask].reset_index(drop=True)
            sub_f64 = feat_f64[keep_mask]
            sub_label_clean = label_clean[keep_mask]
            sub_y_bin = y_bin[keep_mask]
            sub_att = att_vals.to_numpy()[keep_mask]
            sub_raw_label = labels_str.to_numpy()[keep_mask]

            # 2. Drop exact full-row duplicates (without id)
            h_no_id = _hash_128(sub_chunk[non_id_cols])
            exact_keep = np.ones(len(sub_chunk), dtype=bool)
            for i, (h1, h2) in enumerate(zip(h_no_id["h1"].tolist(), h_no_id["h2"].tolist())):
                k = (h1, h2)
                if k in seen_exact_no_id:
                    exact_keep[i] = False
                    dropped_exact_dups += 1
                else:
                    seen_exact_no_id.add(k)

            # 3. Compute canonical feature hash & drop binary-conflicting feature vectors
            # Canonicalize -0.0 -> +0.0 in pure NumPy (+ 0.0) to avoid pandas/numexpr df.where issues
            sub_f64_canon = np.ascontiguousarray(sub_f64, dtype=np.float64) + 0.0
            sub_f64_df = pd.DataFrame(sub_f64_canon, columns=feature_cols)
            h_feat = _hash_128(sub_f64_df)
            h1_arr = np.ascontiguousarray(h_feat["h1"], dtype=np.uint64)
            h2_arr = np.ascontiguousarray(h_feat["h2"], dtype=np.uint64)
            if len(sub_f64_canon) >= 100 and len(np.unique(h1_arr)) <= 1:
                raise RuntimeError(f"Feature hash collapse detected in Pass 2 on {fname}!")

            conflict_keep = np.ones(len(sub_chunk), dtype=bool)
            if clean_cfg.get("drop_binary_label_conflicts", True) and binary_conflict_hashes:
                for i, (h1, h2) in enumerate(zip(h1_arr.tolist(), h2_arr.tolist())):
                    if exact_keep[i] and (h1, h2) in binary_conflict_hashes:
                        conflict_keep[i] = False
                        dropped_binary_conflicts += 1

            final_keep = exact_keep & conflict_keep
            if not np.any(final_keep):
                continue

            # Cast features to float32 and verify zero overflow/NaN introduced
            sub_f32 = sub_f64[final_keep].astype(np.float32)
            if not np.isfinite(sub_f32).all():
                raise ValueError(f"float32 conversion introduced non-finite values in {fname}!")

            feat_chunks.append(pd.DataFrame(sub_f32, columns=feature_cols))

            meta_df = pd.DataFrame(
                {
                    "day": np.full(int(final_keep.sum()), day_name, dtype=object),
                    "day_order": np.full(int(final_keep.sum()), day_order, dtype=np.int8),
                    "id": sub_chunk.loc[final_keep, "id"].to_numpy(dtype=np.int64),
                    "Flow ID": sub_chunk.loc[final_keep, "Flow ID"].astype(str).to_numpy(),
                    "Src IP": sub_chunk.loc[final_keep, "Src IP"].astype(str).to_numpy(),
                    "Src Port": pd.to_numeric(sub_chunk.loc[final_keep, "Src Port"], errors="coerce").to_numpy(dtype=np.int32),
                    "Dst IP": sub_chunk.loc[final_keep, "Dst IP"].astype(str).to_numpy(),
                    "Dst Port": pd.to_numeric(sub_chunk.loc[final_keep, "Dst Port"], errors="coerce").to_numpy(dtype=np.int32),
                    "Timestamp": pd.to_datetime(sub_chunk.loc[final_keep, "Timestamp"], errors="raise").to_numpy(),
                    "raw_label": sub_raw_label[final_keep],
                    "attempted_category": sub_att[final_keep].astype(np.int16),
                    "label_clean": sub_label_clean[final_keep],
                    "y_binary": sub_y_bin[final_keep],
                    "feat_hash_h1": h1_arr[final_keep],
                    "feat_hash_h2": h2_arr[final_keep],
                }
            )
            meta_chunks.append(meta_df)

    del seen_exact_no_id

    full_feat = pd.concat(feat_chunks, ignore_index=True)
    full_meta = pd.concat(meta_chunks, ignore_index=True)
    del feat_chunks, meta_chunks

    # Global strict chronological sort: (Timestamp, day_order, id)
    sort_order = np.lexsort(
        (
            full_meta["id"].to_numpy(),
            full_meta["day_order"].to_numpy(),
            full_meta["Timestamp"].astype("int64").to_numpy(),
        )
    )
    full_feat = full_feat.iloc[sort_order].reset_index(drop=True)
    full_meta = full_meta.iloc[sort_order].reset_index(drop=True)

    # Assign monotonic row_uid (primary join key between feature & metadata tables)
    row_uid = np.arange(len(full_meta), dtype=np.int64)
    full_feat.insert(0, "row_uid", row_uid)
    full_meta.insert(0, "row_uid", row_uid)

    # Hard post-clean invariant: zero binary BENIGN-vs-ATTACK feature conflicts may remain
    # Vectorized lexsort check (0.2s, minimal RAM vs MultiIndex groupby on 1.7M unique groups)
    h1_all = full_meta["feat_hash_h1"].to_numpy()
    h2_all = full_meta["feat_hash_h2"].to_numpy()
    y_all = full_meta["y_binary"].to_numpy()
    h_order = np.lexsort((h2_all, h1_all))
    same_hash = (h1_all[h_order[1:]] == h1_all[h_order[:-1]]) & (h2_all[h_order[1:]] == h2_all[h_order[:-1]])
    diff_y = y_all[h_order[1:]] != y_all[h_order[:-1]]
    rem_conflicts = int(np.sum(same_hash & diff_y))
    if rem_conflicts != 0:
        raise AssertionError(f"Post-clean invariant failed: {rem_conflicts} binary label conflict transitions remain!")
    del h_order, same_hash, diff_y

    # Assign LOFO family (merging Thursday & Friday portscans under Portscan_All for Phase 5)
    full_meta["lofo_family"] = full_meta["label_clean"].map(lambda x: lofo_merges.get(x, x))

    # Assign splits & OOF blocks
    splits, oof_blocks, is_tiny, stratum_logs = _assign_chronological_splits(
        meta=full_meta,
        train_frac=float(split_cfg["train_frac"]),
        val_frac=float(split_cfg["val_frac"]),
        oof_n_blocks=int(split_cfg["oof_n_blocks"]),
        tiny_min_rows=int(clean_cfg["tiny_class_min_confirmed_rows"]),
    )
    full_meta["split"] = splits
    full_meta["oof_block"] = oof_blocks
    full_meta["is_tiny_class"] = is_tiny

    # Write full derived Parquet files
    full_feat_path = derived_dir / "full_features.parquet"
    full_meta_path = derived_dir / "full_metadata.parquet"
    full_feat.to_parquet(full_feat_path, index=False, compression="snappy")
    full_meta.to_parquet(full_meta_path, index=False, compression="snappy")

    # Build and write seeded 15% real-row dev sample
    dev_seed = int(dev_cfg["seed"])
    dev_frac = float(dev_cfg["fraction"])
    dev_idx = _build_dev_sample_indices(full_meta, fraction=dev_frac, seed=dev_seed)

    dev_feat = full_feat.iloc[dev_idx].reset_index(drop=True)
    dev_meta = full_meta.iloc[dev_idx].reset_index(drop=True)
    dev_feat_path = derived_dir / "dev_sample_15pct_features.parquet"
    dev_meta_path = derived_dir / "dev_sample_15pct_metadata.parquet"
    dev_feat.to_parquet(dev_feat_path, index=False, compression="snappy")
    dev_meta.to_parquet(dev_meta_path, index=False, compression="snappy")

    # Compute SHA-256 checksums and file sizes for provenance & Colab Drive verification
    derived_files_info = {}
    for label_key, p in [
        ("full_features.parquet", full_feat_path),
        ("full_metadata.parquet", full_meta_path),
        ("dev_sample_15pct_features.parquet", dev_feat_path),
        ("dev_sample_15pct_metadata.parquet", dev_meta_path),
    ]:
        rows_cnt = len(full_meta) if label_key.startswith("full_") else len(dev_meta)
        derived_files_info[label_key] = {
            "path": str(p),
            "size_bytes": int(p.stat().st_size),
            "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
            "rows": int(rows_cnt),
            "sha256": _sha256_file(p),
        }

    manifest: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _get_git_commit(),
        "script": "python -m src.nids.preprocess",
        "dataset_config": str(dataset_config_path),
        "feature_columns_count": len(feature_cols),
        "feature_columns": feature_cols,
        "cleaning_accounting": {
            "total_raw_rows": total_raw_rows,
            "attempted_rows_relabelled_to_benign": raw_attempted_relabelled,
            "dropped_nan_inf_rows": dropped_nan_inf,
            "dropped_exact_duplicate_rows_no_id": dropped_exact_dups,
            "dropped_binary_label_conflict_rows": dropped_binary_conflicts,
            "binary_conflict_unique_vectors": len(binary_conflict_hashes),
            "final_cleaned_rows": int(len(full_meta)),
            "accounting_check_passed": (
                total_raw_rows - dropped_nan_inf - dropped_exact_dups - dropped_binary_conflicts == len(full_meta)
            ),
        },
        "full_split_counts": {k: int(v) for k, v in full_meta["split"].value_counts().to_dict().items()},
        "full_binary_counts": {str(k): int(v) for k, v in full_meta["y_binary"].value_counts().to_dict().items()},
        "full_oof_block_counts": {str(k): int(v) for k, v in full_meta.loc[full_meta["split"] == "train", "oof_block"].value_counts().sort_index().to_dict().items()},
        "dev_sample": {
            "seed": dev_seed,
            "target_fraction": dev_frac,
            "tiny_classes_retained_full": True,
            "total_rows": int(len(dev_meta)),
            "split_counts": {k: int(v) for k, v in dev_meta["split"].value_counts().to_dict().items()},
            "binary_counts": {str(k): int(v) for k, v in dev_meta["y_binary"].value_counts().to_dict().items()},
        },
        "derived_files": derived_files_info,
    }

    (out_manifest_dir / "prep_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    pd.DataFrame(stratum_logs).to_csv(out_manifest_dir / "split_summary.csv", index=False)

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 cleaning, chronological splits, and Parquet export.")
    parser.add_argument("--config", default="configs/dataset.yaml", help="Path to dataset.yaml")
    parser.add_argument("--manifest-dir", default="artifacts/phase2_prep", help="Output directory for prep manifest")
    parser.add_argument("--chunksize", type=int, default=100_000, help="CSV read chunk size")
    args = parser.parse_args()

    manifest = run_preprocess(
        dataset_config_path=args.config,
        manifest_dir=args.manifest_dir,
        chunksize=args.chunksize,
    )
    acc = manifest["cleaning_accounting"]
    print(
        f"Preprocess complete (commit={manifest['git_commit']}): "
        f"{acc['total_raw_rows']:,} raw -> {acc['final_cleaned_rows']:,} cleaned "
        f"(dropped {acc['dropped_nan_inf_rows']} nan/inf, {acc['dropped_exact_duplicate_rows_no_id']} exact dups, "
        f"{acc['dropped_binary_label_conflict_rows']} binary conflicts)."
    )
    print(f"Full splits: {manifest['full_split_counts']}")
    print(f"Dev 15% sample (seed={manifest['dev_sample']['seed']}): {manifest['dev_sample']['total_rows']:,} rows | {manifest['dev_sample']['split_counts']}")
    for name, info in manifest["derived_files"].items():
        print(f"  {name}: {info['size_mb']} MB | {info['rows']:,} rows | SHA256={info['sha256'][:16]}...")


if __name__ == "__main__":
    main()

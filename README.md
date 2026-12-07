# Leak-Free Mixed-Algorithm Network Intrusion Detection System (NIDS)

A reproducible, defensive, offline ML-security benchmark evaluating supervised tree models, benign-only unsupervised anomaly detectors, and leak-free out-of-fold (OOF) stacking on the corrected **CIC-IDS2017 Improved** dataset (KU Leuven DistriNet, IEEE CNS 2022).

> **Core Principle**: Honest, reproducible benchmark numbers under a strict leak-free evaluation protocol—including negative results, operational daily alert budgets, per-class Wilson 95% confidence intervals, and open-world unseen-family stress tests. No synthetic, augmented, simulated, or PCAP-regenerated data is used anywhere.

---

## 1. Dataset Provenance & Phase 1 Audit Summary

- **Dataset**: `CIC-IDS2017 Improved` (corrected release by KU Leuven DistriNet accompanying Liu et al., IEEE CNS 2022; see [DATA_SOURCES.md](DATA_SOURCES.md) for raw SHA-256 checksums and exact per-day class counts).
- **Raw files (read-only, git-ignored)**: 5 daily CSVs (`monday.csv`–`friday.csv`), `2,099,976` rows, `91` columns (`7` metadata/identifiers, `2` label/attempted columns, `82` numeric flow features).
- **Verified Phase 1 audit findings** (`commit efc241b`, [audit_summary.json](artifacts/phase1_audit/audit_summary.json)):
  - **Unsorted raw CSVs**: `937,776` backward timestamp steps across the 5 daily files → explicit chronological sorting by `(Timestamp, day, id)` is mandatory before splitting.
  - **Data quality**: `0` NaNs, `0` constant features, `5` `+Inf` rows (`0.00024%`, all `BENIGN`).
  - **Duplicates & label conflicts**: `0` exact full-row duplicates (excluding `id`); `384,764` (`18.32%`) feature-only duplicates (mostly identical short scan/DDoS flows); `2,678` binary `BENIGN`-vs-`ATTACK` label-conflicting rows (`14` feature vectors) under `relabel_as_benign`.
  - **Operational daily flow rate**: Mean `419,995.2` total flows/day and **`316,513.2` benign flows/day**, anchoring our operating points:
    - `FPR = 1e-3` (0.1%) ≈ **`316.5` false alerts/day**
    - `FPR = 1e-2` (1.0%) ≈ **`3,165.1` false alerts/day**
- **Phase 2 cleaned dataset** (`commit c0256dd`, [prep_manifest.json](artifacts/phase2_prep/prep_manifest.json)):
  - `2,099,976` raw → `11,979` `Attempted` flows relabelled to `BENIGN` (per Liu et al., IEEE CNS 2022) → dropped `5` `+Inf` + `2,678` binary label conflicts → **`2,097,293` cleaned rows** (`1,594,525` `BENIGN`, `502,768` confirmed `ATTACK`).
  - Strict chronological **60% train / 20% val / 20% test** per `(day, label_clean)` stratum (`strict_ts_order_verified = True` across all 20 strata) + 5 chronological `oof_block` groups inside `train` for `GroupKFold` OOF stacking.
  - 5 tiny classes (`< 100` confirmed flows: `Heartbleed` n=11, `SQL Injection` n=13, `XSS` n=18, `Infiltration` n=36, `Web Attack - Brute Force` n=73) isolated in `open_world_only` (`151` rows) for Phase 5.
  - Seeded (`seed=42`) **15% real-row dev sample**: `314,719` rows (`188,740` train / `62,914` val / `62,914` test / `151` `open_world_only`).

---

## 2. Non-Negotiable Protocol (`P1–P9`)

Full governance rules live in [EXPERIMENTS.md](EXPERIMENTS.md) and [configs/experiments.yaml](configs/experiments.yaml):
- **P1**: `id`, `Flow ID`, `Src IP`, `Src Port`, `Dst IP`, `Dst Port`, `Timestamp`, `Label`, and `Attempted Category` are strictly excluded from model features `X` (82 float32 flow features only), enforced programmatically by `assert_feature_hygiene` and verified by unit tests.
- **P2**: Chronological splits without random shuffling; all scalers/models fit on `train` only; test touched once per finalized `(model, seed)`.
- **P3**: Hyperparameters and operating thresholds (`FPR = 1e-3`, `1e-2`) selected strictly on validation benign rows.
- **P4**: OOF meta-features generated strictly via `GroupKFold` over chronological `oof_block`s (avoiding `TimeSeriesSplit` + `cross_val_predict`); unsupervised detectors (`IsolationForest`, `PCA` reconstruction error) fit strictly on **benign-only** training rows.
- **P5**: Leave-One-Family-Out (LOFO) through the entire pipeline (`Portscan` + `Infiltration - Portscan` unified as `Portscan_All`), reporting unseen-family recall with exact Wilson 95% CIs.
- **P6**: PR-AUC, ROC-AUC, bounded ROC-AUC (`max_fpr=0.01`), MCC, per-class recall/specificity + Wilson CIs, daily alert volume, unseen-in-train feature diagnostics, multi-seed `mean ± std`, and paired Wilcoxon signed-rank tests.
- **P8 (Cross-Dataset)**: **`NOT RUN`** (no second dataset supplied).
- **Perturbation / Robustness**: **`NOT APPROVED`** (modifies rows; not run).

---

## 3. Logged Benchmark Results (Dev Sample & Full 2.1M-Row Dataset, Verbatim)

> **Scope Note**: Sections 3.1–3.3 report local runs on the verified **15% real-row dev sample (`dev_15pct`, `314,719` rows)**. Sections 3.4–3.6 report **full-dataset (`2,097,293` rows)** runs including `xgboost` and `lightgbm` (Phase 3 × 5 seeds on Google Colab; Phase 4 × 5 seeds and Phase 5 × 3 seeds `[42, 137, 256]` locally on Windows / RTX A1000). All numbers are reported verbatim from logged CSV artifacts without spin.

### 3.1 Phase 3 — Known-Attack Baselines (Protocol P7)
*Run: `dev_15pct`, commit `f9fee5f`, 5 fixed seeds `[42, 137, 256, 512, 1024]`, source: [baselines_summary.csv](artifacts/phase3_baselines_dev/baselines_summary.csv)*

| Model | PR-AUC (test) | Bounded AUC≤1e-2 | TPR @ 1e-3 | FPR @ 1e-3 | Prec @ 1e-3 | MCC @ 1e-3 | FP Alerts/day @ 1e-3 | TPR @ 1e-2 | FPR @ 1e-2 | MCC @ 1e-2 | Unseen-in-Train PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `threshold_rule` (`RST Flag Count`) | 0.6853 ± 0.0000 | 0.0151 ± 0.0000 | 0.0003 ± 0.0000 | 0.00219 ± 0.00000 | 0.0367 ± 0.0000 | -0.0198 ± 0.0000 | 694.7 ± 0.0 | 0.0763 ± 0.0000 | 0.01085 ± 0.00000 | 0.1739 ± 0.0000 | 0.6171 ± 0.0000 |
| `logistic_regression` (`C=10.0`, log-odds) | 0.9904 ± 0.0000 | 0.8564 ± 0.0000 | 0.0160 ± 0.0000 | 0.00010 ± 0.00000 | 0.9797 ± 0.0000 | 0.1086 ± 0.0000 | 33.1 ± 0.0 | 0.9861 ± 0.0000 | 0.00642 ± 0.00000 | 0.9775 ± 0.0000 | 0.9875 ± 0.0000 |
| `decision_tree` (`depth=None, min_leaf=50`) | 0.9982 ± 0.0002 | 0.9891 ± 0.0024 | 0.9807 ± 0.0001 | 0.00022 ± 0.00005 | 0.9993 ± 0.0001 | 0.9868 ± 0.0001 | 68.8 ± 14.5 | 0.9976 ± 0.0001 | 0.00487 ± 0.00028 | 0.9883 ± 0.0005 | 0.9965 ± 0.0003 |
| `random_forest` (`150 trees, min_leaf=5`) | 0.9999 ± 0.0001 | 0.9984 ± 0.0001 | 0.9935 ± 0.0005 | 0.00021 ± 0.00009 | 0.9993 ± 0.0003 | 0.9953 ± 0.0004 | 67.5 ± 27.4 | 0.9996 ± 0.0000 | 0.00715 ± 0.00021 | 0.9850 ± 0.0004 | 0.9997 ± 0.0001 |
| `xgboost` | *PENDING COLAB* | — | — | — | — | — | — | — | — | — | — |
| `lightgbm` | *PENDING COLAB* | — | — | — | — | — | — | — | — | — | — |

#### Per-Class Recall / Specificity at `FPR = 1e-3` (5-Seed Mean)
*Source: [baselines_per_class_summary.csv](artifacts/phase3_baselines_dev/baselines_per_class_summary.csv)*

| Class | Test Support | `threshold_rule` | `logistic_regression` | `decision_tree` | `random_forest` |
|---|---:|---:|---:|---:|---:|
| `BENIGN` (Specificity) | 47,836 | 0.9978 | 0.9999 | 0.9998 | 0.9998 |
| `Botnet` | 22 | 0.0000 | 0.0000 | 0.0000 | 1.0000 |
| `DDoS` | 2,854 | 0.0000 | 0.0519 | 0.9888 | 0.9986 |
| `DoS GoldenEye` | 227 | 0.0000 | 0.0617 | 0.7991 | 0.9982 |
| `DoS Hulk` | 4,754 | 0.0008 | 0.0076 | 0.9952 | 1.0000 |
| `DoS Slowhttptest` | 52 | 0.0000 | 0.0000 | 0.1346 | 0.5192 |
| `DoS Slowloris` | 116 | 0.0000 | 0.0000 | 0.5690 | 0.6483 |
| `FTP-Patator` | 119 | 0.0000 | 0.0000 | 0.9496 | 0.9882 |
| `Infiltration - Portscan` | 2,152 | 0.0000 | 0.0074 | 0.9847 | 0.9958 |
| `Portscan` | 4,693 | 0.0000 | 0.0058 | 0.9945 | 0.9978 |
| `SSH-Patator` | 89 | 0.0000 | 0.0000 | 0.8989 | 0.9213 |

---

### 3.2 Phase 4 — Leak-Free OOF Stacking & Ablation Ladder (Protocols P4 & P9)
*Run: `dev_15pct`, commit `904a20b`, 5 fixed seeds `[42, 137, 256, 512, 1024]`, source: [ablation_summary.csv](artifacts/phase4_stacking_dev/ablation_summary.csv) & [ablation_deltas_vs_rung1.csv](artifacts/phase4_stacking_dev/ablation_deltas_vs_rung1.csv)*

| System | PR-AUC (test) | Bounded AUC≤1e-2 | TPR @ 1e-3 | FPR @ 1e-3 | MCC @ 1e-3 | FP Alerts/day @ 1e-3 | TPR @ 1e-2 | Δ TPR@1e-3 vs. Rung 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `unsup_isolation_forest` | 0.6320 ± 0.0279 | 0.0029 ± 0.0017 | 0.0000 ± 0.0000 | 0.00107 ± 0.00009 | -0.0160 ± 0.0007 | 340.1 ± 27.5 | 0.0147 ± 0.0171 | -0.9938 ± 0.0006 |
| `unsup_pca_recon` | 0.8099 ± 0.0002 | 0.0744 ± 0.0002 | 0.0017 ± 0.0000 | 0.00073 ± 0.00001 | 0.0137 ± 0.0002 | 230.3 ± 3.0 | 0.1659 ± 0.0015 | -0.9921 ± 0.0006 |
| `rung1_single_best_tree` (`RF`) | 0.9999 ± 0.0001 | 0.9984 ± 0.0001 | 0.9938 ± 0.0006 | 0.00023 ± 0.00010 | 0.9955 ± 0.0005 | 71.5 ± 31.5 | 0.9995 ± 0.0000 | *(baseline)* |
| `rung2_tree_plus_unsup_scores` | 0.9998 ± 0.0000 | 0.9983 ± 0.0001 | 0.9939 ± 0.0006 | 0.00024 ± 0.00007 | 0.9955 ± 0.0004 | 75.4 ± 22.7 | 0.9995 ± 0.0001 | +0.00004 ± 0.00008 |
| `rung3_varA_unsup_to_sup_meta` | 0.9999 ± 0.0001 | 0.9981 ± 0.0001 | 0.9921 ± 0.0007 | 0.00010 ± 0.00008 | 0.9946 ± 0.0003 | 33.1 ± 26.9 | 0.9996 ± 0.0000 | -0.00172 ± 0.00098 |
| `rung3_varB1_oof_no_passthrough` | 0.9997 ± 0.0001 | 0.9982 ± 0.0002 | 0.9941 ± 0.0005 | 0.00031 ± 0.00006 | 0.9955 ± 0.0004 | 96.6 ± 19.1 | 0.9994 ± 0.0001 | +0.00027 ± 0.00022 |
| `rung3_varB2_oof_with_passthrough` | 0.9998 ± 0.0000 | 0.9988 ± 0.0002 | 0.9964 ± 0.0007 | 0.00026 ± 0.00002 | 0.9971 ± 0.0004 | 80.7 ± 7.2 | 0.9995 ± 0.0002 | +0.00253 ± 0.00073 |

---

### 3.3 Phase 5 — Open-World Leave-One-Family-Out (Protocol P5)
*Run: `dev_15pct`, commit `a1bc8b8`, `seed=42`, source: [lofo_aggregate_by_system.csv](artifacts/phase5_open_world_dev/lofo_aggregate_by_system.csv), [lofo_per_family_summary.csv](artifacts/phase5_open_world_dev/lofo_per_family_summary.csv), & [lofo_wilcoxon_vs_rung1.csv](artifacts/phase5_open_world_dev/lofo_wilcoxon_vs_rung1.csv)*

| Scope | System | Mean Rec@1e-3 | Median Rec@1e-3 | Zero-Rec (@1e-3) | Mean Rec@1e-2 | Zero-Rec (@1e-2) | Mean Unseen PR-AUC | Wilcoxon p vs. Rung 1 (`Rec@1e-3` / `Rec@1e-2`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **9 Major LOFO** | `unsup_isolation_forest` | 0.0000 | 0.0000 | 9 / 9 | 0.1046 | 7 / 9 | 0.1413 | n/a (<6 diffs) / `p=0.0156` (worse) |
| **9 Major LOFO** | `unsup_pca_recon` | 0.0004 | 0.0000 | 8 / 9 | 0.1419 | 3 / 9 | 0.2317 | n/a (<6 diffs) / `p=0.0156` (worse) |
| **9 Major LOFO** | `rung1_single_best_tree` (`RF`) | 0.2087 | 0.0449 | 4 / 9 | 0.7395 | 2 / 9 | 0.5102 | *(baseline)* |
| **9 Major LOFO** | `rung2_tree_plus_unsup_scores` | 0.2093 | 0.0025 | 4 / 9 | 0.6606 | 2 / 9 | 0.4711 | n/a / n/a (all-14 `@1e-2 p=0.0277` worse) |
| **9 Major LOFO** | `rung3_varA_unsup_to_sup_meta` | 0.2147 | 0.1180 | 4 / 9 | 0.7456 | 2 / 9 | 0.5143 | n/a / n/a |
| **9 Major LOFO** | `rung3_varB1_oof_no_passthrough` | 0.2175 | 0.1264 | 4 / 9 | 0.7390 | 2 / 9 | 0.4971 | n/a / n/a |
| **9 Major LOFO** | `rung3_varB2_oof_with_passthrough` | 0.3108 | 0.0466 | 3 / 9 | 0.6855 | 2 / 9 | 0.4956 | `p=0.0313` (higher @1e-3) / n/a (lower @1e-2) |
| **5 Tiny Unseen** | `unsup_isolation_forest` | **0.2667** | 0.0000 | 3 / 5 | 0.3167 | 2 / 5 | 0.1854 | Caught `Heartbleed` 11/11 (`[0.741, 1.000]`), `Infiltration` 12/36 (`[0.202, 0.497]`) @1e-3 |
| **5 Tiny Unseen** | `unsup_pca_recon` | 0.0611 | 0.0000 | 4 / 5 | 0.6667 | 1 / 5 | 0.0971 | Caught `Infiltration` 11/36 @1e-3; `Brute Force` 0.973, `XSS` 0.944 @1e-2 |
| **5 Tiny Unseen** | `rung1_single_best_tree` (`RF`) | 0.0000 | 0.0000 | 5 / 5 | **0.8640** | 0 / 5 | 0.0553 | 0/5 detected @1e-3; 5/5 detected @1e-2 |
| **5 Tiny Unseen** | `rung3_varB2_oof_with_passthrough` | 0.0154 | 0.0000 | 4 / 5 | 0.4113 | 1 / 5 | 0.0440 | Degraded `Web Brute Force` (`0.795 → 0.014`) & `XSS` (`0.944 → 0.000`) @1e-2 |

- **Protocol P8 (Cross-Dataset)**: `NOT RUN` (no second dataset supplied).
- **Perturbation / Robustness**: `NOT APPROVED` (not run).

### 3.4 Phase 3 — Full Dataset Known-Attack Baselines (`2,097,293` rows, All 6 Models × 5 Seeds)
*Run: `full`, commit `470abc6`, 5 fixed seeds `[42, 137, 256, 512, 1024]`, run on Google Colab (`1,258,285` train / `419,429` val / `419,428` test) with `--rf-n-estimators 150`, source: [baselines_summary.csv](artifacts/phase3_baselines_full/baselines_summary.csv) & [baselines_per_class_summary.csv](artifacts/phase3_baselines_full/baselines_per_class_summary.csv)*

| Model | PR-AUC (test) | Bounded AUC≤1e-2 | TPR @ 1e-3 | FPR @ 1e-3 | Prec @ 1e-3 | MCC @ 1e-3 | FP Alerts/day @ 1e-3 | TPR @ 1e-2 | FPR @ 1e-2 | MCC @ 1e-2 | Unseen-in-Train PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `threshold_rule` (`RST Flag Count`) | 0.6835 ± 0.0000 | 0.0146 ± 0.0000 | 0.0002 ± 0.0000 | 0.00194 ± 0.00000 | 0.0252 ± 0.0000 | -0.0196 ± 0.0000 | 615.3 ± 0.0 | 0.0766 ± 0.0000 | 0.01100 ± 0.00000 | 0.1735 ± 0.0000 | 0.6098 ± 0.0000 |
| `logistic_regression` (`C=10.0`, log-odds) | 0.9945 ± 0.0000 | 0.9295 ± 0.0000 | 0.0335 ± 0.0000 | 0.00007 ± 0.00000 | 0.9938 ± 0.0000 | 0.1593 ± 0.0000 | 20.8 ± 0.0 | 0.9903 ± 0.0000 | 0.00707 ± 0.00000 | 0.9790 ± 0.0000 | 0.9936 ± 0.0000 |
| `decision_tree` (`depth=None, min_leaf=50`) | 0.9956 ± 0.0001 | 0.9928 ± 0.0001 | 0.9929 ± 0.0003 | 0.00047 ± 0.00004 | 0.9985 ± 0.0001 | 0.9943 ± 0.0001 | 149.3 ± 12.1 | 0.9943 ± 0.0001 | 0.00468 ± 0.00037 | 0.9866 ± 0.0007 | 0.9914 ± 0.0001 |
| `random_forest` (`150 trees, depth=20, min_leaf=5`) | 1.0000 ± 0.0000 | 0.9990 ± 0.0001 | 0.9958 ± 0.0009 | 0.00021 ± 0.00002 | 0.9993 ± 0.0001 | 0.9968 ± 0.0005 | 66.1 ± 5.1 | 0.9998 ± 0.0000 | 0.00750 ± 0.00043 | 0.9844 ± 0.0009 | 0.9999 ± 0.0000 |
| `xgboost` (`depth=10, lr=0.05, min_child_wt=5`) | 1.0000 ± 0.0000 | 0.9995 ± 0.0001 | 0.9981 ± 0.0006 | 0.00021 ± 0.00001 | 0.9993 ± 0.0000 | 0.9983 ± 0.0004 | 66.1 ± 3.7 | 0.9999 ± 0.0000 | 0.00670 ± 0.00011 | 0.9861 ± 0.0002 | 0.9999 ± 0.0000 |
| `lightgbm` (`leaves=127, lr=0.1, min_child=100`) | 1.0000 ± 0.0000 | 0.9997 ± 0.0001 | 0.9987 ± 0.0006 | 0.00007 ± 0.00004 | 0.9998 ± 0.0001 | 0.9990 ± 0.0004 | 22.0 ± 14.0 | 0.9999 ± 0.0000 | 0.00668 ± 0.00055 | 0.9862 ± 0.0011 | 1.0000 ± 0.0000 |

#### Per-Class Recall / Specificity at `FPR = 1e-3` (Full Dataset, 5-Seed Mean)
*Source: [baselines_per_class_summary.csv](artifacts/phase3_baselines_full/baselines_per_class_summary.csv)*

| Class | Test Support | `threshold_rule` | `logistic_regression` | `decision_tree` | `random_forest` | `xgboost` | `lightgbm` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `BENIGN` (Specificity) | 318,905 | 0.9981 | 0.9999 | 0.9995 | 0.9998 | 0.9998 | 0.9999 |
| `Botnet` | 147 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `DDoS` | 19,029 | 0.0000 | 0.1223 | 0.9992 | 0.9995 | 0.9995 | 0.9996 |
| `DoS GoldenEye` | 1,513 | 0.0000 | 0.0872 | 0.9884 | 1.0000 | 1.0000 | 1.0000 |
| `DoS Hulk` | 31,694 | 0.0005 | 0.0201 | 0.9994 | 1.0000 | 1.0000 | 1.0000 |
| `DoS Slowhttptest` | 348 | 0.0000 | 0.0000 | 0.4161 | 0.5753 | 0.7546 | 0.9011 |
| `DoS Slowloris` | 772 | 0.0000 | 0.0000 | 0.6142 | 0.7956 | 0.9943 | 0.9972 |
| `FTP-Patator` | 794 | 0.0000 | 0.0000 | 0.9849 | 1.0000 | 1.0000 | 0.9965 |
| `Infiltration - Portscan` | 14,349 | 0.0000 | 0.0072 | 0.9966 | 0.9998 | 1.0000 | 1.0000 |
| `Portscan` | 31,285 | 0.0000 | 0.0052 | 0.9977 | 0.9979 | 0.9979 | 0.9981 |
| `SSH-Patator` | 592 | 0.0000 | 0.0000 | 0.9443 | 0.9443 | 0.9493 | 0.9530 |

---

### 3.5 Phase 4 — Full Dataset (`2,097,293` rows, XGBoost + LightGBM in the pool)
*Run: `full`, 5 fixed seeds `[42, 137, 256, 512, 1024]`, run locally on Windows / Python 3.13 (RTX A1000 machine) with `--rf-n-estimators 100 --gbdt-n-estimators 300 --if-n-estimators 100`, source: [ablation_summary.csv](artifacts/phase4_stacking_full/ablation_summary.csv) & [ablation_deltas_vs_rung1.csv](artifacts/phase4_stacking_full/ablation_deltas_vs_rung1.csv)*

| System | PR-AUC (test) | Bounded AUC≤1e-2 | TPR @ 1e-3 | FPR @ 1e-3 | MCC @ 1e-3 | FP Alerts/day @ 1e-3 | TPR @ 1e-2 | Δ TPR@1e-3 vs. Rung 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `unsup_isolation_forest` | 0.6338 ± 0.0172 | 0.0047 ± 0.0048 | 0.0000 ± 0.0000 | 0.00088 ± 0.00005 | -0.0140 ± 0.0006 | 277.5 ± 14.4 | 0.0155 ± 0.0182 | -0.99900 ± 0.00030 |
| `unsup_pca_recon` | 0.8184 ± 0.0002 | 0.0870 ± 0.0001 | 0.0016 ± 0.0000 | 0.00074 ± 0.00000 | 0.0115 ± 0.0000 | 233.8 ± 1.1 | 0.1950 ± 0.0004 | -0.99746 ± 0.00028 |
| `rung1_single_best_tree` | 1.0000 ± 0.0000 | 0.9998 ± 0.0000 | 0.9990 ± 0.0003 | 0.00008 ± 0.00004 | 0.9992 ± 0.0001 | 24.4 ± 13.4 | 0.9999 ± 0.0000 | *(baseline)* |
| `rung2_tree_plus_unsup_scores` | 0.9995 ± 0.0000 | 0.9984 ± 0.0001 | 0.9978 ± 0.0002 | 0.00074 ± 0.00006 | 0.9970 ± 0.0002 | 232.6 ± 19.6 | 0.9989 ± 0.0001 | -0.00120 ± 0.00025 |
| `rung3_varA_unsup_to_sup_meta` | 1.0000 ± 0.0000 | 0.9997 ± 0.0000 | 0.9993 ± 0.0000 | 0.00020 ± 0.00013 | 0.9991 ± 0.0003 | 61.7 ± 41.5 | 0.9999 ± 0.0000 | +0.00027 ± 0.00029 |
| `rung3_varB1_oof_no_passthrough` | 0.9998 ± 0.0000 | 0.9988 ± 0.0003 | 0.9974 ± 0.0001 | 0.00028 ± 0.00003 | 0.9977 ± 0.0001 | 87.3 ± 9.0 | 0.9992 ± 0.0002 | -0.00163 ± 0.00031 |
| `rung3_varB2_oof_with_passthrough` | 1.0000 ± 0.0000 | 0.9997 ± 0.0001 | 0.9992 ± 0.0008 | 0.00035 ± 0.00026 | 0.9988 ± 0.0006 | 109.8 ± 83.6 | 0.9999 ± 0.0000 | +0.00019 ± 0.00101 |

On known attacks no stacking variant beats the single best tree outside seed noise: Rung 2 and Variant B1 are consistently worse, Variant A and B2 are within one standard deviation.

### 3.6 Phase 5 — Full Dataset Open-World LOFO (3 Fixed Seeds: `[42, 137, 256]`)
*Run: `full`, 3 fixed seeds `[42, 137, 256]` (run locally on Windows / Python 3.13, RTX A1000), `--rf-n-estimators 120 --gbdt-n-estimators 300 --if-n-estimators 120`, source: [lofo_aggregate_by_system.csv](artifacts/phase5_open_world_full/lofo_aggregate_by_system.csv), [lofo_per_family_summary.csv](artifacts/phase5_open_world_full/lofo_per_family_summary.csv) & [lofo_wilcoxon_vs_rung1.csv](artifacts/phase5_open_world_full/lofo_wilcoxon_vs_rung1.csv)*

| Scope | System | n | Mean Rec@1e-3 | Median Rec@1e-3 | Zero-Rec (@1e-3) | Mean Rec@1e-2 | Zero-Rec (@1e-2) | Mean Unseen PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| major_lofo_9 | `unsup_isolation_forest` | 9 | 0.0030 | 0.0000 | 8 / 9 | 0.1157 | 1 / 9 | 0.1635 |
| major_lofo_9 | `unsup_pca_recon` | 9 | 0.0004 | 0.0000 | 8 / 9 | 0.1677 | 2 / 9 | 0.2358 |
| major_lofo_9 | `rung1_single_best_tree` | 9 | 0.4259 | 0.3913 | 2 / 9 | 0.7953 | 0 / 9 | 0.6552 |
| major_lofo_9 | `rung2_tree_plus_unsup_scores` | 9 | 0.2803 | 0.0421 | 2 / 9 | 0.3683 | 1 / 9 | 0.3623 |
| major_lofo_9 | `rung3_varA_unsup_to_sup_meta` | 9 | 0.5928 | 0.8389 | 2 / 9 | 0.8365 | 0 / 9 | 0.7226 |
| major_lofo_9 | `rung3_varB1_oof_no_passthrough` | 9 | 0.3200 | 0.1397 | 2 / 9 | 0.5382 | 1 / 9 | 0.4713 |
| major_lofo_9 | `rung3_varB2_oof_with_passthrough` | 9 | 0.6235 | 0.8031 | 1 / 9 | 0.7790 | 0 / 9 | 0.6865 |
| tiny_open_world_5 | `unsup_isolation_forest` | 5 | 0.2667 | 0.0000 | 3 / 5 | 0.5373 | 1 / 5 | 0.0502 |
| tiny_open_world_5 | `unsup_pca_recon` | 5 | 0.0611 | 0.0000 | 4 / 5 | 0.6667 | 1 / 5 | 0.0598 |
| tiny_open_world_5 | `rung1_single_best_tree` | 5 | 0.0051 | 0.0000 | 4 / 5 | 0.4606 | 2 / 5 | 0.0110 |
| tiny_open_world_5 | `rung2_tree_plus_unsup_scores` | 5 | 0.2273 | 0.0000 | 3 / 5 | 0.4889 | 2 / 5 | 0.0356 |
| tiny_open_world_5 | `rung3_varA_unsup_to_sup_meta` | 5 | 0.0205 | 0.0000 | 4 / 5 | 0.5102 | 1 / 5 | 0.0068 |
| tiny_open_world_5 | `rung3_varB1_oof_no_passthrough` | 5 | 0.0140 | 0.0000 | 3 / 5 | 0.2567 | 2 / 5 | 0.0029 |
| tiny_open_world_5 | `rung3_varB2_oof_with_passthrough` | 5 | 0.1934 | 0.2121 | 2 / 5 | 0.6645 | 0 / 5 | 0.0262 |
| all_unseen_14 | `unsup_isolation_forest` | 14 | 0.0972 | 0.0000 | 11 / 14 | 0.2663 | 2 / 14 | 0.1230 |
| all_unseen_14 | `unsup_pca_recon` | 14 | 0.0221 | 0.0000 | 12 / 14 | 0.3459 | 3 / 14 | 0.1730 |
| all_unseen_14 | `rung1_single_best_tree` | 14 | 0.2756 | 0.0359 | 6 / 14 | 0.6758 | 2 / 14 | 0.4251 |
| all_unseen_14 | `rung2_tree_plus_unsup_scores` | 14 | 0.2613 | 0.0290 | 5 / 14 | 0.4114 | 3 / 14 | 0.2456 |
| all_unseen_14 | `rung3_varA_unsup_to_sup_meta` | 14 | 0.3884 | 0.1614 | 6 / 14 | 0.7200 | 1 / 14 | 0.4670 |
| all_unseen_14 | `rung3_varB1_oof_no_passthrough` | 14 | 0.2107 | 0.0340 | 5 / 14 | 0.4377 | 3 / 14 | 0.3040 |
| all_unseen_14 | `rung3_varB2_oof_with_passthrough` | 14 | 0.4699 | 0.3775 | 3 / 14 | 0.7381 | 0 / 14 | 0.4507 |

#### Per-Family Recall (3-Seed Mean ± Std, Rung 1 vs. Variant B2 vs. PCA)

| Held-out family | Support | Rung 1 Rec@1e-3 | VarB2 Rec@1e-3 | Rung 1 Rec@1e-2 | VarB2 Rec@1e-2 | PCA Rec@1e-2 |
|---|---:|---:|---:|---:|---:|---:|
| `Botnet` | 147 | 0.000 ± 0.000 | 0.175 ± 0.302 | 0.912 ± 0.047 | 0.499 ± 0.478 | 0.061 |
| `DDoS` | 19029 | 0.999 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.556 |
| `DoS GoldenEye` | 1513 | 0.391 ± 0.141 | 0.843 ± 0.030 | 0.980 ± 0.000 | 0.985 ± 0.004 | 0.417 |
| `DoS Hulk` | 31694 | 0.846 ± 0.183 | 0.996 ± 0.007 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.216 |
| `DoS Slowhttptest` | 348 | 0.522 ± 0.101 | 0.898 ± 0.166 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.092 |
| `DoS Slowloris` | 772 | 0.772 ± 0.034 | 0.803 ± 0.211 | 1.000 ± 0.000 | 1.000 ± 0.001 | 0.136 |
| `FTP-Patator` | 794 | 0.046 ± 0.076 | 0.627 ± 0.421 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 |
| `Portscan_All` | 45634 | 0.257 ± 0.005 | 0.270 ± 0.014 | 0.266 ± 0.000 | 0.519 ± 0.318 | 0.030 |
| `SSH-Patator` | 592 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.001 ± 0.002 | 0.008 ± 0.010 | 0.000 |
| `Heartbleed` | 11 | 0.000 ± 0.000 | 0.212 ± 0.292 | 0.909 ± 0.157 | 1.000 ± 0.000 | 1.000 |
| `Infiltration` | 36 | 0.000 ± 0.000 | 0.370 ± 0.285 | 0.676 ± 0.042 | 0.880 ± 0.064 | 0.417 |
| `Web Attack - Brute Force` | 73 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.018 ± 0.016 | 0.973 |
| `Web Attack - SQL Injection` | 13 | 0.026 ± 0.044 | 0.385 ± 0.133 | 0.718 ± 0.044 | 0.795 ± 0.044 | 0.000 |
| `Web Attack - XSS` | 18 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.630 ± 0.545 | 0.944 |

- **9 major LOFO families:** Variant B2 vs. Rung 1 on `Rec@1e-3` mean diff `+0.1976`, `W=0.0`, `p=0.0078` (`8` wins, `1` tie, `0` losses); on `Unseen PR-AUC` mean diff `+0.0314`, `p=0.0078` (Variant A `Unseen PR-AUC` `+0.0674`, `p=0.0195`).
- **All 14 unseen families:** Variant B2 vs. Rung 1 on `Rec@1e-3` mean diff `+0.1943`, `W=0.0`, `p=0.0033` (`11` wins, `3` ties, `0` losses); on `Rec@1e-2` mean diff `+0.0623`, `p=0.0745` (`0/14` zero-recall); on `Unseen PR-AUC` mean diff `+0.0256`, `p=0.0023`.
- Unsupervised detectors alone remain weak on major families (PCA mean `Rec@1e-3` `0.0004`, Isolation Forest `0.0030`), though Isolation Forest catches `Heartbleed` `1.000 ± 0.000` at `1e-3` and PCA catches `Web Attack - Brute Force` `0.973` and `XSS` `0.944` at `1e-2`.

---

## 4. Honest Limitations & Negative Results

1. **Scope**: Sections 3.1–3.3 are from the 15% dev sample (`314,719` rows). Sections 3.4–3.6 are full-dataset (`2,097,293` rows) runs including `xgboost` and `lightgbm`: Phase 3 (all 6 models) and Phase 4 (all 7 ablation systems) have all 5 fixed seeds; Phase 5 has 3 fixed seeds `[42, 137, 256]` logged (seeds `512` and `1024` optional).
2. **Testbed host-disjointness impossibility**: Phase 1 proved that **12 of 15 attack families** in CIC-IDS2017 share the exact same single attacker IP (`172.16.0.1`) and victim server IP (`192.168.10.50`/`.51`), and those IPs also appear in `BENIGN` traffic. True host-disjoint splitting for attacks is therefore impossible on CIC-IDS2017; identifier hygiene (P1), strict chronological splitting (P2), and LOFO (P5) mitigate—but cannot eliminate—testbed topology bias.
3. **Day/family confounding**: Every attack family occurs on a single day in a 7–115 minute burst, so splitting by calendar day confounds time with attack family.
4. **Known-attack vs. open-world cliff**: A single tree scoring `0.9938` TPR@`1e-3` on known families drops to `0.2087` mean recall across 9 held-out major families (and `0.0000` on 4 of 9 major families + all 5 tiny families).
5. **Stacking does not universally earn its complexity**:
   - On known attacks, Rung 2, Variant A, and Variant B1 gave zero or negative gain over Rung 1.
   - In open-world LOFO, Variant B2 improved recall at `FPR = 1e-3` on closely related unseen DoS variants (`DoS Hulk 0.251 → 0.788`, `DoS Slowhttptest 0.212 → 0.558`), **but** substantially degraded recall at `FPR = 1e-2` on genuinely different unseen families (`Portscan_All 0.858 → 0.329`, `Web Brute Force 0.795 → 0.014`, `XSS 0.944 → 0.000`).
   - Every system scored `0.000` on unseen `Botnet` and `SSH-Patator` at both operating points.
6. **No cross-dataset generalization verified yet**: Protocol P8 remains `NOT RUN` until a second dataset is supplied by the user.

---

## 5. Reproducibility Guide

### A. Local Dev & Tests (Windows / Python 3.13)
```bash
# 1. Verify all 19 real-row leakage, metric, stacking, LOFO, and demo tests
python -m pytest -v

# 2. Re-run phases from scratch (reads CICIDS2017_improved/ strictly read-only)
python -m src.nids.audit
python -m src.nids.preprocess
python -m src.nids.baselines --output-dir artifacts/phase3_baselines_dev --rf-n-estimators 150
python -m src.nids.stacking --output-dir artifacts/phase4_stacking_dev --rf-n-estimators 100 --if-n-estimators 100
python -m src.nids.open_world --output-dir artifacts/phase5_open_world_dev --seeds 42 --rf-n-estimators 80 --if-n-estimators 100
python -m src.nids.export_demo
```

### B. Full-Dataset 5-Seed Runs on Google Colab (Free Tier)
1. Upload **only** the two compact Phase 2 Parquet files (`324.44 MB` total—do NOT upload the 1.15 GB raw CSVs) to Google Drive at `MyDrive/nids_project/data_derived/`:
   - `full_features.parquet` (`238.28 MB`, SHA-256: `34B6291151BA4F83F27C2A40419BCD1AAD21F353F23B7542BDD4ADC33E57E5F2`)
   - `full_metadata.parquet` (`86.16 MB`, SHA-256: `A510B13B16DBFF6F972A0E1D1547CC33885DFEC96949E867087FA0A46B3CC16B`)
2. Push this repo to GitHub (or copy the repo folder without `CICIDS2017_improved/` and `data_derived/` to `MyDrive/nids_project/repo/`).
3. Run the thin Colab notebooks in order (each verifies SHA-256 checksums before training and checkpoints every seed/family to Google Drive):
   - `notebooks/01_phase3_baselines.ipynb` → `MyDrive/nids_project/artifacts/phase3_baselines_full/`
   - `notebooks/02_phase4_stacking.ipynb` → `MyDrive/nids_project/artifacts/phase4_stacking_full/`
   - `notebooks/03_phase5_open_world.ipynb` → `MyDrive/nids_project/artifacts/phase5_open_world_full/`
4. Copy the resulting `phase*_full/` CSV summaries into `artifacts/` locally—`app.py` detects and renders them automatically.

### C. Streamlit Demo (`app.py`) & Community Cloud Limits
Run locally:
```bash
python -m streamlit run app.py
```
**Verified Streamlit Community Cloud Resource Limits** (`VERIFIED`: Official Streamlit Documentation `docs.streamlit.io`, checked `2026-12-03`):
- **RAM**: Shared pool (~690 MB–1 GB baseline up to ~2.7 GB ceiling; exceeding triggers app restart).
- **CPU**: 0.078 to 2 cores.
- **Storage**: Up to 50 GB.
- **Python**: Active security-supported versions (defaults to **Python 3.12**; select Python 3.13 in *Advanced settings* if matching `requirements.txt` pins).
- **Artifact footprint**: `artifacts/demo/demo_bundle.joblib` is **`1.45 MB`** and `artifacts/demo/sample_real_flows.csv` is **`294.7 KB`** (`539` real held-out flows)—designed to run well below Community Cloud's baseline memory floor with zero raw captures uploaded.

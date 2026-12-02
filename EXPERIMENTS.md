# Approved Experiment Plan (`EXPERIMENTS.md`)

> **Governance Rule**: Run **only** the experiments documented in this plan. Compare models **only against each other** under the exact splits and metrics defined below. Do not compare against external papers, repositories, or leaderboards, and report all tables—including negative results—verbatim without spin.

---

## 1. Research Questions & Background Hypotheses

The peer-reviewed findings below motivate our hypotheses and protocol design. They are **background context only, NOT targets to beat**:

1. **Stacking vs. single tree models on known vs. unknown attacks**:
   - Zoppi & Ceccarelli, *J. Netw. Comput. Appl.* 189 (2021) 103106 (`VERIFIED`: peer-reviewed JNCA 2021) studied two-layer supervised–unsupervised stacking for intrusion detection.
   - Zoppi et al., *Computers & Security* 127 (2023) 103107 (`VERIFIED`: peer-reviewed C&S 2023) compared supervised, unsupervised, and meta-learning algorithms for unknown-attack detection.
   - Zoppi, Gazzini, & Ceccarelli, *Future Gener. Comput. Syst.* 160 (2024) 951–965 (`UNVERIFIED`: full-text page/claim details not yet independently inspected; treated strictly as an untested hypothesis) suggests ensembles/stacking may not outperform strong tree classifiers on known attacks, leaving unknown-attack detection as the main plausible value of stacking.
2. **Dataset quality & correction**:
   - Engelen, Rimmer, & Joosen, *IEEE SPW* (2021) (`VERIFIED`) and Liu et al., *IEEE CNS* (2022) (`VERIFIED`) documented major flow-extraction and ground-truth labelling errors in the original CIC-IDS2017 CSVs and introduced corrected CSVs with an explicit `Attempted` category.
   - Lanvin et al., *CRiSIS* (2022) (`UNVERIFIED`: not yet directly inspected).
   - **Action taken**: We use the user-provided corrected `CICIDS2017_improved` release (`DATA_SOURCES.md`).
3. **Evaluation pitfalls & operational alert budgets**:
   - Arp et al., *USENIX Security* (2022) (`VERIFIED`) catalogued 10 ML-security pitfalls (including data snooping, temporal leakage, base-rate fallacy, missing simple baselines, and misleading summary metrics).
   - Axelsson, *ACM TISSEC* 3(3) (2000) 186–205 (`VERIFIED`), Sommer & Paxson, *IEEE S&P* (2010) 305–316 (`VERIFIED`), and Apruzzese, Laskov, & Schneider, *IEEE EuroS&P* (2023) (`VERIFIED`) show that false-positive rate and daily alert volume—not headline accuracy—determine whether an NIDS is usable.

---

## 2. Non-Negotiable Protocol (P1–P9)

### P1 — Feature & Identifier Hygiene
- **Removed from model features `X`** and stored in a separate metadata table (for splitting/auditing only):
  `id`, `Flow ID`, `Src IP`, `Src Port`, `Dst IP`, `Dst Port`, `Timestamp`.
- **Target & label annotations** removed from `X`: `Label`, `Attempted Category`.
- Zero synthetic, augmented, or noise-injected rows anywhere in train, validation, or test.

### P2 — Chronological & Host-Aware Splitting + Preprocessing Isolation
- Chronological train / validation / test split with **no random shuffling**; host-disjoint where possible (exact timestamp/host cutpoints will be proposed and locked at the **Phase 2 GATE** after the Phase 1 audit inspects per-day timestamps and host overlap).
- Imputation, scaling, encoding, and any feature filtering are **fit on `train` only** and applied read-only to `val` and `test`.
- **Single-touch test rule**: The test set is evaluated once per finalized experiment configuration.

### P3 — Validation-Only Tuning & Threshold Selection
- All hyperparameters and alert decision thresholds are chosen on the **validation set only**.
- Operating points:
  - Target benign FPR = `1e-3` (0.1%)
  - Target benign FPR = `1e-2` (1.0%)
  - Equivalent daily alert budget computed from the observed daily flow rate of the dataset (finalized in Phase 1).

### P4 — Leak-Free Stacking Architecture
- **Out-of-fold (OOF) generation**: `GroupKFold` over chronological time blocks / host groups (explicitly avoiding `sklearn.model_selection.cross_val_predict` with `TimeSeriesSplit`, which fails on non-partition splitters).
- Base models are refit on the full training split for validation/test inference.
- **Unsupervised base detectors** (Isolation Forest, PCA reconstruction error): fit on **benign-only** rows inside each training fold (and benign-only full train for test time).
- **Meta-learner variants**:
  - **Variant A**: Unsupervised base scores/decisions → supervised meta-learner trained on `[original features + unsupervised meta-features]`.
  - **Variant B1**: Supervised + unsupervised OOF scores → supervised meta-learner **without** passthrough of original features.
  - **Variant B2**: Supervised + unsupervised OOF scores → supervised meta-learner **with** passthrough of original features.

### P5 — Open-World Evaluation (Leave-One-Family-Out)
- Hold out an entire attack family across the **entire pipeline**: absent from base learners (supervised & unsupervised), absent from the meta-learner, and absent from validation threshold selection.
- Report recall on each held-out family with **Wilson 95% confidence intervals**.
- Rare families (`Heartbleed` n=11, `Web Attack - SQL Injection` n=13, `Web Attack - XSS` n=18, `Infiltration` n=36, `Web Attack - Brute Force` n=73 in raw counts) will be explicitly triaged after the Phase 1 audit (either excluded from LOFO or reported separately with explicit sample sizes and Wilson CIs).

### P6 — Metrics, Uncertainty & Statistical Testing
- Required metrics for every model and operating point:
  - `PR-AUC` (Average Precision)
  - `MCC` (Matthews Correlation Coefficient)
  - Per-class Precision, Recall, F1 (never macro/micro alone)
  - `TPR @ FPR=1e-3` and `TPR @ FPR=1e-2`, plus bounded/partial ROC-AUC up to `FPR=1e-2`
  - Operational **Alerts/day** = `FPR × stated_flows_per_day` + Precision at that operating point
- **Seeds**: 5 fixed seeds `[42, 137, 256, 512, 1024]`, reported as `mean ± std`.
- Paired statistical comparisons across held-out families / time blocks (e.g., Wilcoxon signed-rank test where sample count permits).

### P7 — Baselines (Phase 3)
1. **Simple 1-feature threshold rule** (selected on train/val only; Arp et al. 2022 sanity check)
2. **Logistic Regression** (with train-only `StandardScaler`)
3. **Decision Tree**
4. **Random Forest**
5. **Tuned XGBoost** (strong tree baseline)
6. **Tuned LightGBM** (strong tree baseline)
*(Optional TabNet / FT-Transformer sanity check only if explicitly approved later.)*

### P8 — Cross-Dataset Test
- **Status**: `NOT RUN` (no second dataset supplied by user).

### P9 — Ablation Ladder (Phase 4, Internal Comparison Only)
1. **Rung 1**: Single best tuned tree model (from Phase 3)
2. **Rung 2**: Rung 1 + benign-only unsupervised anomaly scores
3. **Rung 3**: Full stacking meta-learner (Variants A, B1, B2)
- Each rung must earn its place on held-out families **and** at a fixed alert budget. If a rung adds complexity without measurable gain, it will be reported as a negative result.

---

## 3. Locked Decisions (Approved at Phase 1 GATE, `commit c0256dd`)

1. **`Attempted` flows & cleaning policy (LOCKED)**:
   - Relabel all `11,979` `Attempted` flows (`* - Attempted` / `Attempted Category != -1`) to `BENIGN` per Liu et al. (IEEE CNS 2022), while retaining original `raw_label` and `attempted_category` in the metadata table.
   - Drop `5` `+Inf` rows (all `BENIGN`), `0` exact duplicates, and `2,678` binary `BENIGN`-vs-`ATTACK` label-conflicting rows (`14` unique feature vectors).
   - Keep `Infiltration - Portscan` (Thu) and `Portscan` (Fri) distinct in `label_clean` for per-class reporting, and group them under `lofo_family = "Portscan_All"` in Phase 5 LOFO so Thursday's portscan never leaks into Friday's portscan.
   - Keep legitimate repeated flows in chronological splits and log an additional deduplicated-feature diagnostic metric during evaluation.
2. **Chronological split boundaries & host-overlap reality (LOCKED)**:
   - Phase 1 proved all 5 raw CSVs are internally unsorted (`937,776` backward timestamp steps), every attack family occurs on a single day in a 7–115 minute burst, and 12 of 15 attack families share a single attacker→victim IP pair (`172.16.0.1 → 192.168.10.50/.51`), making attacker-host-disjoint splits physically impossible on CIC-IDS2017 (documented as an explicit dataset limitation).
   - All rows are sorted strictly by `(Timestamp, day, id)`.
   - **Phases 3–4 (Known-attack chronological split)**: 60% `train` / 20% `val` / 20% `test` chronologically within every `(day, label_clean)` stratum, adjusting cutpoints past exact microsecond timestamp ties so `max(train_ts) < min(val_ts)` and `max(val_ts) < min(test_ts)` holds strictly for every stratum. Inside `train`, 5 contiguous chronological `oof_block` groups (`0..4`) power leak-free `GroupKFold` OOF stacking (P4).
   - **Tiny classes (`< 100` confirmed flows)**: `Heartbleed` (11), `Web Attack - SQL Injection` (13), `Web Attack - XSS` (18), `Infiltration` (36), and `Web Attack - Brute Force` (73) are excluded from the primary 60/20/20 known-attack split (`split = "open_world_only"`) and evaluated in Phase 5 Open-World (LOFO) with exact sample sizes and Wilson 95% confidence intervals.
3. **Operational daily flow rate (LOCKED from Phase 1 audit)**:
   - Mean observed daily benign traffic = `316,513` benign flows/day (mean total = `419,995` flows/day).
   - Operating points: `FPR = 1e-3` ≈ `316.5` false alerts/day; `FPR = 1e-2` ≈ `3,165.1` false alerts/day.
4. **Perturbation / robustness tests**: `NOT APPROVED` (modifies rows; will not run unless explicitly approved by the user).

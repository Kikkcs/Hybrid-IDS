# Data Sources & Provenance Log

> **Hard Constraint**: All data in this repository comes exclusively from user-provided files. Raw directories are strictly **read-only** and excluded from git via `.gitignore`. No synthetic, augmented, simulated, or PCAP-regenerated rows are ever created.

---

## 1. Primary Dataset: CIC-IDS2017 Improved (Corrected Release)

- **Release**: Corrected CIC-IDS2017 flow CSVs (`CICIDS2017_improved.zip`) published by the KU Leuven DistriNet Research Unit accompanying Liu et al., *"Error Prevalence in NIDS Datasets: A Case Study on CIC-IDS-2017 and CSE-CIC-IDS-2018"*, IEEE CNS 2022 (`VERIFIED`: KU Leuven DistriNet portal).
- **Origin (reported by user)**: Downloaded directly from the official KU Leuven DistriNet IEEE CNS 2022 dataset portal: `https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/`
- **Date Verified Locally**: `2026-12-02`
- **Local Read-Only Folder**: `e:\IDS\CICIDS2017_improved\` (git-ignored)
- **Total Size / Rows**: `1,152,270,765` bytes (~1.15 GB), `2,099,976` data rows, `91` columns per file.

### File Inventory & SHA-256 Checksums

| File | Size (bytes) | Data Rows | Columns | SHA-256 |
|---|---:|---:|---:|---|
| `monday.csv` | 207,875,155 | 371,624 | 91 | `51FE5DC962626EFB4AE70DCE0303072FB780DA0932822B651202EE9C2FBC1AFF` |
| `tuesday.csv` | 178,397,720 | 322,078 | 91 | `E2A0A5B631DFC6B455CC9F9A88B944110637D70A7F74171473925F76F38B6B0C` |
| `wednesday.csv` | 291,290,505 | 496,641 | 91 | `BF46C5F3C792E8817381F724511229569606918EAF07AC986D7A2592B6341BC2` |
| `thursday.csv` | 189,519,159 | 362,076 | 91 | `78A4D11EAF473D099E30E71DDB01E0F38218E844C0A9CDD36602145D674AF482` |
| `friday.csv` | 285,188,226 | 547,557 | 91 | `EBD499E6F23BD59F9CB81BEC28178491B02B925FA5640A24215C9437D79482D0` |

### Raw Per-File Class Counts (`Label | Attempted Category`)

Observed directly via read-only stream scan on `2026-12-02`:

#### `monday.csv` (371,624 rows)
- `BENIGN | -1`: 371,624

#### `tuesday.csv` (322,078 rows)
- `BENIGN | -1`: 315,106
- `FTP-Patator | -1`: 3,972
- `FTP-Patator - Attempted | 0`: 10
- `FTP-Patator - Attempted | 2`: 2
- `SSH-Patator | -1`: 2,961
- `SSH-Patator - Attempted | 3`: 27

#### `wednesday.csv` (496,641 rows)
- `BENIGN | -1`: 319,120
- `DoS GoldenEye | -1`: 7,567
- `DoS GoldenEye - Attempted | 0`: 80
- `DoS Hulk | -1`: 158,468
- `DoS Hulk - Attempted | 0`: 579
- `DoS Hulk - Attempted | 4`: 2
- `DoS Slowhttptest | -1`: 1,740
- `DoS Slowhttptest - Attempted | 0`: 563
- `DoS Slowhttptest - Attempted | 4`: 1
- `DoS Slowhttptest - Attempted | 6`: 2,804
- `DoS Slowloris | -1`: 3,859
- `DoS Slowloris - Attempted | 0`: 1,705
- `DoS Slowloris - Attempted | 2`: 3
- `DoS Slowloris - Attempted | 4`: 1
- `DoS Slowloris - Attempted | 5`: 138
- `Heartbleed | -1`: 11

#### `thursday.csv` (362,076 rows)
- `BENIGN | -1`: 288,172
- `Infiltration | -1`: 36
- `Infiltration - Attempted | 0`: 42
- `Infiltration - Attempted | 2`: 3
- `Infiltration - Portscan | -1`: 71,767
- `Web Attack - Brute Force | -1`: 73
- `Web Attack - Brute Force - Attempted | 0`: 1,214
- `Web Attack - Brute Force - Attempted | 2`: 7
- `Web Attack - Brute Force - Attempted | 4`: 71
- `Web Attack - SQL Injection | -1`: 13
- `Web Attack - SQL Injection - Attempted | 0`: 1
- `Web Attack - SQL Injection - Attempted | 2`: 4
- `Web Attack - XSS | -1`: 18
- `Web Attack - XSS - Attempted | 0`: 651
- `Web Attack - XSS - Attempted | 2`: 4

#### `friday.csv` (547,557 rows)
- `BENIGN | -1`: 288,544
- `Botnet | -1`: 736
- `Botnet - Attempted | 1`: 4,067
- `DDoS | -1`: 95,144
- `Portscan | -1`: 159,066

### Schema Partition (91 Columns)
- **Metadata / Identifiers (7 columns — excluded from model features per P1)**: `id`, `Flow ID`, `Src IP`, `Src Port`, `Dst IP`, `Dst Port`, `Timestamp`
- **Target / Ground-Truth Annotations (2 columns — excluded from model features)**: `Label`, `Attempted Category`
- **Candidate Flow Features (82 columns)**: `Protocol`, `Flow Duration`, packet/byte/IAT/flag/bulk/subflow/window/active/idle statistics, `ICMP Code`, `ICMP Type`, `Total TCP Flow Time`.

---

## 2. Derived Files Log (`data_derived/`, Git-Ignored)

All derived Parquet tables below were generated strictly read-only from `e:\IDS\CICIDS2017_improved\` via `python -m src.nids.preprocess` (base commit `c0256dd`, config [dataset.yaml](file:///e:/IDS/configs/dataset.yaml), manifest [prep_manifest.json](file:///e:/IDS/artifacts/phase2_prep/prep_manifest.json)). Zero synthetic, augmented, or modified rows were created.

**Cleaning accounting**: `2,099,976` raw rows → relabelled `11,979` `Attempted` rows to `BENIGN` → dropped `5` `+Inf` `BENIGN` rows, `0` exact duplicates (without `id`), and `2,678` binary `BENIGN`-vs-`ATTACK` label-conflicting rows (`14` feature vectors) → **`2,097,293` cleaned rows** (`1,594,525` `BENIGN`, `502,768` confirmed `ATTACK`). Splits: `1,258,285` train / `419,429` val / `419,428` test / `151` `open_world_only` tiny classes (`< 100` rows). Dev sample (`seed=42`): 15% stratified real-row subsample across substantial `(day, label_clean, split, oof_block)` strata + all `151` real tiny-class rows (`314,719` rows total).

| Derived File | Derived From | Script / Command | Seed | Rows | Size (MB) | SHA-256 | Date |
|---|---|---|---:|---:|---:|---|---|
| `data_derived/full_features.parquet` | `CICIDS2017_improved/*.csv` | `python -m src.nids.preprocess` | — | 2,097,293 | 238.28 | `34B6291151BA4F83F27C2A40419BCD1AAD21F353F23B7542BDD4ADC33E57E5F2` | 2026-12-02 |
| `data_derived/full_metadata.parquet` | `CICIDS2017_improved/*.csv` | `python -m src.nids.preprocess` | — | 2,097,293 | 86.16 | `A510B13B16DBFF6F972A0E1D1547CC33885DFEC96949E867087FA0A46B3CC16B` | 2026-12-02 |
| `data_derived/dev_sample_15pct_features.parquet` | `full_features.parquet` | `python -m src.nids.preprocess` | 42 | 314,719 | 39.80 | `9E0C7A5152A9C19C61319B337060260598FBE681C275D427AA6E8891721294BA` | 2026-12-02 |
| `data_derived/dev_sample_15pct_metadata.parquet` | `full_metadata.parquet` | `python -m src.nids.preprocess` | 42 | 314,719 | 14.59 | `A7AF680EB2400758979704D1E206AFA1B559FDDC3A4580D279674B52360ED7C4` | 2026-12-02 |
| `artifacts/demo/sample_real_flows.csv` *(git-tracked demo sample; `test` + `open_world_only` only, zero IPs/ports)* | `dev_sample_15pct_*.parquet` | `python -m src.nids.export_demo` | 42 | 539 | 0.29 | `CEFB5A03312CE9754D3F5085EB18DC70DE7CE03DBA81B76601E6F9C3F27F04F5` | 2026-12-03 |

---

## 3. Secondary Dataset (Optional Cross-Dataset Test, Protocol P8)

- **Status**: **NOT SUPPLIED** — Cross-dataset evaluation (Protocol P8) is marked **NOT RUN**.
- **Note**: No external dataset will be downloaded automatically. If the user later supplies a second dataset (for example, a NetFlow-v2 release), it will be verified and logged here before running P8.

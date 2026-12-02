# Leak-Free Mixed-Algorithm NIDS Benchmark

A reproducible, strictly leak-free benchmark and Streamlit demo for a mixed-algorithm Network Intrusion Detection System (tree baselines + benign-only unsupervised detectors + out-of-fold stacking) evaluated on the corrected **CIC-IDS2017 Improved** dataset (Liu et al., IEEE CNS 2022).

> **Project Status**: Phase 0 (Repository setup & dataset verification complete). No model results have been run yet.

## Core Principles
- **Real user-provided data only**: Raw CSVs live in `CICIDS2017_improved/` (strictly read-only, git-ignored). Zero synthetic, augmented, or PCAP-regenerated rows.
- **Leak-free evaluation**: Identifiers (`id`, `Flow ID`, `Src/Dst IP`, `Src/Dst Port`, `Timestamp`) are stripped into a separate metadata table; preprocessing, feature filtering, hyperparameters, and alert thresholds are fit on `train`/`val` only.
- **Honest reporting**: Every reported number will be tied to a git commit, config, and 5-seed run under [`EXPERIMENTS.md`](EXPERIMENTS.md), including negative results.

## Repository Layout
```text
├── configs/            # Dataset and experiment protocol YAML configs
├── notebooks/          # Thin Google Colab runner notebooks (bootstrap, heavy runs)
├── src/nids/           # Importable Python modules (all core logic)
├── tests/              # Real-row unit & leakage tests (Phase 2+)
├── artifacts/          # Saved demo artifacts and logged result CSVs (Phase 3+)
├── data_derived/       # Git-ignored cleaned Parquet & splits (Phase 2+)
├── DATA_SOURCES.md     # Dataset provenance, SHA-256 hashes, and raw class counts
├── EXPERIMENTS.md      # Approved experiment protocol (P1–P9)
└── requirements.txt    # Pinned dependencies for local dev and Colab
```

## Workflow
- **Local development**: Runs on a seeded 10–20% sample of real rows for fast debugging and leakage unit tests.
- **Heavy training**: Runs on Google Colab (free tier) using [`notebooks/00_colab_bootstrap.ipynb`](notebooks/00_colab_bootstrap.ipynb) with Parquet files and checkpoints stored in Google Drive.

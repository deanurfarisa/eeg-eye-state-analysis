\author{\IEEEauthorblockN{Anisya Ayunda O.\textsuperscript{a}, Dea Nurfarisa\textsuperscript{b}, and Hartyas Alfina R.\textsuperscript{c}}
\IEEEauthorblockA{\textit{Department of Mathematics, Institut Teknologi Sepuluh Nopember}\\
Surabaya, Indonesia \\
\textsuperscript{a}anisyayunda@gmail.com, \textsuperscript{b}deanurfarisaa@gmail.com, \textsuperscript{c}harrrtyas@gmail.com}}




# EEG Eye State Classification — Phase 1: Empirical EDA & Leakage-Safe Preparation

**Final Project Selected Topic on Data Science**

Dea Nurfarisa, Hartyas Alfina R., Anisya Ayunda O.
---

## 1. Project Overview

This repository executes **Phase 1 (Data Understanding, Quality Auditing, Temporal Analysis, and Leakage-Safe Preparation)** for EEG-based eye-state detection (`0` = eye-open, `1` = eye-closed). Rather than assuming textbook metadata matches the downloaded file, the pipeline treats external documentation strictly as reference context and verifies all counts, schemas, anomalies, and temporal structures empirically.

---

## 2. Research Questions

1. **Data Integrity & Epistemic Verification:** Does the downloaded Kaggle dataset match the documented UCI reference schema (14,980 rows, 14 EEG channels, binary `0`/`1` target), and what empirical anomalies (duplicates, flatlines, extreme spikes) exist?
2. **Temporal & Transition Structure:** How are eye-open and eye-closed bouts distributed across chronological sample indices, and do EEG channels exhibit measurable shifts around `0 -> 1` and `1 -> 0` transitions?
3. **Channel Redundancy & Preparation Impact:** Which EEG channels are strongly correlated or redundant, and how do leakage-free preparation steps (train-only quantile clipping + robust scaling) affect distributional skewness and baseline separability?

---

## 3. Dataset Provenance & Download Instructions

- **Primary Kaggle Source:** [EEG & EYE — EEG Neuroheadset](https://www.kaggle.com/datasets/ppb00x/eeg-neuroheadset)
- **Original Academic Reference:** Roesler, O. (2013). *EEG Eye State* [Dataset]. UCI Machine Learning Repository. DOI: [10.24432/C57G7J](https://doi.org/10.24432/C57G7J) | [UCI Dataset Page](http://archive.ics.uci.edu/ml/datasets/EEG+eye+state)

### Download & Placement
1. Download the dataset archive from Kaggle (via web UI or `kaggle datasets download -d ppb00x/eeg-neuroheadset`).
2. Extract the `.csv` (or `.arff`) file into `data/raw/` inside the project root (or pass its path via `--data-path`).
3. Run the pipeline—`src/io_utils.py` automatically records the file name, byte size, modification timestamp, and **SHA-256 checksum** in `outputs/reports/phase1_summary.json` for version traceability.

---

## 4. Methodological & Epistemic Guardrails

- **Documented vs. Empirical vs. Assumptions:** UCI reference specs (14,980 observations, 14 channels, ~117s continuous recording) are logged separately from empirical counts. Implied sampling rate (`N / 117.0`) is flagged strictly as an assumption unless verified.
- **Extreme Values:** Statistical outliers (IQR fences, robust z-score `> 5`) are flagged for domain/artifact review and are **not** automatically labeled invalid measurements.
- **Chronological Preservation:** All time-series plots use **0-based sample indices** on the horizontal axis. Train/Validation/Test splits are strictly contiguous chronological blocks (`70% / 15% / 15%`) with zero random shuffling.
- **Leakage Prevention:** Quantile clipping bounds, `RobustScaler` parameters, and PCA loadings are fitted **strictly on the training split** before transforming validation (and any future test) features. The full-record EDA has already inspected the later data; it is not an untouched independent holdout.

---

## 5. Dependencies & Setup

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

---

## 6. Execution Steps

Place the downloaded dataset in `data/raw/`, or specify its path explicitly:

```bash
python run_phase1.py --data-path data/raw/eeg-headset-01.csv --output-dir outputs/phase1_complete
```

Optional CLI flags:
- `--target-col <name>`: Override auto-detected binary target column.
- `--output-dir <path>`: Custom output directory (default: `outputs/`).
- `--seed <int>`: Random seed (default: `42`).
- `--skip-baseline`: Skip the optional Train→Val leakage-safe baseline diagnostic.

---

## 7. Generated Deliverables (For Paper & Presentation)

### Summary Tables (`outputs/tables/*.csv` & `*.md`)
| File | Contents |
| :--- | :--- |
| `table_01_schema_provenance` | Column names, dtypes, non-null counts, and UCI reconciliation |
| `table_02_data_quality_anomalies` | Missing/inf counts, IQR fences, robust z-score flags, flatlines |
| `table_03_descriptive_stats` | Parametric & robust stats + Mann-Whitney U / rank-biserial effect size |
| `table_04_eye_state_transitions` | Class counts/percentages, transition counts, bout duration stats |
| `table_05_channel_redundancy_pairs` | Channel pairs with `|r| >= 0.85` (Pearson & Spearman) |
| `table_06_pca_variance_train_only` | Train-fitted PCA eigenvalues and cumulative explained variance |
| `table_07_chronological_splits` | Contiguous Train/Val/Test index ranges and class balance |
| `table_08_before_after_preparation` | Skewness & kurtosis before vs. after Train-fitted preparation |
| `table_09_leakage_safe_baseline_diagnostic` | Raw vs. prepared Train→Val diagnostic metrics |

### Numbered Figures (`outputs/figures/*.png`, 300 DPI)
1. `fig_01_eye_state_timeline_and_bouts.png` — Chronological eye-state sequence & bout duration histogram
2. `fig_02_channel_distributions_raw.png` — Raw EEG channel distributions (1st–99th percentile view)
3. `fig_03_channel_boxplots_by_state.png` — Stratified boxplots (`Open 0` vs. `Closed 1`, fliers hidden for IQR clarity)
4. `fig_04_correlation_and_pca.png` — Spearman correlation heatmap & Train-only PCA scree plot
5. `fig_05_temporal_patterns_and_transitions.png` — Top-effect channel traces & transition-centered (`0 -> 1`) profile
6. `fig_06_before_after_preparation.png` — Before vs. after leakage-safe preparation & skewness reduction

---

## 8. Reproducibility Notes

- **Fixed Random Seed:** `RANDOM_SEED = 42` (`PYTHONHASHSEED`, Python `random`, `numpy`, and `scikit-learn` estimators).
- **Version Pinning:** Record exact package versions via `pip freeze > environment_lock.txt` after running Phase 1.
- **Audit Trail:** Share the run's `reports/phase1_summary.json`, `reports/phase1_extended_summary.json`, and summary tables.

## 9. Phase 1 completion: quality and temporal sensitivity

- **Correct input:** `data/raw/eeg-headset-01.csv` uses 0/1. The other CSV stores the same EEG sequence with target encoding 1/2; strict target validation prevents accidental use. The raw files are not edited.
- **Additional outputs:** Tables 10–19 and Figures 7–10 cover high-magnitude observations, threshold sensitivity, all-pair Pearson/Spearman sensitivity, lagged correlations, two-direction transition profiles, full ranges, and partition counts. See [PHASE1_COMPLETION.md](PHASE1_COMPLETION.md).
- **Interpretation:** A magnitude screen is exploratory, not a clinical artifact threshold. No raw samples are removed; sensitivity calculations alone exclude flagged rows or pairs. Mann–Whitney p-values assume independent observations and are not confirmatory for these temporally dependent samples. Transition bands show median/IQR, not confidence intervals.
- **Reference comparison:** Obtain the official ARFF from UCI (link above) and supply `--reference-path` to test row-by-row agreement. The P/P7 alias is used for comparison only; a match is evidence of agreement with that specific supplied source.
- **Reproducibility:** The new report records input SHA-256, LF-normalized SHA-256, configuration, package versions and Git commit. Run `python -m pip freeze > environment_lock.txt` in the project virtual environment.
- **Purpose:** This phase is descriptive EDA for the final data science assignment. The optional validation-only model diagnostic is not the main deliverable and does not establish generalization.


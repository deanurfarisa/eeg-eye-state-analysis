# Phase 1 completion — installation and reproducibility

This add-on targets the audited `deanurfarisa/eeg-eye-state-analysis` repository, commit `d6d7448dd529c630434a816721b45ae6fb8ce954`. It retains the original modular Phase 1 pipeline and adds descriptive quality/temporal analyses. It does not change the raw dataset, perform final test prediction, or build NeuroCheck yet.

## Install (Python 3.10+)

Extract the contents of the ZIP **into the existing repository root** (where `run_phase1.py` and `config.py` already exist). Do not extract into a nested folder. In the VS Code terminal, from that root:

```powershell
python apply_phase1_completion.py --dry-run
python apply_phase1_completion.py
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_phase1.py --data-path data/raw/eeg-headset-01.csv --output-dir outputs/phase1_complete
python -m pip freeze > environment_lock.txt
```

The installer checks every original source anchor and compiles the proposed Python sources before editing. It backs up original files in `.phase1_completion_backup/` (ignored by Git). If the dry run fails, do not force the edits: inspect your local changes against the audited commit. The installer is not a network action and does not push to GitHub. If already installed, run `run_phase1.py` directly. Original outputs stay in `outputs/figures`, `outputs/tables`, and `outputs/reports`; the recommended new run uses `outputs/phase1_complete` to avoid overwriting them.

If classification diagnostics are not needed for the assignment, add `--skip-baseline` to the run command. The full EDA and optional PCA are still generated. Without the flag, the original validation-only models are preserved and a training-prior DummyClassifier and validation accuracy are added. No final test performance is claimed.

Optional flags: `--extreme-threshold 100000 --max-lag 256 --transition-half-width 50`. These are analyst-chosen descriptive parameters, not physiologically validated thresholds or verified time units.

## Data provenance and reference comparison

- Use the repository's `eeg-headset-01.csv` (target 0/1). The alternative `eeg-headset.csv` has target encoding 1/2; never silently use it in the 0/1 pipeline. The extension automatically compares the alternate file if it is in the same directory; it does not change either file.
- Cite Roesler, O. (2013). *EEG Eye State* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C57G7J, and the Kaggle redistribution at https://www.kaggle.com/datasets/ppb00x/eeg-neuroheadset.
- Download the original ARFF from https://archive.ics.uci.edu/dataset/264/eeg%2Beye%2Bstate, extract it, and place it in `data/reference/EEG Eye State.arff`. Run:

```powershell
python run_phase1.py --data-path data/raw/eeg-headset-01.csv --reference-path "data/reference/EEG Eye State.arff" --output-dir outputs/phase1_complete
```

The report records exact numerical row agreement, label agreement, a separate absolute-tolerance comparison (1e-8), and the P/P7 comparison alias. It never sorts or modifies the file. Agreement with the supplied reference supports chronology only to the extent that the file is actually the original chronological source. Until the official ARFF is compared, state that the Kaggle file matches an independently retrieved OpenML-derived CSV mirror, not that direct UCI equivalence was verified. No seconds-based axes, physical EEG units, or artifact diagnosis are inferred.

## What changed

| File | Modification |
|---|---|
| `src/eda_extended.py` | New validation, fingerprints, ordered file comparison, magnitude audit, correlation sensitivity, lagged Pearson correlations, bidirectional isolated-transition analysis, figures/tables and environment metadata |
| `run_phase1.py` | Invoke the extension and expose optional reference/threshold/lag/window settings |
| `src/io_utils.py` | Strict validation of both 0 and 1 before integer casting; reject other/missing labels; alternate-file comparison can explicitly bypass target validation without modifying the source |
| `src/eda_checks.py` | Correct adjacent-repeat counting, finite-value selection, and name the naive Mann–Whitney p-value so it is not confused with time-aware inference |
| `src/plotting.py` | Replace the old transition mean/nominal CI with an isolated-window median and descriptive IQR |
| `src/prep_leakage_safe.py` | Add a training-prior DummyClassifier and validation accuracy; fit existing models and preprocessing on training only |
| `requirements.txt` | Require seaborn >=0.13 for the existing hue/legend plotting API; add tabulate for Markdown tables |
| `README.md`, `.gitignore` | Correct the dataset path and interpretation; preserve existing documentation; ignore local environments/backups |

## New outputs

All under the requested output directory (`outputs/phase1_complete/` in the example).

| Output | Contents |
|---|---|
| Table 10 | One row per flagged measurement, with original sample index, channel, raw value and state |
| Table 11 | Row/cell counts under alternative magnitude thresholds |
| Table 12 | All 91 channel pairs, raw and sensitivity Pearson/Spearman coefficients and changes |
| Table 13 | Lagged Pearson correlations for all 14 channels and the label (label not masked), original pair counts |
| Table 14 | All transitions and inclusion/exclusion reasons |
| Tables 15–17 | Median/IQR event-centered profiles, per-event shifts, and grouped pre/post median changes |
| Table 18 (4 files) | Raw and sensitivity Pearson and Spearman matrices |
| Table 19 | Counts and internal transitions by default chronological partition |
| Fig 07 | Pearson correlation sensitivity heatmaps and largest pairwise changes |
| Fig 08 | Lagged Pearson correlation curves, comparing original and sensitivity results |
| Fig 09 | Both transition directions, median/IQR, selected exploratory channels |
| Fig 10 | Full measurement ranges on symlog scale and flagged positions |
| `reports/phase1_extended_summary.json` | Fingerprints, configuration, selected numeric findings, environment versions, reference comparisons, and limitations |
| `reports/environment_versions.txt` | Versions of the primary installed analysis packages |

## Methods and limits

- The magnitude screen `abs(value) > 100000` is an exploratory investigation of unusually large readings, not a physiological or clinical rejection threshold. Statistical IQR/MAD flags in the original EDA remain separate. The sensitivity subset is not the primary dataset; no raw rows are deleted or reordered. For autocorrelation, a pair is excluded only when either endpoint is a flagged row; the lag is always the original index difference.
- Transition windows contain offsets −50 through +50 inclusive by default. The event sample is the first new label. Require the pre-event samples to have the old label and offsets 0 through +50 to have the new label. Exclude events too close to edges/other state changes. Windows may overlap, so they are not independent experiments. Subtract each event's pre-median and divide by the full-record scaled MAD (1.4826 × MAD). Profiles use median and IQR across included events. These are descriptive bands, not confidence intervals. Shifts are post-window median minus pre-window median in robust units.
- The full-record EDA and ranking inspect the later partition. Any future test score on that partition is not an untouched independent confirmation. Centered transition windows are retrospective EDA only, never predictors for online classification. Original preprocessing/PCA/model fits remain training-only. The naive Mann–Whitney p-values do not adjust for temporal dependence and should not be interpreted as confirmatory statistical evidence.
- The original UCI recording duration and ordering are documentation context. Sampling rate and physical measurement units have not been independently verified. The single recording limits generalization; this is not a validated clinical tool.

## Validation and publishing

Seven synthetic unit/integration tests passed in the assistant's Python environment (the output integration uses an I/O adapter). Installer replacement anchors were separately checked against the audited GitHub source. Actual empirical audit findings in `audit_snapshot/` were calculated from the complete repository CSV through the GitHub connector, not from running the complete patched Python project. The complete patched pipeline still needs to be executed in your local clone. Compare the new output with `audit_snapshot/VERIFIED_FINDINGS.md`. Small differences from rounding are expected; larger differences require inspection of fingerprints/configuration. Do not treat synthetic outputs as empirical results.

After reviewing generated figures and tables, check `git status`, then stage only intended source/documentation and outputs. For example:

```powershell
git add run_phase1.py src/eda_extended.py src/io_utils.py src/eda_checks.py src/plotting.py src/prep_leakage_safe.py requirements.txt README.md .gitignore apply_phase1_completion.py PHASE1_COMPLETION.md tests/test_eda_extended.py environment_lock.txt outputs/phase1_complete
# Optional: add the independent audit snapshot if useful.
git commit -m "Complete EEG quality and temporal EDA"
git push origin main
```

Inspect `git diff --cached` before committing. Do not publish local secrets or backups. No GitHub write has been performed by the assistant.

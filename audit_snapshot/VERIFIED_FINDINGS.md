# Independent empirical audit snapshot

**Source:** `deanurfarisa/eeg-eye-state-analysis`, commit `d6d7448dd529c630434a816721b45ae6fb8ce954`, `data/raw/eeg-headset-01.csv`. Calculations were performed directly over all 14,980 rows retrieved through the GitHub connector. Tables/figures here are an independent audit snapshot (rounded), not outputs of the complete patched Python pipeline. Rerun the pipeline locally for the complete long-form tables and figures.

## Provenance and encoding

- GitHub LF file: 1,691,717 bytes, SHA-256 `055ee772f84f60d23f1421edab652985d4c4ca05bc3265d8d7e4ab1546479105`.
- Replacing LF with CRLF: 1,706,698 bytes, SHA-256 `dc26a344ef19497a4fa52df4befc61687142694ad403b429d7371130e1886765`, identical to the submitted local report's fingerprint. The byte-size discrepancy is explained by line endings.
- Alternate file `eeg-headset.csv`: 14,980 identical EEG vectors in the same positions; every target is one greater than in the 0/1 file. Do not use the 1/2 file with the 0/1 analysis.
- Cross-check with [OpenML-derived GitHub mirror](https://github.com/datasets/eeg-eye-state/blob/main/data/eeg-eye-state.csv), blob `851ca44288d0064a103d37726602a298ed69600e`: all 14,980 rows and 14 numeric channels agree exactly in original order; zero label mismatches. Mirror target column is `class` instead of `eye_state`. This is supporting evidence for chronology, not a direct comparison with the original UCI ARFF.

## Main findings

1. Three rows (zero-based indices 898, 10386, 11509) contain all eight measurements with absolute magnitude above 100,000. They account for 0.0200% of rows. Thresholds 50,000 and 100,000 identify the same three rows; 200,000 flags three rows/six measurements; 500,000 flags two rows/three measurements. These are high-magnitude candidates, not confirmed artifacts.
2. Pearson correlation changes strongly in sensitivity analysis. FC5–O1: 1.0000 (rounded) to 0.4285; AF3–P8: 0.9996 to 0.1563; P8–F8: 0.9988 to 0.2262; AF3–AF4: 0.0121 to 0.9595. See `tables/correlation_sensitivity_selected.csv`.
3. Lag-1 temporal associations are also affected by the same three rows. O1: −0.0001 to 0.9442; P8: approximately 0 to 0.8845; AF3: approximately 0 to 0.6638. The sensitivity calculation excludes pairs involving flagged indices, preserving their original spacing. The label lag-1 correlation is 0.9969, demonstrating long persistence of state labels. These values are descriptive; no inference about independent subjects is made.
4. Of 23 state changes, nine out of 12 open-to-closed and nine out of 11 closed-to-open transitions meet the complete and label-isolated ±50-sample criterion. Four windows contain another transition and one is truncated at a recording edge. AF3 has the largest absolute median pre/post change among the four top-effect channels in both directions (−2.896 and −1.233 robust units). IQRs describe event variation and do not imply statistically significant or causal effects. Some windows overlap.
5. Chronological partitions: train 4,922 open / 5,564 closed; validation 1,271 / 976; test 2,064 / 183. The final 15% has 91.856% open labels. An always-open rule would get 91.86% raw accuracy but 50% balanced accuracy on that partition; this is an arithmetic reference, not a fitted model result. The original phase 1 baseline results are validation-only.

**Project implication:** high-magnitude observations can radically alter both channel relationship estimates and temporal pattern estimates. This supports the proposed NeuroCheck quality-audit dashboard as an educational/research tool. This dataset cannot validate a clinical artifact detector or infer neural/ocular causation.

**Reproduce:** run the patched project as described in `PHASE1_COMPLETION.md`; verify fingerprint, threshold, transition half-width and all selected values. The official UCI ARFF comparison remains pending.

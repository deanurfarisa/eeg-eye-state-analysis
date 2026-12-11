"""Run: python -m unittest discover -s tests -v (no real data required)."""
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.eda_extended import (
    EXPECTED, compare_sequences, correlation_sensitivity, extreme_audit,
    lagged_correlations, transition_analysis, validate_binary_target,
    validate_features, run_extended_eda, file_fingerprints,
)


class ExtendedTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        n = 240
        self.cols = list(EXPECTED)
        self.cols[5] = "P"
        X = 4200 + np.cumsum(rng.normal(size=(n, 14)), axis=0)
        X[72,0] = 300000
        X[72,1] = 400000
        X[151,13] = 700000
        self.X = pd.DataFrame(X, columns=self.cols)
        self.y = pd.Series(np.repeat([0, 1, 0, 1], 60), name="eye_state")
        self.df = self.X.assign(eye_state=self.y)

    def test_labels(self):
        self.assertEqual(validate_binary_target(pd.Series(["0", "1"])).tolist(), [0, 1])
        for invalid in ([1, 2], [0, 1, 0.5], [0, 1, np.nan], [0, 1, np.inf], [0, 0]):
            with self.assertRaises(ValueError): validate_binary_target(pd.Series(invalid))

    def test_features(self):
        validate_features(self.df, self.cols)
        broken = self.df.copy(); broken.loc[1,"AF3"] = np.inf
        with self.assertRaises(ValueError): validate_features(broken,self.cols)
        with self.assertRaises(ValueError): validate_features(self.df,self.cols[:-1])

    def test_compare_exact_and_alternate(self):
        reference = self.df.rename(columns={"P":"P7", "eye_state":"class"})
        cols = ["P7" if c=="P" else c for c in self.cols]
        a = compare_sequences(self.df,"eye_state",self.cols,reference,"class",cols)
        self.assertTrue(a["row_order_and_values_match"])
        b = compare_sequences(self.df,"eye_state",self.cols,reference.iloc[::-1],"class",cols)
        self.assertFalse(b["row_order_and_values_match"])
        reference["class"] += 1
        c = compare_sequences(self.df,"eye_state",self.cols,reference,"class",cols,1)
        self.assertTrue(c["row_order_and_values_match"])
        self.assertFalse(compare_sequences(self.df,"eye_state",self.cols,reference,"class",cols)["row_order_and_values_match"])

    def test_extreme_audit_and_correlations(self):
        before = self.X.copy(deep=True)
        f, detail, thresholds = extreme_audit(self.X,self.y)
        self.assertEqual(np.flatnonzero(f).tolist(), [72,151])
        self.assertEqual(len(detail),3)
        self.assertEqual(len(thresholds),4)
        pairs, matrices = correlation_sensitivity(self.X,f)
        self.assertEqual(len(pairs),91)
        self.assertEqual(set(pairs.n_sensitivity),{238})
        expected = self.X.iloc[~f].corr().loc["AF3","F7"]
        self.assertAlmostEqual(matrices["pearson_sensitivity"].loc["AF3","F7"],expected)
        pd.testing.assert_frame_equal(before,self.X)

    def test_lag_mask_preserves_sample_distance(self):
        f, *_ = extreme_audit(self.X,self.y)
        t = lagged_correlations(self.X,self.y,f,max_lag=3)
        row = t.loc[(t.channel=="AF3")&(t.lag_samples==2)].iloc[0]
        self.assertEqual(row.n_pairs_raw,238)
        self.assertEqual(row.n_pairs_sensitivity,234)
        keep=~(f[:-2]|f[2:]); a=self.X.AF3.to_numpy()
        expected=np.corrcoef(a[:-2][keep],a[2:][keep])[0,1]
        self.assertAlmostEqual(row.sensitivity_r,expected)
        self.assertEqual(len(t),45)

    def test_transition_direction_and_exclusions(self):
        f, *_ = extreme_audit(self.X,self.y)
        events, profiles, deltas, summary = transition_analysis(self.X,self.y,f,w=10)
        self.assertEqual(events.sample_index.tolist(),[60,120,180])
        self.assertTrue(events.isolated_window.all())
        self.assertEqual(set(profiles.direction),{"0->1","1->0"})
        self.assertEqual(len(profiles),14*2*21)
        self.assertEqual(len(deltas),3*14)
        self.assertEqual(len(summary),28)
        # Two transitions within a window must not enter the isolated analysis.
        y2=self.y.copy(); y2.iloc[20:23]=1
        e2,*_=transition_analysis(self.X,y2,f,w=10)
        self.assertFalse(e2.loc[e2.sample_index.isin([20,23]),"isolated_window"].any())

    def test_output_integration(self):
        # Exercise the add-on with a minimal I/O adapter matching the repository API.
        # Full original Phase 1 is intentionally not invoked by this unit test.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); raw=root/"eeg-headset-01.csv"; self.df.to_csv(raw,index=False)
            alternate=root/"eeg-headset.csv"; self.df.assign(eye_state=self.y+1).to_csv(alternate,index=False)
            reference=root/"reference.csv"; self.df.rename(columns={"P":"P7","eye_state":"class"}).to_csv(reference,index=False)
            from dataclasses import dataclass
            @dataclass
            class Config:
                project_root: Path=root
                target_col: object=None
                train_ratio: float=.7
                val_ratio: float=.15
                test_ratio: float=.15
                embargo_samples: int=0
                random_seed: int=42
                transition_window_half_width: int=10
                figure_dpi: int=80
                figure_format: str="png"
                clip_quantiles: tuple=(.005,.995)
                scaler_type: str="robust"
                iqr_multiplier: float=1.5
                robust_z_threshold: float=5.
                tables_dir: Path=root/"tables"
                figures_dir: Path=root/"figures"
                reports_dir: Path=root/"reports"
            cfg=Config()
            for p in (cfg.tables_dir,cfg.figures_dir,cfg.reports_dir): p.mkdir()
            mod=types.ModuleType("src.io_utils")
            mod.load_raw_dataset=pd.read_csv
            def resolve(d,cfg,validate_labels=True):
                t="eye_state" if "eye_state" in d else "class"
                return t,[c for c in d if c!=t],[]
            mod.resolve_schema=resolve
            mod.save_summary_table=lambda d,dest,name: d.to_csv(dest/f"{name}.csv",index=False)
            before=file_fingerprints(raw)
            with patch.dict(sys.modules,{"src.io_utils":mod}):
                report=run_extended_eda(pd.read_csv(raw),"eye_state",self.cols,cfg,raw,["AF4","AF3","P","F4"],max_lag=8,reference_path=reference)
            self.assertEqual(report["n_rows_unchanged"],240)
            self.assertEqual(report["flagged_indices"],[72,151])
            self.assertTrue(report["comparisons"]["alternate_1_2"]["row_order_and_values_match"])
            self.assertTrue(report["comparisons"]["user_supplied_reference"]["row_order_and_values_match"])
            self.assertEqual(len(list(cfg.figures_dir.glob("*.png"))),4)
            self.assertTrue(all(p.stat().st_size>1000 for p in cfg.figures_dir.glob("*.png")))
            self.assertEqual(len(list(cfg.tables_dir.glob("*.csv"))),13)
            self.assertEqual(json.loads((cfg.reports_dir/"phase1_extended_summary.json").read_text())["flagged_rows"],2)
            self.assertEqual(before,file_fingerprints(raw))


if __name__ == "__main__": unittest.main()

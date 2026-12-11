"""Leakage-free chronological splitting, scaling/winsorization, PCA, and baseline sanity checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import RobustScaler, StandardScaler

from config import Phase1Config


@dataclass
class ChronologicalSplits:
    """Container for contiguous chronological train/val/test splits."""

    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series


def make_chronological_splits(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: List[str],
    cfg: Phase1Config,
) -> Tuple[ChronologicalSplits, pd.DataFrame]:
    """Split dataset into contiguous chronological Train/Val/Test blocks without shuffling."""
    total = cfg.train_ratio + cfg.val_ratio + cfg.test_ratio
    if not np.isclose(total, 1.0):
        raise ValueError(f"Split ratios must sum to 1.0, got {total}")

    n = len(df)
    train_end = int(np.floor(n * cfg.train_ratio))
    val_start = train_end + cfg.embargo_samples
    val_end = val_start + int(np.floor(n * cfg.val_ratio))
    test_start = val_end + cfg.embargo_samples

    if test_start >= n:
        raise ValueError("Embargo and split ratios leave no samples for test split.")

    train_idx = np.arange(0, train_end)
    val_idx = np.arange(val_start, val_end)
    test_idx = np.arange(test_start, n)

    y_all = pd.to_numeric(df[target_col], errors="raise").astype(int)

    splits = ChronologicalSplits(
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        X_train=df.iloc[train_idx][feature_cols].copy(),
        y_train=y_all.iloc[train_idx].copy(),
        X_val=df.iloc[val_idx][feature_cols].copy(),
        y_val=y_all.iloc[val_idx].copy(),
        X_test=df.iloc[test_idx][feature_cols].copy(),
        y_test=y_all.iloc[test_idx].copy(),
    )

    summary_rows = []
    for name, idx, y_sub in [
        ("train", train_idx, splits.y_train),
        ("val", val_idx, splits.y_val),
        ("test", test_idx, splits.y_test),
    ]:
        summary_rows.append(
            {
                "split": name,
                "start_index": int(idx[0]),
                "end_index": int(idx[-1]),
                "n_samples": int(len(idx)),
                "pct_open_0": round(100.0 * float((y_sub == 0).mean()), 3),
                "pct_closed_1": round(100.0 * float((y_sub == 1).mean()), 3),
            }
        )
    return splits, pd.DataFrame(summary_rows)


class LeakageSafePreprocessor:
    """Fits quantile clipping bounds and scaling strictly on training data."""

    def __init__(self, clip_quantiles: Tuple[float, float], scaler_type: str = "robust") -> None:
        self.clip_quantiles = clip_quantiles
        self.scaler_type = scaler_type
        self.lower_bounds_: pd.Series | None = None
        self.upper_bounds_: pd.Series | None = None
        self.scaler_ = RobustScaler() if scaler_type == "robust" else StandardScaler()
        self.feature_names_: List[str] = []

    def fit(self, X_train: pd.DataFrame) -> "LeakageSafePreprocessor":
        self.feature_names_ = list(X_train.columns)
        q_low, q_high = self.clip_quantiles
        self.lower_bounds_ = X_train.quantile(q_low)
        self.upper_bounds_ = X_train.quantile(q_high)
        X_clipped = X_train.clip(lower=self.lower_bounds_, upper=self.upper_bounds_, axis=1)
        self.scaler_.fit(X_clipped.to_numpy(dtype=float))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.lower_bounds_ is None or self.upper_bounds_ is None:
            raise RuntimeError("Preprocessor must be fitted on training data before transform().")
        X_clipped = X[self.feature_names_].clip(lower=self.lower_bounds_, upper=self.upper_bounds_, axis=1)
        scaled = self.scaler_.transform(X_clipped.to_numpy(dtype=float))
        return pd.DataFrame(scaled, index=X.index, columns=self.feature_names_)


def run_train_only_pca(
    X_train_prepared: pd.DataFrame,
    X_val_prepared: pd.DataFrame,
) -> Tuple[PCA, pd.DataFrame]:
    """Fit PCA strictly on prepared training features to assess dimensionality/redundancy."""
    pca = PCA(random_state=42)
    pca.fit(X_train_prepared.to_numpy(dtype=float))
    _ = pca.transform(X_val_prepared.to_numpy(dtype=float))

    cum_var = np.cumsum(pca.explained_variance_ratio_)
    rows = []
    for i, (ev, evr, cv) in enumerate(
        zip(pca.explained_variance_, pca.explained_variance_ratio_, cum_var), start=1
    ):
        rows.append(
            {
                "component": f"PC{i}",
                "eigenvalue": round(float(ev), 4),
                "explained_variance_ratio": round(float(evr), 4),
                "cumulative_variance_ratio": round(float(cv), 4),
            }
        )
    return pca, pd.DataFrame(rows)


def compare_before_after_preparation(
    X_train_raw: pd.DataFrame,
    X_train_prep: pd.DataFrame,
    X_val_raw: pd.DataFrame,
    X_val_prep: pd.DataFrame,
) -> pd.DataFrame:
    """Compare distributional properties before vs. after leakage-safe preparation."""
    rows = []
    for col in X_train_raw.columns:
        rows.append(
            {
                "channel": col,
                "train_raw_skew": round(float(X_train_raw[col].skew()), 3),
                "train_prep_skew": round(float(X_train_prep[col].skew()), 3),
                "train_raw_kurt": round(float(X_train_raw[col].kurtosis()), 3),
                "train_prep_kurt": round(float(X_train_prep[col].kurtosis()), 3),
                "val_raw_skew": round(float(X_val_raw[col].skew()), 3),
                "val_prep_skew": round(float(X_val_prep[col].skew()), 3),
                "val_prep_min": round(float(X_val_prep[col].min()), 3),
                "val_prep_max": round(float(X_val_prep[col].max()), 3),
            }
        )
    return pd.DataFrame(rows)


def run_leakage_safe_baseline_diagnostic(
    splits: ChronologicalSplits,
    X_train_prep: pd.DataFrame,
    X_val_prep: pd.DataFrame,
    random_seed: int,
) -> pd.DataFrame:
    """Optional Phase 1 diagnostic: compare raw vs. prepared features on chronological Train -> Val."""
    configs = [
        ("DummyClassifier (Train prior)", DummyClassifier(strategy="prior"), splits.X_train, splits.X_val),
        ("LogisticRegression (Raw)", LogisticRegression(max_iter=1000, random_state=random_seed), splits.X_train, splits.X_val),
        ("LogisticRegression (Prepared)", LogisticRegression(max_iter=1000, random_state=random_seed), X_train_prep, X_val_prep),
        ("RandomForest (Raw)", RandomForestClassifier(n_estimators=100, random_state=random_seed, n_jobs=-1), splits.X_train, splits.X_val),
        ("RandomForest (Prepared)", RandomForestClassifier(n_estimators=100, random_state=random_seed, n_jobs=-1), X_train_prep, X_val_prep),
    ]

    rows: List[Dict[str, Any]] = []
    for label, model, X_tr, X_va in configs:
        model.fit(X_tr.to_numpy(dtype=float), splits.y_train.to_numpy())
        preds = model.predict(X_va.to_numpy(dtype=float))
        probs = model.predict_proba(X_va.to_numpy(dtype=float))[:, 1]
        roc = roc_auc_score(splits.y_val, probs) if splits.y_val.nunique() == 2 else np.nan
        rows.append(
            {
                "diagnostic_model": label,
                "val_accuracy": round(float(accuracy_score(splits.y_val, preds)), 4),
                "val_balanced_accuracy": round(float(balanced_accuracy_score(splits.y_val, preds)), 4),
                "val_f1_macro": round(float(f1_score(splits.y_val, preds, average="macro")), 4),
                "val_roc_auc": round(float(roc), 4) if not np.isnan(roc) else np.nan,
            }
        )
    return pd.DataFrame(rows)

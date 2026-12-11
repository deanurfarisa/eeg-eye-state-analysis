"""Empirical EDA checks distinguishing documented context, empirical findings, and assumptions."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from config import Phase1Config, UCI_REFERENCE_CONTEXT


def check_schema_and_provenance(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: List[str],
    non_numeric_cols: List[str],
    provenance: Dict[str, Any],
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Verify exact counts, columns, dtypes, and reconcile against UCI reference context."""
    n_rows, n_cols = df.shape
    target_series = pd.to_numeric(df[target_col], errors="coerce")
    unique_targets = sorted(target_series.dropna().unique().tolist())

    reconciliation = {
        "row_count_matches_uci_14980": bool(n_rows == UCI_REFERENCE_CONTEXT["documented_observations"]),
        "feature_count_matches_uci_14": bool(len(feature_cols) == UCI_REFERENCE_CONTEXT["documented_eeg_channels"]),
        "target_values_binary_0_1": bool(set(unique_targets).issubset({0, 1}) and len(unique_targets) == 2),
    }

    schema_rows = []
    for col in df.columns:
        role = "target" if col == target_col else ("eeg_feature" if col in feature_cols else "other")
        schema_rows.append(
            {
                "column": col,
                "role": role,
                "dtype": str(df[col].dtype),
                "non_null_count": int(df[col].notna().sum()),
                "null_count": int(df[col].isna().sum()),
                "n_unique": int(df[col].nunique(dropna=True)),
            }
        )

    summary = {
        "provenance": provenance,
        "empirical_shape": {"n_rows": int(n_rows), "n_cols": int(n_cols)},
        "target_col": target_col,
        "feature_cols": feature_cols,
        "non_numeric_cols": non_numeric_cols,
        "unique_target_values": unique_targets,
        "uci_reconciliation": reconciliation,
    }
    return summary, pd.DataFrame(schema_rows)


def check_unit_and_chronology(df: pd.DataFrame, feature_cols: List[str]) -> Dict[str, Any]:
    """Document unit of observation and check for explicit timestamp or index columns."""
    timestamp_candidates = [
        c for c in df.columns if any(k in c.lower() for k in ("time", "timestamp", "date", "sec", "ms"))
    ]
    n_rows = len(df)
    implied_hz_if_117s = n_rows / UCI_REFERENCE_CONTEXT["documented_duration_seconds"]

    return {
        "unit_of_observation": "Single row representing one sequential EEG measurement vector across channels.",
        "explicit_timestamp_columns_found": timestamp_candidates,
        "time_axis_policy": (
            "Use 0-based sample index on all time plots unless sampling rate is externally verified."
            if not timestamp_candidates
            else f"Timestamp candidate(s) found: {timestamp_candidates}; verify units before converting."
        ),
        "assumption_if_117s_recording_hz": round(float(implied_hz_if_117s), 4),
        "n_samples": int(n_rows),
        "n_channels": len(feature_cols),
    }


def check_quality_and_anomalies(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: List[str],
    cfg: Phase1Config,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Check missing values, exact/feature duplicates, flatlines, and extreme-value flags."""
    n_rows = len(df)
    exact_duplicates = int(df.duplicated(keep="first").sum())
    feature_duplicates = int(df.duplicated(subset=feature_cols, keep="first").sum())

    # Check if identical feature vectors ever have conflicting target labels
    conflicting_label_groups = 0
    if feature_duplicates > 0:
        grouped = df.groupby(feature_cols, dropna=False)[target_col].nunique()
        conflicting_label_groups = int((grouped > 1).sum())

    rows = []
    for col in feature_cols:
        s = df[col]
        n_missing = int(s.isna().sum())
        n_inf = int(np.isinf(s.to_numpy(dtype=float)).sum())
        valid = s[np.isfinite(s.to_numpy(dtype=float))]

        q1 = float(valid.quantile(0.25))
        q3 = float(valid.quantile(0.75))
        iqr = q3 - q1
        lower_iqr = q1 - cfg.iqr_multiplier * iqr
        upper_iqr = q3 + cfg.iqr_multiplier * iqr
        n_iqr_outliers = int(((valid < lower_iqr) | (valid > upper_iqr)).sum())

        med = float(valid.median())
        mad = float(np.median(np.abs(valid - med)))
        if mad > 0:
            robust_z = np.abs(valid - med) / (1.4826 * mad)
            n_robust_z_outliers = int((robust_z > cfg.robust_z_threshold).sum())
        else:
            n_robust_z_outliers = 0

        # Do not bridge missing/nonfinite observations when counting adjacent repeats.
        consecutive_equal = int((s.where(np.isfinite(s)).diff() == 0).sum())

        rows.append(
            {
                "channel": col,
                "missing_count": n_missing,
                "inf_count": n_inf,
                "iqr_lower_fence": lower_iqr,
                "iqr_upper_fence": upper_iqr,
                "iqr_flagged_count": n_iqr_outliers,
                "iqr_flagged_pct": round(100.0 * n_iqr_outliers / max(len(valid), 1), 3),
                "robust_z_gt5_count": n_robust_z_outliers,
                "consecutive_flatline_steps": consecutive_equal,
                "min": float(valid.min()),
                "max": float(valid.max()),
            }
        )

    summary = {
        "n_rows": int(n_rows),
        "total_missing_cells": int(df[feature_cols + [target_col]].isna().sum().sum()),
        "exact_duplicate_rows": exact_duplicates,
        "feature_only_duplicate_rows": feature_duplicates,
        "conflicting_label_duplicate_groups": conflicting_label_groups,
        "epistemic_note": (
            "Extreme values are flagged statistically (IQR / robust z-score) for artifact review; "
            "they are NOT automatically labeled invalid measurements."
        ),
    }
    return summary, pd.DataFrame(rows)


def check_eye_state_transitions(df: pd.DataFrame, target_col: str) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Analyze class distribution, state transitions, and bout run-lengths in sample indices."""
    y = pd.to_numeric(df[target_col], errors="raise").astype(int).to_numpy()
    n = len(y)

    counts = {int(k): int(v) for k, v in pd.Series(y).value_counts().sort_index().items()}
    pcts = {k: round(100.0 * v / n, 3) for k, v in counts.items()}

    # Run-length encoding preserving chronological order
    change_idx = np.where(y[1:] != y[:-1])[0] + 1
    starts = np.r_[0, change_idx]
    ends = np.r_[change_idx, n]
    lengths = ends - starts
    states = y[starts]

    bouts_df = pd.DataFrame(
        {
            "bout_id": np.arange(len(states)),
            "eye_state": states,
            "start_index": starts,
            "end_index_exclusive": ends,
            "duration_samples": lengths,
        }
    )

    transitions_0_to_1 = int(np.sum((y[:-1] == 0) & (y[1:] == 1)))
    transitions_1_to_0 = int(np.sum((y[:-1] == 1) & (y[1:] == 0)))
    total_transitions = transitions_0_to_1 + transitions_1_to_0

    bout_summary_rows = []
    for state_val, state_name in [(0, "eye_open (0)"), (1, "eye_closed (1)")]:
        sub = bouts_df.loc[bouts_df["eye_state"] == state_val, "duration_samples"]
        bout_summary_rows.append(
            {
                "state": state_name,
                "sample_count": counts.get(state_val, 0),
                "sample_pct": pcts.get(state_val, 0.0),
                "bout_count": int(len(sub)),
                "bout_min_samples": int(sub.min()) if len(sub) else 0,
                "bout_median_samples": float(sub.median()) if len(sub) else 0.0,
                "bout_mean_samples": round(float(sub.mean()), 2) if len(sub) else 0.0,
                "bout_max_samples": int(sub.max()) if len(sub) else 0,
            }
        )

    summary = {
        "class_counts": counts,
        "class_percentages": pcts,
        "total_transitions": total_transitions,
        "transitions_0_to_1": transitions_0_to_1,
        "transitions_1_to_0": transitions_1_to_0,
        "transition_rate_per_1000_samples": round(1000.0 * total_transitions / max(n - 1, 1), 3),
        "total_bouts": int(len(bouts_df)),
    }
    return summary, pd.DataFrame(bout_summary_rows)


def compute_descriptive_stats(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: List[str],
) -> pd.DataFrame:
    """Compute parametric & robust descriptive statistics and eye-state effect sizes."""
    y = pd.to_numeric(df[target_col], errors="raise").astype(int)
    rows = []
    for col in feature_cols:
        s = df[col].dropna()
        s0 = df.loc[y == 0, col].dropna()
        s1 = df.loc[y == 1, col].dropna()

        med = float(s.median())
        mad = float(np.median(np.abs(s - med)))
        u_stat, p_val = stats.mannwhitneyu(s0, s1, alternative="two-sided")
        # Rank-biserial correlation from Mann-Whitney U
        n0, n1 = len(s0), len(s1)
        rank_biserial = 1.0 - (2.0 * u_stat) / max(n0 * n1, 1)

        rows.append(
            {
                "channel": col,
                "mean": float(s.mean()),
                "std": float(s.std(ddof=1)),
                "median": med,
                "iqr": float(s.quantile(0.75) - s.quantile(0.25)),
                "mad": mad,
                "p01": float(s.quantile(0.01)),
                "p99": float(s.quantile(0.99)),
                "min": float(s.min()),
                "max": float(s.max()),
                "skewness": float(s.skew()),
                "kurtosis_excess": float(s.kurtosis()),
                "median_open_0": float(s0.median()),
                "median_closed_1": float(s1.median()),
                "rank_biserial_corr": round(float(rank_biserial), 4),
                # Naive p-value assumes independent observations; exploratory only.
                "mannwhitney_p_naive_independence": float(p_val),
            }
        )
    return pd.DataFrame(rows)


def compute_channel_correlations(
    df: pd.DataFrame,
    feature_cols: List[str],
    threshold: float,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute Pearson & Spearman correlation matrices and flag high-redundancy pairs."""
    pearson_corr = df[feature_cols].corr(method="pearson")
    spearman_corr = df[feature_cols].corr(method="spearman")

    pair_rows = []
    for i, c1 in enumerate(feature_cols):
        for j in range(i + 1, len(feature_cols)):
            c2 = feature_cols[j]
            r_p = float(pearson_corr.loc[c1, c2])
            r_s = float(spearman_corr.loc[c1, c2])
            if abs(r_p) >= threshold or abs(r_s) >= threshold:
                pair_rows.append(
                    {
                        "channel_a": c1,
                        "channel_b": c2,
                        "pearson_r": round(r_p, 4),
                        "spearman_rho": round(r_s, 4),
                    }
                )
    pairs_df = pd.DataFrame(pair_rows)
    if not pairs_df.empty:
        pairs_df = pairs_df.sort_values(by="spearman_rho", key=lambda s: s.abs(), ascending=False)
    return pearson_corr, spearman_corr, pairs_df

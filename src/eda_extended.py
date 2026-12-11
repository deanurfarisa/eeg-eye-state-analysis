"""Additional descriptive EEG EDA; no raw data deletion or model fitting.

All sample positions are zero-based. Full-record statistics are exploratory,
not train-fitted predictors. A lagged correlation uses original sample spacing.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from importlib.metadata import version, PackageNotFoundError
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXPECTED = ("AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4")
DIRECTIONS = ((0, 1), (1, 0))


def validate_binary_target(series: pd.Series) -> pd.Series:
    """Reject missing/fractional/1-2 labels before integer conversion."""
    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric.isin([0, 1])
    if not bool(valid.all()) or set(numeric.unique()) != {0, 1}:
        raise ValueError(
            "Expected both eye-state labels 0 and 1, with no missing or other values. "
            f"Observed: {series.value_counts(dropna=False).head(10).to_dict()}. "
            "Use data/raw/eeg-headset-01.csv; do not silently relabel the 1/2 file."
        )
    return numeric.astype(int)


def canonical_channel(name: str) -> str:
    return "P7" if name == "P" else name


def validate_features(frame: pd.DataFrame, channels: list[str]) -> None:
    """Protect this dataset's pipeline against unexpected numeric metadata and NaN/inf."""
    mapped = [canonical_channel(c) for c in channels]
    if len(mapped) != len(EXPECTED) or set(mapped) != set(EXPECTED):
        raise ValueError(f"Expected 14 named EEG channels (P or P7); found {channels}.")
    counts = (~np.isfinite(frame[channels].to_numpy(dtype=float))).sum(axis=0)
    if counts.any():
        raise ValueError(f"Non-finite EEG cells detected: {dict(zip(channels, map(int, counts)))}. "
                         "Inspect raw data before proceeding; no silent imputation/deletion.")


def file_fingerprints(path: Path) -> dict:
    raw = Path(path).read_bytes()
    normalized = raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return {"file": Path(path).name, "size_bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "sha256_lf_normalized": hashlib.sha256(normalized).hexdigest()}


def compare_sequences(primary: pd.DataFrame, primary_target: str, channels: list[str],
                      other: pd.DataFrame, other_target: str, other_channels: list[str],
                      label_offset: int = 0) -> dict:
    """Compare values row by row, never sort or merge by label.

    label_offset=1 is ONLY a comparison against the alternate 1/2 encoding.
    It does not change either source file. P/P7 is an explicit comparison alias.
    """
    a_map = {canonical_channel(c): c for c in channels}
    b_map = {canonical_channel(c): c for c in other_channels}
    result = {"primary_rows": len(primary), "comparison_rows": len(other),
              "comparison_label_offset": label_offset, "channel_alias": "P -> P7 (comparison only)",
              "schema_compatible": (len(a_map) == len(channels) == 14 and len(b_map) == len(other_channels) == 14
                                    and set(a_map) == set(b_map) == set(EXPECTED)),
              "row_order_and_values_match": False}
    if not result["schema_compatible"] or len(primary) != len(other):
        return result
    x = primary[[a_map[c] for c in EXPECTED]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    z = other[[b_map[c] for c in EXPECTED]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    ya = pd.to_numeric(primary[primary_target], errors="coerce").to_numpy(float)
    yb = pd.to_numeric(other[other_target], errors="coerce").to_numpy(float) - label_offset
    exact = (x == z).all(axis=1) & np.isfinite(x).all(axis=1) & np.isfinite(z).all(axis=1)
    close = np.isclose(x, z, atol=1e-8, rtol=0).all(axis=1) & np.isfinite(x).all(axis=1) & np.isfinite(z).all(axis=1)
    label_match = (ya == yb) & np.isfinite(ya) & np.isfinite(yb)
    result.update({"exact_feature_mismatch_rows": int((~exact).sum()),
                   "feature_mismatch_rows_atol_1e_8": int((~close).sum()),
                   "label_mismatch_rows": int((~label_match).sum()),
                   "row_order_and_values_match": bool((exact & label_match).all()),
                   "row_order_match_atol_1e_8": bool((close & label_match).all())})
    return result


def extreme_audit(X: pd.DataFrame, y: pd.Series, threshold: float = 100000.):
    """Magnitude screen is analyst-selected and not a physiological artifact rule."""
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Extreme threshold must be positive and finite.")
    arr = X.to_numpy(float)
    flag = np.abs(arr) > threshold
    mask = flag.any(axis=1)
    details = [{"sample_index": int(i), "channel": X.columns[j], "raw_value": float(arr[i, j]),
                "eye_state": int(y.iloc[i])} for i, j in zip(*np.where(flag))]
    detail = pd.DataFrame(details, columns=["sample_index", "channel", "raw_value", "eye_state"])
    counts = []
    for t in sorted({50000., 100000., 200000., 500000., float(threshold)}):
        f = np.abs(arr) > t
        counts.append({"abs_value_gt": t, "flagged_cells": int(f.sum()), "flagged_rows": int(f.any(1).sum()),
                       "flagged_rows_pct": 100 * f.any(1).mean()})
    return mask, detail, pd.DataFrame(counts)


def correlation_sensitivity(X: pd.DataFrame, flagged: np.ndarray):
    """Exclude flagged rows for a sensitivity calculation, not from the actual dataset."""
    subset = X.iloc[~np.asarray(flagged, dtype=bool)]
    matrices = {f"{method}_{name}": data.corr(method=method)
                for method in ("pearson", "spearman")
                for name, data in (("raw", X), ("sensitivity", subset))}
    rows = []
    for a, b in combinations(X.columns, 2):
        row = {"channel_a": a, "channel_b": b, "n_raw": len(X), "n_sensitivity": len(subset)}
        for method in ("pearson", "spearman"):
            r0 = matrices[f"{method}_raw"].loc[a, b]
            r1 = matrices[f"{method}_sensitivity"].loc[a, b]
            row.update({f"{method}_raw": r0, f"{method}_sensitivity": r1,
                        f"{method}_delta": r1 - r0, f"{method}_abs_delta": abs(r1 - r0)})
        rows.append(row)
    return pd.DataFrame(rows).sort_values("pearson_abs_delta", ascending=False), matrices


def _columnwise_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) < 2:
        return np.full(a.shape[1], np.nan)
    da, db = a - a.mean(axis=0), b - b.mean(axis=0)
    denom = np.sqrt(np.sum(da * da, axis=0) * np.sum(db * db, axis=0))
    return np.divide(np.sum(da * db, axis=0), denom,
                     out=np.full(a.shape[1], np.nan), where=denom > 0)


def lagged_correlations(X: pd.DataFrame, y: pd.Series, flagged: np.ndarray, max_lag: int = 256) -> pd.DataFrame:
    """Pairwise Pearson correlation X[t-k], X[t]; no compression of time after masking."""
    if max_lag < 1:
        raise ValueError("max_lag must be positive")
    arr = X.to_numpy(float)
    yy = y.to_numpy(float)[:, None]
    rows = []
    n = len(X)
    for lag in range(1, min(max_lag, n - 2) + 1):
        valid_pair = ~(flagged[:-lag] | flagged[lag:])
        raw = _columnwise_corr(arr[:-lag], arr[lag:])
        sens = _columnwise_corr(arr[:-lag][valid_pair], arr[lag:][valid_pair])
        for j, c in enumerate(X.columns):
            rows.append({"channel": c, "lag_samples": lag, "raw_r": raw[j], "sensitivity_r": sens[j],
                         "n_pairs_raw": n-lag, "n_pairs_sensitivity": int(valid_pair.sum())})
        rows.append({"channel": "eye_state", "lag_samples": lag, "raw_r": _columnwise_corr(yy[:-lag], yy[lag:])[0],
                     "sensitivity_r": np.nan, "n_pairs_raw": n-lag, "n_pairs_sensitivity": 0})
    return pd.DataFrame(rows, columns=["channel", "lag_samples", "raw_r", "sensitivity_r", "n_pairs_raw", "n_pairs_sensitivity"])


def transition_analysis(X: pd.DataFrame, y: pd.Series, flagged: np.ndarray, w: int = 50):
    """Describe both transition directions using complete, label-isolated windows.

    Window [-w,+w] includes the first sample of the new state at offset zero.
    Subtract each event's pre-transition median, divide by full-record 1.4826*MAD.
    IQR bands describe spread across events, NOT a confidence interval.
    Windows can share samples; no independent-event or causal claim is made.
    """
    if w < 1:
        raise ValueError("Transition window must be positive.")
    arr, yy = X.to_numpy(float), y.to_numpy(int)
    event_idx = np.flatnonzero(yy[1:] != yy[:-1]) + 1
    event_rows = []
    for i in event_idx:
        old, new = int(yy[i-1]), int(yy[i])
        complete = i-w >= 0 and i+w < len(yy)
        isolated = bool(complete and np.all(yy[i-w:i] == old) and np.all(yy[i:i+w+1] == new))
        event_rows.append({"sample_index": int(i), "from_state": old, "to_state": new,
                           "direction": f"{old}->{new}", "complete_window": bool(complete), "isolated_window": isolated,
                           "exclusion_reason": "" if isolated else ("record_edge" if not complete else "another_transition_in_window"),
                           "extreme_rows_in_window": int(flagged[i-w:i+w+1].sum()) if complete else np.nan})
    events = pd.DataFrame(event_rows, columns=["sample_index", "from_state", "to_state", "direction", "complete_window",
                                               "isolated_window", "exclusion_reason", "extreme_rows_in_window"])
    med = np.median(arr, axis=0)
    scale = 1.4826 * np.median(np.abs(arr-med), axis=0)
    scale = np.where(scale > 0, scale, np.nan)
    profiles, deltas, summaries = [], [], []
    for old, new in DIRECTIONS:
        direction = f"{old}->{new}"
        es = events.loc[(events.direction == direction) & events.isolated_window.astype(bool), "sample_index"].to_numpy(int)
        if not len(es):
            continue
        windows = np.stack([arr[i-w:i+w+1] for i in es])
        baseline = np.median(windows[:, :w, :], axis=1)
        centered = (windows-baseline[:, None, :])/scale[None, None, :]
        shifts = (np.median(windows[:, w:, :], axis=1)-baseline)/scale[None, :]
        for j, channel in enumerate(X.columns):
            if not np.isfinite(scale[j]):
                continue
            lo, mid, hi = np.quantile(centered[:, :, j], [.25, .5, .75], axis=0)
            for offset, q1, m, q3 in zip(range(-w, w+1), lo, mid, hi):
                profiles.append({"direction": direction, "channel": channel, "relative_sample": offset,
                                 "q25": q1, "median": m, "q75": q3, "n_events": len(es)})
            for i, v in zip(es, shifts[:, j]):
                deltas.append({"sample_index": int(i), "direction": direction, "channel": channel,
                               "post_minus_pre_median_robust_units": v})
            q1, m, q3 = np.quantile(shifts[:, j], [.25, .5, .75])
            summaries.append({"direction": direction, "channel": channel, "n_events": len(es),
                              "median_shift": m, "q25_shift": q1, "q75_shift": q3, "record_mad_scale": scale[j]})
    return (events,
            pd.DataFrame(profiles, columns=["direction", "channel", "relative_sample", "q25", "median", "q75", "n_events"]),
            pd.DataFrame(deltas, columns=["sample_index", "direction", "channel", "post_minus_pre_median_robust_units"]),
            pd.DataFrame(summaries, columns=["direction", "channel", "n_events", "median_shift", "q25_shift", "q75_shift", "record_mad_scale"]))


def _save(fig, path: Path, dpi: int):
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_correlation(pairs, matrices, path, dpi):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), gridspec_kw={"width_ratios": [1, 1, 1.15]}, layout="constrained")
    for ax, key, title in zip(axes[:2], ["pearson_raw", "pearson_sensitivity"], ["Full record", "Flagged rows excluded (sensitivity)"]):
        m = matrices[key]
        im = ax.imshow(m, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(range(len(m)), m.columns, rotation=90, fontsize=8)
        ax.set_yticks(range(len(m)), m.index, fontsize=8)
        ax.set_title(title)
    fig.colorbar(im, ax=list(axes[:2]), shrink=.75, label="Pearson r")
    ax = axes[2]
    top = pairs.head(6).iloc[::-1]
    p = np.arange(len(top))
    ax.barh(p-.18, top.pearson_raw, .34, color="#8C9BA5", label="Raw")
    ax.barh(p+.18, top.pearson_sensitivity, .34, color="#0072B2", label="Sensitivity")
    ax.set_yticks(p, top.channel_a + " / " + top.channel_b)
    ax.set_xlim(-1.05, 1.05); ax.axvline(0, color="gray", lw=.7)
    ax.set_title("Largest absolute changes"); ax.set_xlabel("Pearson r"); ax.legend(loc="lower right")
    fig.suptitle("Fig 7. Correlation sensitivity to high-magnitude observations", fontweight="bold")
    _save(fig, path, dpi)


def plot_lags(lags, channels, path, dpi):
    chosen = [c for c in channels if c in set(lags.channel)][:4]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True, layout="constrained")
    for ax, ch in zip(axes.flat, chosen):
        v = lags.loc[lags.channel == ch]
        ax.plot(v.lag_samples, v.raw_r, color="#8C9BA5", label="Raw")
        ax.plot(v.lag_samples, v.sensitivity_r, color="#0072B2", label="Sensitivity")
        ax.set_title(ch); ax.axhline(0, color="gray", lw=.6); ax.set_ylim(-1.05, 1.05); ax.grid(alpha=.2)
        ax.set_xlabel("Lag (samples)"); ax.set_ylabel("Lagged Pearson r")
    for ax in list(axes.flat)[len(chosen):]: ax.axis("off")
    if chosen: axes.flat[0].legend()
    fig.suptitle("Fig 8. Temporal dependence, preserving original sample spacing", fontweight="bold")
    _save(fig, path, dpi)


def plot_transitions(profiles, channels, path, dpi, w):
    chosen = list(channels)[:4]
    fig, axes = plt.subplots(max(len(chosen), 1), 2, figsize=(11, 2.5*max(len(chosen), 1)),
                             squeeze=False, layout="constrained")
    for row, ch in enumerate(chosen):
        for col, direction in enumerate(("0->1", "1->0")):
            ax = axes[row, col]
            v = profiles.loc[(profiles.direction == direction)&(profiles.channel == ch)]
            color = "#D55E00" if col == 0 else "#0072B2"
            if len(v):
                ax.plot(v.relative_sample.to_numpy(), v["median"].to_numpy(), color=color, label="Median")
                ax.fill_between(v.relative_sample.to_numpy(), v.q25.to_numpy(), v.q75.to_numpy(), color=color, alpha=.22, label="IQR (descriptive)")
                ax.set_title(f"{ch}: {direction} (n={int(v.n_events.iloc[0])})")
                if row == 0: ax.legend(fontsize=8)
            else:
                ax.set_title(f"{ch}: {direction} (insufficient data)")
            ax.axvline(0, color="black", ls="--", lw=.8); ax.axhline(0, color="gray", lw=.6)
            ax.set_xlim(-w,w); ax.set_ylabel("Robust units"); ax.set_xlabel("Relative sample index")
    fig.suptitle("Fig 9. Isolated transitions: event-centered median and IQR", fontweight="bold")
    _save(fig, path, dpi)


def plot_extreme_range(X, flagged, threshold, path, dpi):
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), layout="constrained")
    q = X.quantile([0, .01, .5, .99, 1]); idx = np.arange(X.shape[1])
    for j, c in enumerate(X.columns):
        ax.plot([q.loc[0,c], q.loc[1,c]], [j,j], color="#A3ADB7", lw=1)
        ax.plot([q.loc[.01,c], q.loc[.99,c]], [j,j], color="#0072B2", lw=5)
        ax.scatter([q.loc[.5,c]], [j], color="black", s=10, zorder=3)
    ax.set_xscale("symlog", linthresh=100); ax.set_yticks(idx, X.columns); ax.invert_yaxis()
    ax.set_xlabel("Raw measurement (symlog scale; units unverified)"); ax.set_title("Min–max, central 98%, and median")
    ax.axvline(threshold, ls="--", color="#D55E00", lw=1, label=f"+{threshold:g} screen"); ax.legend(fontsize=8)
    ax2.scatter(np.flatnonzero(flagged), np.ones(flagged.sum()), color="#D55E00", s=45)
    for i in np.flatnonzero(flagged)[:15]: ax2.annotate(str(i), (i,1), xytext=(0,9), textcoords="offset points", ha="center", fontsize=8)
    ax2.set_xlim(0, max(len(X)-1,1)); ax2.set_ylim(.65,1.35); ax2.set_yticks([])
    ax2.set_xlabel("Original sample index"); ax2.set_title(f"{int(flagged.sum())} rows with |value| > {threshold:g}")
    fig.suptitle("Fig 10. Full measurement range and high-magnitude locations", fontweight="bold")
    _save(fig, path, dpi)


def _environment(root: Path):
    packages = {}
    for name in ("numpy", "pandas", "scipy", "matplotlib", "seaborn", "scikit-learn", "tabulate"):
        try: packages[name] = version(name)
        except PackageNotFoundError: packages[name] = None
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL, text=True, timeout=5).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root, stderr=subprocess.DEVNULL, text=True, timeout=5).strip())
    except (OSError, subprocess.SubprocessError): commit, dirty = None, None
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": packages,
            "git_head": commit, "working_tree_dirty": dirty}


def run_extended_eda(df, target_col, feature_cols, cfg, data_path, top_channels,
                     *, extreme_threshold=100000., max_lag=256, reference_path=None):
    """Called by existing run_phase1.py; adds numbered outputs without changing raw data."""
    from dataclasses import replace
    from src.io_utils import load_raw_dataset, resolve_schema, save_summary_table
    y = validate_binary_target(df[target_col]); validate_features(df, feature_cols)
    X = df[feature_cols].copy()
    flagged, detail, thresholds = extreme_audit(X, y, extreme_threshold)
    pairs, matrices = correlation_sensitivity(X, flagged)
    lags = lagged_correlations(X, y, flagged, max_lag)
    w = cfg.transition_window_half_width
    events, profiles, deltas, shifts = transition_analysis(X, y, flagged, w)
    tables = {"table_10_extreme_measurements": detail, "table_11_threshold_sensitivity": thresholds,
              "table_12_correlation_sensitivity": pairs, "table_13_lagged_correlations": lags,
              "table_14_transition_events": events, "table_15_transition_profiles": profiles,
              "table_16_transition_event_shifts": deltas, "table_17_transition_shift_summary": shifts}
    for name, table in tables.items():
        # Large long-form tables are CSV-only for manageable GitHub output.
        if name.startswith(("table_13", "table_15", "table_16")):
            table.to_csv(cfg.tables_dir/f"{name}.csv", index=False)
        else: save_summary_table(table, cfg.tables_dir, name)
    for key, matrix in matrices.items():
        matrix.to_csv(cfg.tables_dir/f"table_18_{key}_matrix.csv")
    plot_correlation(pairs, matrices, cfg.figures_dir/f"fig_07_correlation_sensitivity.{cfg.figure_format}", cfg.figure_dpi)
    # Pick four channels with largest absolute lag-1 sensitivity changes for descriptive plotting.
    first = lags.loc[(lags.lag_samples == 1) & (lags.channel != "eye_state")].copy()
    first["abs_delta"] = (first.raw_r-first.sensitivity_r).abs()
    lag_channels = first.sort_values("abs_delta", ascending=False).channel.head(4).tolist()
    plot_lags(lags, lag_channels, cfg.figures_dir/f"fig_08_autocorrelation.{cfg.figure_format}", cfg.figure_dpi)
    plot_transitions(profiles, top_channels, cfg.figures_dir/f"fig_09_bidirectional_transitions.{cfg.figure_format}", cfg.figure_dpi, w)
    plot_extreme_range(X, flagged, extreme_threshold, cfg.figures_dir/f"fig_10_full_range_extremes.{cfg.figure_format}", cfg.figure_dpi)
    comparisons = {}
    def compare_file(path, offset):
        other = load_raw_dataset(path)
        ot, oc, _ = resolve_schema(other, replace(cfg, target_col=None), validate_labels=False)
        return {**file_fingerprints(path), **compare_sequences(df, target_col, feature_cols, other, ot, oc, offset)}
    alt = Path(data_path).parent/"eeg-headset.csv"
    if alt.exists() and alt.resolve() != Path(data_path).resolve():
        comparisons["alternate_1_2"] = compare_file(alt, 1)
    if reference_path is not None:
        comparisons["user_supplied_reference"] = compare_file(Path(reference_path), 0)
    counts = {}
    for old,new in DIRECTIONS:
        direction = f"{old}->{new}"
        part = events.loc[events.direction == direction]
        counts[direction] = {"total": len(part), "included": int(part.isolated_window.sum()), "excluded": int((~part.isolated_window.astype(bool)).sum())}
    split_bounds = [0, int(np.floor(len(df)*cfg.train_ratio)),
                    int(np.floor(len(df)*cfg.train_ratio))+int(np.floor(len(df)*cfg.val_ratio)), len(df)]
    # This descriptive summary matches default zero-embargo splits only.
    partition_counts = []
    if cfg.embargo_samples == 0:
        for name,start,end in zip(["train","validation","test"], split_bounds, split_bounds[1:]):
            sy = y.iloc[start:end]
            partition_counts.append({"split": name, "start": start, "end_exclusive": end,
                                     "open": int((sy==0).sum()), "closed": int((sy==1).sum()),
                                     "internal_transitions": int((sy.to_numpy()[1:] != sy.to_numpy()[:-1]).sum())})
        save_summary_table(pd.DataFrame(partition_counts), cfg.tables_dir, "table_19_partition_counts")
    def records(table):
        # Convert missing values to JSON null rather than non-standard NaN.
        return json.loads(table.to_json(orient="records", double_precision=8))
    summary = {"input": file_fingerprints(Path(data_path)), "n_rows_unchanged": len(df),
               "magnitude_threshold": extreme_threshold, "flagged_rows": int(flagged.sum()),
               "flagged_indices": np.flatnonzero(flagged).astype(int).tolist(), "flagged_cells": len(detail),
               "lag_definition": "Pearson(X[t-k], X[t]); sensitivity excludes pairs touching flagged rows, without reindexing",
               "max_lag_samples": min(max_lag, len(df)-2), "transition_half_width_samples": w,
               "transition_counts": counts, "partition_counts": partition_counts, "comparisons": comparisons,
               "threshold_counts": records(thresholds),
               "largest_pearson_changes": records(pairs.head(6)),
               "lag_1_correlations": records(lags.loc[lags.lag_samples == 1]),
               "transition_shift_top_channels": records(shifts.loc[shifts.channel.isin(top_channels)]),
               "config": {"random_seed": cfg.random_seed, "train_ratio": cfg.train_ratio, "val_ratio": cfg.val_ratio,
                          "test_ratio": cfg.test_ratio, "embargo_samples": cfg.embargo_samples,
                          "clip_quantiles": list(cfg.clip_quantiles), "scaler_type": cfg.scaler_type,
                          "iqr_multiplier": cfg.iqr_multiplier, "robust_z_threshold": cfg.robust_z_threshold},
               "environment": _environment(cfg.project_root),
               "limitations": ["Magnitude screen is exploratory, not a validated artifact threshold; raw data unchanged.",
                               "Full-record EDA has seen the later partition; not an independent holdout.",
                               "Transition IQR is descriptive; events may share observations and are not independent.",
                               "Lag and transition axes are sample indices; sampling rate and measurement units unverified.",
                               "Reference sequence comparison establishes agreement only with the supplied file; check its provenance.",
                               "No new predictive performance claimed."]}
    (cfg.reports_dir/"phase1_extended_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    (cfg.reports_dir/"environment_versions.txt").write_text("\n".join(f"{k}=={v}" for k,v in summary["environment"]["packages"].items() if v)+"\n", encoding="utf-8")
    return summary

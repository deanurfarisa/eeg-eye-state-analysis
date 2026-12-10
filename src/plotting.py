"""Publication-ready, numbered figure generation for Phase 1 paper and presentation."""

from __future__ import annotations

from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA

from config import Phase1Config


def _apply_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CCCCCC",
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
        }
    )


def _save_fig(fig: plt.Figure, cfg: Phase1Config, filename_stem: str) -> Path:
    out_path = cfg.figures_dir / f"{filename_stem}.{cfg.figure_format}"
    fig.savefig(out_path, dpi=cfg.figure_dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig01_timeline_and_bouts(
    df: pd.DataFrame,
    target_col: str,
    cfg: Phase1Config,
) -> Path:
    """Fig 01: Chronological eye-state timeline (Sample Index) and bout-duration distribution."""
    _apply_style()
    y = pd.to_numeric(df[target_col], errors="raise").astype(int).to_numpy()
    idx = np.arange(len(y))

    change_idx = np.where(y[1:] != y[:-1])[0] + 1
    starts = np.r_[0, change_idx]
    ends = np.r_[change_idx, len(y)]
    lengths = ends - starts
    states = y[starts]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.2), gridspec_kw={"height_ratios": [1.0, 1.2]})

    ax1.step(idx, y, where="post", color="#222222", linewidth=1.0)
    ax1.fill_between(idx, 0, y, step="post", color=cfg.color_closed, alpha=0.25, label="Closed (1)")
    ax1.set_yticks([0, 1])
    ax1.set_yticklabels(["Open (0)", "Closed (1)"])
    ax1.set_xlabel("Sample Index (Chronological Order)")
    ax1.set_title("Fig 1A. Chronological Eye-State Sequence Across Sample Indices")
    ax1.set_xlim(0, len(y) - 1)
    ax1.legend(loc="upper right", frameon=True)

    open_bouts = lengths[states == 0]
    closed_bouts = lengths[states == 1]
    bins = np.linspace(0, max(lengths.max(), 10), 30)
    ax2.hist(open_bouts, bins=bins, alpha=0.65, color=cfg.color_open, label=f"Open (0) bouts (n={len(open_bouts)})")
    ax2.hist(closed_bouts, bins=bins, alpha=0.65, color=cfg.color_closed, label=f"Closed (1) bouts (n={len(closed_bouts)})")
    ax2.set_xlabel("Bout Duration (Samples)")
    ax2.set_ylabel("Number of Bouts")
    ax2.set_title("Fig 1B. Eye-State Bout Duration Distribution")
    ax2.legend(frameon=True)

    fig.tight_layout()
    return _save_fig(fig, cfg, "fig_01_eye_state_timeline_and_bouts")


def plot_fig02_channel_distributions(
    df: pd.DataFrame,
    feature_cols: List[str],
    cfg: Phase1Config,
) -> Path:
    """Fig 02: Grid of raw EEG channel histograms (clipped to [p01, p99] view with full-range note)."""
    _apply_style()
    n_ch = len(feature_cols)
    ncols = 4
    nrows = int(np.ceil(n_ch / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 2.8 * nrows))
    axes_flat = np.ravel(axes)

    for i, col in enumerate(feature_cols):
        ax = axes_flat[i]
        s = df[col].dropna()
        lo, hi = s.quantile(0.01), s.quantile(0.99)
        core = s[(s >= lo) & (s <= hi)]
        ax.hist(core, bins=40, color="#4C72B0", alpha=0.8, edgecolor="white", linewidth=0.3)
        ax.set_title(f"{col} (1st–99th pct view)", fontsize=10)
        ax.set_xlabel("Raw Value")
        ax.set_ylabel("Count")

    for j in range(n_ch, len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle("Fig 2. Raw EEG Channel Distributions (1st–99th Percentile Display Window)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    return _save_fig(fig, cfg, "fig_02_channel_distributions_raw")


def plot_fig03_boxplots_by_state(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: List[str],
    cfg: Phase1Config,
) -> Path:
    """Fig 03: Stratified boxplots (Open 0 vs Closed 1) suppressing extreme fliers for IQR readability."""
    _apply_style()
    n_ch = len(feature_cols)
    ncols = 4
    nrows = int(np.ceil(n_ch / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 2.8 * nrows))
    axes_flat = np.ravel(axes)

    plot_df = df[feature_cols + [target_col]].copy()
    plot_df[target_col] = pd.to_numeric(plot_df[target_col], errors="raise").astype(int)

    for i, col in enumerate(feature_cols):
        ax = axes_flat[i]
        sns.boxplot(
            data=plot_df,
            x=target_col,
            y=col,
            hue=target_col,
            palette={0: cfg.color_open, 1: cfg.color_closed},
            showfliers=False,
            legend=False,
            ax=ax,
        )
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Open (0)", "Closed (1)"])
        ax.set_xlabel("")
        ax.set_title(col, fontsize=10)

    for j in range(n_ch, len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle("Fig 3. EEG Channel Distributions by Eye State (Outlier Fliers Hidden for IQR Clarity)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    return _save_fig(fig, cfg, "fig_03_channel_boxplots_by_state")


def plot_fig04_correlation_and_pca(
    spearman_corr: pd.DataFrame,
    pca: PCA,
    cfg: Phase1Config,
) -> Path:
    """Fig 04: Spearman correlation heatmap across channels + Train-only PCA scree plot."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.5), gridspec_kw={"width_ratios": [1.3, 1.0]})

    mask = np.triu(np.ones_like(spearman_corr, dtype=bool), k=1)
    sns.heatmap(
        spearman_corr,
        mask=mask,
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        linewidths=0.4,
        cbar_kws={"shrink": 0.8},
        ax=ax1,
    )
    ax1.set_title("Fig 4A. Spearman Rank Correlation Across EEG Channels")

    comps = np.arange(1, len(pca.explained_variance_ratio_) + 1)
    evr = pca.explained_variance_ratio_ * 100.0
    cum_evr = np.cumsum(evr)
    ax2.bar(comps, evr, color="#4C72B0", alpha=0.8, label="Individual PC %")
    ax2.plot(comps, cum_evr, color="#D55E00", marker="o", linewidth=2.0, label="Cumulative %")
    ax2.axhline(90.0, color="#666666", linestyle="--", linewidth=1.0, label="90% Threshold")
    ax2.set_xticks(comps)
    ax2.set_xlabel("Principal Component (Fitted on Train Split Only)")
    ax2.set_ylabel("Explained Variance (%)")
    ax2.set_ylim(0, 105)
    ax2.set_title("Fig 4B. PCA Explained Variance (Leakage-Free)")
    ax2.legend(loc="center right", frameon=True)

    fig.tight_layout()
    return _save_fig(fig, cfg, "fig_04_correlation_and_pca")


def plot_fig05_temporal_and_transitions(
    df: pd.DataFrame,
    target_col: str,
    top_channels: List[str],
    cfg: Phase1Config,
) -> Path:
    """Fig 05: Sample-index channel traces with Closed shading + transition-centered averages."""
    _apply_style()
    y = pd.to_numeric(df[target_col], errors="raise").astype(int).to_numpy()
    idx = np.arange(len(y))
    w = cfg.transition_window_half_width

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 7.2))

    # Panel A: Robustly z-scored traces for top channels across sample indices (display-only scaling)
    for k, ch in enumerate(top_channels):
        s = df[ch].to_numpy(dtype=float)
        med = np.nanmedian(s)
        mad = np.nanmedian(np.abs(s - med))
        z = (s - med) / (1.4826 * mad) if mad > 0 else (s - med)
        z_clipped = np.clip(z, -6, 6)
        ax1.plot(idx, z_clipped + k * 4.5, linewidth=0.7, label=ch)

    # Shade Closed (1) regions
    in_closed = False
    start_c = 0
    for i, val in enumerate(y):
        if val == 1 and not in_closed:
            in_closed = True
            start_c = i
        elif val == 0 and in_closed:
            ax1.axvspan(start_c, i, color=cfg.color_closed, alpha=0.12)
            in_closed = False
    if in_closed:
        ax1.axvspan(start_c, len(y) - 1, color=cfg.color_closed, alpha=0.12)

    ax1.set_xlim(0, len(y) - 1)
    ax1.set_xlabel("Sample Index (Chronological Order)")
    ax1.set_ylabel("Offset Robust Z-Score (Clipped ±6)")
    ax1.set_title("Fig 5A. Top-Effect EEG Channel Traces with Eye-Closed (1) Intervals Shaded")
    ax1.legend(loc="upper right", ncol=len(top_channels), frameon=True)

    # Panel B: Transition-centered average around 0 -> 1 transitions
    trans_01 = np.where((y[:-1] == 0) & (y[1:] == 1))[0] + 1
    valid_t = [t for t in trans_01 if (t - w >= 0) and (t + w < len(y))]
    rel_x = np.arange(-w, w + 1)

    if valid_t:
        ch_main = top_channels[0]
        s = df[ch_main].to_numpy(dtype=float)
        med = np.nanmedian(s)
        mad = np.nanmedian(np.abs(s - med))
        z = (s - med) / (1.4826 * mad) if mad > 0 else (s - med)

        windows = np.array([z[t - w : t + w + 1] for t in valid_t])
        mean_w = np.nanmean(windows, axis=0)
        se_w = np.nanstd(windows, axis=0, ddof=1) / np.sqrt(max(len(valid_t), 1))
        ax2.plot(rel_x, mean_w, color=cfg.color_closed, linewidth=2.0, label=f"{ch_main} mean (n={len(valid_t)} transitions)")
        ax2.fill_between(rel_x, mean_w - 1.96 * se_w, mean_w + 1.96 * se_w, color=cfg.color_closed, alpha=0.2, label="95% CI")
    else:
        ax2.text(0.5, 0.5, "Insufficient 0 -> 1 transitions with full ±W window", ha="center", va="center", transform=ax2.transAxes)

    ax2.axvline(0, color="#222222", linestyle="--", linewidth=1.2, label="Transition (0 -> 1)")
    ax2.set_xlabel("Relative Sample Offset from Transition (Samples)")
    ax2.set_ylabel("Robust Z-Score")
    ax2.set_title(f"Fig 5B. Transition-Centered Profile (±{w} Samples Around Open → Closed)")
    ax2.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    return _save_fig(fig, cfg, "fig_05_temporal_patterns_and_transitions")


def plot_fig06_before_after_prep(
    X_train_raw: pd.DataFrame,
    X_train_prep: pd.DataFrame,
    before_after_df: pd.DataFrame,
    cfg: Phase1Config,
) -> Path:
    """Fig 06: Before vs. After leakage-safe preparation (skewness reduction + example channel)."""
    _apply_style()
    top_skew_ch = (
        before_after_df.assign(abs_skew=before_after_df["train_raw_skew"].abs())
        .sort_values("abs_skew", ascending=False)["channel"]
        .iloc[0]
    )

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.5))

    ax1.hist(X_train_raw[top_skew_ch], bins=40, color="#888888", alpha=0.85)
    ax1.set_title(f"Before Prep: {top_skew_ch} (Train Raw)")
    ax1.set_xlabel("Raw Value")
    ax1.set_ylabel("Count")

    ax2.hist(X_train_prep[top_skew_ch], bins=40, color=cfg.color_open, alpha=0.85)
    ax2.set_title(f"After Prep: {top_skew_ch} (Clipped + Scaled)")
    ax2.set_xlabel("Prepared Value")
    ax2.set_ylabel("Count")

    y_pos = np.arange(len(before_after_df))
    ax3.barh(y_pos - 0.18, before_after_df["train_raw_skew"].abs(), height=0.35, color="#888888", label="Raw |Skew|")
    ax3.barh(y_pos + 0.18, before_after_df["train_prep_skew"].abs(), height=0.35, color=cfg.color_open, label="Prepared |Skew|")
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(before_after_df["channel"], fontsize=8)
    ax3.set_xlabel("Absolute Skewness (Train Split)")
    ax3.set_title("Skewness Reduction Across Channels")
    ax3.legend(frameon=True)

    fig.suptitle("Fig 6. Before vs. After Leakage-Safe Preparation (Fitted on Train Split Only)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_fig(fig, cfg, "fig_06_before_after_preparation")

"""Main CLI entry point for Phase 1 EEG Eye State EDA, quality checks, and leakage-safe prep."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from config import Phase1Config, UCI_REFERENCE_CONTEXT, set_global_seed
from src.eda_extended import validate_features, run_extended_eda
from src.eda_checks import (
    check_eye_state_transitions,
    check_quality_and_anomalies,
    check_schema_and_provenance,
    check_unit_and_chronology,
    compute_channel_correlations,
    compute_descriptive_stats,
)
from src.io_utils import (
    discover_dataset_file,
    get_file_provenance,
    load_raw_dataset,
    resolve_schema,
    save_summary_table,
)
from src.plotting import (
    plot_fig01_timeline_and_bouts,
    plot_fig02_channel_distributions,
    plot_fig03_boxplots_by_state,
    plot_fig04_correlation_and_pca,
    plot_fig05_temporal_and_transitions,
    plot_fig06_before_after_prep,
)
from src.prep_leakage_safe import (
    LeakageSafePreprocessor,
    compare_before_after_preparation,
    make_chronological_splits,
    run_leakage_safe_baseline_diagnostic,
    run_train_only_pca,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 1 EDA, quality checks, and leakage-safe preparation on EEG Eye State dataset."
    )
    parser.add_argument("--data-path", type=Path, default=None, help="Path to Kaggle CSV or UCI ARFF file.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for tables, figures, and reports.")
    parser.add_argument("--target-col", type=str, default=None, help="Explicit target column name if non-standard.")
    parser.add_argument("--seed", type=int, default=42, help="Fixed random seed (default: 42).")
    parser.add_argument("--skip-baseline", action="store_true", help="Skip optional baseline diagnostic check.")
    parser.add_argument("--reference-path", type=Path, default=None, help="Optional independently downloaded UCI ARFF/CSV for exact ordered comparison.")
    parser.add_argument("--extreme-threshold", type=float, default=100000., help="Exploratory magnitude screen, NOT an artifact cutoff.")
    parser.add_argument("--max-lag", type=int, default=256, help="Maximum lag in samples for descriptive temporal analysis.")
    parser.add_argument("--transition-half-width", type=int, default=50, help="Samples on each side of a transition.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Phase1Config(
        data_path=args.data_path,
        target_col=args.target_col,
        random_seed=args.seed,
    )
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir

    if args.transition_half_width < 1 or args.max_lag < 1:
        raise ValueError("Lag and transition half-width must be positive.")
    cfg.transition_window_half_width = args.transition_half_width
    set_global_seed(cfg.random_seed)
    cfg.ensure_dirs()

    # 1. Load & Provenance
    data_file = discover_dataset_file(cfg)
    provenance = get_file_provenance(data_file)
    df = load_raw_dataset(data_file)
    target_col, feature_cols, non_numeric_cols = resolve_schema(df, cfg)
    validate_features(df, feature_cols)

    # 2. Schema, Chronology, Quality, Transitions, Stats, Correlations
    schema_summary, schema_df = check_schema_and_provenance(df, target_col, feature_cols, non_numeric_cols, provenance)
    chronology_summary = check_unit_and_chronology(df, feature_cols)
    quality_summary, quality_df = check_quality_and_anomalies(df, target_col, feature_cols, cfg)
    transition_summary, bouts_summary_df = check_eye_state_transitions(df, target_col)
    desc_df = compute_descriptive_stats(df, target_col, feature_cols)
    pearson_corr, spearman_corr, high_corr_df = compute_channel_correlations(
        df, feature_cols, cfg.high_corr_threshold
    )

    # 3. Leakage-Safe Chronological Split, Prep, PCA & Diagnostic
    splits, split_summary_df = make_chronological_splits(df, target_col, feature_cols, cfg)
    prep = LeakageSafePreprocessor(clip_quantiles=cfg.clip_quantiles, scaler_type=cfg.scaler_type)
    prep.fit(splits.X_train)
    X_train_prep = prep.transform(splits.X_train)
    X_val_prep = prep.transform(splits.X_val)

    pca_model, pca_df = run_train_only_pca(X_train_prep, X_val_prep)
    before_after_df = compare_before_after_preparation(
        splits.X_train, X_train_prep, splits.X_val, X_val_prep
    )

    # 4. Save Summary Tables
    save_summary_table(schema_df, cfg.tables_dir, "table_01_schema_provenance")
    save_summary_table(quality_df, cfg.tables_dir, "table_02_data_quality_anomalies")
    save_summary_table(desc_df, cfg.tables_dir, "table_03_descriptive_stats")
    save_summary_table(bouts_summary_df, cfg.tables_dir, "table_04_eye_state_transitions")
    save_summary_table(high_corr_df, cfg.tables_dir, "table_05_channel_redundancy_pairs")
    save_summary_table(pca_df, cfg.tables_dir, "table_06_pca_variance_train_only")
    save_summary_table(split_summary_df, cfg.tables_dir, "table_07_chronological_splits")
    save_summary_table(before_after_df, cfg.tables_dir, "table_08_before_after_preparation")

    baseline_df = pd.DataFrame()
    if not args.skip_baseline:
        baseline_df = run_leakage_safe_baseline_diagnostic(splits, X_train_prep, X_val_prep, cfg.random_seed)
        save_summary_table(baseline_df, cfg.tables_dir, "table_09_leakage_safe_baseline_diagnostic")

    # 5. Generate Numbered Figures
    top_channels = (
        desc_df.assign(abs_eff=desc_df["rank_biserial_corr"].abs())
        .sort_values("abs_eff", ascending=False)["channel"]
        .head(cfg.top_channels_to_plot)
        .tolist()
    )
    plot_fig01_timeline_and_bouts(df, target_col, cfg)
    plot_fig02_channel_distributions(df, feature_cols, cfg)
    plot_fig03_boxplots_by_state(df, target_col, feature_cols, cfg)
    plot_fig04_correlation_and_pca(spearman_corr, pca_model, cfg)
    plot_fig05_temporal_and_transitions(df, target_col, top_channels, cfg)
    plot_fig06_before_after_prep(splits.X_train, X_train_prep, before_after_df, cfg)

    # 6. Additional descriptive EDA (raw data preserved)
    extended_summary = run_extended_eda(
        df, target_col, feature_cols, cfg, data_file, top_channels,
        extreme_threshold=args.extreme_threshold, max_lag=args.max_lag,
        reference_path=args.reference_path,
    )

    # 7. Write Structured JSON Report
    full_report = {
        "uci_reference_context": UCI_REFERENCE_CONTEXT,
        "schema_and_provenance": schema_summary,
        "unit_and_chronology": chronology_summary,
        "quality_and_anomalies": quality_summary,
        "eye_state_transitions": transition_summary,
        "top_effect_channels_by_rank_biserial": top_channels,
        "baseline_diagnostic": baseline_df.to_dict(orient="records") if not baseline_df.empty else [],
        "extended_eda": extended_summary,
    }
    report_path = cfg.reports_dir / "phase1_summary.json"
    report_path.write_text(json.dumps(full_report, indent=2), encoding="utf-8")

    print(f"[DONE] Phase 1 complete. Outputs saved under: {cfg.output_dir.resolve()}")
    print(f"       Summary JSON: {report_path.resolve()}")


if __name__ == "__main__":
    main()

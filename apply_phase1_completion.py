"""Install targeted Phase 1 improvements into the audited GitHub project.

Run from extracted repository root. Preflight all anchors before writing;
original files are backed up, no raw data or old outputs are modified.
"""
from pathlib import Path
import argparse
import shutil
import sys

ROOT = Path(__file__).resolve().parent
BACKUP_NAME = ".phase1_completion_backup"

PATCHES = {
    "run_phase1.py": [
        ("from src.eda_checks import (", "from src.eda_extended import validate_features, run_extended_eda\nfrom src.eda_checks import ("),
        ('    parser.add_argument("--skip-baseline", action="store_true", help="Skip optional baseline diagnostic check.")',
         '    parser.add_argument("--skip-baseline", action="store_true", help="Skip optional baseline diagnostic check.")\n'
         '    parser.add_argument("--reference-path", type=Path, default=None, help="Optional independently downloaded UCI ARFF/CSV for exact ordered comparison.")\n'
         '    parser.add_argument("--extreme-threshold", type=float, default=100000., help="Exploratory magnitude screen, NOT an artifact cutoff.")\n'
         '    parser.add_argument("--max-lag", type=int, default=256, help="Maximum lag in samples for descriptive temporal analysis.")\n'
         '    parser.add_argument("--transition-half-width", type=int, default=50, help="Samples on each side of a transition.")'),
        ("    set_global_seed(cfg.random_seed)",
         '    if args.transition_half_width < 1 or args.max_lag < 1:\n'
         '        raise ValueError("Lag and transition half-width must be positive.")\n'
         '    cfg.transition_window_half_width = args.transition_half_width\n'
         '    set_global_seed(cfg.random_seed)'),
        ("    target_col, feature_cols, non_numeric_cols = resolve_schema(df, cfg)",
         "    target_col, feature_cols, non_numeric_cols = resolve_schema(df, cfg)\n"
         "    validate_features(df, feature_cols)"),
        ("    # 6. Write Structured JSON Report", 
         "    # 6. Additional descriptive EDA (raw data preserved)\n"
         "    extended_summary = run_extended_eda(\n"
         "        df, target_col, feature_cols, cfg, data_file, top_channels,\n"
         "        extreme_threshold=args.extreme_threshold, max_lag=args.max_lag,\n"
         "        reference_path=args.reference_path,\n"
         "    )\n\n"
         "    # 7. Write Structured JSON Report"),
        ('        "baseline_diagnostic": baseline_df.to_dict(orient="records") if not baseline_df.empty else [],',
         '        "baseline_diagnostic": baseline_df.to_dict(orient="records") if not baseline_df.empty else [],\n'
         '        "extended_eda": extended_summary,'),
    ],
    "src/io_utils.py": [
        ("    cfg: Phase1Config,\n) -> Tuple[str, List[str], List[str]]:",
         "    cfg: Phase1Config,\n    *, validate_labels: bool = True,\n) -> Tuple[str, List[str], List[str]]:"),
        ("        if unique_vals.issubset({0, 1}):", "        if unique_vals == {0, 1}:"),
        ("    feature_cols = [c for c in cols if c != target_col]",
         "    if validate_labels:\n"
         "        from src.eda_extended import validate_binary_target\n"
         "        df[target_col] = validate_binary_target(df[target_col])\n\n"
         "    feature_cols = [c for c in cols if c != target_col]"),
    ],
    "src/eda_checks.py": [
        ("        valid = s.dropna()", "        valid = s[np.isfinite(s.to_numpy(dtype=float))]"),
        ("        consecutive_equal = int((valid.diff() == 0).sum())",
         "        # Do not bridge missing/nonfinite observations when counting adjacent repeats.\n"
         "        consecutive_equal = int((s.where(np.isfinite(s)).diff() == 0).sum())"),
        ('                "mannwhitney_p": float(p_val),',
         '                # Naive p-value assumes independent observations; exploratory only.\n'
         '                "mannwhitney_p_naive_independence": float(p_val),'),
    ],
    "src/plotting.py": [
        ('    """Fig 05: Sample-index channel traces with Closed shading + transition-centered averages."""',
         '    """Fig 05: Sample-index traces plus an exploratory 0->1 median/IQR profile."""'),
        ("    # Panel B: Transition-centered average around 0 -> 1 transitions", 
         "    # Panel B: Descriptive median/IQR around isolated 0 -> 1 transitions"),
        ("    valid_t = [t for t in trans_01 if (t - w >= 0) and (t + w < len(y))]",
         "    valid_t = [t for t in trans_01 if (t - w >= 0) and (t + w < len(y))\n"
         "               and np.all(y[t-w:t] == 0) and np.all(y[t:t+w+1] == 1)]"),
        ('''        mean_w = np.nanmean(windows, axis=0)
        se_w = np.nanstd(windows, axis=0, ddof=1) / np.sqrt(max(len(valid_t), 1))
        ax2.plot(rel_x, mean_w, color=cfg.color_closed, linewidth=2.0, label=f"{ch_main} mean (n={len(valid_t)} transitions)")
        ax2.fill_between(rel_x, mean_w - 1.96 * se_w, mean_w + 1.96 * se_w, color=cfg.color_closed, alpha=0.2, label="95% CI")''',
         '''        q1_w, median_w, q3_w = np.nanquantile(windows, [0.25, 0.5, 0.75], axis=0)
        ax2.plot(rel_x, median_w, color=cfg.color_closed, linewidth=2.0, label=f"{ch_main} median (n={len(valid_t)} transitions)")
        ax2.fill_between(rel_x, q1_w, q3_w, color=cfg.color_closed, alpha=0.2, label="IQR (descriptive)")'''),
    ],
    "src/prep_leakage_safe.py": [
        ("from sklearn.decomposition import PCA", "from sklearn.decomposition import PCA\nfrom sklearn.dummy import DummyClassifier"),
        ("from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score",
         "from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score"),
        ("    configs = [\n", "    configs = [\n"
         '        ("DummyClassifier (Train prior)", DummyClassifier(strategy="prior"), splits.X_train, splits.X_val),\n'),
        ('                "val_balanced_accuracy": round(float(balanced_accuracy_score(splits.y_val, preds)), 4),',
         '                "val_accuracy": round(float(accuracy_score(splits.y_val, preds)), 4),\n'
         '                "val_balanced_accuracy": round(float(balanced_accuracy_score(splits.y_val, preds)), 4),'),
    ],
    "requirements.txt": [
        ("seaborn>=0.12.0", "seaborn>=0.13.0"),
        ("scikit-learn>=1.3.0", "scikit-learn>=1.3.0\ntabulate>=0.9.0"),
    ],
    "README.md": [
        ("python run_phase1.py --data-path data/raw/eeg-headset.csv", 
         "python run_phase1.py --data-path data/raw/eeg-headset-01.csv --output-dir outputs/phase1_complete"),
        ("PCA loadings are fitted **strictly on the training split** before transforming validation or test splits.",
         "PCA loadings are fitted **strictly on the training split** before transforming validation (and any future test) features. The full-record EDA has already inspected the later data; it is not an untouched independent holdout."),
        ("- **Audit Trail:** Share `outputs/reports/phase1_summary.json` and `outputs/tables/*.md` when reviewing empirical findings for Phase 2 modeling.",
         "- **Audit Trail:** Share the run's `reports/phase1_summary.json`, `reports/phase1_extended_summary.json`, and summary tables.\n\n"
         "## 9. Phase 1 completion: quality and temporal sensitivity\n\n"
         "- **Correct input:** `data/raw/eeg-headset-01.csv` uses 0/1. The other CSV stores the same EEG sequence with target encoding 1/2; strict target validation prevents accidental use. The raw files are not edited.\n"
         "- **Additional outputs:** Tables 10–19 and Figures 7–10 cover high-magnitude observations, threshold sensitivity, all-pair Pearson/Spearman sensitivity, lagged correlations, two-direction transition profiles, full ranges, and partition counts. See [PHASE1_COMPLETION.md](PHASE1_COMPLETION.md).\n"
         "- **Interpretation:** A magnitude screen is exploratory, not a clinical artifact threshold. No raw samples are removed; sensitivity calculations alone exclude flagged rows or pairs. Mann–Whitney p-values assume independent observations and are not confirmatory for these temporally dependent samples. Transition bands show median/IQR, not confidence intervals.\n"
         "- **Reference comparison:** Obtain the official ARFF from UCI (link above) and supply `--reference-path` to test row-by-row agreement. The P/P7 alias is used for comparison only; a match is evidence of agreement with that specific supplied source.\n"
         "- **Reproducibility:** The new report records input SHA-256, LF-normalized SHA-256, configuration, package versions and Git commit. Run `python -m pip freeze > environment_lock.txt` in the project virtual environment.\n"
         "- **Purpose:** This phase is descriptive EDA for the final data science assignment. The optional validation-only model diagnostic is not the main deliverable and does not establish generalization.\n"),
    ],
}


def prepare(root: Path) -> dict[str, str]:
    if not (root / "src/eda_extended.py").is_file():
        raise RuntimeError("Missing src/eda_extended.py. Extract the entire ZIP into the repository root.")
    if (root / "run_phase1.py").exists() and "extended_summary = run_extended_eda(" in (root/"run_phase1.py").read_text(encoding="utf-8"):
        raise RuntimeError("Extension already installed. No files changed; run run_phase1.py instead.")
    planned = {}
    for name, edits in PATCHES.items():
        path = root / name
        if not path.is_file():
            raise RuntimeError(f"Missing {name}; extract into the original repository root.")
        text = path.read_text(encoding="utf-8")
        for old, new in edits:
            if text.count(old) != 1:
                raise RuntimeError(f"Preflight failed in {name}: expected exactly one original anchor: {old[:100]!r}. "
                                   "Your source may have changed; no existing file was modified.")
            text = text.replace(old, new, 1)
        if name.endswith(".py"):
            compile(text, name, "exec")
        planned[name] = text
    ignore = root/".gitignore"
    old = ignore.read_text(encoding="utf-8") if ignore.exists() else ""
    additions = [".venv/", "venv/", "__pycache__/", "*.py[cod]", ".pytest_cache/", ".env", ".phase1_completion_backup/", ".vscode/"]
    planned[".gitignore"] = old.rstrip()+"\n"+"\n".join(x for x in additions if x not in old.splitlines())+"\n"
    return planned


def install(root: Path, dry_run: bool = False) -> None:
    planned = prepare(root)
    print("Preflight OK. Files to update:")
    for name in planned: print("  "+name)
    if dry_run:
        print("Dry run only; nothing modified.")
        return
    backup = root/BACKUP_NAME
    if backup.exists():
        raise RuntimeError(f"Backup directory already exists: {backup}. Keep it and inspect before reinstalling.")
    backup.mkdir()
    # Backup existing source bytes (including original line endings), then apply.
    for name in planned:
        src = root/name
        if src.exists():
            dst = backup/name; dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    changed = []
    try:
        for name, text in planned.items():
            path = root/name
            changed.append(name)
            path.write_text(text, encoding="utf-8", newline="\n")
    except Exception:
        for name in changed:
            path, src = root/name, backup/name
            if src.exists(): shutil.copy2(src, path)
            elif path.exists(): path.unlink()
        raise
    print(f"Installed. Original files backed up in {BACKUP_NAME}/. Raw files and existing outputs unchanged.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true", help="Validate original files without changing them.")
    args = p.parse_args()
    try: install(ROOT, args.dry_run)
    except Exception as exc:
        print(f"[STOP] {exc}", file=sys.stderr); sys.exit(1)

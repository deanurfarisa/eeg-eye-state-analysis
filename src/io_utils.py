"""Data loading, provenance checksums, schema discovery, and table export utilities."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from scipy.io import arff

from config import Phase1Config


def compute_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hex digest of a dataset file for version/provenance tracking."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def discover_dataset_file(cfg: Phase1Config) -> Path:
    """Locate the dataset file from explicit path or data/raw/ directory."""
    if cfg.data_path is not None:
        p = Path(cfg.data_path)
        if not p.exists():
            raise FileNotFoundError(f"Specified dataset path does not exist: {p}")
        return p

    raw_dir = cfg.project_root / "data" / "raw"
    if not raw_dir.exists():
        raise FileNotFoundError(
            f"No --data-path provided and default directory not found: {raw_dir}. "
            "Place the Kaggle CSV/ARFF file in data/raw/ or pass --data-path."
        )

    candidates = sorted(
        [p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in {".csv", ".arff"}]
    )
    if not candidates:
        raise FileNotFoundError(
            f"No .csv or .arff files found in {raw_dir}. "
            "Download the dataset from Kaggle and place it in data/raw/."
        )
    if len(candidates) > 1:
        raise RuntimeError(
            f"Multiple dataset files found in {raw_dir}: {[c.name for c in candidates]}. "
            "Pass --data-path explicitly to avoid ambiguity."
        )
    return candidates[0]


def load_raw_dataset(file_path: Path) -> pd.DataFrame:
    """Load CSV or ARFF dataset into a DataFrame preserving original row order."""
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(file_path)
    elif suffix == ".arff":
        raw_data, _meta = arff.loadarff(file_path)
        df = pd.DataFrame(raw_data)
        for col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].apply(
                    lambda v: v.decode("utf-8") if isinstance(v, (bytes, bytearray)) else v
                )
    else:
        raise ValueError(f"Unsupported file extension '{suffix}'. Expected .csv or .arff.")
    return df


def resolve_schema(
    df: pd.DataFrame,
    cfg: Phase1Config,
    *, validate_labels: bool = True,
) -> Tuple[str, List[str], List[str]]:
    """Identify target column, numeric EEG feature columns, and any non-feature columns."""
    cols = list(df.columns)
    target_col = cfg.target_col

    if target_col is None:
        lower_map = {c.lower(): c for c in cols}
        for cand in cfg.target_col_candidates:
            if cand in cols:
                target_col = cand
                break
            if cand.lower() in lower_map:
                target_col = lower_map[cand.lower()]
                break

    if target_col is None:
        # Fallback: check last column if binary
        last_col = cols[-1]
        unique_vals = set(pd.to_numeric(df[last_col], errors="coerce").dropna().unique())
        if unique_vals == {0, 1}:
            target_col = last_col
        else:
            raise ValueError(
                f"Could not auto-detect binary target column from {cols}. "
                "Specify --target-col explicitly."
            )

    if target_col not in cols:
        raise ValueError(f"Target column '{target_col}' not found in dataset columns: {cols}")

    if validate_labels:
        from src.eda_extended import validate_binary_target
        df[target_col] = validate_binary_target(df[target_col])

    feature_cols = [c for c in cols if c != target_col]
    extra_non_numeric: List[str] = []
    numeric_features: List[str] = []
    for c in feature_cols:
        if pd.api.types.is_numeric_dtype(df[c]):
            numeric_features.append(c)
        else:
            coerced = pd.to_numeric(df[c], errors="coerce")
            if coerced.notna().sum() > 0:
                df[c] = coerced
                numeric_features.append(c)
            else:
                extra_non_numeric.append(c)

    return target_col, numeric_features, extra_non_numeric


def get_file_provenance(file_path: Path) -> Dict[str, Any]:
    """Collect verifiable local file provenance metadata."""
    stat = file_path.stat()
    return {
        "file_name": file_path.name,
        "file_path": str(file_path.resolve()),
        "file_size_bytes": stat.st_size,
        "sha256": compute_sha256(file_path),
        "modified_utc": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
    }


def save_summary_table(
    df_table: pd.DataFrame,
    tables_dir: Path,
    filename_stem: str,
    index: bool = False,
) -> Path:
    """Save a summary table as CSV (and Markdown companion for quick paper/PPT reference)."""
    csv_path = tables_dir / f"{filename_stem}.csv"
    df_table.to_csv(csv_path, index=index)

    md_path = tables_dir / f"{filename_stem}.md"
    try:
        md_text = df_table.to_markdown(index=index)
    except Exception:
        md_text = df_table.to_string(index=index)
    md_path.write_text(md_text + "\n", encoding="utf-8")
    return csv_path

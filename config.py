"""Configuration and reproducibility settings for Phase 1 EEG Eye State pipeline."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple

import numpy as np


RANDOM_SEED: int = 42


def set_global_seed(seed: int = RANDOM_SEED) -> None:
    """Fix random seeds across Python, NumPy, and environment hash seed."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


# Documented UCI / Kaggle reference context (strictly unverified until checked on local file)
UCI_REFERENCE_CONTEXT = {
    "source_name": "UCI Machine Learning Repository: EEG Eye State (Roesler, 2013)",
    "kaggle_mirror": "https://www.kaggle.com/datasets/ppb00x/eeg-neuroheadset",
    "uci_doi": "https://doi.org/10.24432/C57G7J",
    "documented_observations": 14980,
    "documented_eeg_channels": 14,
    "documented_duration_seconds": 117.0,
    "documented_target_mapping": {0: "eye-open", 1: "eye-closed"},
    "documented_order": "chronological (first measured value at top)",
}


@dataclass
class Phase1Config:
    """Central configuration for Phase 1 EDA, quality checks, and leakage-safe prep."""

    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parent)
    data_path: Optional[Path] = None
    output_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent / "outputs")

    # Target & schema discovery
    target_col: Optional[str] = None
    target_col_candidates: Tuple[str, ...] = (
        "eyeDetection",
        "eye_state",
        "eyeState",
        "eye",
        "target",
        "label",
        "class",
    )

    # Reproducibility
    random_seed: int = RANDOM_SEED

    # Chronological split ratios (contiguous blocks, no shuffling)
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    embargo_samples: int = 0  # Optional gap between splits if windowing is applied

    # Outlier / extreme-value flagging thresholds (diagnostic only, not auto-deletion)
    iqr_multiplier: float = 1.5
    robust_z_threshold: float = 5.0
    high_corr_threshold: float = 0.85

    # Leakage-safe preparation parameters (fitted strictly on Train split)
    clip_quantiles: Tuple[float, float] = (0.005, 0.995)
    scaler_type: str = "robust"  # "robust" or "standard"

    # Temporal / transition-centered analysis (in sample indices)
    transition_window_half_width: int = 50
    top_channels_to_plot: int = 4

    # Figure export settings
    figure_dpi: int = 300
    figure_format: str = "png"
    color_open: str = "#0072B2"    # Colorblind-safe blue for 0 (eye-open)
    color_closed: str = "#D55E00"  # Colorblind-safe vermilion for 1 (eye-closed)

    @property
    def figures_dir(self) -> Path:
        return self.output_dir / "figures"

    @property
    def tables_dir(self) -> Path:
        return self.output_dir / "tables"

    @property
    def reports_dir(self) -> Path:
        return self.output_dir / "reports"

    def ensure_dirs(self) -> None:
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        self.tables_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

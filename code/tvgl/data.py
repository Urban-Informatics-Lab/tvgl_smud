"""
Data loading, empirical covariance computation, and synthetic data generation.
"""

from __future__ import annotations

import datetime
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


def load_csv_data(
    filename: str | Path,
    has_header: bool = True,
    has_date_column: bool = True,
) -> tuple[NDArray[np.float64], list[str] | None, list[str] | None]:
    """Load time-series data from a CSV file.

    - Lines containing '#' are treated as comment/header lines
    - Feature names are extracted from the first comment line if present
    - All other lines are treated as data rows

    Args:
        filename: Path to CSV file.
        has_header: Whether to extract feature names from comment lines.
        has_date_column: Whether the first column contains dates/timestamps.

    Returns:
        Tuple of (data_matrix, feature_names, dates).
        data_matrix: 2D array of shape (T, n) with T timesteps and n variables.
        feature_names: List of variable names (or None if no header).
        dates: List of date strings (or None if no date column).
    """
    filename = Path(filename)
    feature_names = None
    dates = None
    comment_lines = []
    splitter = ","

    with open(filename) as f:
        # Get all non-empty lines
        lines = [line.strip() for line in f if line.strip()]

    if not lines:
        raise ValueError(f"No data found in {filename}")

    if has_header:
        # First line is header, strip '#' if present
        header_line = lines[0].lstrip("#").strip()
        comment_lines.append(header_line)
        # Remaining lines are data (filtering out any extra comments)
        data_lines = [l for l in lines[1:] if not l.startswith("#")]
    else:
        # All lines are data (filtering out any comments)
        data_lines = [l for l in lines if not l.startswith("#")]

    # Extract feature names from comment line (e.g. "#Date,Var1,Var2,...")
    if has_header and comment_lines:
        header_line = comment_lines[0].lstrip("#").strip()
        header_parts = header_line.split(splitter)
        if has_date_column:
            feature_names = [p.strip() for p in header_parts[1:]]
        else:
            feature_names = [p.strip() for p in header_parts]

    if has_date_column:
        dates = []
        data_rows = []
        for line in data_lines:
            parts = line.split(splitter)
            dates.append(parts[0].strip())
            data_rows.append([float(x) for x in parts[1:]])
    else:
        data_rows = []
        for line in data_lines:
            parts = line.split(splitter)
            data_rows.append([float(x) for x in parts])

    data = np.array(data_rows, dtype=np.float64)
    return data, feature_names, dates


def compute_empirical_covariance(
    data_block: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute the non-centered empirical covariance (second moment).

    Computes X^T X / n without subtracting the block mean.
    Computes S = (1/n) sum(x_i x_i^T)
    literally, but the paper assumes zero-mean data.

    Args:
        data_block: 2D array of shape (obs, dimension).

    Returns:
        Second moment matrix of shape (dimension, dimension).
    """
    obs = data_block.shape[0]
    return data_block.T @ data_block / obs


def compute_empirical_covariance_centered(
    data_block: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute the centered empirical covariance (sample covariance).

    Subtracts the block mean before computing: (1/n) sum((x_i - m)(x_i - m)^T).
    Standard sample covariance estimator.

    Args:
        data_block: 2D array of shape (obs, dimension).

    Returns:
        Empirical covariance matrix of shape (dimension, dimension).
    """
    mean = np.mean(data_block, axis=0)
    centered = data_block - mean
    return centered.T @ centered / data_block.shape[0]


def slice_data(
    data: NDArray[np.float64],
    block_size: int,
    dates: list[str] | None = None,
) -> tuple[list[NDArray[np.float64]], list[str] | None]:
    """Slice data into blocks for TVGL processing.

    Args:
        data: Full data matrix of shape (T, n).
        block_size: Number of observations per block.
        dates: Optional date strings corresponding to rows.

    Returns:
        Tuple of (blocks, block_date_ranges).
        blocks: List of data blocks.
        block_date_ranges: List of "start - end" date strings per block, or None.
    """
    n_samples = data.shape[0]
    n_blocks = n_samples // block_size
    blocks = []
    block_date_ranges = [] if dates is not None else None

    for i in range(n_blocks):
        start = i * block_size
        end = min(start + block_size, n_samples)
        blocks.append(data[start:end, :])

        if dates is not None and block_date_ranges is not None:
            block_date_ranges.append(f"{dates[start]} - {dates[end - 1]}")

    return blocks, block_date_ranges


def read_network(
    filename: str | Path,
    comment: str = "#",
    splitter: str = ",",
) -> NDArray[np.float64]:
    """Read a network file and generate its inverse covariance matrix.

    Expected format: start_node_index, end_node_index, edge_weight

    Args:
        filename: Path to network file.
        comment: Comment character to skip lines.
        splitter: Delimiter.

    Returns:
        Inverse covariance (precision) matrix.
    """
    filename = Path(filename)
    nodes: set[int] = set()
    edges: list[tuple[int, int, float]] = []

    with open(filename) as f:
        for line in f:
            if comment in line:
                continue
            parts = line.strip().split(splitter)
            src, dst, weight = int(parts[0]), int(parts[1]), float(parts[2])
            nodes.add(src)
            nodes.add(dst)
            edges.append((src, dst, weight))

    dim = max(nodes)
    network = np.eye(dim)
    for src, dst, weight in edges:
        network[src - 1, dst - 1] = weight
        network[dst - 1, src - 1] = weight

    return network


# ---------------------------------------------------------------------------
# Mixed (variable-block) data preparation
# ---------------------------------------------------------------------------

SEASONS = {
    "summer": {"months": [7, 8]},
    "winter": {"months": [1, 2]},
    "full": {"months": list(range(1, 13))},
}

# Block structure modes
# Format: h{slice}_{aggregation}[_nosep]
#
# Slice: hour-bucket size within a day (1h, 4h, 8h, 24h)
# Aggregation: how days are pooled (week, month, dow)
# _nosep: skip weekday/weekend separation (all days pooled)
#
# Sample counts per weekday/weekend block (per period):
#   h1_week    : Wd=5, We=2 samples
#   h4_week    : Wd=20, We=8 samples
#   h8_week    : Wd=40, We=16 samples
#   h24_week   : Wd=120, We=48 samples
#   h1_month   : Wd~=22, We~=8 samples
#   h4_month   : Wd~=88, We~=32 samples
#   h8_month   : Wd~=176, We~=64 samples
#   h24_month  : Wd~=528, We~=192 samples
#   h1_month_nosep : ~30 samples (no day_type split)
BLOCK_MODES = {
    # Weekly pooled
    "h1_week", "h4_week", "h8_week", "h24_week",
    # Monthly pooled
    "h1_month", "h4_month", "h8_month", "h24_month",
    # Unseparated weekday/weekend
    "h1_month_nosep",
}


def build_mixed_blocks(data_folder, file_pattern, apn, season, cov_type="centered",
                        block_mode="h1_week", drivers=None, year=None,
                        holiday_handling="asweekday"):
    """Build a mixed weekday/weekend block chain and compute covariances.

    Pipeline:
      1. Load raw hourly data
      2. Filter to season (summer/winter/full)
      3. Select columns (if drivers specified)
      4. Z-score columns on filtered data
      5. Group by period + hour-bucket + day_type to form blocks
      6. Compute covariance per block

    Args:
        drivers: Optional list of driver column names to include.
            If None, uses all non-metadata columns from the CSV.
            energy_kWh is always included automatically.

    block_mode (see BLOCK_MODES above for full list):
      Weekly pooled: h1_week, h4_week, h8_week, h24_week
      Monthly pooled: h1_month, h4_month, h8_month, h24_month
      Unseparated: h1_month_nosep (no weekday/weekend split)

    holiday_handling: how to treat federal holidays (default 'asweekday'):
      'asweekday' : holidays labeled by day-of-week (current behavior)
      'asweekend' : federal holidays reclassified into the 'weekend' day_type
                    (ASHRAE-style for commercial buildings)

    Returns:
        emp_cov_mats: list of covariance matrices
        block_metadata: DataFrame with (period, hour_bucket, day_type, block_size) per block
        feature_names: column names
        standardized_df: the z-scored dataframe
    """
    assert block_mode in BLOCK_MODES, f"Unknown block_mode: {block_mode}"
    csv_path = os.path.join(data_folder, file_pattern.format(apn=apn))
    df = pd.read_csv(csv_path)
    if "datetime" in df.columns and "Date" not in df.columns:
        df = df.rename(columns={"datetime": "Date"})
    df["Date"] = pd.to_datetime(df["Date"])

    df["iso_year"] = df["Date"].dt.isocalendar().year
    df["iso_week"] = df["Date"].dt.isocalendar().week
    df["dow"] = df["Date"].dt.dayofweek
    df["hour"] = df["Date"].dt.hour
    df["month"] = df["Date"].dt.month
    df["year"] = df["Date"].dt.year
    df["block_type"] = df["dow"].apply(lambda d: "weekday" if d < 5 else "weekend")

    # Federal holiday detection (used for is_holiday flag + optional reclassification)
    from pandas.tseries.holiday import USFederalHolidayCalendar
    _cal = USFederalHolidayCalendar()
    _holidays = _cal.holidays(start=df["Date"].min(), end=df["Date"].max())
    df["is_holiday"] = df["Date"].dt.normalize().isin(_holidays)

    if holiday_handling == "asweekend":
        # Reclassify federal holidays into the 'weekend' day_type (ASHRAE-style).
        df.loc[df["is_holiday"], "block_type"] = "weekend"
    elif holiday_handling != "asweekday":
        raise ValueError(f"Unknown holiday_handling: {holiday_handling}")

    # Filter to season
    months = SEASONS[season]["months"]
    df = df[df["month"].isin(months)].copy()

    # Optional year filter (for single-year merged blocks)
    if year is not None:
        df = df[df["year"] == year].copy()

    # Determine period key and hour bucket size from block_mode
    if block_mode == "h1_month_nosep":
        # Unseparated: still grouped by year/month but no day_type split (handled in loop)
        period_key = ["year", "month"]
        period_label = lambda yr, mo: f"{int(yr)}M{int(mo):02d}"
    elif block_mode.endswith("_week"):
        period_key = ["iso_year", "iso_week"]
        period_label = lambda yr, wk: f"{int(yr)}W{int(wk):02d}"
    else:  # _month
        period_key = ["year", "month"]
        period_label = lambda yr, mo: f"{int(yr)}M{int(mo):02d}"

    if block_mode.startswith("h24_"):
        hour_bucket_size = 24
    elif block_mode.startswith("h8_"):
        hour_bucket_size = 8
    elif block_mode.startswith("h4_"):
        hour_bucket_size = 4
    else:  # h1_
        hour_bucket_size = 1

    df["hour_bucket"] = df["hour"] // hour_bucket_size

    # Filter to periods that have enough data
    valid_periods = set()
    for period_vals, g in df.groupby(period_key):
        # Normalize to tuple (groupby returns scalar for single-key groups)
        if not isinstance(period_vals, tuple):
            period_vals = (period_vals,)
        n_wd = (g["block_type"] == "weekday").sum()
        n_we = (g["block_type"] == "weekend").sum()
        if "week" in block_mode and "month" not in block_mode:
            if n_wd >= 120 and n_we >= 48:
                valid_periods.add(period_vals)
        elif "dow" in block_mode:
            # dow modes: each period is (week, dow) — need at least 24h per day_type
            if n_wd >= hour_bucket_size or n_we >= hour_bucket_size:
                valid_periods.add(period_vals)
        else:
            if n_wd >= 4 * 24 and n_we >= 1 * 24:
                valid_periods.add(period_vals)

    if len(period_key) == 1:
        df = df[df[period_key[0]].isin({v[0] for v in valid_periods})].copy()
    else:
        df = df[df.set_index(period_key).index.isin(valid_periods)].copy()

    # Select columns for TVGL matrix
    _meta_cols = {"Date", "iso_year", "iso_week", "dow", "hour", "month", "year",
                  "block_type", "hour_bucket", "is_holiday"}
    if drivers is not None:
        feature_cols = ["energy_kWh"] + [d for d in drivers if d in df.columns]
        # Drop any CSV columns not selected (except metadata used for blocking)
        keep = set(feature_cols) | _meta_cols
        df = df[[c for c in df.columns if c in keep]].copy()
    else:
        feature_cols = [c for c in df.columns if c not in _meta_cols]

    # Z-score on filtered subset
    for c in feature_cols:
        std = df[c].std()
        df[c] = (df[c] - df[c].mean()) / std if std > 0 else 0.0

    cov_fn = compute_empirical_covariance_centered if cov_type == "centered" else compute_empirical_covariance

    emp_cov_mats = []
    block_meta = []
    n_buckets = 24 // hour_bucket_size

    for period_vals, period_df in df.groupby(period_key, sort=True):
        plabel = period_label(*period_vals)

        if block_mode == "h1_month_nosep":
            # All days pooled per bucket
            for hb in range(n_buckets):
                block = period_df[period_df["hour_bucket"] == hb][feature_cols].values
                if block.shape[0] > 0:
                    emp_cov_mats.append(cov_fn(block))
                    block_meta.append({
                        "period": plabel, "hour_bucket": hb, "day_type": "alldays",
                        "block_size": block.shape[0]
                    })
            continue

        wd_p = period_df[period_df["block_type"] == "weekday"]
        we_p = period_df[period_df["block_type"] == "weekend"]
        for hb in range(n_buckets):
            wd_block = wd_p[wd_p["hour_bucket"] == hb][feature_cols].values
            if wd_block.shape[0] > 0:
                emp_cov_mats.append(cov_fn(wd_block))
                block_meta.append({
                    "period": plabel, "hour_bucket": hb, "day_type": "weekday",
                    "block_size": wd_block.shape[0]
                })
        for hb in range(n_buckets):
            we_block = we_p[we_p["hour_bucket"] == hb][feature_cols].values
            if we_block.shape[0] > 0:
                emp_cov_mats.append(cov_fn(we_block))
                block_meta.append({
                    "period": plabel, "hour_bucket": hb, "day_type": "weekend",
                    "block_size": we_block.shape[0]
                })

    return emp_cov_mats, pd.DataFrame(block_meta), feature_cols, df[["Date"] + feature_cols]

"""
Signal normalization and transformation utilities
"""

import pandas as pd
import numpy as np
from typing import Optional, Union
import logging

# Try to import Numba-optimized versions
try:
    from .normalization_numba import (
        winsorize_zscore_weight_numba,
        ensure_market_neutrality_numba,
        apply_dynamic_universe_filter_numba,
        apply_ewm_smoothing_numba,
        apply_volume_filter_numba,
        zscore_normalize_numba,
        rank_normalize_numba,
        apply_turnover_control_numba,
        get_optimized_normalizer,
    )
    _numba_available = True
except ImportError:
    _numba_available = False
    get_optimized_normalizer = lambda x: None

logger = logging.getLogger(__name__)


def zscore_weight(signal: pd.DataFrame, axis: int = 1) -> pd.DataFrame:
    """
    Z-score normalization across assets at each timestamp

    Args:
        signal: Raw signal DataFrame (time x symbols)
        axis: Axis for normalization (1 for cross-sectional)

    Returns:
        Z-score normalized signal
    """
    if signal.empty or signal.isna().all().all():
        return signal

    # Try to use Numba version if available
    if _numba_available and axis == 1:
        try:
            result_np = zscore_normalize_numba(signal.values.astype(np.float32))
            return pd.DataFrame(result_np, index=signal.index, columns=signal.columns, dtype=np.float32)
        except Exception as e:
            logger.debug(f"Falling back to pandas implementation: {e}")

    # Calculate mean and std along the specified axis
    mean = signal.mean(axis=axis)
    std = signal.std(axis=axis)

    # Avoid division by zero
    std = std.replace(0, 1)

    # Apply z-score normalization
    if axis == 1:  # Cross-sectional (across symbols)
        normalized = signal.sub(mean, axis=0).div(std, axis=0)
    else:  # Time-series (across time)
        normalized = signal.sub(mean, axis=1).div(std, axis=1)

    return normalized.fillna(0).astype(np.float32)


def demeaned_rank_weight(signal: pd.DataFrame) -> pd.DataFrame:
    """
    Rank-based weighting with demeaning for market neutrality

    Args:
        signal: Raw signal DataFrame (time x symbols)

    Returns:
        Rank-based weights centered around zero
    """
    if signal.empty or signal.isna().all().all():
        return signal

    # Rank across symbols at each timestamp
    ranks = signal.rank(axis=1, method='average', na_option='keep')

    # Convert to [-1, 1] range
    n_assets = ranks.notna().sum(axis=1)
    n_assets = n_assets.replace(0, 1)  # Avoid division by zero

    # Scale ranks to [-1, 1]
    normalized_ranks = 2 * (ranks - 1) / (n_assets - 1) - 1

    # Fill NaN with 0 (no position for missing data)
    normalized_ranks = normalized_ranks.fillna(0)

    # Ensure mean is zero (market neutral)
    demeaned = normalized_ranks.sub(normalized_ranks.mean(axis=1), axis=0)

    return demeaned


def rank_weight(signal: pd.DataFrame) -> pd.DataFrame:
    """
    Simple rank-based weighting without demeaning

    Args:
        signal: Raw signal DataFrame (time x symbols)

    Returns:
        Rank-based weights in [0, 1] range
    """
    if signal.empty or signal.isna().all().all():
        return signal

    # Rank across symbols at each timestamp
    ranks = signal.rank(axis=1, method='average', na_option='keep')

    # Normalize to [0, 1]
    min_rank = ranks.min(axis=1)
    max_rank = ranks.max(axis=1)
    rank_range = max_rank - min_rank
    rank_range = rank_range.replace(0, 1)

    normalized = (ranks.sub(min_rank, axis=0)).div(rank_range, axis=0)

    return normalized.fillna(0)


def winsorize_zscore_weight(signal: pd.DataFrame, cap: float = 3.0) -> pd.DataFrame:
    """
    Winsorized z-score to limit extreme values

    Args:
        signal: Raw signal DataFrame (time x symbols)
        cap: Maximum absolute z-score value

    Returns:
        Winsorized z-score weights
    """
    if signal.empty or signal.isna().all().all():
        return signal

    # Try to use Numba version if available
    if _numba_available:
        try:
            result_np = winsorize_zscore_weight_numba(
                signal.values.astype(np.float32),
                winsorize_lower=0.025,
                winsorize_upper=0.975
            )
            result = pd.DataFrame(result_np, index=signal.index, columns=signal.columns, dtype=np.float32)
            # Ensure market neutrality
            if _numba_available:
                result_np = ensure_market_neutrality_numba(result.values)
                result = pd.DataFrame(result_np, index=signal.index, columns=signal.columns, dtype=np.float32)
            return result
        except Exception as e:
            logger.debug(f"Falling back to pandas implementation: {e}")

    # First apply z-score normalization
    z_scores = zscore_weight(signal)

    # Cap extreme values
    winsorized = z_scores.clip(lower=-cap, upper=cap)

    return winsorized.astype(np.float32)


def smooth_ewm(weights: pd.DataFrame,
               window: Optional[int] = None,
               span: Optional[int] = None,
               alpha: Optional[float] = None) -> pd.DataFrame:
    """
    Apply exponential weighted moving average smoothing

    Args:
        weights: Weight DataFrame to smooth
        window: Window size (deprecated, use span)
        span: Span for EWM (default 24)
        alpha: Smoothing factor (alternative to span)

    Returns:
        Smoothed weights
    """
    if weights.empty:
        return weights

    # Handle legacy 'window' parameter
    if window is not None and span is None:
        span = window

    # Default span if nothing specified
    if span is None and alpha is None:
        span = 24

    # Apply EWM smoothing
    if alpha is not None:
        smoothed = weights.ewm(alpha=alpha, adjust=False).mean()
    else:
        smoothed = weights.ewm(span=span, adjust=False).mean()

    return smoothed


def percentile_weight(signal: pd.DataFrame,
                     lower_pct: float = 20,
                     upper_pct: float = 80) -> pd.DataFrame:
    """
    Convert signal to weights based on percentile thresholds

    Args:
        signal: Raw signal DataFrame
        lower_pct: Lower percentile for short signals
        upper_pct: Upper percentile for long signals

    Returns:
        Weights: -1 for bottom percentile, +1 for top, 0 otherwise
    """
    if signal.empty:
        return signal

    # Calculate percentiles for each timestamp
    lower_threshold = signal.quantile(lower_pct / 100, axis=1)
    upper_threshold = signal.quantile(upper_pct / 100, axis=1)

    # Create weight matrix
    weights = pd.DataFrame(0.0, index=signal.index, columns=signal.columns)

    # Assign weights based on percentiles
    for idx in signal.index:
        if idx in lower_threshold.index and idx in upper_threshold.index:
            weights.loc[idx, signal.loc[idx] <= lower_threshold.loc[idx]] = -1.0
            weights.loc[idx, signal.loc[idx] >= upper_threshold.loc[idx]] = 1.0

    return weights


def normalize_gross_exposure(weights: pd.DataFrame,
                            target_gross: float = 2.0) -> pd.DataFrame:
    """
    Normalize weights to target gross exposure

    Args:
        weights: Raw weight DataFrame
        target_gross: Target gross exposure (default 2.0 for 1L/1S)

    Returns:
        Normalized weights with specified gross exposure
    """
    if weights.empty or weights.isna().all().all():
        return weights

    # Calculate current gross exposure
    gross_exposure = weights.abs().sum(axis=1)

    # Avoid division by zero
    gross_exposure = gross_exposure.replace(0, 1)

    # Scale to target
    scaling_factor = target_gross / gross_exposure

    # Apply scaling
    normalized = weights.multiply(scaling_factor, axis=0)

    return normalized.fillna(0)


def apply_turnover_penalty(new_weights: pd.DataFrame,
                          prev_weights: pd.DataFrame,
                          turnover_limit: float = 0.5) -> pd.DataFrame:
    """
    Apply turnover penalty to reduce trading

    Args:
        new_weights: Proposed new weights
        prev_weights: Previous period weights
        turnover_limit: Maximum allowed turnover

    Returns:
        Adjusted weights with turnover control
    """
    if prev_weights.empty or new_weights.empty:
        return new_weights

    # Align dataframes
    common_idx = new_weights.index.intersection(prev_weights.index)
    common_cols = new_weights.columns.intersection(prev_weights.columns)

    if len(common_idx) == 0:
        return new_weights

    # Get the last row of prev_weights for comparison
    last_weights = prev_weights.loc[common_idx[-1], common_cols]

    # Calculate proposed turnover
    weight_diff = new_weights.loc[:, common_cols].sub(last_weights, axis=1)
    turnover = weight_diff.abs().sum(axis=1)

    # Apply penalty where turnover exceeds limit
    adjustment_factor = pd.Series(1.0, index=new_weights.index)
    excessive_turnover = turnover > turnover_limit

    if excessive_turnover.any():
        adjustment_factor[excessive_turnover] = turnover_limit / turnover[excessive_turnover]

    # Blend weights
    adjusted = new_weights.copy()
    for idx in adjustment_factor.index:
        if adjustment_factor[idx] < 1.0 and idx in common_idx:
            # Blend old and new weights
            alpha = adjustment_factor[idx]
            old_w = last_weights
            new_w = new_weights.loc[idx, common_cols]
            adjusted.loc[idx, common_cols] = alpha * new_w + (1 - alpha) * old_w

    return adjusted


def rolling_zscore(signal: pd.DataFrame,
                  window: int = 20) -> pd.DataFrame:
    """
    Rolling z-score normalization (time-series)

    Args:
        signal: Raw signal DataFrame
        window: Lookback window for statistics

    Returns:
        Rolling z-score normalized signal
    """
    if signal.empty:
        return signal

    # Calculate rolling statistics
    rolling_mean = signal.rolling(window=window, min_periods=1).mean()
    rolling_std = signal.rolling(window=window, min_periods=1).std()

    # Avoid division by zero
    rolling_std = rolling_std.replace(0, 1)

    # Calculate z-score
    z_scores = (signal - rolling_mean) / rolling_std

    return z_scores.fillna(0)
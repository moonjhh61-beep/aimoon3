"""
Factor computation utilities with Numba optimization
Provides high-performance functions for filtering, normalization, and weighting
"""

import pandas as pd
import numpy as np
import logging
from typing import Optional, Union, Tuple
from numba import jit, prange
import warnings

logger = logging.getLogger(__name__)

# Suppress Numba warnings
warnings.filterwarnings("ignore", message=".*reflected list.*")


# ============================================================================
# Numba-optimized helper functions
# ============================================================================


@jit(nopython=True, cache=True, parallel=True)
def _apply_volume_filter_numba(data_values, volume_values, threshold, lookback):
    """Numba-optimized volume filter"""
    n_times, n_symbols = data_values.shape
    result = np.empty_like(data_values)

    for j in prange(n_symbols):
        for i in range(n_times):
            # Calculate average volume for lookback window
            start_idx = max(0, i - lookback + 1)
            vol_sum = 0.0
            count = 0

            for k in range(start_idx, i + 1):
                if not np.isnan(volume_values[k, j]):
                    # Sum 24-hour volume
                    daily_start = max(0, k - 23)
                    daily_vol = 0.0
                    for m in range(daily_start, k + 1):
                        if not np.isnan(volume_values[m, j]):
                            daily_vol += volume_values[m, j]
                    vol_sum += daily_vol
                    count += 1

            avg_vol = vol_sum / count if count > 0 else 0.0

            if avg_vol >= threshold:
                result[i, j] = data_values[i, j]
            else:
                result[i, j] = np.nan

    return result


@jit(nopython=True, cache=True)
def _winsorize_zscore_weight_numba(data_values, lower_pct, upper_pct):
    """Numba-optimized winsorization and z-score normalization"""
    n_times, n_symbols = data_values.shape
    result = np.zeros_like(data_values, dtype=np.float32)

    for i in range(n_times):
        # Collect valid values
        valid_vals = []
        valid_idx = []

        for j in range(n_symbols):
            if not np.isnan(data_values[i, j]):
                valid_vals.append(data_values[i, j])
                valid_idx.append(j)

        n_valid = len(valid_vals)

        if n_valid >= 2:  # Need at least 2 values
            # Convert to numpy array for operations
            vals = np.array(valid_vals)

            # Winsorization (skip for 2 values)
            if n_valid > 2:
                sorted_vals = np.sort(vals)
                lower_idx = int(lower_pct * (n_valid - 1))
                upper_idx = int(upper_pct * (n_valid - 1))
                lower_bound = sorted_vals[lower_idx]
                upper_bound = sorted_vals[upper_idx]

                for k in range(n_valid):
                    if vals[k] < lower_bound:
                        vals[k] = lower_bound
                    elif vals[k] > upper_bound:
                        vals[k] = upper_bound

            # Z-score normalization
            mean_val = np.mean(vals)
            std_val = np.std(vals)

            if std_val > 1e-6:
                z_scores = (vals - mean_val) / std_val

                # Normalize to abs_sum = 1
                abs_sum = np.sum(np.abs(z_scores))
                if abs_sum > 0:
                    normalized = z_scores / abs_sum

                    # Assign back to result
                    for k in range(n_valid):
                        result[i, valid_idx[k]] = normalized[k]

    return result


@jit(nopython=True, cache=True)
def _winsorize_rank_weight_numba(data_values, lower_pct, upper_pct):
    """Numba-optimized winsorization and rank-based demean normalization"""
    n_times, n_symbols = data_values.shape
    result = np.zeros_like(data_values, dtype=np.float32)

    for i in range(n_times):
        row = data_values[i, :]

        # Find valid (non-NaN) values and their indices
        valid_idx = []
        valid_vals = []

        for j in range(n_symbols):
            if not np.isnan(row[j]):
                valid_idx.append(j)
                valid_vals.append(row[j])

        n_valid = len(valid_vals)

        if n_valid > 2:  # Need at least 3 values for meaningful ranking
            # Convert to array for easier manipulation
            vals = np.array(valid_vals)

            # 1. Winsorization
            sorted_vals = np.sort(vals)
            lower_idx = int(lower_pct * (n_valid - 1))
            upper_idx = int(upper_pct * (n_valid - 1))
            lower_bound = sorted_vals[lower_idx]
            upper_bound = sorted_vals[upper_idx]

            # Apply winsorization
            for k in range(n_valid):
                if vals[k] < lower_bound:
                    vals[k] = lower_bound
                elif vals[k] > upper_bound:
                    vals[k] = upper_bound

            # 2. Convert to ranks
            # Get sorting indices
            sort_indices = np.argsort(vals)
            ranks = np.empty_like(vals)

            # Assign ranks (1 to n_valid)
            for k in range(n_valid):
                ranks[sort_indices[k]] = k + 1.0

            # Handle ties by averaging ranks
            for k in range(n_valid):
                tie_start = k
                # Find all equal values
                while k < n_valid - 1 and vals[sort_indices[k]] == vals[sort_indices[k + 1]]:
                    k += 1
                if k > tie_start:
                    # Average rank for tied values
                    avg_rank = (tie_start + 1.0 + k + 1.0) / 2.0
                    for m in range(tie_start, k + 1):
                        ranks[sort_indices[m]] = avg_rank

            # 3. Demean ranks
            mean_rank = np.mean(ranks)
            demeaned = ranks - mean_rank

            # 4. Normalize to sum=0, abs_sum=1
            abs_sum = np.sum(np.abs(demeaned))
            if abs_sum > 0:
                normalized = demeaned / abs_sum

                # Assign back to result
                for k in range(n_valid):
                    result[i, valid_idx[k]] = normalized[k]

    return result


@jit(nopython=True, cache=True, parallel=True)
def _ewm_smoothing_numba(data_values, halflife):
    """
    Numba-optimized exponential weighted moving average

    Args:
        data_values: 2D numpy array of values to smooth
        halflife: Halflife parameter for EWM

    Returns:
        Smoothed values as 2D numpy array
    """
    n_times, n_symbols = data_values.shape
    result = np.zeros_like(data_values, dtype=np.float64)

    # EWM decay factor (alpha)
    alpha = 1.0 - np.exp(-np.log(2.0) / halflife)
    window_size = int(halflife * 2)

    # Process each symbol in parallel
    for j in prange(n_symbols):
        for i in range(n_times):
            # Determine window start
            start_idx = max(0, i - window_size + 1)

            # Calculate EWM for this position
            ewm_sum = 0.0
            ewm_weight = 0.0

            for k in range(start_idx, i + 1):
                if not np.isnan(data_values[k, j]):
                    # Calculate exponential weight
                    # More recent values get higher weight
                    weight = (1 - alpha) ** (i - k)
                    ewm_sum += data_values[k, j] * weight
                    ewm_weight += weight

            # Store result
            if ewm_weight > 0:
                result[i, j] = ewm_sum / ewm_weight
            else:
                # If no valid data, use current value or 0
                result[i, j] = (
                    data_values[i, j] if not np.isnan(data_values[i, j]) else 0.0
                )

    return result


@jit(nopython=True, cache=True)
def _ensure_market_neutrality_numba(weights_values):
    """Numba-optimized market neutrality enforcement"""
    n_times, n_symbols = weights_values.shape
    result = weights_values.copy()

    for i in range(n_times):
        row = result[i]

        # Count non-zero values
        non_zero_count = 0
        abs_sum = 0.0
        row_sum = 0.0

        for j in range(n_symbols):
            if not np.isnan(row[j]) and abs(row[j]) > 1e-10:
                non_zero_count += 1
                abs_sum += abs(row[j])
                row_sum += row[j]

        if non_zero_count > 0 and abs_sum > 0:
            # Market neutrality: make sum = 0 using proportional adjustment
            if abs(row_sum) > 1e-10:
                for j in range(n_symbols):
                    if not np.isnan(row[j]) and abs(row[j]) > 1e-10:
                        # Proportional adjustment based on absolute weight
                        row[j] = row[j] - row_sum * (abs(row[j]) / abs_sum)

            # Recalculate for normalization
            new_abs_sum = 0.0
            for j in range(n_symbols):
                if not np.isnan(row[j]):
                    new_abs_sum += abs(row[j])

            # Normalize to abs_sum = 1
            if new_abs_sum > 0:
                for j in range(n_symbols):
                    if not np.isnan(row[j]):
                        row[j] = row[j] / new_abs_sum

            # Float32 precision correction
            final_sum = 0.0
            max_idx = -1
            max_abs = 0.0

            for j in range(n_symbols):
                if not np.isnan(row[j]):
                    final_sum += row[j]
                    if abs(row[j]) > max_abs:
                        max_abs = abs(row[j])
                        max_idx = j

            # Adjust largest weight to ensure exact neutrality
            if abs(final_sum) > 1e-7 and max_idx >= 0:
                row[max_idx] -= final_sum
        else:
            # Set all to zero if no valid values
            for j in range(n_symbols):
                row[j] = 0.0

        result[i] = row

    return result


# ============================================================================
# Public API functions with Numba optimization
# ============================================================================


def apply_volume_filter(
    data: pd.DataFrame,
    volume_data: pd.DataFrame,
    volume_threshold: float = 10_000_000,
    volume_lookback: int = 168,
) -> pd.DataFrame:
    """
    Apply volume filter to factor data using Numba optimization

    Args:
        data: Factor values to filter
        volume_data: Quote volume data
        volume_threshold: Minimum average volume in USD
        volume_lookback: Hours for volume average (168 = 7 days)

    Returns:
        Filtered data with low-volume symbols set to NaN
    """
    # Align data and volume
    aligned_volume = volume_data.reindex_like(data)

    # Use Numba-optimized function
    result_values = _apply_volume_filter_numba(
        data.values, aligned_volume.values, volume_threshold, volume_lookback
    )

    return pd.DataFrame(result_values, index=data.index, columns=data.columns)


def apply_dynamic_universe_filter(
    data: pd.DataFrame,
    prices: pd.DataFrame,
    lookback_window: int = 240,
    min_valid_ratio: float = 0.8,
    logger: Optional[logging.Logger] = None,
) -> pd.DataFrame:
    """
    Apply dynamic universe filtering based on recent data availability

    Args:
        data: Factor values to filter (e.g., alpha signal)
        prices: Price data for validation
        lookback_window: Hours to look back (240 = 10 days)
        min_valid_ratio: Minimum ratio of valid data required
        logger: Optional logger for output

    Returns:
        Data with invalid symbols set to NaN
    """
    if logger is None:
        logger = logging.getLogger(__name__)

    # Create validity mask for all timestamps
    validity_mask = pd.DataFrame(True, index=data.index, columns=data.columns)
    total_filtered = set()

    for i, timestamp in enumerate(data.index):
        # Get recent data window
        start_idx = max(0, i - lookback_window)
        end_idx = i + 1

        # Recent price data for this window
        recent_prices = prices.iloc[start_idx:end_idx]

        # Calculate valid data ratio for each symbol
        valid_data_count = recent_prices.notna().sum()
        window_size = len(recent_prices)
        valid_ratio = valid_data_count / window_size

        # Require minimum valid data ratio
        valid_symbols = valid_ratio[valid_ratio >= min_valid_ratio].index

        # Also check for positive prices
        if len(recent_prices) > 0:
            min_recent_prices = recent_prices.min()
            positive_price_symbols = min_recent_prices[min_recent_prices > 0].index
            valid_symbols = valid_symbols.intersection(positive_price_symbols)

        # Update validity mask for invalid symbols
        invalid_symbols = data.columns.difference(valid_symbols)
        if len(invalid_symbols) > 0:
            validity_mask.loc[timestamp, invalid_symbols] = False
            total_filtered.update(invalid_symbols)

    if total_filtered:
        logger.info(f"Dynamically filtered {len(total_filtered)} unique symbols")

    # Apply mask without copying data
    return data.where(validity_mask, np.nan)


def winsorize_zscore_weight(
    data: pd.DataFrame,
    winsorize_lower: float = 0.025,
    winsorize_upper: float = 0.975,
    use_float64: bool = False,
) -> pd.DataFrame:
    """
    Apply winsorization and z-score normalization using Numba optimization

    Args:
        data: Factor values to normalize (NaN values are excluded)
        winsorize_lower: Lower percentile for winsorization
        winsorize_upper: Upper percentile for winsorization
        use_float64: Use float64 for better precision (not used with Numba)

    Returns:
        Normalized weights with sum=0, abs_sum=1
    """
    # Use Numba-optimized function
    result_values = _winsorize_zscore_weight_numba(
        data.values.astype(np.float64),  # Ensure float64 for computation
        winsorize_lower,
        winsorize_upper,
    )

    return pd.DataFrame(
        result_values, index=data.index, columns=data.columns, dtype=np.float32
    )


def winsorize_rank_weight(
    data: pd.DataFrame,
    winsorize_lower: float = 0.025,
    winsorize_upper: float = 0.975,
    use_float64: bool = False,
) -> pd.DataFrame:
    """
    Apply winsorization and rank-based normalization using Numba optimization

    Args:
        data: Factor values to normalize (NaN values are excluded)
        winsorize_lower: Lower percentile for winsorization
        winsorize_upper: Upper percentile for winsorization
        use_float64: Use float64 for better precision (not used with Numba)

    Returns:
        Normalized weights with sum=0, abs_sum=1
    """
    # Use Numba-optimized function
    result_values = _winsorize_rank_weight_numba(
        data.values.astype(np.float64),  # Ensure float64 for computation
        winsorize_lower,
        winsorize_upper,
    )

    return pd.DataFrame(
        result_values, index=data.index, columns=data.columns, dtype=np.float32
    )


def apply_ewm_smoothing(weights: pd.DataFrame, halflife: int = 2) -> pd.DataFrame:
    """
    Apply exponential weighted moving average smoothing with limited lookback
    using Numba optimization for high performance

    Only looks back halflife*2 periods to ensure consistent results regardless
    of data history length. This makes backtesting more reliable and reduces
    data requirements.

    Args:
        weights: Weights to smooth
        halflife: Halflife parameter for EWM (will look back halflife*2 periods)

    Returns:
        Smoothed weights
    """
    # Fill NaN with 0 for smoothing
    weights_filled = weights.fillna(0)

    # Use Numba-optimized function
    smoothed_values = _ewm_smoothing_numba(
        weights_filled.values.astype(np.float64), halflife
    )

    # Convert back to DataFrame with float32 for memory efficiency
    smoothed = pd.DataFrame(
        smoothed_values.astype(np.float32), index=weights.index, columns=weights.columns
    )

    return smoothed


def ensure_market_neutrality(
    weights: pd.DataFrame,
    convert_to_float32: bool = True,
    logger: Optional[logging.Logger] = None,
) -> pd.DataFrame:
    """
    Ensure exact market neutrality (sum=0, abs_sum=1) using Numba optimization

    Args:
        weights: Weights to neutralize
        convert_to_float32: Convert to float32 for memory efficiency
        logger: Optional logger for warnings

    Returns:
        Market-neutral weights
    """
    if logger is None:
        logger = logging.getLogger(__name__)

    # Convert to float32 if requested
    input_dtype = np.float32 if convert_to_float32 else np.float64
    weights_values = weights.values.astype(input_dtype)

    # Use Numba-optimized function
    result_values = _ensure_market_neutrality_numba(weights_values)

    # Create result DataFrame
    final_weights = pd.DataFrame(
        result_values, index=weights.index, columns=weights.columns, dtype=input_dtype
    )

    # Validate neutrality
    problematic_timestamps = []
    for timestamp in final_weights.index:
        row = final_weights.loc[timestamp]
        row_sum = row.sum()
        abs_sum = row.abs().sum()

        if abs_sum > 1e-10:  # Not all zeros
            if abs(row_sum) > 0.001 or abs(abs_sum - 1.0) > 0.001:
                problematic_timestamps.append((timestamp, row_sum, abs_sum))

    if problematic_timestamps:
        logger.warning(f"Found {len(problematic_timestamps)} non-neutral timestamps")
        for ts, s, a in problematic_timestamps[:5]:
            logger.warning(f"  {ts}: sum={s:.6f}, abs_sum={a:.6f}")

    return final_weights


def validate_factor_weights(
    weights: pd.DataFrame, logger: Optional[logging.Logger] = None
) -> Tuple[bool, dict]:
    """
    Validate factor weights for market neutrality and other properties

    Args:
        weights: Weights to validate
        logger: Optional logger

    Returns:
        Tuple of (is_valid, stats_dict)
    """
    if logger is None:
        logger = logging.getLogger(__name__)

    stats = {
        "total_timestamps": len(weights),
        "non_zero_timestamps": 0,
        "avg_active_symbols": 0,
        "max_weight_sum_error": 0,
        "max_abs_sum_error": 0,
        "problematic_timestamps": [],
    }

    active_counts = []

    for timestamp in weights.index:
        row = weights.loc[timestamp]
        non_zero = row[row != 0]

        if len(non_zero) > 0:
            stats["non_zero_timestamps"] += 1
            active_counts.append(len(non_zero))

            row_sum = row.sum()
            abs_sum = row.abs().sum()

            sum_error = abs(row_sum)
            abs_sum_error = abs(abs_sum - 1.0)

            stats["max_weight_sum_error"] = max(
                stats["max_weight_sum_error"], sum_error
            )
            stats["max_abs_sum_error"] = max(stats["max_abs_sum_error"], abs_sum_error)

            if sum_error > 0.001 or abs_sum_error > 0.001:
                stats["problematic_timestamps"].append(
                    {
                        "timestamp": timestamp,
                        "sum": row_sum,
                        "abs_sum": abs_sum,
                        "active_symbols": len(non_zero),
                    }
                )

    if active_counts:
        stats["avg_active_symbols"] = np.mean(active_counts)

    is_valid = (
        stats["max_weight_sum_error"] < 0.001 and stats["max_abs_sum_error"] < 0.001
    )

    if not is_valid:
        logger.warning(
            f"Weight validation failed: max_sum_error={stats['max_weight_sum_error']:.6f}, "
            f"max_abs_sum_error={stats['max_abs_sum_error']:.6f}"
        )

    return is_valid, stats


# Helper function that doesn't need JIT (kept for compatibility)
def remove_no_initial_price_symbols(
    data: pd.DataFrame, prices: pd.DataFrame, logger: Optional[logging.Logger] = None
) -> pd.DataFrame:
    """
    Remove symbols without initial price (can't start trading them)

    Args:
        data: Factor values to filter
        prices: Price data
        logger: Optional logger

    Returns:
        Data with no-initial-price symbols set to NaN
    """
    if logger is None:
        logger = logging.getLogger(__name__)

    first_valid = prices.iloc[0].notna()
    no_initial_price = prices.columns[~first_valid].tolist()

    if no_initial_price:
        logger.info(f"Removing {len(no_initial_price)} symbols without initial price")
        # Create a DataFrame mask that matches data's shape
        mask = pd.DataFrame(True, index=data.index, columns=data.columns)
        # Set columns without initial price to False
        mask[no_initial_price] = False
        # Apply mask without copying
        return data.where(mask, np.nan)

    return data

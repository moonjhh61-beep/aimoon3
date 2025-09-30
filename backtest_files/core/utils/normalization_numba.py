"""
Numba-optimized normalization functions for high-performance signal processing
"""

import numpy as np
from numba import njit, prange
import os
import logging

logger = logging.getLogger(__name__)

# Check if Numba optimizations should be enabled
USE_NUMBA = os.environ.get('USE_NUMBA', 'true').lower() == 'true'

try:
    from numba import njit, prange
    _numba_available = True
except ImportError:
    logger.warning("Numba not available, falling back to standard implementations")
    _numba_available = False
    # Dummy decorators if Numba not available
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator
    def prange(*args, **kwargs):
        return range(*args, **kwargs)


@njit(parallel=True)
def winsorize_zscore_weight_numba(
    data_values: np.ndarray,
    winsorize_lower: float = 0.025,
    winsorize_upper: float = 0.975,
    threshold: float = 1e-6
) -> np.ndarray:
    """
    Winsorization followed by Z-score normalization using Numba JIT compilation

    Args:
        data_values: 2D array (time x symbols)
        winsorize_lower: Lower percentile for winsorization
        winsorize_upper: Upper percentile for winsorization
        threshold: Minimum value threshold for positions

    Returns:
        Normalized weights with sum=0 and abs_sum=1 for each timestamp
    """
    n_times, n_symbols = data_values.shape
    result = np.zeros_like(data_values, dtype=np.float32)

    for i in prange(n_times):
        row_data = data_values[i, :]

        # Find valid (non-NaN) values
        valid_mask = ~np.isnan(row_data)
        valid_count = np.sum(valid_mask)

        if valid_count < 2:
            continue

        # Extract valid values for processing
        valid_values = row_data[valid_mask]

        # Step 1: Winsorization
        sorted_values = np.sort(valid_values)
        lower_idx = int(winsorize_lower * (valid_count - 1))
        upper_idx = int(winsorize_upper * (valid_count - 1))
        lower_bound = sorted_values[lower_idx]
        upper_bound = sorted_values[upper_idx]

        winsorized = np.zeros(valid_count, dtype=np.float32)
        for j in range(valid_count):
            if valid_values[j] < lower_bound:
                winsorized[j] = lower_bound
            elif valid_values[j] > upper_bound:
                winsorized[j] = upper_bound
            else:
                winsorized[j] = valid_values[j]

        # Step 2: Z-score normalization
        mean_val = np.mean(winsorized)
        std_val = np.std(winsorized)

        if std_val < 1e-10:
            continue

        z_scores = (winsorized - mean_val) / std_val

        # Step 3: Weight normalization (sum=0, abs_sum=1)
        abs_sum = np.sum(np.abs(z_scores))
        if abs_sum > 1e-10:
            normalized = z_scores / abs_sum

            # Apply threshold
            for j in range(len(normalized)):
                if np.abs(normalized[j]) < threshold:
                    normalized[j] = 0.0

            # Re-normalize after thresholding
            abs_sum_after = np.sum(np.abs(normalized))
            if abs_sum_after > 1e-10:
                normalized = normalized / abs_sum_after

                # Place normalized values back
                valid_idx = 0
                for j in range(n_symbols):
                    if valid_mask[j]:
                        result[i, j] = normalized[valid_idx]
                        valid_idx += 1

    return result


@njit
def ensure_market_neutrality_numba(weights: np.ndarray, tolerance: float = 1e-7) -> np.ndarray:
    """
    Ensure exact market neutrality (sum = 0) while preserving abs_sum = 1

    Args:
        weights: 2D array of weights (time x symbols)
        tolerance: Tolerance for adjustment

    Returns:
        Market-neutral weights
    """
    n_times, n_symbols = weights.shape
    result = weights.copy()

    for i in range(n_times):
        row = result[i, :]
        row_sum = 0.0
        row_abs_sum = 0.0
        valid_count = 0

        # Calculate sums
        for j in range(n_symbols):
            if not np.isnan(row[j]):
                row_sum += row[j]
                row_abs_sum += np.abs(row[j])
                valid_count += 1

        # Check if adjustment needed
        if np.abs(row_sum) > tolerance and row_abs_sum > 0:
            # Find the largest absolute weight for adjustment
            max_abs_idx = -1
            max_abs_val = 0.0

            for j in range(n_symbols):
                if not np.isnan(row[j]) and np.abs(row[j]) > max_abs_val:
                    max_abs_val = np.abs(row[j])
                    max_abs_idx = j

            # Adjust the largest weight to ensure sum = 0
            if max_abs_idx >= 0:
                result[i, max_abs_idx] -= row_sum

    return result


@njit
def apply_dynamic_universe_filter_numba(
    data_values: np.ndarray,
    price_values: np.ndarray,
    lookback_window: int = 720,
    min_valid_ratio: float = 0.5,
    min_price: float = 0.0
) -> np.ndarray:
    """
    Apply dynamic universe filtering based on data availability

    Args:
        data_values: Signal values (time x symbols)
        price_values: Price values (time x symbols)
        lookback_window: Hours to look back for validity check
        min_valid_ratio: Minimum ratio of valid data required
        min_price: Minimum price threshold

    Returns:
        Filtered data with invalid symbols set to NaN
    """
    n_times, n_symbols = data_values.shape
    result = data_values.copy()

    for i in range(n_times):
        start_idx = max(0, i - lookback_window)
        window_size = i - start_idx + 1

        for j in range(n_symbols):
            # Check validity in lookback window
            valid_count = 0
            price_valid = True

            for k in range(start_idx, i + 1):
                if not np.isnan(data_values[k, j]) and not np.isnan(price_values[k, j]):
                    valid_count += 1
                    if price_values[k, j] <= min_price:
                        price_valid = False
                        break

            valid_ratio = valid_count / window_size if window_size > 0 else 0

            # Filter out if doesn't meet criteria
            if valid_ratio < min_valid_ratio or not price_valid:
                result[i, j] = np.nan

    return result


@njit(parallel=True)
def apply_ewm_smoothing_numba(
    weights: np.ndarray,
    halflife: int = 2,
    threshold: float = 1e-6
) -> np.ndarray:
    """
    Apply exponential weighted moving average smoothing with Numba

    Args:
        weights: Weight matrix (time x symbols)
        halflife: Halflife for EWM
        threshold: Minimum threshold for positions

    Returns:
        Smoothed weights
    """
    n_times, n_symbols = weights.shape
    alpha = 1.0 - np.exp(-np.log(2.0) / halflife)
    result = np.zeros_like(weights, dtype=np.float32)

    # Process each symbol in parallel
    for j in prange(n_symbols):
        # Initialize with first non-NaN value
        ewm_value = np.nan

        for i in range(n_times):
            current = weights[i, j]

            if not np.isnan(current):
                if np.isnan(ewm_value):
                    ewm_value = current
                else:
                    ewm_value = alpha * current + (1 - alpha) * ewm_value

                # Apply threshold
                if np.abs(ewm_value) < threshold:
                    result[i, j] = 0.0
                else:
                    result[i, j] = ewm_value
            else:
                result[i, j] = np.nan

    return result


@njit
def apply_volume_filter_numba(
    weights: np.ndarray,
    volume: np.ndarray,
    volume_threshold: float = 1e6,
    lookback: int = 168
) -> np.ndarray:
    """
    Filter weights based on volume threshold

    Args:
        weights: Weight matrix (time x symbols)
        volume: Volume matrix (time x symbols)
        volume_threshold: Minimum average volume required
        lookback: Hours to look back for average volume

    Returns:
        Filtered weights
    """
    n_times, n_symbols = weights.shape
    result = weights.copy()

    for i in range(n_times):
        start_idx = max(0, i - lookback + 1)

        for j in range(n_symbols):
            # Calculate average volume in lookback window
            total_volume = 0.0
            valid_count = 0

            for k in range(start_idx, i + 1):
                if not np.isnan(volume[k, j]):
                    total_volume += volume[k, j]
                    valid_count += 1

            avg_volume = total_volume / valid_count if valid_count > 0 else 0.0

            # Filter out low volume symbols
            if avg_volume < volume_threshold:
                result[i, j] = np.nan

    return result


@njit(parallel=True)
def zscore_normalize_numba(signal: np.ndarray) -> np.ndarray:
    """
    Fast z-score normalization across symbols at each timestamp

    Args:
        signal: Raw signal (time x symbols)

    Returns:
        Z-score normalized signal
    """
    n_times, n_symbols = signal.shape
    result = np.zeros_like(signal, dtype=np.float32)

    for i in prange(n_times):
        row = signal[i, :]

        # Find valid values
        valid_mask = ~np.isnan(row)
        valid_count = np.sum(valid_mask)

        if valid_count < 2:
            continue

        # Calculate statistics on valid values
        valid_values = row[valid_mask]
        mean_val = np.mean(valid_values)
        std_val = np.std(valid_values)

        if std_val > 1e-10:
            # Apply z-score normalization
            for j in range(n_symbols):
                if valid_mask[j]:
                    result[i, j] = (row[j] - mean_val) / std_val

    return result


@njit
def rank_normalize_numba(signal: np.ndarray) -> np.ndarray:
    """
    Rank-based normalization with market neutrality

    Args:
        signal: Raw signal (time x symbols)

    Returns:
        Rank-normalized weights in [-1, 1] range with sum = 0
    """
    n_times, n_symbols = signal.shape
    result = np.zeros_like(signal, dtype=np.float32)

    for i in range(n_times):
        row = signal[i, :]

        # Find valid values
        valid_mask = ~np.isnan(row)
        valid_count = np.sum(valid_mask)

        if valid_count < 2:
            continue

        # Extract and sort valid values
        valid_values = row[valid_mask]
        sorted_indices = np.argsort(valid_values)

        # Assign ranks (0 to n-1)
        ranks = np.zeros(valid_count, dtype=np.float32)
        for j in range(valid_count):
            ranks[sorted_indices[j]] = j

        # Normalize to [-1, 1] range
        normalized = 2.0 * ranks / (valid_count - 1) - 1.0

        # Ensure mean = 0 (market neutral)
        normalized -= np.mean(normalized)

        # Place back into result
        valid_idx = 0
        for j in range(n_symbols):
            if valid_mask[j]:
                result[i, j] = normalized[valid_idx]
                valid_idx += 1

    return result


@njit
def apply_turnover_control_numba(
    new_weights: np.ndarray,
    prev_weights: np.ndarray,
    turnover_limit: float = 0.5
) -> np.ndarray:
    """
    Apply turnover penalty to reduce trading costs

    Args:
        new_weights: Proposed new weights (time x symbols)
        prev_weights: Previous weights (time x symbols)
        turnover_limit: Maximum allowed turnover per period

    Returns:
        Adjusted weights with turnover control
    """
    n_times, n_symbols = new_weights.shape
    result = new_weights.copy()

    for i in range(1, n_times):  # Start from second timestamp
        # Calculate proposed turnover
        turnover = 0.0
        for j in range(n_symbols):
            if not np.isnan(new_weights[i, j]) and not np.isnan(prev_weights[i-1, j]):
                turnover += np.abs(new_weights[i, j] - prev_weights[i-1, j])

        # Apply penalty if turnover exceeds limit
        if turnover > turnover_limit:
            adjustment_factor = turnover_limit / turnover

            # Blend old and new weights
            for j in range(n_symbols):
                if not np.isnan(new_weights[i, j]) and not np.isnan(prev_weights[i-1, j]):
                    result[i, j] = (adjustment_factor * new_weights[i, j] +
                                   (1 - adjustment_factor) * prev_weights[i-1, j])

    return result


# Wrapper functions that automatically use Numba versions when available
def get_optimized_normalizer(func_name: str):
    """
    Get the optimized version of a normalization function

    Args:
        func_name: Name of the normalization function

    Returns:
        Numba-optimized function if available, else None
    """
    if not USE_NUMBA or not _numba_available:
        return None

    func_map = {
        'winsorize_zscore_weight': winsorize_zscore_weight_numba,
        'ensure_market_neutrality': ensure_market_neutrality_numba,
        'apply_dynamic_universe_filter': apply_dynamic_universe_filter_numba,
        'apply_ewm_smoothing': apply_ewm_smoothing_numba,
        'apply_volume_filter': apply_volume_filter_numba,
        'zscore_normalize': zscore_normalize_numba,
        'rank_normalize': rank_normalize_numba,
        'apply_turnover_control': apply_turnover_control_numba,
    }

    return func_map.get(func_name)
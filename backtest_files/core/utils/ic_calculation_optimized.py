"""
Optimized Information Coefficient (IC) calculation methods
Provides significant speedup over row-by-row correlation computation
"""

import numpy as np
import pandas as pd
from numba import njit, prange
from scipy import stats
import warnings
import logging

logger = logging.getLogger(__name__)

# Check if Numba is available
try:
    from numba import njit, prange
    _numba_available = True
except ImportError:
    logger.warning("Numba not available for IC optimizations")
    _numba_available = False
    # Dummy decorators
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator
    def prange(*args, **kwargs):
        return range(*args, **kwargs)


def calculate_ic_vectorized(
    factor_values: pd.DataFrame,
    forward_returns: pd.DataFrame,
    method: str = 'spearman'
) -> pd.Series:
    """
    Vectorized IC calculation - compute all timestamps at once

    Args:
        factor_values: Factor values (timestamps x symbols)
        forward_returns: Forward returns (timestamps x symbols)
        method: 'spearman' or 'pearson'

    Returns:
        pd.Series: IC values for each timestamp
    """
    # Align data
    common_index = factor_values.index.intersection(forward_returns.index)
    common_columns = factor_values.columns.intersection(forward_returns.columns)

    if len(common_index) == 0 or len(common_columns) == 0:
        return pd.Series(dtype=np.float32)

    # Get aligned data
    factor_aligned = factor_values.loc[common_index, common_columns].astype(np.float32)
    returns_aligned = forward_returns.loc[common_index, common_columns].astype(np.float32)

    # Convert to numpy for faster computation
    factor_arr = factor_aligned.values
    returns_arr = returns_aligned.values

    if method == 'spearman':
        # Use scipy's optimized spearmanr
        ic_values = calculate_spearman_ic_vectorized(factor_arr, returns_arr)
    else:
        # Pearson correlation
        ic_values = calculate_pearson_ic_vectorized(factor_arr, returns_arr)

    return pd.Series(ic_values, index=common_index, dtype=np.float32)


def calculate_pearson_ic_vectorized(factor_arr: np.ndarray, returns_arr: np.ndarray) -> np.ndarray:
    """
    Vectorized Pearson correlation calculation
    """
    n_timestamps = factor_arr.shape[0]
    ic_values = np.zeros(n_timestamps, dtype=np.float32)

    for i in range(n_timestamps):
        # Get row data
        factor_row = factor_arr[i, :]
        returns_row = returns_arr[i, :]

        # Remove NaN pairs
        mask = ~(np.isnan(factor_row) | np.isnan(returns_row))
        if mask.sum() < 3:  # Need at least 3 points
            ic_values[i] = np.nan
            continue

        factor_clean = factor_row[mask]
        returns_clean = returns_row[mask]

        # Calculate correlation using numpy (much faster than pandas)
        if np.std(factor_clean) == 0 or np.std(returns_clean) == 0:
            ic_values[i] = 0.0
        else:
            ic_values[i] = np.corrcoef(factor_clean, returns_clean)[0, 1]

    return ic_values


def calculate_spearman_ic_vectorized(factor_arr: np.ndarray, returns_arr: np.ndarray) -> np.ndarray:
    """
    Vectorized Spearman correlation calculation
    """
    n_timestamps = factor_arr.shape[0]
    ic_values = np.zeros(n_timestamps, dtype=np.float32)

    for i in range(n_timestamps):
        # Get row data
        factor_row = factor_arr[i, :]
        returns_row = returns_arr[i, :]

        # Remove NaN pairs
        mask = ~(np.isnan(factor_row) | np.isnan(returns_row))
        if mask.sum() < 3:  # Need at least 3 points
            ic_values[i] = np.nan
            continue

        factor_clean = factor_row[mask]
        returns_clean = returns_row[mask]

        # Calculate Spearman correlation
        ic_values[i] = stats.spearmanr(factor_clean, returns_clean)[0]

    return ic_values


@njit(parallel=True)
def calculate_pearson_ic_numba(factor_arr: np.ndarray, returns_arr: np.ndarray) -> np.ndarray:
    """
    Numba-accelerated Pearson IC calculation with parallel processing
    """
    n_timestamps, n_symbols = factor_arr.shape
    ic_values = np.zeros(n_timestamps, dtype=np.float32)

    for i in prange(n_timestamps):
        # Initialize sums for correlation calculation
        sum_x = 0.0
        sum_y = 0.0
        sum_xx = 0.0
        sum_yy = 0.0
        sum_xy = 0.0
        count = 0

        # Calculate sums for correlation
        for j in range(n_symbols):
            x = factor_arr[i, j]
            y = returns_arr[i, j]

            if not np.isnan(x) and not np.isnan(y):
                sum_x += x
                sum_y += y
                sum_xx += x * x
                sum_yy += y * y
                sum_xy += x * y
                count += 1

        # Calculate correlation coefficient
        if count < 3:
            ic_values[i] = np.nan
        else:
            mean_x = sum_x / count
            mean_y = sum_y / count

            cov_xy = sum_xy / count - mean_x * mean_y
            var_x = sum_xx / count - mean_x * mean_x
            var_y = sum_yy / count - mean_y * mean_y

            if var_x <= 0 or var_y <= 0:
                ic_values[i] = 0.0
            else:
                ic_values[i] = cov_xy / np.sqrt(var_x * var_y)

    return ic_values


@njit(parallel=True)
def calculate_rank_ic_numba(factor_arr: np.ndarray, returns_arr: np.ndarray) -> np.ndarray:
    """
    Numba-accelerated rank IC calculation (approximation of Spearman)
    """
    n_timestamps, n_symbols = factor_arr.shape
    ic_values = np.zeros(n_timestamps, dtype=np.float32)

    for i in prange(n_timestamps):
        # Get valid pairs
        valid_mask = np.zeros(n_symbols, dtype=np.bool_)
        valid_count = 0

        for j in range(n_symbols):
            if not np.isnan(factor_arr[i, j]) and not np.isnan(returns_arr[i, j]):
                valid_mask[j] = True
                valid_count += 1

        if valid_count < 3:
            ic_values[i] = np.nan
            continue

        # Extract valid values
        factor_valid = np.zeros(valid_count, dtype=np.float32)
        returns_valid = np.zeros(valid_count, dtype=np.float32)
        idx = 0

        for j in range(n_symbols):
            if valid_mask[j]:
                factor_valid[idx] = factor_arr[i, j]
                returns_valid[idx] = returns_arr[i, j]
                idx += 1

        # Convert to ranks
        factor_ranks = convert_to_ranks(factor_valid)
        returns_ranks = convert_to_ranks(returns_valid)

        # Calculate Pearson correlation on ranks (equals Spearman)
        ic_values[i] = calculate_correlation(factor_ranks, returns_ranks)

    return ic_values


@njit
def convert_to_ranks(values: np.ndarray) -> np.ndarray:
    """
    Convert values to ranks (for Spearman correlation)
    """
    n = len(values)
    ranks = np.zeros(n, dtype=np.float32)
    sorted_indices = np.argsort(values)

    for i in range(n):
        ranks[sorted_indices[i]] = i + 1

    # Handle ties by averaging ranks
    for i in range(n):
        j = i
        while j < n - 1 and values[sorted_indices[j]] == values[sorted_indices[j + 1]]:
            j += 1
        if j > i:
            avg_rank = (ranks[sorted_indices[i]] + ranks[sorted_indices[j]]) / 2
            for k in range(i, j + 1):
                ranks[sorted_indices[k]] = avg_rank

    return ranks


@njit
def calculate_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """
    Calculate Pearson correlation coefficient
    """
    n = len(x)
    if n < 3:
        return 0.0

    mean_x = np.mean(x)
    mean_y = np.mean(y)

    cov_xy = 0.0
    var_x = 0.0
    var_y = 0.0

    for i in range(n):
        dx = x[i] - mean_x
        dy = y[i] - mean_y
        cov_xy += dx * dy
        var_x += dx * dx
        var_y += dy * dy

    if var_x <= 0 or var_y <= 0:
        return 0.0

    return cov_xy / np.sqrt(var_x * var_y)


def calculate_ic_rolling(
    factor_values: pd.DataFrame,
    forward_returns: pd.DataFrame,
    window: int = 1,
    method: str = 'spearman'
) -> pd.Series:
    """
    Calculate IC using pandas corrwith - most efficient for cross-sectional

    Args:
        factor_values: Factor values
        forward_returns: Forward returns
        window: Rolling window size (1 = no rolling, just cross-sectional)
        method: 'spearman' or 'pearson'

    Returns:
        pd.Series: IC values
    """
    # Align data and convert to float32
    common_index = factor_values.index.intersection(forward_returns.index)
    common_columns = factor_values.columns.intersection(forward_returns.columns)

    factor_aligned = factor_values.loc[common_index, common_columns].astype(np.float32)
    returns_aligned = forward_returns.loc[common_index, common_columns].astype(np.float32)

    # For cross-sectional correlation, use pandas corrwith
    # This is the most efficient method for row-wise correlation
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=RuntimeWarning)
        ic_values = factor_aligned.corrwith(returns_aligned, axis=1, method=method)

    return ic_values.astype(np.float32)


def calculate_ic_optimized(
    factor_values: pd.DataFrame,
    forward_returns: pd.DataFrame,
    method: str = 'spearman',
    use_numba: bool = True
) -> pd.Series:
    """
    Main optimized IC calculation function
    Automatically selects best implementation

    Args:
        factor_values: Factor values
        forward_returns: Forward returns
        method: 'spearman' or 'pearson'
        use_numba: Use Numba acceleration for Pearson

    Returns:
        pd.Series: IC values
    """
    # Ensure float32 for memory efficiency
    factor_values = factor_values.astype(np.float32)
    forward_returns = forward_returns.astype(np.float32)

    # For Pearson with Numba, use the fastest implementation
    if method == 'pearson' and use_numba and _numba_available:
        # Align data
        common_index = factor_values.index.intersection(forward_returns.index)
        common_columns = factor_values.columns.intersection(forward_returns.columns)

        factor_aligned = factor_values.loc[common_index, common_columns]
        returns_aligned = forward_returns.loc[common_index, common_columns]

        ic_values = calculate_pearson_ic_numba(
            factor_aligned.values,
            returns_aligned.values
        )
        return pd.Series(ic_values, index=common_index, dtype=np.float32)

    # For Spearman with Numba (using rank IC approximation)
    if method == 'spearman' and use_numba and _numba_available:
        # Align data
        common_index = factor_values.index.intersection(forward_returns.index)
        common_columns = factor_values.columns.intersection(forward_returns.columns)

        factor_aligned = factor_values.loc[common_index, common_columns]
        returns_aligned = forward_returns.loc[common_index, common_columns]

        ic_values = calculate_rank_ic_numba(
            factor_aligned.values,
            returns_aligned.values
        )
        return pd.Series(ic_values, index=common_index, dtype=np.float32)

    # For all other cases, use pandas corrwith (most efficient)
    return calculate_ic_rolling(factor_values, forward_returns, window=1, method=method)


def calculate_ic_decay(
    factor_values: pd.DataFrame,
    price_data: pd.DataFrame,
    horizons: list = [1, 2, 4, 8, 24, 48, 72],
    method: str = 'spearman'
) -> pd.DataFrame:
    """
    Calculate IC decay across multiple horizons

    Args:
        factor_values: Factor values
        price_data: Price data for calculating returns
        horizons: List of forward return horizons (in hours)
        method: Correlation method

    Returns:
        DataFrame with IC values for each horizon
    """
    ic_results = {}

    for horizon in horizons:
        # Calculate forward returns
        forward_returns = price_data.pct_change(horizon).shift(-horizon)

        # Calculate IC
        ic = calculate_ic_optimized(factor_values, forward_returns, method=method)
        ic_results[f'IC_{horizon}h'] = ic

    return pd.DataFrame(ic_results, dtype=np.float32)


def calculate_grouped_ic(
    factor_values: pd.DataFrame,
    forward_returns: pd.DataFrame,
    groups: pd.Series,
    method: str = 'spearman'
) -> pd.DataFrame:
    """
    Calculate IC by groups (e.g., by sector, market cap)

    Args:
        factor_values: Factor values
        forward_returns: Forward returns
        groups: Group labels for each symbol
        method: Correlation method

    Returns:
        DataFrame with IC values for each group
    """
    unique_groups = groups.unique()
    ic_by_group = {}

    for group in unique_groups:
        # Get symbols in this group
        group_symbols = groups[groups == group].index
        group_symbols = group_symbols.intersection(factor_values.columns)

        if len(group_symbols) < 3:
            continue

        # Calculate IC for this group
        ic = calculate_ic_optimized(
            factor_values[group_symbols],
            forward_returns[group_symbols],
            method=method
        )
        ic_by_group[group] = ic

    return pd.DataFrame(ic_by_group, dtype=np.float32)
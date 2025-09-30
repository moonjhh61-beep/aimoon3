"""
Numba-optimized helper functions for backtesting engine
High-performance calculations for portfolio management and trading
"""

import numpy as np
from numba import njit, prange
from typing import Tuple
import logging

logger = logging.getLogger(__name__)

# Check if Numba is available
try:
    from numba import njit, prange
    _numba_available = True
except ImportError:
    logger.warning("Numba not available for backtest optimizations")
    _numba_available = False
    # Dummy decorators
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator
    def prange(*args, **kwargs):
        return range(*args, **kwargs)


@njit
def compute_funding_cost_single(pos_qty: float, funding_rate: float, price: float, is_long: bool) -> float:
    """
    Calculate funding cost for a single position (JIT compiled)

    Args:
        pos_qty: Position quantity
        funding_rate: Funding rate
        price: Current price
        is_long: Whether position is long

    Returns:
        Funding cost (negative = payment, positive = receipt)
    """
    if pos_qty == 0 or np.isnan(funding_rate) or np.isnan(price):
        return 0.0

    position_value = np.abs(pos_qty) * price

    if is_long:
        return -funding_rate * position_value  # Longs pay funding
    else:
        return funding_rate * position_value   # Shorts receive funding


@njit
def compute_funding_costs_vectorized(
    quantities: np.ndarray,
    funding_rates: np.ndarray,
    prices: np.ndarray,
    is_long: np.ndarray
) -> Tuple[np.ndarray, float, float]:
    """
    Vectorized funding cost calculation for entire portfolio

    Args:
        quantities: Position quantities array
        funding_rates: Funding rates array
        prices: Current prices array
        is_long: Boolean array indicating long positions

    Returns:
        Tuple of (individual funding costs, total paid, total received)
    """
    n = len(quantities)
    funding_costs = np.zeros(n, dtype=np.float32)
    total_paid = 0.0
    total_received = 0.0

    for i in range(n):
        if quantities[i] == 0 or np.isnan(funding_rates[i]) or np.isnan(prices[i]):
            continue

        position_value = np.abs(quantities[i]) * prices[i]

        if is_long[i]:
            funding = -funding_rates[i] * position_value
        else:
            funding = funding_rates[i] * position_value

        funding_costs[i] = funding

        if funding < 0:
            total_paid += np.abs(funding)
        else:
            total_received += funding

    return funding_costs, total_paid, total_received


@njit
def calculate_portfolio_value(
    initial_cash: float,
    total_realized_pnl: float,
    total_fees: float,
    quantities: np.ndarray,
    entry_prices: np.ndarray,
    current_prices: np.ndarray,
    is_long: np.ndarray,
    is_active: np.ndarray
) -> float:
    """
    Calculate total portfolio value including unrealized P&L

    Args:
        initial_cash: Starting capital
        total_realized_pnl: Cumulative realized P&L
        total_fees: Cumulative fees paid
        quantities: Position quantities
        entry_prices: Entry prices for positions
        current_prices: Current market prices
        is_long: Long position indicators
        is_active: Active position indicators

    Returns:
        Total portfolio value
    """
    # Calculate unrealized PnL
    total_unrealized_pnl = 0.0

    for i in range(len(quantities)):
        if not is_active[i] or quantities[i] == 0:
            continue
        if np.isnan(current_prices[i]) or np.isnan(entry_prices[i]):
            continue

        if is_long[i]:
            # Long position PnL
            unrealized_pnl = quantities[i] * (current_prices[i] - entry_prices[i])
        else:
            # Short position PnL
            unrealized_pnl = np.abs(quantities[i]) * (entry_prices[i] - current_prices[i])

        total_unrealized_pnl += unrealized_pnl

    # Portfolio value = Initial cash + Realized PnL + Unrealized PnL - Fees
    portfolio_value = initial_cash + total_realized_pnl + total_unrealized_pnl - total_fees

    if np.isnan(portfolio_value):
        return initial_cash

    return portfolio_value


@njit
def calculate_position_values(
    quantities: np.ndarray,
    prices: np.ndarray
) -> np.ndarray:
    """
    Calculate market value of each position

    Args:
        quantities: Position quantities
        prices: Current prices

    Returns:
        Array of position values
    """
    n = len(quantities)
    position_values = np.zeros(n, dtype=np.float32)

    for i in range(n):
        if quantities[i] != 0 and not np.isnan(prices[i]):
            position_values[i] = np.abs(quantities[i]) * prices[i]

    return position_values


@njit
def calculate_rebalance_quantities_v2(
    target_weights: np.ndarray,
    current_weights: np.ndarray,
    base_value: float,
    portfolio_value: float,
    prices: np.ndarray,
    rebalance_threshold: float = 0.02,
    portfolio_mode_is_fixed: bool = True
) -> np.ndarray:
    """
    Calculate rebalancing quantities with threshold control

    Args:
        target_weights: Target portfolio weights
        current_weights: Current portfolio weights
        base_value: Base value for position sizing
        portfolio_value: Current portfolio value
        prices: Current asset prices
        rebalance_threshold: Minimum weight change to trigger rebalance
        portfolio_mode_is_fixed: Whether using fixed or compounded mode

    Returns:
        Array of quantity changes needed for rebalancing
    """
    n = len(target_weights)
    quantity_changes = np.zeros(n, dtype=np.float32)

    # Determine threshold base
    if portfolio_mode_is_fixed:
        threshold_base = max(base_value, portfolio_value)
    else:
        threshold_base = portfolio_value

    for i in range(n):
        if np.isnan(target_weights[i]) or np.isnan(current_weights[i]):
            continue
        if np.isnan(prices[i]) or prices[i] <= 0:
            continue

        target_value = target_weights[i] * base_value
        current_value = current_weights[i] * portfolio_value
        value_change = target_value - current_value

        # Check if change exceeds threshold
        if rebalance_threshold > 0:
            if np.abs(value_change) < threshold_base * rebalance_threshold:
                continue

            weight_diff = np.abs(target_weights[i] - current_weights[i])
            if weight_diff < rebalance_threshold:
                continue

        quantity_change = value_change / prices[i]

        # Sanity check on quantity
        if np.abs(quantity_change) >= 1e-8 and np.abs(quantity_change) <= 1e10:
            quantity_changes[i] = quantity_change

    return quantity_changes


@njit
def compute_cash_flow(
    quantity: float,
    price: float,
    is_buy: bool,
    maker_fee: float,
    taker_fee: float,
    slippage: float,
    use_maker_taker: bool
) -> float:
    """
    Calculate cash flow from a trade including fees and slippage

    Args:
        quantity: Trade quantity
        price: Market price
        is_buy: Whether this is a buy order
        maker_fee: Maker fee rate
        taker_fee: Taker fee rate
        slippage: Slippage percentage
        use_maker_taker: Whether to use maker/taker fee model

    Returns:
        Net cash flow (negative for buys, positive for sells)
    """
    if quantity == 0 or np.isnan(price):
        return 0.0

    # Apply slippage
    if is_buy:
        exec_price = price * (1 + slippage)
    else:
        exec_price = price * (1 - slippage)

    # Calculate trade value
    trade_value = quantity * exec_price

    # Calculate fee
    if use_maker_taker:
        fee_rate = maker_fee  # Simplified: assume all orders are maker
    else:
        fee_rate = taker_fee

    fee = np.abs(trade_value) * fee_rate

    # Calculate net cash flow
    if is_buy:
        return -(trade_value + fee)
    else:
        return trade_value - fee


@njit(parallel=True)
def apply_ewm_smoothing_numba(
    weights: np.ndarray,
    alpha: float,
    threshold: float
) -> np.ndarray:
    """
    Apply exponential weighted moving average smoothing (parallel)

    Args:
        weights: Weight matrix (time x symbols)
        alpha: EWM alpha parameter
        threshold: Minimum threshold for positions

    Returns:
        Smoothed weights
    """
    n_times, n_symbols = weights.shape
    smoothed = np.zeros_like(weights, dtype=np.float32)

    # Process each symbol in parallel
    for j in prange(n_symbols):
        # Initialize first value
        if n_times > 0:
            smoothed[0, j] = weights[0, j]

        # Apply EWM
        for i in range(1, n_times):
            smoothed[i, j] = alpha * weights[i, j] + (1 - alpha) * smoothed[i-1, j]

            # Apply threshold
            if np.abs(smoothed[i, j]) < threshold:
                smoothed[i, j] = 0.0

    return smoothed


@njit
def calculate_turnover_vectorized(weights: np.ndarray) -> np.ndarray:
    """
    Calculate portfolio turnover at each timestamp

    Args:
        weights: Weight matrix (time x symbols)

    Returns:
        Array of turnover values
    """
    n_times, n_symbols = weights.shape
    turnover = np.zeros(n_times - 1, dtype=np.float32)

    for i in range(1, n_times):
        for j in range(n_symbols):
            turnover[i-1] += np.abs(weights[i, j] - weights[i-1, j])

    # Divide by 2 to avoid double counting (buy and sell)
    turnover *= 0.5

    return turnover


@njit
def compute_position_pnl(
    entry_price: float,
    current_price: float,
    quantity: float,
    is_long: bool
) -> float:
    """
    Calculate P&L for a single position

    Args:
        entry_price: Position entry price
        current_price: Current market price
        quantity: Position quantity
        is_long: Whether position is long

    Returns:
        Position P&L
    """
    if quantity == 0 or np.isnan(entry_price) or np.isnan(current_price):
        return 0.0

    if is_long:
        return quantity * (current_price - entry_price)
    else:  # short
        return np.abs(quantity) * (entry_price - current_price)


@njit
def find_valid_symbols(
    prices: np.ndarray,
    weights: np.ndarray,
    min_price: float = 0.0
) -> np.ndarray:
    """
    Find indices of valid symbols for trading

    Args:
        prices: Price array
        weights: Weight array
        min_price: Minimum price threshold

    Returns:
        Boolean mask of valid symbols
    """
    n_symbols = prices.shape[0]
    valid_mask = np.ones(n_symbols, dtype=np.bool_)

    for i in range(n_symbols):
        if np.isnan(prices[i]) or prices[i] <= min_price or np.isnan(weights[i]):
            valid_mask[i] = False

    return valid_mask


@njit
def calculate_weighted_returns(
    returns: np.ndarray,
    weights: np.ndarray
) -> np.ndarray:
    """
    Calculate portfolio returns from individual returns and weights

    Args:
        returns: Individual asset returns (time x symbols)
        weights: Portfolio weights (time x symbols)

    Returns:
        Portfolio returns array
    """
    n_times = returns.shape[0]
    weighted_returns = np.zeros(n_times, dtype=np.float32)

    for i in range(n_times):
        total = 0.0
        for j in range(returns.shape[1]):
            if not np.isnan(returns[i, j]) and not np.isnan(weights[i, j]):
                total += returns[i, j] * weights[i, j]
        weighted_returns[i] = total

    return weighted_returns


@njit
def calculate_sharpe_ratio(
    returns: np.ndarray,
    risk_free_rate: float = 0.0,
    periods_per_year: float = 365.25 * 24  # Hourly data
) -> float:
    """
    Calculate Sharpe ratio from returns

    Args:
        returns: Array of returns
        risk_free_rate: Risk-free rate (annualized)
        periods_per_year: Number of periods in a year

    Returns:
        Annualized Sharpe ratio
    """
    if len(returns) < 2:
        return 0.0

    # Remove NaN values
    valid_returns = returns[~np.isnan(returns)]
    if len(valid_returns) < 2:
        return 0.0

    # Calculate statistics
    mean_return = np.mean(valid_returns)
    std_return = np.std(valid_returns)

    if std_return == 0:
        return 0.0

    # Annualize
    excess_return = mean_return - risk_free_rate / periods_per_year
    sharpe = excess_return / std_return * np.sqrt(periods_per_year)

    return sharpe


@njit
def calculate_max_drawdown(cumulative_returns: np.ndarray) -> Tuple[float, int, int]:
    """
    Calculate maximum drawdown and its location

    Args:
        cumulative_returns: Cumulative returns array

    Returns:
        Tuple of (max_drawdown, peak_idx, trough_idx)
    """
    n = len(cumulative_returns)
    if n < 2:
        return 0.0, 0, 0

    # Convert to portfolio values
    portfolio_values = 1.0 + cumulative_returns

    max_dd = 0.0
    peak_idx = 0
    trough_idx = 0
    current_peak_idx = 0
    current_peak = portfolio_values[0]

    for i in range(1, n):
        if portfolio_values[i] > current_peak:
            current_peak = portfolio_values[i]
            current_peak_idx = i

        drawdown = (portfolio_values[i] - current_peak) / current_peak

        if drawdown < max_dd:
            max_dd = drawdown
            peak_idx = current_peak_idx
            trough_idx = i

    return max_dd, peak_idx, trough_idx


# Helper function to check if Numba is available
def is_numba_available() -> bool:
    """Check if Numba JIT compilation is available"""
    return _numba_available


# Wrapper to get optimized version of a function
def get_optimized_function(func_name: str):
    """
    Get the Numba-optimized version of a function if available

    Args:
        func_name: Name of the function

    Returns:
        Optimized function or None
    """
    if not _numba_available:
        return None

    func_map = {
        'compute_funding_costs': compute_funding_costs_vectorized,
        'calculate_portfolio_value': calculate_portfolio_value,
        'calculate_rebalance_quantities': calculate_rebalance_quantities_v2,
        'calculate_turnover': calculate_turnover_vectorized,
        'calculate_weighted_returns': calculate_weighted_returns,
        'calculate_sharpe_ratio': calculate_sharpe_ratio,
        'calculate_max_drawdown': calculate_max_drawdown,
    }

    return func_map.get(func_name)
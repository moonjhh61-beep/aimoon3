"""
Performance Tracker for Portfolio Backtesting
Tracks portfolio performance metrics and generates reports
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any
import logging
from dataclasses import dataclass
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class PerformanceMetrics:
    """Performance metrics container"""
    total_return: float
    annual_return: float
    annual_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    max_drawdown_duration: int
    win_rate: float
    profit_factor: float
    calmar_ratio: float
    avg_win: float
    avg_loss: float
    best_day: float
    worst_day: float
    total_trades: int
    turnover: float


class PerformanceTracker:
    """
    Tracks and analyzes portfolio performance

    Key features:
    - Real-time performance metrics calculation
    - Drawdown tracking
    - Risk-adjusted return metrics
    - Trade analysis
    """

    def __init__(self,
                 init_cash: float = 100000,
                 portfolio_mode: str = 'fixed',
                 risk_free_rate: float = 0.0,
                 periods_per_year: int = 365 * 24):  # Hourly data
        """
        Initialize performance tracker

        Args:
            init_cash: Initial capital
            portfolio_mode: 'fixed' or 'compounded'
            risk_free_rate: Risk-free rate for Sharpe calculation
            periods_per_year: Number of periods per year (8760 for hourly)
        """
        self.init_cash = init_cash
        self.portfolio_mode = portfolio_mode
        self.risk_free_rate = risk_free_rate
        self.periods_per_year = periods_per_year

        # Performance tracking
        self.portfolio_values = []
        self.returns = []
        self.timestamps = []
        self.equity_curve = pd.Series(dtype=float)

        # Trade tracking
        self.trade_history = []
        self.position_history = []

        # Drawdown tracking
        self.peak_value = init_cash
        self.current_drawdown = 0.0
        self.max_drawdown = 0.0
        self.drawdown_start = None
        self.max_drawdown_duration = 0

        # Cost tracking
        self.total_fees = 0.0
        self.total_slippage = 0.0
        self.total_funding = 0.0

        logger.info(f"PerformanceTracker initialized: mode={portfolio_mode}")

    def update(self,
              timestamp: pd.Timestamp,
              portfolio_value: float,
              positions: Optional[pd.DataFrame] = None,
              trades: Optional[List[Dict]] = None,
              fees: float = 0.0,
              slippage: float = 0.0,
              funding: float = 0.0):
        """
        Update performance with new data point

        Args:
            timestamp: Current timestamp
            portfolio_value: Current portfolio value
            positions: Current positions DataFrame
            trades: Trades executed in this period
            fees: Fees paid
            slippage: Slippage cost
            funding: Funding payment
        """
        # Store portfolio value
        self.portfolio_values.append(portfolio_value)
        self.timestamps.append(timestamp)

        # Calculate returns
        if len(self.portfolio_values) > 1:
            # Always calculate period-over-period returns for both modes
            # The difference between modes is in position sizing, not return calculation
            prev_value = self.portfolio_values[-2]
            period_return = (portfolio_value - prev_value) / prev_value if prev_value > 0 else 0
            self.returns.append(period_return)
        else:
            self.returns.append(0.0)

        # Update drawdown
        self._update_drawdown(portfolio_value, timestamp)

        # Track trades
        if trades:
            self.trade_history.extend(trades)

        # Track positions
        if positions is not None and not positions.empty:
            self.position_history.append({
                'timestamp': timestamp,
                'positions': positions.copy()
            })

        # Track costs
        self.total_fees += fees
        self.total_slippage += slippage
        self.total_funding += funding

    def _update_drawdown(self, current_value: float, timestamp: pd.Timestamp):
        """Update drawdown metrics"""
        # Update peak
        if current_value > self.peak_value:
            self.peak_value = current_value
            self.drawdown_start = None
            self.current_drawdown = 0.0
        else:
            # Calculate drawdown
            self.current_drawdown = (self.peak_value - current_value) / self.peak_value

            # Track drawdown duration
            if self.drawdown_start is None:
                self.drawdown_start = timestamp

            # Update max drawdown
            if self.current_drawdown > self.max_drawdown:
                self.max_drawdown = self.current_drawdown
                if self.drawdown_start:
                    duration = (timestamp - self.drawdown_start).total_seconds() / 3600  # Hours
                    self.max_drawdown_duration = max(self.max_drawdown_duration, duration)

    def calculate_metrics(self) -> PerformanceMetrics:
        """
        Calculate comprehensive performance metrics

        Returns:
            PerformanceMetrics object
        """
        if len(self.returns) < 2:
            # Not enough data
            return PerformanceMetrics(
                total_return=0, annual_return=0, annual_volatility=0,
                sharpe_ratio=0, sortino_ratio=0, max_drawdown=0,
                max_drawdown_duration=0, win_rate=0, profit_factor=0,
                calmar_ratio=0, avg_win=0, avg_loss=0, best_day=0,
                worst_day=0, total_trades=len(self.trade_history),
                turnover=0
            )

        # Convert to numpy for calculations
        returns = np.array(self.returns)

        # Basic returns
        total_return = (self.portfolio_values[-1] - self.init_cash) / self.init_cash

        # Annualized metrics
        n_periods = len(returns)
        years = n_periods / self.periods_per_year
        annual_return = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0
        annual_volatility = np.std(returns) * np.sqrt(self.periods_per_year)

        # Sharpe ratio
        excess_returns = returns - self.risk_free_rate / self.periods_per_year
        if np.std(excess_returns) > 1e-8:  # Avoid division by near-zero
            raw_sharpe = np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(self.periods_per_year)
            # Cap at reasonable values to avoid numerical issues
            sharpe_ratio = np.clip(raw_sharpe, -10, 10)
        else:
            sharpe_ratio = 0

        # Sortino ratio (downside deviation)
        downside_returns = returns[returns < 0]
        if len(downside_returns) > 0:
            downside_std = np.std(downside_returns)
            sortino_ratio = np.mean(excess_returns) / downside_std * np.sqrt(self.periods_per_year) if downside_std > 0 else 0
        else:
            sortino_ratio = float('inf') if np.mean(excess_returns) > 0 else 0

        # Win rate
        positive_returns = returns[returns > 0]
        win_rate = len(positive_returns) / len(returns) if len(returns) > 0 else 0

        # Profit factor
        gains = returns[returns > 0].sum()
        losses = abs(returns[returns < 0].sum())
        profit_factor = gains / losses if losses > 0 else float('inf') if gains > 0 else 0

        # Calmar ratio
        calmar_ratio = annual_return / self.max_drawdown if self.max_drawdown > 0 else float('inf') if annual_return > 0 else 0

        # Average win/loss
        avg_win = np.mean(positive_returns) if len(positive_returns) > 0 else 0
        avg_loss = np.mean(returns[returns < 0]) if len(returns[returns < 0]) > 0 else 0

        # Best/worst periods
        best_day = np.max(returns) if len(returns) > 0 else 0
        worst_day = np.min(returns) if len(returns) > 0 else 0

        # Calculate turnover
        turnover = self._calculate_turnover()

        return PerformanceMetrics(
            total_return=total_return,
            annual_return=annual_return,
            annual_volatility=annual_volatility,
            sharpe_ratio=sharpe_ratio,
            sortino_ratio=sortino_ratio,
            max_drawdown=self.max_drawdown,
            max_drawdown_duration=self.max_drawdown_duration,
            win_rate=win_rate,
            profit_factor=profit_factor,
            calmar_ratio=calmar_ratio,
            avg_win=avg_win,
            avg_loss=avg_loss,
            best_day=best_day,
            worst_day=worst_day,
            total_trades=len(self.trade_history),
            turnover=turnover
        )

    def _calculate_turnover(self) -> float:
        """Calculate portfolio turnover"""
        if not self.trade_history:
            return 0.0

        # Calculate total traded value
        total_traded = sum(abs(trade.get('value', 0)) for trade in self.trade_history)

        # Average portfolio value
        avg_portfolio = np.mean(self.portfolio_values) if self.portfolio_values else self.init_cash

        # Annualize
        n_periods = len(self.portfolio_values)
        if n_periods > 0:
            years = n_periods / self.periods_per_year
            annual_turnover = (total_traded / avg_portfolio) / years if years > 0 else 0
        else:
            annual_turnover = 0

        return annual_turnover

    def get_equity_curve(self) -> pd.Series:
        """Get equity curve as pandas Series"""
        if not self.timestamps:
            return pd.Series(dtype=float)

        return pd.Series(self.portfolio_values, index=self.timestamps, name='portfolio_value')

    def get_returns_series(self) -> pd.Series:
        """Get returns as pandas Series"""
        if len(self.timestamps) <= 1:
            return pd.Series(dtype=float)

        # Ensure returns and timestamps are aligned
        if len(self.returns) == len(self.timestamps):
            # Returns include first period (which is 0)
            return pd.Series(self.returns, index=self.timestamps, name='returns')
        elif len(self.returns) == len(self.timestamps) - 1:
            # Returns start from second period
            return pd.Series(self.returns, index=self.timestamps[1:], name='returns')
        else:
            # Fallback: align as best as possible
            min_len = min(len(self.returns), len(self.timestamps))
            return pd.Series(self.returns[:min_len], index=self.timestamps[:min_len], name='returns')

    def get_drawdown_series(self) -> pd.Series:
        """Get drawdown series"""
        if not self.timestamps:
            return pd.Series(dtype=float)

        # Calculate drawdown for each point
        values = np.array(self.portfolio_values)
        peak = np.maximum.accumulate(values)
        drawdown = (peak - values) / peak

        return pd.Series(drawdown, index=self.timestamps, name='drawdown')

    def generate_report(self) -> Dict[str, Any]:
        """Generate comprehensive performance report"""
        metrics = self.calculate_metrics()

        return {
            'metrics': {
                'Total Return [%]': metrics.total_return * 100,
                'Annual Return [%]': metrics.annual_return * 100,
                'Annual Volatility [%]': metrics.annual_volatility * 100,
                'Sharpe Ratio': metrics.sharpe_ratio,
                'Sortino Ratio': metrics.sortino_ratio,
                'Max Drawdown [%]': metrics.max_drawdown * 100,
                'Max DD Duration [hours]': metrics.max_drawdown_duration,
                'Win Rate [%]': metrics.win_rate * 100,
                'Profit Factor': metrics.profit_factor,
                'Calmar Ratio': metrics.calmar_ratio,
                'Best Period [%]': metrics.best_day * 100,
                'Worst Period [%]': metrics.worst_day * 100,
                'Total Trades': metrics.total_trades,
                'Annual Turnover': metrics.turnover
            },
            'costs': {
                'Total Fees': self.total_fees,
                'Total Slippage': self.total_slippage,
                'Total Funding': self.total_funding,
                'Total Costs': self.total_fees + self.total_slippage + abs(self.total_funding),
                'Cost Impact [%]': ((self.total_fees + self.total_slippage + abs(self.total_funding)) / self.init_cash) * 100
            },
            'portfolio': {
                'Initial Value': self.init_cash,
                'Final Value': self.portfolio_values[-1] if self.portfolio_values else self.init_cash,
                'Peak Value': self.peak_value,
                'Current Drawdown [%]': self.current_drawdown * 100
            }
        }

    def reset(self):
        """Reset tracker to initial state"""
        self.portfolio_values = []
        self.returns = []
        self.timestamps = []
        self.equity_curve = pd.Series(dtype=float)
        self.trade_history = []
        self.position_history = []
        self.peak_value = self.init_cash
        self.current_drawdown = 0.0
        self.max_drawdown = 0.0
        self.drawdown_start = None
        self.max_drawdown_duration = 0
        self.total_fees = 0.0
        self.total_slippage = 0.0
        self.total_funding = 0.0
        logger.info("Performance tracker reset")
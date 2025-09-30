"""
Position Manager for Portfolio Backtesting
Handles position tracking, sizing, and portfolio value calculation
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional, Any
import logging

logger = logging.getLogger(__name__)


class Position:
    """Represents a single position in a symbol"""

    def __init__(self, symbol: str, quantity: float, price: float, is_long: bool = True):
        self.symbol = symbol
        self.quantity = abs(quantity)  # Store as absolute value
        self.is_long = is_long
        self.entry_price = price
        self.current_price = price
        self.realized_pnl = 0.0
        self.unrealized_pnl = 0.0
        self.is_closed = False

    def update_price(self, price: float):
        """Update current price and unrealized PnL"""
        self.current_price = price
        if self.is_long:
            self.unrealized_pnl = (price - self.entry_price) * self.quantity
        else:
            self.unrealized_pnl = (self.entry_price - price) * self.quantity

    def close(self, price: float) -> float:
        """Close position and return realized PnL"""
        self.update_price(price)
        self.realized_pnl = self.unrealized_pnl
        self.unrealized_pnl = 0.0
        self.is_closed = True
        self.quantity = 0
        return self.realized_pnl

    def reduce(self, quantity: float, price: float) -> float:
        """Reduce position size and return realized PnL"""
        quantity = abs(quantity)
        if quantity >= self.quantity:
            return self.close(price)

        # Partial close
        ratio = quantity / self.quantity
        realized = self.unrealized_pnl * ratio
        self.realized_pnl += realized
        self.quantity -= quantity
        self.update_price(price)
        return realized

    @property
    def value(self) -> float:
        """Current position value"""
        return self.quantity * self.current_price

    @property
    def signed_quantity(self) -> float:
        """Signed quantity (negative for short)"""
        return self.quantity if self.is_long else -self.quantity


class PositionManager:
    """
    Manages portfolio positions and calculations

    Key features:
    - Fixed or compounded portfolio mode
    - Leverage support
    - Position tracking and PnL calculation
    - Target position calculation from weights
    """

    def __init__(self,
                 init_cash: float = 100000,
                 rebalance_threshold: float = 0.0,
                 portfolio_mode: str = 'fixed',
                 leverage: float = 1.0,
                 min_position_size: float = 0.0):
        """
        Initialize position manager

        Args:
            init_cash: Initial capital
            rebalance_threshold: Minimum weight change to trigger rebalance
            portfolio_mode: 'fixed' or 'compounded'
            leverage: Portfolio leverage
            min_position_size: Minimum position size in dollars
        """
        self.init_cash = init_cash
        self.cash = init_cash
        self.rebalance_threshold = rebalance_threshold
        self.portfolio_mode = portfolio_mode
        self.leverage = leverage
        self.min_position_size = min_position_size

        # Position tracking
        self.positions: Dict[str, Position] = {}
        self.position_history = []

        # PnL tracking
        self.realized_pnl = 0.0
        self.unrealized_pnl = 0.0
        self.total_pnl = 0.0

        logger.info(f"PositionManager initialized: mode={portfolio_mode}, leverage={leverage}x")

    @property
    def total_realized_pnl(self):
        """Alias for compatibility with external engine"""
        return self.realized_pnl

    @total_realized_pnl.setter
    def total_realized_pnl(self, value):
        """Alias setter for compatibility with external engine"""
        self.realized_pnl = value

    @property
    def initial_cash(self):
        """Alias for compatibility with external engine"""
        return self.init_cash

    def calculate_target_positions(self,
                                  weights: pd.Series,
                                  prices: pd.Series,
                                  current_portfolio_value: Optional[float] = None) -> Dict[str, float]:
        """
        Calculate target positions from weights

        Args:
            weights: Target weights by symbol
            prices: Current prices by symbol
            current_portfolio_value: Current portfolio value (if None, calculate)

        Returns:
            Dictionary of target positions (signed quantities)
        """
        if current_portfolio_value is None:
            current_portfolio_value = self.get_portfolio_value(prices)

        # If portfolio is depleted, cannot trade
        if current_portfolio_value <= 0:
            logger.warning("Portfolio value is 0 or negative, cannot open positions")
            return {symbol: 0.0 for symbol in weights.index}

        # Base capital for position sizing
        if self.portfolio_mode == 'fixed':
            # In fixed mode, use initial capital for sizing
            # but limit by current portfolio value to avoid over-leveraging
            base_capital = min(self.init_cash, current_portfolio_value)
        else:  # compounded
            base_capital = current_portfolio_value

        # Apply leverage
        trading_capital = base_capital * self.leverage

        target_positions = {}

        for symbol in weights.index:
            if symbol not in prices or pd.isna(prices[symbol]) or prices[symbol] <= 0:
                continue

            weight = weights[symbol]
            if abs(weight) < 1e-8:  # Skip near-zero weights
                target_positions[symbol] = 0.0
                continue

            # Calculate target notional value
            target_notional = trading_capital * weight

            # Skip if below minimum position size
            if abs(target_notional) < self.min_position_size:
                target_positions[symbol] = 0.0
                continue

            # Calculate target quantity (signed)
            target_quantity = target_notional / prices[symbol]
            target_positions[symbol] = target_quantity

        return target_positions

    def update_positions(self, target_positions: Dict[str, float], prices: Dict[str, float]) -> Dict[str, Any]:
        """
        Update positions to match targets

        Args:
            target_positions: Target positions by symbol (signed quantities)
            prices: Current prices

        Returns:
            Dictionary with trade details
        """
        trades = []
        total_traded_value = 0.0

        # Update prices for existing positions
        for symbol, position in self.positions.items():
            if symbol in prices and not pd.isna(prices[symbol]):
                position.update_price(prices[symbol])

        # Process each target position
        for symbol, target_qty in target_positions.items():
            if symbol not in prices or pd.isna(prices[symbol]) or prices[symbol] <= 0:
                continue

            price = prices[symbol]
            current_position = self.positions.get(symbol)

            # Calculate current signed quantity
            if current_position and not current_position.is_closed:
                current_qty = current_position.signed_quantity
            else:
                current_qty = 0.0

            # Calculate trade quantity needed
            trade_qty = target_qty - current_qty

            if abs(trade_qty) < 1e-8:  # No trade needed
                continue

            # Check rebalance threshold
            if self.rebalance_threshold > 0 and current_qty != 0:
                weight_change = abs(trade_qty) / abs(current_qty)
                if weight_change < self.rebalance_threshold:
                    continue

            # Execute trade
            trade_value = abs(trade_qty * price)
            total_traded_value += trade_value

            # Update or create position
            if abs(target_qty) < 1e-8:  # Close position
                if current_position:
                    realized_pnl = current_position.close(price)
                    self.realized_pnl += realized_pnl
                    del self.positions[symbol]

            elif current_position is None or current_position.is_closed:  # New position
                is_long = target_qty > 0
                self.positions[symbol] = Position(symbol, abs(target_qty), price, is_long)

            else:  # Adjust existing position
                # Check if we're flipping sides
                target_is_long = target_qty > 0
                if current_position.is_long != target_is_long:
                    # Close existing and open new
                    realized_pnl = current_position.close(price)
                    self.realized_pnl += realized_pnl
                    self.positions[symbol] = Position(symbol, abs(target_qty), price, target_is_long)
                else:
                    # Same side - adjust quantity
                    qty_diff = abs(target_qty) - current_position.quantity
                    if qty_diff > 0:  # Increase position
                        # Average entry price
                        new_value = current_position.value + qty_diff * price
                        new_qty = current_position.quantity + qty_diff
                        current_position.entry_price = new_value / new_qty
                        current_position.quantity = new_qty
                    else:  # Reduce position
                        realized_pnl = current_position.reduce(-qty_diff, price)
                        self.realized_pnl += realized_pnl

            trades.append({
                'symbol': symbol,
                'quantity': trade_qty,
                'price': price,
                'value': trade_value,
                'type': 'BUY' if trade_qty > 0 else 'SELL'
            })

        # Close positions not in target
        for symbol in list(self.positions.keys()):
            if symbol not in target_positions or abs(target_positions.get(symbol, 0)) < 1e-8:
                if symbol in prices and not pd.isna(prices[symbol]):
                    position = self.positions[symbol]
                    if not position.is_closed:
                        realized_pnl = position.close(prices[symbol])
                        self.realized_pnl += realized_pnl
                        trades.append({
                            'symbol': symbol,
                            'quantity': -position.signed_quantity,
                            'price': prices[symbol],
                            'value': position.value,
                            'type': 'CLOSE'
                        })
                del self.positions[symbol]

        return {
            'trades': trades,
            'traded_value': total_traded_value,
            'n_trades': len(trades)
        }

    def get_portfolio_value(self, prices: Dict[str, float]) -> float:
        """
        Calculate current portfolio value

        Args:
            prices: Current prices

        Returns:
            Total portfolio value
        """
        # Update unrealized PnL
        self.unrealized_pnl = 0.0
        for symbol, position in self.positions.items():
            if symbol in prices and not pd.isna(prices[symbol]) and not position.is_closed:
                position.update_price(prices[symbol])
                self.unrealized_pnl += position.unrealized_pnl

        # Total PnL
        self.total_pnl = self.realized_pnl + self.unrealized_pnl

        # Portfolio value
        # Both modes should reflect actual PnL
        # The difference is in position sizing, not in value tracking
        portfolio_value = self.init_cash + self.total_pnl

        # In reality, portfolio value cannot go below 0
        # If losses exceed capital, positions would be liquidated
        if portfolio_value < 0:
            logger.warning(f"Portfolio value would be negative: ${portfolio_value:,.2f}, setting to 0")
            portfolio_value = 0.0

        return portfolio_value

    def get_positions_df(self) -> pd.DataFrame:
        """Get current positions as DataFrame"""
        if not self.positions:
            return pd.DataFrame()

        data = []
        for symbol, position in self.positions.items():
            if not position.is_closed:
                data.append({
                    'symbol': symbol,
                    'quantity': position.signed_quantity,
                    'entry_price': position.entry_price,
                    'current_price': position.current_price,
                    'value': position.value,
                    'unrealized_pnl': position.unrealized_pnl,
                    'realized_pnl': position.realized_pnl,
                    'is_long': position.is_long
                })

        return pd.DataFrame(data)

    def calculate_rebalance_orders(self, target_weights: pd.Series, current_prices: pd.Series,
                                  timestamp: Optional[pd.Timestamp] = None) -> pd.Series:
        """
        Calculate orders needed to rebalance to target weights

        Args:
            target_weights: Target portfolio weights
            current_prices: Current asset prices
            timestamp: Current timestamp (optional, for tracking)

        Returns:
            Series of order quantities (positive for buy, negative for sell)
        """
        # Calculate target positions
        target_positions = self.calculate_target_positions(target_weights, current_prices)

        # Calculate current positions
        current_positions = pd.Series(dtype=float)
        for symbol, position in self.positions.items():
            if not position.is_closed:
                current_positions[symbol] = position.signed_quantity

        # Calculate orders as difference
        orders = pd.Series(index=target_weights.index, dtype=float)
        for symbol in target_weights.index:
            target = target_positions.get(symbol, 0)
            current = current_positions.get(symbol, 0)
            orders[symbol] = target - current

        return orders

    def reset(self):
        """Reset position manager to initial state"""
        self.cash = self.init_cash
        self.positions = {}
        self.position_history = []
        self.realized_pnl = 0.0
        self.unrealized_pnl = 0.0
        self.total_pnl = 0.0
        logger.info("Position manager reset")
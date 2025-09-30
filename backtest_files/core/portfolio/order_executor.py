"""
Order Executor for Portfolio Backtesting
Handles order execution, slippage, and transaction costs
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import logging

logger = logging.getLogger(__name__)


class OrderExecutor:
    """
    Executes orders with realistic market simulation

    Key features:
    - Maker/Taker fee modeling
    - Slippage simulation
    - Order type support (market, limit)
    - Leverage-aware execution
    """

    def __init__(self,
                 maker_fee: float = 0.0002,
                 taker_fee: float = 0.0004,
                 slippage: float = 0.0005,
                 use_maker_taker: bool = True,
                 maker_ratio: float = 0.3,
                 leverage: float = 1.0,
                 max_participation: float = 0.1):
        """
        Initialize order executor

        Args:
            maker_fee: Maker fee rate
            taker_fee: Taker fee rate
            slippage: Slippage rate
            use_maker_taker: Whether to use maker/taker distinction
            maker_ratio: Ratio of orders executed as maker
            leverage: Account leverage
            max_participation: Maximum participation in volume
        """
        self.maker_fee = maker_fee
        self.taker_fee = taker_fee
        self.slippage = slippage
        self.use_maker_taker = use_maker_taker
        self.maker_ratio = maker_ratio
        self.leverage = leverage
        self.max_participation = max_participation

        # Execution tracking
        self.total_fees = 0.0
        self.total_slippage = 0.0
        self.execution_history = []

        logger.info(f"OrderExecutor initialized: maker={maker_fee:.4f}, taker={taker_fee:.4f}, slippage={slippage:.4f}")

    def execute_trades(self,
                       trades: List[Dict[str, Any]],
                       prices: Dict[str, float],
                       volumes: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """
        Execute a batch of orders

        Args:
            trades: List of trade dictionaries with 'symbol', 'quantity', 'price', etc.
            prices: Current market prices
            volumes: Current market volumes (optional)

        Returns:
            Execution results dictionary
        """
        executed_trades = []
        total_fees = 0.0
        total_slippage_cost = 0.0
        total_notional = 0.0

        for trade in trades:
            symbol = trade['symbol']
            quantity = trade['quantity']  # Signed quantity
            base_price = trade['price']

            if abs(quantity) < 1e-8:
                continue

            # Check if price is valid
            if symbol not in prices or pd.isna(prices[symbol]) or prices[symbol] <= 0:
                logger.warning(f"Invalid price for {symbol}, skipping trade")
                continue

            # Apply slippage
            slippage_cost = self.calculate_slippage(quantity, base_price, volumes.get(symbol) if volumes else None)
            execution_price = base_price + slippage_cost

            # Calculate fees
            fee_cost = self.calculate_fees(abs(quantity) * execution_price)

            # Check volume constraints if provided
            actual_quantity = quantity
            if volumes and symbol in volumes:
                max_qty = volumes[symbol] * self.max_participation
                if abs(quantity) > max_qty:
                    actual_quantity = np.sign(quantity) * max_qty
                    logger.warning(f"Order size limited for {symbol}: {abs(quantity):.2f} -> {max_qty:.2f}")

            # Record execution
            executed_value = abs(actual_quantity * execution_price)
            total_notional += executed_value
            total_fees += fee_cost
            total_slippage_cost += abs(slippage_cost * actual_quantity)

            executed_trades.append({
                'symbol': symbol,
                'quantity': actual_quantity,
                'base_price': base_price,
                'execution_price': execution_price,
                'slippage': slippage_cost,
                'fee': fee_cost,
                'value': executed_value,
                'type': 'BUY' if quantity > 0 else 'SELL',
                'timestamp': pd.Timestamp.now()  # Would be actual timestamp in live trading
            })

        # Update tracking
        self.total_fees += total_fees
        self.total_slippage += total_slippage_cost
        self.execution_history.extend(executed_trades)

        return {
            'executed_trades': executed_trades,
            'total_fees': total_fees,
            'total_slippage': total_slippage_cost,
            'total_notional': total_notional,
            'n_executed': len(executed_trades),
            'avg_slippage_bps': (total_slippage_cost / total_notional * 10000) if total_notional > 0 else 0
        }

    def calculate_slippage(self,
                          quantity: float,
                          price: float,
                          volume: Optional[float] = None) -> float:
        """
        Calculate slippage based on order size and market conditions

        Args:
            quantity: Order quantity (signed)
            price: Base price
            volume: Market volume (optional)

        Returns:
            Slippage amount (positive for buys, negative for sells)
        """
        # Base slippage
        base_slippage = self.slippage * price

        # Adjust for order size if volume provided
        if volume and volume > 0:
            size_impact = abs(quantity) / volume
            # Increase slippage for large orders relative to volume
            impact_multiplier = 1 + size_impact * 2  # Can be tuned
            base_slippage *= min(impact_multiplier, 3.0)  # Cap at 3x

        # Apply direction (pay more when buying, receive less when selling)
        if quantity > 0:  # Buying
            return base_slippage
        else:  # Selling
            return -base_slippage

    def calculate_fees(self, notional_value: float) -> float:
        """
        Calculate transaction fees

        Args:
            notional_value: Trade notional value

        Returns:
            Total fee amount
        """
        if self.use_maker_taker:
            # Split between maker and taker fees
            maker_portion = notional_value * self.maker_ratio
            taker_portion = notional_value * (1 - self.maker_ratio)
            fees = maker_portion * self.maker_fee + taker_portion * self.taker_fee
        else:
            # Use taker fee for all trades
            fees = notional_value * self.taker_fee

        return fees

    def estimate_trade_costs(self,
                           trades: List[Dict[str, Any]],
                           prices: Dict[str, float]) -> Dict[str, float]:
        """
        Estimate costs without executing trades

        Args:
            trades: List of potential trades
            prices: Current prices

        Returns:
            Dictionary with estimated costs
        """
        total_fees = 0.0
        total_slippage = 0.0
        total_notional = 0.0

        for trade in trades:
            symbol = trade['symbol']
            quantity = trade['quantity']

            if symbol not in prices or abs(quantity) < 1e-8:
                continue

            price = prices[symbol]
            notional = abs(quantity * price)
            total_notional += notional

            # Estimate slippage
            slippage = abs(self.calculate_slippage(quantity, price))
            total_slippage += slippage * abs(quantity)

            # Estimate fees
            fees = self.calculate_fees(notional)
            total_fees += fees

        return {
            'estimated_fees': total_fees,
            'estimated_slippage': total_slippage,
            'total_notional': total_notional,
            'total_cost': total_fees + total_slippage,
            'cost_bps': ((total_fees + total_slippage) / total_notional * 10000) if total_notional > 0 else 0
        }

    def get_execution_stats(self) -> Dict[str, Any]:
        """Get execution statistics"""
        if not self.execution_history:
            return {
                'n_executions': 0,
                'total_fees': 0,
                'total_slippage': 0,
                'avg_slippage_bps': 0
            }

        df = pd.DataFrame(self.execution_history)
        total_value = df['value'].sum()

        return {
            'n_executions': len(self.execution_history),
            'total_fees': self.total_fees,
            'total_slippage': self.total_slippage,
            'avg_slippage_bps': (self.total_slippage / total_value * 10000) if total_value > 0 else 0,
            'total_notional': total_value,
            'fee_rate': self.total_fees / total_value if total_value > 0 else 0,
            'by_type': df.groupby('type').agg({
                'value': 'sum',
                'fee': 'sum',
                'slippage': lambda x: abs(x).sum()
            }).to_dict()
        }

    def execute_orders(self,
                       orders: pd.Series,
                       prices: pd.Series,
                       timestamp: Optional[pd.Timestamp] = None,
                       positions: Optional[Dict] = None) -> pd.Series:
        """
        Compatibility method for external engine

        Args:
            orders: Series of order quantities
            prices: Series of current prices
            timestamp: Current timestamp
            positions: Current positions (optional)

        Returns:
            Series of executed quantities
        """
        # Convert Series to list of trades for our execute_orders method
        trades = []
        for symbol in orders.index:
            if abs(orders[symbol]) > 1e-8:
                trades.append({
                    'symbol': symbol,
                    'quantity': orders[symbol],
                    'price': prices[symbol] if symbol in prices else 0
                })

        # Execute using our main method
        if trades:
            result = self.execute_trades(trades, prices.to_dict())
            # Return executed quantities as Series
            executed = pd.Series(0.0, index=orders.index)
            for trade in result['executed_trades']:
                executed[trade['symbol']] = trade['quantity']
            return executed
        else:
            return pd.Series(0.0, index=orders.index)

    def reset(self):
        """Reset executor state"""
        self.total_fees = 0.0
        self.total_slippage = 0.0
        self.execution_history = []
        logger.info("Order executor reset")
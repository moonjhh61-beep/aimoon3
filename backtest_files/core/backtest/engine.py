import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, Tuple, List
import logging
import os
from datetime import datetime

from core.portfolio.position_manager import PositionManager
from core.portfolio.order_executor import OrderExecutor
from core.portfolio.performance_tracker import PerformanceTracker

logger = logging.getLogger(__name__)


class TradingLogger:
    """Trading logger for recording top positions at each rebalancing"""
    
    def __init__(self, log_file: str):
        self.log_file = log_file
        self.file_handle = None
        
    def __enter__(self):
        self.file_handle = open(self.log_file, 'w', encoding='utf-8')
        self._write_header()
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.file_handle:
            self.file_handle.close()
            
    def _write_header(self):
        """Write log file header"""
        self.file_handle.write("=" * 100 + "\n")
        self.file_handle.write("TRADING LOG - TOP POSITIONS AT EACH REBALANCING\n")
        self.file_handle.write("=" * 100 + "\n\n")
        
    def log_rebalance(self, 
                     timestamp: pd.Timestamp,
                     target_weights: pd.Series,
                     current_prices: pd.Series,
                     positions: Dict[str, Any],
                     portfolio_value: float):
        """Log top 10 long and short positions at rebalancing"""
        
        # Write timestamp and portfolio value
        self.file_handle.write(f"\n{'='*80}\n")
        self.file_handle.write(f"Rebalancing Time: {timestamp}\n")
        self.file_handle.write(f"Portfolio Value: ${portfolio_value:,.2f}\n")
        
        # Symbol statistics
        total_symbols = len(target_weights)
        non_zero_weights = target_weights[target_weights != 0]
        active_symbols = len(non_zero_weights)
        
        self.file_handle.write(f"Total Symbols: {total_symbols} | Active Symbols (with weights): {active_symbols}\n")
        self.file_handle.write(f"{'='*80}\n\n")
        
        if len(non_zero_weights) == 0:
            self.file_handle.write("No positions with non-zero weights\n")
            return
            
        # Sort weights for top long and short positions
        sorted_weights = non_zero_weights.sort_values(ascending=False)
        
        # Top 10 Long positions
        long_weights = sorted_weights[sorted_weights > 0].head(10)
        self.file_handle.write("TOP 10 LONG POSITIONS (Positive Weights):\n")
        self.file_handle.write("-" * 60 + "\n")
        self.file_handle.write(f"{'Symbol':<10} {'Weight':>10} {'Price':>12} {'Position':>15} {'Value':>15}\n")
        self.file_handle.write("-" * 60 + "\n")
        
        for symbol in long_weights.index:
            weight = long_weights[symbol]
            price = current_prices.get(symbol, 0)
            
            # Get position info
            if symbol in positions and hasattr(positions[symbol], 'quantity'):
                position = positions[symbol]
                quantity = position.quantity if not position.is_closed else 0
                value = quantity * price if price > 0 else 0
            else:
                quantity = 0
                value = 0
                
            self.file_handle.write(
                f"{symbol:<10} {weight:>10.4f} ${price:>11.4f} {quantity:>15.4f} ${value:>14.2f}\n"
            )
            
        # Top 10 Short positions
        short_weights = sorted_weights[sorted_weights < 0].tail(10)
        self.file_handle.write(f"\n{'TOP 10 SHORT POSITIONS (Negative Weights):'}\n")
        self.file_handle.write("-" * 60 + "\n")
        self.file_handle.write(f"{'Symbol':<10} {'Weight':>10} {'Price':>12} {'Position':>15} {'Value':>15}\n")
        self.file_handle.write("-" * 60 + "\n")
        
        for symbol in short_weights.index:
            weight = short_weights[symbol]
            price = current_prices.get(symbol, 0)
            
            # Get position info
            if symbol in positions and hasattr(positions[symbol], 'quantity'):
                position = positions[symbol]
                quantity = position.quantity if not position.is_closed else 0
                value = quantity * price if price > 0 else 0
            else:
                quantity = 0
                value = 0
                
            self.file_handle.write(
                f"{symbol:<10} {weight:>10.4f} ${price:>11.4f} {quantity:>15.4f} ${value:>14.2f}\n"
            )
            
        # Summary stats
        self.file_handle.write(f"\nSUMMARY:\n")
        self.file_handle.write(f"Total positions with non-zero weights: {len(non_zero_weights)}\n")
        self.file_handle.write(f"Long positions: {len(sorted_weights[sorted_weights > 0])}\n")
        self.file_handle.write(f"Short positions: {len(sorted_weights[sorted_weights < 0])}\n")
        self.file_handle.write(f"Sum of weights: {non_zero_weights.sum():.6f}\n")
        self.file_handle.write(f"Sum of absolute weights: {non_zero_weights.abs().sum():.6f}\n")
        
        # Warning if weights don't sum to zero
        weight_sum = non_zero_weights.sum()
        if abs(weight_sum) > 0.001:  # 0.1% tolerance
            self.file_handle.write(f"\n⚠️  WARNING: Weights not market neutral! Sum = {weight_sum:.6f} (should be ~0)\n")
            self.file_handle.write(f"   This represents {abs(weight_sum)*100:.2f}% bias to {'LONG' if weight_sum > 0 else 'SHORT'} side\n")
        
        self.file_handle.flush()  # Ensure data is written immediately


class BacktestEngine:
    """Simplified backtesting engine that takes preprocessed weights from factors"""
    
    def __init__(self,
                 init_cash: float = 100000,
                 maker_fee: float = 0.0002,
                 taker_fee: float = 0.0004,
                 slippage: float = 0.0005,
                 freq: str = '1h',
                 stop_on_bankruptcy: bool = True,
                 portfolio_mode: str = 'fixed',
                 leverage: float = 1.0):
        self.init_cash = init_cash
        self.maker_fee = maker_fee
        self.taker_fee = taker_fee
        self.slippage = slippage
        self.freq = freq
        self.stop_on_bankruptcy = stop_on_bankruptcy
        self.portfolio_mode = portfolio_mode
        self.leverage = leverage
        
    def run_backtest(self,
                    prices: pd.DataFrame,
                    weights: pd.DataFrame,
                    factor_name: str,
                    funding_rates: pd.DataFrame = None,
                    funding_intervals: pd.DataFrame = None,
                    use_maker_taker: bool = True,
                    output_dir: str = None,
                    save_trading_log: bool = False,
                    **kwargs) -> Dict[str, Any]:
        """
        Run simplified backtest
        
        Args:
            prices: Price data
            weights: Position weights (already preprocessed by factor)
            factor_name: Factor name
            funding_rates: Funding rate data (optional)
            use_maker_taker: Whether to use maker/taker fee distinction
            
        Returns:
            Dict: Backtest results
        """
        logger.info(f"Running backtest for factor: {factor_name}")
        
        # Align prices and weights
        aligned_prices, aligned_weights = self._align_data(prices, weights)
        
        # Initialize components
        position_manager = PositionManager(
            self.init_cash, 
            rebalance_threshold=0.0,  # No threshold - always rebalance
            portfolio_mode=self.portfolio_mode,
            leverage=self.leverage,
            min_position_size=kwargs.get('min_position_size', 0.0)
        )
        order_executor = OrderExecutor(
            maker_fee=self.maker_fee,
            taker_fee=self.taker_fee,
            slippage=self.slippage,
            use_maker_taker=use_maker_taker,
            leverage=self.leverage
        )
        performance_tracker = PerformanceTracker(self.init_cash, portfolio_mode=self.portfolio_mode)
        
        # Align funding rates if provided
        aligned_funding = None
        aligned_funding_intervals = None
        if funding_rates is not None:
            aligned_funding, aligned_funding_intervals = self._align_funding_rates(
                funding_rates, funding_intervals, aligned_prices.index
            )
        
        # Funding interval tracking
        last_funding_time = {}  # symbol -> last funding timestamp
        
        # Cumulative funding tracking
        total_funding_paid = 0.0
        total_funding_received = 0.0
        
        # Initialize trading logger if requested and output directory is provided
        trading_logger = None
        if save_trading_log and output_dir:
            log_file_path = os.path.join(output_dir, 'trading_log.txt')
            os.makedirs(output_dir, exist_ok=True)
            trading_logger = TradingLogger(log_file_path)
            trading_logger.__enter__()  # Open the log file
        
        # Main backtest loop
        logger.info(f"Starting backtest loop for {len(aligned_prices)} timestamps")
        
        # Rebalancing tracking - fixed 1 hour
        last_rebalance_time = None
        
        for i, timestamp in enumerate(aligned_prices.index):
            if i % 1000 == 0:
                logger.info(f"Processing timestamp {i}/{len(aligned_prices)} - {timestamp}")
            
            # Check if it's time to rebalance (every hour)
            should_rebalance = False
            if last_rebalance_time is None:
                should_rebalance = True
            else:
                hours_since_rebalance = (timestamp - last_rebalance_time).total_seconds() / 3600
                if hours_since_rebalance >= 1.0:  # Fixed 1 hour rebalancing
                    should_rebalance = True
            
            # Current prices and target weights
            current_prices = aligned_prices.iloc[i]
            target_weights = aligned_weights.iloc[i]
            
            # Filter valid symbols
            valid_mask = (current_prices > 0) & current_prices.notna()
            current_prices = current_prices[valid_mask]
            target_weights = target_weights[valid_mask]
            
            # Remove any NaN weights
            valid_weights_mask = target_weights.notna()
            current_prices = current_prices[valid_weights_mask]
            target_weights = target_weights[valid_weights_mask]
            
            # Skip if no valid symbols
            if len(target_weights) == 0:
                logger.warning(f"No valid symbols at timestamp {timestamp}")
                continue
            
            # Check portfolio value for bankruptcy
            current_portfolio_value = position_manager.get_portfolio_value(current_prices)
            min_portfolio_value = self.init_cash * 0.01  # 1% of initial capital
            
            # Prevent negative portfolio value
            if current_portfolio_value <= 0:
                logger.error(f"Portfolio value is negative or zero: {current_portfolio_value:.2f} at {timestamp}")
                performance_tracker.update(
                    timestamp=timestamp,
                    portfolio_value=0.0,
                    funding=0.0
                )
                break  # End backtest immediately
            
            if current_portfolio_value < min_portfolio_value:
                # Check for active positions
                active_positions = [pos for pos in position_manager.positions.values() if not pos.is_closed]
                
                if active_positions:
                    logger.warning(f"Portfolio value ({current_portfolio_value:.2f}) below minimum ({min_portfolio_value:.2f}) at {timestamp}, closing all positions")
                    # Close all positions
                    close_orders = []
                    for symbol, pos in position_manager.positions.items():
                        if not pos.is_closed and symbol in current_prices:
                            close_orders.append({
                                'symbol': symbol,
                                'side': 'sell' if pos.is_long else 'buy',
                                'quantity': abs(pos.quantity),
                                'order_type': 'close',
                                'target_quantity': 0
                            })
                    orders = close_orders
                else:
                    # All positions already closed
                    if self.stop_on_bankruptcy:
                        logger.warning(f"Portfolio bankrupted at {timestamp} with value {current_portfolio_value:.2f}. Stopping backtest.")
                        performance_tracker.update(
                            timestamp=timestamp,
                            portfolio_value=current_portfolio_value,
                            funding=0.0
                        )
                        break  # End backtest early
                    else:
                        # Continue without trading
                        performance_tracker.update(
                            timestamp=timestamp,
                            portfolio_value=current_portfolio_value,
                            funding=0.0
                        )
                        continue
            else:
                # Calculate rebalancing orders (only at rebalancing time)
                if should_rebalance:
                    orders = position_manager.calculate_rebalance_orders(
                        target_weights, current_prices, timestamp
                    )
                    last_rebalance_time = timestamp
                    
                    # Validate weights before rebalancing
                    non_zero_weights = target_weights[target_weights != 0]
                    weight_sum = non_zero_weights.sum()
                    abs_weight_sum = non_zero_weights.abs().sum()
                    
                    # Adjust tolerance based on number of positions (more positions = higher tolerance)
                    # With 200 positions, floating point errors can accumulate
                    tolerance = max(0.001, len(non_zero_weights) * 1e-5)  # 0.1% or scaled by position count
                    
                    if abs(weight_sum) > tolerance:
                        # Only log first few warnings per month to avoid spam
                        if not hasattr(position_manager, '_neutrality_warning_count'):
                            position_manager._neutrality_warning_count = 0
                        
                        if position_manager._neutrality_warning_count < 5:
                            logger.warning(f"Non-neutral weights at {timestamp}: sum={weight_sum:.6f} (tolerance={tolerance:.6f})")
                            logger.warning(f"  Long positions: {len(non_zero_weights[non_zero_weights > 0])}")
                            logger.warning(f"  Short positions: {len(non_zero_weights[non_zero_weights < 0])}")
                            logger.warning(f"  Abs sum: {abs_weight_sum:.6f} (should be ~1)")
                            position_manager._neutrality_warning_count += 1
                        elif position_manager._neutrality_warning_count == 5:
                            logger.warning("Suppressing further non-neutral weight warnings for this month...")
                            position_manager._neutrality_warning_count += 1
                    
                    # Log top positions after rebalancing
                    if trading_logger:
                        current_portfolio_value = position_manager.get_portfolio_value(current_prices)
                        trading_logger.log_rebalance(
                            timestamp=timestamp,
                            target_weights=target_weights,
                            current_prices=current_prices,
                            positions=position_manager.positions,
                            portfolio_value=current_portfolio_value
                        )
                else:
                    orders = []  # No orders if not rebalancing time
            
            # Execute orders
            if isinstance(orders, pd.Series) and not orders.empty and orders.any():
                # Execute orders returns a Series of executed quantities
                executed_quantities = order_executor.execute_orders(
                    orders, current_prices, timestamp, position_manager.positions
                )

                # Convert executed quantities to target positions dict
                target_positions = {}
                total_fees = 0.0

                for symbol in executed_quantities.index:
                    quantity = executed_quantities[symbol]
                    if abs(quantity) > 1e-8:
                        target_positions[symbol] = quantity
                        # Calculate fees
                        exec_price = current_prices[symbol] if symbol in current_prices else 0
                        fee = abs(quantity * exec_price) * order_executor.taker_fee
                        total_fees += fee

                # Update all positions at once
                if target_positions:
                    position_updates = position_manager.update_positions(
                        target_positions=target_positions,
                        prices=current_prices.to_dict() if isinstance(current_prices, pd.Series) else current_prices
                    )

                    # Track total fees
                    position_manager.cash -= total_fees
            
            # Apply funding costs
            funding_cost = 0.0
            if aligned_funding is not None and timestamp in aligned_funding.index:
                funding_intervals_at_time = None
                if aligned_funding_intervals is not None and timestamp in aligned_funding_intervals.index:
                    funding_intervals_at_time = aligned_funding_intervals.loc[timestamp]
                    
                funding_cost, funding_paid, funding_received = self._apply_funding_cost(
                    position_manager, 
                    aligned_funding.loc[timestamp], 
                    current_prices, 
                    timestamp,
                    funding_intervals_at_time,
                    last_funding_time
                )
                # Include funding in realized P&L
                position_manager.total_realized_pnl += funding_cost
                total_funding_paid += funding_paid
                total_funding_received += funding_received
            
            # Update performance tracking (only if not bankrupt)
            if current_portfolio_value >= min_portfolio_value:
                portfolio_value = position_manager.get_portfolio_value(current_prices)
                position_value = portfolio_value - position_manager.cash
                
                # Handle negative portfolio value in Fixed mode
                if portfolio_value < 0:
                    logger.warning(f"Negative portfolio value {portfolio_value:.2f} at {timestamp}")
                
                # Calculate actual position value for Fixed mode
                actual_position_value = portfolio_value - position_manager.initial_cash
                
                performance_tracker.update(
                    timestamp=timestamp,
                    portfolio_value=portfolio_value,
                    funding=funding_cost
                )
                
                # Record state (not available in this implementation)
                # position_manager.record_state(timestamp, current_prices)
        
        logger.info("Backtest loop completed")
        
        # Close trading logger if it was opened
        if trading_logger:
            trading_logger.__exit__(None, None, None)
            logger.info(f"Trading log saved to: {log_file_path}")
        
        # Collect results
        metrics = performance_tracker.calculate_metrics()

        # Convert metrics to dict for stats
        stats = {
            'Total Return [%]': metrics.total_return * 100,
            'Annual Return [%]': metrics.annual_return * 100,
            'Sharpe Ratio': metrics.sharpe_ratio,
            'Sortino Ratio': metrics.sortino_ratio,
            'Max Drawdown [%]': metrics.max_drawdown * 100,
            'Win Rate [%]': metrics.win_rate * 100,
            'Calmar Ratio': metrics.calmar_ratio,
            'Profit Factor': metrics.profit_factor
        }

        all_stats = pd.Series(stats)
        
        # Return results
        results = {
            'portfolio': None,  # No VectorBT object
            'factor_name': factor_name,
            'stats': all_stats,
            'equity_curve': pd.Series(performance_tracker.portfolio_values, index=performance_tracker.timestamps),
            'returns': pd.Series(performance_tracker.returns[:len(performance_tracker.timestamps)-1] if len(performance_tracker.returns) > 0 else [],
                                index=performance_tracker.timestamps[1:] if len(performance_tracker.timestamps) > 1 else []),
            'weights': aligned_weights,
            'prices': aligned_prices,
            'funding_costs': {
                'total_funding_paid': total_funding_paid,
                'total_funding_received': total_funding_received,
                'net_funding_cost': total_funding_received - total_funding_paid,
                'funding_impact_pct': ((total_funding_received - total_funding_paid) / self.init_cash) * 100
            }
        }

        # Automatically save results if output_dir was provided
        if output_dir:
            try:
                self.save_results(results, output_dir)
                logger.info(f"Results automatically saved to: {output_dir}")
            except Exception as e:
                logger.warning(f"Failed to auto-save results: {e}")

        return results
    
    def _align_data(self, prices: pd.DataFrame, weights: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Align price and weight data"""
        # Common index and columns
        common_index = prices.index.intersection(weights.index)
        common_columns = prices.columns.intersection(weights.columns)
        
        if len(common_index) == 0:
            raise ValueError("No common timestamps between prices and weights")
        
        if len(common_columns) == 0:
            raise ValueError("No common symbols between prices and weights")
        
        # Return aligned data
        aligned_prices = prices.loc[common_index, common_columns]
        aligned_weights = weights.loc[common_index, common_columns]
        
        # NaN handling - limited forward fill (max 24 hours)
        aligned_prices = aligned_prices.ffill(limit=24)
        aligned_weights = aligned_weights.fillna(0)
        
        # Log NaN statistics
        nan_prices = aligned_prices.isna().sum().sum()
        nan_weights = aligned_weights.isna().sum().sum()
        if nan_prices > 0:
            logger.warning(f"Found {nan_prices} NaN values in aligned prices after ffill")
        if nan_weights > 0:
            logger.warning(f"Found {nan_weights} NaN values in aligned weights after fillna(0)")
        
        # Only apply forward fill for price continuity
        aligned_prices = aligned_prices.ffill(limit=24)
        
        # Factor should have already handled all filtering
        # Backtest engine just uses weights as-is
        
        # Log any remaining NaNs for debugging
        remaining_nans = aligned_prices.isna().sum().sum()
        if remaining_nans > 0:
            logger.warning(f"Found {remaining_nans} NaN values in aligned prices after ffill")
            # Fill remaining NaNs with last known price or 0
            aligned_prices = aligned_prices.ffill().fillna(0)
        
        logger.info(f"Aligned data shape: {aligned_prices.shape}")
        
        return aligned_prices, aligned_weights
    
    def _align_funding_rates(self, funding_rates: pd.DataFrame, funding_intervals: pd.DataFrame, 
                           price_index: pd.DatetimeIndex) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Align funding rate data"""
        # Forward fill funding rates
        aligned_funding = funding_rates.reindex(price_index, method='ffill')
        
        # Forward fill funding intervals
        aligned_intervals = None
        if funding_intervals is not None and not funding_intervals.empty:
            aligned_intervals = funding_intervals.reindex(price_index, method='ffill')
            
        return aligned_funding, aligned_intervals
    
    def _apply_funding_cost(self, 
                          position_manager: PositionManager,
                          funding_rates: pd.Series,
                          current_prices: pd.Series,
                          timestamp: pd.Timestamp,
                          funding_intervals: pd.Series,
                          last_funding_time: Dict[str, pd.Timestamp]) -> Tuple[float, float, float]:
        """
        Apply funding costs
        
        Returns:
            Tuple[float, float, float]: (net_funding, total_paid, total_received)
        """
        total_funding = 0.0
        total_paid = 0.0
        total_received = 0.0
        
        for symbol, position in position_manager.positions.items():
            if position.is_closed or symbol not in funding_rates or symbol not in current_prices:
                continue
            
            # Check funding interval (default: 8 hours)
            interval_hours = 8
            if funding_intervals is not None and symbol in funding_intervals:
                interval_val = funding_intervals[symbol]
                if pd.notna(interval_val):
                    interval_hours = int(interval_val)
            
            # Check last funding time
            if symbol in last_funding_time:
                time_since_last = (timestamp - last_funding_time[symbol]).total_seconds() / 3600
                if time_since_last < interval_hours:
                    continue  # Not funding time yet
            
            # Apply funding
            funding_rate = funding_rates[symbol]
            if pd.isna(funding_rate):
                continue
                
            position_value = abs(position.quantity) * current_prices[symbol]
            
            # Long positions: pay when funding rate is positive (negative cost)
            # Short positions: receive when funding rate is positive (positive income)
            if position.is_long:
                funding = -funding_rate * position_value
                if funding < 0:
                    total_paid += abs(funding)
                else:
                    total_received += funding
            else:
                funding = funding_rate * position_value
                if funding < 0:
                    total_paid += abs(funding)
                else:
                    total_received += funding
            
            total_funding += funding
            last_funding_time[symbol] = timestamp
        
        return total_funding, total_paid, total_received
    
    def _extract_positions(self, position_history: List[Dict]) -> pd.DataFrame:
        """Convert position history to DataFrame"""
        if not position_history:
            return pd.DataFrame()
        
        # Calculate position values at each timestamp (dollar values, not weights)
        timestamps = []
        position_values = []
        
        for state in position_history:
            timestamp = state['time']
            
            values = {}
            for symbol, pos_data in state['positions'].items():
                # Store actual position value (positive/negative for long/short)
                position_value = pos_data['position_value']
                if pos_data['quantity'] < 0:
                    position_value = -position_value
                values[symbol] = position_value
            
            timestamps.append(timestamp)
            position_values.append(values)
        
        # Convert to DataFrame
        if position_values:
            df = pd.DataFrame(position_values, index=timestamps)
            df = df.fillna(0)
            return df
        else:
            return pd.DataFrame()
    
    def save_results(self, results: Dict[str, Any], output_dir: str = 'outputs'):
        """Save backtest results - new folder structure"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Create subdirectories
        data_dir = os.path.join(output_dir, 'data')
        metrics_dir = os.path.join(output_dir, 'metrics')
        charts_dir = os.path.join(output_dir, 'charts')
        logs_dir = os.path.join(output_dir, 'logs')
        
        for dir_path in [data_dir, metrics_dir, charts_dir, logs_dir]:
            os.makedirs(dir_path, exist_ok=True)
        
        factor_name = results['factor_name']
        
        # 1. Save data (data/ folder)
        # Trade history
        if len(results['trades']) > 0:
            results['trades'].to_parquet(os.path.join(data_dir, 'trades.parquet'))
        
        # Weights
        if 'weights' in results:
            results['weights'].to_parquet(os.path.join(data_dir, 'weights.parquet'))
        
        # Returns
        results['returns'].to_frame(name='returns').to_parquet(
            os.path.join(data_dir, 'returns.parquet')
        )
        
        # Positions
        if len(results['positions']) > 0:
            results['positions'].to_parquet(
                os.path.join(data_dir, 'positions.parquet')
            )
        
        # Funding data
        if results.get('funding_costs') is not None:
            funding_data = results['funding_costs']
            
            if isinstance(funding_data.get('daily_funding_costs'), pd.Series) and len(funding_data['daily_funding_costs']) > 0:
                funding_data['daily_funding_costs'].to_frame(name='daily_funding').to_parquet(
                    os.path.join(data_dir, 'funding_daily.parquet')
                )
            
            if isinstance(funding_data.get('cumulative_funding_costs'), pd.Series) and len(funding_data['cumulative_funding_costs']) > 0:
                funding_data['cumulative_funding_costs'].to_frame(name='cumulative_funding').to_parquet(
                    os.path.join(data_dir, 'funding_cumulative.parquet')
                )
        
        # 2. Save metrics (metrics/ folder)
        # Performance metrics
        stats_df = results['stats'].to_frame(name=factor_name).T
        stats_df.to_csv(os.path.join(metrics_dir, 'performance.csv'))
        
        # Risk metrics
        risk_metrics = self._calculate_risk_metrics(results)
        risk_metrics.to_csv(os.path.join(metrics_dir, 'risk_metrics.csv'))
        
        # Factor analysis
        if 'ic_series' in results:
            factor_analysis = pd.DataFrame({
                'ic': results['ic_series'],
                'ic_ma5': results['ic_series'].rolling(5).mean(),
                'ic_ma20': results['ic_series'].rolling(20).mean()
            })
            factor_analysis.to_csv(os.path.join(metrics_dir, 'factor_analysis.csv'))
        
        # Turnover analysis
        if 'turnover_stats' in results:
            pd.DataFrame([results['turnover_stats']]).to_csv(
                os.path.join(metrics_dir, 'turnover_analysis.csv')
            )
        
        # 3. Generate and save charts (charts/ folder)
        try:
            self._save_charts(results, charts_dir)
        except Exception as e:
            logger.warning(f"Failed to save charts: {e}")
        
        # 4. Save summary (root)
        summary_data = self._create_summary(results)
        with open(os.path.join(output_dir, 'summary.json'), 'w') as f:
            import json
            json.dump(summary_data, f, indent=2, default=str)
        
        # 5. HTML report generation removed - using PNG charts instead
        
        logger.info(f"Results saved to {output_dir}/")
        
        return stats_df
    
    def _save_charts(self, results: Dict[str, Any], output_dir: str):
        """Save charts as PNG using matplotlib"""
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
        import numpy as np

        # Use default matplotlib style for clean, simple plots
        plt.rcdefaults()

        factor_name = results['factor_name']

        # 1. Portfolio value chart
        equity_curve = results['equity_curve']

        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(equity_curve.index, equity_curve.values, linewidth=1.5, color='#0066CC')
        ax.set_title(f'{factor_name.upper()} Portfolio Value', fontsize=12)
        ax.set_xlabel('Date', fontsize=10)
        ax.set_ylabel('Portfolio Value ($)', fontsize=10)
        ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))

        # Format x-axis dates
        if len(equity_curve) > 100:
            ax.xaxis.set_major_locator(mdates.MonthLocator())
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        else:
            ax.xaxis.set_major_locator(mdates.DayLocator(interval=7))
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.xticks(rotation=45)

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'equity_curve.png'), dpi=100, bbox_inches='tight')
        plt.close()
        
        # 2. Drawdown chart
        if 'returns' in results:
            returns = results['returns']
            cumsum = returns.cumsum()
            running_max = cumsum.cummax()
            drawdown = (cumsum - running_max)

            fig, ax = plt.subplots(figsize=(12, 6))
            ax.fill_between(drawdown.index, drawdown.values * 100, 0,
                           color='#FF6666', alpha=0.3)
            ax.plot(drawdown.index, drawdown.values * 100,
                   linewidth=1.5, color='#CC0000')
            ax.set_title(f'{factor_name.upper()} Drawdowns', fontsize=12)
            ax.set_xlabel('Date', fontsize=10)
            ax.set_ylabel('Drawdown (%)', fontsize=10)
            ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)
            ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)

            # Format x-axis dates
            if len(drawdown) > 100:
                ax.xaxis.set_major_locator(mdates.MonthLocator())
                ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
            else:
                ax.xaxis.set_major_locator(mdates.DayLocator(interval=7))
                ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
            plt.xticks(rotation=45)

            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'drawdown.png'), dpi=100, bbox_inches='tight')
            plt.close()
        
        # 3. Returns distribution histogram
        if 'returns' in results:
            returns = results['returns']
            returns_pct = returns * 100  # Convert to percentage

            fig, ax = plt.subplots(figsize=(12, 6))
            n, bins, patches = ax.hist(returns_pct, bins=50, edgecolor='#333333', linewidth=0.5)

            # Color negative returns red, positive green
            for i, patch in enumerate(patches):
                if bins[i] < 0:
                    patch.set_facecolor('#FF6666')
                else:
                    patch.set_facecolor('#66CC66')

            ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
            ax.axvline(x=returns_pct.mean(), color='#0066CC', linestyle='--', linewidth=1.5, label=f'Mean: {returns_pct.mean():.2f}%')
            ax.set_title(f'{factor_name.upper()} Returns Distribution', fontsize=12)
            ax.set_xlabel('Returns (%)', fontsize=10)
            ax.set_ylabel('Frequency', fontsize=10)
            ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)
            ax.legend(loc='upper right', frameon=True, fancybox=False)

            # Add statistics text
            stats_text = f'Mean: {returns_pct.mean():.2f}%\nStd: {returns_pct.std():.2f}%\nSkew: {returns_pct.skew():.2f}\nKurtosis: {returns_pct.kurtosis():.2f}'
            ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
                   fontsize=9, verticalalignment='top',
                   bbox=dict(boxstyle='square', facecolor='white', edgecolor='gray', linewidth=0.5))

            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'returns_dist.png'), dpi=100, bbox_inches='tight')
            plt.close()
        # Additional charts removed for simplicity - only 3 main PNG charts
    
    def _calculate_risk_metrics(self, results: Dict[str, Any]) -> pd.DataFrame:
        """Calculate risk metrics"""
        returns = results['returns']
        
        # Value at Risk (VaR)
        var_95 = np.percentile(returns, 5)
        var_99 = np.percentile(returns, 1)
        
        # Conditional VaR (CVaR)
        cvar_95 = returns[returns <= var_95].mean()
        cvar_99 = returns[returns <= var_99].mean()
        
        # Downside deviation
        downside_returns = returns[returns < 0]
        downside_std = downside_returns.std() if len(downside_returns) > 0 else 0
        
        # Sortino ratio
        excess_returns = returns - 0  # Assuming risk-free rate = 0
        sortino_ratio = (excess_returns.mean() / downside_std * np.sqrt(252 * 24)) if downside_std > 0 else np.nan
        
        # Max consecutive losses
        is_loss = returns < 0
        loss_streaks = is_loss.groupby((~is_loss).cumsum()).cumsum()
        max_consecutive_losses = loss_streaks.max()
        
        risk_metrics = pd.DataFrame({
            'VaR_95': [var_95],
            'VaR_99': [var_99],
            'CVaR_95': [cvar_95],
            'CVaR_99': [cvar_99],
            'Downside_Deviation': [downside_std],
            'Sortino_Ratio': [sortino_ratio],
            'Max_Consecutive_Losses': [max_consecutive_losses]
        }, index=[results['factor_name']])
        
        return risk_metrics
    
    def _calculate_monthly_returns(self, returns: pd.Series) -> pd.DataFrame:
        """Calculate monthly returns"""
        # Fixed mode vs Compounded mode
        if hasattr(self, 'portfolio_mode') and self.portfolio_mode == 'fixed':
            # Fixed mode: simple sum
            monthly_returns = returns.resample('ME').sum()
            monthly_returns = monthly_returns * 100
        else:
            # Compounded mode: compound returns
            monthly_returns = (1 + returns).resample('ME').prod() - 1
            monthly_returns = monthly_returns * 100
        
        # Convert to pivot table format
        if len(monthly_returns) > 0:
            monthly_pivot = pd.DataFrame({
                'Year': monthly_returns.index.year,
                'Month': monthly_returns.index.month,
                'Return': monthly_returns.values
            })
            
            monthly_pivot = monthly_pivot.pivot(index='Year', columns='Month', values='Return')
            
            # Create columns for all months
            month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                          'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
            for i, month in enumerate(month_names, 1):
                if i not in monthly_pivot.columns:
                    monthly_pivot[i] = np.nan
            
            # Sort columns and rename
            monthly_pivot = monthly_pivot.reindex(columns=range(1, 13))
            monthly_pivot.columns = month_names
            
            return monthly_pivot.fillna(0)
        else:
            # Return empty DataFrame
            return pd.DataFrame()
    
    def _save_trade_analysis_chart(self, trades: pd.DataFrame, output_dir: str):
        """Generate trade analysis chart"""
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
        
        # Hourly trade distribution
        if 'time' in trades.columns:
            trades['hour'] = pd.to_datetime(trades['time']).dt.hour
        elif 'timestamp' in trades.columns:
            trades['hour'] = pd.to_datetime(trades['timestamp']).dt.hour
        else:
            trades['hour'] = pd.to_datetime(trades.index).hour
        
        # Use value for trade size analysis
        hourly_value = trades.groupby('hour')['value'].mean()
        
        # Symbol trade values
        symbol_value = trades.groupby('symbol')['value'].sum().sort_values(ascending=False)
        top_symbols = symbol_value.head(10)
        bottom_symbols = symbol_value.tail(10)
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Hourly Average Trade Value', 'Top 10 Symbols by Trade Value',
                          'Trade Size Distribution', 'Bottom 10 Symbols by Trade Value'),
            specs=[[{'type': 'bar'}, {'type': 'bar'}],
                   [{'type': 'histogram'}, {'type': 'bar'}]]
        )
        
        # Hourly trade values
        fig.add_trace(
            go.Bar(x=hourly_value.index, y=hourly_value.values, name='Hourly Value'),
            row=1, col=1
        )
        
        # Top 10 symbols
        fig.add_trace(
            go.Bar(x=top_symbols.index, y=top_symbols.values, name='Top Symbols'),
            row=1, col=2
        )
        
        # Trade size distribution
        fig.add_trace(
            go.Histogram(x=trades['value'].abs(), nbinsx=50, name='Trade Size'),
            row=2, col=1
        )
        
        # Bottom 10 symbols
        fig.add_trace(
            go.Bar(x=bottom_symbols.index, y=bottom_symbols.values, name='Bottom Symbols'),
            row=2, col=2
        )
        
        fig.update_layout(
            title='Trade Analysis',
            showlegend=False,
            height=800,
            template='plotly_white'
        )
        
        # Removed plotly trade analysis chart

    def _create_summary(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Create summary information"""
        stats = results['stats']
        
        summary = {
            'factor_name': results['factor_name'],
            'backtest_period': {
                'start': str(results['returns'].index[0]),
                'end': str(results['returns'].index[-1]),
                'days': len(results['returns']) / 24
            },
            'performance': {
                'total_return': float(stats['Total Return [%]']),
                'sharpe_ratio': float(stats['Sharpe Ratio']),
                'max_drawdown': float(stats['Max Drawdown [%]']),
                'win_rate': float(stats['Win Rate [%]']),
                'calmar_ratio': float(stats['Calmar Ratio'])
            },
            'trading': {
                'total_trades': int(stats.get('Total Trades', 0)),
                'avg_trades_per_day': float(stats.get('Avg Daily Trades', 0))
            }
        }
        
        if 'funding_costs' in results:
            funding = results['funding_costs']
            summary['funding'] = {
                'total_paid': float(funding['total_funding_paid']),
                'total_received': float(funding['total_funding_received']),
                'net_funding': float(funding['net_funding_cost']),
                'impact_pct': float(funding['funding_impact_pct'])
            }
        
        if 'ic_series' in results:
            summary['factor_analysis'] = {
                'avg_ic': float(results['ic_series'].mean()),
                'ic_std': float(results['ic_series'].std()),
                'ic_ir': float(results['ic_series'].mean() / results['ic_series'].std())
                       if results['ic_series'].std() > 0 else 0
            }
        
        if 'turnover_stats' in results:
            summary['turnover'] = results['turnover_stats']
        
        return summary
    
    def calculate_factor_ic(self,
                           factor_values: pd.DataFrame,
                           forward_returns: pd.DataFrame,
                           method: str = 'spearman') -> pd.Series:
        """Calculate Information Coefficient (IC) - optimized version"""
        try:
            # Try to use optimized implementation
            from .ic_calculation_optimized import calculate_ic_optimized
            return calculate_ic_optimized(factor_values, forward_returns, method=method)
        except ImportError:
            # Fallback to original implementation
            import warnings
            ic_series = []
            
            for timestamp in factor_values.index:
                if timestamp in forward_returns.index:
                    with warnings.catch_warnings():
                        warnings.filterwarnings('ignore')
                        if method == 'spearman':
                            ic = factor_values.loc[timestamp].corr(
                                forward_returns.loc[timestamp],
                                method='spearman'
                            )
                        else:
                            ic = factor_values.loc[timestamp].corr(
                                forward_returns.loc[timestamp]
                            )
                    ic_series.append(ic)
            
            ic_series = pd.Series(ic_series, index=factor_values.index[:len(ic_series)])
            
            return ic_series
    
    def analyze_turnover(self, weights: pd.DataFrame) -> Dict[str, float]:
        """Analyze portfolio turnover"""
        # Fixed 1-hour rebalancing
        rebalance_frequency = 1
        
        # Weight changes (hourly)
        weight_diff = weights.diff().abs()
        
        # Hourly turnover
        hourly_turnover = weight_diff.sum(axis=1) / 2  # Remove buy/sell duplication
        
        # Daily turnover calculation
        daily_turnover = {}
        for timestamp, turnover in hourly_turnover.items():
            date = timestamp.date()
            if date not in daily_turnover:
                daily_turnover[date] = 0
            daily_turnover[date] += turnover
        
        # Daily turnover statistics
        if daily_turnover:
            daily_values = list(daily_turnover.values())
            actual_avg_daily = np.mean(daily_values) * 100  # Convert to percentage
            actual_max_daily = np.max(daily_values) * 100   # Convert to percentage
            actual_min_daily = np.min(daily_values) * 100   # Convert to percentage
        else:
            actual_avg_daily = actual_max_daily = actual_min_daily = 0
        
        # Total rebalances
        actual_rebalances = len(weights) - 1  # Exclude first
        
        # Rebalances per day
        total_days = (weights.index[-1] - weights.index[0]).total_seconds() / 86400
        rebalances_per_day = actual_rebalances / total_days if total_days > 0 else 0
        
        # Statistics - All turnover metrics as percentages for consistency with performance_metrics.md
        turnover_stats = {
            'avg_hourly_turnover': hourly_turnover.mean() * 100,  # Convert to percentage
            'avg_daily_turnover': actual_avg_daily,  # Already converted to percentage
            'max_daily_turnover': actual_max_daily,  # Already converted to percentage
            'min_daily_turnover': actual_min_daily,  # Already converted to percentage
            'total_turnover': hourly_turnover.sum() * 100,  # Convert to percentage
            'turnover_cost_impact': hourly_turnover.sum() * (self.maker_fee + self.slippage),
            'avg_rebalance_hours': rebalance_frequency,
            'rebalances_per_day': rebalances_per_day,
            'total_rebalances': actual_rebalances,
            'expected_rebalances': len(weights) / rebalance_frequency
        }
        
        return turnover_stats
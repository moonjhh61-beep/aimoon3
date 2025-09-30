"""
Simple parallel backtest for fixed mode
In fixed mode, each rebalancing uses $100k, so months can be processed independently
"""
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional
from concurrent.futures import ProcessPoolExecutor
import logging

from core.backtest.engine import BacktestEngine

logger = logging.getLogger(__name__)


def run_month_backtest(
    month_data: Dict[str, Any],
    init_cash: float = 100000,
    leverage: float = 1.0,
    maker_fee: float = 0.0,
    taker_fee: float = 0.0,
    slippage: float = 0.0,
    portfolio_mode: str = 'fixed'
) -> Dict[str, Any]:
    """Run backtest for a single month"""
    
    # Create engine
    engine = BacktestEngine(
        init_cash=init_cash,
        maker_fee=maker_fee,
        taker_fee=taker_fee,
        slippage=slippage,
        portfolio_mode=portfolio_mode,
        leverage=leverage
    )
    
    # Run backtest
    results = engine.run_backtest(
        prices=month_data['prices'],
        weights=month_data['weights'],
        factor_name=month_data['factor_name'],
        funding_rates=month_data['funding_rates'],
        funding_intervals=month_data['funding_intervals']
    )
    
    # Filter results to only include actual month data (exclude warmup period)
    if 'actual_start' in month_data:
        # Filter returns to actual month period
        actual_returns = results['returns'][results['returns'].index >= month_data['actual_start']]
        
        # Filter trades to actual month period
        if 'trades' in results and results['trades'] is not None and len(results['trades']) > 0:
            # Check which timestamp column exists
            if 'time' in results['trades'].columns:
                actual_trades = results['trades'][results['trades']['time'] >= month_data['actual_start']]
            elif 'timestamp' in results['trades'].columns:
                actual_trades = results['trades'][results['trades']['timestamp'] >= month_data['actual_start']]
            else:
                actual_trades = results['trades']
        else:
            actual_trades = pd.DataFrame()  # Empty DataFrame if no trades
        
        # Filter positions to actual month period
        if 'positions' in results and results['positions'] is not None and len(results['positions']) > 0:
            # Check which timestamp column exists
            if 'time' in results['positions'].columns:
                actual_positions = results['positions'][results['positions']['time'] >= month_data['actual_start']]
            elif 'timestamp' in results['positions'].columns:
                actual_positions = results['positions'][results['positions']['timestamp'] >= month_data['actual_start']]
            else:
                actual_positions = results['positions']
        else:
            actual_positions = pd.DataFrame()  # Empty DataFrame if no positions
        
        # Funding costs need to be recalculated for the actual period
        if results['funding_costs'] is not None and len(actual_returns) > 0:
            # Calculate funding costs only for the actual month
            funding_mask = results['returns'].index >= month_data['actual_start']
            funding_ratio = funding_mask.sum() / len(results['returns']) if len(results['returns']) > 0 else 1.0
            
            actual_funding_costs = {
                'total_funding_paid': results['funding_costs']['total_funding_paid'] * funding_ratio,
                'total_funding_received': results['funding_costs']['total_funding_received'] * funding_ratio,
                'net_funding_cost': results['funding_costs']['net_funding_cost'] * funding_ratio,
                'funding_impact_pct': results['funding_costs']['funding_impact_pct'] * funding_ratio
            }
        else:
            actual_funding_costs = results['funding_costs']
        
        return {
            'month': month_data['month'],
            'returns': actual_returns,
            'trades': actual_trades,
            'positions': actual_positions,
            'funding_costs': actual_funding_costs
        }
    else:
        # First month - no filtering needed
        return {
            'month': month_data['month'],
            'returns': results['returns'],
            'trades': results.get('trades', pd.DataFrame()),
            'positions': results.get('positions', pd.DataFrame()),
            'funding_costs': results.get('funding_costs', None)
        }


def run_simple_parallel_backtest(
    weights: pd.DataFrame,
    prices: pd.DataFrame,
    funding_rates: Optional[pd.DataFrame] = None,
    funding_intervals: Optional[pd.DataFrame] = None,
    init_cash: float = 100000,
    leverage: float = 1.0,
    maker_fee: float = 0.0,
    taker_fee: float = 0.0,
    slippage: float = 0.0,
    n_workers: int = None,
    factor_name: str = 'factor',
    output_dir: str = None,
    auto_save: bool = True
) -> Dict[str, Any]:
    """Run backtest in parallel by month - simple version for fixed mode"""
    
    logger.info("Running simple parallel backtest (fixed mode)")
    
    # Split data by month with warmup period
    monthly_groups = weights.groupby(pd.Grouper(freq='ME'))
    
    # Define warmup period (72 hours = 3 days)
    warmup_hours = 72
    
    month_data_list = []
    month_idx = 0
    for month_end, month_weights in monthly_groups:
        if len(month_weights) == 0:
            continue
            
        month_str = month_end.strftime('%Y-%m')
        month_start = month_weights.index[0]
        month_end_actual = month_weights.index[-1]
        
        # Add warmup period for all months except the first
        if month_idx > 0:
            # Find warmup start time (3 days before month start)
            warmup_start = month_start - pd.Timedelta(hours=warmup_hours)
            
            # Get weights including warmup period
            warmup_mask = (weights.index >= warmup_start) & (weights.index <= month_end_actual)
            month_weights_with_warmup = weights[warmup_mask]
            
            # Get corresponding data including warmup
            month_prices_with_warmup = prices[warmup_start:month_end_actual]
            
            month_funding_rates = None
            month_funding_intervals = None
            if funding_rates is not None:
                mask = (funding_rates.index >= warmup_start) & (funding_rates.index <= month_end_actual)
                month_funding_rates = funding_rates[mask]
            if funding_intervals is not None:
                mask = (funding_intervals.index >= warmup_start) & (funding_intervals.index <= month_end_actual)
                month_funding_intervals = funding_intervals[mask]
            
            month_data_list.append({
                'month': month_str,
                'weights': month_weights_with_warmup,
                'prices': month_prices_with_warmup,
                'funding_rates': month_funding_rates,
                'funding_intervals': month_funding_intervals,
                'factor_name': factor_name,
                'actual_start': month_start,  # Track actual month start for result filtering
                'actual_end': month_end_actual
            })
        else:
            # First month - no warmup needed
            month_prices = prices[month_start:month_end_actual]
            
            month_funding_rates = None
            month_funding_intervals = None
            if funding_rates is not None:
                mask = (funding_rates.index >= month_start) & (funding_rates.index <= month_end_actual)
                month_funding_rates = funding_rates[mask]
            if funding_intervals is not None:
                mask = (funding_intervals.index >= month_start) & (funding_intervals.index <= month_end_actual)
                month_funding_intervals = funding_intervals[mask]
            
            month_data_list.append({
                'month': month_str,
                'weights': month_weights,
                'prices': month_prices,
                'funding_rates': month_funding_rates,
                'funding_intervals': month_funding_intervals,
                'factor_name': factor_name,
                'actual_start': month_start,
                'actual_end': month_end_actual
            })
        
        month_idx += 1
    
    logger.info(f"Split into {len(month_data_list)} months")
    
    # Process in parallel
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = []
        for month_data in month_data_list:
            future = executor.submit(
                run_month_backtest,
                month_data,
                init_cash,
                leverage,
                maker_fee,
                taker_fee,
                slippage,
                'fixed'  # Always fixed mode for this simple version
            )
            futures.append(future)
        
        # Collect results
        results = []
        for future in futures:
            results.append(future.result())
    
    # Sort by month
    results.sort(key=lambda x: x['month'])
    
    # Combine results
    all_returns = []
    all_trades = []
    all_positions = []
    
    total_funding_paid = 0.0
    total_funding_received = 0.0
    
    for result in results:
        # Combine returns
        all_returns.append(result['returns'])
        
        # Combine trades
        if len(result['trades']) > 0:
            all_trades.append(result['trades'])
        
        # Combine positions
        if len(result['positions']) > 0:
            all_positions.append(result['positions'])
        
        # Sum funding
        if result['funding_costs'] is not None:
            total_funding_paid += result['funding_costs']['total_funding_paid']
            total_funding_received += result['funding_costs']['total_funding_received']
    
    # Create combined series
    returns = pd.concat(all_returns)
    # Fixed mode: returns are already period returns relative to initial capital
    # So cumulative return is simply the sum of all period returns
    cumulative_returns = returns.cumsum()
    
    # Create equity curve (portfolio value over time)
    equity_curve = pd.Series(
        init_cash * (1 + cumulative_returns),
        index=cumulative_returns.index,
        name='Portfolio Value'
    )
    
    # Combine DataFrames
    if all_trades:
        trades_df = pd.concat(all_trades, ignore_index=True)
    else:
        trades_df = pd.DataFrame()
    
    if all_positions:
        positions_df = pd.concat(all_positions)
        positions_df = positions_df.sort_index()  # Sort by timestamp
    else:
        positions_df = pd.DataFrame()
    
    # Calculate stats
    total_return = cumulative_returns.iloc[-1] * 100 if len(cumulative_returns) > 0 else 0.0
    sharpe = returns.mean() / returns.std() * np.sqrt(252 * 24) if returns.std() > 0 else 0.0
    
    # Max drawdown (for fixed mode, cumulative_returns is already the cumulative P&L ratio)
    cum_returns_value = 1 + cumulative_returns  # Convert to portfolio value ratio
    running_max = cum_returns_value.cummax()
    drawdown = (cum_returns_value - running_max) / running_max
    max_drawdown = drawdown.min() * 100
    
    # Calculate annualized return for Calmar ratio
    n_days = len(returns) / 24
    n_years = n_days / 365
    annualized_return = ((1 + total_return / 100) ** (1 / n_years) - 1) * 100 if n_years > 0 else 0
    calmar_ratio = annualized_return / abs(max_drawdown) if max_drawdown != 0 else 0.0
    
    # Calculate Sortino Ratio
    downside_returns = returns[returns < 0]
    downside_std = downside_returns.std() if len(downside_returns) > 0 else 0
    sortino_ratio = (returns.mean() / downside_std * np.sqrt(252 * 24)) if downside_std > 0 else np.nan
    
    # Calculate Avg PnL per Trade
    total_pnl = total_return / 100 * init_cash  # Total PnL in dollars
    avg_pnl_per_trade = total_pnl / len(trades_df) if len(trades_df) > 0 else 0.0
    
    stats = {
        'Total Return [%]': float(total_return),
        'Sharpe Ratio': float(sharpe),
        'Sortino Ratio': float(sortino_ratio) if not np.isnan(sortino_ratio) else None,
        'Max Drawdown [%]': float(max_drawdown),
        'Calmar Ratio': float(calmar_ratio),
        'Win Rate [%]': float((returns > 0).sum() / len(returns) * 100) if len(returns) > 0 else 0,
        'Total Trades': int(len(trades_df)),
        'Avg PnL per Trade': float(avg_pnl_per_trade)
    }
    
    results = {
        'returns': returns,
        'cumulative_returns': cumulative_returns,
        'equity_curve': equity_curve,  # Add equity curve for charts
        'trades': trades_df,
        'positions': positions_df,
        'stats': pd.Series(stats),  # Convert dict to Series for compatibility
        'funding_costs': {
            'total_funding_paid': total_funding_paid,
            'total_funding_received': total_funding_received,
            'net_funding_cost': total_funding_received - total_funding_paid,
            'funding_impact_pct': ((total_funding_received - total_funding_paid) / init_cash) * 100
        },
        'factor_name': factor_name  # Add factor_name for save_results compatibility
    }

    # Automatically save results if requested
    if auto_save and output_dir:
        try:
            from datetime import datetime

            # Create timestamped output directory if not specified
            if output_dir == 'auto':
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                output_dir = f'results/{factor_name}_{timestamp}'

            # Import and use the engine's save_results method
            from core.backtest.engine import BacktestEngine
            engine = BacktestEngine()
            engine.save_results(results, output_dir)
            logger.info(f"Parallel backtest results automatically saved to: {output_dir}")

            # Add output_dir to results for reference
            results['output_dir'] = output_dir
        except Exception as e:
            logger.warning(f"Failed to auto-save parallel results: {e}")

    return results
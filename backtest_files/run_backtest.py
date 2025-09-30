#!/usr/bin/env python3
"""
Optimized Factor-weighted backtest runner with all performance enhancements
- PyArrow Dataset API for data loading
- Process-based parallel loading
- Float32 memory optimization
- LRU caching for repeated runs
- Numba JIT compilation
"""
import os
import sys
import time
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple
import warnings

import pandas as pd
import numpy as np

# Setup logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

# Import optimized components
from core.data.optimized_loader import OptimizedDataLoader
from core.backtest.parallel_engine import run_simple_parallel_backtest
from core.utils.cache_utils import timed_lru_cache, clear_all_caches
from strategies.funding_carry import generate_strategy_weights

# Enable Numba optimizations with maximum performance settings
os.environ["USE_NUMBA"] = "true"
os.environ["NUMBA_NUM_THREADS"] = str(os.cpu_count() or 32)
os.environ["NUMBA_THREADING_LAYER"] = "omp"  # OpenMP for better parallel performance
os.environ["NUMBA_ENABLE_AVX"] = "1"  # Enable AVX instructions if available
os.environ["NUMBA_FASTMATH"] = "1"  # Enable fast math operations

# Suppress warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# Pre-compile Numba functions to avoid JIT compilation delay
logger.info("Pre-compiling Numba functions for optimal performance...")

# Import numba functions from core
from core.utils.factor_utils import (
    _apply_volume_filter_numba,
    _winsorize_zscore_weight_numba,
    _ensure_market_neutrality_numba,
    _ewm_smoothing_numba,
)

# Import for pre-compilation
try:
    from core.utils.factor_utils import (
        _apply_volume_filter_numba as core_volume_filter,
        _winsorize_zscore_weight_numba as core_winsorize,
        _ensure_market_neutrality_numba as core_neutrality,
    )

    has_core = True
except ImportError:
    has_core = False

# Warm up JIT compilation with dummy data
try:
    dummy_data = np.zeros((10, 10), dtype=np.float64)
    dummy_volume = np.ones((10, 10), dtype=np.float64) * 1000000

    # Pre-compile external_engine functions
    _apply_volume_filter_numba(dummy_data, dummy_volume, 1000000.0, 5)
    _winsorize_zscore_weight_numba(dummy_data, 0.025, 0.975)
    _ensure_market_neutrality_numba(dummy_data)
    _ewm_smoothing_numba(dummy_data, 16)  # Pre-compile EWM with typical halflife

    # Pre-compile core functions if available
    if has_core:
        core_volume_filter(dummy_data, dummy_volume, 1000000.0, 5)
        core_winsorize(dummy_data, 0.025, 0.975)
        core_neutrality(dummy_data)

    logger.info("Numba functions pre-compiled successfully")
except Exception as e:
    logger.warning(f"Failed to pre-compile Numba functions: {e}")
    logger.warning("Functions will be compiled on first use (may cause initial delay)")


@timed_lru_cache(maxsize=4, ttl=3600)  # Cache for 1 hour
def load_and_prepare_data(
    start_date: str, end_date: str, n_workers: int = 32
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, list]:
    """
    Load and prepare all market data with caching

    Args:
        start_date: Start date (YYYY-MM format)
        end_date: End date (YYYY-MM format)
        n_workers: Number of parallel workers

    Returns:
        Tuple of (prices, funding_rates, premium_index, quote_volume, symbols)
    """
    logger.info(f"Loading market data from {start_date} to {end_date}")

    # Initialize optimized loader
    loader = OptimizedDataLoader(
        data_path="data/processed",
        n_workers=n_workers,
        use_float32=True,  # Memory optimization
        cache_enabled=True,
    )

    # Get all symbols (cached internally)
    symbols = loader.get_all_symbols()
    logger.info(f"Loading {len(symbols)} symbols (full universe)")

    # Load all data in parallel using PyArrow
    data = loader.load_all_data(start_date, end_date, symbols)

    # Extract individual DataFrames
    prices = data.get("prices", pd.DataFrame())
    funding_rates = data.get("funding_rates", pd.DataFrame())
    premium_index = data.get("premium_index", pd.DataFrame())
    quote_volume = data.get("quote_volume", pd.DataFrame())

    # Ensure alignment and fill missing values
    if not prices.empty:
        # Align all data to price timestamps
        common_index = prices.index

        if not funding_rates.empty:
            funding_rates = funding_rates.reindex(common_index, method="ffill")

        if not premium_index.empty:
            premium_index = premium_index.reindex(common_index, method="ffill")

        if not quote_volume.empty:
            quote_volume = quote_volume.reindex(common_index, method="ffill")

        logger.info(f"Data shapes after alignment:")
        logger.info(f"  Prices: {prices.shape}")
        logger.info(f"  Funding rates: {funding_rates.shape}")
        logger.info(f"  Premium index: {premium_index.shape}")
        logger.info(f"  Quote volume: {quote_volume.shape}")

    return prices, funding_rates, premium_index, quote_volume, symbols


def run_optimized_backtest(
    strategy_name: str = "funding_carry",
    start_date: str = "2024-01",
    end_date: str = "2025-05",
    n_workers: int = 32,
    initial_capital: float = 10_000_000,
    leverage: float = 1.0,
    clear_cache: bool = False,
) -> Dict:
    """
    Run optimized backtest with all performance enhancements

    Args:
        strategy_name: Name of the strategy
        start_date: Start date (YYYY-MM format)
        end_date: End date (YYYY-MM format)
        n_workers: Number of parallel workers
        initial_capital: Initial capital
        leverage: Leverage multiplier
        clear_cache: Whether to clear cache before running

    Returns:
        Backtest results dictionary
    """
    # Clear cache if requested
    if clear_cache:
        logger.info("Clearing all caches...")
        clear_all_caches()

    # Start timing
    total_start = time.time()

    # Create output directory
    date_str = f"{start_date.replace('-', '')}_{end_date.replace('-', '')}"
    output_dir = f"outputs/{strategy_name}_{date_str}_optimized"

    logger.info("=" * 80)
    logger.info("OPTIMIZED PARALLEL BACKTEST (FULL UNIVERSE)")
    logger.info(f"Strategy: {strategy_name}")
    logger.info(f"Period: {start_date} to {end_date}")
    logger.info(f"Workers: {n_workers}")
    logger.info(f"Output: {output_dir}")
    logger.info("Optimizations: PyArrow + Float32 + Caching + Numba")
    logger.info("=" * 80)

    # Load data with optimizations
    load_start = time.time()
    prices, funding_rates, premium_index, quote_volume, symbols = load_and_prepare_data(
        start_date, end_date, n_workers
    )
    load_time = time.time() - load_start
    logger.info(f"Data loading time: {load_time:.2f}s")

    if prices.empty:
        logger.error("Failed to load price data")
        return {}

    # Create data dictionary for strategy
    data = {
        "close": prices,
        "premium_index": premium_index,  # Strategy handles empty case
        "quote_volume": quote_volume,  # Strategy handles empty case
    }

    # Generate strategy weights
    weight_start = time.time()
    logger.info("Generating strategy weights...")
    weights = generate_strategy_weights(data)
    weight_time = time.time() - weight_start
    logger.info(f"Weight generation time: {weight_time:.2f}s")

    # Ensure weights are float32 (check first column's dtype for DataFrame)
    if hasattr(weights, "dtypes"):
        # DataFrame case
        if weights.dtypes[0] != np.float32:
            weights = weights.astype(np.float32)
    elif hasattr(weights, "dtype"):
        # Series/array case
        if weights.dtype != np.float32:
            weights = weights.astype(np.float32)

    # Run parallel backtest with Numba optimizations
    backtest_start = time.time()
    logger.info("Running optimized parallel backtest...")

    results = run_simple_parallel_backtest(
        weights=weights,
        prices=prices,
        funding_rates=funding_rates,
        funding_intervals=None,  # Use default 8-hour intervals
        init_cash=initial_capital,
        leverage=leverage,
        maker_fee=0.0002,
        taker_fee=0.0004,
        slippage=0.0005,
        n_workers=n_workers,
        factor_name=strategy_name,
        output_dir=output_dir,
        auto_save=True,
    )

    backtest_time = time.time() - backtest_start
    logger.info(f"Backtest execution time: {backtest_time:.2f}s")

    # Total time
    total_time = time.time() - total_start

    # Print results
    logger.info("\n" + "=" * 80)
    logger.info("BACKTEST RESULTS")
    logger.info("=" * 80)

    if "stats" in results:
        stats = results["stats"]
        for metric, value in stats.items():
            if value is not None:
                if isinstance(value, float):
                    logger.info(f"{metric:30s}: {value:12.2f}")
                else:
                    logger.info(f"{metric:30s}: {value:12}")

    # Funding costs summary
    if "funding_costs" in results and results["funding_costs"]:
        logger.info("\n" + "=" * 80)
        logger.info("FUNDING ANALYSIS")
        logger.info("=" * 80)
        fc = results["funding_costs"]
        logger.info(f"Total Funding Paid:     $ {fc['total_funding_paid']:15,.2f}")
        logger.info(f"Total Funding Received: $ {fc['total_funding_received']:15,.2f}")
        logger.info(f"Net Funding P&L:        $ {fc['net_funding_cost']:15,.2f}")
        logger.info(f"Funding Impact:         {fc['funding_impact_pct']:15.2f}%")

    # Performance summary
    logger.info("\n" + "=" * 80)
    logger.info("PERFORMANCE SUMMARY")
    logger.info("=" * 80)
    logger.info(f"Data Loading:      {load_time:8.2f}s")
    logger.info(f"Weight Generation: {weight_time:8.2f}s")
    logger.info(f"Backtest Execution:{backtest_time:8.2f}s")
    logger.info(f"Total Time:        {total_time:8.2f}s")

    # Memory usage
    import psutil

    process = psutil.Process()
    memory_mb = process.memory_info().rss / 1024 / 1024
    logger.info(f"Memory Usage:      {memory_mb:8.0f} MB")

    logger.info("\n" + "=" * 80)
    if "output_dir" in results:
        logger.info(f"Results saved to: {results['output_dir']}/")
    logger.info("=" * 80)

    # Add performance metrics to results
    results["performance_metrics"] = {
        "data_loading_time": load_time,
        "weight_generation_time": weight_time,
        "backtest_execution_time": backtest_time,
        "total_time": total_time,
        "memory_usage_mb": memory_mb,
    }

    return results


def benchmark_vs_original():
    """Benchmark optimized version against original"""
    import subprocess

    logger.info("\n" + "=" * 80)
    logger.info("PERFORMANCE BENCHMARK: OPTIMIZED vs ORIGINAL")
    logger.info("=" * 80)

    # Test parameters
    test_params = {
        "start_date": "2024-10",
        "end_date": "2024-11",  # 1 month for quick benchmark
        "n_workers": 32,
    }

    # Run optimized version
    logger.info("\n>>> Running OPTIMIZED version...")
    opt_start = time.time()
    opt_results = run_optimized_backtest(**test_params, clear_cache=True)
    opt_time = time.time() - opt_start

    # Run original version (subprocess to isolate)
    logger.info("\n>>> Running ORIGINAL version...")
    orig_start = time.time()
    try:
        result = subprocess.run(
            [sys.executable, "run_backtest.py"],
            capture_output=True,
            text=True,
            timeout=600,  # 10 minute timeout
        )
        orig_time = time.time() - orig_start
    except subprocess.TimeoutExpired:
        orig_time = 600
        logger.warning("Original version timed out after 10 minutes")
    except Exception as e:
        orig_time = -1
        logger.error(f"Failed to run original version: {e}")

    # Print comparison
    logger.info("\n" + "=" * 80)
    logger.info("BENCHMARK RESULTS")
    logger.info("=" * 80)
    logger.info(f"Original version:  {orig_time:8.2f}s")
    logger.info(f"Optimized version: {opt_time:8.2f}s")

    if orig_time > 0:
        speedup = orig_time / opt_time
        logger.info(f"SPEEDUP:           {speedup:8.1f}x faster")

        # Detailed breakdown
        if "performance_metrics" in opt_results:
            pm = opt_results["performance_metrics"]
            logger.info("\nOptimized version breakdown:")
            logger.info(f"  Data Loading:      {pm['data_loading_time']:8.2f}s")
            logger.info(f"  Weight Generation: {pm['weight_generation_time']:8.2f}s")
            logger.info(f"  Backtest:          {pm['backtest_execution_time']:8.2f}s")
            logger.info(f"  Memory Usage:      {pm['memory_usage_mb']:8.0f} MB")

    logger.info("=" * 80)


def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(description="Optimized backtest runner")
    parser.add_argument("--strategy", default="funding_carry", help="Strategy name")
    parser.add_argument("--start", default="2024-01", help="Start date (YYYY-MM)")
    parser.add_argument("--end", default="2025-01", help="End date (YYYY-MM)")
    parser.add_argument("--workers", type=int, default=32, help="Number of workers")
    parser.add_argument(
        "--capital", type=float, default=10_000_000, help="Initial capital"
    )
    parser.add_argument("--leverage", type=float, default=1.0, help="Leverage")
    parser.add_argument(
        "--benchmark", action="store_true", help="Run benchmark comparison"
    )
    parser.add_argument(
        "--clear-cache", action="store_true", help="Clear cache before running"
    )

    args = parser.parse_args()

    if args.benchmark:
        benchmark_vs_original()
    else:
        run_optimized_backtest(
            strategy_name=args.strategy,
            start_date=args.start,
            end_date=args.end,
            n_workers=args.workers,
            initial_capital=args.capital,
            leverage=args.leverage,
            clear_cache=args.clear_cache,
        )


if __name__ == "__main__":
    main()

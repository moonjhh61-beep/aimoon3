"""
Funding Rate Carry Strategy
Based on VibeQuant funding strategy with winsorize_zscore_weight normalization

Strategy:
- Long assets with lowest funding rates (proxied by lowest premium index)
- Short assets with highest funding rates (proxied by highest premium index)
- Filters by quote volume and applies winsorized z-score weighting with EWM smoothing
"""

import pandas as pd
import numpy as np
import logging
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import standardized utility functions
from core.utils.factor_utils import (
    apply_volume_filter,
    apply_dynamic_universe_filter,
    winsorize_zscore_weight,
    winsorize_rank_weight,
    apply_ewm_smoothing,
    ensure_market_neutrality,
    validate_factor_weights,
)

logger = logging.getLogger(__name__)


def generate_strategy_weights(
    data: dict,
    volume_threshold: float = 10_000_000,  # $10M daily volume
    volume_lookback: int = 168,  # 7 days for volume average
    smoothing_window: int = 16,  # 32-period EWM smoothing (halflife)
    winsorize_lower: float = 0.025,
    winsorize_upper: float = 0.975,
) -> pd.DataFrame:
    """
    Generate funding carry strategy weights using standardized normalization process

    Args:
        data: Dictionary with 'close', 'quote_volume', 'premium_index' or similar data
        volume_threshold: Minimum 7-day average volume in USD
        volume_lookback: Hours to calculate volume average (168 = 7 days)
        smoothing_window: EWM halflife for position smoothing
        winsorize_lower: Lower percentile for winsorization
        winsorize_upper: Upper percentile for winsorization

    Returns:
        pd.DataFrame: Portfolio weights (time x symbols)
    """

    # Extract data
    close = data.get("close")
    quote_volume = data.get("quote_volume")

    # Premium index is REQUIRED for funding carry strategy
    premium_index = data.get("premium_index")

    # Initial data statistics
    logger.info("=" * 60)
    logger.info("FUNDING CARRY WEIGHT GENERATION - DEBUG MODE")
    logger.info("=" * 60)
    logger.info(f"Initial data statistics:")
    logger.info(
        f"  Close shape: {close.shape}, Non-null: {close.notna().sum().sum()}/{close.size} ({close.notna().sum().sum()/close.size*100:.1f}%)"
    )
    logger.info(
        f"  Premium shape: {premium_index.shape if premium_index is not None else 'None'}, Non-null: {premium_index.notna().sum().sum()}/{premium_index.size} ({premium_index.notna().sum().sum()/premium_index.size*100:.1f}%)"
    )
    if quote_volume is not None:
        logger.info(
            f"  Volume shape: {quote_volume.shape}, Non-null: {quote_volume.notna().sum().sum()}/{quote_volume.size} ({quote_volume.notna().sum().sum()/quote_volume.size*100:.1f}%)"
        )
        avg_volume = quote_volume.mean().mean()
        logger.info(f"  Average volume: ${avg_volume:,.0f}")
    else:
        logger.info(f"  Volume data: Not available")

    logger.info(f"\nStrategy parameters:")
    logger.info(f"  Volume threshold: ${volume_threshold:,.0f}")
    logger.info(
        f"  Volume lookback: {volume_lookback} hours ({volume_lookback/24:.1f} days)"
    )
    logger.info(f"  Smoothing halflife: {smoothing_window}")
    logger.info(f"  Winsorize range: [{winsorize_lower}, {winsorize_upper}]")

    # Step 1: Calculate alpha signal: negative premium index
    # Higher premium = futures overvalued = higher funding rates = we want to short
    logger.info("\n" + "-" * 60)
    logger.info("Step 1: Creating alpha signal (negative premium index)")
    alpha = -premium_index
    alpha_stats = {
        "non_zero": (alpha != 0).sum().sum(),
        "non_null": alpha.notna().sum().sum(),
        "unique_symbols": (alpha.notna().sum(axis=0) > 0).sum(),
        "min": alpha.min().min(),
        "max": alpha.max().max(),
        "mean": alpha.mean().mean(),
    }
    logger.info(f"  Non-zero values: {alpha_stats['non_zero']:,}")
    logger.info(f"  Non-null values: {alpha_stats['non_null']:,}")
    logger.info(f"  Symbols with data: {alpha_stats['unique_symbols']}")
    logger.info(
        f"  Alpha range: [{alpha_stats['min']:.4f}, {alpha_stats['max']:.4f}], Mean: {alpha_stats['mean']:.4f}"
    )

    # Step 2: Apply volume filter
    logger.info("\n" + "-" * 60)
    logger.info("Step 2: Applying volume filter")
    symbols_before_vol = (alpha.notna().sum(axis=0) > 0).sum()
    values_before_vol = alpha.notna().sum().sum()

    if quote_volume is not None:
        # Calculate average volumes for debugging
        rolling_volumes = quote_volume.rolling(
            window=volume_lookback, min_periods=1
        ).mean()
        low_vol_mask = rolling_volumes < volume_threshold
        low_vol_symbols = low_vol_mask.any(axis=0).sum()
        logger.info(
            f"  Symbols below volume threshold: {low_vol_symbols}/{len(quote_volume.columns)}"
        )

        alpha = apply_volume_filter(
            alpha, quote_volume, volume_threshold, volume_lookback
        )

        symbols_after_vol = (alpha.notna().sum(axis=0) > 0).sum()
        values_after_vol = alpha.notna().sum().sum()
        logger.info(
            f"  Active symbols: {symbols_before_vol} → {symbols_after_vol} (removed: {symbols_before_vol - symbols_after_vol})"
        )
        logger.info(
            f"  Non-null values: {values_before_vol:,} → {values_after_vol:,} (removed: {values_before_vol - values_after_vol:,})"
        )
    else:
        logger.warning("  No volume data available, skipping volume filter")
        symbols_after_vol = symbols_before_vol
        values_after_vol = values_before_vol

    # Step 3: Apply dynamic universe filter
    logger.info("\n" + "-" * 60)
    logger.info("Step 3: Applying dynamic universe filter")
    symbols_before_dyn = (alpha.notna().sum(axis=0) > 0).sum()
    values_before_dyn = alpha.notna().sum().sum()

    alpha = apply_dynamic_universe_filter(alpha, close, logger=logger)

    symbols_after_dyn = (alpha.notna().sum(axis=0) > 0).sum()
    values_after_dyn = alpha.notna().sum().sum()
    logger.info(
        f"  Active symbols: {symbols_before_dyn} → {symbols_after_dyn} (removed: {symbols_before_dyn - symbols_after_dyn})"
    )
    logger.info(
        f"  Non-null values: {values_before_dyn:,} → {values_after_dyn:,} (removed: {values_before_dyn - values_after_dyn:,})"
    )

    # Check if we have any valid symbols after filtering
    valid_symbols = alpha.columns[alpha.notna().any()]
    if len(valid_symbols) == 0:
        logger.warning("❌ No valid symbols after filtering - returning zero weights")
        return pd.DataFrame(
            0.0, index=close.index, columns=close.columns, dtype=np.float32
        )

    logger.info(
        f"\n✓ Valid symbols after all filters: {len(valid_symbols)}/{len(alpha.columns)}"
    )

    # Step 4: Apply winsorized rank-based weighting
    logger.info("\n" + "-" * 60)
    logger.info("Step 4: Applying winsorization and rank-based normalization")
    values_before_win = alpha.notna().sum().sum()
    non_zero_before_win = (alpha != 0).sum().sum()

    weights = winsorize_rank_weight(
        alpha, winsorize_lower, winsorize_upper, use_float64=False
    )

    non_zero_after_win = (weights != 0).sum().sum()
    weights_range = (weights.min().min(), weights.max().max())
    logger.info(f"  Non-zero values: {non_zero_before_win:,} → {non_zero_after_win:,}")
    logger.info(f"  Weights range: [{weights_range[0]:.6f}, {weights_range[1]:.6f}]")

    # Check for any timestamps with all zeros
    zero_timestamps = weights.index[(weights != 0).sum(axis=1) == 0]
    if len(zero_timestamps) > 0:
        logger.warning(
            f"  ⚠️  Found {len(zero_timestamps)} timestamps with ALL ZERO weights after winsorize!"
        )
        logger.warning(f"  First 5: {zero_timestamps[:5].tolist()}")

    # Step 5: Apply EWM smoothing
    logger.info("\n" + "-" * 60)
    logger.info("Step 5: Applying EWM smoothing")
    non_zero_before_smooth = (weights != 0).sum().sum()

    if smoothing_window > 1:
        weights = apply_ewm_smoothing(weights, halflife=smoothing_window)

    non_zero_after_smooth = (weights != 0).sum().sum()
    logger.info(
        f"  Non-zero values: {non_zero_before_smooth:,} → {non_zero_after_smooth:,}"
    )
    logger.info(f"  Halflife: {smoothing_window} hours")

    # Step 6: Ensure market neutrality
    logger.info("\n" + "-" * 60)
    logger.info("Step 6: Ensuring market neutrality")
    non_zero_before_neutral = (weights != 0).sum().sum()

    weights = ensure_market_neutrality(weights, convert_to_float32=True, logger=logger)

    non_zero_after_neutral = (weights != 0).sum().sum()
    logger.info(
        f"  Non-zero values: {non_zero_before_neutral:,} → {non_zero_after_neutral:,}"
    )

    # Step 7: Validate weights
    logger.info("\n" + "-" * 60)
    logger.info("Step 7: Validating weights")
    is_valid, stats = validate_factor_weights(weights, logger=logger)
    if not is_valid:
        logger.warning(f"  ⚠️  Weight validation failed: {stats}")
    else:
        logger.info(f"  ✓ Weights validated successfully")

    # Create full weights matrix with zeros for filtered symbols
    full_weights = pd.DataFrame(
        0.0, index=close.index, columns=close.columns, dtype=np.float32
    )
    if not weights.empty:
        # Only copy non-empty columns that exist in both dataframes
        common_columns = weights.columns.intersection(full_weights.columns)
        full_weights[common_columns] = weights[common_columns]

    # Final comprehensive statistics
    logger.info("\n" + "=" * 60)
    logger.info("FINAL WEIGHT STATISTICS")
    logger.info("=" * 60)

    # Position counts
    active_positions = (full_weights != 0).sum(axis=1)
    long_positions = (full_weights > 0).sum(axis=1)
    short_positions = (full_weights < 0).sum(axis=1)

    logger.info(f"\nPosition counts across time:")
    logger.info(
        f"  Active positions - Mean: {active_positions.mean():.1f}, Min: {active_positions.min()}, Max: {active_positions.max()}"
    )
    logger.info(
        f"  Long positions - Mean: {long_positions.mean():.1f}, Min: {long_positions.min()}, Max: {long_positions.max()}"
    )
    logger.info(
        f"  Short positions - Mean: {short_positions.mean():.1f}, Min: {short_positions.min()}, Max: {short_positions.max()}"
    )

    # Position distribution percentiles
    logger.info(f"\nActive position distribution:")
    logger.info(f"  25th percentile: {active_positions.quantile(0.25):.0f}")
    logger.info(f"  50th percentile (median): {active_positions.quantile(0.50):.0f}")
    logger.info(f"  75th percentile: {active_positions.quantile(0.75):.0f}")
    logger.info(f"  90th percentile: {active_positions.quantile(0.90):.0f}")

    # Check for problematic timestamps
    zero_position_timestamps = full_weights.index[active_positions == 0]
    if len(zero_position_timestamps) > 0:
        logger.warning(
            f"\n⚠️  Found {len(zero_position_timestamps)} timestamps with ZERO positions!"
        )
        logger.warning(f"  First 10: {zero_position_timestamps[:10].tolist()}")
        logger.warning(
            f"  This represents {len(zero_position_timestamps)/len(full_weights)*100:.1f}% of all timestamps"
        )

    # Low position timestamps
    low_position_threshold = 10
    low_position_timestamps = full_weights.index[
        active_positions < low_position_threshold
    ]
    if len(low_position_timestamps) > 0:
        logger.warning(
            f"\n⚠️  Found {len(low_position_timestamps)} timestamps with < {low_position_threshold} positions"
        )
        logger.warning(
            f"  This represents {len(low_position_timestamps)/len(full_weights)*100:.1f}% of all timestamps"
        )

    # Sample detailed log for debugging (every 24 hours)
    logger.info(f"\nSample timestamp details (every 24 hours):")
    for i, timestamp in enumerate(full_weights.index[::24][:5]):  # First 5 days
        row = full_weights.loc[timestamp]
        active = (row != 0).sum()
        long = (row > 0).sum()
        short = (row < 0).sum()
        weight_sum = row.sum()
        abs_sum = row.abs().sum()

        logger.info(
            f"  {timestamp}: Active={active:3d} (L:{long:3d}/S:{short:3d}), Sum={weight_sum:+.6f}, |Sum|={abs_sum:.6f}"
        )

    # Market neutrality check
    if stats:
        logger.info(f"\nMarket neutrality validation:")
        logger.info(f"  Max weight sum error: {stats['max_weight_sum_error']:.6f}")
        logger.info(f"  Max exposure error: {stats['max_abs_sum_error']:.6f}")

    # Symbol coverage
    symbols_with_positions = (full_weights != 0).any(axis=0).sum()
    logger.info(f"\nSymbol coverage:")
    logger.info(
        f"  Symbols with any positions: {symbols_with_positions}/{len(full_weights.columns)}"
    )
    logger.info(
        f"  Coverage rate: {symbols_with_positions/len(full_weights.columns)*100:.1f}%"
    )

    logger.info("\n" + "=" * 60)
    logger.info("Weight generation completed")
    logger.info("=" * 60)

    return full_weights

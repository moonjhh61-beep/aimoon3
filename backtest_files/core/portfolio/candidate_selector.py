"""
Candidate Selector for Portfolio Manager

Selects eligible factors based on performance criteria.
"""

import os
import sys
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
import logging

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.config_loader import ConfigLoader
from utils.data_loader import DataLoader

logger = logging.getLogger(__name__)


class CandidateSelector:
    """Selects and filters candidate factors for portfolio construction"""
    
    def __init__(self, config_loader: ConfigLoader = None, data_loader: DataLoader = None):
        """
        Initialize the candidate selector
        
        Args:
            config_loader: Configuration loader instance
            data_loader: Data loader instance
        """
        self.config_loader = config_loader or ConfigLoader()
        self.data_loader = data_loader or DataLoader()
        self.criteria = self.config_loader.load_selection_criteria()
        
    def get_profitable_factors(self) -> pd.DataFrame:
        """
        Get all profitable factors from database with performance metrics
        
        Returns:
            DataFrame with factor information
        """
        # Load all profitable factors
        factors_df = self.data_loader.load_all_profitable_factors()
        
        # Add data availability check
        factor_names = factors_df['factor_name'].tolist()
        available, missing = self.data_loader.verify_data_availability(factor_names)
        
        # Filter to only factors with available data
        factors_df = factors_df[factors_df['factor_name'].isin(available)]
        
        logger.info(f"Found {len(factors_df)} profitable factors with available data")
        return factors_df
    
    def apply_performance_filters(self, factors_df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply performance-based filtering criteria
        
        Args:
            factors_df: DataFrame with factor information
            
        Returns:
            Filtered DataFrame
        """
        perf_criteria = self.criteria.get('performance_thresholds', {})
        
        initial_count = len(factors_df)
        
        # Apply Sharpe ratio filter
        min_sharpe = perf_criteria.get('min_sharpe_ratio', 1.5)
        factors_df = factors_df[factors_df['sharpe_ratio'] >= min_sharpe]
        logger.info(f"After Sharpe >= {min_sharpe}: {len(factors_df)} factors")
        
        # Apply total return filter (2-year backtest)
        min_return = perf_criteria.get('min_total_return', 0.5)  # 50% as decimal
        if 'total_return' in factors_df.columns:
            # Convert to decimal if in percentage form
            return_values = factors_df['total_return']
            if return_values.min() > 1:  # Likely in percentage form
                return_values = return_values / 100
            factors_df = factors_df[return_values >= min_return]
            logger.info(f"After total return >= {min_return*100}%: {len(factors_df)} factors")
        
        # Apply turnover filter
        max_turnover = perf_criteria.get('max_daily_turnover', 2.0)  # 200% as decimal
        if 'daily_turnover' in factors_df.columns:
            # Convert percentage to decimal if needed
            turnover_values = factors_df['daily_turnover']
            if turnover_values.max() > 10:  # Likely in percentage form
                turnover_values = turnover_values / 100
            factors_df = factors_df[turnover_values <= max_turnover]
            logger.info(f"After turnover <= {max_turnover*100}%: {len(factors_df)} factors")
        
        # Apply win rate filter
        min_win_rate = perf_criteria.get('min_win_rate', 0.45)  # 45% as decimal
        if 'win_rate' in factors_df.columns:
            win_rate_values = factors_df['win_rate']
            if win_rate_values.max() > 1:  # Likely in percentage form
                win_rate_values = win_rate_values / 100
            factors_df = factors_df[win_rate_values >= min_win_rate]
            logger.info(f"After win rate >= {min_win_rate*100}%: {len(factors_df)} factors")
        
        # Apply max drawdown filter
        max_drawdown = perf_criteria.get('max_drawdown', -0.30)  # -30% as decimal
        if 'max_drawdown' in factors_df.columns:
            # Drawdown should be negative
            drawdown_values = factors_df['max_drawdown']
            if drawdown_values.min() < -1:  # Likely in percentage form
                drawdown_values = drawdown_values / 100
            factors_df = factors_df[drawdown_values >= max_drawdown]
            logger.info(f"After max drawdown >= {max_drawdown*100}%: {len(factors_df)} factors")
        
        logger.info(f"Performance filtering: {initial_count} -> {len(factors_df)} factors")
        return factors_df
    
    def get_selected_candidates(self) -> Tuple[List[str], pd.DataFrame]:
        """
        Get final list of selected candidate factors
        
        Returns:
            Tuple of (factor_names_list, full_dataframe)
        """
        # Step 1: Get profitable factors with data
        factors_df = self.get_profitable_factors()
        
        if factors_df.empty:
            logger.warning("No profitable factors found")
            return [], pd.DataFrame()
        
        # Step 2: Apply performance filters
        factors_df = self.apply_performance_filters(factors_df)
        
        if factors_df.empty:
            logger.warning("No factors passed performance filters")
            return [], pd.DataFrame()
        
        # Step 3: Sort by Sharpe ratio (let HRP handle diversity)
        factors_df = factors_df.sort_values('sharpe_ratio', ascending=False)
        
        # Optional: Limit to top N factors based on configuration
        portfolio_size = self.criteria.get('portfolio_size', {})
        max_factors = portfolio_size.get('max_factors', 100)  # Default 100 from config
        if len(factors_df) > max_factors:
            logger.info(f"Limiting to top {max_factors} factors by Sharpe ratio")
            factors_df = factors_df.head(max_factors)
        
        # Get factor names
        factor_names = factors_df['factor_name'].tolist()
        
        logger.info(f"Selected {len(factor_names)} candidate factors for portfolio")
        
        # Log strategy type distribution if available
        if 'strategy_type' in factors_df.columns:
            type_counts = factors_df['strategy_type'].value_counts()
            logger.info(f"Strategy type distribution: {type_counts.to_dict()}")
        
        return factor_names, factors_df
    
    def get_factor_summary(self, factors_df: pd.DataFrame) -> pd.DataFrame:
        """
        Create a summary of selected factors
        
        Args:
            factors_df: DataFrame with factor information
            
        Returns:
            Summary DataFrame
        """
        summary_columns = [
            'factor_name', 
            'strategy_type',
            'sharpe_ratio', 
            'total_return',
            'max_drawdown',
            'daily_turnover',
            'win_rate'
        ]
        
        # Select only columns that exist
        available_columns = [col for col in summary_columns if col in factors_df.columns]
        summary = factors_df[available_columns].copy()
        
        # Format percentages
        if 'total_return' in summary.columns:
            summary['total_return'] = summary['total_return'].apply(lambda x: f"{x:.1f}%")
        if 'max_drawdown' in summary.columns:
            summary['max_drawdown'] = summary['max_drawdown'].apply(lambda x: f"{x:.1f}%")
        if 'daily_turnover' in summary.columns:
            summary['daily_turnover'] = summary['daily_turnover'].apply(lambda x: f"{x:.1f}%")
        if 'win_rate' in summary.columns:
            summary['win_rate'] = summary['win_rate'].apply(lambda x: f"{x:.1f}%")
        
        return summary


# Example usage
if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    
    # Create selector
    selector = CandidateSelector()
    
    # Get selected candidates
    factor_names, factors_df = selector.get_selected_candidates()
    
    if factor_names:
        print(f"\nSelected {len(factor_names)} candidate factors")
        
        # Show summary
        summary = selector.get_factor_summary(factors_df)
        print("\nTop 10 selected factors:")
        print(summary.head(10).to_string(index=False))
        
        # Show strategy type distribution
        if 'strategy_type' in factors_df.columns:
            print("\nStrategy type distribution:")
            print(factors_df['strategy_type'].value_counts())
    else:
        print("No factors selected")
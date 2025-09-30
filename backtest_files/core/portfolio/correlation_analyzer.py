"""
Correlation Analyzer for Portfolio Manager

Analyzes correlations between factor returns using multiple methods.
"""

import os
import sys
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from scipy import stats
import logging

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.config_loader import ConfigLoader
from utils.data_loader import DataLoader

logger = logging.getLogger(__name__)


class CorrelationAnalyzer:
    """Analyzes correlations between factor returns"""
    
    def __init__(self, config_loader: ConfigLoader = None, data_loader: DataLoader = None):
        """
        Initialize the correlation analyzer
        
        Args:
            config_loader: Configuration loader instance
            data_loader: Data loader instance
        """
        self.config_loader = config_loader or ConfigLoader()
        self.data_loader = data_loader or DataLoader()
        self.config = self.config_loader.load_correlation_config()
        
    def load_returns_matrix(self, factor_list: List[str]) -> pd.DataFrame:
        """
        Load returns data for multiple factors into a single DataFrame
        
        Args:
            factor_list: List of factor names
            
        Returns:
            DataFrame with returns for each factor as columns
        """
        returns_df = self.data_loader.load_multiple_returns(factor_list)
        
        if returns_df.empty:
            logger.error("Failed to load returns data")
            return pd.DataFrame()
        
        # Apply lookback period from config
        primary_metrics = self.config.get('primary_metrics', {})
        lookback_days = primary_metrics.get('lookback_period', 252)
        min_data_points = primary_metrics.get('min_data_points', 168)
        
        # Convert days to hours (24 hours per day)
        lookback_hours = lookback_days * 24
        
        # Use only recent data based on lookback period
        if len(returns_df) > lookback_hours:
            returns_df = returns_df.iloc[-lookback_hours:]
            logger.info(f"Using last {lookback_days} days ({lookback_hours} hours) of data")
        
        # Check minimum data requirements
        valid_columns = []
        for col in returns_df.columns:
            non_null_count = returns_df[col].notna().sum()
            if non_null_count >= min_data_points:
                valid_columns.append(col)
            else:
                logger.warning(f"Factor {col} has insufficient data: {non_null_count} < {min_data_points}")
        
        returns_df = returns_df[valid_columns]
        
        logger.info(f"Loaded returns matrix: {returns_df.shape}")
        return returns_df
    
    def calculate_pearson_correlation(self, returns_df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate Pearson correlation matrix
        
        Args:
            returns_df: DataFrame with returns
            
        Returns:
            Pearson correlation matrix
        """
        corr_matrix = returns_df.corr(method='pearson')
        logger.info(f"Calculated Pearson correlation matrix: {corr_matrix.shape}")
        return corr_matrix
    
    def calculate_spearman_correlation(self, returns_df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate Spearman rank correlation matrix
        
        Args:
            returns_df: DataFrame with returns
            
        Returns:
            Spearman correlation matrix
        """
        corr_matrix = returns_df.corr(method='spearman')
        logger.info(f"Calculated Spearman correlation matrix: {corr_matrix.shape}")
        return corr_matrix
    
    def calculate_kendall_correlation(self, returns_df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate Kendall Tau correlation matrix
        
        Args:
            returns_df: DataFrame with returns
            
        Returns:
            Kendall correlation matrix
        """
        corr_matrix = returns_df.corr(method='kendall')
        logger.info(f"Calculated Kendall correlation matrix: {corr_matrix.shape}")
        return corr_matrix
    
    def calculate_tail_correlation(self, returns_df: pd.DataFrame, 
                                  percentile: Optional[float] = None) -> pd.DataFrame:
        """
        Calculate correlation in the tails of the distribution
        
        Args:
            returns_df: DataFrame with returns
            percentile: Percentile for tail definition (default from config)
            
        Returns:
            Tail correlation matrix
        """
        if percentile is None:
            corr_types = self.config.get('correlation_types', {})
            percentile = corr_types.get('tail_percentile', 95)
        
        # Calculate threshold for tail
        threshold = np.percentile(np.abs(returns_df.values.flatten()), percentile)
        
        # Create tail returns (only extreme values)
        tail_returns = returns_df.copy()
        
        # Mask non-tail values with NaN
        for col in tail_returns.columns:
            mask = np.abs(tail_returns[col]) < threshold
            tail_returns.loc[mask, col] = np.nan
        
        # Calculate correlation on tail values
        tail_corr = tail_returns.corr(method='pearson')
        
        # Fill NaN values with regular correlation for stability
        regular_corr = returns_df.corr(method='pearson')
        tail_corr = tail_corr.fillna(regular_corr)
        
        logger.info(f"Calculated tail correlation at {percentile}th percentile")
        return tail_corr
    
    def calculate_rolling_correlation(self, returns_df: pd.DataFrame, 
                                     factor1: str, factor2: str) -> pd.Series:
        """
        Calculate rolling correlation between two factors
        
        Args:
            returns_df: DataFrame with returns
            factor1: First factor name
            factor2: Second factor name
            
        Returns:
            Series with rolling correlation values
        """
        rolling_config = self.config.get('rolling_window', {})
        window_days = rolling_config.get('window_size', 126)
        min_periods_days = rolling_config.get('min_periods', 100)
        
        # Convert to hours
        window_hours = window_days * 24
        min_periods = min_periods_days * 24
        
        if factor1 not in returns_df.columns or factor2 not in returns_df.columns:
            logger.error(f"Factors {factor1} or {factor2} not found in returns data")
            return pd.Series()
        
        # Calculate rolling correlation
        rolling_corr = returns_df[factor1].rolling(
            window=window_hours, 
            min_periods=min_periods
        ).corr(returns_df[factor2])
        
        logger.info(f"Calculated rolling correlation between {factor1} and {factor2}")
        return rolling_corr
    
    def calculate_all_rolling_correlations(self, returns_df: pd.DataFrame) -> Dict:
        """
        Calculate rolling correlations for all factor pairs
        
        Args:
            returns_df: DataFrame with returns
            
        Returns:
            Dictionary with rolling correlations for each pair
        """
        rolling_corrs = {}
        factors = returns_df.columns.tolist()
        
        for i, factor1 in enumerate(factors):
            for factor2 in factors[i+1:]:
                pair_key = f"{factor1}_{factor2}"
                rolling_corrs[pair_key] = self.calculate_rolling_correlation(
                    returns_df, factor1, factor2
                )
        
        logger.info(f"Calculated rolling correlations for {len(rolling_corrs)} pairs")
        return rolling_corrs
    
    def get_correlation_matrix(self, factor_list: List[str], 
                             method: str = 'pearson') -> pd.DataFrame:
        """
        Get correlation matrix using specified method
        
        Args:
            factor_list: List of factor names
            method: Correlation method ('pearson', 'spearman', 'kendall', 'tail')
            
        Returns:
            Correlation matrix
        """
        # Load returns data
        returns_df = self.load_returns_matrix(factor_list)
        
        if returns_df.empty:
            return pd.DataFrame()
        
        # Calculate correlation based on method
        if method == 'pearson':
            corr_matrix = self.calculate_pearson_correlation(returns_df)
        elif method == 'spearman':
            corr_matrix = self.calculate_spearman_correlation(returns_df)
        elif method == 'kendall':
            corr_matrix = self.calculate_kendall_correlation(returns_df)
        elif method == 'tail':
            corr_matrix = self.calculate_tail_correlation(returns_df)
        else:
            logger.warning(f"Unknown method {method}, using Pearson")
            corr_matrix = self.calculate_pearson_correlation(returns_df)
        
        return corr_matrix
    
    def analyze_correlation_stability(self, returns_df: pd.DataFrame) -> Dict:
        """
        Analyze stability of correlations over time
        
        Args:
            returns_df: DataFrame with returns
            
        Returns:
            Dictionary with stability metrics
        """
        rolling_corrs = self.calculate_all_rolling_correlations(returns_df)
        
        stability_metrics = {}
        
        for pair_key, rolling_corr in rolling_corrs.items():
            # Calculate stability metrics
            corr_std = rolling_corr.std()
            corr_mean = rolling_corr.mean()
            corr_min = rolling_corr.min()
            corr_max = rolling_corr.max()
            corr_range = corr_max - corr_min
            
            stability_metrics[pair_key] = {
                'mean': corr_mean,
                'std': corr_std,
                'min': corr_min,
                'max': corr_max,
                'range': corr_range,
                'coefficient_of_variation': corr_std / abs(corr_mean) if corr_mean != 0 else np.inf
            }
        
        return stability_metrics
    
    def identify_high_correlation_pairs(self, corr_matrix: pd.DataFrame) -> List[Tuple[str, str, float]]:
        """
        Identify factor pairs with high correlations
        
        Args:
            corr_matrix: Correlation matrix
            
        Returns:
            List of (factor1, factor2, correlation) tuples
        """
        thresholds = self.config.get('thresholds', {})
        high_corr_threshold = thresholds.get('high_correlation', 0.7)
        
        high_corr_pairs = []
        
        # Get upper triangle of correlation matrix (excluding diagonal)
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                factor1 = corr_matrix.columns[i]
                factor2 = corr_matrix.columns[j]
                corr_value = corr_matrix.iloc[i, j]
                
                if abs(corr_value) >= high_corr_threshold:
                    high_corr_pairs.append((factor1, factor2, corr_value))
        
        # Sort by absolute correlation
        high_corr_pairs.sort(key=lambda x: abs(x[2]), reverse=True)
        
        logger.info(f"Found {len(high_corr_pairs)} high correlation pairs (|corr| >= {high_corr_threshold})")
        return high_corr_pairs
    
    def calculate_correlation_statistics(self, corr_matrix: pd.DataFrame) -> Dict:
        """
        Calculate summary statistics for correlation matrix
        
        Args:
            corr_matrix: Correlation matrix
            
        Returns:
            Dictionary with statistics
        """
        # Get upper triangle values (excluding diagonal)
        upper_triangle = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                upper_triangle.append(corr_matrix.iloc[i, j])
        
        upper_triangle = np.array(upper_triangle)
        
        stats = {
            'mean_correlation': np.mean(upper_triangle),
            'median_correlation': np.median(upper_triangle),
            'std_correlation': np.std(upper_triangle),
            'min_correlation': np.min(upper_triangle),
            'max_correlation': np.max(upper_triangle),
            'mean_abs_correlation': np.mean(np.abs(upper_triangle)),
            'percent_high_correlation': np.mean(np.abs(upper_triangle) >= 0.7) * 100,
            'percent_negative': np.mean(upper_triangle < 0) * 100
        }
        
        return stats
    
    def create_correlation_report(self, factor_list: List[str]) -> Dict:
        """
        Create comprehensive correlation analysis report
        
        Args:
            factor_list: List of factor names
            
        Returns:
            Dictionary with correlation analysis results
        """
        report = {}
        
        # Load returns
        returns_df = self.load_returns_matrix(factor_list)
        
        if returns_df.empty:
            logger.error("Cannot create correlation report - no returns data")
            return report
        
        # Calculate different correlation types
        correlation_types = self.config.get('correlation_types', {})
        
        if correlation_types.get('pearson', True):
            report['pearson_correlation'] = self.calculate_pearson_correlation(returns_df)
        
        if correlation_types.get('spearman', True):
            report['spearman_correlation'] = self.calculate_spearman_correlation(returns_df)
        
        if correlation_types.get('tail_correlation', True):
            report['tail_correlation'] = self.calculate_tail_correlation(returns_df)
        
        # Calculate statistics
        if 'pearson_correlation' in report:
            report['correlation_statistics'] = self.calculate_correlation_statistics(
                report['pearson_correlation']
            )
            report['high_correlation_pairs'] = self.identify_high_correlation_pairs(
                report['pearson_correlation']
            )
        
        # Analyze stability
        report['correlation_stability'] = self.analyze_correlation_stability(returns_df)
        
        logger.info("Created comprehensive correlation report")
        return report


# Example usage
if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    
    # Create analyzer
    analyzer = CorrelationAnalyzer()
    
    # Get some test factors
    data_loader = DataLoader()
    factors_df = data_loader.load_all_profitable_factors()
    
    if len(factors_df) >= 5:
        # Test with top 5 factors
        test_factors = factors_df.nlargest(5, 'sharpe_ratio')['factor_name'].tolist()
        
        print(f"\nAnalyzing correlations for factors: {test_factors}")
        
        # Get correlation matrix
        corr_matrix = analyzer.get_correlation_matrix(test_factors)
        
        if not corr_matrix.empty:
            print("\nPearson Correlation Matrix:")
            print(corr_matrix.round(3))
            
            # Get high correlation pairs
            high_corr_pairs = analyzer.identify_high_correlation_pairs(corr_matrix)
            if high_corr_pairs:
                print("\nHigh Correlation Pairs:")
                for factor1, factor2, corr in high_corr_pairs:
                    print(f"  {factor1} <-> {factor2}: {corr:.3f}")
            
            # Calculate statistics
            stats = analyzer.calculate_correlation_statistics(corr_matrix)
            print("\nCorrelation Statistics:")
            for key, value in stats.items():
                print(f"  {key}: {value:.3f}")
    else:
        print("Not enough factors for correlation analysis")
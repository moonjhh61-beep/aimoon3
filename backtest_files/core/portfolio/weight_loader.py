"""
Weight Loader Module

Loads pre-computed factor weights from parquet files for efficient portfolio backtesting
"""

import os
import logging
import pandas as pd
from pathlib import Path
from typing import Dict, Optional, List, Tuple

logger = logging.getLogger(__name__)


class WeightLoader:
    """Loads pre-computed factor weights from disk"""
    
    def __init__(self, weights_dir: Optional[str] = None):
        """
        Initialize weight loader
        
        Args:
            weights_dir: Directory containing weight parquet files
                        Defaults to ai_research/generated_factors/factor_weights/
        """
        if weights_dir is None:
            base_dir = Path(__file__).parent.parent.parent
            weights_dir = base_dir / 'ai_research' / 'generated_factors' / 'factor_weights'
        
        self.weights_dir = Path(weights_dir)
        
        if not self.weights_dir.exists():
            raise ValueError(f"Weights directory not found: {self.weights_dir}")
        
        logger.info(f"Weight loader initialized with directory: {self.weights_dir}")
        
        # Cache loaded weights to avoid repeated disk reads
        self._weight_cache = {}
    
    def get_available_factors(self) -> List[str]:
        """
        Get list of factors with available weight files
        
        Returns:
            List of factor names (without .parquet extension)
        """
        weight_files = list(self.weights_dir.glob('*.parquet'))
        factor_names = [f.stem for f in weight_files]
        logger.info(f"Found {len(factor_names)} factor weight files")
        return factor_names
    
    def load_single_factor_weights(self, 
                                  factor_name: str,
                                  start_date: Optional[str] = None,
                                  end_date: Optional[str] = None) -> Optional[pd.DataFrame]:
        """
        Load weights for a single factor
        
        Args:
            factor_name: Name of the factor
            start_date: Optional start date to filter weights
            end_date: Optional end date to filter weights
            
        Returns:
            DataFrame with factor weights or None if not found
        """
        # Check cache first
        cache_key = (factor_name, start_date, end_date)
        if cache_key in self._weight_cache:
            return self._weight_cache[cache_key]
        
        weight_file = self.weights_dir / f"{factor_name}.parquet"
        
        if not weight_file.exists():
            logger.warning(f"Weight file not found for {factor_name}: {weight_file}")
            return None
        
        try:
            # Load weights
            weights = pd.read_parquet(weight_file)
            
            # Filter by date range if specified
            if start_date or end_date:
                if start_date:
                    weights = weights[weights.index >= pd.Timestamp(start_date)]
                if end_date:
                    weights = weights[weights.index <= pd.Timestamp(end_date)]
            
            # Cache the result
            self._weight_cache[cache_key] = weights
            
            logger.debug(f"Loaded weights for {factor_name}: shape {weights.shape}")
            return weights
            
        except Exception as e:
            logger.error(f"Error loading weights for {factor_name}: {e}")
            return None
    
    def load_multiple_factor_weights(self,
                                    factor_list: List[str],
                                    start_date: Optional[str] = None,
                                    end_date: Optional[str] = None) -> Dict[str, pd.DataFrame]:
        """
        Load weights for multiple factors
        
        Args:
            factor_list: List of factor names
            start_date: Optional start date to filter weights
            end_date: Optional end date to filter weights
            
        Returns:
            Dictionary mapping factor names to weight DataFrames
        """
        factor_weights = {}
        
        for factor_name in factor_list:
            weights = self.load_single_factor_weights(factor_name, start_date, end_date)
            if weights is not None:
                factor_weights[factor_name] = weights
            else:
                logger.warning(f"Skipping {factor_name} - no weights found")
        
        logger.info(f"Loaded weights for {len(factor_weights)}/{len(factor_list)} factors")
        return factor_weights
    
    def combine_factor_weights(self,
                              factor_weights: Dict[str, pd.DataFrame],
                              hrp_weights: Dict[str, float]) -> pd.DataFrame:
        """
        Combine multiple factor weights using HRP weights
        
        Args:
            factor_weights: Dictionary of factor_name -> weight DataFrame
            hrp_weights: Dictionary of factor_name -> HRP weight
            
        Returns:
            Combined portfolio weights DataFrame
        """
        if not factor_weights:
            raise ValueError("No factor weights provided")
        
        # Get common index and columns
        all_indices = set()
        all_columns = set()
        
        for weights in factor_weights.values():
            all_indices.update(weights.index)
            all_columns.update(weights.columns)
        
        # Create combined dataframe
        combined = pd.DataFrame(
            index=sorted(all_indices),
            columns=sorted(all_columns),
            dtype=float
        ).fillna(0.0)
        
        # Combine weighted signals
        successful_factors = 0
        for factor_name, weights in factor_weights.items():
            if factor_name not in hrp_weights:
                logger.warning(f"No HRP weight for {factor_name}, skipping")
                continue
            
            hrp_weight = hrp_weights[factor_name]
            if hrp_weight == 0:
                logger.debug(f"Zero HRP weight for {factor_name}, skipping")
                continue
            
            try:
                # Add weighted factor signals
                for col in weights.columns:
                    if col in combined.columns:
                        combined.loc[weights.index, col] += weights[col] * hrp_weight
                
                successful_factors += 1
                logger.debug(f"Added {factor_name} with weight {hrp_weight:.4f}")
                
            except Exception as e:
                logger.error(f"Error combining {factor_name}: {e}")
                continue
        
        logger.info(f"Combined {successful_factors} factors into portfolio weights")
        
        # Normalize if needed (optional - portfolio should already be normalized)
        # Each row (timestamp) should sum to approximately 0 (market neutral)
        # And absolute values should sum to approximately 1 (fully invested)
        
        return combined
    
    def verify_weights(self, weights: pd.DataFrame) -> Tuple[bool, str]:
        """
        Verify weight DataFrame integrity
        
        Args:
            weights: Weight DataFrame to verify
            
        Returns:
            Tuple of (is_valid, message)
        """
        # Check if empty
        if weights.empty:
            return False, "Weights DataFrame is empty"
        
        # Check for NaN values
        nan_count = weights.isna().sum().sum()
        if nan_count > 0:
            return False, f"Weights contain {nan_count} NaN values"
        
        # Check for infinite values
        inf_count = np.isinf(weights).sum().sum()
        if inf_count > 0:
            return False, f"Weights contain {inf_count} infinite values"
        
        # Check market neutrality (sum close to 0)
        row_sums = weights.sum(axis=1)
        max_deviation = row_sums.abs().max()
        if max_deviation > 0.01:  # Allow 1% deviation
            logger.warning(f"Weights not perfectly market neutral, max deviation: {max_deviation:.4f}")
        
        # Check position sizes (abs sum close to 1)
        abs_sums = weights.abs().sum(axis=1)
        mean_abs_sum = abs_sums.mean()
        if abs(mean_abs_sum - 1.0) > 0.1:  # Allow 10% deviation
            logger.warning(f"Position sizes not normalized, mean abs sum: {mean_abs_sum:.4f}")
        
        return True, "Weights verified successfully"
    
    def clear_cache(self):
        """Clear the weight cache to free memory"""
        self._weight_cache.clear()
        logger.info("Weight cache cleared")


def load_portfolio_weights(hrp_weights: Dict[str, float],
                          start_date: Optional[str] = None,
                          end_date: Optional[str] = None,
                          weights_dir: Optional[str] = None) -> pd.DataFrame:
    """
    Convenience function to load and combine portfolio weights
    
    Args:
        hrp_weights: Dictionary of factor_name -> HRP weight
        start_date: Optional start date
        end_date: Optional end date
        weights_dir: Optional custom weights directory
        
    Returns:
        Combined portfolio weights DataFrame
    """
    loader = WeightLoader(weights_dir)
    
    # Get factor list from HRP weights
    factor_list = list(hrp_weights.keys())
    
    # Load individual factor weights
    factor_weights = loader.load_multiple_factor_weights(
        factor_list, 
        start_date, 
        end_date
    )
    
    # Combine with HRP weights
    combined = loader.combine_factor_weights(factor_weights, hrp_weights)
    
    # Verify
    is_valid, message = loader.verify_weights(combined)
    if not is_valid:
        logger.error(f"Weight verification failed: {message}")
    
    return combined


# Add numpy import at the top
import numpy as np
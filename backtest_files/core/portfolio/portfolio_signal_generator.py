"""
Portfolio Signal Generator

Dynamically loads and executes factor strategies to generate portfolio signals
without requiring pre-computed weights.parquet files.
"""

import os
import sys
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import logging
import importlib.util
import inspect

# Add paths for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

logger = logging.getLogger(__name__)


class PortfolioSignalGenerator:
    """Generates portfolio signals by dynamically running factor strategies"""
    
    def __init__(self):
        """Initialize the signal generator"""
        self.base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.factors_dir = os.path.join(self.base_dir, 'factors')
        self.ai_factors_dir = os.path.join(self.base_dir, 'ai_research', 'generated_factors')
        
    def load_factor_class(self, factor_name: str):
        """
        Dynamically load a factor class from file
        
        Args:
            factor_name: Name of the factor
            
        Returns:
            Factor class object
        """
        # Try different locations
        possible_paths = [
            # AI generated factors in 'all' folder
            os.path.join(self.ai_factors_dir, 'all', f"{factor_name}.py"),
            # AI generated factors in 'profitable' folder
            os.path.join(self.ai_factors_dir, 'profitable', f"{factor_name}.py"),
            # AI generated factors in root
            os.path.join(self.ai_factors_dir, f"{factor_name}.py"),
            # Manual factors
            os.path.join(self.factors_dir, f"{factor_name}.py"),
            # With _factor suffix
            os.path.join(self.factors_dir, f"{factor_name}_factor.py"),
        ]
        
        factor_path = None
        for path in possible_paths:
            if os.path.exists(path):
                factor_path = path
                break
        
        if not factor_path:
            logger.error(f"Factor file not found for {factor_name}")
            logger.error(f"Searched in: {possible_paths}")
            return None
        
        logger.info(f"Loading factor from: {factor_path}")
        
        # Load the module
        spec = importlib.util.spec_from_file_location(factor_name, factor_path)
        module = importlib.util.module_from_spec(spec)
        
        # Add to sys.modules to handle imports within the factor
        sys.modules[factor_name] = module
        
        # Fix relative imports by ensuring parent packages are available
        if 'factors' in factor_path:
            # Make sure the factors module is available for relative imports
            import factors
            sys.modules['factors'] = factors
        
        try:
            spec.loader.exec_module(module)
        except Exception as e:
            logger.error(f"Error loading factor {factor_name}: {e}")
            # Try alternative loading method for factors with relative imports
            try:
                # Change to the factor directory and execute
                original_dir = os.getcwd()
                os.chdir(os.path.dirname(factor_path))
                
                # Read and execute the file content
                with open(factor_path, 'r') as f:
                    code = f.read()
                
                # Replace relative imports with absolute imports
                code = code.replace('from .base import', 'from factors.base import')
                code = code.replace('from . import', 'from factors import')
                
                # Execute the modified code
                exec(code, module.__dict__)
                
                os.chdir(original_dir)
            except Exception as e2:
                logger.error(f"Alternative loading also failed: {e2}")
                return None
        
        # Find the factor class (look for class inheriting from FactorBase)
        factor_class = None
        for name, obj in inspect.getmembers(module):
            if inspect.isclass(obj) and name != 'FactorBase':
                # Check if it has calculate_alpha method
                if hasattr(obj, 'calculate_alpha'):
                    factor_class = obj
                    break
        
        if not factor_class:
            logger.error(f"No valid factor class found in {factor_name}")
            return None
        
        return factor_class
    
    def run_factor(self, 
                   factor_name: str,
                   data: pd.DataFrame,
                   **factor_params) -> pd.DataFrame:
        """
        Run a single factor to generate signals
        
        Args:
            factor_name: Name of the factor
            data: Market data (MultiIndex DataFrame)
            **factor_params: Additional parameters for the factor
            
        Returns:
            DataFrame with factor weights/signals
        """
        logger.info(f"Running factor: {factor_name}")
        
        # Load factor class
        factor_class = self.load_factor_class(factor_name)
        if not factor_class:
            return pd.DataFrame()
        
        # Instantiate factor
        try:
            factor = factor_class(**factor_params)
        except Exception as e:
            logger.error(f"Error instantiating factor {factor_name}: {e}")
            # Try without parameters
            try:
                factor = factor_class()
            except Exception as e2:
                logger.error(f"Error instantiating factor without params: {e2}")
                return pd.DataFrame()
        
        # Run factor compute
        try:
            weights = factor.compute(data)
            logger.info(f"Generated weights for {factor_name}: shape {weights.shape}")
            return weights
        except Exception as e:
            logger.error(f"Error computing factor {factor_name}: {e}")
            return pd.DataFrame()
    
    def generate_portfolio_signals(self,
                                 hrp_weights: Dict[str, float],
                                 factor_list: List[str],
                                 data: pd.DataFrame,
                                 **factor_params) -> pd.DataFrame:
        """
        Generate combined portfolio signals from multiple factors
        
        Args:
            hrp_weights: HRP weights for each factor
            factor_list: List of factor names
            data: Market data for all symbols
            **factor_params: Parameters to pass to factors
            
        Returns:
            DataFrame with combined portfolio signals
        """
        logger.info(f"Generating portfolio signals for {len(factor_list)} factors")
        logger.info(f"Data shape: {data.shape}")
        logger.info(f"Date range: {data.index[0]} to {data.index[-1]}")
        
        # Initialize combined signals
        all_timestamps = data.index
        all_symbols = [col[1] for col in data.columns if col[0] == 'close']
        
        combined_signals = pd.DataFrame(
            index=all_timestamps,
            columns=all_symbols,
            dtype=float
        ).fillna(0.0)
        
        successful_factors = 0
        
        # Run each factor and combine
        for factor_name in factor_list:
            if factor_name not in hrp_weights:
                logger.warning(f"No HRP weight for {factor_name}, skipping")
                continue
            
            # Run factor
            factor_weights = self.run_factor(factor_name, data, **factor_params)
            
            if factor_weights.empty:
                logger.warning(f"Empty weights for {factor_name}, skipping")
                continue
            
            # Apply HRP weight and add to combined signals
            hrp_weight = hrp_weights[factor_name]
            
            # Align indices and columns
            for symbol in factor_weights.columns:
                if symbol in combined_signals.columns:
                    try:
                        # Add weighted signal
                        combined_signals.loc[factor_weights.index, symbol] += \
                            factor_weights[symbol] * hrp_weight
                        
                    except Exception as e:
                        logger.warning(f"Error combining {factor_name} for {symbol}: {e}")
            
            successful_factors += 1
            logger.info(f"Added {factor_name} with HRP weight {hrp_weight:.4f}")
        
        logger.info(f"Successfully combined {successful_factors}/{len(factor_list)} factors")
        
        # Log statistics
        non_zero = (combined_signals != 0).sum().sum()
        total_positions = combined_signals.shape[0] * combined_signals.shape[1]
        logger.info(f"Combined signals statistics:")
        logger.info(f"  Non-zero positions: {non_zero}/{total_positions} ({non_zero/total_positions*100:.2f}%)")
        logger.info(f"  Mean absolute weight: {combined_signals.abs().mean().mean():.6f}")
        logger.info(f"  Max absolute weight: {combined_signals.abs().max().max():.6f}")
        
        return combined_signals
    
    def load_market_data(self,
                        start_date: str,
                        end_date: str,
                        symbols: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Load market data for the specified period
        
        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            symbols: List of symbols (if None, load all)
            
        Returns:
            MultiIndex DataFrame with market data
        """
        logger.info(f"Loading market data from {start_date} to {end_date}")
        
        # Try to use CachedDataLoader for performance
        try:
            sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
            from utils.cached_data_loader import CachedDataLoader
            data_path = "/home/gagler/projects/Crypto_DataStore/data/futures_um/interval=1h"
            loader = CachedDataLoader(data_path)
            logger.info("Using CachedDataLoader")
        except ImportError as e:
            logger.warning(f"Could not import CachedDataLoader: {e}")
            # Fall back to load_all_data
            try:
                from utils.data_loader import load_all_data
                logger.info("Using load_all_data function as fallback")
                # Load data directly
                data = load_all_data(
                    symbols=symbols,
                    start_date=start_date,
                    end_date=end_date
                )
                return data
            except ImportError as e2:
                logger.error(f"Could not import any data loader: {e2}")
                return pd.DataFrame()
        
        # Load data
        data = loader.load_all_data(
            symbols=symbols,
            start_date=start_date,
            end_date=end_date
        )
        
        logger.info(f"Loaded data shape: {data.shape}")
        return data


# Example usage
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test with a simple portfolio
    generator = PortfolioSignalGenerator()
    
    # Example HRP weights
    test_weights = {
        'funding_carry': 0.5,
        'mean_reversion_only': 0.3,
        'momentum_only': 0.2
    }
    
    # Load market data
    data = generator.load_market_data('2023-01-01', '2023-01-31')
    
    if not data.empty:
        # Generate portfolio signals
        signals = generator.generate_portfolio_signals(
            hrp_weights=test_weights,
            factor_list=list(test_weights.keys()),
            data=data
        )
        
        print(f"\nGenerated portfolio signals shape: {signals.shape}")
        print(f"Sample signals:\n{signals.iloc[:5, :3]}")
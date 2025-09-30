"""
Portfolio Signal Generator with Parallel Processing

Optimized version that processes factors in parallel for faster execution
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
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

# Add paths for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

logger = logging.getLogger(__name__)


def run_single_factor_worker(factor_path: str, 
                            factor_name: str,
                            data: pd.DataFrame,
                            factor_params: dict) -> Tuple[str, pd.DataFrame]:
    """
    Worker function to run a single factor (for parallel processing)
    This must be a top-level function for pickling
    
    Args:
        factor_path: Path to factor file
        factor_name: Name of the factor
        data: Market data
        factor_params: Parameters for the factor
        
    Returns:
        Tuple of (factor_name, weights DataFrame)
    """
    import sys
    import os
    import importlib.util
    import inspect
    import logging
    import pandas as pd
    
    # Configure logging for worker
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(f"worker_{factor_name}")
    
    try:
        # Load the module
        spec = importlib.util.spec_from_file_location(factor_name, factor_path)
        module = importlib.util.module_from_spec(spec)
        
        # Add to sys.modules
        sys.modules[factor_name] = module
        
        # Fix relative imports
        if 'factors' in factor_path:
            import factors
            sys.modules['factors'] = factors
        
        # Load the module
        try:
            spec.loader.exec_module(module)
        except Exception as e:
            # Try alternative loading for relative imports
            original_dir = os.getcwd()
            os.chdir(os.path.dirname(factor_path))
            
            with open(factor_path, 'r') as f:
                code = f.read()
            
            # Replace relative imports
            code = code.replace('from .base import', 'from factors.base import')
            code = code.replace('from . import', 'from factors import')
            
            exec(code, module.__dict__)
            os.chdir(original_dir)
        
        # Find the factor class
        factor_class = None
        for name, obj in inspect.getmembers(module):
            if inspect.isclass(obj) and name != 'FactorBase':
                if hasattr(obj, 'calculate_alpha'):
                    factor_class = obj
                    break
        
        if not factor_class:
            raise Exception("No valid factor class found")
        
        # Instantiate and run factor
        try:
            factor = factor_class(**factor_params)
        except:
            factor = factor_class()
        
        # Run compute
        weights = factor.compute(data)
        
        logger.info(f"Factor {factor_name} completed: shape {weights.shape}")
        return (factor_name, weights)
        
    except Exception as e:
        logger.error(f"Error in factor {factor_name}: {str(e)}")
        return (factor_name, pd.DataFrame())


class PortfolioSignalGeneratorParallel:
    """Generates portfolio signals by dynamically running factor strategies in parallel"""
    
    def __init__(self):
        """Initialize the signal generator"""
        self.base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.factors_dir = os.path.join(self.base_dir, 'factors')
        self.ai_factors_dir = os.path.join(self.base_dir, 'ai_research', 'generated_factors')
        self.weights_dir = os.path.join(self.ai_factors_dir, 'factor_weights')
        
    def find_factor_path(self, factor_name: str) -> Optional[str]:
        """
        Find the path to a factor file
        
        Args:
            factor_name: Name of the factor
            
        Returns:
            Path to factor file or None
        """
        possible_paths = [
            os.path.join(self.ai_factors_dir, 'all', f"{factor_name}.py"),
            os.path.join(self.ai_factors_dir, 'profitable', f"{factor_name}.py"),
            os.path.join(self.ai_factors_dir, f"{factor_name}.py"),
            os.path.join(self.factors_dir, f"{factor_name}.py"),
            os.path.join(self.factors_dir, f"{factor_name}_factor.py"),
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                return path
        
        return None
    
    def generate_portfolio_signals(self,
                                 hrp_weights: Dict[str, float],
                                 factor_list: List[str],
                                 data: pd.DataFrame,
                                 n_workers: int = 32,
                                 **factor_params) -> pd.DataFrame:
        """
        Generate combined portfolio signals from multiple factors using parallel processing
        
        Args:
            hrp_weights: HRP weights for each factor
            factor_list: List of factor names
            data: Market data for all symbols
            n_workers: Number of parallel workers (default 32)
            **factor_params: Parameters to pass to factors
            
        Returns:
            DataFrame with combined portfolio signals
        """
        logger.info(f"Generating portfolio signals for {len(factor_list)} factors")
        logger.info(f"Using {n_workers} parallel workers")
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
        
        # Prepare tasks for parallel execution
        tasks = []
        for factor_name in factor_list:
            if factor_name not in hrp_weights or hrp_weights[factor_name] == 0:
                logger.warning(f"Zero or missing weight for {factor_name}, skipping")
                continue
            
            factor_path = self.find_factor_path(factor_name)
            if not factor_path:
                logger.error(f"Factor file not found for {factor_name}")
                continue
            
            tasks.append((factor_path, factor_name, hrp_weights[factor_name]))
        
        logger.info(f"Submitting {len(tasks)} factors for parallel processing...")
        
        # Use multiprocessing to avoid GIL issues
        n_workers = min(n_workers, len(tasks), multiprocessing.cpu_count())
        logger.info(f"Using {n_workers} workers for {len(tasks)} tasks")
        
        # Run factors in parallel
        successful_factors = 0
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            # Submit all tasks
            future_to_factor = {}
            for factor_path, factor_name, factor_weight in tasks:
                future = executor.submit(
                    run_single_factor_worker,
                    factor_path,
                    factor_name,
                    data,
                    factor_params
                )
                future_to_factor[future] = (factor_name, factor_weight)
            
            # Process completed tasks
            completed = 0
            for future in as_completed(future_to_factor):
                completed += 1
                factor_name, factor_weight = future_to_factor[future]
                
                if completed % 10 == 0:
                    logger.info(f"Progress: {completed}/{len(tasks)} factors completed")
                
                try:
                    result_name, factor_signals = future.result(timeout=60)
                    
                    if factor_signals is None or factor_signals.empty:
                        logger.warning(f"Empty weights for {factor_name}, skipping")
                        continue
                    
                    # Add weighted signals to combined
                    for symbol in factor_signals.columns:
                        if symbol in combined_signals.columns:
                            try:
                                combined_signals.loc[factor_signals.index, symbol] += \
                                    factor_signals[symbol] * factor_weight
                            except Exception as e:
                                logger.warning(f"Error combining {factor_name} for {symbol}: {e}")
                    
                    successful_factors += 1
                    logger.debug(f"Added {factor_name} with HRP weight {factor_weight:.4f}")
                    
                except Exception as e:
                    logger.error(f"Error processing {factor_name}: {e}")
                    continue
        
        logger.info(f"Successfully combined {successful_factors}/{len(tasks)} factors")
        
        # Log statistics
        non_zero = (combined_signals != 0).sum().sum()
        total_positions = combined_signals.shape[0] * combined_signals.shape[1]
        logger.info(f"Combined signals statistics:")
        logger.info(f"  Non-zero positions: {non_zero}/{total_positions} ({non_zero/total_positions*100:.2f}%)")
        logger.info(f"  Mean absolute weight: {combined_signals.abs().mean().mean():.6f}")
        logger.info(f"  Max absolute weight: {combined_signals.abs().max().max():.6f}")
        
        return combined_signals
    
    def generate_portfolio_signals_from_weights(self,
                                               hrp_weights: Dict[str, float],
                                               start_date: Optional[str] = None,
                                               end_date: Optional[str] = None) -> pd.DataFrame:
        """
        Generate combined portfolio signals from pre-computed factor weights
        
        Args:
            hrp_weights: HRP weights for each factor
            start_date: Optional start date to filter weights
            end_date: Optional end date to filter weights
            
        Returns:
            DataFrame with combined portfolio signals
        """
        from .weight_loader import WeightLoader
        
        logger.info(f"Loading pre-computed weights for {len(hrp_weights)} factors")
        logger.info(f"Date range: {start_date} to {end_date}")
        
        # Initialize weight loader
        loader = WeightLoader(self.weights_dir)
        
        # Get factor list from HRP weights
        factor_list = [f for f in hrp_weights.keys() if hrp_weights[f] > 0]
        logger.info(f"Loading weights for {len(factor_list)} non-zero factors")
        
        # Load factor weights
        factor_weights = loader.load_multiple_factor_weights(
            factor_list,
            start_date,
            end_date
        )
        
        if not factor_weights:
            logger.error("No factor weights could be loaded")
            return pd.DataFrame()
        
        # Combine with HRP weights
        combined_signals = loader.combine_factor_weights(factor_weights, hrp_weights)
        
        # Log statistics
        non_zero = (combined_signals != 0).sum().sum()
        total_positions = combined_signals.shape[0] * combined_signals.shape[1]
        logger.info(f"Combined signals statistics:")
        logger.info(f"  Shape: {combined_signals.shape}")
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
            # Don't pass data_path to CachedDataLoader - it uses default path
            loader = CachedDataLoader()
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
    generator = PortfolioSignalGeneratorParallel()
    
    # Example HRP weights
    test_weights = {
        'funding_carry': 0.5,
        'mean_reversion_only': 0.5
    }
    
    # Load market data
    data = generator.load_market_data(
        start_date='2023-01-01',
        end_date='2023-01-31'
    )
    
    if not data.empty:
        # Generate portfolio signals with parallel processing
        signals = generator.generate_portfolio_signals(
            hrp_weights=test_weights,
            factor_list=list(test_weights.keys()),
            data=data,
            n_workers=2  # Use 2 workers for this test
        )
        
        print(f"Generated portfolio signals: {signals.shape}")
        print(f"Non-zero positions: {(signals != 0).sum().sum()}")
    else:
        print("Failed to load market data")
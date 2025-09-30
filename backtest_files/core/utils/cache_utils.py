"""
Advanced caching utilities for performance optimization
Provides LRU caching, memoization, and cache management
"""

from functools import lru_cache, wraps
import hashlib
import pickle
import os
import json
import time
from typing import Any, Callable, Optional, Dict
import logging
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


class CacheStats:
    """Track cache performance statistics"""

    def __init__(self):
        self.hits = 0
        self.misses = 0
        self.total_time_saved = 0.0
        self.cache_times = []
        self.compute_times = []

    def record_hit(self, time_saved: float = 0.0):
        """Record a cache hit"""
        self.hits += 1
        self.total_time_saved += time_saved

    def record_miss(self, compute_time: float = 0.0):
        """Record a cache miss"""
        self.misses += 1
        self.compute_times.append(compute_time)

    def hit_rate(self) -> float:
        """Calculate cache hit rate"""
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0

    def avg_time_saved(self) -> float:
        """Calculate average time saved per hit"""
        return self.total_time_saved / self.hits if self.hits > 0 else 0.0

    def summary(self) -> Dict[str, Any]:
        """Get cache statistics summary"""
        return {
            'hits': self.hits,
            'misses': self.misses,
            'hit_rate': f"{self.hit_rate():.2%}",
            'total_time_saved': f"{self.total_time_saved:.2f}s",
            'avg_time_saved': f"{self.avg_time_saved():.4f}s"
        }


# Global cache statistics
_cache_stats = {}


def get_cache_stats(func_name: Optional[str] = None) -> Dict[str, Any]:
    """
    Get cache statistics for a function or all functions

    Args:
        func_name: Specific function name or None for all

    Returns:
        Cache statistics dictionary
    """
    if func_name:
        return _cache_stats.get(func_name, CacheStats()).summary()

    return {name: stats.summary() for name, stats in _cache_stats.items()}


def timed_lru_cache(maxsize: int = 128, typed: bool = False, ttl: Optional[float] = None):
    """
    LRU cache decorator with timing and optional TTL

    Args:
        maxsize: Maximum cache size
        typed: Whether to cache separately for different types
        ttl: Time-to-live in seconds (None for no expiration)

    Returns:
        Decorated function with caching
    """
    def decorator(func):
        # Create cache stats for this function
        func_name = f"{func.__module__}.{func.__name__}"
        _cache_stats[func_name] = CacheStats()
        stats = _cache_stats[func_name]

        # Store cached results with timestamps if TTL is used
        if ttl:
            cache_times = {}

            @wraps(func)
            def wrapper(*args, **kwargs):
                # Create cache key
                cache_key = (args, tuple(sorted(kwargs.items())))
                cache_key_str = str(cache_key)

                # Check if cached result exists and is not expired
                current_time = time.time()
                if cache_key_str in cache_times:
                    cached_time, cached_result = cache_times[cache_key_str]
                    if current_time - cached_time < ttl:
                        stats.record_hit(time_saved=0.01)  # Estimate
                        return cached_result

                # Cache miss or expired
                start_time = time.time()
                result = func(*args, **kwargs)
                compute_time = time.time() - start_time

                # Store with timestamp
                cache_times[cache_key_str] = (current_time, result)
                stats.record_miss(compute_time)

                # Clean old entries if cache gets too large
                if len(cache_times) > maxsize:
                    oldest_key = min(cache_times.keys(),
                                   key=lambda k: cache_times[k][0])
                    del cache_times[oldest_key]

                return result

            # Add cache control methods
            wrapper.cache_clear = lambda: cache_times.clear()
            wrapper.cache_info = lambda: {'size': len(cache_times), 'maxsize': maxsize, 'ttl': ttl}

        else:
            # Standard LRU cache without TTL
            cached_func = lru_cache(maxsize=maxsize, typed=typed)(func)

            @wraps(func)
            def wrapper(*args, **kwargs):
                start_time = time.time()

                # Get cache info before call
                info_before = cached_func.cache_info()

                # Call cached function
                result = cached_func(*args, **kwargs)

                # Check if it was a hit or miss
                info_after = cached_func.cache_info()
                compute_time = time.time() - start_time

                if info_after.hits > info_before.hits:
                    stats.record_hit(time_saved=compute_time)
                else:
                    stats.record_miss(compute_time)

                return result

            # Expose cache control methods
            wrapper.cache_clear = cached_func.cache_clear
            wrapper.cache_info = cached_func.cache_info

        wrapper.cache_stats = lambda: stats.summary()
        return wrapper

    return decorator


def memoize_to_disk(cache_dir: str = '.cache', ttl: Optional[float] = None):
    """
    Disk-based memoization for expensive computations

    Args:
        cache_dir: Directory to store cache files
        ttl: Time-to-live in seconds

    Returns:
        Decorated function with disk caching
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            # Create cache directory if needed
            os.makedirs(cache_dir, exist_ok=True)

            # Generate cache key
            key_data = {
                'func': func.__name__,
                'args': str(args),
                'kwargs': str(sorted(kwargs.items()))
            }
            cache_key = hashlib.md5(
                json.dumps(key_data, sort_keys=True).encode()
            ).hexdigest()

            cache_path = os.path.join(cache_dir, f"{cache_key}.pkl")

            # Check if cached result exists
            if os.path.exists(cache_path):
                # Check TTL if specified
                if ttl:
                    file_age = time.time() - os.path.getmtime(cache_path)
                    if file_age > ttl:
                        os.remove(cache_path)
                    else:
                        with open(cache_path, 'rb') as f:
                            logger.debug(f"Loading cached result for {func.__name__}")
                            return pickle.load(f)
                else:
                    with open(cache_path, 'rb') as f:
                        logger.debug(f"Loading cached result for {func.__name__}")
                        return pickle.load(f)

            # Compute and cache result
            logger.debug(f"Computing result for {func.__name__}")
            result = func(*args, **kwargs)

            with open(cache_path, 'wb') as f:
                pickle.dump(result, f)

            return result

        wrapper.clear_cache = lambda: [
            os.remove(os.path.join(cache_dir, f))
            for f in os.listdir(cache_dir)
            if f.endswith('.pkl')
        ]

        return wrapper

    return decorator


# Specialized caching decorators for common use cases

@timed_lru_cache(maxsize=128)
def calculate_factor_lookback(factor_class_name: str,
                             volume_lookback: int = 168,
                             smoothing_window: int = 4) -> int:
    """
    Calculate lookback period for a factor (cached)

    Args:
        factor_class_name: Name of the factor class
        volume_lookback: Volume lookback period
        smoothing_window: Smoothing window size

    Returns:
        Maximum lookback period needed
    """
    lookbacks = [volume_lookback, smoothing_window * 2, 720, 168]  # Default lookbacks
    max_lookback = max(lookbacks)
    safety_margin = 72
    total_lookback = max_lookback + safety_margin

    logger.info(f"Factor {factor_class_name} lookback: {total_lookback}h (cached)")
    return total_lookback


@timed_lru_cache(maxsize=256)
def find_factor_path(factor_name: str, base_dirs: tuple = None) -> Optional[str]:
    """
    Find path to a factor file (cached)

    Args:
        factor_name: Name of the factor
        base_dirs: Tuple of directories to search

    Returns:
        Path to factor file or None
    """
    if base_dirs is None:
        base_dirs = ('factors', 'ai_research/generated_factors', 'strategies')

    for base_dir in base_dirs:
        possible_paths = [
            os.path.join(base_dir, f"{factor_name}.py"),
            os.path.join(base_dir, f"{factor_name}_factor.py"),
            os.path.join(base_dir, 'all', f"{factor_name}.py"),
            os.path.join(base_dir, 'profitable', f"{factor_name}.py"),
        ]

        for path in possible_paths:
            if os.path.exists(path):
                logger.debug(f"Found factor {factor_name} at {path} (cached)")
                return path

    return None


@timed_lru_cache(maxsize=512)
def parse_parquet_metadata(file_path: str) -> Dict[str, Any]:
    """
    Parse and cache parquet file metadata

    Args:
        file_path: Path to parquet file

    Returns:
        Metadata dictionary
    """
    import pyarrow.parquet as pq

    # Get file stats
    file_stats = os.stat(file_path)

    # Read metadata
    parquet_file = pq.ParquetFile(file_path)
    metadata = parquet_file.metadata

    return {
        'num_rows': metadata.num_rows,
        'num_columns': metadata.num_columns,
        'created_by': metadata.created_by,
        'file_size': file_stats.st_size,
        'modified_time': file_stats.st_mtime,
        'columns': [metadata.row_group(0).column(i).name
                   for i in range(metadata.num_columns)]
    }


@timed_lru_cache(maxsize=64)
def get_symbol_universe(data_path: str,
                       min_volume: float = 1e6) -> tuple:
    """
    Get cached symbol universe based on criteria

    Args:
        data_path: Path to data directory
        min_volume: Minimum volume threshold

    Returns:
        Tuple of valid symbols (for hashability)
    """
    # This would normally load and filter symbols
    # Simplified for example
    logger.info(f"Loading symbol universe from {data_path} (cached)")

    # In real implementation, load from data
    symbols = ['BTCUSDT', 'ETHUSDT', 'BNBUSDT']  # Example
    return tuple(sorted(symbols))


def dataframe_cache(maxsize: int = 32):
    """
    Special cache decorator for functions returning DataFrames
    Handles DataFrame comparison properly

    Args:
        maxsize: Maximum cache size

    Returns:
        Decorated function
    """
    def decorator(func):
        cache = {}
        cache_order = []

        @wraps(func)
        def wrapper(*args, **kwargs):
            # Create cache key (handle DataFrame args specially)
            key_parts = []
            for arg in args:
                if isinstance(arg, pd.DataFrame):
                    # Use shape and column hash for DataFrames
                    key_parts.append(f"df_{arg.shape}_{hash(tuple(arg.columns))}")
                elif isinstance(arg, np.ndarray):
                    key_parts.append(f"arr_{arg.shape}_{arg.dtype}")
                else:
                    key_parts.append(str(arg))

            for k, v in sorted(kwargs.items()):
                key_parts.append(f"{k}={v}")

            cache_key = "|".join(key_parts)

            # Check cache
            if cache_key in cache:
                logger.debug(f"DataFrame cache hit for {func.__name__}")
                # Move to end (LRU)
                cache_order.remove(cache_key)
                cache_order.append(cache_key)
                return cache[cache_key].copy()  # Return copy to prevent mutations

            # Cache miss - compute result
            logger.debug(f"DataFrame cache miss for {func.__name__}")
            result = func(*args, **kwargs)

            # Add to cache
            cache[cache_key] = result.copy() if isinstance(result, pd.DataFrame) else result
            cache_order.append(cache_key)

            # Enforce size limit
            while len(cache) > maxsize:
                oldest_key = cache_order.pop(0)
                del cache[oldest_key]

            return result

        wrapper.cache_clear = lambda: (cache.clear(), cache_order.clear())
        wrapper.cache_size = lambda: len(cache)

        return wrapper

    return decorator


# Clear all caches utility
def clear_all_caches():
    """Clear all function caches and statistics"""
    logger.info("Clearing all caches")

    # Clear cache stats
    _cache_stats.clear()

    # Clear disk caches if they exist
    cache_dirs = ['.cache', 'cache', '/tmp/cache']
    for cache_dir in cache_dirs:
        if os.path.exists(cache_dir):
            import shutil
            shutil.rmtree(cache_dir)
            logger.info(f"Cleared disk cache: {cache_dir}")


# Preload commonly used caches
def preload_caches():
    """Preload commonly accessed data into caches"""
    logger.info("Preloading common caches")

    # Preload factor paths
    common_factors = ['momentum', 'mean_reversion', 'volume_flow', 'funding_rate']
    for factor in common_factors:
        find_factor_path(factor)

    # Preload lookback calculations
    for lookback in [24, 72, 168, 720]:
        calculate_factor_lookback("generic", volume_lookback=lookback)

    logger.info("Cache preloading complete")
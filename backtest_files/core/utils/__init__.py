"""
Core utilities for crypto futures trading system
"""

from .data_labels import *
from .normalization import *

__all__ = [
    # Data labels
    'DataLabels',
    'TEN_MILLION',
    'HUNDRED_MILLION',
    'BILLION',
    # Normalization functions
    'zscore_weight',
    'demeaned_rank_weight',
    'winsorize_zscore_weight',
    'smooth_ewm',
    'rank_weight',
]
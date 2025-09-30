from .engine import BacktestEngine
from .parallel_engine import run_simple_parallel_backtest

# Backward compatibility alias
NewSimpleBacktestEngine = BacktestEngine

__all__ = ['BacktestEngine', 'NewSimpleBacktestEngine', 'run_simple_parallel_backtest']
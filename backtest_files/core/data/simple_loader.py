"""
Simple data loader for the project's data structure
"""
import pandas as pd
import numpy as np
import os
from pathlib import Path
from typing import List, Optional, Dict, Tuple, Union
import logging

logger = logging.getLogger(__name__)


class SimpleDataLoader:
    """Simple data loader for crypto_cross_asset project data structure"""

    def __init__(self, data_path: str = 'data/processed'):
        """
        Initialize the data loader

        Args:
            data_path: Path to the processed data directory
        """
        self.data_path = Path(data_path)
        self.klines_path = self.data_path / 'klines'
        self.funding_path = self.data_path / 'fundingRate'
        self.premium_path = self.data_path / 'premiumIndexKlines'

    def load_price_data(self,
                       interval: str = '1h',
                       start_date: Optional[str] = None,
                       end_date: Optional[str] = None,
                       symbols: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Load price data for specified symbols and date range

        Returns:
            DataFrame with close prices (index: timestamp, columns: symbols)
        """
        return self.load_ohlcv_data(interval, start_date, end_date, symbols)['close']

    def load_ohlcv_data(self,
                       interval: str = '1h',
                       start_date: Optional[str] = None,
                       end_date: Optional[str] = None,
                       symbols: Optional[List[str]] = None) -> Dict[str, pd.DataFrame]:
        """
        Load OHLCV data for specified symbols and date range

        Returns:
            Dict with keys: 'open', 'high', 'low', 'close', 'volume'
            Each value is a DataFrame (index: timestamp, columns: symbols)
        """
        # If no symbols specified, get all available
        if symbols is None:
            symbols = self.get_available_symbols()

        # Convert date strings to datetime
        start_dt = pd.to_datetime(start_date) if start_date else None
        end_dt = pd.to_datetime(end_date) if end_date else None

        # Storage for each data type
        all_data = {
            'open': {},
            'high': {},
            'low': {},
            'close': {},
            'volume': {}
        }

        for symbol in symbols:
            symbol_path = self.klines_path / symbol

            if not symbol_path.exists():
                logger.warning(f"No data found for {symbol}")
                continue

            # Get all parquet files for this symbol
            files = sorted(symbol_path.glob(f'{symbol}-{interval}-*.parquet'))

            if not files:
                logger.warning(f"No files found for {symbol}")
                continue

            # Filter files by date range
            filtered_files = []
            for file in files:
                # Extract year-month from filename (e.g., BTCUSDT-1h-2024-01.parquet)
                parts = file.stem.split('-')
                if len(parts) >= 4:
                    year = int(parts[2])
                    month = int(parts[3])
                    file_date = pd.Timestamp(year=year, month=month, day=1)

                    # Check if file is in date range
                    if start_dt and file_date < start_dt.replace(day=1):
                        continue
                    if end_dt and file_date > end_dt + pd.DateOffset(months=1):
                        continue

                    filtered_files.append(file)

            # Load and concatenate files
            if filtered_files:
                dfs = []
                for file in filtered_files:
                    df = pd.read_parquet(file)
                    dfs.append(df)

                # Concatenate all dataframes
                symbol_df = pd.concat(dfs, ignore_index=True)

                # Set timestamp index
                if 'open_time' in symbol_df.columns:
                    symbol_df.set_index('open_time', inplace=True)
                elif symbol_df.index.name != 'open_time':
                    logger.warning(f"No open_time column for {symbol}")

                # Filter by exact date range
                if start_dt:
                    symbol_df = symbol_df[symbol_df.index >= start_dt]
                if end_dt:
                    symbol_df = symbol_df[symbol_df.index <= end_dt]

                # Store each column
                for col in ['open', 'high', 'low', 'close', 'volume']:
                    if col in symbol_df.columns:
                        all_data[col][symbol] = symbol_df[col]

        # Convert to DataFrames
        result = {}
        for col in all_data:
            if all_data[col]:
                result[col] = pd.DataFrame(all_data[col])
                result[col].index = pd.to_datetime(result[col].index)
                result[col] = result[col].sort_index()
            else:
                result[col] = pd.DataFrame()

        return result

    def load_all_data(self,
                     interval: str = '1h',
                     start_date: Optional[str] = None,
                     end_date: Optional[str] = None,
                     symbols: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Load all OHLCV data as a MultiIndex DataFrame

        Returns:
            DataFrame with MultiIndex columns (data_type, symbol)
        """
        ohlcv = self.load_ohlcv_data(interval, start_date, end_date, symbols)

        # Combine into MultiIndex DataFrame
        dfs = []
        for col_name, df in ohlcv.items():
            if not df.empty:
                # Add level for data type
                df.columns = pd.MultiIndex.from_product([[col_name], df.columns])
                dfs.append(df)

        if dfs:
            return pd.concat(dfs, axis=1)
        else:
            return pd.DataFrame()

    def load_funding_rates(self,
                          start_date: Optional[str] = None,
                          end_date: Optional[str] = None,
                          symbols: Optional[List[str]] = None,
                          return_intervals: bool = False) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame]]:
        """
        Load funding rate data

        Args:
            return_intervals: If True, also return funding intervals

        Returns:
            DataFrame of funding rates or tuple of (rates, intervals)
        """
        if symbols is None:
            symbols = self.get_available_symbols()

        # Convert date strings to datetime
        start_dt = pd.to_datetime(start_date) if start_date else None
        end_dt = pd.to_datetime(end_date) if end_date else None

        funding_data = {}
        interval_data = {}

        for symbol in symbols:
            symbol_path = self.funding_path / symbol

            if not symbol_path.exists():
                logger.debug(f"No funding data for {symbol}")
                continue

            # Get all funding files
            files = sorted(symbol_path.glob(f'{symbol}-fundingRate-*.parquet'))

            if not files:
                continue

            # Filter files by date range
            filtered_files = []
            for file in files:
                # Extract year-month from filename
                parts = file.stem.split('-')
                if len(parts) >= 4:
                    year = int(parts[2])
                    month = int(parts[3])
                    file_date = pd.Timestamp(year=year, month=month, day=1)

                    if start_dt and file_date < start_dt.replace(day=1):
                        continue
                    if end_dt and file_date > end_dt + pd.DateOffset(months=1):
                        continue

                    filtered_files.append(file)

            # Load and concatenate
            if filtered_files:
                dfs = []
                for file in filtered_files:
                    df = pd.read_parquet(file)
                    dfs.append(df)

                symbol_df = pd.concat(dfs, ignore_index=True)

                # Set timestamp index
                if 'calc_time' in symbol_df.columns:
                    symbol_df.set_index('calc_time', inplace=True)

                # Filter by exact date range
                if start_dt:
                    symbol_df = symbol_df[symbol_df.index >= start_dt]
                if end_dt:
                    symbol_df = symbol_df[symbol_df.index <= end_dt]

                # Store funding rate
                if 'funding_rate' in symbol_df.columns:
                    funding_data[symbol] = symbol_df['funding_rate']

                # Store funding interval
                if return_intervals and 'funding_interval_hours' in symbol_df.columns:
                    interval_data[symbol] = symbol_df['funding_interval_hours']

        # Convert to DataFrames
        funding_df = pd.DataFrame(funding_data) if funding_data else pd.DataFrame()

        if return_intervals:
            interval_df = pd.DataFrame(interval_data) if interval_data else pd.DataFrame()
            return funding_df, interval_df
        else:
            return funding_df

    def get_available_symbols(self) -> List[str]:
        """Get list of available symbols from klines directory"""
        symbols = []
        if self.klines_path.exists():
            for symbol_dir in self.klines_path.iterdir():
                if symbol_dir.is_dir():
                    symbols.append(symbol_dir.name)
        return sorted(symbols)


# Alias for backward compatibility
DataLoader = SimpleDataLoader
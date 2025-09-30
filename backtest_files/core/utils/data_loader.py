"""
Data Loading Utilities with Schema Standardization
Ensures consistent column names across different data versions
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Union, List, Optional, Dict, Tuple
import logging
import yaml
from .data_labels import DataLabels

logger = logging.getLogger(__name__)


class DataLoader:
    """Standardized data loader with automatic column name correction"""

    def __init__(self, data_path: str = "data/processed"):
        """
        Initialize data loader

        Args:
            data_path: Root path for processed data
        """
        self.data_path = Path(data_path)
        self.schema = self._load_schema()

    def _load_schema(self) -> Dict:
        """Load data manifest schema if available"""
        manifest_path = Path("data_manifest.yaml")
        if manifest_path.exists():
            with open(manifest_path, 'r') as f:
                return yaml.safe_load(f)
        return {}

    def load_klines(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        interval: str = "1h"
    ) -> pd.DataFrame:
        """
        Load klines (OHLCV) data

        Args:
            symbol: Trading symbol (e.g., 'BTCUSDT')
            start_date: Start date in format 'YYYY-MM'
            end_date: End date in format 'YYYY-MM'
            interval: Time interval (default '1h')

        Returns:
            DataFrame with OHLCV data
        """
        klines_path = self.data_path / "klines" / symbol

        if not klines_path.exists():
            # Return empty DataFrame for missing symbols
            return pd.DataFrame()

        # Get files to load
        files = sorted(klines_path.glob(f'*-{interval}-*.parquet'))
        if not files:
            # Return empty DataFrame for symbols with no files
            return pd.DataFrame()

        # Filter by date range if specified
        if start_date or end_date:
            files = self._filter_files_by_date(files, start_date, end_date)

        # Load and concatenate data
        dfs = []
        for file in files:
            try:
                df = pd.read_parquet(file)
                df = self._standardize_klines_columns(df)
                dfs.append(df)
            except Exception as e:
                logger.error(f"Error loading {file}: {e}")
                continue

        if not dfs:
            # Return empty DataFrame for symbols with no data
            return pd.DataFrame()

        # Concatenate all dataframes
        result = pd.concat(dfs, ignore_index=True)

        # Ensure datetime columns
        if DataLabels.OPEN_TIME in result.columns:
            result[DataLabels.OPEN_TIME] = pd.to_datetime(result[DataLabels.OPEN_TIME])
        if DataLabels.CLOSE_TIME in result.columns:
            result[DataLabels.CLOSE_TIME] = pd.to_datetime(result[DataLabels.CLOSE_TIME])

        # Sort by time
        if DataLabels.OPEN_TIME in result.columns:
            result = result.sort_values(DataLabels.OPEN_TIME)

        logger.info(f"Loaded {len(result)} rows for {symbol}")
        return result

    def load_funding_rate(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Load funding rate data

        Args:
            symbol: Trading symbol
            start_date: Start date in format 'YYYY-MM'
            end_date: End date in format 'YYYY-MM'

        Returns:
            DataFrame with funding rate data
        """
        funding_path = self.data_path / "fundingRate" / symbol

        if not funding_path.exists():
            logger.warning(f"Funding rate path not found: {funding_path}")
            return pd.DataFrame()

        files = sorted(funding_path.glob('*.parquet'))
        if start_date or end_date:
            files = self._filter_files_by_date(files, start_date, end_date)

        dfs = []
        for file in files:
            try:
                df = pd.read_parquet(file)
                if DataLabels.CALC_TIME in df.columns:
                    # Convert calc_time from milliseconds timestamp to datetime
                    df[DataLabels.CALC_TIME] = pd.to_datetime(df[DataLabels.CALC_TIME], unit='ms')
                dfs.append(df)
            except Exception as e:
                logger.error(f"Error loading {file}: {e}")

        if dfs:
            result = pd.concat(dfs, ignore_index=True)
            if DataLabels.CALC_TIME in result.columns:
                result = result.sort_values(DataLabels.CALC_TIME)

            # Standardize column names - map 'last_funding_rate' to 'funding_rate'
            if 'last_funding_rate' in result.columns:
                result[DataLabels.FUNDING_RATE] = result['last_funding_rate']

            # Add funding interval if not present (default 8 hours)
            if DataLabels.FUNDING_INTERVAL_HOURS not in result.columns:
                result[DataLabels.FUNDING_INTERVAL_HOURS] = 8

            return result

        return pd.DataFrame()

    def load_premium_index(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        interval: str = "1h"
    ) -> pd.DataFrame:
        """Load premium index klines data"""
        premium_path = self.data_path / "premiumIndexKlines" / symbol

        if not premium_path.exists():
            logger.warning(f"Premium index path not found: {premium_path}")
            return pd.DataFrame()

        files = sorted(premium_path.glob(f'*-{interval}-*.parquet'))
        if start_date or end_date:
            files = self._filter_files_by_date(files, start_date, end_date)

        dfs = []
        for file in files:
            try:
                df = pd.read_parquet(file)
                df = self._standardize_klines_columns(df)
                dfs.append(df)
            except Exception as e:
                logger.error(f"Error loading {file}: {e}")

        if dfs:
            result = pd.concat(dfs, ignore_index=True)
            if DataLabels.OPEN_TIME in result.columns:
                result[DataLabels.OPEN_TIME] = pd.to_datetime(result[DataLabels.OPEN_TIME])
                result = result.sort_values(DataLabels.OPEN_TIME)
            return result

        return pd.DataFrame()

    def load_mark_price(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        interval: str = "1h"
    ) -> pd.DataFrame:
        """Load mark price klines data"""
        mark_path = self.data_path / "markPriceKlines" / symbol

        if not mark_path.exists():
            logger.warning(f"Mark price path not found: {mark_path}")
            return pd.DataFrame()

        files = sorted(mark_path.glob(f'*-{interval}-*.parquet'))
        if start_date or end_date:
            files = self._filter_files_by_date(files, start_date, end_date)

        dfs = []
        for file in files:
            try:
                df = pd.read_parquet(file)
                df = self._standardize_klines_columns(df)
                dfs.append(df)
            except Exception as e:
                logger.error(f"Error loading {file}: {e}")

        if dfs:
            result = pd.concat(dfs, ignore_index=True)
            if DataLabels.OPEN_TIME in result.columns:
                result[DataLabels.OPEN_TIME] = pd.to_datetime(result[DataLabels.OPEN_TIME])
                result = result.sort_values(DataLabels.OPEN_TIME)
            return result

        return pd.DataFrame()

    def load_universe_data(
        self,
        symbols: List[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        data_types: List[str] = None,
        allow_partial: bool = True
    ) -> Dict[str, pd.DataFrame]:
        """
        Load data for multiple symbols and create aligned matrices

        Args:
            symbols: List of symbols to load
            start_date: Start date
            end_date: End date
            data_types: Types of data to load (default: ['close', 'volume', 'quote_volume'])
            allow_partial: If True, continue even if some symbols have no data

        Returns:
            Dictionary of aligned DataFrames (time x symbols)
        """
        if data_types is None:
            data_types = ['close', 'volume', 'quote_volume']

        # Get all available symbols if None provided
        if symbols is None:
            symbols = self.get_available_symbols()
            logger.info(f"Loading all {len(symbols)} available symbols")

        # Load klines for all symbols
        klines_data = {}
        failed_symbols = []

        for i, symbol in enumerate(symbols):
            if i % 50 == 0:
                logger.info(f"Loading symbol {i+1}/{len(symbols)}: {symbol}")

            try:
                df = self.load_klines(symbol, start_date, end_date)
                if not df.empty:
                    klines_data[symbol] = df
                else:
                    failed_symbols.append(symbol)
                    if not allow_partial:
                        logger.warning(f"No data for {symbol}")
            except Exception as e:
                logger.warning(f"Failed to load {symbol}: {e}")
                failed_symbols.append(symbol)
                if not allow_partial:
                    raise

        if failed_symbols:
            logger.info(f"Failed to load data for {len(failed_symbols)} symbols: {failed_symbols[:5]}...")

        if not klines_data:
            logger.warning("No klines data loaded for any symbol")
            return {}

        # Create aligned matrices
        result = {}

        # Get common time index
        all_times = set()
        for df in klines_data.values():
            if DataLabels.OPEN_TIME in df.columns:
                all_times.update(df[DataLabels.OPEN_TIME].values)

        time_index = pd.DatetimeIndex(sorted(all_times))

        # Create matrices for each data type
        for data_type in data_types:
            # Map data type to column name
            if data_type == 'close':
                col = DataLabels.CLOSE
            elif data_type == 'volume':
                col = DataLabels.VOLUME
            elif data_type == 'quote_volume':
                col = DataLabels.QUOTE_VOLUME
            elif data_type == 'high':
                col = DataLabels.HIGH
            elif data_type == 'low':
                col = DataLabels.LOW
            elif data_type == 'open':
                col = DataLabels.OPEN
            else:
                col = data_type

            # Create matrix - initialize with NaN to track missing data
            matrix = pd.DataFrame(index=time_index, columns=symbols, dtype=np.float32)
            matrix[:] = np.nan  # Start with NaN

            for symbol, df in klines_data.items():
                if col in df.columns and DataLabels.OPEN_TIME in df.columns:
                    # Set time as index and get the column
                    df_temp = df.set_index(DataLabels.OPEN_TIME)
                    # Remove duplicate indices if any (keep first occurrence)
                    if df_temp.index.duplicated().any():
                        df_temp = df_temp[~df_temp.index.duplicated(keep='first')]
                    df_indexed = df_temp[col]
                    # Align with matrix index
                    matrix[symbol] = df_indexed.reindex(time_index)

            # For symbols with no data at all, keep as NaN (will be handled by preprocessor)
            # This allows backtest to know which symbols have missing data

            result[data_type] = matrix

        # Load additional data types if requested
        if 'funding_rate' in data_types:
            funding_matrix = pd.DataFrame(index=time_index, columns=symbols, dtype=np.float32)
            funding_matrix[:] = np.nan  # Initialize with NaN

            for symbol in symbols:
                if symbol not in failed_symbols:  # Only load if we have klines data
                    try:
                        df = self.load_funding_rate(symbol, start_date, end_date)
                        if not df.empty and DataLabels.CALC_TIME in df.columns:
                            # Use 'last_funding_rate' column (actual column name in data)
                            if 'last_funding_rate' in df.columns:
                                # Align funding rate to hourly bars
                                df_indexed = df.set_index(DataLabels.CALC_TIME)['last_funding_rate']
                                # Forward fill to hourly frequency (funding updates every 8 hours)
                                df_resampled = df_indexed.resample('1h').ffill()
                                funding_matrix[symbol] = df_resampled.reindex(time_index)
                            elif DataLabels.FUNDING_RATE in df.columns:
                                # Fallback to standard label if it exists
                                df_indexed = df.set_index(DataLabels.CALC_TIME)[DataLabels.FUNDING_RATE]
                                df_resampled = df_indexed.resample('1h').ffill()
                                funding_matrix[symbol] = df_resampled.reindex(time_index)
                    except Exception as e:
                        logger.debug(f"No funding data for {symbol}: {e}")

            result['funding_rate'] = funding_matrix

        if 'premium_index' in data_types:
            premium_matrix = pd.DataFrame(index=time_index, columns=symbols, dtype=np.float32)
            premium_matrix[:] = np.nan  # Initialize with NaN

            for symbol in symbols:
                if symbol not in failed_symbols:  # Only load if we have klines data
                    try:
                        df = self.load_premium_index(symbol, start_date, end_date)
                        if not df.empty and DataLabels.OPEN_TIME in df.columns:
                            df_indexed = df.set_index(DataLabels.OPEN_TIME)[DataLabels.CLOSE]
                            premium_matrix[symbol] = df_indexed.reindex(time_index)
                    except Exception as e:
                        logger.debug(f"No premium index for {symbol}: {e}")

            result['premium_index'] = premium_matrix

        return result

    def _standardize_klines_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Standardize klines column names

        Args:
            df: Raw DataFrame

        Returns:
            DataFrame with standardized columns
        """
        expected_cols = [
            DataLabels.OPEN_TIME,
            DataLabels.OPEN,
            DataLabels.HIGH,
            DataLabels.LOW,
            DataLabels.CLOSE,
            DataLabels.VOLUME,
            DataLabels.CLOSE_TIME,
            DataLabels.QUOTE_VOLUME,
            DataLabels.COUNT,
            DataLabels.TAKER_BUY_VOLUME,
            DataLabels.TAKER_BUY_QUOTE_VOLUME,
            'ignore'
        ]

        # Check if columns are already correct
        if all(col in df.columns for col in expected_cols[:5]):
            return df

        # Check if columns are numeric (old format)
        if df.columns[0].isdigit() or str(df.columns[0]).replace('.', '').isdigit():
            logger.debug("Detected numeric column names, standardizing...")

            # Map numeric columns to expected names
            column_map = {df.columns[i]: expected_cols[i]
                         for i in range(min(len(df.columns), len(expected_cols)))}
            df = df.rename(columns=column_map)

            # Convert string values to appropriate types
            for col in [DataLabels.OPEN, DataLabels.HIGH, DataLabels.LOW,
                       DataLabels.CLOSE, DataLabels.VOLUME, DataLabels.QUOTE_VOLUME]:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce')

            # Convert timestamps
            if DataLabels.OPEN_TIME in df.columns:
                if df[DataLabels.OPEN_TIME].dtype in ['object', 'float64', 'int64']:
                    df[DataLabels.OPEN_TIME] = pd.to_datetime(
                        pd.to_numeric(df[DataLabels.OPEN_TIME], errors='coerce'),
                        unit='ms'
                    )

            if DataLabels.CLOSE_TIME in df.columns:
                if df[DataLabels.CLOSE_TIME].dtype in ['object', 'float64', 'int64']:
                    df[DataLabels.CLOSE_TIME] = pd.to_datetime(
                        pd.to_numeric(df[DataLabels.CLOSE_TIME], errors='coerce'),
                        unit='ms'
                    )

        return df

    def _filter_files_by_date(
        self,
        files: List[Path],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> List[Path]:
        """Filter parquet files by date range"""
        filtered = []

        for file in files:
            # Extract date from filename (e.g., BTCUSDT-1h-2024-01.parquet)
            try:
                parts = file.stem.split('-')
                if len(parts) >= 4:
                    year_month = f"{parts[-2]}-{parts[-1]}"

                    if start_date and year_month < start_date:
                        continue
                    if end_date and year_month > end_date:
                        continue

                    filtered.append(file)
            except:
                continue

        return filtered

    def _generate_sample_klines(self) -> pd.DataFrame:
        """Generate sample OHLCV data for testing"""
        # Return empty DataFrame instead of generating sample data
        # This speeds up processing for symbols with no data
        return pd.DataFrame()


# Convenience functions
def load_btc_data(months: int = 2) -> pd.DataFrame:
    """Quick loader for BTC data"""
    loader = DataLoader()
    return loader.load_klines('BTCUSDT')


def load_universe(symbols: List[str] = None,
                 start_date: str = None,
                 end_date: str = None) -> Dict[str, pd.DataFrame]:
    """
    Quick loader for universe data

    Args:
        symbols: List of symbols (default: top 10)
        start_date: Start date
        end_date: End date

    Returns:
        Dictionary with aligned data matrices
    """
    if symbols is None:
        symbols = ['BTCUSDT', 'ETHUSDT', 'BNBUSDT', 'XRPUSDT', 'ADAUSDT',
                  'DOGEUSDT', 'MATICUSDT', 'SOLUSDT', 'DOTUSDT', 'AVAXUSDT']

    loader = DataLoader()
    return loader.load_universe_data(symbols, start_date, end_date)
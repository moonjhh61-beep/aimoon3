import pandas as pd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.dataset as ds
import os
from typing import List, Dict, Tuple, Optional, Union
from datetime import datetime
from collections import defaultdict
import logging
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import multiprocessing as mp
from functools import partial
import time

logger = logging.getLogger(__name__)


class OptimizedDataLoader:
    """최적화된 크립토 선물 데이터 로더 - PyArrow Dataset API 및 병렬 처리 활용"""
    
    # 스테이블코인 페어 제외 리스트
    STABLECOIN_PAIRS = {
        'USDCUSDT', 'BUSDUSDT', 'TUSDUSDT', 'DAIUSDT', 
        'FDUSDUSDT', 'EURUSDT', 'USTUSDT', 'PAXUSDT',
        'USDPUSDT', 'GUSDUSDT', 'FRAXUSDT', 'USDTUSDT'
    }
    
    def __init__(self, data_store_path: str = 'data/processed'):
        self.data_store_path = data_store_path
        self.futures_path = os.path.join(data_store_path, 'data', 'futures_um')
        self.n_workers = min(mp.cpu_count() - 1, 8)  # 최대 8개 워커
        
    def _filter_files_by_date(self, files: List[str], start_date: str, end_date: str) -> List[str]:
        """날짜 범위에 해당하는 파일만 필터링"""
        if not start_date and not end_date:
            return files
            
        filtered = []
        start_year = int(start_date[:4]) if start_date else 2020
        end_year = int(end_date[:4]) if end_date else datetime.now().year
        start_month = int(start_date[5:7]) if start_date else 1
        end_month = int(end_date[5:7]) if end_date else 12
        
        for file_path in files:
            # 파일 경로에서 year와 month 추출
            parts = file_path.split(os.sep)
            year = None
            month_file = None
            
            for part in parts:
                if part.startswith('year='):
                    year = int(part.split('=')[1])
                elif part.endswith('.parquet'):
                    month_file = part.replace('.parquet', '')
                    if month_file.startswith('month='):
                        month_file = month_file.split('=')[1]
                    
            if year and month_file:
                try:
                    month = int(month_file)
                    # 연도가 범위 내에 있는지 확인
                    if start_year <= year <= end_year:
                        # 시작/끝 연도인 경우 월도 확인
                        if year == start_year and month < start_month:
                            continue
                        if year == end_year and month > end_month:
                            continue
                        filtered.append(file_path)
                except ValueError:
                    # month 파싱 실패 시 파일 포함
                    if start_year <= year <= end_year:
                        filtered.append(file_path)
                        
        return filtered
    
    def _load_symbol_data_parallel(self, symbol: str, files: List[str], 
                                 start_date: Optional[str], end_date: Optional[str],
                                 columns: List[str] = ['close_time', 'close']) -> pd.Series:
        """단일 심볼의 데이터를 병렬로 로드"""
        symbol_dfs = []
        
        for file_path in files:
            try:
                # PyArrow로 필요한 컬럼만 읽기
                table = pq.read_table(file_path, columns=columns)
                df = table.to_pandas()
                
                # 시간 컬럼 변환
                df['datetime'] = pd.to_datetime(df['close_time'], unit='ms')
                
                # 날짜 필터링 (메모리에 로드된 후)
                if start_date:
                    df = df[df['datetime'] >= pd.to_datetime(start_date)]
                if end_date:
                    df = df[df['datetime'] <= pd.to_datetime(end_date)]
                
                if len(df) > 0:
                    # 여러 컬럼이 요청된 경우 DataFrame 반환
                    if len(columns) > 2:
                        df = df.set_index('datetime')
                        symbol_dfs.append(df)
                    else:
                        df = df[['datetime', 'close']].set_index('datetime')
                        symbol_dfs.append(df)
                    
            except Exception as e:
                logger.error(f"Error loading file {file_path}: {e}")
                continue
        
        # 데이터 결합
        if symbol_dfs:
            symbol_data = pd.concat(symbol_dfs, axis=0).sort_index()
            symbol_data = symbol_data[~symbol_data.index.duplicated(keep='last')]
            
            # 여러 컬럼이 요청된 경우 DataFrame 반환
            if len(columns) > 2:
                return symbol_data
            else:
                return symbol_data['close'].rename(symbol)
        
        return pd.Series(name=symbol, dtype=float)
    
    def load_price_data_dataset_api(self, 
                                   interval: str = '1h',
                                   start_date: Optional[str] = None,
                                   end_date: Optional[str] = None,
                                   symbols: Optional[List[str]] = None) -> pd.DataFrame:
        """PyArrow Dataset API를 사용한 최적화된 가격 데이터 로드"""
        interval_path = os.path.join(self.futures_path, f'interval={interval}')
        
        if not os.path.exists(interval_path):
            raise ValueError(f"Interval path does not exist: {interval_path}")
        
        # PyArrow Dataset 생성
        # Hive 스타일 파티셔닝 사용 (자동으로 타입 추론)
        dataset = ds.dataset(interval_path, format='parquet', 
                           partitioning=ds.partitioning(
                               flavor='hive'
                           ))
        
        # 필터 조건 생성
        filters = []
        if symbols:
            filters.append(ds.field('symbol').isin(symbols))
        
        if start_date:
            start_year = int(start_date[:4])
            filters.append(ds.field('year') >= start_year)
        
        if end_date:
            end_year = int(end_date[:4])
            filters.append(ds.field('year') <= end_year)
        
        # 데이터 읽기 (필요한 컬럼만)
        columns = ['symbol', 'close_time', 'close']
        
        if filters:
            # PyArrow 20.0.0에서는 pc.and_를 사용
            import pyarrow.compute as pc
            combined_filter = filters[0]
            for f in filters[1:]:
                combined_filter = pc.and_(combined_filter, f)
            scanner = dataset.scanner(columns=columns, filter=combined_filter)
        else:
            scanner = dataset.scanner(columns=columns)
        
        # 배치로 읽기
        logger.info("Loading data using PyArrow Dataset API...")
        start_time = time.time()
        
        table = scanner.to_table()
        df = table.to_pandas()
        
        # 시간 변환 및 필터링
        df['datetime'] = pd.to_datetime(df['close_time'], unit='ms')
        
        if start_date:
            df = df[df['datetime'] >= pd.to_datetime(start_date)]
        if end_date:
            df = df[df['datetime'] <= pd.to_datetime(end_date)]
        
        # 피벗 테이블로 변환
        prices = df.pivot(index='datetime', columns='symbol', values='close')
        prices = prices.sort_index()
        
        # 결측치 처리
        prices = prices.ffill()
        
        load_time = time.time() - start_time
        logger.info(f"Loaded data shape: {prices.shape} in {load_time:.2f} seconds")
        logger.info(f"Date range: {prices.index.min()} to {prices.index.max()}")
        
        return prices
    
    def load_price_data_parallel(self, 
                               interval: str = '1h',
                               start_date: Optional[str] = None,
                               end_date: Optional[str] = None,
                               symbols: Optional[List[str]] = None) -> pd.DataFrame:
        """병렬 처리를 사용한 가격 데이터 로드"""
        interval_path = os.path.join(self.futures_path, f'interval={interval}')
        
        if not os.path.exists(interval_path):
            raise ValueError(f"Interval path does not exist: {interval_path}")
        
        # 심볼별로 파일을 그룹화
        symbol_files = defaultdict(list)
        
        if symbols:
            for symbol in symbols:
                # 스테이블코인 페어 제외
                if symbol in self.STABLECOIN_PAIRS:
                    logger.debug(f"Excluding stablecoin pair: {symbol}")
                    continue
                pattern = os.path.join(interval_path, f'symbol={symbol}', 'year=*', '*.parquet')
                files = glob.glob(pattern)
                if files:
                    # 날짜 범위로 파일 필터링
                    filtered_files = self._filter_files_by_date(files, start_date, end_date)
                    if filtered_files:
                        symbol_files[symbol] = sorted(filtered_files)
        else:
            # 모든 심볼 처리
            pattern = os.path.join(interval_path, 'symbol=*', 'year=*', '*.parquet')
            files = glob.glob(pattern)
            
            # 날짜 범위로 파일 필터링
            filtered_files = self._filter_files_by_date(files, start_date, end_date)
            
            # 파일을 심볼별로 그룹화
            for file_path in filtered_files:
                parts = file_path.split(os.sep)
                symbol = None
                for part in parts:
                    if part.startswith('symbol='):
                        symbol = part.split('=')[1]
                        break
                if symbol and symbol not in self.STABLECOIN_PAIRS:
                    symbol_files[symbol].append(file_path)
            
            # 각 심볼의 파일 정렬
            for symbol in symbol_files:
                symbol_files[symbol] = sorted(symbol_files[symbol])
        
        if not symbol_files:
            raise ValueError(f"No data files found")
        
        logger.info(f"Found {sum(len(files) for files in symbol_files.values())} files for {len(symbol_files)} symbols")
        logger.info(f"Using {self.n_workers} workers for parallel loading")
        
        # 병렬로 심볼별 데이터 로드
        start_time = time.time()
        price_series_list = []
        
        # ThreadPoolExecutor 사용 (I/O 바운드 작업)
        with ThreadPoolExecutor(max_workers=self.n_workers) as executor:
            # 각 심볼에 대한 작업 제출
            future_to_symbol = {
                executor.submit(
                    self._load_symbol_data_parallel, 
                    symbol, 
                    files, 
                    start_date, 
                    end_date
                ): symbol 
                for symbol, files in symbol_files.items()
            }
            
            # 완료된 작업에서 결과 수집
            for future in as_completed(future_to_symbol):
                symbol = future_to_symbol[future]
                try:
                    result = future.result()
                    if len(result) > 0:
                        price_series_list.append(result)
                except Exception as e:
                    logger.error(f"Error loading symbol {symbol}: {e}")
        
        # 모든 심볼 데이터를 DataFrame으로 결합
        if price_series_list:
            prices = pd.concat(price_series_list, axis=1).sort_index()
        else:
            raise ValueError("No data loaded successfully")
        
        # 결측치 처리
        prices = prices.ffill()
        
        load_time = time.time() - start_time
        logger.info(f"Loaded data shape: {prices.shape} in {load_time:.2f} seconds")
        logger.info(f"Date range: {prices.index.min()} to {prices.index.max()}")
        
        return prices
    
    def load_volume_data_parallel(self,
                                interval: str = '1h',
                                start_date: Optional[str] = None,
                                end_date: Optional[str] = None,
                                symbols: Optional[List[str]] = None,
                                use_quote_volume: bool = True) -> pd.DataFrame:
        """병렬 처리를 사용한 거래량 데이터 로드"""
        interval_path = os.path.join(self.futures_path, f'interval={interval}')
        
        if not os.path.exists(interval_path):
            raise ValueError(f"Interval path does not exist: {interval_path}")
        
        # 거래량 컬럼 선택
        volume_column = 'quote_volume' if use_quote_volume else 'volume'
        columns_to_load = ['close_time', volume_column]
        
        # 심볼별로 파일을 그룹화
        symbol_files = defaultdict(list)
        
        if symbols:
            for symbol in symbols:
                # 스테이블코인 페어 제외
                if symbol in self.STABLECOIN_PAIRS:
                    logger.debug(f"Excluding stablecoin pair: {symbol}")
                    continue
                pattern = os.path.join(interval_path, f'symbol={symbol}', 'year=*', '*.parquet')
                files = glob.glob(pattern)
                if files:
                    filtered_files = self._filter_files_by_date(files, start_date, end_date)
                    if filtered_files:
                        symbol_files[symbol] = sorted(filtered_files)
        else:
            # 모든 심볼 처리
            pattern = os.path.join(interval_path, 'symbol=*', 'year=*', '*.parquet')
            files = glob.glob(pattern)
            filtered_files = self._filter_files_by_date(files, start_date, end_date)
            
            for file_path in filtered_files:
                parts = file_path.split(os.sep)
                symbol = None
                for part in parts:
                    if part.startswith('symbol='):
                        symbol = part.split('=')[1]
                        break
                if symbol and symbol not in self.STABLECOIN_PAIRS:
                    symbol_files[symbol].append(file_path)
            
            for symbol in symbol_files:
                symbol_files[symbol] = sorted(symbol_files[symbol])
        
        if not symbol_files:
            raise ValueError(f"No data files found")
        
        logger.info(f"Loading volume data for {len(symbol_files)} symbols")
        
        # 병렬로 심볼별 데이터 로드
        start_time = time.time()
        volume_series_list = []
        
        with ThreadPoolExecutor(max_workers=self.n_workers) as executor:
            future_to_symbol = {
                executor.submit(
                    self._load_symbol_volume_parallel,
                    symbol,
                    files,
                    start_date,
                    end_date,
                    volume_column
                ): symbol
                for symbol, files in symbol_files.items()
            }
            
            for future in as_completed(future_to_symbol):
                symbol = future_to_symbol[future]
                try:
                    volume_data = future.result()
                    if volume_data is not None and len(volume_data) > 0:
                        volume_series_list.append(volume_data)
                except Exception as e:
                    logger.error(f"Error loading volume data for {symbol}: {e}")
        
        # 데이터 결합
        if volume_series_list:
            volumes = pd.concat(volume_series_list, axis=1).sort_index()
        else:
            raise ValueError("No volume data loaded successfully")
        
        # 결측치 처리 (0으로 채움)
        volumes = volumes.fillna(0)
        
        load_time = time.time() - start_time
        logger.info(f"Loaded volume data shape: {volumes.shape} in {load_time:.2f} seconds")
        
        return volumes
    
    def _load_symbol_volume_parallel(self, symbol: str, files: List[str],
                                   start_date: Optional[str], end_date: Optional[str],
                                   volume_column: str) -> pd.Series:
        """단일 심볼의 거래량 데이터를 병렬로 로드"""
        volume_dfs = []
        
        for file_path in files:
            try:
                # PyArrow로 필요한 컬럼만 읽기
                table = pq.read_table(file_path, columns=['close_time', volume_column])
                df = table.to_pandas()
                
                # 시간 컬럼 변환
                df['datetime'] = pd.to_datetime(df['close_time'], unit='ms')
                
                # 날짜 필터링
                if start_date:
                    df = df[df['datetime'] >= pd.to_datetime(start_date)]
                if end_date:
                    df = df[df['datetime'] <= pd.to_datetime(end_date)]
                
                if len(df) > 0:
                    df = df[['datetime', volume_column]].set_index('datetime')
                    volume_dfs.append(df)
                    
            except Exception as e:
                logger.error(f"Error loading volume file {file_path}: {e}")
                continue
        
        # 데이터 결합
        if volume_dfs:
            volume_data = pd.concat(volume_dfs, axis=0).sort_index()
            volume_data = volume_data[~volume_data.index.duplicated(keep='last')]
            return volume_data[volume_column].rename(symbol)
        
        return pd.Series(name=symbol, dtype=float)
    
    def load_all_data(self,
                      interval: str = '1h',
                      start_date: Optional[str] = None,
                      end_date: Optional[str] = None,
                      symbols: Optional[List[str]] = None,
                      exclude_columns: Optional[List[str]] = None) -> pd.DataFrame:
        """
        모든 parquet 컬럼을 포함한 전체 데이터 로드
        
        Args:
            interval: Time interval
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            symbols: List of symbols to load
            exclude_columns: Columns to exclude (default: excludes metadata columns)
            
        Returns:
            pd.DataFrame: MultiIndex DataFrame with all columns
                         Index: DatetimeIndex
                         Columns: MultiIndex (column_name, symbol)
        """
        if exclude_columns is None:
            # 기본적으로 메타데이터 컬럼 제외
            exclude_columns = ['interval', 'symbol', 'year', 'open_time', 'close_time']
        
        interval_path = os.path.join(self.futures_path, f'interval={interval}')
        
        if not os.path.exists(interval_path):
            raise ValueError(f"Interval path does not exist: {interval_path}")
        
        # 심볼별로 파일을 그룹화
        symbol_files = defaultdict(list)
        
        if symbols:
            for symbol in symbols:
                # 스테이블코인 페어 제외
                if symbol in self.STABLECOIN_PAIRS:
                    logger.debug(f"Excluding stablecoin pair: {symbol}")
                    continue
                pattern = os.path.join(interval_path, f'symbol={symbol}', 'year=*', '*.parquet')
                files = glob.glob(pattern)
                if files:
                    filtered_files = self._filter_files_by_date(files, start_date, end_date)
                    if filtered_files:
                        symbol_files[symbol] = sorted(filtered_files)
        else:
            # 모든 심볼 처리
            pattern = os.path.join(interval_path, 'symbol=*', 'year=*', '*.parquet')
            files = glob.glob(pattern)
            filtered_files = self._filter_files_by_date(files, start_date, end_date)
            
            for file_path in filtered_files:
                parts = file_path.split(os.sep)
                symbol = None
                for part in parts:
                    if part.startswith('symbol='):
                        symbol = part.split('=')[1]
                        break
                if symbol and symbol not in self.STABLECOIN_PAIRS:
                    symbol_files[symbol].append(file_path)
        
        # 제외된 스테이블코인 페어 로깅
        excluded_count = len([s for s in self.STABLECOIN_PAIRS if os.path.exists(os.path.join(interval_path, f'symbol={s}'))])
        if excluded_count > 0:
            logger.info(f"Excluded {excluded_count} stablecoin pairs from loading")
        
        logger.info(f"Found {sum(len(files) for files in symbol_files.values())} files for {len(symbol_files)} symbols")
        
        # 날짜 필터링을 위한 속성 설정
        self._start_date = pd.to_datetime(start_date) if start_date else None
        self._end_date = pd.to_datetime(end_date) if end_date else None
        
        # 병렬 로드 설정
        max_workers = min(32, len(symbol_files))
        
        # 심볼별로 병렬 로드
        all_data = {}
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_symbol = {
                executor.submit(self._load_all_data_for_symbol, symbol, files, exclude_columns): symbol
                for symbol, files in symbol_files.items()
            }
            
            for future in as_completed(future_to_symbol):
                symbol = future_to_symbol[future]
                try:
                    symbol_data = future.result()
                    if symbol_data is not None and not symbol_data.empty:
                        all_data[symbol] = symbol_data
                except Exception as e:
                    logger.error(f"Error loading data for {symbol}: {e}")
        
        if not all_data:
            raise ValueError("No data loaded")
        
        # MultiIndex DataFrame 생성
        # 각 심볼의 데이터를 결합
        combined_data = {}
        
        # 모든 컬럼 수집
        all_columns = set()
        for symbol_data in all_data.values():
            all_columns.update(symbol_data.columns)
        
        # 각 컬럼별로 심볼 데이터 결합
        for col in sorted(all_columns):
            col_data = {}
            for symbol, symbol_data in all_data.items():
                if col in symbol_data.columns:
                    col_data[symbol] = symbol_data[col]
            if col_data:
                combined_data[col] = pd.DataFrame(col_data)
        
        # 최종 MultiIndex DataFrame 생성
        result = pd.concat(combined_data, axis=1)
        
        # Float32 변환 (메모리 절약)
        # Always use float32 for memory efficiency (50% reduction)
        for col in result.columns:
            if result[col].dtype in ['float64', 'float']:
                result[col] = result[col].astype('float32')
            elif result[col].dtype in ['int64', 'int']:
                # Convert large integers to float32 if they're numeric data
                if col not in ['open_time', 'close_time', 'count']:
                    result[col] = result[col].astype('float32')
        
        logger.info(f"Loaded all data shape: {result.shape}")
        logger.info(f"Columns: {list(result.columns.get_level_values(0).unique())}")
        
        return result
    
    def _load_all_data_for_symbol(self, symbol: str, file_paths: List[str], exclude_columns: List[str]) -> pd.DataFrame:
        """한 심볼의 모든 데이터 로드"""
        dfs = []
        
        for file_path in sorted(file_paths):
            try:
                # PyArrow로 로드
                table = pq.read_table(file_path)
                df = table.to_pandas()
                
                # close_time을 datetime index로 변환
                df['datetime'] = pd.to_datetime(df['close_time'], unit='ms')
                df = df.set_index('datetime')
                
                # 제외할 컬럼 제거
                columns_to_keep = [col for col in df.columns if col not in exclude_columns]
                df = df[columns_to_keep]
                
                dfs.append(df)
            except Exception as e:
                logger.error(f"Error loading file {file_path}: {e}")
                continue
        
        if dfs:
            # 데이터 결합
            result = pd.concat(dfs, axis=0).sort_index()
            result = result[~result.index.duplicated(keep='last')]
            
            # 날짜 필터링
            if hasattr(self, '_start_date') and self._start_date:
                result = result[result.index >= self._start_date]
            if hasattr(self, '_end_date') and self._end_date:
                result = result[result.index <= self._end_date]
            
            return result
        
        return pd.DataFrame()
    
    def load_ohlcv_data_parallel(self,
                               interval: str = '1h',
                               start_date: Optional[str] = None,
                               end_date: Optional[str] = None,
                               symbols: Optional[List[str]] = None) -> Dict[str, pd.DataFrame]:
        """OHLCV 데이터를 병렬로 로드 (유동성 필터를 위한 high/low 포함)"""
        interval_path = os.path.join(self.futures_path, f'interval={interval}')
        
        if not os.path.exists(interval_path):
            raise ValueError(f"Interval path does not exist: {interval_path}")
        
        # 필요한 컬럼들
        columns_to_load = ['close_time', 'open', 'high', 'low', 'close', 'volume', 'quote_volume']
        
        # 심볼별로 파일을 그룹화
        symbol_files = defaultdict(list)
        
        if symbols:
            for symbol in symbols:
                # 스테이블코인 페어 제외
                if symbol in self.STABLECOIN_PAIRS:
                    logger.debug(f"Excluding stablecoin pair: {symbol}")
                    continue
                pattern = os.path.join(interval_path, f'symbol={symbol}', 'year=*', '*.parquet')
                files = glob.glob(pattern)
                if files:
                    filtered_files = self._filter_files_by_date(files, start_date, end_date)
                    if filtered_files:
                        symbol_files[symbol] = sorted(filtered_files)
        else:
            # 모든 심볼 처리
            pattern = os.path.join(interval_path, 'symbol=*', 'year=*', '*.parquet')
            files = glob.glob(pattern)
            filtered_files = self._filter_files_by_date(files, start_date, end_date)
            
            for file_path in filtered_files:
                parts = file_path.split(os.sep)
                symbol = None
                for part in parts:
                    if part.startswith('symbol='):
                        symbol = part.split('=')[1]
                        break
                if symbol and symbol not in self.STABLECOIN_PAIRS:
                    symbol_files[symbol].append(file_path)
            
            for symbol in symbol_files:
                symbol_files[symbol] = sorted(symbol_files[symbol])
        
        if not symbol_files:
            raise ValueError(f"No data files found")
        
        logger.info(f"Loading OHLCV data for {len(symbol_files)} symbols")
        
        # 병렬로 심볼별 데이터 로드
        start_time = time.time()
        
        # 각 데이터 타입별로 리스트 준비
        data_dict = {
            'open': [],
            'high': [],
            'low': [],
            'close': [],
            'volume': [],
            'quote_volume': []
        }
        
        with ThreadPoolExecutor(max_workers=self.n_workers) as executor:
            future_to_symbol = {
                executor.submit(
                    self._load_symbol_data_parallel,
                    symbol,
                    files,
                    start_date,
                    end_date,
                    columns_to_load
                ): symbol
                for symbol, files in symbol_files.items()
            }
            
            for future in as_completed(future_to_symbol):
                symbol = future_to_symbol[future]
                try:
                    symbol_data = future.result()
                    if symbol_data is not None and len(symbol_data) > 0:
                        for col in data_dict.keys():
                            if col in symbol_data.columns:
                                data_dict[col].append(symbol_data[col].rename(symbol))
                except Exception as e:
                    logger.error(f"Error loading OHLCV data for {symbol}: {e}")
        
        # 각 데이터 타입별로 DataFrame 생성
        result = {}
        for data_type, series_list in data_dict.items():
            if series_list:
                df = pd.concat(series_list, axis=1).sort_index()
                df = df.ffill() if data_type in ['open', 'high', 'low', 'close'] else df.fillna(0)
                result[data_type] = df
        
        load_time = time.time() - start_time
        logger.info(f"Loaded OHLCV data in {load_time:.2f} seconds")
        
        return result
    
    def load_funding_rates_parallel(self,
                                  start_date: Optional[str] = None,
                                  end_date: Optional[str] = None,
                                  symbols: Optional[List[str]] = None,
                                  return_intervals: bool = False) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame]]:
        """병렬 처리를 사용한 펀딩비 데이터 로드"""
        funding_path = os.path.join(self.futures_path, 'fundingRate')
        
        if not os.path.exists(funding_path):
            logger.warning(f"Funding rate path does not exist: {funding_path}")
            if return_intervals:
                return pd.DataFrame(), pd.DataFrame()
            return pd.DataFrame()
        
        # 심볼별로 파일을 그룹화
        symbol_files = defaultdict(list)
        
        if symbols:
            for symbol in symbols:
                # 스테이블코인 페어 제외
                if symbol in self.STABLECOIN_PAIRS:
                    logger.debug(f"Excluding stablecoin pair: {symbol}")
                    continue
                pattern = os.path.join(funding_path, f'symbol={symbol}', 'year=*', '*.parquet')
                files = glob.glob(pattern)
                if files:
                    filtered_files = self._filter_files_by_date(files, start_date, end_date)
                    if filtered_files:
                        symbol_files[symbol] = sorted(filtered_files)
        else:
            pattern = os.path.join(funding_path, 'symbol=*', 'year=*', '*.parquet')
            files = glob.glob(pattern)
            filtered_files = self._filter_files_by_date(files, start_date, end_date)
            
            for file_path in filtered_files:
                parts = file_path.split(os.sep)
                symbol = None
                for part in parts:
                    if part.startswith('symbol='):
                        symbol = part.split('=')[1]
                        break
                if symbol and symbol not in self.STABLECOIN_PAIRS:
                    symbol_files[symbol].append(file_path)
            
            for symbol in symbol_files:
                symbol_files[symbol] = sorted(symbol_files[symbol])
        
        if not symbol_files:
            logger.warning("No funding rate files found")
            if return_intervals:
                return pd.DataFrame(), pd.DataFrame()
            return pd.DataFrame()
        
        # 병렬로 심볼별 데이터 로드
        start_time = time.time()
        funding_series_list = []
        interval_series_list = []
        
        # 펀딩 데이터 로드 함수
        def load_symbol_funding(symbol, files):
            symbol_dfs = []
            interval_dfs = []
            
            for file_path in files:
                try:
                    # PyArrow로 필요한 컬럼만 읽기
                    columns = ['calc_time', 'last_funding_rate']
                    if return_intervals:
                        columns.append('funding_interval_hours')
                    
                    table = pq.read_table(file_path, columns=columns)
                    df = table.to_pandas()
                    
                    df['datetime'] = pd.to_datetime(df['calc_time'], unit='ms')
                    
                    if start_date:
                        df = df[df['datetime'] >= pd.to_datetime(start_date)]
                    if end_date:
                        df = df[df['datetime'] <= pd.to_datetime(end_date)]
                    
                    if len(df) > 0:
                        funding_df = df[['datetime', 'last_funding_rate']].set_index('datetime')
                        symbol_dfs.append(funding_df)
                        
                        if return_intervals:
                            interval_df = df[['datetime', 'funding_interval_hours']].set_index('datetime')
                            interval_dfs.append(interval_df)
                            
                except Exception as e:
                    logger.error(f"Error loading funding file {file_path}: {e}")
                    continue
            
            # 결합
            funding_result = None
            interval_result = None
            
            if symbol_dfs:
                symbol_data = pd.concat(symbol_dfs, axis=0).sort_index()
                symbol_data = symbol_data[~symbol_data.index.duplicated(keep='last')]
                funding_result = symbol_data['last_funding_rate'].rename(symbol)
            
            if return_intervals and interval_dfs:
                interval_data = pd.concat(interval_dfs, axis=0).sort_index()
                interval_data = interval_data[~interval_data.index.duplicated(keep='last')]
                interval_result = interval_data['funding_interval_hours'].rename(symbol)
            
            return funding_result, interval_result
        
        # ThreadPoolExecutor 사용
        with ThreadPoolExecutor(max_workers=self.n_workers) as executor:
            future_to_symbol = {
                executor.submit(load_symbol_funding, symbol, files): symbol 
                for symbol, files in symbol_files.items()
            }
            
            for future in as_completed(future_to_symbol):
                symbol = future_to_symbol[future]
                try:
                    funding_result, interval_result = future.result()
                    if funding_result is not None and len(funding_result) > 0:
                        funding_series_list.append(funding_result)
                    if interval_result is not None and len(interval_result) > 0:
                        interval_series_list.append(interval_result)
                except Exception as e:
                    logger.error(f"Error loading funding for symbol {symbol}: {e}")
        
        # 결합
        funding_rates = pd.DataFrame()
        funding_intervals = pd.DataFrame()
        
        if funding_series_list:
            funding_rates = pd.concat(funding_series_list, axis=1).sort_index()
        
        if interval_series_list:
            funding_intervals = pd.concat(interval_series_list, axis=1).sort_index()
        
        load_time = time.time() - start_time
        logger.info(f"Loaded funding rates shape: {funding_rates.shape} in {load_time:.2f} seconds")
        
        if return_intervals:
            logger.info(f"Loaded funding intervals shape: {funding_intervals.shape}")
            return funding_rates, funding_intervals
        
        return funding_rates


# 기존 DataLoader와의 호환성을 위한 래퍼
import glob

class DataLoader(OptimizedDataLoader):
    """기존 DataLoader 인터페이스를 유지하면서 최적화된 구현 사용"""
    
    def load_price_data(self, *args, **kwargs):
        """최적화된 가격 데이터 로드 (병렬 로딩 사용)"""
        # PyArrow 20.0.0 호환성 문제로 병렬 로딩을 기본으로 사용
        return self.load_price_data_parallel(*args, **kwargs)
    
    def load_funding_rates(self, *args, **kwargs):
        """최적화된 펀딩비 데이터 로드"""
        return self.load_funding_rates_parallel(*args, **kwargs)
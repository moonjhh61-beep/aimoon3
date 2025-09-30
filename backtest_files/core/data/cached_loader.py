import pandas as pd
import numpy as np
import os
import pickle
import hashlib
import logging
from typing import List, Optional, Union, Tuple
from datetime import datetime
import shutil

from .loader import DataLoader

logger = logging.getLogger(__name__)


class CachedDataLoader(DataLoader):
    """캐싱 기능이 추가된 데이터 로더"""
    
    def __init__(self, 
                 data_store_path: str = 'data/processed',
                 cache_dir: str = 'cache/',
                 use_float32: bool = True,
                 max_cache_size_gb: float = 10.0):
        """
        Args:
            data_store_path: 원본 데이터 경로
            cache_dir: 캐시 파일 저장 경로
            use_float32: float32 사용 여부
            max_cache_size_gb: 최대 캐시 크기 (GB)
        """
        super().__init__(data_store_path)
        self.use_float32 = use_float32
        self.cache_dir = cache_dir
        self.max_cache_size_bytes = max_cache_size_gb * 1024 * 1024 * 1024
        
        # 캐시 디렉토리 생성
        os.makedirs(cache_dir, exist_ok=True)
        
        # 캐시 정보 로드
        self.cache_info_file = os.path.join(cache_dir, 'cache_info.pkl')
        self.cache_info = self._load_cache_info()
    
    def _load_cache_info(self) -> dict:
        """캐시 정보 로드"""
        if os.path.exists(self.cache_info_file):
            try:
                with open(self.cache_info_file, 'rb') as f:
                    return pickle.load(f)
            except Exception as e:
                logger.warning(f"Failed to load cache info: {e}")
        return {'files': {}, 'total_size': 0, 'access_times': {}}
    
    def _save_cache_info(self):
        """캐시 정보 저장"""
        with open(self.cache_info_file, 'wb') as f:
            pickle.dump(self.cache_info, f)
    
    def _generate_cache_key(self, 
                           data_type: str,
                           interval: str = '1h',
                           start_date: Optional[str] = None,
                           end_date: Optional[str] = None,
                           symbols: Optional[List[str]] = None,
                           **kwargs) -> str:
        """캐시 키 생성"""
        # 파라미터를 문자열로 변환
        key_parts = [
            data_type,
            interval,
            start_date or 'None',
            end_date or 'None',
            str(sorted(symbols) if symbols else 'all'),
            str(sorted(kwargs.items()))
        ]
        key_string = '_'.join(key_parts)
        
        # MD5 해시로 파일명 생성
        return hashlib.md5(key_string.encode()).hexdigest()
    
    def _get_cache_path(self, cache_key: str) -> str:
        """캐시 파일 경로 생성"""
        return os.path.join(self.cache_dir, f"{cache_key}.pkl")
    
    def _check_cache_size(self):
        """캐시 크기 확인 및 정리"""
        if self.cache_info['total_size'] > self.max_cache_size_bytes:
            logger.info("Cache size exceeded, cleaning old files...")
            
            # 접근 시간 기준으로 정렬
            sorted_files = sorted(
                self.cache_info['access_times'].items(),
                key=lambda x: x[1]
            )
            
            # 오래된 파일부터 삭제
            for cache_key, _ in sorted_files:
                if self.cache_info['total_size'] <= self.max_cache_size_bytes * 0.8:
                    break
                    
                cache_path = self._get_cache_path(cache_key)
                if os.path.exists(cache_path):
                    file_size = os.path.getsize(cache_path)
                    os.remove(cache_path)
                    self.cache_info['total_size'] -= file_size
                    del self.cache_info['files'][cache_key]
                    del self.cache_info['access_times'][cache_key]
                    logger.info(f"Removed cache file: {cache_key}")
            
            self._save_cache_info()
    
    def _load_from_cache(self, cache_key: str) -> Optional[pd.DataFrame]:
        """캐시에서 데이터 로드"""
        cache_path = self._get_cache_path(cache_key)
        
        if os.path.exists(cache_path):
            try:
                with open(cache_path, 'rb') as f:
                    data = pickle.load(f)
                
                # 접근 시간 업데이트
                self.cache_info['access_times'][cache_key] = datetime.now()
                self._save_cache_info()
                
                logger.info(f"Loaded data from cache: {cache_key}")
                return data
            except Exception as e:
                logger.warning(f"Failed to load from cache: {e}")
                # 손상된 캐시 파일 삭제
                os.remove(cache_path)
                if cache_key in self.cache_info['files']:
                    self.cache_info['total_size'] -= self.cache_info['files'][cache_key]
                    del self.cache_info['files'][cache_key]
                    del self.cache_info['access_times'][cache_key]
                    self._save_cache_info()
        
        return None
    
    def _save_to_cache(self, cache_key: str, data: pd.DataFrame):
        """데이터를 캐시에 저장"""
        cache_path = self._get_cache_path(cache_key)
        
        try:
            with open(cache_path, 'wb') as f:
                pickle.dump(data, f)
            
            # 캐시 정보 업데이트
            file_size = os.path.getsize(cache_path)
            if cache_key in self.cache_info['files']:
                self.cache_info['total_size'] -= self.cache_info['files'][cache_key]
            self.cache_info['files'][cache_key] = file_size
            self.cache_info['total_size'] += file_size
            self.cache_info['access_times'][cache_key] = datetime.now()
            
            self._save_cache_info()
            self._check_cache_size()
            
            logger.info(f"Saved data to cache: {cache_key} ({file_size / 1024 / 1024:.2f} MB)")
        except Exception as e:
            logger.warning(f"Failed to save to cache: {e}")
    
    def load_price_data(self, **kwargs) -> pd.DataFrame:
        """캐싱이 적용된 가격 데이터 로드"""
        cache_key = self._generate_cache_key('price', **kwargs)
        
        # 캐시에서 먼저 확인
        cached_data = self._load_from_cache(cache_key)
        if cached_data is not None:
            return cached_data
        
        # 캐시에 없으면 원본 로드
        logger.info("Cache miss, loading from source...")
        data = super().load_price_data(**kwargs)
        
        # 캐시에 저장
        self._save_to_cache(cache_key, data)
        
        return data
    
    def load_volume_data_parallel(self, **kwargs) -> pd.DataFrame:
        """캐싱이 적용된 볼륨 데이터 로드"""
        cache_key = self._generate_cache_key('volume', **kwargs)
        
        cached_data = self._load_from_cache(cache_key)
        if cached_data is not None:
            return cached_data
        
        data = super().load_volume_data_parallel(**kwargs)
        self._save_to_cache(cache_key, data)
        
        return data
    
    def load_funding_rates(self, **kwargs) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame]]:
        """캐싱이 적용된 펀딩 데이터 로드"""
        cache_key = self._generate_cache_key('funding', **kwargs)
        
        cached_data = self._load_from_cache(cache_key)
        if cached_data is not None:
            return cached_data
        
        data = super().load_funding_rates(**kwargs)
        self._save_to_cache(cache_key, data)
        
        return data
    
    def load_premium_index_data(self, **kwargs) -> pd.DataFrame:
        """캐싱이 적용된 premium index 데이터 로드"""
        cache_key = self._generate_cache_key('premium_index', **kwargs)
        
        cached_data = self._load_from_cache(cache_key)
        if cached_data is not None:
            return cached_data
        
        data = super().load_premium_index_data(**kwargs)
        self._save_to_cache(cache_key, data)
        
        return data
    
    def load_ohlcv_data_parallel(self, **kwargs) -> dict:
        """캐싱이 적용된 OHLCV 데이터 로드"""
        cache_key = self._generate_cache_key('ohlcv', **kwargs)
        
        cached_data = self._load_from_cache(cache_key)
        if cached_data is not None:
            return cached_data
        
        data = super().load_ohlcv_data_parallel(**kwargs)
        self._save_to_cache(cache_key, data)
        
        return data
    
    def load_all_data(self, **kwargs) -> pd.DataFrame:
        """캐싱이 적용된 전체 데이터 로드"""
        cache_key = self._generate_cache_key('all_data', **kwargs)
        
        cached_data = self._load_from_cache(cache_key)
        if cached_data is not None:
            return cached_data
        
        logger.info("Cache miss, loading from source...")
        data = super().load_all_data(**kwargs)
        self._save_to_cache(cache_key, data)
        
        return data
    
    def clear_cache(self):
        """캐시 전체 삭제"""
        if os.path.exists(self.cache_dir):
            shutil.rmtree(self.cache_dir)
            os.makedirs(self.cache_dir)
            self.cache_info = {'files': {}, 'total_size': 0, 'access_times': {}}
            logger.info("Cache cleared")
    
    def get_cache_stats(self) -> dict:
        """캐시 통계 반환"""
        return {
            'total_files': len(self.cache_info['files']),
            'total_size_mb': self.cache_info['total_size'] / 1024 / 1024,
            'max_size_mb': self.max_cache_size_bytes / 1024 / 1024,
            'usage_percent': (self.cache_info['total_size'] / self.max_cache_size_bytes) * 100
        }
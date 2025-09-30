"""
Data labels and constants for the trading system
"""


class DataLabels:
    """Standard column names for data access"""

    # OHLCV columns
    OPEN = 'open'
    HIGH = 'high'
    LOW = 'low'
    CLOSE = 'close'
    VOLUME = 'volume'
    QUOTE_VOLUME = 'quote_volume'

    # Time columns
    OPEN_TIME = 'open_time'
    CLOSE_TIME = 'close_time'

    # Trade data
    COUNT = 'count'
    TAKER_BUY_VOLUME = 'taker_buy_volume'
    TAKER_BUY_QUOTE_VOLUME = 'taker_buy_quote_volume'

    # Premium/Mark/Index
    PREMIUM_INDEX_CLOSE = 'premium_index_close'
    MARK_PRICE_CLOSE = 'mark_price_close'
    INDEX_PRICE_CLOSE = 'index_price_close'

    # Funding rate
    FUNDING_RATE = 'funding_rate'
    CALC_TIME = 'calc_time'
    FUNDING_INTERVAL_HOURS = 'funding_interval_hours'

    # Symbol
    SYMBOL = 'symbol'


# Volume thresholds (in USDT)
TEN_MILLION = 1e7
HUNDRED_MILLION = 1e8
BILLION = 1e9

# Common volume thresholds
MIN_DAILY_VOLUME = TEN_MILLION
MIN_WEEKLY_VOLUME = HUNDRED_MILLION / 7  # ~14M per day
INSTITUTIONAL_THRESHOLD = HUNDRED_MILLION

# Liquidity filters
MIN_ADV_THRESHOLD = TEN_MILLION  # Average Daily Volume threshold
MIN_QUOTE_VOLUME_1H = 100_000  # Minimum hourly quote volume

# Cost parameters
DEFAULT_MAKER_FEE = 0.0002  # 0.02%
DEFAULT_TAKER_FEE = 0.0005  # 0.05%
DEFAULT_SLIPPAGE_BPS = 5  # 0.05%

# Risk parameters
MAX_POSITION_PCT = 0.10  # Maximum 10% per position
DEFAULT_GROSS_EXPOSURE = 2.0  # 2x gross exposure (1x long, 1x short)
MAX_LEVERAGE = 5.0  # Maximum leverage allowed

# Time constants
HOURS_PER_DAY = 24
HOURS_PER_WEEK = 168
HOURS_PER_MONTH = 720  # 30 days
HOURS_PER_YEAR = 8760

# Lookback periods (in hours)
SHORT_LOOKBACK = 24  # 1 day
MEDIUM_LOOKBACK = 168  # 7 days
LONG_LOOKBACK = 720  # 30 days

# Rolling window periods
VOLATILITY_WINDOW = 480  # 20 days for volatility calculation
CORRELATION_WINDOW = 720  # 30 days for correlation
FUNDING_WINDOW = 168  # 7 days for funding rate average

# Normalization parameters
WINSORIZE_CAP = 3.0  # Cap z-scores at ±3
SMOOTHING_SPAN = 24  # Default EWM smoothing span

# Universe filters
MIN_LISTING_DAYS = 30  # Minimum days since listing
MIN_DATA_COVERAGE = 0.8  # Minimum 80% data availability
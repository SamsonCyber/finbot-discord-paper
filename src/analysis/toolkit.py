"""
Finance Data Toolkit facade — stable import path for agent tools.

Implementation lives in domain modules:
  yf_common, ohlcv_data, technicals_data, fundamentals_data,
  news, options_data, macro_context, dossier_data.
"""
from __future__ import annotations

from src.analysis.dossier_data import (  # noqa: F401
    get_analysis_data_as_of,
    get_analyst_ratings,
    get_full_analysis_data,
)
from src.analysis.fundamentals_data import (  # noqa: F401
    get_customer_concentration,
    get_fundamentals,
)
from src.analysis.macro_context import get_macro_context  # noqa: F401
from src.analysis.news import (  # noqa: F401
    get_news,
    normalize_yfinance_news_item,
)
from src.analysis.ohlcv_data import (  # noqa: F401
    _find_levels,
    get_ohlcv,
    normalize_sr_levels,
    rank_levels_nearest,
)
from src.analysis.options_data import get_options_summary  # noqa: F401
from src.analysis.technicals_data import get_technicals  # noqa: F401
from src.analysis.yf_common import (  # noqa: F401
    _get_history,
    _get_ticker_info,
    _resolve_cik_light,
    _us_equity_session,
    clear_history_cache,
    clear_info_cache,
    get_session_aware_quote,
    history_cache_stats,
)

__all__ = [
    "_find_levels",
    "_get_history",
    "_get_ticker_info",
    "_resolve_cik_light",
    "_us_equity_session",
    "clear_history_cache",
    "clear_info_cache",
    "get_analysis_data_as_of",
    "get_analyst_ratings",
    "get_customer_concentration",
    "get_full_analysis_data",
    "get_fundamentals",
    "get_macro_context",
    "get_news",
    "get_ohlcv",
    "get_options_summary",
    "get_session_aware_quote",
    "get_technicals",
    "history_cache_stats",
    "normalize_sr_levels",
    "normalize_yfinance_news_item",
    "rank_levels_nearest",
]

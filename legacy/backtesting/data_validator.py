"""
Data Cross-Validator — Detects Alpaca feed issues using yfinance as a second source.

Answers: "Is my data source reliable right now?"

Compares Alpaca bars against yfinance for the same symbol and timeframe.
Flags: missing bars, price divergence, volume anomalies, stale data.

This is NOT a replacement for Alpaca — yfinance is delayed and lower-quality.
It's a sanity check: if the two sources disagree by more than noise, something
is wrong with one of them (usually Alpaca had a feed drop or bad tick).
"""

import logging
import time
import numpy as np
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict
from datetime import datetime, timedelta

log = logging.getLogger(__name__)


@dataclass
class DataAlert:
    """A single data quality issue."""
    severity: str           # "critical", "warning", "info"
    category: str           # "missing_bars", "price_divergence", "volume_anomaly", "stale"
    message: str
    timestamp: str = ""
    details: dict = field(default_factory=dict)


@dataclass
class ValidationResult:
    """Result of cross-validating two data sources."""
    symbol: str
    primary_source: str = "alpaca"
    validation_source: str = "yfinance"
    primary_bars: int = 0
    validation_bars: int = 0
    matched_bars: int = 0
    # Quality scores (0-1, higher = better)
    price_agreement: float = 1.0      # % of bars where close prices agree within tolerance
    volume_correlation: float = 1.0    # Pearson correlation of volume series
    coverage_ratio: float = 1.0        # How many primary bars have a validation match
    # Alerts
    alerts: List[DataAlert] = field(default_factory=list)
    # Overall
    healthy: bool = True
    timestamp: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


def cross_validate_bars(
    primary_bars: list,
    validation_bars: list,
    symbol: str = "",
    price_tolerance_pct: float = 0.5,
    volume_tolerance_pct: float = 50.0,
    max_gap_bars: int = 3,
) -> ValidationResult:
    """
    Compare two bar series from different sources.

    Args:
        primary_bars: Bars from Alpaca (list of Bar or dicts with timestamp, close, volume)
        validation_bars: Bars from yfinance
        symbol: Ticker symbol for reporting
        price_tolerance_pct: Max acceptable price divergence (%)
        volume_tolerance_pct: Max acceptable volume divergence (%)
        max_gap_bars: Flag alert if more than N consecutive bars missing

    Returns:
        ValidationResult with quality scores and alerts
    """
    result = ValidationResult(
        symbol=symbol,
        primary_bars=len(primary_bars),
        validation_bars=len(validation_bars),
        timestamp=datetime.now().isoformat(),
    )

    if not primary_bars or not validation_bars:
        result.healthy = False
        result.alerts.append(DataAlert(
            severity="critical",
            category="missing_bars",
            message=f"No data from {'primary' if not primary_bars else 'validation'} source",
        ))
        return result

    # Index validation bars by timestamp (minute-level matching)
    def _ts_key(bar):
        ts = bar.timestamp if hasattr(bar, 'timestamp') else bar.get('timestamp', '')
        # Normalize to minute: "2026-03-24T10:30:00" → "2026-03-24T10:30"
        return ts[:16]

    def _close(bar):
        return bar.close if hasattr(bar, 'close') else bar.get('close', 0)

    def _volume(bar):
        return bar.volume if hasattr(bar, 'volume') else bar.get('volume', 0)

    val_index = {}
    for b in validation_bars:
        key = _ts_key(b)
        val_index[key] = b

    # Match bars and compare
    matched = 0
    price_matches = 0
    price_diffs = []
    primary_volumes = []
    validation_volumes = []
    consecutive_missing = 0
    max_consecutive_missing = 0

    for bar in primary_bars:
        key = _ts_key(bar)
        val_bar = val_index.get(key)

        if val_bar is None:
            consecutive_missing += 1
            max_consecutive_missing = max(max_consecutive_missing, consecutive_missing)
            continue

        consecutive_missing = 0
        matched += 1

        p_close = _close(bar)
        v_close = _close(val_bar)
        p_vol = _volume(bar)
        v_vol = _volume(val_bar)

        if p_close > 0 and v_close > 0:
            diff_pct = abs(p_close - v_close) / p_close * 100
            price_diffs.append(diff_pct)
            if diff_pct <= price_tolerance_pct:
                price_matches += 1

        if p_vol > 0 and v_vol > 0:
            primary_volumes.append(p_vol)
            validation_volumes.append(v_vol)

    result.matched_bars = matched
    result.coverage_ratio = matched / max(len(primary_bars), 1)

    # Price agreement
    if price_diffs:
        result.price_agreement = price_matches / len(price_diffs)
        avg_diff = np.mean(price_diffs)
        max_diff = np.max(price_diffs)

        if max_diff > 2.0:
            result.alerts.append(DataAlert(
                severity="critical",
                category="price_divergence",
                message=f"Price divergence >2% detected (max {max_diff:.2f}%)",
                details={"max_diff_pct": round(max_diff, 3), "avg_diff_pct": round(avg_diff, 4)},
            ))
        elif max_diff > price_tolerance_pct:
            result.alerts.append(DataAlert(
                severity="warning",
                category="price_divergence",
                message=f"Price divergence detected (max {max_diff:.2f}%, avg {avg_diff:.3f}%)",
                details={"max_diff_pct": round(max_diff, 3), "avg_diff_pct": round(avg_diff, 4)},
            ))

    # Volume correlation
    if len(primary_volumes) > 10:
        try:
            corr = np.corrcoef(primary_volumes, validation_volumes)[0, 1]
            result.volume_correlation = float(corr) if not np.isnan(corr) else 0.0
            if corr < 0.8:
                result.alerts.append(DataAlert(
                    severity="warning",
                    category="volume_anomaly",
                    message=f"Low volume correlation ({corr:.2f}) between sources",
                    details={"correlation": round(corr, 3)},
                ))
        except Exception:
            result.volume_correlation = 0.0

    # Coverage
    if result.coverage_ratio < 0.8:
        result.alerts.append(DataAlert(
            severity="warning",
            category="missing_bars",
            message=f"Only {result.coverage_ratio:.0%} of primary bars matched validation source",
            details={"matched": matched, "total": len(primary_bars)},
        ))

    # Consecutive gaps
    if max_consecutive_missing > max_gap_bars:
        result.alerts.append(DataAlert(
            severity="warning" if max_consecutive_missing < 10 else "critical",
            category="missing_bars",
            message=f"{max_consecutive_missing} consecutive bars missing from validation source",
            details={"max_gap": max_consecutive_missing},
        ))

    # Staleness check — is the most recent primary bar old?
    if primary_bars:
        last_ts = _ts_key(primary_bars[-1])
        try:
            last_dt = datetime.fromisoformat(last_ts.replace('T', ' '))
            age_minutes = (datetime.now() - last_dt).total_seconds() / 60
            if age_minutes > 30:
                result.alerts.append(DataAlert(
                    severity="warning" if age_minutes < 120 else "critical",
                    category="stale",
                    message=f"Most recent bar is {age_minutes:.0f} minutes old",
                    details={"age_minutes": round(age_minutes, 1)},
                ))
        except Exception:
            pass

    # Overall health
    critical_alerts = [a for a in result.alerts if a.severity == "critical"]
    result.healthy = len(critical_alerts) == 0 and result.price_agreement > 0.95

    return result


def fetch_and_validate(
    symbol: str,
    start: str,
    end: str,
    resolution: str = "1h",
) -> ValidationResult:
    """
    Fetch data from both Alpaca and yfinance, then cross-validate.

    This is the one-call entry point for data validation.
    """
    from .data_fetcher import fetch_bars, Bar

    # Fetch from primary (Alpaca → yfinance fallback chain)
    primary = fetch_bars(symbol, start, end, resolution)

    # Fetch from validation source (always yfinance, bypassing Alpaca)
    validation = _fetch_yfinance_bars(symbol, start, end, resolution)

    return cross_validate_bars(primary, validation, symbol)


def _fetch_yfinance_bars(symbol: str, start: str, end: str, resolution: str) -> list:
    """Fetch bars directly from yfinance (bypassing Alpaca)."""
    try:
        import yfinance as yf
        from .data_fetcher import Bar

        interval_map = {
            '1m': '1m', '2m': '2m', '1h': '1h', '1d': '1d',
        }
        yf_interval = interval_map.get(resolution, '1h')

        df = yf.download(
            symbol, start=start, end=end,
            interval=yf_interval, progress=False,
        )
        if df is None or df.empty:
            return []

        bars = []
        for idx, row in df.iterrows():
            ts = idx.isoformat() if hasattr(idx, 'isoformat') else str(idx)
            bars.append(Bar(
                timestamp=ts,
                open=float(row.get('Open', 0)),
                high=float(row.get('High', 0)),
                low=float(row.get('Low', 0)),
                close=float(row.get('Close', 0)),
                volume=float(row.get('Volume', 0)),
            ))
        return bars
    except Exception as e:
        log.warning("yfinance validation fetch failed for %s: %s", symbol, e)
        return []

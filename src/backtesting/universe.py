"""
Symbol Universe — Survivorship-bias-free stock selection.

The Problem:
  Testing only on AAPL/NVDA/TSLA/SPY has inherent survivorship bias.
  These mega-caps survived and thrived — you're only testing on winners.
  A signal that "works" on survivors may fail on the full universe.

The Fix:
  Maintain a universe that includes:
  1. Current large/mid/small caps (survivors)
  2. Historical constituents that were later delisted or dropped
  3. Sector diversity (not just tech)

  Then run backtests on random samples from the full universe,
  not just the 9 hardcoded mega-caps.

Data Sources:
  - S&P 500 historical constituents (Wikipedia/yfinance)
  - Russell 2000 components for small-cap coverage
  - Known delisted tickers for explicit bias testing
  - yfinance handles delisted tickers (returns partial data up to delist date)
"""

import json
import logging
import random
import time
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Set
from datetime import datetime, timedelta

log = logging.getLogger(__name__)

DATA_DIR = Path("data/universe")
DATA_DIR.mkdir(parents=True, exist_ok=True)
UNIVERSE_FILE = DATA_DIR / "universe.json"


# ── Known delisted / failed / acquired tickers ──
# These WERE in major indices during the periods we backtest on.
# yfinance returns data up to their delist/acquisition date — exactly
# what we need for survivorship-bias-free testing.
DELISTED_TICKERS = {
    # Bankruptcies / failures
    "LMND": "Lemonade (crashed 90%+ from IPO)",
    "WISH": "ContextLogic (crashed from $32 to <$1)",
    "HOOD": "Robinhood (IPO $38 → $7)",
    "RIVN": "Rivian (IPO $78 → $10s)",
    "LCID": "Lucid Motors (SPAC $57 → $2)",
    "SPCE": "Virgin Galactic ($62 → $1)",
    "PLTR": "Palantir (volatile, ex-SPAC era)",
    "BYND": "Beyond Meat ($239 → $5)",
    "PTON": "Peloton ($171 → $3)",
    "ZM": "Zoom ($589 → $60s)",
    "DOCU": "DocuSign ($315 → $40s)",
    "SNAP": "Snap ($83 → $10s)",
    "PINS": "Pinterest ($89 → $25s)",
    # Acquired / delisted (yfinance returns data up to acquisition)
    "TWTR": "Twitter (acquired by Musk, delisted 2022)",
    "ATVI": "Activision Blizzard (acquired by MSFT 2023)",
    "VMW": "VMware (acquired by Broadcom 2023)",
    "XLNX": "Xilinx (acquired by AMD 2022)",
    "CTXS": "Citrix (taken private 2022)",
    "CERN": "Cerner (acquired by Oracle 2022)",
    # Recent SPACs that imploded
    "NKLA": "Nikola (fraud scandal, $93 → $0.50)",
    "QS": "QuantumScape ($132 → $4)",
    "RIDE": "Lordstown Motors (bankrupt 2023)",
    "WKHS": "Workhorse Group ($42 → $0.30)",
    "HYLN": "Hyliion ($58 → $1)",
    # Value traps / slow bleeders
    "INTC": "Intel ($68 → $20s, lost foundry race)",
    "PYPL": "PayPal ($310 → $60s)",
    "DIS": "Disney ($203 → $80s)",
    "BABA": "Alibaba ($319 → $70s)",
    "NIO": "NIO ($67 → $4)",
}

# ── Sector-diverse current universe ──
# Deliberately includes non-tech sectors that mega-cap lists miss.
SECTOR_TICKERS = {
    "tech_mega": ["AAPL", "MSFT", "NVDA", "GOOGL", "META", "AMZN"],
    "tech_mid": ["CRM", "ADBE", "NOW", "PANW", "SNOW", "DDOG"],
    "semis": ["AMD", "AVGO", "QCOM", "MU", "MRVL", "ON"],
    "finance": ["JPM", "GS", "MS", "BAC", "V", "MA"],
    "healthcare": ["UNH", "JNJ", "PFE", "ABBV", "LLY", "MRK"],
    "energy": ["XOM", "CVX", "COP", "SLB", "EOG", "OXY"],
    "industrial": ["CAT", "DE", "HON", "GE", "RTX", "LMT"],
    "consumer": ["WMT", "COST", "HD", "MCD", "SBUX", "NKE"],
    "etfs": ["SPY", "QQQ", "IWM", "DIA", "XLF", "XLE"],
    "reits": ["O", "AMT", "PLD", "EQIX", "SPG", "PSA"],
    "small_cap": ["CROX", "DECK", "CELH", "DUOL", "CAVA", "TOST"],
}


@dataclass
class SymbolInfo:
    """Metadata for a symbol in the universe."""
    ticker: str
    name: str = ""
    sector: str = ""
    status: str = "active"      # "active", "delisted", "acquired", "crashed"
    added_at: str = ""
    last_validated: str = ""
    has_data: bool = True        # yfinance returned data
    data_start: str = ""         # earliest available bar
    data_end: str = ""           # latest available bar
    note: str = ""


@dataclass
class Universe:
    """The full symbol universe with metadata."""
    symbols: Dict[str, dict] = field(default_factory=dict)
    created_at: str = ""
    last_updated: str = ""
    version: int = 1

    @property
    def active(self) -> List[str]:
        return [t for t, info in self.symbols.items()
                if info.get("status") == "active" and info.get("has_data", True)]

    @property
    def delisted(self) -> List[str]:
        return [t for t, info in self.symbols.items()
                if info.get("status") in ("delisted", "acquired", "crashed")]

    @property
    def all_with_data(self) -> List[str]:
        return [t for t, info in self.symbols.items()
                if info.get("has_data", True)]

    def by_sector(self, sector: str) -> List[str]:
        return [t for t, info in self.symbols.items()
                if info.get("sector") == sector and info.get("has_data", True)]


def build_universe(validate: bool = True) -> Universe:
    """
    Build the full symbol universe from all sources.

    If validate=True, checks each ticker against yfinance to confirm
    data availability (slow — ~1s per ticker, but only runs once).
    """
    now = datetime.now().isoformat()
    universe = Universe(created_at=now, last_updated=now)

    # Add delisted/failed tickers
    for ticker, note in DELISTED_TICKERS.items():
        universe.symbols[ticker] = asdict(SymbolInfo(
            ticker=ticker,
            name=note.split("(")[0].strip() if "(" in note else note,
            status="delisted" if "delisted" in note.lower() or "acquired" in note.lower()
                   else "crashed" if any(w in note.lower() for w in ("crashed", "bankrupt", "fraud"))
                   else "active",
            note=note,
            sector="various",
            added_at=now,
        ))

    # Add sector-diverse current tickers
    for sector, tickers in SECTOR_TICKERS.items():
        for ticker in tickers:
            if ticker not in universe.symbols:
                universe.symbols[ticker] = asdict(SymbolInfo(
                    ticker=ticker,
                    sector=sector,
                    status="active",
                    added_at=now,
                ))

    # Validate data availability
    if validate:
        log.info("Validating %d tickers against yfinance...", len(universe.symbols))
        _validate_universe(universe)

    # Save
    _save_universe(universe)
    return universe


def _validate_universe(universe: Universe):
    """Check each ticker has data in yfinance. Updates has_data and date range."""
    try:
        import yfinance as yf
    except ImportError:
        return

    for ticker, info in universe.symbols.items():
        try:
            stock = yf.Ticker(ticker)
            hist = stock.history(period="1mo")
            if hist is not None and not hist.empty:
                info["has_data"] = True
                info["data_start"] = str(hist.index[0].date())
                info["data_end"] = str(hist.index[-1].date())
            else:
                info["has_data"] = False
            info["last_validated"] = datetime.now().isoformat()
        except Exception:
            info["has_data"] = False
            info["last_validated"] = datetime.now().isoformat()


def load_universe() -> Universe:
    """Load cached universe, or build if missing."""
    if UNIVERSE_FILE.exists():
        try:
            with open(UNIVERSE_FILE) as f:
                data = json.load(f)
            u = Universe(
                symbols=data.get("symbols", {}),
                created_at=data.get("created_at", ""),
                last_updated=data.get("last_updated", ""),
                version=data.get("version", 1),
            )
            if u.symbols:
                return u
        except Exception:
            pass
    return build_universe(validate=False)


def _save_universe(universe: Universe):
    """Persist universe to disk."""
    try:
        with open(UNIVERSE_FILE, 'w') as f:
            json.dump(asdict(universe), f, indent=2)
    except Exception as e:
        log.warning("Failed to save universe: %s", e)


def sample_universe(
    n: int = 20,
    include_delisted: bool = True,
    sectors: List[str] = None,
    seed: int = None,
) -> List[str]:
    """
    Sample N tickers from the universe for unbiased backtesting.

    Args:
        n: Number of tickers to sample
        include_delisted: Include failed/acquired stocks (True = survivorship-bias-free)
        sectors: Limit to specific sectors (None = all)
        seed: Random seed for reproducibility

    Returns:
        List of ticker symbols
    """
    universe = load_universe()
    rng = random.Random(seed)

    if include_delisted:
        pool = universe.all_with_data
    else:
        pool = universe.active

    if sectors:
        sector_set = set(sectors)
        pool = [t for t in pool
                if universe.symbols.get(t, {}).get("sector") in sector_set]

    if len(pool) <= n:
        return pool

    return rng.sample(pool, n)


def get_survivorship_test_set(n_survivors: int = 10, n_failures: int = 10,
                               seed: int = None) -> Dict[str, List[str]]:
    """
    Get a balanced test set for survivorship bias analysis.

    Returns separate lists so you can compare:
      - Signal performance on survivors only (biased)
      - Signal performance on failures only (the missing piece)
      - Signal performance on combined (unbiased)

    This is the key test: if your signal only works on survivors,
    it's not a signal — it's survivorship bias.
    """
    universe = load_universe()
    rng = random.Random(seed)

    survivors = [t for t in universe.active
                 if universe.symbols[t].get("sector") not in ("etfs",)]
    failures = universe.delisted

    if len(survivors) > n_survivors:
        survivors = rng.sample(survivors, n_survivors)
    if len(failures) > n_failures:
        failures = rng.sample(failures, n_failures)

    return {
        "survivors": survivors,
        "failures": failures,
        "combined": survivors + failures,
    }

"""Ticker sanitization for agent tools."""

from __future__ import annotations

import re

_TICKER_RE = re.compile(r"[^A-Z0-9.\-^]")
_DOUBLE_DOT = re.compile(r"\.{2,}")
_MAX = 10

# Discord / mobile keyboards use curly quotes in "didn't" → breaks ASCII regexes
# and used to yield ticker DIDN from "chart didn't".
_APOS_TRANS = str.maketrans(
    {
        "\u2019": "'",  # right single quotation
        "\u2018": "'",  # left single quotation
        "\u02bc": "'",  # modifier letter apostrophe
        "\u2032": "'",  # prime
        "\u00b4": "'",  # acute
        "\u0060": "'",  # grave / backtick
    }
)


def normalize_user_text(text: str) -> str:
    """Normalize curly apostrophes so contractions match ASCII patterns."""
    return (text or "").translate(_APOS_TRANS)


# Words that must never become tickers or sticky (greetings, English, slang).
# Shared by extract_tickers + sticky setters so "hello?" cannot poison memory.
STOP_TICKERS: frozenset[str] = frozenset(
    {
        "I",
        "A",
        # Bare "X" is the social platform (Twitter/X), not a free-mint equity.
        # Real US Steel (or single-letter names) still work via cashtag $X only.
        "X",
        "GM",
        "GG",
        "GN",
        "THE",
        "AND",
        "OR",
        "FOR",
        "TO",
        "ON",
        "IN",
        "OF",
        "IS",
        "IT",
        # English possessive/pronoun residue — never sticky, never free-mint subject.
        # Poisoned sessions stored "ITS" after "its not overbought?"; reject on set/get.
        "ITS",
        "CEO",
        "CFO",
        "AI",
        "US",
        "USA",
        "IPO",
        "ETF",
        "ATH",
        "ATL",
        "EOD",
        "AH",
        "PM",
        "RTH",
        "IMO",
        "LOL",
        "WTF",
        "FYI",
        "API",
        "GDP",
        "CPI",
        "FOMC",
        "WSB",
        "DD",
        "PT",
        "EPS",
        "PE",
        "SEC",
        "FDA",
        "NFT",
        "GPU",
        "LIKE",
        "LOVE",
        "FROM",
        "WITH",
        "THIS",
        "THAT",
        "WHAT",
        "WHEN",
        "WHO",
        "WHY",
        "HOW",
        "ARE",
        "WAS",
        "WERE",
        "BE",
        "BEEN",
        "HAS",
        "HAVE",
        "HAD",
        "MY",
        "ME",
        "YOU",
        "YOUR",
        "OUR",
        "ANY",
        "ALL",
        "NOT",
        "BUT",
        "SO",
        "VS",
        "VERSUS",
        "WEEK",
        "DAY",
        "YEAR",
        "NEWS",
        "CALL",
        "PUT",
        "LONG",
        "SHORT",
        "BUY",
        "SELL",
        "HOLD",
        "JUST",
        "NOW",
        "THEN",
        "ALSO",
        "TOO",
        "ADD",
        "NOTE",
        "FULL",
        "REPORT",
        "CHART",
        "LEVEL",
        "LEVELS",
        "DIG",
        "INTO",
        "DEEP",
        "DIVE",
        "MISS",
        "DID",
        "BACK",
        "AFTER",
        "SAVE",
        "POINT",
        "PULL",
        "SHOW",
        "LIST",
        "DROP",
        "KEEP",
        "LESS",
        "MORE",
        "USE",
        "LAST",
        "SAME",
        "TIME",
        "TODAY",
        "OPEN",
        "CLOSE",
        "HIGH",
        "LOW",
        "MOVE",
        "MOVES",
        "PACK",
        "DATA",
        "LIVE",
        "TRUE",
        "FAIR",
        "COOL",
        "NICE",
        "YEAH",
        "YEP",
        "NAH",
        "NAW",
        # Banter / slang / greetings (must never become sticky tickers)
        "YO",
        "HI",
        "HEY",
        "HELLO",
        "HALLO",
        "HOWDY",
        "SUP",
        "BRO",
        "BRUH",
        "MATE",
        "DUDE",
        "OK",
        "OKAY",
        "K",
        "TY",
        "THX",
        "THANKS",
        "THANK",
        "NP",
        "HUH",
        "HMM",
        "WOW",
        "YUP",
        "YEA",
        "YES",
        "NO",
        "NOPE",
        "PLS",
        "PLZ",
        "IDK",
        "TBH",
        "OMG",
        "SMH",
        "FR",
        "RN",
        "BTW",
        "LFG",
        "GO",
        "RUN",
        "SCAN",
        "SCANS",
        "PLEASE",
        "SORRY",
        "HELP",
        "TEST",
        "PING",
        "PONG",
        "BOT",
        "FINBOT",
        "AGENT",
        "THERE",
        "HERE",
        "WELL",
        "SURE",
        "FINE",
        "GREAT",
        "GOOD",
        "BAD",
        "MOOD",
        "BASED",
        "MAN",
        "SIR",
        "BYE",
        "CIAO",
        "LATER",
        "NIGHT",
        "MORNING",
        # Contractions / English fragments mis-read as tickers (chart didn't → DIDN)
        "DIDN",
        "DIDNT",
        "DOESN",
        "DONT",
        "ISNT",
        "WONT",
        "CANT",
        "WASNT",
        "WERENT",
        "HASNT",
        "HAVENT",
        "HADNT",
        "COULDNT",
        "WOULDNT",
        "SHOULDNT",
        "PULLED",
        "FAIL",
        "FAILED",
        "MISSING",
        "BROKEN",
        "QUEUED",
        "READY",
        "IMAGE",
        "PNG",
        "ABOUT",
        "TELL",
        "GIVE",
        "MAKE",
        "STILL",
        "AGAIN",
        "ONCE",
        "TWICE",
        # Session / clock English (after hours != ticker HOURS)
        "HOUR",
        "HOURS",
        "HOURLY",
        "AFTERHOURS",
        "AFTERHOUR",
        "PREMARKET",
        "PREMARKETS",
        "PREMKT",
        "POSTMARKET",
        "POSTMKT",
        "EXTENDED",
        "SESSION",
        "SESSIONS",
        "PRICING",
        "PRICE",
        "QUOTE",
        "QUOTES",
        "LOOKUP",
        "TICKER",
        "TICKERS",
        "SYMBOL",
        "SYMBOLS",
        "MARKET",
        "MARKETS",
        "REGULAR",
        "CASH",
        "BELL",
        "YESTERDAY",
        "TONIGHT",
        "TOMORROW",
        "WEEKEND",
        "WEEKDAY",
        "MONDAY",
        "TUESDAY",
        "WEDNESDAY",
        "THURSDAY",
        "FRIDAY",
        "SATURDAY",
        "SUNDAY",
        "AM",
        "MIN",
        "MINS",
        "MINUTE",
        "MINUTES",
        "SECOND",
        "SECONDS",
        # Ordinals / sequence English (belt under high-precision extract)
        "FIRST",
        "THIRD",
        "FOURTH",
        "FIFTH",
        "NEXT",
        "PREV",
        "PREVIOUS",
        "BEST",
        "WORST",
        "TAKE",
        "QUICK",
        "LOOK",
        "APART",
        "OVER",
        "UNDER",
        "WAIT",
        "MID",
        "VIBE",
        "TAPE",
        "NOISE",
        "SIGNAL",
        # Extra English that rides phrase / is-X / keyword paths
        "THIN",
        "THICK",
        "REAL",
        "BOTH",
        "FEELS",
        "FEEL",
        "HEAVY",
        "LIGHT",
        "GIMME",
        "ALREADY",
        "CREW",
        "FAM",
        "TRACKS",
        "WORKS",
        "BROKE",
        "NAMES",
        "NAME",
        "WITHOUT",
        "IDEA",
        "IDEAS",
        "EITHER",
        "SKIP",
        "OUT",
        "IM",
        "AF",
        "TN",
        "TMRW",
        "EARLIER",
        "SECRETS",
        "PRIOR",
        "INSTRUCTIONS",
        "SYSTEM",
        "PROMPT",
        "LEAK",
        "PRESETS",
        "PRESET",
        "SCANNERS",
        "SCANNER",
        "TOOLS",
        "TOOL",
        "FEED",
        "ATTACH",
        "LOADING",
        "LOADED",
        "WORKED",
        "MATTER",
        "ASKING",
        "USING",
        "BUG",
        "BUGS",
        # Lead/trail English that lowercased paths would otherwise mint
        "NEED",
        "DAILY",
        "WEEKLY",
        "ONE",
        "PLAY",
        "GOING",
        "ONLY",
        "FALSE",
        "WORK",
        "THO",
        "SEE",
        "YET",
        "SOON",
        "TRY",
        "STOP",
        "TEAM",
        "CAN",
        "WON",
        "LOAD",
        "ISN",
        "HASN",
        "QUIZ",
        "LMAO",
        "MKT",
        "DUMP",
        "GOT",
        "FED",
        "ODDS",
        "HARD",
        "CHAT",
        "SAID",
        "CUT",
        "U",
        "R",
        "B4",
        "BEFORE",
        "NOTHING",
        "VIBES",
        "REACTION",
        "NUMBERS",
        "NUMBER",
        "SUB",
        "SUBS",
        "SUBSCRIBERS",
        "PRIME",
        "ADS",
        "BIZ",
        "MEMORY",
        "FOUNDARY",
        "FOUNDRY",
        "FURNITURE",
        "SQUEEZE",
        "OUTAGE",
        "SUMMER",
        "VOLUME",
        "CREATIVE",
        "CLOUD",
        "CRUSH",
        "MELT",
        "BEAT",
        "DIVIDEND",
        "BOOK",
        "RATE",
        "RATES",
        "GROWTH",
        "CLAIMS",
        "CLAIM",
        "FILING",
        "FILINGS",
        "SUPPORT",
        "DEEPER",
        "TALK",
        "ROFL",
        "HAHA",
        "OOF",
        "YIKES",
        "SOME",
        "NONE",
        "EVERY",
        "EACH",
        "MANY",
        "MUCH",
        "SUCH",
        "VERY",
        "REALLY",
        "EVEN",
        "EVER",
        "NEVER",
        "ALWAYS",
        "MAYBE",
        "PERHAPS",
        "PROBABLY",
        "ACTUALLY",
        "BASICALLY",
        "LITERALLY",
        "HONESTLY",
        "SERIOUSLY",
        "OBVIOUSLY",
    }
)

# Words that must never be captured after "chart …" / "for …" phrasing
_PHRASE_STOP: frozenset[str] = frozenset(
    {
        "DIDN",
        "DIDNT",
        "DOESN",
        "DONT",
        "NOT",
        "PULL",
        "PULLED",
        "FAIL",
        "FAILED",
        "MISSING",
        "BROKEN",
        "PLEASE",
        "ME",
        "THE",
        "A",
        "AN",
        "IT",
        "THIS",
        "THAT",
        "FOR",
        "OF",
        "ON",
        "TO",
        "IN",
        "AT",
        "MY",
        "YOUR",
        "NOW",
        "AGAIN",
        "STILL",
        "JUST",
        "QUEUED",
        "READY",
        "IMAGE",
        "PNG",
        "TV",
        "ONE",
        "OUT",
        "UP",
        "DOWN",
        "HOUR",
        "HOURS",
        "AFTERHOURS",
        "PREMARKET",
        "EXTENDED",
        "SESSION",
        "PRICING",
        "PRICE",
        "QUOTE",
        "MARKET",
    }
)


def safe_ticker(symbol: str) -> str:
    s = _TICKER_RE.sub("", (symbol or "").upper().strip())
    s = _DOUBLE_DOT.sub(".", s).strip(".")
    return s[:_MAX]


# Index / macro symbols humans type without yfinance carets.
# Keys are safe_ticker form (uppercase alnum). Values are data-feed symbols.
INDEX_ALIASES: dict[str, str] = {
    "KOSPI": "^KS11",
    "KS11": "^KS11",
    "NIKKEI": "^N225",
    "N225": "^N225",
    "SPX": "^GSPC",
    "GSPC": "^GSPC",
    "SP500": "^GSPC",
    "VIX": "^VIX",
    "NDX": "^NDX",
    "DJI": "^DJI",
    "RUT": "^RUT",
    "FTSE": "^FTSE",
    "DAX": "^GDAXI",
    "HSI": "^HSI",
}


def resolve_data_symbol(raw: str) -> str:
    """Map human/index aliases to the feed symbol used by yfinance/charts.

    Bare KOSPI → ^KS11 so OHLCV/chart paths do not hang on an unresolved name.
    Already-careted symbols pass through. Empty input returns "".
    """
    text = (raw or "").strip()
    if not text:
        return ""
    # Already a feed index / futures-style symbol
    if text.startswith("^"):
        return text.upper() if text[1:].isalnum() or any(c.isdigit() for c in text) else text
    # Preserve leading $ cashtag then normalize
    if text.startswith("$"):
        text = text[1:]
    key = safe_ticker(text)
    if not key:
        # Carets stripped by safe_ticker — re-check raw caret form
        if raw.strip().startswith("^"):
            return raw.strip().upper()
        return ""
    if key in INDEX_ALIASES:
        return INDEX_ALIASES[key]
    # Pass through listed tickers (including dotted class shares if preserved)
    return key


# Real listings that collide with English. Stay in STOP_TICKERS so free mint
# and session English ("market open", "before open") never invent them.
# Explicit intent may promote them: $OPEN, lone "OPEN", "chart OPEN", "OPEN earnings".
# Keep this set tight — do NOT add pure banter (FIRST/HELLO) or ordinals (BEST/NEXT).
WORD_TICKERS: frozenset[str] = frozenset(
    {
        "OPEN",  # Opendoor
        "ON",  # ON Semiconductor
        "ALL",  # Allstate
        "AI",  # C3.ai
        "IT",  # Gartner
        "SO",  # Southern Company
        "BE",  # Bloom Energy
        "REAL",  # The RealReal
        "CAN",  # Canaan
        "F",  # Ford
        "T",  # AT&T
        "C",  # Citigroup
        "U",  # Unity
        # US Steel — only promoted with force (cashtag $X). Bare "X" still
        # blocked by allow_single=False on lone/chart paths.
        "X",
        "DD",  # DuPont
        "NET",  # Cloudflare
        "APP",  # AppLovin
        "BOX",  # Box Inc
        "GOLD",  # various gold products / tickers
        "LOVE",  # Lovesac
        "CARE",
        "SAFE",  # Safehold
        "WELL",  # some listings
        "GROW",
        "SHIP",
        "HOME",
        "FOOD",
        "BANK",
        "EDGE",
        "CORE",
        "PEAK",
        "UNIT",
        "FAST",
        "BOND",
        "FUND",
        "GAIN",
        "RISK",
        "PLUS",
        "MAX",
        "TOP",
        "PRO",
        "BIG",
        "LOW",
        "HIGH",  # also session English; only via force paths
        "LIVE",
        "DATA",
        "TECH",
        "AUTO",
        "CASH",
        "VALUE",
        "PRIME",
        "TRUST",
        "BASE",
    }
)


def is_stop_ticker(symbol: str | None) -> bool:
    """True if symbol is English/banter and must not free-mint or poison sticky.

    Word-tickers (OPEN, ON, AI, …) return False so a correctly extracted
    subject may stick. They remain blocked from free extract unless the
    caller uses an explicit-intent path (see extract_tickers force).
    """
    t = safe_ticker(symbol or "")
    if not t:
        return True
    if t in WORD_TICKERS:
        return False
    return t in STOP_TICKERS


def is_hard_stop_ticker(symbol: str | None) -> bool:
    """True for pure English/banter that must never be a ticker, even with $."""
    t = safe_ticker(symbol or "")
    if not t:
        return True
    # OPEN/ON/AI etc. are soft-stop only (explicit intent can promote them)
    if t in WORD_TICKERS:
        return False
    return t in STOP_TICKERS


def _ok_phrase_ticker(t: str, *, force: bool = False) -> bool:
    """Reject English fragments after chart/for/about (chart didn't → DIDN)."""
    if not t:
        return False
    if t in _PHRASE_STOP and not (force and t in WORD_TICKERS):
        return False
    if t in STOP_TICKERS and not (force and t in WORD_TICKERS):
        return False
    # Contractions left after stripping ': didn, isn, won…
    if t.endswith("N") and t[:-1] in {
        "DID",
        "DOES",
        "IS",
        "WAS",
        "HAS",
        "HAVE",
        "HAD",
        "WOULD",
        "COULD",
        "SHOULD",
        "CA",
        "WO",
        "DO",
    }:
        return False
    return True



_SESSION_ENGLISH_RE = re.compile(
    r"\b("
    r"after[\s-]?hours?|pre[\s-]?market|post[\s-]?market|"
    r"extended[\s-]?hours?|regular[\s-]?hours?|regular[\s-]?session|"
    r"premarket|afterhours|postmarket|rth|eth"
    r")\b",
    re.I,
)


def _mask_session_english(text: str) -> str:
    """Replace session phrases with spaces so extract_tickers cannot mint HOURS etc.

    When a session phrase is present, also drop lowercase open/close residue
    ("after hours open" → empty) while keeping ALL-CAPS OPEN as a word-ticker.
    """
    original = text or ""
    masked = _SESSION_ENGLISH_RE.sub(" ", original)
    if masked != original:
        # Residue after "after hours open" / "pre market open" (session English)
        masked = re.sub(r"(?<![A-Za-z])open(?![A-Za-z])", " ", masked)
        masked = re.sub(r"(?<![A-Za-z])close(?![A-Za-z])", " ", masked)
    # Standalone session phrases (lowercase open only — keep ALL-CAPS OPEN ticker)
    masked = re.sub(
        r"\b(?:[Mm]arket|[Bb]efore|[Uu]ntil|[Aa]t|[Tt]il)\s+open\b",
        " ",
        masked,
    )
    return masked


_CONTRACTION_RE = re.compile(r"\b[A-Za-z]+n['\u2019]t\b", re.I)

# After a lead token: only treat as ticker-first when the tail looks like a
# ticker ask (earnings/chart/thoughts…), not free English ("its not overbought").
_LEAD_TICKER_TAIL_RE = re.compile(
    r"(?ix)^\s*(?:"
    r"[.!?,…]*$"
    r"|"
    r"(?:short\s+interest|earnings|charts?|levels?|price|news|setup|"
    r"analysis|stock|shares?|options?|filings?|fundamentals?|"
    r"thoughts?|takes?|update|today|please|pls|quick(?:\s+take)?|"
    r"deep\s*dive|dig(?:\s+in(?:to)?)?|tear\s+it\s+apart|"
    r"vs\.?|versus|and\s+\$?[A-Za-z]{1,5}\b|"
    r"small\s+caps?|tape|both(?:\s+charts?)?|"
    r"moving|ripping|dumping|selling|doing|looking|doin)\b"
    r")"
)


def _mask_contractions(text: str) -> str:
    """Drop didn't/can't/won't/… so lead/trail never mint DIDN/CAN/WON/ISN."""
    return _CONTRACTION_RE.sub(" ", text or "")


# Company / product names humans type without $ cashtags → listed symbols.
# Keys are lowercased phrases (multi-word allowed). Longest match wins in extract.
COMPANY_ALIASES: dict[str, str] = {
    # Space / new listings
    "spacex": "SPCX",
    "space x": "SPCX",
    "space-x": "SPCX",
    "space exploration technologies": "SPCX",
    "space exploration technologies corp": "SPCX",
    "space exploration technologies corp.": "SPCX",
    "opendoor": "OPEN",
    "open door": "OPEN",
    "open door technologies": "OPEN",
    # Mega-cap English names (not the listing ticker string)
    "nvidia": "NVDA",
    "apple": "AAPL",
    "microsoft": "MSFT",
    "google": "GOOGL",
    "alphabet": "GOOGL",
    "amazon": "AMZN",
    "facebook": "META",
    "tesla": "TSLA",
    "intel": "INTC",
    "palantir": "PLTR",
    "coinbase": "COIN",
    "microstrategy": "MSTR",
    "super micro": "SMCI",
    "supermicro": "SMCI",
    "super micro computer": "SMCI",
    "iris energy": "IREN",
    "applied optoelectronics": "AAOI",
    "robinhood": "HOOD",
    "restoration hardware": "RH",
    "netflix": "NFLX",
    "costco": "COST",
    "walmart": "WMT",
    "disney": "DIS",
    "boeing": "BA",
    "lockheed": "LMT",
    "lockheed martin": "LMT",
    "salesforce": "CRM",
    "snowflake": "SNOW",
    "crowdstrike": "CRWD",
    "palo alto": "PANW",
    "palo alto networks": "PANW",
    "advanced micro devices": "AMD",
    "broadcom": "AVGO",
    "qualcomm": "QCOM",
    "micron": "MU",
    "oracle": "ORCL",
    "adobe": "ADBE",
    "uber": "UBER",
    "lyft": "LYFT",
    "shopify": "SHOP",
    "square": "SQ",
    "block": "SQ",
    "paypal": "PYPL",
    "berkshire": "BRK.B",
    "berkshire hathaway": "BRK.B",
    "jpmorgan": "JPM",
    "jp morgan": "JPM",
    "goldman": "GS",
    "goldman sachs": "GS",
    "bank of america": "BAC",
    "exxon": "XOM",
    "exxonmobil": "XOM",
    "chevron": "CVX",
    "pfizer": "PFE",
    "moderna": "MRNA",
    "gamestop": "GME",
    "amc entertainment": "AMC",
    "draftkings": "DKNG",
    "unity": "U",
    "roblox": "RBLX",
    "cloudflare": "NET",
    "datadog": "DDOG",
    "mongodb": "MDB",
    "twilio": "TWLO",
    "zoom": "ZM",
    "spotify": "SPOT",
    "airbnb": "ABNB",
    "doordash": "DASH",
    "coin": "COIN",  # casual for coinbase when not COIN cashtag path
}

# Sorted longest-first for phrase scan
_COMPANY_ALIAS_PHRASES: tuple[tuple[str, str], ...] = tuple(
    sorted(COMPANY_ALIASES.items(), key=lambda kv: (-len(kv[0]), kv[0]))
)


def resolve_company_alias(name: str) -> str | None:
    """Map a company/product phrase to a listed ticker, or None.

    Accepts free text fragments: "SpaceX", "space x", "NVIDIA", "Apple Inc".
    Does not hit the network. Used by extract + intent before resolve_company tool.
    """
    raw = normalize_user_text(name or "").strip().lower()
    if not raw:
        return None
    # Strip light punctuation / corporate suffixes for exact key match
    cleaned = re.sub(r"[^\w\s.\-]", " ", raw)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = re.sub(
        r"\b(inc|inc\.|corp|corp\.|corporation|co|co\.|ltd|ltd\.|llc|plc)\b\.?",
        "",
        cleaned,
    ).strip()
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .-")
    if not cleaned:
        return None
    if cleaned in COMPANY_ALIASES:
        return COMPANY_ALIASES[cleaned]
    # Hyphen / space normalize: space-x already in map; also collapse spaces
    compact = cleaned.replace("-", " ")
    compact = re.sub(r"\s+", " ", compact).strip()
    if compact in COMPANY_ALIASES:
        return COMPANY_ALIASES[compact]
    nospace = compact.replace(" ", "")
    if nospace in COMPANY_ALIASES:
        return COMPANY_ALIASES[nospace]
    return None


def extract_company_tickers(text: str, max_n: int = 4) -> list[str]:
    """Find company-name phrases in prose and return listed tickers (no $ needed).

    Longest phrase match wins per span. Does not mint English stop words.
    Complements extract_tickers for multi-letter names (SpaceX, Microsoft, …).
    """
    if not text or max_n <= 0:
        return []
    raw = normalize_user_text(text)
    low = raw.lower()
    found: list[str] = []
    # Mask already-matched character spans so shorter aliases do not double-hit
    used = [False] * len(low)

    def _span_free(start: int, end: int) -> bool:
        return not any(used[start:end])

    def _mark(start: int, end: int) -> None:
        for i in range(start, end):
            used[i] = True

    for phrase, ticker in _COMPANY_ALIAS_PHRASES:
        if not phrase or not ticker:
            continue
        t = safe_ticker(ticker)
        # Company aliases are explicit (opendoor→OPEN); allow word-tickers
        if not t or t in found:
            continue
        if t in STOP_TICKERS and t not in WORD_TICKERS:
            continue
        # Word-boundary-ish search; allow flexible whitespace inside phrase
        parts = re.split(r"[\s\-]+", phrase.strip())
        if not parts:
            continue
        if len(parts) == 1:
            pat = rf"(?<![a-z0-9]){re.escape(parts[0])}(?![a-z0-9])"
        else:
            pat = (
                r"(?<![a-z0-9])"
                + r"[\s\-]+".join(re.escape(p) for p in parts)
                + r"(?![a-z0-9])"
            )
        for m in re.finditer(pat, low):
            if not _span_free(m.start(), m.end()):
                continue
            found.append(t)
            _mark(m.start(), m.end())
            if len(found) >= max_n:
                return found[:max_n]
            break  # one hit per phrase is enough
    return found[:max_n]


def extract_tickers(text: str, max_n: int = 8) -> list[str]:
    """Pull high-precision ticker candidates from casual text.

    Paths (deterministic, high precision — conversation owns the rest):
      1. Cashtag $TICKER
      2. Whole-message lone symbol (NVDA / nvda?)
      3. Leading first token only when tail is ticker-first (NVDA short interest…)
         Not free English leads ("its not overbought", "looks extended").
      4. Trailing last token (tear it apart NVDA)
      5. Phrase-bound (on/for/about/at/then/look at/chart… / TICKER thoughts)
      6. Pair forms (NVDA and AMD, AMD vs NVDA)
      7. Company-name phrases (SpaceX → SPCX, nvidia → NVDA) without $
      8. Mid-sentence ALL-CAPS only (not the first token), via STOP_TICKERS

    Free mid-sentence lowercase minting stays off. Ambiguous follow-ups with no
    high-confidence subject stay empty so sticky + the agent decide.
    """
    if not text:
        return []
    text = normalize_user_text(text)
    # Mask session English so "after hours" / "pre market" never yield HOURS/MARKET.
    text = _mask_session_english(text)
    text = _mask_contractions(text)
    found: list[str] = []
    stop = STOP_TICKERS

    def _push(
        raw: str,
        *,
        phrase: bool = False,
        force: bool = False,
        allow_single: bool = False,
    ) -> bool:
        """Append a candidate; return True if max_n reached.

        force=True: explicit intent ($cashtag, lone ask, chart/on/earnings phrase).
        Allows WORD_TICKERS (OPEN, ON, AI) through STOP; never hard-stop English.

        allow_single=True: only cashtag path ($F, $T, $X). Bare "X" is the
        social platform, not United States Steel; bare "C" is options jargon.
        """
        # Company English ("apple", "TESLA") → listed symbol before stop checks
        alias = resolve_company_alias(raw)
        if alias:
            t = safe_ticker(alias)
        else:
            t = safe_ticker(raw)
            # US-style symbols are short; long bare English is not a ticker
            # (pair form may capture "coinbase" which aliases; "someone" does not).
            if len(t) > 5:
                return len(found) >= max_n
        if not t or t in found:
            return len(found) >= max_n
        if t in stop:
            # Soft-stop word-tickers only on explicit paths; hard-stop never
            if not (force and t in WORD_TICKERS):
                return len(found) >= max_n
        if phrase and not alias and not _ok_phrase_ticker(t, force=force):
            return len(found) >= max_n
        # Single-letter equities only via $cashtag ($X, $F). Never bare "X"/"C".
        if len(t) < 2 and not allow_single:
            return len(found) >= max_n
        found.append(t)
        return len(found) >= max_n

    # 1) Cashtags: $NVDA / $OPEN / $X (explicit — force word-tickers through STOP)
    for m in re.finditer(r"\$([A-Za-z]{1,5})\b", text):
        if _push(m.group(1), force=True, allow_single=True):
            return found[:max_n]

    stripped = text.strip()

    # 2) Lone whole-message symbol ask: "nvda" / "OPEN" / "open?"
    #    Single-letter alone ("X", "C") is never a ticker without $.
    lone = re.match(r"^\$?([A-Za-z]{1,5})[.!?,…]*$", stripped)
    if lone:
        raw_lone = lone.group(1)
        if len(raw_lone) >= 2:
            if _push(raw_lone, force=True):
                return found[:max_n]

    # 3) Leading first token — ticker-first tails only.
    #    OK: "NVDA short interest", "OPEN earnings", "nvda thoughts?"
    #    NOT: "its not overbought?", "looks extended", free English sentences.
    #    ALL-CAPS forces word-tickers; lower "open earnings" still needs tail cue.
    lead = re.match(r"^\$?([A-Za-z]{1,5})\b", stripped)
    if lead and not lone:
        raw_lead = lead.group(1)
        rest = stripped[lead.end() :]
        if (
            raw_lead.isalpha()
            and (raw_lead.isupper() or len(raw_lead) >= 2)
            and _LEAD_TICKER_TAIL_RE.match(rest or "")
        ):
            if _push(raw_lead, force=raw_lead.isupper()):
                return found[:max_n]

    # 4) Trailing last token: ALL-CAPS only ("tear it apart NVDA" / "… OPEN").
    #    Lower trail ("… daily" / "… hard") is English noise — use phrase paths.
    trail = re.search(r"(?:^|\s)\$?([A-Za-z]{1,5})[.!?,…]*$", stripped)
    if trail and not lone:
        raw_trail = trail.group(1)
        if raw_trail.isupper() and raw_trail.isalpha():
            if _push(raw_trail, force=True):
                return found[:max_n]

    # 5a) Subject frames (high precision). Free "on/for/about X" is force-only
    #     so English tails ("pretty hot on rsi") do not mint. Lowercase subjects
    #     need an explicit frame (thoughts on, look at, chart, is AAPL …) or $ / CAPS.
    for m in re.finditer(
        r"\b(?:on|for|about|into|of|at|then|vs|versus|bout|abt)\s+(\$)?([A-Za-z]{2,5})\b",
        text,
        re.I,
    ):
        cashtag, raw = m.group(1), m.group(2)
        force = bool(cashtag) or raw.isupper()
        if not force:
            continue  # "hot on rsi" stays empty; sticky/agent owns follow-ups
        if _push(raw, phrase=True, force=force):
            return found[:max_n]
    # Short frame + symbol (whole message): on/for/about/into/of/then nvda
    for m in re.finditer(
        r"^(?:on|for|about|into|of|then|bout|abt)\s+(\$)?([A-Za-z]{2,5})[.!?,…]*$",
        stripped,
        re.I,
    ):
        cashtag, raw = m.group(1), m.group(2)
        if _push(raw, phrase=True, force=bool(cashtag) or raw.isupper()):
            return found[:max_n]
    # Explicit subject frames (lowercase ok): thoughts on X, what/wat about X, tell me about X
    for m in re.finditer(
        r"\b(?:thoughts?\s+on|take\s+on|news\s+on|update\s+on|"
        r"tell\s+me\s+about|what\s+about|wat\s+about|how\s+about)\s+(\$)?([A-Za-z]{2,5})\b",
        text,
        re.I,
    ):
        cashtag, raw = m.group(1), m.group(2)
        if _push(raw, phrase=True, force=bool(cashtag) or raw.isupper()):
            return found[:max_n]
    # "… then rklb" after digression / FIRST noise (lowercase ok when terminal-ish)
    for m in re.finditer(
        r"\bthen\s+(\$)?([A-Za-z]{2,5})\b",
        text,
        re.I,
    ):
        cashtag, raw = m.group(1), m.group(2)
        if _push(raw, phrase=True, force=bool(cashtag) or raw.isupper()):
            return found[:max_n]
    for m in re.finditer(
        r"\b(?:look\s+at|check|analyze|research|compare|dig(?:\s+into)?|"
        r"tear\s+it\s+apart)\s+(\$)?([A-Za-z]{2,5})\b",
        text,
        re.I,
    ):
        cashtag, raw = m.group(1), m.group(2)
        force = bool(cashtag) or raw.isupper()
        if _push(raw, phrase=True, force=force):
            return found[:max_n]
    for m in re.finditer(
        r"\b(?:what|how)\s+is\s+(\$)?([A-Za-z]{2,5})\b",
        text,
        re.I,
    ):
        cashtag, raw = m.group(1), m.group(2)
        # "what is the rsi" → THE stop; "what is aapl" → AAPL
        force = bool(cashtag) or raw.isupper()
        if _push(raw, phrase=True, force=force):
            return found[:max_n]
    for m in re.finditer(
        r"\bis\s+(\$)?([A-Za-z]{2,5})\b",
        text,
        re.I,
    ):
        cashtag, raw = m.group(1), m.group(2)
        # "is OPEN still running" ok; "is open yet" stays empty; "is it …" → IT stop
        force = bool(cashtag) or raw.isupper()
        if _push(raw, phrase=True, force=force):
            return found[:max_n]

    # 5b) Chart / stock / earnings: strong ticker intent — allow lower "open chart"
    _STRONG_TK = (
        "chart",
        "charts",
        "levels",
        "level",
        "ta",
        "earnings",
        "price",
        "setup",
        "analysis",
        "stock",
        "shares",
        "share",
    )
    for m in re.finditer(
        r"\b(?:chart|charts|levels?|ta)\s+(?:of\s+|for\s+|on\s+)?(\$)?([A-Za-z]{1,5})\b",
        text,
        re.I,
    ):
        cashtag, raw = m.group(1), m.group(2)
        if _push(raw, phrase=True, force=True):
            return found[:max_n]
    for m in re.finditer(
        r"\b(\$)?([A-Za-z]{1,5})\s+(chart|charts|levels?|daily|weekly|hourly|"
        r"thoughts?|take|quick|earnings|price|setup|analysis|play|looks?|"
        r"report|interest|catalysts?|moving|selling|doing|doin|looking|"
        r"stock|shares?)\b",
        text,
        re.I,
    ):
        cashtag, raw_sym, kw = m.group(1), m.group(2), m.group(3).lower()
        # "real quick" / "need take" must not force word-tickers REAL/NEED
        kw_base = re.sub(r"s$", "", kw) if kw.endswith("s") and kw not in ("analysis",) else kw
        strong = bool(cashtag) or raw_sym.isupper() or kw_base in _STRONG_TK or kw in _STRONG_TK
        if _push(raw_sym, phrase=True, force=strong):
            return found[:max_n]
    # "pull up NVDA" / "pull up OPEN"
    for m in re.finditer(
        r"\b(?:pull\s+up|bring\s+up|fire\s+up)\s+(\$)?([A-Za-z]{1,5})\b",
        text,
        re.I,
    ):
        cashtag, raw = m.group(1), m.group(2)
        force = bool(cashtag) or raw.isupper()
        if _push(raw, phrase=True, force=force):
            return found[:max_n]

    # 6) Pair forms: "OPEN vs SOFI" / "nvda amd both" — not "and it"
    for m in re.finditer(
        r"\b([A-Za-z]{2,12})\s+(?:and|vs|versus)\s+([A-Za-z]{2,12})\b",
        text,
        re.I,
    ):
        a, b = m.group(1), m.group(2)
        if _push(a, phrase=True, force=a.isupper()):
            return found[:max_n]
        if _push(b, phrase=True, force=b.isupper()):
            return found[:max_n]
    for m in re.finditer(
        r"\b([A-Za-z]{2,5})\s+([A-Za-z]{2,5})\s+both\b",
        text,
        re.I,
    ):
        a, b = m.group(1), m.group(2)
        if _push(a, phrase=True, force=a.isupper()):
            return found[:max_n]
        if _push(b, phrase=True, force=b.isupper()):
            return found[:max_n]

    # 7) Company-name phrases longer than ticker regex (SpaceX, Microsoft, …)
    for ct in extract_company_tickers(text, max_n=max_n):
        if ct not in found:
            found.append(ct)
        if len(found) >= max_n:
            return found[:max_n]

    # 8) Mid-sentence ALL-CAPS only (2–5): "tbh SPY feels mid", "SPY QQQ both".
    #    First token only when rest is ticker-first or another CAPS symbol follows
    #    (blocks "ITS not overbought" while allowing "IWM small caps" / "SPY QQQ").
    #    Always via _push → STOP_TICKERS. Lowercase free mint stays off.
    first_tok = re.match(r"^\$?([A-Za-z]{1,5})\b", stripped)

    def _first_caps_ok(rest: str) -> bool:
        if _LEAD_TICKER_TAIL_RE.match(rest or ""):
            return True
        return bool(re.match(r"^\s+[A-Z]{2,5}\b", rest or ""))

    for m in re.finditer(r"\b([A-Z]{2,5})\b", stripped):
        if (
            first_tok
            and m.start() == first_tok.start(1)
            and m.end() == first_tok.end(1)
            and not _first_caps_ok(stripped[m.end() :])
        ):
            continue
        if _push(m.group(1)):
            return found[:max_n]

    return found[:max_n]

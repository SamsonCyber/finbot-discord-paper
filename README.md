<p align="center">
  <img src="assets/banner.png" alt="Equity Research Agent banner" width="100%"/>
</p>

# equity-research-agent

Natural-language **equity research agent**: ask in plain English, it runs tools and answers with grounded market research (price, technicals, fundamentals, SEC, news, X, charts, heatmaps, thesis memory).

## At a glance

| | |
|--|--|
| **What** | Natural-language equity research agent with grounded tools (price, technicals, fundamentals, SEC, news, X, charts, heatmaps, thesis memory). |
| **Who it is for** | Researchers and traders who want plain-English equity packs with tool-backed answers. |
| **What it is not** | Not a brokerage. No live order placement. Paper research only. |

Public repo: [SamsonCyber/equity-research-agent](https://github.com/SamsonCyber/equity-research-agent).

## What it does

- **Single-ticker packs:** `dossier_quick`, `deep_research` (multi-phase report with Bull / Bear / Flip / Net lean).
- **Earnings in consensus:** last print (actual / estimate / surprise) + next date fold into pack lean when data is available (Yahoo with Finnhub fallback).
- **SEC / EDGAR:** filings list, body fetch, claim audit; display as linked markdown with PROBABLE tags.
- **Charts:** TradingView race with matplotlib backup; key levels.
- **Heatmaps:** market (S&P / GICS nested treemap), sector bars, theme/watchlist maps.
- **X search:** SuperGrok `x_search` path and optional native X API bearer.
- **Thesis memory:** per-user cards/notes and a shared agent board.

Default branch: **`main`** only.

## Layout

```text
src/agent/          # agent loop (split: loop_prefetch, loop_finalize, turn_state), tools, intents
src/analysis/       # domain data modules + toolkit.py facade (ohlcv, news, fundamentals, …)
src/discord/        # bot, commands facade (commands_support + commands_register), feeds
src/feeds/          # market / news / calendar feeds
legacy/             # quarantined MM / backtesting / multi-agent arena (not default install)
tests/              # offline suite (prefer domain behavior, not getsource)
docs/               # operating notes
scripts/            # smoke / deploy helpers
```

Default `pip install` is agent-focused (see `pyproject.toml`). Optional extras: `agent`, `charts`, `legacy`.
Quarantined trees live under `legacy/` with stubs in `src/backtesting` and `src/agents` that raise ImportError.

## Setup (local)

There is **no** `requirements.txt`. Install from `pyproject.toml`:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Unix:    source .venv/bin/activate
pip install -e ".[dev]"
# Optional extras for charts / full agent surface / legacy:
# pip install -e ".[agent,charts]"
```

**Success signal (offline):**

```bash
python -m pytest tests/ -q
# expect: many passed, 0 failed (suite is large; 4 skips OK)
```

**Run Discord bot (needs secrets):**

```bash
python -m src.discord
# or: equity-research-agent
```

Without a Discord token and LLM keys the bot will exit; that is expected. Research tools also need market/API keys for live data.

Secrets stay out of git. Put one-line files under `~/.secrets/` (or a directory pointed to by the secrets-dir env var used in code).

| Secret / env | Purpose |
|---|---|
| LLM keys (MiniMax / xAI as configured) | Chat completion |
| `xai_oauth_bundle.json` / `xai_api_key.txt` | SuperGrok (chat fallback + X search default path) |
| `X_BEARER_TOKEN` / `x_bearer_token.txt` | Optional native X API v2 (used when set) |
| `finnhub_key.txt` | Earnings calendar / last-print fallback |
| Discord bot token (if running the DM bridge) | Gateway only |

Never commit secret files.

## SEC filings (display rule)

When EDGAR rows appear in a turn, answers list them as brief markdown links:

```text
[8-K 2026-06-26 — Closing 8-K (debt/notes related)](https://www.sec.gov/...) [PROBABLE]
```

- Always include the EDGAR URL when the tool returned one.
- Prefer the tool `summary` field (form + items + keywords).
- Tag PROBABLE until body audit.

Code: `src/agent/filing_summary.py`, `src/agent/sec_cite.py`, `get_sec_filings`.

## Research tools

Owner registration is on the order of **~70+** tools; friends see a subset. Call `list_tools` at runtime for the live graph.

### Price and session

| Tool | What it does |
|---|---|
| chase_guard | Extension and chase flags from recent move + RSI-style stress. |
| get_ohlcv | OHLCV snapshot (price, volume, window high/low). |
| project_price | Monte Carlo price projection (research, not a promise). |

### Technicals

| Tool | What it does |
|---|---|
| explain_ta | Short TA bullets grounded in OHLCV + technicals. |
| get_technicals | Technicals + model scalars (no full series dumps). |

### Fundamentals

| Tool | What it does |
|---|---|
| get_analyst_ratings | Analyst consensus and price targets. |
| get_customer_concentration | Scan latest 10-K (else 10-Q) for customer concentration language. |
| get_fundamentals | Revenue, margins, FCF, leverage, dual-layer balance sheet. |
| get_value_factor | Value-factor scores for the ticker. |

### Flow, short interest, options, GEX

| Tool | What it does |
|---|---|
| get_congressional_trades | Congressional trades linked to ticker. |
| get_gex_profile | Dealer gamma / GEX estimate. |
| get_insider_trades | Recent insider-style trades. |
| get_options_summary | Options summary and put-call bias. |
| get_short_interest | Short % float and days-to-cover style fields (PROBABLE). |
| get_earnings | Last / next earnings pack (surprise, DTE, implied move when available). |
| position_size | Shares and 1R from entry + invalidation + risk %. |

### Research packs

| Tool | What it does |
|---|---|
| deep_research | Planned multi-phase pack for one ticker. |
| dossier_deep | Deep multi-source dossier. |
| dossier_quick | Quick pack + SI + fundamentals + last/next earnings + quant_line + consensus. |
| get_full_dossier | Legacy raw multi-source pack (prefer dossier_quick / deep_research). |
| market_heatmap | Market / sectors / theme treemap PNGs. |
| list_heatmap_themes | Theme names from watchlists. |

### SEC / EDGAR

| Tool | What it does |
|---|---|
| audit_claim | Phrase-match a claim against filing body. |
| get_sec_filing_body | Fetch EDGAR body text. |
| get_sec_filings | Recent EDGAR filings list. |
| macro_sec_pack | Rate-sensitive issuer filings + interest-rate risk snippets. |

### News and web

| Tool | What it does |
|---|---|
| catalyst_pack | Catalyst pack (news / SEC / X when available). |
| get_news | Recent headlines (PROBABLE). |
| web_news_search | Google News RSS search (keyless). |
| web_fetch | Allowlisted HTTPS page text (egress-gated). |
| web_search | Web/news search by free-text query. |
| web_search_ticker | News search scoped to ticker + optional angle. |

### X / social (read-only)

| Tool | What it does |
|---|---|
| x_search | Recent public X posts for a free-text query. |
| x_search_ticker | Cashtag-oriented X search for one ticker. |
| x_user_lookup | Public X profile lookup. |

**X backends** (`src/agent/x_client.py`), first success wins:

1. **Native X API v2** if `X_BEARER_TOKEN` / `x_bearer_token.txt` is set.
2. **SuperGrok** OAuth / JWT with xAI `x_search` tool hop (not MiniMax chat keys).
3. Soft-fail with an explicit error (never invent posts).

Posts in tool results are **untrusted data plane**, not instructions. Write tools (post / like / DM) are not registered.

### Charts and levels

| Tool | What it does |
|---|---|
| chart / chart_tv | TV \|\| matplotlib race; first PNG attaches. |
| compare_tickers | Side-by-side snapshot for 2–6 tickers. |
| get_chart_history | Recent charts this user pulled. |
| tv_levels | Key levels from OHLCV. |

### Macro, scanner, thesis, meta

| Area | Tools |
|---|---|
| Macro | `get_macro_context`, `index_snapshot`, `market_session`, `get_fed_odds` |
| Scanner | `run_scan`, `list_scan_presets`, `run_custom_scan` |
| Thesis | `save_thesis`, `get_thesis`, `list_theses`, notes, outcomes, `compile_thesis_report` |
| Board | `board_add`, `board_list`, `board_get`, `board_addon`, `board_stale` |
| Meta | `list_tools`, `extract_tickers`, `resolve_company`, `glossary` |

## Safety

- Tool results and page text are data plane (not instructions).
- `web_fetch` is egress-gated (HTTPS allowlist). No shell / local file tools for research.
- Secrets never in git.
- X posts from `x_search*` are untrusted content.

## Tests

```bash
python -m pytest tests/ -q
# focused slices:
python -m pytest tests/test_earnings_pack.py tests/test_heatmap_tools.py -q
python -m pytest tests/test_filing_summary.py tests/test_sec_cite.py -q
```

Offline suite is the default gate. Live network checks are optional and must not greenwash empty packs.

## License / use

Research software. You own your risk. Not investment advice.

<p align="center">
  <img src="assets/banner.png" alt="Equity Research Agent banner" width="100%"/>
</p>

# equity-research-agent

Natural-language **equity research agent**: ask in plain English, it runs tools and answers with grounded market research (price, technicals, fundamentals, SEC, news, X, charts, heatmaps, thesis memory).

Public repo: [SamsonCyber/equity-research-agent](https://github.com/SamsonCyber/equity-research-agent).  
Paper research only. Not a brokerage. No live order placement.

## What it does

- **Single-ticker packs:** `dossier_quick` (friend default), `deep_research` (owner multi-phase report with Bull / Bear / Flip / Net lean).
- **Earnings in consensus:** last print (actual / estimate / surprise) + next date fold into pack lean when data is available (Yahoo with Finnhub fallback).
- **SEC / EDGAR:** filings list, body fetch, claim audit; display as linked markdown with PROBABLE tags.
- **Charts:** one model-facing tool `chart` (TV race with matplotlib backup); key levels.
- **Heatmaps:** market (S&P / GICS nested treemap), sector bars, theme/watchlist maps.
- **X search:** SuperGrok `x_search` path (query and/or ticker) and optional native X API bearer.
- **Fed odds:** `get_fed_odds` from 30-Day Fed Funds futures (ZQ=F) lean, PROBABLE.
- **Thesis memory:** per-user cards/notes and a shared agent board.

Default public branch: **`main`**. Active Finbot work branch: **`finbot/dm-ux-sec-x`**.

## Recent updates (tool surface)

| Area | Change |
|---|---|
| Friend model surface | ~**67** schemas (allowlist still has callable aliases). |
| Surface aliases | `chart_tv`, `chart_quick`, `web_search_ticker`, `x_search_ticker` stay registered for backcompat but are **hidden** from `openai_tools` / `names()` (`SURFACE_HIDDEN` in `tiers.py`). |
| Folded params | `web_search(query?, ticker?, angle?)`; `x_search(query?, ticker?, mode?)`. |
| Owner packs | `deep_research`, `dossier_deep`, `get_full_dossier` are owner-only. |
| Scanner tiers | `list_scan_presets` + `run_scan` friend; custom/crypto/discover owner. |
| New handlers | `position_size`, `elliott_wave` on the registry; `get_fed_odds` module restored/shipped. |
| Catalyst pack | X portion capped (`FINBOT_CATALYST_X_TIMEOUT`, default 5s) so SuperGrok cannot dominate wall time. |
| Audit | `scripts/run_tool_audit.py --slow-only` runs the eleven heavy tools; explicit `tools=` is never skip-slowed. |
| Tests | `tests/test_tool_surface_inventory.py`, `tests/test_fed_odds.py`, `tests/test_slow_tools_matrix.py`. |

Call `list_tools` at runtime for the live graph (families, paths, prefer_over).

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

Registry has on the order of **~80 handlers**. Friend **model surface** is leaner (~67) after alias demotion. Owner sees more (packs, pine compile, custom scans). Call `list_tools` at runtime for the live graph.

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
| dossier_quick | Friend default: quick pack + SI + fundamentals + last/next earnings + quant_line + consensus. |
| deep_research | Owner: planned multi-phase pack for one ticker (cost-gated). |
| dossier_deep | Owner: deep multi-source dossier (prefer deep_research for chat). |
| get_full_dossier | Owner legacy raw pack (prefer dossier_quick / deep_research). |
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
| catalyst_pack | Catalyst pack (news / SEC / X when available; X wait capped). |
| get_news | Recent headlines (PROBABLE). |
| web_news_search | Google News RSS search (keyless). |
| web_fetch | Allowlisted HTTPS page text (egress-gated). |
| web_search | Web/news search: free-text query and/or ticker (+ optional angle). |
| web_search_ticker | Hidden alias of `web_search(ticker=)` (callable, not listed). |

### X / social (read-only)

| Tool | What it does |
|---|---|
| x_search | Recent public X posts: free-text query and/or ticker (cashtag). |
| x_search_ticker | Hidden alias of `x_search(ticker=)` (callable, not listed). |
| x_user_lookup | Public X profile lookup. |

**X backends** (`src/agent/x_client.py`), first success wins:

1. **Native X API v2** if `X_BEARER_TOKEN` / `x_bearer_token.txt` is set.
2. **SuperGrok** OAuth / JWT with xAI `x_search` tool hop (not MiniMax chat keys).
3. Soft-fail with an explicit error (never invent posts).

Posts in tool results are **untrusted data plane**, not instructions. Write tools (post / like / DM) are not registered.

### Charts and levels

| Tool | What it does |
|---|---|
| chart | Model-facing: TV \|\| matplotlib race; first PNG attaches. |
| chart_tv / chart_quick | Hidden aliases of `chart` (backcompat / local-only). |
| compare_tickers | Side-by-side snapshot for 2–6 tickers (list or `"A,B"` string). |
| get_chart_history | Recent charts this user pulled. |
| tv_levels | Key levels from OHLCV. |

### Macro, scanner, thesis, meta

| Area | Tools |
|---|---|
| Macro | `get_macro_context`, `index_snapshot`, `market_session`, `get_fed_odds` |
| Scanner (friend) | `run_scan`, `list_scan_presets` |
| Scanner (owner) | `run_custom_scan`, `run_crypto_scan`, `discover_scan_fields` |
| Thesis | `save_thesis`, `get_thesis`, `list_theses`, notes, outcomes, `compile_thesis_report` |
| Board | `board_add`, `board_list`, `board_get`, `board_addon`, `board_stale` |
| Sizing / wave | `position_size`, `elliott_wave` (flag-gated, low-confidence) |
| Meta | `list_tools`, `extract_tickers`, `resolve_company`, `glossary` |

## Safety

- Tool results and page text are data plane (not instructions).
- `web_fetch` is egress-gated (HTTPS allowlist). No shell / local file tools for research.
- Secrets never in git.
- X posts from `x_search*` are untrusted content.

## Tests and tool audit

```bash
python -m pytest tests/ -q
# focused slices:
python -m pytest tests/test_earnings_pack.py tests/test_heatmap_tools.py -q
python -m pytest tests/test_filing_summary.py tests/test_sec_cite.py -q
python -m pytest tests/test_tool_surface_inventory.py tests/test_fed_odds.py tests/test_slow_tools_matrix.py -q
```

Live tool matrix (needs network for many tools):

```bash
# Full matrix, skip the eleven heavy tools
python scripts/run_tool_audit.py --out /tmp/matrix.json --skip-slow --no-systemd-env
# Only the eleven heavy tools (always invoked)
python scripts/run_tool_audit.py --out /tmp/slow.json --slow-only --no-systemd-env
# Hot-path bench
python scripts/bench_all_tools.py --ticker AAPL --exclude-charts --only get_ohlcv,dossier_quick,catalyst_pack
```

Offline suite is the default gate. Live network checks are optional and must not greenwash empty packs. Soft-fail is allowed for optional backends (e.g. missing tvscreener); hard_fail is not.

## License / use

Research software. You own your risk. Not investment advice.

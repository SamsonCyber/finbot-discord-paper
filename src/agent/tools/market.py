"""MarketToolsMixin: handler methods for ToolRegistry."""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Final

from .common import _err, _now_iso, _wrap


class MarketToolsMixin:
    def _tk(self, ticker: str) -> str:
        from src.agent.safe_ticker import resolve_data_symbol, safe_ticker

        # Prefer data-feed resolve (KOSPI → ^KS11) so tools hit real yfinance symbols.
        t = resolve_data_symbol(ticker) or safe_ticker(ticker)
        if not t:
            raise ValueError("invalid ticker")
        return t

    # ── implementations ───────────────────────────────────────────────

    def _get_ohlcv(self, ticker: str, period: str = "6mo", interval: str = "1d") -> dict[str, Any]:
        from src.analysis.toolkit import get_ohlcv

        return _wrap("get_ohlcv", "yfinance", get_ohlcv(self._tk(ticker), period, interval))

    def _get_technicals(self, ticker: str, period: str = "6mo") -> dict[str, Any]:
        from src.analysis.toolkit import get_technicals

        raw = get_technicals(self._tk(ticker), period)
        # Drop full series arrays - agent only needs latest values
        if isinstance(raw, dict):
            raw = self._slim_ta_payload(raw)
        return _wrap("get_technicals", "yfinance+raven_models", raw)

    @staticmethod
    def _slim_ta_payload(payload: dict[str, Any]) -> dict[str, Any]:
        """Remove series/history keys so technicals fit the tool budget."""
        out: dict[str, Any] = {}
        for k, v in payload.items():
            if k in ("series", "history", "raw"):
                continue
            if isinstance(v, dict):
                slim: dict[str, Any] = {}
                for sk, sv in v.items():
                    if sk in (
                        "series",
                        "macd_series",
                        "signal_series",
                        "histogram_series",
                        "history",
                    ):
                        continue
                    if isinstance(sv, list) and len(sv) > 8:
                        continue
                    slim[sk] = sv
                out[k] = slim
            else:
                out[k] = v
        return out

    def _get_fundamentals(self, ticker: str) -> dict[str, Any]:
        from src.analysis.toolkit import get_fundamentals

        return _wrap("get_fundamentals", "yfinance/edgar", get_fundamentals(self._tk(ticker)))

    def _get_news(
        self, ticker: str, max_items: int = 8, limit: int | None = None
    ) -> dict[str, Any]:
        from src.analysis.toolkit import get_news

        # Models often emit limit=; schema uses max_items. Accept both.
        if limit is not None:
            try:
                max_items = int(limit)
            except (TypeError, ValueError):
                pass
        return _wrap(
            "get_news", "yfinance/news", get_news(self._tk(ticker), max_items=int(max_items))
        )

    def _get_options_summary(self, ticker: str) -> dict[str, Any]:
        from src.analysis.toolkit import get_options_summary

        return _wrap(
            "get_options_summary", "yfinance_options", get_options_summary(self._tk(ticker))
        )

    def _get_macro_context(self) -> dict[str, Any]:
        from src.analysis.toolkit import get_macro_context

        return _wrap("get_macro_context", "yfinance_macro", get_macro_context())

    def _get_fed_odds(self) -> dict[str, Any]:
        """CME-derived FOMC target-range probabilities (hard % for rate questions)."""
        from src.agent.fed_odds import fetch_fed_odds, format_fed_odds_readable

        try:
            val = fetch_fed_odds()
        except Exception as e:
            return _err("get_fed_odds", e)
        if isinstance(val, dict):
            val = dict(val)
            val["summary"] = format_fed_odds_readable(val)
            val["reliability"] = "PROBABLE"
            val["reliability_note"] = (
                "Market-implied from Fed funds futures; not a Fed commitment."
            )
        return _wrap(
            "get_fed_odds",
            str((val or {}).get("source") or "fed_odds"),
            val,
        )

    def _get_analyst_ratings(self, ticker: str) -> dict[str, Any]:
        from src.analysis.toolkit import get_analyst_ratings

        return _wrap("get_analyst_ratings", "yfinance", get_analyst_ratings(self._tk(ticker)))

    def _get_full_dossier(self, ticker: str) -> dict[str, Any]:
        from src.analysis.toolkit import get_full_analysis_data

        return _wrap("get_full_dossier", "raven_toolkit", get_full_analysis_data(self._tk(ticker)))

    # TradingView screener aliases (agent freestyle → src.scanner preset keys)
    _SCAN_ALIASES: Final[dict[str, str]] = {
        "high_rvol": "volume_surge",
        "rvol": "volume_surge",
        "unusual_volume": "volume_surge",
        "volume": "volume_surge",
        "breakout": "sc_breakout",
        "sc_breakouts": "sc_breakout",
        "squeeze": "short_squeeze",
        "short_squeeze_candidates": "short_squeeze",
        "movers": "big_movers_up",
        "movers_up": "big_movers_up",
        "gainers": "big_movers_up",
        "losers": "big_movers_down",
        "movers_down": "big_movers_down",
        "gappers": "gap_up",
        "gaps": "gap_up",
        "dark": "dark_accumulation",
        "stealth": "dark_accumulation",
        "sweep": "sweep_candidates",
        "coils": "coiling",
        "coil": "coiling",
        "base": "basing",
        "qulla": "qullamaggie",
        "pullback": "pullback_8w",
        "8w": "pullback_8w",
        "macro": "macro_watchlist",
        "value": "factor_value",
        "quality": "factor_quality",
        "multi_factor": "factor_composite",
        "composite": "factor_composite",
    }

    # Slim agent-facing row keys (full scanner rows blow the tool budget)
    _SCAN_ROW_KEYS = (
        "ticker",
        "name",
        "price",
        "change",
        "rel_volume",
        "volume",
        "market_cap",
        "rsi",
        "macd",
        "adx",
        "gap",
        "sma_position",
        "signal_strength",
        "perf_week",
        "perf_month",
        "pe_ratio",
        "float_shares",
    )

    @classmethod
    def _normalize_scan_preset(cls, preset: str | None) -> str:
        raw = (preset or "volume_surge").strip().lower().replace("-", "_").replace(" ", "_")
        return cls._SCAN_ALIASES.get(raw, raw or "volume_surge")

    @classmethod
    def _slim_scan_payload(cls, payload: Any, *, limit: int) -> dict[str, Any]:
        """Normalize scanner dict/list into a compact agent payload."""
        if not isinstance(payload, dict):
            return {
                "ok": False,
                "results": [],
                "error": f"unexpected scanner type: {type(payload).__name__}",
            }
        if payload.get("error") and not payload.get("rows") and not payload.get("results"):
            return {
                "ok": False,
                "preset": payload.get("preset"),
                "results": [],
                "error": str(payload.get("error")),
                "regime": payload.get("regime"),
            }
        rows = payload.get("rows")
        if rows is None:
            rows = payload.get("results") or []
        if not isinstance(rows, list):
            rows = []
        slim_rows: list[dict[str, Any]] = []
        for row in rows[: max(1, int(limit))]:
            if not isinstance(row, dict):
                continue
            slim = {k: row.get(k) for k in cls._SCAN_ROW_KEYS if k in row}
            # Tolerate alternate key names from other formatters
            if "ticker" not in slim and row.get("name") and ":" not in str(row.get("name", "")):
                slim["ticker"] = row.get("name")
            if "rel_volume" not in slim and "relative_volume_10d_calc" in row:
                slim["rel_volume"] = row.get("relative_volume_10d_calc")
            if "price" not in slim and "close" in row:
                slim["price"] = row.get("close")
            slim_rows.append(slim)
        return {
            "ok": True,
            "preset": payload.get("preset"),
            "total_matches": payload.get("total_matches", len(slim_rows)),
            "returned": len(slim_rows),
            "results": slim_rows,
            "regime": payload.get("regime"),
        }

    def _list_scan_presets(self) -> dict[str, Any]:
        """List TradingView screener presets available to run_scan."""
        try:
            from src.scanner import get_preset_meta
        except Exception as e:
            return _wrap(
                "list_scan_presets",
                "unavailable",
                {
                    "ok": False,
                    "presets": [],
                    "error": f"scanner import failed: {e}",
                    "note": "Install tradingview_screener package on the host",
                },
            )
        try:
            meta = get_preset_meta() or {}
        except Exception as e:
            return _wrap(
                "list_scan_presets",
                "tv_screener",
                {"ok": False, "presets": [], "error": str(e)},
            )
        presets: list[dict[str, Any]] = []
        by_category: dict[str, list[str]] = {}
        for key, info in meta.items():
            if not isinstance(info, dict):
                continue
            cat = str(info.get("category") or "other")
            entry = {
                "id": key,
                "name": info.get("name") or key,
                "category": cat,
                "description": info.get("description") or "",
            }
            presets.append(entry)
            by_category.setdefault(cat, []).append(key)
        return _wrap(
            "list_scan_presets",
            "tv_screener",
            {
                "ok": True,
                "count": len(presets),
                "presets": presets,
                "by_category": by_category,
                "aliases": dict(self._SCAN_ALIASES),
                "hint": "Call run_scan with preset=<id>. Follow hits with chart_tv or dossier_quick.",
            },
        )

    def _run_scan(self, preset: str = "volume_surge", limit: int = 15) -> dict[str, Any]:
        """Run a TradingView screener preset (src.scanner.run_scan)."""
        try:
            from src.scanner import run_scan
        except Exception as e:
            return _wrap(
                "run_scan",
                "unavailable",
                {
                    "preset": preset,
                    "results": [],
                    "ok": False,
                    "error": f"scanner import failed: {e}",
                    "note": "Install tradingview_screener or use list_scan_presets / other research tools",
                },
            )
        preset_n = self._normalize_scan_preset(preset)
        try:
            lim = max(1, min(int(limit or 15), 40))
        except (TypeError, ValueError):
            lim = 15
        try:
            raw = run_scan(preset=preset_n, limit=lim)
        except Exception as e:
            return _wrap(
                "run_scan",
                f"tv_screener:{preset_n}",
                {"preset": preset_n, "results": [], "ok": False, "error": str(e)},
            )
        slim = self._slim_scan_payload(raw, limit=lim)
        slim["preset"] = slim.get("preset") or preset_n
        slim["requested_preset"] = preset
        return _wrap("run_scan", f"tv_screener:{preset_n}", slim)

    def _run_custom_scan(
        self,
        min_market_cap: float = 1e9,
        min_rel_volume: float = 1.0,
        min_change_pct: float | None = None,
        max_change_pct: float | None = None,
        min_rsi: float | None = None,
        max_rsi: float | None = None,
        sort_by: str = "relative_volume_10d_calc",
        limit: int = 15,
    ) -> dict[str, Any]:
        """Custom TradingView screener filters (not a named preset)."""
        try:
            from src.scanner import run_custom_scan
        except Exception as e:
            return _wrap(
                "run_custom_scan",
                "unavailable",
                {
                    "ok": False,
                    "results": [],
                    "error": f"scanner import failed: {e}",
                },
            )
        allowed_sort = {
            "relative_volume_10d_calc",
            "change",
            "volume",
            "market_cap_basic",
            "RSI",
            "Volatility.D",
            "Perf.W",
            "Perf.1M",
        }
        sort = (sort_by or "relative_volume_10d_calc").strip()
        if sort not in allowed_sort:
            sort = "relative_volume_10d_calc"
        try:
            lim = max(1, min(int(limit or 15), 40))
        except (TypeError, ValueError):
            lim = 15

        def _opt_float(v: Any) -> float | None:
            if v is None or v == "":
                return None
            try:
                return float(v)
            except (TypeError, ValueError):
                return None

        try:
            raw = run_custom_scan(
                min_market_cap=float(min_market_cap if min_market_cap is not None else 1e9),
                min_rel_volume=float(min_rel_volume if min_rel_volume is not None else 1.0),
                min_change_pct=_opt_float(min_change_pct),
                max_change_pct=_opt_float(max_change_pct),
                min_rsi=_opt_float(min_rsi),
                max_rsi=_opt_float(max_rsi),
                sort_by=sort,
                limit=lim,
            )
        except Exception as e:
            return _wrap(
                "run_custom_scan",
                "tv_screener:custom",
                {"ok": False, "results": [], "error": str(e)},
            )
        slim = self._slim_scan_payload(raw, limit=lim)
        slim["preset"] = "custom"
        slim["filters"] = {
            "min_market_cap": min_market_cap,
            "min_rel_volume": min_rel_volume,
            "min_change_pct": min_change_pct,
            "max_change_pct": max_change_pct,
            "min_rsi": min_rsi,
            "max_rsi": max_rsi,
            "sort_by": sort,
            "limit": lim,
        }
        return _wrap("run_custom_scan", "tv_screener:custom", slim)


    def _discover_scan_fields(
        self,
        query: str,
        asset: str = "stock",
        limit: int = 25,
    ) -> dict[str, Any]:
        """Search screener field ids offline (+ optional tvscreener)."""
        try:
            from src.feeds.scan_fields import discover_scan_fields
        except Exception as e:
            return _wrap(
                "discover_scan_fields",
                "unavailable",
                {"ok": False, "fields": [], "error": f"scan_fields import failed: {e}"},
            )
        try:
            lim = max(1, min(int(limit or 25), 50))
        except (TypeError, ValueError):
            lim = 25
        try:
            out = discover_scan_fields(
                query or "",
                asset=(asset or "stock").strip() or "stock",
                limit=lim,
            )
        except Exception as e:
            return _wrap(
                "discover_scan_fields",
                "scan_fields",
                {"ok": False, "fields": [], "error": str(e)},
            )
        if not isinstance(out, dict):
            out = {"ok": True, "value": out}
        return _wrap("discover_scan_fields", "scan_fields", out)

    def _run_crypto_scan(
        self,
        limit: int = 15,
        min_change_pct: float | None = None,
    ) -> dict[str, Any]:
        """Crypto movers screen via scan_fields.run_crypto_movers (soft-fail)."""
        try:
            from src.feeds.scan_fields import run_crypto_movers
        except Exception as e:
            return _wrap(
                "run_crypto_scan",
                "unavailable",
                {
                    "ok": False,
                    "results": [],
                    "error": f"scan_fields import failed: {e}",
                    "note": "Install tvscreener for crypto movers",
                },
            )
        try:
            lim = max(1, min(int(limit or 15), 40))
        except (TypeError, ValueError):
            lim = 15
        try:
            mcp = (
                None
                if min_change_pct is None or min_change_pct == ""
                else float(min_change_pct)
            )
        except (TypeError, ValueError):
            mcp = None
        try:
            out = run_crypto_movers(limit=lim, min_change_pct=mcp)
        except Exception as e:
            return _wrap(
                "run_crypto_scan",
                "crypto",
                {"ok": False, "results": [], "error": str(e)},
            )
        if not isinstance(out, dict):
            out = {"ok": True, "value": out}
        if "results" not in out and "rows" in out:
            out = dict(out)
            out["results"] = out.get("rows") or []
        return _wrap("run_crypto_scan", "crypto", out)

    def _get_insider_trades(self, ticker: str, limit: int = 10) -> dict[str, Any]:
        tk = ticker.upper().strip()
        try:
            lim = max(1, min(int(limit or 10), 40))
        except (TypeError, ValueError):
            lim = 10
        data = None
        source = "unknown"
        # Prefer Finnhub (1y window); fall through on hard miss only.
        try:
            from src.feeds.scanner_context import get_insider_trades as finnhub_insider

            data = finnhub_insider(tk, days=365)
            source = "finnhub_insider"
        except Exception:
            data = None
        # Empty live window is still a success shape; only None means backend fail.
        if data is None:
            try:
                from src.feeds import insider_trades as mod

                fn = getattr(mod, "get_insider_trades", None) or getattr(
                    mod, "fetch_insider_trades", None
                )
                if fn is not None:
                    data = fn(tk)
                    source = "sec_edgar_form4"
            except Exception as e:
                return _err("get_insider_trades", e)
        if data is None:
            return _wrap(
                "get_insider_trades",
                source,
                {
                    "ticker": tk,
                    "trades": [],
                    "count": 0,
                    "live": False,
                    "ok": False,
                    "error": "insider backend unavailable (no Finnhub key/response, no Form4)",
                    "note": "no insider data available",
                },
            )
        if isinstance(data, list):
            data = {"ticker": tk, "trades": data[:lim], "count": min(len(data), lim), "live": True}
        elif isinstance(data, dict):
            data = dict(data)
            if "trades" in data and isinstance(data["trades"], list):
                data["trades"] = data["trades"][:lim]
                data["count"] = len(data["trades"])
            # Honest empty window: keep live=True when Finnhub answered
            if data.get("error") and data.get("live") is not True:
                data.setdefault("ok", False)
            elif not (data.get("trades") or data.get("insider_purchases") or data.get("insider_sales")):
                data.setdefault("note", "no insider transactions in window")
                data.setdefault("trades", [])
                data.setdefault("count", 0)
        return _wrap("get_insider_trades", source, data)

    def _get_congressional_trades(self, ticker: str) -> dict[str, Any]:
        try:
            from src.congress import get_ticker_trades
        except Exception as e:
            return _err("get_congressional_trades", e)
        data = get_ticker_trades(self._tk(ticker))
        if not isinstance(data, dict):
            return _wrap("get_congressional_trades", "congress_tracker", data)
        src = str(data.get("source") or "congress_tracker")
        # Never present synthetic sample rows as live disclosures
        if src.lower() == "synthetic" or data.get("error"):
            return _wrap(
                "get_congressional_trades",
                f"congress:{src}",
                {
                    "ticker": data.get("ticker") or self._tk(ticker),
                    "trades": [],
                    "count": 0,
                    "buy_count": 0,
                    "sell_count": 0,
                    "politicians": [],
                    "source": src,
                    "live": False,
                    "note": (
                        "Live congressional feed unavailable. "
                        "Synthetic/sample trades suppressed so they are not cited as real."
                    ),
                    "error": data.get("error"),
                },
            )
        data = {**data, "live": True}
        return _wrap("get_congressional_trades", f"congress:{src}", data)

    def _get_gex_profile(self, ticker: str) -> dict[str, Any]:
        """Best-effort GEX. Full chain gamma often missing on free feeds."""
        try:
            from src.analysis.toolkit import get_ohlcv, get_options_summary
            from src.models.gex import compute_gex
        except Exception as e:
            return _err("get_gex_profile", e)

        t = ticker.upper().strip()
        try:
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="era-gex") as ex:
                fo = ex.submit(get_ohlcv, t, "5d")
                fopt = ex.submit(get_options_summary, t)
                ohlcv = fo.result()
                opt = fopt.result()
        except Exception:
            ohlcv = get_ohlcv(t, period="5d")
            opt = get_options_summary(t)
        spot = float(ohlcv.get("current_price") or 0)
        chain = []
        if isinstance(opt, dict):
            # toolkit may return summary only; accept optional chain key
            for key in ("chain", "options", "contracts"):
                if isinstance(opt.get(key), list):
                    chain = opt[key]
                    break
        if not chain or not spot:
            return _wrap(
                "get_gex_profile",
                "raven_gex",
                {
                    "ticker": t,
                    "spot": spot or None,
                    "options_summary": opt,
                    "note": "Full strike GEX needs a gamma+OI chain; free feed returned summary only.",
                },
            )
        profile = compute_gex(spot, chain)
        # dataclass → dict
        if hasattr(profile, "__dict__"):
            value = {k: getattr(profile, k) for k in profile.__dataclass_fields__}  # type: ignore[attr-defined]
        else:
            value = profile
        return _wrap("get_gex_profile", "raven_gex", value)

    def _project_price(self, ticker: str, days: int = 21) -> dict[str, Any]:
        try:
            import asyncio

            from src.models.projection_engine import project
        except Exception as e:
            return _err("project_price", e)

        # Map day count to engine timeframe labels
        day_map = {
            1: "1d",
            5: "1w",
            7: "1w",
            21: "1m",
            30: "1m",
            63: "3m",
            90: "3m",
            252: "1y",
            365: "1y",
        }
        tf = day_map.get(int(days), "1m")

        async def _run():
            return await project(ticker.upper().strip(), timeframes=[tf])

        try:
            result = asyncio.run(_run())
        except RuntimeError:
            # Already in event loop (e.g. nested) - use a dedicated loop thread pattern
            loop = asyncio.new_event_loop()
            try:
                result = loop.run_until_complete(project(ticker.upper().strip(), timeframes=[tf]))
            finally:
                loop.close()

        if hasattr(result, "__dataclass_fields__"):
            value: Any = {}
            for k in result.__dataclass_fields__:  # type: ignore[attr-defined]
                v = getattr(result, k)
                if hasattr(v, "__dataclass_fields__"):
                    value[k] = {fk: getattr(v, fk) for fk in v.__dataclass_fields__}
                elif isinstance(v, dict):
                    value[k] = v
                else:
                    try:
                        json.dumps(v, default=str)
                        value[k] = v
                    except TypeError:
                        value[k] = str(v)
        else:
            value = result
        return _wrap("project_price", "heston_merton_mc", value)

    def _get_value_factor(self, ticker: str) -> dict[str, Any]:
        """ValueTracker-based reading; falls back to fundamentals snapshot."""
        t = ticker.upper().strip()
        try:
            from src.analysis.toolkit import get_fundamentals
            from src.models.value_factor import ValueTracker

            fund = get_fundamentals(t)
            tracker = ValueTracker()
            # Feed what we can from fundamentals dict
            reading = None
            if hasattr(tracker, "update"):
                try:
                    reading = tracker.update(t, fund)
                except TypeError:
                    reading = tracker.update(fund)
            elif hasattr(tracker, "compute"):
                reading = tracker.compute(t, fund)
            if reading is None:
                return _wrap(
                    "get_value_factor",
                    "fundamentals_proxy",
                    {
                        "ticker": t,
                        "fundamentals": fund,
                        "note": "ValueTracker update unavailable; raw fundamentals returned.",
                    },
                )
            if hasattr(reading, "__dataclass_fields__"):
                value = {k: getattr(reading, k) for k in reading.__dataclass_fields__}
            elif isinstance(reading, dict):
                value = reading
            else:
                value = {"reading": str(reading)}
            return _wrap("get_value_factor", "raven_value_factor", value)
        except Exception as e:
            return _err("get_value_factor", e)

    def _list_tools(self) -> dict[str, Any]:
        """Graph-shaped catalog: paths, families, when/next edges (not a flat name dump)."""
        from src.agent.tiers import is_allowed
        from src.agent.tool_catalog import list_tools_payload
        from src.agent.user_prefs import bound_is_owner

        owner = bool(bound_is_owner())
        available = [n for n in self._handlers if is_allowed(n, owner)]
        payload = list_tools_payload(available, is_owner=owner)
        return _wrap("list_tools", "finbot_tool_graph", payload)

    def _extract_tickers(self, text: str) -> dict[str, Any]:
        from src.agent.safe_ticker import extract_tickers

        return _wrap("extract_tickers", "regex", {"tickers": extract_tickers(text or "")})

    def _market_heatmap(
        self,
        mode: str = "market",
        theme: str = "",
        n: int = 40,
        style: str = "treemap",
    ) -> dict[str, Any]:
        """Sector / book theme heatmap PNG (attachment_path for Discord)."""
        try:
            from src.agent.heatmap_service import build_heatmap

            value = build_heatmap(
                mode=mode or "market",
                theme=theme or "",
                n=int(n or 40),
                style=style or "treemap",
            )
        except Exception as e:
            return _err("market_heatmap", e)

        out = _wrap("market_heatmap", value.get("source") or "heatmap", value)
        path = value.get("image_path")
        if path and value.get("image_ready"):
            out["attachment_path"] = path
        if value.get("error") and not value.get("image_ready"):
            out["error"] = value["error"]
        return out

    def _list_heatmap_themes(self) -> dict[str, Any]:
        try:
            from src.agent.heatmap_service import list_theme_names

            names = list_theme_names()
            return _wrap(
                "list_heatmap_themes",
                "watchlists.yaml",
                {"themes": names, "count": len(names)},
            )
        except Exception as e:
            return _err("list_heatmap_themes", e)

    @staticmethod
    def _pick_search_quote(
        quotes: list[dict[str, Any]], query: str
    ) -> dict[str, Any] | None:
        """Pick best yfinance/search quote for a company query.

        Prefers EQUITY over leveraged ETF when names match the query
        (e.g. SPCX equity over Ultra SpaceX / short SpaceX ETFs).
        """
        if not quotes:
            return None
        q = (query or "").strip().lower()
        q_compact = re.sub(r"[^a-z0-9]", "", q)

        def _name_blob(item: dict[str, Any]) -> str:
            parts = [
                str(item.get("symbol") or ""),
                str(item.get("shortname") or ""),
                str(item.get("longname") or ""),
                str(item.get("longName") or ""),
                str(item.get("shortName") or ""),
            ]
            return " ".join(parts).lower()

        def _score(item: dict[str, Any]) -> tuple:
            blob = _name_blob(item)
            blob_c = re.sub(r"[^a-z0-9]", "", blob)
            qtype = (item.get("quoteType") or item.get("type") or "").upper()
            is_equity = qtype in ("EQUITY", "STOCK", "")
            is_etf = qtype == "ETF" or "etf" in blob
            # Levered / inverse products deprioritized for name lookups
            levered = any(
                w in blob
                for w in (
                    "ultra",
                    "2x",
                    "3x",
                    "levered",
                    "leveraged",
                    "short ",
                    " -1x",
                    "inverse",
                    "bear ",
                    "bull ",
                )
            )
            name_hit = bool(q and (q in blob or (q_compact and q_compact in blob_c)))
            # Exact symbol match boost
            sym = str(item.get("symbol") or "").upper()
            exact_sym = sym == (query or "").strip().upper()
            raw_score = float(item.get("score") or 0)
            return (
                1 if exact_sym else 0,
                1 if name_hit and is_equity and not levered else 0,
                1 if is_equity and not is_etf else 0,
                0 if levered else 1,
                1 if name_hit else 0,
                raw_score,
            )

        ranked = sorted(quotes, key=_score, reverse=True)
        return ranked[0] if ranked else None

    def _resolve_company(self, name: str) -> dict[str, Any]:
        from src.agent.safe_ticker import (
            COMPANY_ALIASES,
            INDEX_ALIASES,
            resolve_company_alias,
            resolve_data_symbol,
            safe_ticker,
        )

        n = (name or "").strip().lower()
        # Index / macro aliases first (KOSPI → ^KS11)
        idx = resolve_data_symbol(name)
        key = safe_ticker(name)
        if idx and key in INDEX_ALIASES:
            return _wrap(
                "resolve_company",
                "index_alias",
                {
                    "name": name,
                    "ticker": idx,
                    "listed": True,
                    "note": "index/macro alias via INDEX_ALIASES",
                },
            )
        # Prefer shared alias table (SpaceX → SPCX, etc.) then local extras
        static = {
            **{k: v for k, v in COMPANY_ALIASES.items()},
            "meta": "META",
            "amd": "AMD",
            "strategy": "MSTR",
            "iren": "IREN",
            "aaoi": "AAOI",
            "spy": "SPY",
            "qqq": "QQQ",
            "hood": "HOOD",
            "rh": "RH",
            "spcx": "SPCX",
        }
        alias = resolve_company_alias(name) or static.get(n)
        if alias:
            return _wrap(
                "resolve_company",
                "static_map",
                {
                    "name": name,
                    "ticker": alias,
                    "listed": True,
                    "note": "listed equity/ETF via static company map",
                },
            )
        # yfinance search fallback (symbol + search quotes)
        try:
            import yfinance as yf

            # Direct ticker probe
            t = yf.Ticker(name.upper().strip()[:10])
            info = t.info or {}
            if info.get("regularMarketPrice") or info.get("currentPrice"):
                return _wrap(
                    "resolve_company",
                    "yfinance",
                    {
                        "name": name,
                        "ticker": self._tk(info.get("symbol") or name),
                        "long_name": info.get("longName") or info.get("shortName"),
                        "listed": True,
                    },
                )
            # Search API when available
            try:
                search = getattr(yf, "Search", None)
                quotes: list[dict[str, Any]] = []
                if search is not None:
                    res = search(name, max_results=8)
                    quotes = list(getattr(res, "quotes", None) or [])
                if quotes:
                    pick = self._pick_search_quote(quotes, name)
                    if pick and pick.get("symbol"):
                        return _wrap(
                            "resolve_company",
                            "yfinance_search",
                            {
                                "name": name,
                                "ticker": self._tk(pick.get("symbol")),
                                "long_name": pick.get("longname")
                                or pick.get("shortname"),
                                "quoteType": pick.get("quoteType"),
                                "listed": True,
                            },
                        )
            except Exception:
                pass
        except Exception as e:
            return _err("resolve_company", e)
        return _wrap(
            "resolve_company",
            "none",
            {
                "name": name,
                "ticker": None,
                "listed": False,
                "note": (
                    "unresolved — no static map hit and no live quote. "
                    "Do not invent a ticker; do not claim private unless tools say so."
                ),
            },
        )

    def _market_session(self) -> dict[str, Any]:
        from src.analysis.toolkit import _us_equity_session

        sess = _us_equity_session()
        phase = sess["phase"]
        tips = {
            "premarket": (
                "PRE-MARKET (04:00-09:30 ET). Use get_ohlcv: current_price is "
                "pre_market when available; also read pre_market_price vs "
                "previous_close / regular_market_price."
            ),
            "rth": "Regular session (09:30-16:00 ET). current_price is RTH.",
            "afterhours": (
                "AFTER-HOURS (16:00-20:00 ET). Use get_ohlcv: current_price is "
                "post_market when available. Always say AFTER-HOURS when citing "
                "price. Compare post_market_price to regular_market_price."
            ),
            "closed": (
                "Cash session closed. Last print may still be AFTER-HOURS "
                "(post_market_price). Label last session clearly."
            ),
            "weekend": "Weekend. Prices are last prints (often Friday AH).",
        }
        return _wrap(
            "market_session",
            "clock_et",
            {
                "phase": phase,
                "is_rth": bool(sess.get("is_rth")),
                "is_extended_hours": bool(sess.get("is_extended_hours")),
                "et_now": sess.get("et_now"),
                "weekday": sess.get("weekday"),
                "extended_hours_windows_et": {
                    "premarket": "04:00-09:30",
                    "rth": "09:30-16:00",
                    "afterhours": "16:00-20:00",
                },
                "pricing_hint": tips.get(phase, ""),
                "tool_fields": [
                    "current_price",
                    "price_label",
                    "price_session",
                    "regular_market_price",
                    "previous_close",
                    "pre_market_price",
                    "post_market_price",
                    "extended_vs_rth_pct",
                    "change_pct",
                ],
            },
        )

    def _get_short_interest(self, ticker: str) -> dict[str, Any]:
        from src.feeds.short_interest import get_short_data

        return _wrap("get_short_interest", "yfinance_short", get_short_data(self._tk(ticker)))

    def _dossier_quick(self, ticker: str) -> dict[str, Any]:
        """Quick pack: core analysis + SI + SEC + near-term expected move."""
        from src.analysis.toolkit import get_customer_concentration, get_full_analysis_data
        from src.feeds.short_interest import get_short_data

        t = self._tk(ticker)
        pack = get_full_analysis_data(t)
        if not isinstance(pack, dict):
            pack = {"ticker": t, "raw": pack}

        def _si() -> Any:
            try:
                return get_short_data(t)
            except Exception as e:
                return {"error": str(e)}

        def _sec() -> Any:
            # Light EDGAR list so casual takes can cite recent filings (incl. S-1/424B)
            try:
                sec = self._get_sec_filings(
                    t,
                    limit=6,
                    form_types=(
                        "8-K,10-Q,10-K,S-1,S-3,424B3,424B5,EFFECT,4,SC 13D,SC 13G"
                    ),
                )
                return sec.get("value") if isinstance(sec, dict) else sec
            except Exception as e:
                return {"error": str(e)}

        def _conc() -> Any:
            try:
                return get_customer_concentration(t)
            except Exception as e:
                return {"found": False, "error": str(e)}

        def _earn() -> Any:
            try:
                from src.analysis.earnings_pack import fetch_earnings_pack

                return fetch_earnings_pack(t)
            except Exception as e:
                return {"error": str(e)}

        try:
            with ThreadPoolExecutor(
                max_workers=4, thread_name_prefix="era-quick-tail"
            ) as ex:
                f_si = ex.submit(_si)
                f_sec = ex.submit(_sec)
                f_conc = ex.submit(_conc)
                f_earn = ex.submit(_earn)
                pack["short_interest"] = f_si.result()
                pack["sec_filings"] = f_sec.result()
                pack["customer_concentration"] = f_conc.result()
                earn = f_earn.result()
        except Exception:
            pack["short_interest"] = _si()
            pack["sec_filings"] = _sec()
            pack["customer_concentration"] = _conc()
            earn = _earn()

        # Always attach last + next earnings when pack fetch returns a dict.
        if isinstance(earn, dict) and not earn.get("error"):
            pack["earnings"] = earn
            pack["next_earnings"] = earn.get("next")
            pack["last_earnings"] = earn.get("last")
            nxt = earn.get("next") if isinstance(earn.get("next"), dict) else {}
            last = earn.get("last") if isinstance(earn.get("last"), dict) else {}
            if nxt.get("date"):
                pack["next_earnings_date"] = nxt.get("date")
            if nxt.get("days_until") is not None:
                pack["days_until_earnings"] = nxt.get("days_until")
            if last.get("date"):
                pack["last_earnings_date"] = last.get("date")
            if last.get("surprise_pct") is not None:
                pack["last_earnings_surprise_pct"] = last.get("surprise_pct")
        elif isinstance(earn, dict) and earn.get("error"):
            pack["earnings"] = {"error": earn.get("error"), "next": None, "last": None}

        # Near-term options expected move (only when next print is in window).
        try:
            from src.analysis.earnings_pack import research_expected_move_block

            block = research_expected_move_block(
                earn if isinstance(earn, dict) else None,
                window_days=30,
            )
            if block:
                pack["expected_move"] = block
                if block.get("implied_move_pct") is not None:
                    pack["implied_move_pct"] = block.get("implied_move_pct")
                if block.get("expected_move_range_low") is not None:
                    pack["expected_move_range_low"] = block.get("expected_move_range_low")
                if block.get("expected_move_range_high") is not None:
                    pack["expected_move_range_high"] = block.get("expected_move_range_high")
                if block.get("days_until_earnings") is not None:
                    pack["days_until_earnings"] = block.get("days_until_earnings")
        except Exception:
            pass

        # Quant line + consensus lean (TA + earnings last/next).
        try:
            from src.analysis.casual_quant import build_casual_quant_signals

            quant = build_casual_quant_signals(pack)
            if isinstance(quant, dict):
                pack["quant_signals"] = quant.get("quant_signals")
                pack["quant_line"] = quant.get("quant_line")
                pack["consensus"] = quant.get("consensus")
                if quant.get("earnings_lean"):
                    pack["earnings_lean"] = quant.get("earnings_lean")
        except Exception:
            pass
        return _wrap("dossier_quick", "raven_bundle", pack)

    def _index_snapshot(self) -> dict[str, Any]:
        """Index pack via batched macro fetch (not 5 serial get_ohlcv calls)."""
        from src.analysis.toolkit import get_macro_context

        try:
            macro = get_macro_context()
        except Exception as e:
            return _err("index_snapshot", e)
        indices = (macro or {}).get("indices") or {}
        out: dict[str, Any] = {}
        for sym in ("SPY", "QQQ", "IWM", "DIA", "VIX"):
            q = "^VIX" if sym == "VIX" else sym
            row = indices.get(q) or indices.get(sym) or {}
            if row:
                out[sym] = {
                    "price": row.get("price"),
                    "change_pct": row.get("change_1d"),
                    "change_5d": row.get("change_5d"),
                }
            else:
                out[sym] = {"error": "missing"}
        out["market_regime"] = (macro or {}).get("market_regime")
        out["vix_level"] = (macro or {}).get("vix_level")
        return _wrap("index_snapshot", "yfinance_batch", out)

    def _position_size(
        self,
        entry: float | None = None,
        invalidation: float | None = None,
        risk_pct: float = 1.0,
        account_equity: float = 10_000.0,
        side: str = "long",
        ticker: str = "",
        use_levels: bool = False,
        timeframe: str = "D",
    ) -> dict[str, Any]:
        """Shares / 1R from entry + invalidation (or tv_levels supports)."""
        from src.analysis.position_size import (
            compute_position_size,
            compute_position_size_from_levels,
        )

        try:
            entry_f = float(entry) if entry is not None and entry != "" else None
        except (TypeError, ValueError):
            entry_f = None
        try:
            inv_f = (
                float(invalidation) if invalidation is not None and invalidation != "" else None
            )
        except (TypeError, ValueError):
            inv_f = None
        try:
            rp = float(risk_pct)
        except (TypeError, ValueError):
            rp = 1.0
        try:
            eq = float(account_equity)
        except (TypeError, ValueError):
            eq = 10_000.0

        levels: dict[str, Any] | None = None
        want_levels = bool(use_levels) or (inv_f is None and (ticker or "").strip())
        if want_levels and (ticker or "").strip():
            try:
                lv = self._tv_levels(self._tk(ticker), timeframe=timeframe or "D")
                raw = lv.get("value") if isinstance(lv, dict) else None
                if isinstance(raw, dict):
                    levels = raw
                    if entry_f is None:
                        entry_f = raw.get("price") or raw.get("last") or raw.get("current_price")
                        try:
                            entry_f = float(entry_f) if entry_f is not None else None
                        except (TypeError, ValueError):
                            entry_f = None
            except Exception:
                levels = None

        if want_levels or levels is not None:
            val = compute_position_size_from_levels(
                entry=entry_f,
                levels=levels,
                risk_pct=rp,
                account_equity=eq,
                side=side or "long",
                invalidation=inv_f,
            )
        else:
            if entry_f is None or inv_f is None:
                return {
                    "tool": "position_size",
                    "as_of": _now_iso(),
                    "error": "entry and invalidation required (or ticker + use_levels)",
                }
            val = compute_position_size(
                entry=entry_f,
                invalidation=inv_f,
                risk_pct=rp,
                account_equity=eq,
                side=side or "long",
            )
        if isinstance(val, dict) and val.get("error"):
            return _wrap("position_size", "position_size", val)
        return _wrap("position_size", "position_size", val)

    def _elliott_wave(
        self,
        ticker: str = "",
        enable: bool | None = None,
        closes: list | None = None,
        period: str = "6mo",
    ) -> dict[str, Any]:
        """Optional Elliott impulse (flag-gated). Prefer enable=true or env flag."""
        from src.analysis.elliott_wave import detect_elliott

        series: list[Any]
        if closes is not None:
            series = list(closes)
        elif (ticker or "").strip():
            try:
                from src.analysis.toolkit import get_ohlcv

                o = get_ohlcv(self._tk(ticker), period=period or "6mo", interval="1d")
                # Prefer close series if present; else skip with reason
                bars = o.get("closes") or o.get("close") or o.get("history_closes")
                if not bars and isinstance(o.get("bars"), list):
                    bars = [b.get("close") for b in o["bars"] if isinstance(b, dict)]
                if not bars:
                    # Best-effort: yfinance path often only returns summary fields
                    hist = None
                    try:
                        from src.analysis.toolkit import _get_history

                        hist = _get_history(self._tk(ticker), period=period or "6mo", interval="1d")
                    except Exception:
                        hist = None
                    if hist is not None and hasattr(hist, "Close"):
                        bars = list(hist["Close"].dropna().astype(float).values)
                    elif hist is not None and hasattr(hist, "close"):
                        bars = list(hist["close"].dropna().astype(float).values)
                series = list(bars or [])
            except Exception as e:
                return _err("elliott_wave", e)
        else:
            return {
                "tool": "elliott_wave",
                "as_of": _now_iso(),
                "error": "ticker or closes required",
            }

        val = detect_elliott(series, enable=enable)
        if (ticker or "").strip():
            val = dict(val)
            val["ticker"] = self._tk(ticker) if ticker else ticker
        return _wrap("elliott_wave", "elliott_wave", val)

    def _chase_guard(self, ticker: str) -> dict[str, Any]:
        from src.analysis.toolkit import get_ohlcv, get_technicals

        t = self._tk(ticker)
        # Warm hist once, then ohlcv + technicals in parallel (shared hist cache).
        try:
            from src.analysis.toolkit import _get_history

            _get_history(t, period="3mo", interval="1d")
        except Exception:
            pass

        o: dict[str, Any] = {}
        tech: dict[str, Any] = {}

        def _o() -> dict[str, Any]:
            return get_ohlcv(t, period="3mo")

        def _tech() -> dict[str, Any]:
            return get_technicals(t, period="3mo")

        try:
            with ThreadPoolExecutor(
                max_workers=2, thread_name_prefix="era-chase"
            ) as ex:
                fo = ex.submit(_o)
                ft = ex.submit(_tech)
                o = fo.result()
                tech = ft.result()
        except Exception:
            o = _o()
            tech = _tech()
        change = float(o.get("change_pct") or 0)
        flags = []
        if abs(change) >= 10:
            flags.append("day_move_ge_10pct")
        if abs(change) >= 5:
            flags.append("day_move_ge_5pct")
        rvol = o.get("volume_ratio")
        if rvol and float(rvol) >= 2:
            flags.append("rvol_ge_2")
        return _wrap(
            "chase_guard",
            "ohlcv+technicals",
            {
                "ticker": t,
                "change_pct": change,
                "volume_ratio": rvol,
                "flags": flags,
                "chase_risk": "high"
                if "day_move_ge_10pct" in flags
                else ("elevated" if flags else "low"),
                "technicals_excerpt": {
                    k: tech.get(k) for k in list(tech.keys())[:12] if k not in ("error",)
                }
                if isinstance(tech, dict)
                else {},
            },
        )

    def _glossary(self, term: str) -> dict[str, Any]:
        glossary = {
            "iv": "Implied volatility: market's expected move priced into options.",
            "iv rank": "Where current IV sits vs its past range (0-100).",
            "gex": "Dealer gamma exposure: options positioning that can dampen or amplify moves.",
            "rvol": "Relative volume: today's volume vs recent average.",
            "vcp": "Volatility contraction pattern: tightening ranges before breakout (Minervini).",
            "atr": "Average true range: typical daily range size.",
            "rsi": "Relative strength index: momentum oscillator 0-100.",
            "short interest": "Shares sold short as % of float; high SI can fuel squeezes.",
            "days to cover": "Short interest / average daily volume.",
            "dark pool": "Off-exchange prints; FINRA short volume is a free proxy slice.",
            "8-k": "SEC form for material events (offerings, guidance, M&A, etc).",
            "form 4": "Insider trade disclosure.",
            "13f": "Quarterly institutional holdings report.",
            "fomc": "Fed rate decision meeting.",
            "opex": "Options expiration (monthly/weekly).",
            "rth": "Regular trading hours 9:30-16:00 ET.",
            "ah": "After-hours session.",
        }
        key = (term or "").strip().lower()
        defn = glossary.get(key)
        if not defn:
            # fuzzy: substring
            for k, v in glossary.items():
                if key in k or k in key:
                    defn = v
                    key = k
                    break
        return _wrap(
            "glossary",
            "local",
            {"term": key, "definition": defn or "Unknown term in local glossary."},
        )

    # ── deep research ─────────────────────────────────────────────────

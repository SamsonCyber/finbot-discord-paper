"""ChartToolsMixin: handler methods for ToolRegistry."""

from __future__ import annotations

import logging
from typing import Any

from .common import _now_iso, _wrap

log = logging.getLogger(__name__)


class ChartToolsMixin:
    def _chart_envelope(self, tool: str, value: dict[str, Any]) -> dict[str, Any]:
        """Wrap chart result; surface attachment_path for agent loop / Discord."""
        source = value.get("source") or "none"
        out = _wrap(tool, f"chart:{source}", value)
        path = value.get("image_path")
        if path and value.get("image_ready"):
            out["attachment_path"] = path
        if value.get("error") and not value.get("image_ready"):
            out["error"] = value["error"]
        return out

    def _chart_tv_multi(
        self,
        ticker: str,
        timeframes: list[str] | None = None,
        timeframes_csv: str = "",
    ) -> dict[str, Any]:
        """Multi-timeframe chart bundle: 1 chart per TF, all images attached.

        TA / chart requests always bundle 2+ timeframes (default D + W) so the
        reply carries the picture, the timeframes, and the explanation in one
        Discord delivery.
        """
        from src.agent.chart_tools import fetch_chart_sync
        from src.agent.user_prefs import resolve_chart_prefer_tv

        # Resolve ticker / honor "last" memory
        try:
            t, _default_tf, notes = self._resolve_chart_target(ticker, None)
        except ValueError as e:
            return {
                "tool": "chart_tv_multi",
                "as_of": _now_iso(),
                "error": str(e),
            }

        # Parse timeframes (list first, csv fallback, then default D + W)
        tfs: list[str] = []
        if isinstance(timeframes, list):
            for x in timeframes:
                if x and str(x).strip():
                    tfs.append(str(x).strip().upper())
        if not tfs and timeframes_csv:
            for part in str(timeframes_csv).replace(";", ",").split(","):
                p = part.strip().upper()
                if p:
                    tfs.append(p)
        if not tfs:
            tfs = ["D", "W"]
        # Dedupe, cap at 4 to bound cost
        seen: set[str] = set()
        tfs_dedup: list[str] = []
        for tf in tfs:
            if tf not in seen:
                seen.add(tf)
                tfs_dedup.append(tf)
        tfs_dedup = tfs_dedup[:4]

        prefer_tv = resolve_chart_prefer_tv(None)
        # Sequential TF captures on purpose: one TradingView Desktop window.
        # Parallel ThreadPoolExecutor used to thrash the singleton CDP lock
        # and force capture-busy / matplotlib fallback under multi-user load.
        # MTF keeps the longer TV budget (fail_fast=False) per timeframe.
        charts: list[dict[str, Any]] = []
        attachment_paths: list[str] = []

        for tf in tfs_dedup:
            try:
                _t, tf_resolved, _notes = self._resolve_chart_target(ticker, tf)
            except ValueError:
                _t, tf_resolved = t, tf
            try:
                v = fetch_chart_sync(
                    _t,
                    tf_resolved,
                    prefer_tv=prefer_tv,
                    allow_fallback=True,
                    fail_fast=False,
                )
            except Exception as e:
                v = {
                    "ticker": t,
                    "timeframe": tf,
                    "image_ready": False,
                    "error": str(e)[:120],
                }
            v["applied_timeframe"] = v.get("applied_timeframe") or tf_resolved
            if v.get("image_ready"):
                self._remember_chart(_t, tf_resolved, v.get("source") or "tv", notes)
            if v.get("image_path") and v.get("image_ready"):
                attachment_paths.append(str(v["image_path"]))
            charts.append(
                {
                    "ticker": v.get("ticker") or t,
                    "timeframe": v.get("applied_timeframe") or tf,
                    "image_path": v.get("image_path"),
                    "image_ready": bool(v.get("image_ready")),
                    "source": v.get("source"),
                    "bytes_len": v.get("bytes_len"),
                    "error": v.get("error"),
                    "note": v.get("note"),
                    "is_backup": bool(v.get("is_backup")),
                }
            )

        out = _wrap(
            "chart_tv_multi",
            f"chart:{charts[0]['source'] if charts and charts[0].get('source') else 'none'}",
            {
                "ticker": t,
                "timeframes": tfs_dedup,
                "charts": charts,
                "chart_notes": notes,
                "ready_count": sum(1 for c in charts if c.get("image_ready")),
                "error_count": sum(1 for c in charts if c.get("error")),
                "note": (
                    f"{sum(1 for c in charts if c.get('image_ready'))}/{len(charts)} charts ready"
                    + (f"; chart_notes={notes}" if notes else "")
                ),
            },
        )
        if attachment_paths:
            out["attachment_paths"] = attachment_paths
        if all(not c.get("image_ready") for c in charts):
            # All failed: surface the first error so model can fall back to explain_ta
            first_err = next(
                (c.get("error") for c in charts if c.get("error")), "all charts unavailable"
            )
            out["error"] = first_err
        return out

    def _resolve_tf(self, timeframe: str | None = None) -> str:
        from src.agent.user_prefs import resolve_chart_timeframe

        return resolve_chart_timeframe(timeframe)

    def _resolve_chart_target(
        self, ticker: str, timeframe: str | None = None
    ) -> tuple[str, str, str]:
        """Resolve ticker/TF; honor last/same chart memory + user defaults.

        Returns (ticker, timeframe, chart_notes).
        """
        from src.agent.user_prefs import bound_prefs

        notes = (bound_prefs().get("chart_notes") or "").strip()
        raw = (ticker or "").strip()
        low = raw.lower()
        mem, uid = self._mem_for_bound_user()
        if low in {"last", "same", "prev", "previous", "again", ""} or (
            low in {"it", "that"} and not (bound_prefs().get("default_ticker") or "")
        ):
            last = mem.get_last_chart(uid) if mem and uid else None
            if not last:
                # fall through to default_ticker if any
                dt = (bound_prefs().get("default_ticker") or "").strip()
                if not dt:
                    raise ValueError("no last chart on file; name a ticker")
                t = self._tk(dt)
                tf = self._resolve_tf(timeframe)
                return t, tf, notes
            t = self._tk(last["ticker"])
            # Prefer last chart TF unless model passed a non-default explicit TF
            tf_in = (timeframe or "").strip()
            if not tf_in or tf_in.upper() in {
                "D",
                "1D",
                "DEFAULT",
                "PREF",
                "PREFERRED",
                "LAST",
                "SAME",
            }:
                tf = last.get("timeframe") or self._resolve_tf(None)
            else:
                tf = self._resolve_tf(tf_in)
            if last.get("chart_notes") and not notes:
                notes = last["chart_notes"]
            return t, tf, notes
        # default_ticker when they say "it"
        if low in {"it", "that"}:
            dt = (bound_prefs().get("default_ticker") or "").strip()
            if dt:
                raw = dt
        t = self._tk(raw)
        tf = self._resolve_tf(timeframe)
        return t, tf, notes

    def _remember_chart(
        self, ticker: str, timeframe: str, source: str, chart_notes: str = ""
    ) -> None:
        mem, uid = self._mem_for_bound_user()
        if not mem or not uid:
            return
        try:
            mem.record_chart(uid, ticker, timeframe, source=source, chart_notes=chart_notes)
        except Exception as e:
            import logging

            logging.getLogger("equity_research.agent").warning("record_chart failed user=%s: %s", uid, e)

    def _chart(
        self,
        ticker: str,
        timeframe: str = "D",
        *,
        tool_name: str = "chart",
        force_local: bool = False,
    ) -> dict[str, Any]:
        """One chart tool: TV || matplotlib race; first valid PNG wins."""
        from src.agent.chart_tools import fetch_chart_sync
        from src.agent.user_prefs import resolve_chart_prefer_tv

        try:
            t, tf, notes = self._resolve_chart_target(ticker, timeframe)
        except ValueError as e:
            return {"tool": tool_name, "as_of": _now_iso(), "error": str(e)}
        prefer_tv = False if force_local else resolve_chart_prefer_tv(None)
        from src.analysis.chart_snapshot import attach_source_fields

        value = attach_source_fields(
            fetch_chart_sync(
                t, tf, prefer_tv=prefer_tv, allow_fallback=True, fail_fast=True
            )
        )
        value["applied_timeframe"] = tf
        value["chart_notes"] = notes
        value["levels_style"] = notes
        if value.get("image_ready"):
            self._remember_chart(t, tf, value.get("source") or "none", notes)
        return self._chart_envelope(tool_name, value)

    def _chart_tv(self, ticker: str, timeframe: str = "D") -> dict[str, Any]:
        # Alias of _chart (kept for prompts / older model transcripts).
        return self._chart(ticker, timeframe, tool_name="chart_tv", force_local=False)

    def _chart_quick(self, ticker: str, timeframe: str = "D") -> dict[str, Any]:
        # Alias: same core forced local-only (legacy name).
        return self._chart(ticker, timeframe, tool_name="chart_quick", force_local=True)

    def _describe_chart_image(
        self,
        path: str = "",
        ticker: str = "",
        timeframe: str = "D",
        prompt: str = "",
    ) -> dict[str, Any]:
        """MiniMax vision on a chart PNG under data/agent_charts only (path sandbox)."""
        from src.agent.chart_tools import chart_dir, resolve_safe_chart_image
        from src.agent.vision_minimax import describe_image_file, vision_enabled

        if not vision_enabled():
            return {
                "tool": "describe_chart_image",
                "as_of": _now_iso(),
                "error": "FINBOT_CHART_VISION disabled",
            }

        img_path = (path or "").strip()
        t = (ticker or "").strip().upper()
        tf = (timeframe or "D").strip() or "D"

        if not img_path:
            try:
                t2, tf2, _notes = self._resolve_chart_target(ticker or "last", timeframe or None)
                t, tf = t2, tf2
            except ValueError:
                pass
            try:
                d = chart_dir()
                candidates = sorted(
                    list(d.glob(f"{t}_*.png")) + list(d.glob(f"{t}_*.jpg")),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                if candidates:
                    img_path = str(candidates[0])
            except Exception:
                pass

        if not img_path:
            return {
                "tool": "describe_chart_image",
                "as_of": _now_iso(),
                "error": "no image path; call chart first or pass path= under agent_charts",
            }

        try:
            safe = resolve_safe_chart_image(img_path)
            img_path = str(safe)
        except ValueError as e:
            return {
                "tool": "describe_chart_image",
                "as_of": _now_iso(),
                "error": f"path denied: {e}",
            }

        result = describe_image_file(
            img_path,
            prompt=(prompt or None),
            ticker=t or None,
            timeframe=tf or None,
        )
        if not result.get("ok"):
            return {
                "tool": "describe_chart_image",
                "as_of": _now_iso(),
                "error": result.get("error") or "vision failed",
                "path": img_path,
            }
        return _wrap(
            "describe_chart_image",
            f"vision:{result.get('provider') or 'minimax'}",
            {
                "path": img_path,
                "ticker": t,
                "timeframe": tf,
                "vision_read": result.get("text"),
                "model": result.get("model"),
                "provider": result.get("provider"),
                "usage": result.get("usage"),
                "note": "Visual structure from MiniMax M3. Tape prices still come from market tools.",
            },
        )

    def _tv_levels(self, ticker: str, timeframe: str = "D") -> dict[str, Any]:
        from src.agent.chart_tools import grounded_levels
        from src.agent.user_prefs import bound_prefs

        try:
            t, tf, notes = self._resolve_chart_target(ticker, timeframe)
        except ValueError as e:
            return {"tool": "tv_levels", "as_of": _now_iso(), "error": str(e)}
        levels = grounded_levels(t, tf)
        if isinstance(levels, dict):
            levels = dict(levels)
            levels["chart_notes"] = notes or (bound_prefs().get("chart_notes") or "")
            levels["levels_style"] = levels["chart_notes"]
        return _wrap("tv_levels", "yfinance_pivots", levels)

    def _explain_ta(self, ticker: str, timeframe: str = "D") -> dict[str, Any]:
        from src.agent.chart_tools import explain_ta_from_tools

        try:
            t, tf, notes = self._resolve_chart_target(ticker, timeframe)
        except ValueError as e:
            return {"tool": "explain_ta", "as_of": _now_iso(), "error": str(e)}
        out = explain_ta_from_tools(t, tf)
        if isinstance(out, dict) and notes:
            out = dict(out)
            out["chart_notes"] = notes
        return _wrap("explain_ta", "ohlcv+technicals", out)

    def _compare_tickers(
        self,
        tickers: list | str | None = None,
        tickers_csv: str = "",
    ) -> dict[str, Any]:
        """Side-by-side light snapshot for compare intent."""
        from src.agent.safe_ticker import safe_ticker

        names: list[str] = []
        # Models pass tickers as list OR "A,B" string; accept both.
        if isinstance(tickers, str) and tickers.strip():
            tickers_csv = f"{tickers_csv},{tickers}" if tickers_csv else tickers
            tickers = None
        if isinstance(tickers, list):
            for x in tickers:
                t = safe_ticker(str(x))
                if t and t not in names:
                    names.append(t)
        if tickers_csv:
            for part in str(tickers_csv).replace(";", ",").split(","):
                t = safe_ticker(part.strip())
                if t and t not in names:
                    names.append(t)
        names = names[:6]
        if len(names) < 2:
            return {
                "tool": "compare_tickers",
                "as_of": _now_iso(),
                "error": "need 2+ tickers (e.g. NVDA,AMD)",
            }

        def _row(t: str) -> dict[str, Any]:
            try:
                from src.analysis.toolkit import get_ohlcv, get_technicals

                o = get_ohlcv(t, period="6mo")
                row: dict[str, Any] = {
                    "ticker": t,
                    "price": o.get("current_price") or o.get("price"),
                    "change_pct": o.get("change_pct"),
                    "high_52w": o.get("high_52w") or o.get("fifty_two_week_high"),
                    "low_52w": o.get("low_52w") or o.get("fifty_two_week_low"),
                    "volume_ratio": o.get("volume_ratio"),
                }
                try:
                    tech = get_technicals(t, period="6mo")
                    if isinstance(tech, dict):
                        rsi = tech.get("rsi") or tech.get("RSI")
                        # Prefer scalar — full series bloats Discord tool payloads.
                        if isinstance(rsi, dict) and "value" in rsi:
                            row["rsi"] = rsi.get("value")
                        else:
                            row["rsi"] = rsi
                except Exception as e:
                    log.debug("compare_tickers technicals skipped for %s: %s", t, e)
                return row
            except Exception as e:
                return {"ticker": t, "error": str(e)[:120]}

        # Parallel per-ticker (same fields as serial path).
        by_ticker: dict[str, dict[str, Any]] = {}
        try:
            from concurrent.futures import ThreadPoolExecutor, as_completed

            workers = min(6, max(2, len(names)))
            with ThreadPoolExecutor(
                max_workers=workers, thread_name_prefix="era-compare"
            ) as ex:
                futs = {ex.submit(_row, t): t for t in names}
                for fut in as_completed(futs):
                    t = futs[fut]
                    by_ticker[t] = fut.result()
        except Exception:
            for t in names:
                by_ticker[t] = _row(t)
        rows = [by_ticker[t] for t in names if t in by_ticker]
        return _wrap(
            "compare_tickers",
            "yfinance",
            {
                "tickers": names,
                "rows": rows,
                "note": "Side-by-side snapshot. Tag VERIFIED for tool fields. Short prose table.",
            },
        )

    def _get_chart_history(self, limit: int = 5) -> dict[str, Any]:
        mem, uid = self._mem_for_bound_user()
        if not mem:
            return {
                "tool": "get_chart_history",
                "as_of": _now_iso(),
                "error": "no user session bound",
            }
        hist = mem.get_chart_history(uid, limit=int(limit) if limit else 5)
        last = hist[0] if hist else None
        return _wrap(
            "get_chart_history",
            "agent_memory",
            {"history": hist, "last": last, "count": len(hist)},
        )

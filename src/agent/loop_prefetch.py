"""Prefetch wave for ResearchAgent turns.

Runs chart/heatmap/scan/macro/lookup/sec/earnings jobs against TurnState.
"""
from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from typing import Any

from src.agent.intent import (
    BANTER,
    CASUAL,
    CHART,
    DEEP,
    RESEARCH,
    SCAN,
    WHY_MOVE,
    is_scan_meta_text,
)
from src.agent.turn_state import TurnState

log = logging.getLogger("equity_research.agent")


def _fmt_slim_filings(filings: list[Any]) -> list[str]:
    """Build the compact bullet list of recent filings for a SEC prefetch rail."""
    slim: list[str] = []
    for f in filings[:4]:
        if not isinstance(f, dict):
            continue
        slim.append(
            f"{f.get('form')} {f.get('filed') or ''} "
            f"{(f.get('summary') or f.get('description') or '')[:50]}".strip()
        )
    return slim


class PrefetchRunner:
    """Bound to one TurnState; methods are independent and may run in parallel."""

    def __init__(self, st: TurnState) -> None:
        self.st = st


    def prefetch_chart(self) -> None:
        """Materialize a PNG for CHART intent and for casual 'about TICKER'.

        Models often claim image_ready without calling chart, or skip
        tool_calls after the image is ready. Always attach a real file when
        we say there is a chart.
        """
        # CHART always; CASUAL when a subject ticker is present (tell me about X)
        if self.st.intent.kind == CHART:
            pass
        elif self.st.intent.kind == CASUAL and (self.st.intent.tickers or self.st.active_ticker):
            pass
        else:
            return
        ticker = (self.st.intent.tickers[0] if self.st.intent.tickers else None) or self.st.active_ticker
        if not ticker:
            return
        try:
            from src.agent.user_prefs import resolve_chart_timeframe

            tf = resolve_chart_timeframe(None)
            # Parallel: chart capture is wall-bound (TV ~25s); OHLCV is
            # independent and used only for caption/levels. Serializing
            # them added full OHLCV latency after every chart.
            # One copy_context per job — Context.run is not re-entrant across
            # parallel workers (shared ctx raises "already entered").
            def _call_chart():
                return self.st.agent.tools.call(
                    "chart",
                    {"ticker": ticker, "timeframe": tf},
                    is_owner=self.st.is_owner,
                )

            def _call_ohlcv():
                return self.st.agent.tools.call(
                    "get_ohlcv",
                    {"ticker": ticker, "period": "6mo"},
                    is_owner=self.st.is_owner,
                )

            with ThreadPoolExecutor(
                max_workers=2, thread_name_prefix="era-chart-pre"
            ) as ex:
                f_chart = ex.submit(copy_context().run, _call_chart)
                f_ohlcv = ex.submit(copy_context().run, _call_ohlcv)
                res = f_chart.result()
                try:
                    ohlcv_res = f_ohlcv.result()
                except Exception as e_ohlcv:
                    ohlcv_res = {"error": f"{type(e_ohlcv).__name__}: {e_ohlcv}"}

            self.st.collect_attachment(res)
            self.st.used_tools.append(
                {
                    "name": "chart",
                    "arguments": {"ticker": ticker, "timeframe": tf},
                    "prefetched": True,
                    "value": (
                        {
                            "ticker": (res.get("value") or {}).get("ticker")
                            if isinstance(res.get("value"), dict)
                            else ticker,
                            "image_ready": (res.get("value") or {}).get("image_ready")
                            if isinstance(res.get("value"), dict)
                            else None,
                            "source": (res.get("value") or {}).get("source")
                            if isinstance(res.get("value"), dict)
                            else None,
                        }
                        if isinstance(res, dict)
                        else {"ticker": ticker}
                    ),
                }
            )
            val = res.get("value") if isinstance(res.get("value"), dict) else {}
            source = val.get("source") or res.get("source") or "none"
            # Only claim "queued" when a real file landed in attachments
            ready = bool(self.st.attachments) and bool(
                val.get("image_ready") or res.get("attachment_path") or val.get("image_path")
            )
            if val.get("image_ready") and not self.st.attachments:
                log.warning(
                    "chart image_ready but no attachable file user=%s ticker=%s path=%s",
                    self.st.user_id,
                    ticker,
                    val.get("image_path") or res.get("attachment_path"),
                )

            # Ground numbers for caption (OHLCV pull already ran in parallel).
            # chase/tech are optional model tools — do not serialize them here.
            ohlcv_val: dict[str, Any] = {}
            chase_val: dict[str, Any] = {}
            tech_val: dict[str, Any] = {}
            try:
                from src.agent.chart_read import (
                    chart_prefetch_grounding_message,
                    format_chart_read,
                    unwrap_tool_value,
                )

                try:
                    if not (isinstance(ohlcv_res, dict) and ohlcv_res.get("error")):
                        ohlcv_val = unwrap_tool_value(ohlcv_res)
                except Exception as e_ohlcv:
                    log.debug("chart prefetch get_ohlcv skip: %s", e_ohlcv)
                # Always register get_ohlcv for price rail on chart turns so
                # ASTS @ $x is not shredded when chart_tv alone is present.
                ohlcv_tool_val: dict[str, Any] = {"ticker": str(ticker).upper()}
                if ohlcv_val.get("current_price") is not None:
                    ohlcv_tool_val["current_price"] = ohlcv_val.get("current_price")
                    ohlcv_tool_val["change_pct"] = ohlcv_val.get("change_pct")
                self.st.used_tools.append(
                    {
                        "name": "get_ohlcv",
                        "arguments": {"ticker": ticker, "period": "6mo"},
                        "prefetched": True,
                        "value": ohlcv_tool_val,
                    }
                )

                # Deterministic Discord text if the model returns empty
                if ohlcv_val and ohlcv_val.get("current_price") is not None:
                    self.st.chart_fallback_text = format_chart_read(
                        str(val.get("ticker") or ticker),
                        ohlcv_val,
                        chase=None,
                        tech=None,
                        read=(
                            f"{str(val.get('ticker') or ticker).upper()} chart "
                            f"({tf}). Levels and tape below are tool-grounded; "
                            "wait for confirmation at the marked break / fail lines."
                        ),
                    )

                ground = chart_prefetch_grounding_message(
                    str(val.get("ticker") or ticker),
                    str(val.get("timeframe") or tf),
                    {
                        "image_ready": ready,
                        "attachment_path": res.get("attachment_path") or val.get("image_path"),
                        "source": source,
                        "vision_read": val.get("vision_read"),
                        "vision_error": val.get("vision_error"),
                    },
                    ohlcv=ohlcv_val,
                    chase=chase_val,
                    tech=tech_val,
                )
            except Exception as e_ground:
                log.warning(
                    "chart read skeleton failed user=%s: %s: %s",
                    self.st.user_id,
                    type(e_ground).__name__,
                    e_ground,
                )
                # Fallback: short attach note without JSON plumbing dump
                ground = (
                    f"[CHART READ] {ticker} @ {tf}. "
                    + (
                        "Discord already has the chart image queued. "
                        if ready
                        else "No chart image this turn. "
                    )
                    + "Write a human-readable chart take (header, 2-3 sentence read, "
                    "Today, Levels that matter, What I'm watching, chase risk). "
                    "No image_ready / is_backup dumps. Never reply empty."
                )

            self.st.messages.append({"role": "user", "content": ground})
            log.info(
                "chart prefetch user=%s ticker=%s ready=%s source=%s attachments=%s "
                "is_backup=%s skeleton=%s",
                self.st.user_id,
                ticker,
                ready,
                source,
                len(self.st.attachments),
                bool(val.get("is_backup")),
                bool(self.st.chart_fallback_text),
            )
        except Exception as e:
            log.warning(
                "chart prefetch failed user=%s: %s: %s",
                self.st.user_id,
                type(e).__name__,
                e,
            )

    def prefetch_heatmap(self) -> None:
        """Force market_heatmap PNG for path=heatmap (models skip the tool).

        'hows the space sector doing' must ship a treemap attach, not a
        free multi-name tape essay with zero tools.
        """
        if getattr(self.st.intent, "path", None) != "heatmap":
            return
        # Parse mode/theme from intent.hint (set by classify_intent)
        hint = (self.st.intent.hint or "").lower()
        mode = "market"
        theme = ""
        if "mode=themes" in hint:
            mode = "themes"
        elif "mode=sectors" in hint:
            mode = "sectors"
        m_th = re.search(r"theme=([a-z0-9_]+)", hint)
        if m_th:
            theme = m_th.group(1)
        args: dict[str, Any] = {"mode": mode}
        if theme and mode == "themes":
            args["theme"] = theme
        try:
            res = self.st.agent.tools.call("market_heatmap", args, is_owner=self.st.is_owner)
            self.st.collect_attachment(res)
            self.st.used_tools.append(
                {
                    "name": "market_heatmap",
                    "arguments": args,
                    "prefetched": True,
                    "value": {
                        "mode": mode,
                        "theme": theme or None,
                        "image_ready": bool(
                            (res.get("value") or {}).get("image_ready")
                            if isinstance(res.get("value"), dict)
                            else res.get("image_ready")
                        ),
                        "n_cells": (
                            (res.get("value") or {}).get("n_cells")
                            if isinstance(res.get("value"), dict)
                            else None
                        ),
                    },
                }
            )
            val = res.get("value") if isinstance(res.get("value"), dict) else {}
            ready = bool(self.st.attachments) and bool(
                val.get("image_ready") or res.get("attachment_path") or val.get("image_path")
            )
            leaders = val.get("leaders") or []
            laggards = val.get("laggards") or []
            title = val.get("title") or f"Heatmap ({mode})"

            def _fmt_rows(rows: list[Any], n: int = 5) -> str:
                lines: list[str] = []
                for row in rows[:n]:
                    if not isinstance(row, dict):
                        continue
                    sym = row.get("symbol") or "?"
                    chg = row.get("change_pct")
                    grp = row.get("theme") or row.get("sector") or ""
                    if chg is None:
                        continue
                    sign = "+" if float(chg) >= 0 else ""
                    extra = f" ({grp})" if grp else ""
                    lines.append(f"- **{sym}** {sign}{float(chg):.2f}%{extra}")
                return "\n".join(lines) if lines else "- (none)"

            body_lines = [
                f"**{title}** — tool-grounded (paper only)",
                "",
                f"Mode: `{mode}`"
                + (f" · theme: `{theme}`" if theme else ""),
                f"Cells: {val.get('n_cells') or '?'}",
                "",
                "**Leaders**",
                _fmt_rows(leaders if isinstance(leaders, list) else []),
                "",
                "**Laggards**",
                _fmt_rows(laggards if isinstance(laggards, list) else []),
            ]
            if val.get("rotation_signal"):
                body_lines.extend(["", f"Rotation: {val.get('rotation_signal')}"])
            if ready:
                body_lines.extend(
                    [
                        "",
                        "Heatmap image is attached to this Discord message.",
                    ]
                )
            else:
                body_lines.extend(
                    [
                        "",
                        "Heatmap image failed this turn; numbers above still from tool.",
                    ]
                )
            self.st.heatmap_fallback_text = "\n".join(body_lines)

            # Inject as tool-result context so model must not invent tape
            ground = (
                f"[HEATMAP PREFETCH] mode={mode}"
                + (f" theme={theme}" if theme else "")
                + f" image_ready={ready} n_cells={val.get('n_cells')}. "
                "Discord will attach the PNG if image_ready. "
                "Write 3-8 bullets from leaders/laggards ONLY. "
                "Do not invent prices. Do not replace this with a free multi-name "
                "tape essay for tickers not in the tool result. "
                "If image_ready, say the heatmap is attached."
            )
            # Pass slim leaders for model
            if leaders:
                ground += "\nLeaders: " + ", ".join(
                    f"{r.get('symbol')} {r.get('change_pct')}%"
                    for r in leaders[:6]
                    if isinstance(r, dict)
                )
            if laggards:
                ground += "\nLaggards: " + ", ".join(
                    f"{r.get('symbol')} {r.get('change_pct')}%"
                    for r in laggards[:5]
                    if isinstance(r, dict)
                )
            self.st.messages.append({"role": "user", "content": ground})
            log.info(
                "heatmap prefetch user=%s mode=%s theme=%s ready=%s cells=%s att=%s",
                self.st.user_id,
                mode,
                theme or "-",
                ready,
                val.get("n_cells"),
                len(self.st.attachments),
            )
        except Exception as e:
            log.warning(
                "heatmap prefetch failed user=%s: %s: %s",
                self.st.user_id,
                type(e).__name__,
                e,
            )

    def prefetch_scan_meta(self) -> None:
        """Force list_scan_presets for catalog asks so the model cannot invent tool-name dumps."""
        if self.st.intent.kind != SCAN and not is_scan_meta_text(self.st.text):
            return
        if self.st.intent.path != "scan_meta" and not is_scan_meta_text(self.st.text):
            return
        try:
            res = self.st.agent.tools.call("list_scan_presets", {}, is_owner=self.st.is_owner)
            self.st.used_tools.append(
                {
                    "name": "list_scan_presets",
                    "arguments": {},
                    "prefetched": True,
                }
            )
            val = res.get("value") if isinstance(res.get("value"), dict) else res
            presets = []
            if isinstance(val, dict):
                presets = val.get("presets") or []
            ids: list[str] = []
            if isinstance(presets, list):
                for p in presets[:40]:
                    if isinstance(p, dict) and p.get("id"):
                        ids.append(str(p["id"]))
                    elif isinstance(p, str):
                        ids.append(p)
            if not ids and isinstance(val, dict):
                by_cat = val.get("by_category") or {}
                if isinstance(by_cat, dict):
                    for names in by_cat.values():
                        if isinstance(names, list):
                            ids.extend(str(x) for x in names[:20])
            ground = (
                "[SCAN PRESETS — tool result, data plane]\n"
                "list_scan_presets already ran. Answer the user with these preset ids "
                "grouped by category. Do NOT print tool names like "
                "'list_scan_presets → list_tool'. Do NOT invent presets.\n"
                f"preset_ids: {', '.join(ids[:40]) if ids else '(none — say catalog unavailable)'}\n"
                f"raw_summary: ok={isinstance(val, dict) and val.get('ok')} "
                f"count={isinstance(val, dict) and val.get('count')}"
            )
            self.st.messages.append({"role": "user", "content": ground})
        except Exception as e:
            log.warning(
                "scan meta prefetch failed user=%s: %s: %s",
                self.st.user_id,
                type(e).__name__,
                e,
            )

    def prefetch_scan_run(self) -> None:
        """Force run_scan / run_crypto_scan on normal SCAN turns (not catalog meta).

        Market screens execute in the turn, not only when the model remembers to
        call a tool. Mirrors the chart/macro prefetch pattern. Equity vs crypto
        is inferred from the request; the grounded result block stops the model
        hallucinating scan hits.
        """
        if self.st.intent.kind != SCAN:
            return
        if self.st.intent.path == "scan_meta" or is_scan_meta_text(self.st.text):
            return
        try:
            from src.agent.scan_request import (
                format_scan_prefetch_block,
                infer_scan_request,
            )

            req = infer_scan_request(self.st.text)
            mode = req.get("mode") or "equity"
            preset = str(req.get("preset") or "volume_surge")
            lim = int(req.get("limit") or 12)
            if mode == "crypto":
                tool_name = "run_crypto_scan"
                args: dict[str, Any] = {"limit": lim}
            else:
                tool_name = "run_scan"
                args = {"preset": preset, "limit": lim}
            res = self.st.agent.tools.call(
                tool_name, args, is_owner=self.st.is_owner
            )
            self.st.used_tools.append(
                {
                    "name": tool_name,
                    "arguments": args,
                    "prefetched": True,
                }
            )
            val = res.get("value") if isinstance(res.get("value"), dict) else res
            if not isinstance(val, dict):
                val = {"ok": False, "results": [], "error": "empty scan payload"}
            ground = format_scan_prefetch_block(
                mode=str(mode),
                preset=preset,
                tool_name=tool_name,
                payload=val,
                limit=lim,
            )
            self.st.messages.append({"role": "user", "content": ground})
        except Exception as e:
            log.warning(
                "scan run prefetch failed user=%s: %s: %s",
                self.st.user_id,
                type(e).__name__,
                e,
            )

    def prefetch_ticker_lookup(self) -> None:
        """Search symbols before the model invents identity / no-data claims.

        CHART already prefetches OHLCV; BANTER never claims tickers.
        """
        if self.st.intent.kind == BANTER:
            return
        candidates: list[str] = []
        for t in self.st.intent.tickers or []:
            if t and t not in candidates:
                candidates.append(t)
        if self.st.active_ticker and self.st.active_ticker not in candidates:
            # Sticky only when this turn may use it (no bare ticker in text)
            if not self.st.intent.tickers or self.st.active_ticker in (self.st.intent.tickers or []):
                candidates.append(self.st.active_ticker)
        if not candidates:
            return
        # Chart path already grounds via get_ohlcv; still inject short lookup
        # for company name so the model does not guess RH / etc.
        try:
            from src.agent.ticker_lookup import format_lookup_block, lookup_ticker

            lookups = [lookup_ticker(t) for t in candidates[:4]]
            for u in lookups:
                self.st.used_tools.append(
                    {
                        "name": "ticker_lookup",
                        "arguments": {"ticker": u.get("ticker")},
                        "prefetched": True,
                        "ok": bool(u.get("ok")),
                    }
                )
                # Price-grounding treats get_ohlcv as price source; mirror when ok
                if u.get("ok") and u.get("price") is not None:
                    self.st.used_tools.append(
                        {
                            "name": "get_ohlcv",
                            "arguments": {"ticker": u.get("ticker"), "period": "5d"},
                            "prefetched": True,
                            "result_summary": {
                                "current_price": u.get("price"),
                                "change_pct": u.get("change_pct"),
                            },
                        }
                    )
            block = format_lookup_block(lookups)
            if block:
                self.st.messages.append({"role": "user", "content": block})
            # Live-market-first rail (SpaceX/SPCX and any ok lookup)
            try:
                low = (self.st.text or "").lower()
                listed = [u for u in lookups if u.get("ok") and u.get("price") is not None]
                spcx_ok = any((u.get("ticker") or "").upper() == "SPCX" for u in listed)
                if listed and (
                    spcx_ok
                    or "spacex" in low
                    or "space x" in low
                    or "private" in low
                    or "earnings" in low
                ):
                    bits = []
                    for u in listed[:4]:
                        bits.append(
                            f"{(u.get('ticker') or '?').upper()} @ {u.get('price')}"
                            + (
                                f" ({u.get('change_pct'):+.2f}%)"
                                if u.get("change_pct") is not None
                                else ""
                            )
                        )
                    self.st.messages.append(
                        {
                            "role": "user",
                            "content": (
                                "[LIVE MARKET FIRST - already ran]\n"
                                f"Live quote(s): {'; '.join(bits)}.\n"
                                "You already checked the market. Do not say private/no ticker.\n"
                                "Open with the live symbol @ price, then setup/filings as needed."
                            ),
                        }
                    )
            except Exception as e:
                log.debug("live-market-first inject skipped: %s", e)
            log.info(
                "ticker lookup prefetch user=%s tickers=%s ok=%s",
                self.st.user_id,
                [u.get("ticker") for u in lookups],
                [bool(u.get("ok")) for u in lookups],
            )
        except Exception as e:
            log.warning(
                "ticker lookup prefetch failed user=%s: %s: %s",
                self.st.user_id,
                type(e).__name__,
                e,
            )

    def prefetch_macro_rates(self) -> None:
        """Force macro tape + SEC rate aggregate on macro/rates/Fed asks.

        Models skip tools on short prompts; this is the hard rail so every
        rates/macro answer includes issuer EDGAR evidence (macro_sec_pack).
        Fed odds are best-effort when the tool exists.
        """
        from src.agent.intent import is_fed_odds_text, is_macro_rates_text

        if self.st.intent.kind == BANTER:
            return
        if self.st.intent.path != "macro_fed" and not is_macro_rates_text(self.st.text):
            return

        blocks: list[str] = []

        # 1) Tape / macro context
        try:
            mres = self.st.agent.tools.call("get_macro_context", {}, is_owner=self.st.is_owner)
            self.st.used_tools.append(
                {
                    "name": "get_macro_context",
                    "arguments": {},
                    "prefetched": True,
                }
            )
            mval = mres.get("value") if isinstance(mres.get("value"), dict) else {}
            if not isinstance(mval, dict):
                mval = {}
        except Exception as e:
            mval = {}
            log.warning(
                "macro context prefetch failed user=%s: %s: %s",
                self.st.user_id,
                type(e).__name__,
                e,
            )

        # 2) SEC rate aggregate (always on this path)
        try:
            theme = "rates"
            low = (self.st.text or "").lower()
            if any(w in low for w in ("housing", "mortgage", "homebuilder")):
                theme = "housing"
            elif any(w in low for w in ("mreit", "agency mbs", "annaly")):
                theme = "mreits"
            elif "bank" in low:
                theme = "banks"
            sres = self.st.agent.tools.call(
                "macro_sec_pack",
                {"theme": theme, "max_tickers": 6, "include_snippets": True},
                is_owner=self.st.is_owner,
            )
            self.st.used_tools.append(
                {
                    "name": "macro_sec_pack",
                    "arguments": {"theme": theme},
                    "prefetched": True,
                }
            )
            self.st.harvest_sec("macro_sec_pack", sres)
            sval = sres.get("value") if isinstance(sres.get("value"), dict) else sres
            if not isinstance(sval, dict):
                sval = {"ok": False, "error": "bad_payload"}
            from src.agent.macro_sec import format_macro_sec_block

            blocks.append(format_macro_sec_block(sval))
            log.info(
                "macro_sec_pack prefetch user=%s ok=%s theme=%s issuers=%s",
                self.st.user_id,
                sval.get("ok"),
                theme,
                sval.get("issuer_ok"),
            )
        except Exception as e:
            blocks.append(
                f"[MACRO SEC PREFETCH] failed: {type(e).__name__}: {e}. "
                "Do not invent EDGAR text."
            )
            log.warning(
                "macro_sec_pack prefetch failed user=%s: %s: %s",
                self.st.user_id,
                type(e).__name__,
                e,
            )

        # 3) Fed odds when tool exists and query is odds-shaped
        if is_fed_odds_text(self.st.text) or self.st.intent.path == "macro_fed":
            try:
                from src.agent.fed_odds import format_fed_odds_block

                res = self.st.agent.tools.call("get_fed_odds", {}, is_owner=self.st.is_owner)
                if not res.get("error") or res.get("value"):
                    self.st.used_tools.append(
                        {
                            "name": "get_fed_odds",
                            "arguments": {},
                            "prefetched": True,
                        }
                    )
                    val = res.get("value") if isinstance(res.get("value"), dict) else res
                    if not isinstance(val, dict):
                        val = {"ok": False, "error": "bad_payload"}
                    try:
                        blocks.append(format_fed_odds_block(val))
                    except Exception as e:
                        log.debug("fed odds format block failed: %s", e)
                        if val.get("ok"):
                            blocks.append(
                                f"[FED ODDS PREFETCH] {json.dumps(val, default=str)[:2500]}"
                            )
            except Exception as e:
                log.info(
                    "fed odds prefetch skipped user=%s: %s: %s",
                    self.st.user_id,
                    type(e).__name__,
                    e,
                )

        # Tape backdrop line
        if mval and not mval.get("error"):
            vix = None
            idx = mval.get("indices") or mval
            if isinstance(idx, dict):
                vrow = idx.get("^VIX") or idx.get("VIX") or {}
                if isinstance(vrow, dict):
                    vix = vrow.get("price")
            regime = mval.get("market_regime") or mval.get("regime")
            tape_bits = []
            if regime:
                tape_bits.append(f"regime={regime}")
            if vix is not None:
                tape_bits.append(f"VIX≈{vix}")
            if tape_bits:
                blocks.append("**Tape backdrop** (get_macro_context): " + ", ".join(tape_bits))

        blocks.append(
            "Answer shape: lead with the point. Include 3-6 SEC bullets from "
            "macro_sec_pack (form + filed date + rate-risk snip when present). "
            "If Fed odds block is present, quote hold/hike/cut % (no invented FedWatch). "
            "Always hike case + hold/cut case. Tag PROBABLE for snippets."
        )
        self.st.messages.append({"role": "user", "content": "\n\n".join(blocks)})
        self.st.maybe_nudge_sec_cites()

    def prefetch_sec_for_ticker(self) -> None:
        """Always pull recent EDGAR for subject tickers so answers can cite.

        Skips banter/scan/chart-only. macro_fed already ran macro_sec_pack.
        """
        if self.st.intent.kind in (BANTER, SCAN, CHART):
            return
        if self.st.intent.path == "macro_fed":
            return
        tickers: list[str] = []
        for t in self.st.intent.tickers or []:
            if t and t not in tickers:
                tickers.append(t)
        if not tickers and self.st.active_ticker and self.st.intent.kind not in (SCAN,):
            tickers = [self.st.active_ticker]
        if not tickers:
            return
        # Allowlist may omit get_sec_filings on some paths — still try if registered
        allow = self.st.intent.tool_allowlist
        if (
            allow is not None
            and "get_sec_filings" not in allow
            and "dossier_quick" not in allow
        ):
            # dossier_quick embeds SEC now; still try get_sec_filings when allowed
            if "macro_sec_pack" not in allow:
                return
        for t in tickers[:3]:
            try:
                # Prefer pack that includes SEC when on casual/research
                if allow is None or "dossier_quick" in allow:
                    if self.st.intent.kind in (CASUAL, RESEARCH, WHY_MOVE, DEEP):
                        # dossier already prefetched elsewhere? pull filings direct (cheap + cacheable)
                        pass
                if allow is not None and "get_sec_filings" not in allow:
                    # Still harvest from dossier_quick if we call it
                    if "dossier_quick" in allow and self.st.intent.kind in (CASUAL, RESEARCH):
                        dres = self.st.agent.tools.call(
                            "dossier_quick", {"ticker": t}, is_owner=self.st.is_owner
                        )
                        self.st.used_tools.append(
                            {
                                "name": "dossier_quick",
                                "arguments": {"ticker": t},
                                "prefetched": True,
                            }
                        )
                        self.st.harvest_sec("dossier_quick", dres)
                        continue
                    continue
                res = self.st.agent.tools.call(
                    "get_sec_filings",
                    {"ticker": t, "limit": 6, "form_types": "8-K,10-Q,10-K,S-1,424B"},
                    is_owner=self.st.is_owner,
                )
                self.st.used_tools.append(
                    {
                        "name": "get_sec_filings",
                        "arguments": {"ticker": t, "limit": 6},
                        "prefetched": True,
                    }
                )
                self.st.harvest_sec("get_sec_filings", res)
                val = res.get("value") if isinstance(res.get("value"), dict) else {}
                filings = (val or {}).get("filings") or []
                if filings:
                    slim = _fmt_slim_filings(filings)
                    self.st.messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"[SEC PREFETCH] get_sec_filings for {t}. "
                                f"Cite form+filed as markdown EDGAR links when relevant.\n"
                                + "\n".join(f"- {s}" for s in slim)
                            ),
                        }
                    )
                    # Pull latest 8-K body (Item-focused) so answers do not invent
                    # "SEC body: 0 of N audited, all [PROBABLE]" scorecards.
                    self._prefetch_sec_body(t, filings, allow)
            except Exception as e:
                log.warning(
                    "sec prefetch failed user=%s ticker=%s: %s: %s",
                    self.st.user_id,
                    t,
                    type(e).__name__,
                    e,
                )
        self.st.maybe_nudge_sec_cites()

    def _prefetch_sec_body(
        self, ticker: str, filings: list[Any], allow: list[str] | None
    ) -> None:
        """Pull the latest 8-K body (Item-focused) and append the SEC body rail.

        Extracted from prefetch_sec_for_ticker so the per-ticker loop stays
        readable. Guarded by the same allowlist check and per-fetch try/except.
        """
        if allow is not None and "get_sec_filing_body" not in allow:
            return
        try:
            from src.agent.news_rail import format_sec_body_prefetch_block

            body_res = self.st.agent.tools.call(
                "get_sec_filing_body",
                {
                    "ticker": ticker,
                    "form": "8-K",
                    "max_chars": 10000,
                    "focus": "2.02",
                },
                is_owner=self.st.is_owner,
            )
            self.st.used_tools.append(
                {
                    "name": "get_sec_filing_body",
                    "arguments": {
                        "ticker": ticker,
                        "form": "8-K",
                        "focus": "2.02",
                    },
                    "prefetched": True,
                    "purpose": "sec_body",
                }
            )
            self.st.harvest_sec("get_sec_filing_body", body_res)
            bval = (
                body_res.get("value")
                if isinstance(body_res.get("value"), dict)
                else body_res
            )
            if not isinstance(bval, dict):
                bval = {}
            # Match listing metadata for the body URL
            form_s, filed_s, url_s, sum_s = "8-K", "?", "", ""
            bu = str(bval.get("url") or "")
            for f in filings:
                if not isinstance(f, dict):
                    continue
                if bu and str(f.get("url") or "") == bu:
                    form_s = str(f.get("form") or form_s)
                    filed_s = str(f.get("filed") or filed_s)
                    url_s = str(f.get("url") or "")
                    sum_s = str(
                        f.get("summary") or f.get("description") or ""
                    )
                    break
            if not url_s and isinstance(filings[0], dict):
                form_s = str(filings[0].get("form") or form_s)
                filed_s = str(filings[0].get("filed") or filed_s)
                url_s = str(filings[0].get("url") or bu)
                sum_s = str(
                    filings[0].get("summary")
                    or filings[0].get("description")
                    or ""
                )
            block = format_sec_body_prefetch_block(
                str(ticker),
                form=form_s,
                filed=filed_s,
                url=url_s or bu,
                body=bval if bval.get("ok") is not False else {
                    **bval,
                    "ok": False,
                    "error": body_res.get("error")
                    or bval.get("error")
                    or "fetch failed",
                },
                summary=sum_s,
            )
            # If tool error wrapper without ok flag
            if body_res.get("error") and not bval.get("text"):
                block = format_sec_body_prefetch_block(
                    str(ticker),
                    form=form_s,
                    filed=filed_s,
                    url=url_s or bu,
                    body={
                        "ok": False,
                        "error": str(body_res.get("error")),
                    },
                    summary=sum_s,
                )
            self.st.messages.append(
                {"role": "user", "content": block}
            )
            log.info(
                "sec body prefetch user=%s ticker=%s chars=%s items=%s",
                self.st.user_id,
                ticker,
                bval.get("chars"),
                bval.get("items_in_excerpt") or bval.get("items"),
            )
        except Exception as be:
            log.warning(
                "sec body prefetch failed user=%s ticker=%s: %s: %s",
                self.st.user_id,
                ticker,
                type(be).__name__,
                be,
            )

    def prefetch_news_for_ticker(self) -> None:
        """Pull headlines for research intents so the model cannot claim empty news without trying.

        Uses ``news_rail`` formatters (tested) so empty inject never smuggles
        multi-bullet earnings-sanity theater.
        """
        from src.agent.news_rail import (
            articles_from_tool_result,
            format_news_empty_block,
            format_news_prefetch_block,
            should_prefetch_news,
        )

        if not should_prefetch_news(
            intent_kind=str(getattr(self.st.intent, "kind", "") or ""),
            intent_path=getattr(self.st.intent, "path", None),
        ):
            return
        tickers: list[str] = []
        for t in self.st.intent.tickers or []:
            if t and t not in tickers:
                tickers.append(t)
        if not tickers and self.st.active_ticker and self.st.intent.kind not in (SCAN,):
            tickers = [self.st.active_ticker]
        if not tickers:
            return
        allow = self.st.intent.tool_allowlist
        if allow is not None and "get_news" not in allow and "dossier_quick" not in allow:
            return
        for t in tickers[:3]:
            try:
                res = self.st.agent.tools.call(
                    "get_news",
                    {"ticker": t, "max_items": 8},
                    is_owner=self.st.is_owner,
                )
                self.st.used_tools.append(
                    {
                        "name": "get_news",
                        "arguments": {"ticker": t, "max_items": 8},
                        "prefetched": True,
                    }
                )
                arts = articles_from_tool_result(res)
                if not arts:
                    self.st.messages.append(
                        {"role": "user", "content": format_news_empty_block(str(t))}
                    )
                    continue
                block = format_news_prefetch_block(str(t), arts)
                self.st.messages.append({"role": "user", "content": block})
                log.info(
                    "news prefetch user=%s ticker=%s n=%s",
                    self.st.user_id,
                    t,
                    len(arts),
                )
            except Exception as e:
                log.warning(
                    "news prefetch failed user=%s ticker=%s: %s: %s",
                    self.st.user_id,
                    t,
                    type(e).__name__,
                    e,
                )
                # Still inject empty-rail so the model cannot pretend no attempt ran.
                try:
                    self.st.messages.append(
                        {
                            "role": "user",
                            "content": format_news_empty_block(str(t))
                            + f" (tool error: {type(e).__name__})",
                        }
                    )
                except Exception:
                    pass

    def prefetch_x_for_ticker(self) -> None:
        """Pull live X/social for research tickers so the model cannot claim SuperGrok offline.

        OAuth can be healthy while the model still echoes old-turn "X offline"
        theater without calling x_search. Prefetch grounds the turn.
        """
        from src.agent.news_rail import (
            format_x_prefetch_block,
            should_prefetch_x,
        )

        if not should_prefetch_x(
            intent_kind=str(getattr(self.st.intent, "kind", "") or ""),
            intent_path=getattr(self.st.intent, "path", None),
            user_text=str(getattr(self.st, "text", "") or ""),
        ):
            return
        tickers: list[str] = []
        for t in self.st.intent.tickers or []:
            if t and t not in tickers:
                tickers.append(t)
        if not tickers and self.st.active_ticker and self.st.intent.kind not in (SCAN,):
            tickers = [self.st.active_ticker]
        if not tickers:
            return
        allow = self.st.intent.tool_allowlist
        if allow is not None and "x_search_ticker" not in allow and "x_search" not in allow:
            return
        for t in tickers[:2]:
            try:
                res = self.st.agent.tools.call(
                    "x_search_ticker",
                    {"ticker": str(t), "limit": 5},
                    is_owner=self.st.is_owner,
                )
                self.st.used_tools.append(
                    {
                        "name": "x_search_ticker",
                        "arguments": {"ticker": str(t), "limit": 5},
                        "prefetched": True,
                        "purpose": "x_social_tape",
                    }
                )
                block = format_x_prefetch_block(str(t), res)
                self.st.messages.append({"role": "user", "content": block})
                val = res.get("value") if isinstance(res.get("value"), dict) else res
                n = 0
                if isinstance(val, dict):
                    posts = val.get("posts") or val.get("items") or []
                    if isinstance(posts, list):
                        n = len(posts)
                log.info(
                    "x prefetch user=%s ticker=%s posts=%s ok=%s",
                    self.st.user_id,
                    t,
                    n,
                    not bool(res.get("error")) if isinstance(res, dict) else "?",
                )
            except Exception as e:
                log.warning(
                    "x prefetch failed user=%s ticker=%s: %s: %s",
                    self.st.user_id,
                    t,
                    type(e).__name__,
                    e,
                )
                try:
                    self.st.messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"[X PREFETCH] {t}: tool error {type(e).__name__}. "
                                "Do not invent SuperGrok OAuth status; say X pull failed this turn."
                            ),
                        }
                    )
                except Exception:
                    pass

    def prefetch_earnings_for_ticker(self) -> None:
        """Always pull last+next earnings for stock research intents.

        Surfaces a compact block so the model includes earnings in consensus
        even when it only calls dossier_quick (which also embeds the pack).
        """
        if self.st.intent.kind in (BANTER, SCAN, CHART):
            return
        if self.st.intent.path == "macro_fed":
            return
        tickers: list[str] = []
        for t in self.st.intent.tickers or []:
            if t and t not in tickers:
                tickers.append(t)
        if not tickers and self.st.active_ticker and self.st.intent.kind not in (SCAN,):
            tickers = [self.st.active_ticker]
        if not tickers:
            return
        allow = self.st.intent.tool_allowlist
        # Prefer get_earnings; dossier_quick also embeds earnings when used.
        can_earn = allow is None or "get_earnings" in allow or "dossier_quick" in allow
        if not can_earn:
            return
        for t in tickers[:3]:
            try:
                tool_name = "get_earnings"
                if allow is not None and "get_earnings" not in allow and "dossier_quick" in allow:
                    tool_name = "dossier_quick"
                res = self.st.agent.tools.call(
                    tool_name,
                    {"ticker": t},
                    is_owner=self.st.is_owner,
                )
                self.st.used_tools.append(
                    {
                        "name": tool_name,
                        "arguments": {"ticker": t},
                        "prefetched": True,
                        "purpose": "earnings_last_next",
                    }
                )
                val = res.get("value") if isinstance(res.get("value"), dict) else res
                if not isinstance(val, dict):
                    continue
                earn = val.get("earnings") if tool_name == "dossier_quick" else val
                if not isinstance(earn, dict) or earn.get("error"):
                    err = (earn or {}).get("error") if isinstance(earn, dict) else "missing"
                    self.st.messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"[EARNINGS PREFETCH] {t}: pack unavailable ({err}). "
                                "Do not invent last/next EPS dates."
                            ),
                        }
                    )
                    continue
                nxt = earn.get("next") if isinstance(earn.get("next"), dict) else {}
                last = earn.get("last") if isinstance(earn.get("last"), dict) else {}
                lines = [f"[EARNINGS PREFETCH] {t} (last + next — use in consensus lean)"]
                if nxt.get("date"):
                    dte = nxt.get("days_until")
                    tpart = f" {nxt.get('time')}" if nxt.get("time") else ""
                    dpart = f" ({dte}d)" if dte is not None else ""
                    lines.append(f"- next: {nxt.get('date')}{tpart}{dpart}")
                else:
                    lines.append("- next: not available")
                if last.get("date") or last.get("surprise_pct") is not None:
                    sur = last.get("surprise_pct")
                    sur_s = f", surprise {sur:+.1f}%" if sur is not None else ""
                    lines.append(
                        f"- last: {last.get('date') or '?'} "
                        f"act={last.get('actual')} est={last.get('estimate')}{sur_s}"
                    )
                else:
                    lines.append("- last: not available")
                imp = earn.get("implied_move") if isinstance(earn.get("implied_move"), dict) else {}
                if imp.get("implied_move_pct") is not None:
                    lines.append(f"- implied move ~{imp.get('implied_move_pct')}%")
                try:
                    from src.analysis.earnings_pack import earnings_lean_for_consensus

                    el = earnings_lean_for_consensus(earn)
                    if el.get("lean"):
                        lines.append(
                            f"- earnings lean for consensus: **{el.get('lean')}** "
                            f"(INFERRED) drivers: {'; '.join(el.get('drivers') or [])[:200]}"
                        )
                    cons = val.get("consensus") if isinstance(val.get("consensus"), dict) else None
                    if cons and cons.get("lean"):
                        lines.append(
                            f"- pack consensus (tech+earnings): **{cons.get('lean')}** "
                            f"(INFERRED)"
                        )
                except Exception as e:
                    log.debug("earnings lean inject skipped: %s", e)
                lines.append(
                    "When you give a lean/consensus on this ticker, fold last/next "
                    "earnings into it (do not invent dates)."
                )
                self.st.messages.append({"role": "user", "content": "\n".join(lines)})
                log.info(
                    "earnings prefetch user=%s ticker=%s next=%s last=%s",
                    self.st.user_id,
                    t,
                    nxt.get("date"),
                    last.get("date"),
                )
            except Exception as e:
                log.warning(
                    "earnings prefetch failed user=%s ticker=%s: %s: %s",
                    self.st.user_id,
                    t,
                    type(e).__name__,
                    e,
                )


    def run_all(self) -> None:
        """Prefetch wave: independent jobs in parallel.

        Each job gets its own ``copy_context()`` snapshot. Reusing one Context
        across ThreadPool workers raises RuntimeError (already entered).
        """
        jobs: list[tuple[str, Callable[[], None]]] = [
            ("chart", self.prefetch_chart),
            ("heatmap", self.prefetch_heatmap),
            ("scan_meta", self.prefetch_scan_meta),
            ("scan_run", self.prefetch_scan_run),
            ("macro", self.prefetch_macro_rates),
            ("ticker_lookup", self.prefetch_ticker_lookup),
            ("sec", self.prefetch_sec_for_ticker),
            ("earnings", self.prefetch_earnings_for_ticker),
            ("news", self.prefetch_news_for_ticker),
            ("x_social", self.prefetch_x_for_ticker),
        ]
        with ThreadPoolExecutor(
            max_workers=min(5, max(2, len(jobs))),
            thread_name_prefix="era-pref",
        ) as ex:
            futs = {
                ex.submit(copy_context().run, fn): name for name, fn in jobs
            }
            for fut, name in futs.items():
                try:
                    fut.result()
                except Exception as e:
                    log.warning(
                        "prefetch %s failed user=%s: %s: %s",
                        name,
                        self.st.user_id,
                        type(e).__name__,
                        e,
                    )

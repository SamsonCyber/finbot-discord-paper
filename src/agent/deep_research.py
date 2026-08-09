"""Planned deep research pack → Discord-formatted report.

Runs tools in fixed phases (not free-form ReAct). Output is chunk-safe
Discord markdown with epistemic tags. Optional thesis card save.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from src.agent.eval_quality import evaluate_reply
from src.gateway.delivery import chunk_text

DISCORD_LIMIT = 1900  # match gateway.delivery.DISCORD_MSG_LIMIT (hard Discord = 2000)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _unwrap(result: Any) -> dict[str, Any]:
    if not isinstance(result, dict):
        return {"error": "non-dict tool result", "raw": str(result)[:200]}
    if result.get("error") and not result.get("value"):
        return {"error": result["error"], "tool": result.get("tool")}
    val = result.get("value")
    if isinstance(val, dict):
        out = dict(val)
        out["_tool"] = result.get("tool")
        out["_source"] = result.get("source")
        out["_as_of"] = result.get("as_of")
        if result.get("error"):
            out["_wrap_error"] = result["error"]
        return out
    return {
        "value": val,
        "_tool": result.get("tool"),
        "_source": result.get("source"),
        "_as_of": result.get("as_of"),
        "error": result.get("error"),
    }


def _g(d: dict | None, *keys: str, default: Any = None) -> Any:
    cur: Any = d or {}
    for k in keys:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(k, default)
    return cur


def _fmt_num(x: Any, nd: int = 2) -> str:
    try:
        if x is None:
            return " - "
        return f"{float(x):,.{nd}f}"
    except (TypeError, ValueError):
        return str(x) if x is not None else " - "


def _fmt_pct(x: Any) -> str:
    try:
        if x is None:
            return " - "
        return f"{float(x):+.2f}%"
    except (TypeError, ValueError):
        return " - "


def _fmt_scalar(x: Any, nd: int = 2) -> str:
    """Flatten nested tool blobs to a short scalar string."""
    if x is None:
        return " - "
    if isinstance(x, dict):
        if "value" in x and not isinstance(x.get("value"), (dict, list)):
            return _fmt_scalar(x.get("value"), nd)
        if "signal" in x and "value" in x:
            return f"{_fmt_scalar(x.get('value'), nd)}/{_clip(x.get('signal'), 24)}"
        # macd-style
        if "macd" in x:
            return f"m={_fmt_scalar(x.get('macd'), nd)} s={_fmt_scalar(x.get('signal'), nd)}"
        parts = []
        for k, v in list(x.items())[:4]:
            if isinstance(v, (dict, list)):
                continue
            parts.append(f"{k}={_fmt_scalar(v, nd)}")
        return _clip(",".join(parts) or str(x)[:40], 80)
    if isinstance(x, (list, tuple)):
        return _clip(",".join(_fmt_scalar(i, nd) for i in x[:4]), 80)
    if isinstance(x, float):
        return _fmt_num(x, nd)
    if isinstance(x, (int, str, bool)):
        return str(x)
    return _clip(x, 40)


def _si_pct(raw: Any) -> str:
    """Short % float may arrive as 37.5 or 0.375."""
    try:
        if raw is None:
            return " - "
        v = float(raw)
        if 0 < v <= 1.0:
            v *= 100.0
        return f"{v:.2f}"
    except (TypeError, ValueError):
        return str(raw)


def _clip(s: Any, n: int = 280) -> str:
    t = re.sub(r"\s+", " ", str(s or "")).strip()
    return t if len(t) <= n else t[: n - 1] + "…"


@dataclass
class PhaseResult:
    name: str
    ok: bool
    data: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    tools: list[str] = field(default_factory=list)


@dataclass
class DeepResearchResult:
    ticker: str
    as_of: str
    phases: list[PhaseResult]
    report: str
    chunks: list[str]
    attachment_paths: list[str] = field(default_factory=list)
    thesis_saved: bool = False
    quality: dict[str, Any] = field(default_factory=dict)
    tool_names: list[str] = field(default_factory=list)
    lead: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticker": self.ticker,
            "as_of": self.as_of,
            "lead": self.lead,
            "report": self.report,
            "chunks": self.chunks,
            "attachment_paths": self.attachment_paths,
            "thesis_saved": self.thesis_saved,
            "quality": self.quality,
            "tool_names": self.tool_names,
            "phases": [
                {
                    "name": p.name,
                    "ok": p.ok,
                    "error": p.error,
                    "tools": p.tools,
                }
                for p in self.phases
            ],
        }


class DeepResearchRunner:
    """Execute phased research via a tool call function.

    call_tool(name, **kwargs) -> tool result dict (registry shape).
    """

    def __init__(
        self,
        call_tool: Callable[..., dict[str, Any]],
        *,
        save_thesis: bool = True,
        include_chart: bool = True,
        include_sec_body: bool = True,
        include_x: bool = False,
    ):
        self.call_tool = call_tool
        self.save_thesis = save_thesis
        self.include_chart = include_chart
        self.include_sec_body = include_sec_body
        self.include_x = include_x

    def _call(self, name: str, **kwargs: Any) -> dict[str, Any]:
        try:
            return self.call_tool(name, **kwargs)
        except TypeError:
            # registry style: call(name, args_dict)
            return self.call_tool(name, kwargs)
        except Exception as e:
            return {"tool": name, "error": f"{type(e).__name__}: {e}", "as_of": _now()}

    def run(self, ticker: str) -> DeepResearchResult:
        t = (ticker or "").strip().upper()
        as_of = _now()
        phases: list[PhaseResult] = []
        tools_used: list[str] = []
        attachments: list[str] = []
        bag: dict[str, Any] = {"ticker": t}

        def phase(name: str, fn) -> PhaseResult:
            try:
                data, used = fn()
                for u in used:
                    if u not in tools_used:
                        tools_used.append(u)
                usable = bool(
                    data.get("image_ready")
                    or data.get("usable")
                    or data.get("skipped")
                    or data.get("found") is not None
                    or data.get("text")
                    or data.get("current_price") is not None
                    or data.get("filings") is not None
                    or not data.get("error")
                )
                pr = PhaseResult(
                    name=name,
                    ok=usable
                    and not (
                        data.get("error") and not data.get("image_ready") and not data.get("usable")
                    ),
                    data=data,
                    tools=list(used),
                )
                if data.get("error") and not data.get("image_ready"):
                    pr.error = str(data["error"])
                    if (
                        not data.get("usable")
                        and not data.get("text")
                        and data.get("found") is None
                    ):
                        # keep ok True if other payload present
                        if not any(
                            k in data
                            for k in (
                                "current_price",
                                "filings",
                                "short_pct_float",
                                "market_cap",
                                "phase",
                                "session",
                            )
                        ):
                            pr.ok = False
            except Exception as e:
                pr = PhaseResult(name=name, ok=False, error=f"{type(e).__name__}: {e}")
            phases.append(pr)
            bag[name] = pr.data
            return pr

        # ── Phase A: session + macro + rate SEC aggregate ────────────
        def _macro():
            used = []
            out: dict[str, Any] = {}
            for name in ("market_session", "index_snapshot", "get_macro_context"):
                r = _unwrap(self._call(name))
                used.append(name)
                out[name] = r
            # Always pull rate-sensitive issuer EDGAR into deep packs
            try:
                sec_m = _unwrap(
                    self._call(
                        "macro_sec_pack",
                        theme="rates",
                        tickers=t,
                        max_tickers=4,
                        include_snippets=True,
                    )
                )
                used.append("macro_sec_pack")
                out["macro_sec_pack"] = sec_m
            except Exception as e:
                out["macro_sec_pack"] = {"error": f"{type(e).__name__}: {e}"}
            return out, used

        phase("macro", _macro)

        # ── Phase B: price ───────────────────────────────────────────
        def _price():
            r = _unwrap(self._call("get_ohlcv", ticker=t, period="6mo", interval="1d"))
            return r, ["get_ohlcv"]

        phase("ohlcv", _price)

        # ── Phase C: technicals ──────────────────────────────────────
        def _tech():
            r = _unwrap(self._call("get_technicals", ticker=t, period="6mo"))
            return r, ["get_technicals"]

        phase("technicals", _tech)

        # ── Phase D: fundamentals + customer concentration ───────────
        def _fund():
            used = ["get_fundamentals"]
            r = _unwrap(self._call("get_fundamentals", ticker=t))
            try:
                conc = _unwrap(self._call("get_customer_concentration", ticker=t))
                used.append("get_customer_concentration")
                r["customer_concentration"] = conc
                # Rebuild discord block with concentration when ratios present
                ratios = r.get("ratios") if isinstance(r.get("ratios"), dict) else None
                if ratios:
                    try:
                        from src.analysis.fundamentals_pack import (
                            format_company_discord_sections,
                        )

                        r["discord_fund_block"] = format_company_discord_sections(
                            ratios,
                            concentration=conc if isinstance(conc, dict) else None,
                            company_name=r.get("company_name") or t,
                        )
                    except Exception:
                        pass
            except Exception as e:
                r["customer_concentration"] = {
                    "found": False,
                    "error": f"{type(e).__name__}: {e}",
                }
            return r, used

        phase("fundamentals", _fund)

        # ── Phase D2: earnings last + next (always for stock packs) ──
        def _earnings():
            try:
                r = _unwrap(self._call("get_earnings", ticker=t))
                return r if isinstance(r, dict) else {"error": "bad_earnings_payload"}, [
                    "get_earnings"
                ]
            except Exception as e:
                return {"error": f"{type(e).__name__}: {e}"}, ["get_earnings"]

        phase("earnings", _earnings)

        # ── Phase E: short interest ──────────────────────────────────
        def _si():
            r = _unwrap(self._call("get_short_interest", ticker=t))
            return r, ["get_short_interest"]

        phase("short_interest", _si)

        # ── Phase F: news / catalysts ────────────────────────────────
        def _news():
            used = []
            out: dict[str, Any] = {}
            for name, kwargs in (
                ("get_news", {"ticker": t, "max_items": 8}),
                ("catalyst_pack", {"ticker": t}),
            ):
                r = _unwrap(self._call(name, **kwargs))
                used.append(name)
                out[name] = r
            if self.include_x:
                r = _unwrap(self._call("x_search_ticker", ticker=t, limit=5))
                used.append("x_search_ticker")
                out["x_search_ticker"] = r
            return out, used

        phase("news", _news)

        # ── Phase G: SEC list + body + light claim ───────────────────
        def _sec():
            used = ["get_sec_filings"]
            out: dict[str, Any] = {}
            listing = _unwrap(
                self._call("get_sec_filings", ticker=t, limit=8, form_types="8-K,10-Q,10-K")
            )
            out["filings"] = listing
            body = {}
            audit = {}
            if self.include_sec_body and not listing.get("error"):
                body = _unwrap(
                    self._call("get_sec_filing_body", ticker=t, form="8-K", max_chars=8000)
                )
                used.append("get_sec_filing_body")
                out["body"] = body
                text = body.get("text") or ""
                # Claim seeds from news headlines if present
                claims: list[str] = []
                news_pack = bag.get("news") or {}
                cat = news_pack.get("catalyst_pack") or {}
                headlines = []
                if isinstance(cat, dict):
                    parts = cat.get("parts") or cat.get("headlines") or cat
                    if isinstance(parts, dict):
                        for v in parts.values():
                            if isinstance(v, list):
                                headlines.extend(v[:3])
                            elif isinstance(v, dict) and v.get("title"):
                                headlines.append(v)
                    elif isinstance(parts, list):
                        headlines.extend(parts[:5])
                gn = news_pack.get("get_news") or {}
                items = gn.get("items") or gn.get("news") or gn.get("headlines") or []
                if isinstance(items, list):
                    headlines.extend(items[:5])
                for h in headlines[:3]:
                    if isinstance(h, dict):
                        title = h.get("title") or h.get("headline") or ""
                    else:
                        title = str(h)
                    title = _clip(title, 160)
                    if title and len(title) > 12:
                        claims.append(title)
                if not claims and "material definitive agreement" in text.lower():
                    claims.append("material definitive agreement")
                audits = []
                for c in claims[:2]:
                    a = _unwrap(
                        self._call(
                            "audit_claim",
                            claim=c,
                            body_text=text,
                            filing_url=body.get("url") or "",
                        )
                    )
                    used.append("audit_claim")
                    audits.append(a)
                out["audits"] = audits
                audit = audits
            out["audit"] = audit
            return out, used

        phase("sec", _sec)

        # ── Phase H: chart ───────────────────────────────────────────
        def _chart():
            if not self.include_chart:
                return {"skipped": True}, []
            r = _unwrap(self._call("chart_tv", ticker=t, timeframe="D"))
            path = r.get("image_path")
            if path:
                attachments.append(str(path))
            # image_ready means success even if TV fell back to matplotlib
            if r.get("image_ready") and not r.get("error"):
                r.pop("error", None)
            elif r.get("image_ready"):
                # keep error note but mark usable
                r["usable"] = True
            return r, ["chart_tv"]

        phase("chart", _chart)

        # ── Phase I: prior thesis ────────────────────────────────────
        def _prior():
            r = _unwrap(self._call("get_thesis", ticker=t))
            return r, ["get_thesis"]

        phase("prior_thesis", _prior)

        # Progressive value: early lead (price + lean) then full report chunks
        lead = format_early_lead(t, as_of, bag)
        report = format_discord_report(t, as_of, bag)
        report_chunks = chunk_text(report, limit=DISCORD_LIMIT)
        chunks: list[str] = []
        if (lead or "").strip():
            lead_bits = chunk_text(lead, limit=DISCORD_LIMIT)
            chunks.extend(lead_bits)
        chunks.extend(report_chunks)

        # Quality gate (static)
        ohlcv = bag.get("ohlcv") or {}
        funds = bag.get("fundamentals") or {}
        q = evaluate_reply(
            report,
            ohlcv=ohlcv,
            funds=funds,
            tool_names=tools_used,
            expected_tools_any=["get_ohlcv", "get_fundamentals"],
            require_epistemic=True,
            min_chars=300,
        )

        thesis_saved = False
        if self.save_thesis:
            try:
                card_fields = _thesis_fields_from_bag(t, bag)
                r = _unwrap(self._call("save_thesis", ticker=t, merge=True, **card_fields))
                tools_used.append("save_thesis")
                thesis_saved = bool(r.get("ok") or r.get("ticker"))
            except Exception:
                thesis_saved = False

        return DeepResearchResult(
            ticker=t,
            as_of=as_of,
            phases=phases,
            report=report,
            chunks=chunks,
            attachment_paths=attachments,
            thesis_saved=thesis_saved,
            quality=q.to_dict(),
            tool_names=tools_used,
            lead=lead,
        )


def _thesis_fields_from_bag(ticker: str, bag: dict[str, Any]) -> dict[str, Any]:
    o = bag.get("ohlcv") or {}
    f = bag.get("fundamentals") or {}
    s = bag.get("short_interest") or {}
    tech = bag.get("technicals") or {}
    price = o.get("current_price") or o.get("last") or o.get("close")
    try:
        from src.analysis.toolkit import normalize_sr_levels

        px = float(price) if price is not None else None
        support, resist = normalize_sr_levels(
            o.get("support_levels") or [],
            o.get("resistance_levels") or [],
            px,
            n_levels=4,
        )
    except Exception:
        support = o.get("support_levels") or []
        resist = o.get("resistance_levels") or []
    if isinstance(support, list):
        support_s = ",".join(str(x) for x in support[:4])
    else:
        support_s = str(support or "")
    if isinstance(resist, list):
        resist_s = ",".join(str(x) for x in resist[:4])
    else:
        resist_s = str(resist or "")
    wl = o.get("window_low")
    inv = f"close below {wl}" if wl is not None else ""
    si_pct = s.get("short_pct_float") or s.get("shortPercentOfFloat")
    dq = f.get("data_quality") or ""
    notes = []
    if dq:
        notes.append(f"fund data_quality={dq}")
    if si_pct is not None:
        notes.append(f"SI%={_si_pct(si_pct)}")
    stance = "neutral"
    consensus = str(tech.get("consensus") or tech.get("signal") or "").lower()
    if "bull" in consensus:
        stance = "bull"
    elif "bear" in consensus:
        stance = "bear"
    read = _executive_read(ticker, bag)
    return {
        "one_liner": _clip(read or f"{ticker} deep research @ {_fmt_num(price)}", 180),
        "stance": stance,
        "support": support_s,
        "resistance": resist_s,
        "invalidation": inv,
        "data_notes": "; ".join(notes)[:400],
        "last_tools": "deep_research",
        "conviction": "med",
        "as_of_price": str(price) if price is not None else "",
        "open_questions": "confirm catalysts vs latest 8-K body",
    }


def _fmt_money(x: Any) -> str:
    """Compact market-cap / revenue style: $4.4B, $97M."""
    try:
        if x is None:
            return " - "
        v = float(x)
        av = abs(v)
        sign = "-" if v < 0 else ""
        if av >= 1e12:
            return f"{sign}${av / 1e12:.1f}T"
        if av >= 1e9:
            return f"{sign}${av / 1e9:.1f}B"
        if av >= 1e6:
            return f"{sign}${av / 1e6:.0f}M"
        if av >= 1e3:
            return f"{sign}${av / 1e3:.0f}K"
        return f"{sign}${av:.0f}"
    except (TypeError, ValueError):
        return str(x) if x is not None else " - "


def _as_float(x: Any) -> float | None:
    try:
        if x is None:
            return None
        if isinstance(x, dict):
            if "value" in x:
                return _as_float(x.get("value"))
            return None
        return float(x)
    except (TypeError, ValueError):
        return None


def _si_float(si: dict) -> float | None:
    raw = si.get("short_pct_float")
    if raw is None:
        raw = si.get("shortPercentOfFloat")
    v = _as_float(raw)
    if v is None:
        return None
    if 0 < v <= 1.0:
        v *= 100.0
    return v


def _tech_get(tech: dict, *keys: str) -> Any:
    for k in keys:
        if tech.get(k) is not None:
            return tech.get(k)
    inds = tech.get("indicators") or tech.get("raven") or {}
    if isinstance(inds, dict):
        for k in keys:
            if inds.get(k) is not None:
                return inds.get(k)
    return None


def _rsi_value(tech: dict) -> float | None:
    raw = _tech_get(tech, "rsi", "rsi_14")
    return _as_float(raw)


def _adx_value(tech: dict) -> float | None:
    return _as_float(_tech_get(tech, "adx"))


def _momentum_read(tech: dict) -> str:
    """Plain-language TA summary; one or two numbers as evidence."""
    if tech.get("error"):
        return f"tech tools failed ({_clip(tech.get('error'), 80)})"
    bits: list[str] = []
    cons = str(tech.get("consensus") or tech.get("signal") or tech.get("trend") or "").strip()
    if cons:
        bits.append(f"tape lean **{cons}**")
    rsi = _rsi_value(tech)
    if rsi is not None:
        if rsi >= 70:
            bits.append(f"RSI {_fmt_num(rsi, 0)} (hot / stretched)")
        elif rsi <= 30:
            bits.append(f"RSI {_fmt_num(rsi, 0)} (washed out)")
        elif rsi >= 55:
            bits.append(f"RSI mid-high ({_fmt_num(rsi, 0)})")
        elif rsi <= 45:
            bits.append(f"RSI soft ({_fmt_num(rsi, 0)})")
        else:
            bits.append(f"RSI neutral ({_fmt_num(rsi, 0)})")
    adx = _adx_value(tech)
    if adx is not None:
        if adx >= 25:
            bits.append(f"trend strength up (ADX {_fmt_num(adx, 0)})")
        else:
            bits.append(f"chop / weak trend (ADX {_fmt_num(adx, 0)})")
    macd = _tech_get(tech, "macd")
    if isinstance(macd, dict) and macd.get("macd") is not None and macd.get("signal") is not None:
        try:
            m = float(macd["macd"])
            s = float(macd["signal"])
            if m > s:
                bits.append("MACD above signal")
            elif m < s:
                bits.append("MACD below signal")
        except (TypeError, ValueError):
            pass
    if not bits:
        return "no clean technical read from tools"
    return _clip("; ".join(bits), 280)


def _fund_flag_human(flags: list) -> list[str]:
    """Map raw data_quality_flags to short plain lines (max 3)."""
    out: list[str] = []
    for f in flags or []:
        s = str(f).lower()
        if "earnings_outlier" in s:
            line = "earnings outliers vs revenue (do not treat as clean run-rate)"
        elif "pe_positive" in s and "op_loss" in s:
            line = "PE looks fine while ops still lose money"
        elif "forward_pe_negative" in s:
            line = "forward PE negative / not usable"
        elif "very_high_ps" in s or "high_ps" in s:
            line = "price-to-sales is extreme"
        elif "suspect" in s:
            line = "source flagged fund data as suspect"
        else:
            line = _clip(str(f).replace("_", " "), 70)
        if line not in out:
            out.append(line)
        if len(out) >= 3:
            break
    return out


def _fmt_pct_ratio(x: Any) -> str:
    """0.12 → +12.0%; already-percent values >5 pass through lightly."""
    v = _as_float(x)
    if v is None:
        return " - "
    if abs(v) <= 5:
        v *= 100.0
    return f"{v:+.1f}%"


def _fundamentals_read(fund: dict) -> list[str]:
    if fund.get("error"):
        return [f"_fund error: {_clip(fund.get('error'), 120)}_"]
    # Prefer prebuilt dual-layer Discord block when present
    block = fund.get("discord_fund_block")
    if isinstance(block, str) and len(block.strip()) > 80:
        return [block.strip()]

    lines: list[str] = []
    dq = str(fund.get("data_quality") or " - ")
    rel = fund.get("reliability") or "PROBABLE"
    mcap = fund.get("market_cap")
    rev = fund.get("revenue") or fund.get("total_revenue")
    pe = fund.get("pe") or fund.get("trailing_pe") or fund.get("pe_ratio")
    fpe = fund.get("forward_pe")
    ps = fund.get("ps_ratio") or fund.get("price_to_sales")
    ratios = fund.get("ratios") if isinstance(fund.get("ratios"), dict) else {}

    size_bits = []
    if mcap is not None:
        size_bits.append(f"~{_fmt_money(mcap)} mcap")
    if rev is not None:
        size_bits.append(f"rev ~{_fmt_money(rev)}")
    if size_bits:
        lines.append(f"{', '.join(size_bits)} · reliability `{rel}`")

    # Top line / margins / FCF / leverage (Citadel-style pack)
    gm = fund.get("gross_margin") or ratios.get("gross_margin")
    om = fund.get("operating_margin") or ratios.get("operating_margin")
    pm = fund.get("profit_margin") or ratios.get("profit_margin")
    fcf = fund.get("free_cash_flow") or ratios.get("free_cash_flow")
    fcf_m = fund.get("fcf_margin") or ratios.get("fcf_margin")
    rg = fund.get("revenue_growth") or ratios.get("revenue_growth")
    eg = fund.get("earnings_growth") or ratios.get("earnings_growth")
    nde = fund.get("net_debt_to_ebitda") or ratios.get("net_debt_to_ebitda")
    dte = fund.get("debt_to_equity_ratio") or ratios.get("debt_to_equity_ratio")
    cr = fund.get("current_ratio") or ratios.get("current_ratio")
    gp = fund.get("gross_profit") or ratios.get("gross_profit")

    pl_bits = []
    if gp is not None:
        pl_bits.append(f"gross profit {_fmt_money(gp)}")
    if gm is not None:
        pl_bits.append(f"GM {_fmt_pct_ratio(gm)}")
    if om is not None:
        pl_bits.append(f"OM {_fmt_pct_ratio(om)}")
    if pm is not None:
        pl_bits.append(f"NM {_fmt_pct_ratio(pm)}")
    if pl_bits:
        lines.append("Margins: " + "; ".join(pl_bits))
    cash_bits = []
    if fcf is not None:
        cash_bits.append(f"FCF {_fmt_money(fcf)}")
    if fcf_m is not None:
        cash_bits.append(f"FCF margin {_fmt_pct_ratio(fcf_m)}")
    if rg is not None:
        cash_bits.append(f"rev YoY {_fmt_pct_ratio(rg)}")
    if eg is not None:
        cash_bits.append(f"earn YoY {_fmt_pct_ratio(eg)}")
    if cash_bits:
        lines.append("Cash/growth: " + "; ".join(cash_bits))
    lev_bits = []
    if dte is not None:
        lev_bits.append(f"D/E {_fmt_num(dte, 2)}x")
    if nde is not None:
        lev_bits.append(f"net debt/EBITDA {_fmt_num(nde, 2)}x")
    if cr is not None:
        lev_bits.append(f"current {_fmt_num(cr, 2)}x")
    if lev_bits:
        lines.append("Leverage: " + "; ".join(lev_bits))

    val_bits = []
    pe_v = _as_float(pe)
    fpe_v = _as_float(fpe)
    ps_v = _as_float(ps)
    if pe_v is not None and pe_v > 0 and str(dq).lower() != "suspect":
        val_bits.append(f"trailing PE ~{_fmt_num(pe_v, 1)}")
    elif pe_v is not None and pe_v <= 0:
        val_bits.append("trailing PE not usable")
    if fpe_v is not None and fpe_v < 0:
        val_bits.append("forward PE negative (meaningless as a multiple)")
    elif fpe_v is not None and fpe_v > 0:
        val_bits.append(f"fwd PE ~{_fmt_num(fpe_v, 1)}")
    if ps_v is not None:
        if ps_v >= 20:
            val_bits.append(f"P/S elevated (~{_fmt_num(ps_v, 1)})")
        else:
            val_bits.append(f"P/S ~{_fmt_num(ps_v, 1)}")
    if val_bits:
        lines.append("; ".join(val_bits))

    # Dual-layer balance sheet
    bs_dual = (
        fund.get("balance_sheet_dual") if isinstance(fund.get("balance_sheet_dual"), dict) else None
    )
    if bs_dual:
        lines.append("**Balance sheet · technical**")
        for ln in (bs_dual.get("technical") or [])[:6]:
            lines.append(f"• {ln}")
        plain = bs_dual.get("plain_text") or " ".join(bs_dual.get("plain") or [])
        if plain:
            lines.append("**Balance sheet · plain**")
            lines.append(plain)
    else:
        try:
            from src.analysis.fundamentals_pack import dual_balance_sheet_section

            src = ratios or fund
            dual = dual_balance_sheet_section(src)
            lines.append("**Balance sheet · technical**")
            for ln in dual.get("technical") or []:
                lines.append(f"• {ln}")
            lines.append("**Balance sheet · plain**")
            lines.append(dual.get("plain_text") or "")
        except Exception:
            pass

    # Customer concentration
    conc = fund.get("customer_concentration")
    if isinstance(conc, dict):
        lines.append("**Customer concentration** · PROBABLE")
        lines.append(conc.get("summary") or "_no concentration scan_")
        for h in (conc.get("hits") or [])[:2]:
            if isinstance(h, dict) and h.get("excerpt"):
                lines.append(f"• _{_clip(h['excerpt'], 160)}_")

    if str(dq).lower() == "suspect":
        lines.append(
            "**Suspect fundamentals** (`data_quality=suspect`): do not treat PE/earnings as clean GAAP."
        )
    else:
        lines.append(f"data_quality=`{dq}`")

    for h in _fund_flag_human(fund.get("data_quality_flags") or []):
        lines.append(f"• {h}")
    return lines or ["_no fund fields returned_"]


def _si_read(si: dict) -> str:
    if si.get("error"):
        return f"_SI error: {_clip(si.get('error'), 120)}_"
    pct = _si_float(si)
    dtc = _as_float(si.get("days_to_cover") or si.get("shortRatio"))
    sig = str(si.get("signal") or "").strip()
    bits: list[str] = []
    if pct is not None:
        if pct >= 30:
            bits.append(f"**{pct:.0f}%** of float short (very elevated)")
        elif pct >= 15:
            bits.append(f"**{pct:.0f}%** of float short (elevated)")
        elif pct >= 5:
            bits.append(f"**{pct:.1f}%** of float short (moderate)")
        else:
            bits.append(f"**{pct:.1f}%** of float short (low)")
    if dtc is not None and dtc > 0:
        bits.append(f"~{_fmt_num(dtc, 1)} days to cover")
    if sig:
        low = sig.lower()
        if "squeeze" in low:
            bits.append("squeeze-risk signal on the print")
        else:
            bits.append(f"signal `{_clip(sig, 36)}`")
    if not bits:
        return "_no SI fields returned_"
    return _clip("; ".join(bits), 260)


def _clean_sec_preview(text: Any, n: int = 160) -> str:
    """Strip XBRL / header junk; keep a human-ish filing snippet."""
    t = re.sub(r"\s+", " ", str(text or "")).strip()
    if not t:
        return ""
    # Drop common EDGAR header / taxonomy noise
    t = re.sub(
        r"(?i)(false\s+)?\d{10}\s+\d{10}.*?FORM\s+8-K",
        "FORM 8-K",
        t,
        count=1,
    )
    t = re.sub(r"(?i)iso4217:\w+|xbrl[i]?:\w+|dei:\w+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    # Prefer content after FORM 8-K if present
    m = re.search(r"(?i)FORM\s+8-K(.{40,})", t)
    if m:
        t = "FORM 8-K" + m.group(1)
    # Skip if still mostly digits / codes
    alpha = sum(c.isalpha() for c in t)
    if alpha < 20:
        return ""
    return _clip(t, n)


def _summarize_headlines(headlines: list[str]) -> list[str]:
    """Theme bullets from titles; fall back to clipped titles."""
    if not headlines:
        return []
    themes: list[str] = []
    joined = " ".join(headlines).lower()
    rules = (
        (("contract", "award", "deal", "order", "agreement", "wins"), "contract / award chatter"),
        (
            ("funding", "raise", "offering", "atm", "dilution", "shares"),
            "capital raise / dilution risk",
        ),
        (("earnings", "revenue", "guidance", "beats", "misses"), "earnings / guidance"),
        (("fda", "approval", "clinical", "trial"), "regulatory / clinical"),
        (("defense", "military", "government", "dod"), "defense / gov demand"),
        (("partnership", "collaborate", "joint"), "partnership narrative"),
        (("lawsuit", "sec ", "investigation", "probe"), "legal / regulatory heat"),
        (("short", "squeeze", "borrow"), "short / squeeze chatter"),
    )
    for keys, label in rules:
        if any(k in joined for k in keys):
            themes.append(label)
    out: list[str] = []
    if themes:
        out.append("Themes: " + ", ".join(themes[:4]))
    for h in headlines[:3]:
        out.append(_clip(h, 140))
    return out


def _macro_read(macro: dict) -> str:
    sess = macro.get("market_session") or {}
    idx = macro.get("index_snapshot") or {}
    mac = macro.get("get_macro_context") or {}
    sec_m = macro.get("macro_sec_pack") or {}
    if sess.get("error") and idx.get("error") and mac.get("error") and sec_m.get("error"):
        return "_macro tools empty/failed_"
    phase = sess.get("phase") or sess.get("session") or sess.get("status") or " - "
    regime = mac.get("regime") or mac.get("market_regime") or " - "
    vix = mac.get("vix") or idx.get("vix") or _g(idx, "VIX", "last")
    legs: list[str] = []
    for k in ("SPY", "QQQ", "IWM"):
        node = idx.get(k) if isinstance(idx.get(k), dict) else None
        if not node:
            continue
        legs.append(f"{k} {_fmt_pct(node.get('change_pct') or node.get('chg'))}")
    parts = [
        f"session `{_clip(phase, 24)}`",
        f"regime `{_clip(regime, 24)}`",
    ]
    if vix is not None and _as_float(vix) is not None:
        parts.append(f"VIX {_fmt_num(vix, 1)}")
    if legs:
        parts.append(" · ".join(legs))
    # Rate-sensitive SEC aggregate (issuer_ok / snips)
    if isinstance(sec_m, dict) and not sec_m.get("error"):
        ok_n = sec_m.get("issuer_ok")
        snip_n = sec_m.get("snippet_count")
        if ok_n is not None:
            parts.append(f"SEC rate-pack {ok_n} issuers")
        if snip_n:
            parts.append(f"{snip_n} rate snips")
        for line in (sec_m.get("summary_lines") or [])[1:3]:
            parts.append(_clip(str(line), 100))
    return _clip("; ".join(parts), 400)


def _range_position(price: Any, low: Any, high: Any) -> str:
    p, lo, hi = _as_float(price), _as_float(low), _as_float(high)
    if p is None or lo is None or hi is None or hi <= lo:
        return ""
    pct = (p - lo) / (hi - lo)
    if pct >= 0.85:
        return "near the top of the 6mo window"
    if pct <= 0.15:
        return "near the bottom of the 6mo window"
    if pct >= 0.6:
        return "upper half of the 6mo window"
    if pct <= 0.4:
        return "lower half of the 6mo window"
    return "mid-range on the 6mo window"


def _executive_read(ticker: str, bag: dict[str, Any]) -> str:
    """One dense paragraph: story first, numbers as evidence."""
    o = bag.get("ohlcv") or {}
    tech = bag.get("technicals") or {}
    fund = bag.get("fundamentals") or {}
    si = bag.get("short_interest") or {}
    news = bag.get("news") or {}
    sec = bag.get("sec") or {}

    price = o.get("current_price")
    chg = o.get("change_pct")
    vol_r = _as_float(o.get("volume_ratio"))
    parts: list[str] = []

    tape = f"**{ticker}** at **{_fmt_num(price)}** ({_fmt_pct(chg)})"
    if vol_r is not None and vol_r >= 1.5:
        tape += f" on heavy volume (~{_fmt_num(vol_r, 1)}x)"
    elif vol_r is not None and vol_r <= 0.7:
        tape += f" on light volume (~{_fmt_num(vol_r, 1)}x)"
    pos = _range_position(price, o.get("window_low"), o.get("window_high"))
    if pos:
        tape += f", {pos}"
    parts.append(tape + ".")

    cons = str(tech.get("consensus") or tech.get("signal") or "").strip()
    rsi = _rsi_value(tech)
    ta_bits = []
    if cons:
        ta_bits.append(f"TA lean {cons}")
    if rsi is not None:
        ta_bits.append(f"RSI {_fmt_num(rsi, 0)}")
    if ta_bits:
        parts.append(" ".join(ta_bits) + ".")

    dq = str(fund.get("data_quality") or "").lower()
    if dq == "suspect":
        parts.append("Fund data is **suspect** (ratios/earnings not clean GAAP).")
    elif fund.get("market_cap") is not None:
        parts.append(f"Size ~{_fmt_money(fund.get('market_cap'))} mcap.")

    sp = _si_float(si)
    if sp is not None and sp >= 15:
        parts.append(f"Short interest elevated (~{sp:.0f}% float).")
    elif sp is not None:
        parts.append(f"Short interest ~{sp:.1f}% float.")

    headlines = _extract_headlines(news)
    if headlines:
        parts.append(f"News tape: {_clip(headlines[0], 100)}.")
    audits = sec.get("audits") or []
    if audits and isinstance(audits[0], dict) and audits[0].get("verdict"):
        parts.append(
            f"Latest claim audit: `{_clip(audits[0].get('verdict'), 16)}` "
            f"on {_clip(audits[0].get('claim'), 80)}."
        )

    return _clip(" ".join(parts), 520)


def format_early_lead(ticker: str, as_of: str, bag: dict[str, Any]) -> str:
    """First progressive chunk: ticker lean + price-backed facts when present.

    Safe to send alone while deeper phases still land. Pure formatter.
    """
    o = bag.get("ohlcv") or {} if isinstance(bag, dict) else {}
    tech = bag.get("technicals") or {} if isinstance(bag, dict) else {}
    price = o.get("current_price") or o.get("last") or o.get("close")
    chg = o.get("change_pct")
    earn_bag = bag.get("earnings") if isinstance(bag, dict) else None
    lean = _net_lean_label(
        o,
        tech,
        bag.get("short_interest") or {} if isinstance(bag, dict) else {},
        earn_bag if isinstance(earn_bag, dict) else None,
    )
    lines = [
        f"**{ticker} · early lead**",
        f"`as_of {as_of}` · paper research only",
        f"**Net lean (preview):** {lean}",
    ]
    if price is not None:
        lines.append(
            f"Last **{_fmt_num(price)}** ({_fmt_pct(chg)}) · VERIFIED OHLCV when tool-backed"
        )
    else:
        lines.append("_price not yet available in bag_")
    rsi = _rsi_value(tech if isinstance(tech, dict) else {})
    cons = str((tech or {}).get("consensus") or (tech or {}).get("signal") or "").strip()
    bits = []
    if cons:
        bits.append(f"TA {cons}")
    if rsi is not None:
        bits.append(f"RSI {_fmt_num(rsi, 0)}")
    if bits:
        lines.append(" · ".join(bits) + " · PROBABLE")
    lines.append("_Full pack follows (Bull / Bear / Flip if / Net lean)._")
    return "\n".join(lines)


def _net_lean_label(
    o: dict,
    tech: dict,
    si: dict,
    earnings: dict | None = None,
) -> str:
    """Short net lean from tape/tech/SI + last/next earnings (INFERRED)."""
    cons = str((tech or {}).get("consensus") or (tech or {}).get("signal") or "").lower()
    bullish = "bull" in cons
    bearish = "bear" in cons
    chg = _as_float((o or {}).get("change_pct"))
    if chg is not None and chg >= 5:
        bullish = True
    if chg is not None and chg <= -5:
        bearish = True
    sp = _si_float(si or {})

    earn_bits: list[str] = []
    e_lean = "neutral"
    if isinstance(earnings, dict) and not earnings.get("error"):
        try:
            from src.analysis.earnings_pack import earnings_lean_for_consensus

            el = earnings_lean_for_consensus(earnings)
            e_lean = str(el.get("lean") or "neutral")
            earn_bits = list(el.get("labels") or [])[:2]
            if e_lean == "bullish":
                bullish = True
            elif e_lean == "bearish":
                bearish = True
            elif e_lean == "mixed":
                # Event risk: force mixed unless tape is one-sided and strong
                if not (bullish and not bearish and chg is not None and chg >= 5):
                    if not (bearish and not bullish and chg is not None and chg <= -5):
                        bullish = False
                        bearish = False
        except Exception:
            pass

    suffix = ""
    if earn_bits:
        suffix = " · earnings " + ", ".join(earn_bits)

    if bullish and not bearish:
        return f"bullish (INFERRED){suffix}"
    if bearish and not bullish:
        return f"bearish (INFERRED){suffix}"
    if sp is not None and sp >= 20:
        return f"mixed / elevated SI two-way risk (INFERRED){suffix}"
    if e_lean == "mixed" or earn_bits:
        return f"mixed / earnings-aware (INFERRED){suffix}"
    return f"neutral / range (INFERRED){suffix}"


def format_discord_report(ticker: str, as_of: str, bag: dict[str, Any]) -> str:
    """Summary-first Discord markdown from phase bag.

    Lead with the story. Use numbers as evidence, not a key=value dyno dump.
    Always includes fixed Bull evidence / Bear evidence / Flip if / Net lean
    sections when research bag has any phase data.
    """
    o = bag.get("ohlcv") or {}
    tech = bag.get("technicals") or {}
    fund = bag.get("fundamentals") or {}
    si = bag.get("short_interest") or {}
    news = bag.get("news") or {}
    sec = bag.get("sec") or {}
    macro = bag.get("macro") or {}
    chart = bag.get("chart") or {}
    prior = bag.get("prior_thesis") or {}
    earn = bag.get("earnings") if isinstance(bag.get("earnings"), dict) else {}

    price = o.get("current_price")
    chg = o.get("change_pct")
    h52 = o.get("high_52w")
    l52 = o.get("low_52w")
    src52 = o.get("high_52w_source") or " - "
    wh = o.get("window_high")
    wl = o.get("window_low")
    vol_r = o.get("volume_ratio")

    lines: list[str] = []
    lines.append(f"**{ticker} · deep research**")
    lines.append(f"`as_of {as_of}` · paper research only")
    lines.append("")

    # 0 Executive read (story first)
    lines.append("**Read** · INFERRED")
    lines.append(_executive_read(ticker, bag) or "_insufficient data for a clean read_")
    lines.append("")

    # 1 Tape / range (VERIFIED price; keep 52w safety line)
    lines.append("**1 · Tape** · VERIFIED OHLCV")
    vol_note = ""
    vr = _as_float(vol_r)
    if vr is not None:
        if vr >= 1.5:
            vol_note = f" · heavy volume (~{_fmt_num(vr, 1)}x avg)"
        elif vr <= 0.7:
            vol_note = f" · light volume (~{_fmt_num(vr, 1)}x avg)"
        else:
            vol_note = f" · volume ~{_fmt_num(vr, 1)}x avg"
    lines.append(f"Last **{_fmt_num(price)}** ({_fmt_pct(chg)}){vol_note}")
    pos = _range_position(price, wl, wh)
    if pos:
        lines.append(pos[0].upper() + pos[1:] + ".")
    lines.append(f"True 52w: **{_fmt_num(h52)} / {_fmt_num(l52)}** (source `{src52}`)")
    lines.append(f"6mo window: **{_fmt_num(wh)} / {_fmt_num(wl)}** (period only, not 52w)")
    s_lv = o.get("support_levels")
    r_lv = o.get("resistance_levels")
    if s_lv or r_lv:
        lines.append(f"Near support `{_clip(s_lv, 48)}` · resistance `{_clip(r_lv, 48)}`")
    lines.append("")

    # 2 Momentum
    lines.append("**2 · Momentum** · PROBABLE")
    lines.append(_momentum_read(tech))
    lines.append("")

    # 2b Earnings last + next (always when phase ran)
    lines.append("**2b · Earnings** · PROBABLE")
    if earn.get("error"):
        lines.append(f"_earnings pack failed: {_clip(earn.get('error'), 100)}_")
    else:
        nxt = earn.get("next") if isinstance(earn.get("next"), dict) else {}
        last = earn.get("last") if isinstance(earn.get("last"), dict) else {}
        if nxt.get("date") or last.get("date") or last.get("surprise_pct") is not None:
            if nxt.get("date"):
                dte = nxt.get("days_until")
                tpart = f" {nxt.get('time')}" if nxt.get("time") else ""
                dpart = f" ({dte}d)" if dte is not None else ""
                lines.append(f"Next: **{nxt.get('date')}**{tpart}{dpart}")
            else:
                lines.append("Next: _not in pack_")
            if last.get("date") or last.get("surprise_pct") is not None:
                sur = last.get("surprise_pct")
                sur_s = f" surprise {sur:+.1f}%" if sur is not None else ""
                lines.append(
                    f"Last: **{last.get('date') or '?'}** "
                    f"act {_fmt_num(last.get('actual'))} vs est {_fmt_num(last.get('estimate'))}"
                    f"{sur_s}"
                )
            imp = earn.get("implied_move") if isinstance(earn.get("implied_move"), dict) else {}
            if imp.get("implied_move_pct") is not None:
                lines.append(f"Options implied move ~**{_fmt_num(imp.get('implied_move_pct'), 1)}%**")
            try:
                from src.analysis.earnings_pack import earnings_lean_for_consensus

                el = earnings_lean_for_consensus(earn)
                if el.get("drivers"):
                    lines.append("Lean drivers: " + "; ".join(el["drivers"][:3]))
            except Exception:
                pass
        else:
            lines.append("_no next/last earnings fields in pack_")
    lines.append("")

    # 3 Business / quality
    lines.append("**3 · Business quality** · PROBABLE")
    for ln in _fundamentals_read(fund):
        lines.append(ln)
    lines.append("")

    # 4 Positioning
    lines.append("**4 · Positioning** · PROBABLE")
    lines.append(_si_read(si))
    lines.append("")

    # 5 Catalysts
    lines.append("**5 · Catalysts** · PROBABLE headlines")
    headlines = _extract_headlines(news)
    theme_lines = _summarize_headlines(headlines)
    if theme_lines:
        for ln in theme_lines:
            if ln.startswith("Themes:"):
                lines.append(ln)
            else:
                lines.append(f"• {ln}")
    else:
        lines.append("_no headlines returned_")
    lines.append("")

    # 6 SEC (no XBRL dump) — always brief summary + link when URL present
    lines.append("**6 · SEC / EDGAR**")
    filings = _g(sec, "filings", "filings") or _g(sec, "filings") or []
    if isinstance(filings, dict):
        filings = filings.get("filings") or []
    body = sec.get("body") or {}
    body_text = body.get("text") if isinstance(body, dict) else None
    if filings:
        from src.agent.filing_summary import brief_filing_summary, format_linked_filing

        lines.append("Recent SEC filings:")
        for f in filings[:6]:
            if not isinstance(f, dict):
                continue
            # Prefer keyword summary from body for the first matching form
            use_body = (
                body_text
                if body_text
                and str(f.get("form") or "").upper().startswith("8-K")
                and f is filings[0]
                else None
            )
            summary = f.get("summary") or brief_filing_summary(
                f.get("form"),
                description=f.get("description") if isinstance(f.get("description"), str) else None,
                items=f.get("items"),
                text=use_body if isinstance(use_body, str) else None,
            )
            lines.append(
                "• "
                + format_linked_filing(
                    f.get("form"),
                    f.get("filed"),
                    summary=summary,
                    url=f.get("url"),
                    probable=True,
                    markdown=True,
                )
            )
    else:
        ferr = _g(sec, "filings", "error") or sec.get("error")
        lines.append(f"_no filings_ {(_clip(ferr, 80) if ferr else '')}")
    preview = _clean_sec_preview(body.get("text"), 160) if body.get("text") else ""
    if preview:
        lines.append(f"Latest 8-K gist: _{preview}_")
    elif body.get("text"):
        lines.append(
            "Latest 8-K pulled"
            + (" (truncated)" if body.get("truncated") else "")
            + " · body is mostly structured markup; use claim audit below"
        )
    if isinstance(body, dict) and body.get("url"):
        lines.append(f"Body: [open filing]({body.get('url')})")
    audits = sec.get("audits") or []
    for a in audits[:2]:
        if not isinstance(a, dict):
            continue
        verdict = _clip(a.get("verdict"), 20)
        claim = _clip(a.get("claim"), 100)
        lines.append(f"Claim audit `{verdict}`: {claim}")
    lines.append("")

    # 7 Macro
    lines.append("**7 · Macro / session**")
    lines.append(_macro_read(macro))
    lines.append("")

    # 8 Chart
    lines.append("**8 · Chart**")
    if chart.get("skipped"):
        lines.append("_chart skipped_")
    elif chart.get("image_ready"):
        src = chart.get("source") or "unknown"
        note = "primary TV" if src == "tv" else "matplotlib backup"
        lines.append(f"attached · source=`{src}` ({note})")
        if chart.get("error"):
            lines.append(f"note: {_clip(chart.get('error'), 120)}")
    else:
        lines.append(f"_chart unavailable_ {_clip(chart.get('error') or chart.get('note'), 120)}")
    lines.append("")

    # 9 Thesis — fixed section markers (Bull evidence / Bear evidence / Flip if / Net lean)
    lines.append("**9 · Thesis** · synthesis / INFERRED")
    if prior.get("found"):
        lines.append(
            f"Prior card: stance=`{prior.get('stance')}` · "
            f"inv=`{_clip(prior.get('invalidation'), 80)}`"
        )
    lines.append("**Bull evidence**")
    lines.append(_synth_bull(o, tech, si, fund, news))
    lines.append(f"**Base:** {_synth_base(o, fund, tech)}")
    lines.append("**Bear evidence**")
    lines.append(_synth_bear(fund, si, o))
    inv = f"close below {_fmt_num(wl)}" if wl is not None else "define hard invalidation"
    lines.append("**Flip if**")
    lines.append(inv)
    lines.append("**Net lean**")
    lines.append(_net_lean_label(o, tech, si, earn if earn else None))
    lines.append("")

    # 10 Risks
    lines.append("**10 · Risks**")
    for r in _risks(fund, si, o, news):
        lines.append(f"• {r}")
    lines.append("")

    # 11 Open Q
    lines.append("**11 · Open questions**")
    for q in _open_questions(fund, si, headlines, sec):
        lines.append(f"• {q}")
    lines.append("")
    lines.append(
        "_Deep pack complete. Story is synthesis (INFERRED); "
        "tape numbers VERIFIED; funds/SI/news PROBABLE._"
    )

    return "\n".join(lines)


def _extract_headlines(news: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for key in ("get_news", "catalyst_pack"):
        node = news.get(key) or {}
        if not isinstance(node, dict):
            continue
        for list_key in ("items", "news", "headlines", "articles"):
            items = node.get(list_key)
            if isinstance(items, list):
                for it in items:
                    if isinstance(it, dict):
                        title = it.get("title") or it.get("headline") or it.get("summary")
                        if title:
                            out.append(str(title))
                    elif it:
                        out.append(str(it))
        parts = node.get("parts")
        if isinstance(parts, dict):
            for v in parts.values():
                if isinstance(v, list):
                    for it in v[:3]:
                        if isinstance(it, dict):
                            title = it.get("title") or it.get("headline")
                            if title:
                                out.append(str(title))
                        elif isinstance(it, str):
                            out.append(it)
                elif isinstance(v, dict) and v.get("title"):
                    out.append(str(v["title"]))
    # de-dupe
    seen = set()
    uniq = []
    for h in out:
        h2 = h.strip()
        if h2 and h2 not in seen:
            seen.add(h2)
            uniq.append(h2)
    return uniq


def _synth_bull(o, tech, si, fund, news=None) -> str:
    bits = []
    sp = _si_float(si)
    if sp is not None and sp > 20:
        bits.append(f"elevated SI (~{sp:.0f}% float) can fuel a squeeze on good news")
    cons = str(tech.get("consensus") or tech.get("signal") or "").lower()
    if "bull" in cons:
        bits.append("technical lean is bullish")
    vr = _as_float(o.get("volume_ratio"))
    if vr is not None and vr > 1.5:
        bits.append("participation is expanding (volume above average)")
    headlines = _extract_headlines(news or {})
    if headlines:
        low = headlines[0].lower()
        if any(k in low for k in ("win", "award", "deal", "contract", "order")):
            bits.append("fresh contract/deal headline on the tape")
    if (
        str(fund.get("data_quality") or "").lower() != "suspect"
        and _as_float(fund.get("forward_pe"))
        and (_as_float(fund.get("forward_pe")) or 0) > 0
    ):
        bits.append("forward multiple is at least defined")
    if not bits:
        bits.append("needs a filing-confirmed catalyst before the bull case hardens")
    return _clip("; ".join(bits), 260)


def _synth_base(o, fund, tech=None) -> str:
    wl, wh = o.get("window_low"), o.get("window_high")
    dq = fund.get("data_quality") or "n/a"
    pos = _range_position(o.get("current_price"), wl, wh)
    core = f"base case is a range trade between {_fmt_num(wl)} and {_fmt_num(wh)} (6mo window)"
    if pos:
        core += f"; price is {pos}"
    core += f"; fund quality `{dq}`"
    rsi = _rsi_value(tech or {})
    if rsi is not None and 45 <= rsi <= 55:
        core += "; momentum neutral so levels matter more than trend"
    return _clip(core, 280)


def _synth_bear(fund, si, o) -> str:
    bits = []
    if str(fund.get("data_quality") or "").lower() == "suspect":
        bits.append("suspect fundamentals / earnings outliers make valuation theater")
    fpe = _as_float(fund.get("forward_pe"))
    if fpe is not None and fpe < 0:
        bits.append("negative forward PE (no clean earnings multiple)")
    ps = _as_float(fund.get("ps_ratio") or fund.get("price_to_sales"))
    if ps is not None and ps >= 20:
        bits.append(f"rich P/S (~{_fmt_num(ps, 0)}) leaves little room for miss")
    sp = _si_float(si)
    if sp is not None and sp > 20:
        bits.append("crowded short can also mean violent air-pockets either way")
    bits.append("dilution and high-beta gaps remain live risks")
    return _clip("; ".join(bits), 280)


def _risks(fund, si, o, news=None) -> list[str]:
    risks = []
    if str(fund.get("data_quality") or "").lower() == "suspect":
        risks.append("Fundamentals flagged suspect (outliers / meaningless ratios)")
    sp = _si_float(si)
    if sp is not None and sp > 15:
        risks.append("High short interest cuts both ways (squeeze or cascade)")
    headlines = _extract_headlines(news or {})
    if any(
        k in " ".join(headlines).lower()
        for k in ("offering", "atm", "dilution", "raise", "shares of common")
    ):
        risks.append("Capital-raise / dilution language in recent headlines")
    risks.append("Headline catalysts may not match EDGAR body")
    risks.append("Paper research only - no orders")
    return risks[:5]


def _open_questions(fund, si, headlines: list[str], sec: dict) -> list[str]:
    qs = [
        "Do latest 8-K bodies confirm headline backlog/contract numbers?",
    ]
    if str(fund.get("data_quality") or "").lower() == "suspect":
        qs.append("What is the clean recurring revenue once outliers are stripped?")
    sp = _si_float(si)
    if sp is not None and sp > 15:
        qs.append("Dilution: any fresh 424B7 / ATM vs the squeeze narrative?")
    else:
        qs.append("Any fresh dilution (424B7 / ATM) that changes the float story?")
    qs.append("Does price hold window support on normal (not one-day) volume?")
    audits = sec.get("audits") or []
    if audits and isinstance(audits[0], dict):
        v = str(audits[0].get("verdict") or "").upper()
        if v in ("NOT_FOUND", "PARTIAL", "UNSUPPORTED"):
            qs.insert(
                0,
                f"Claim audit was `{v}` — re-check the headline against the filing body",
            )
    return qs[:4]


def run_deep_research(
    ticker: str,
    registry: Any = None,
    *,
    is_owner: bool = False,
    **opts: Any,
) -> DeepResearchResult:
    """Convenience: run via ToolRegistry."""
    if registry is None:
        from src.agent.tools import ToolRegistry

        registry = ToolRegistry()

    def call_tool(name: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        if kwargs:
            return registry.call(name, kwargs, is_owner=is_owner)
        if args and isinstance(args[0], dict):
            return registry.call(name, args[0], is_owner=is_owner)
        return registry.call(name, {}, is_owner=is_owner)

    return DeepResearchRunner(call_tool, **opts).run(ticker)

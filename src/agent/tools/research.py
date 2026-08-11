"""ResearchToolsMixin: handler methods for ToolRegistry."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from .common import _err, _now_iso, _wrap

log = logging.getLogger(__name__)

# Process-local deep_research cooldown (uid -> last fire unix time).
_DEEP_LAST: dict[str, float] = {}

# Process-global CIK map (shared across ToolRegistry instances / threads).
# Single-flight download of company_tickers.json so multi-ticker SEC tools
# do not re-hit sec.gov per registry instance.
_CIK_MAP: dict[str, str] = {}
_CIK_LOCK = threading.Lock()
_CIK_LOADED = False


class ResearchToolsMixin:
    def _resolve_cik(self, ticker: str) -> str | None:
        """Ticker → 10-digit CIK via SEC company_tickers.json (process-global cache)."""
        global _CIK_LOADED
        t = ticker.upper().strip()
        if t in _CIK_MAP:
            return _CIK_MAP[t]
        # Prefer local map if present (full Raven tree)
        try:
            from src.feeds.edgar_fundamentals import _ticker_to_cik_map

            cik = _ticker_to_cik_map().get(t)
            if cik:
                with _CIK_LOCK:
                    _CIK_MAP[t] = cik
                return cik
        except ImportError:
            # Optional local map missing; fall through to SEC HTTP.
            pass
        except Exception as e:
            log.debug("local CIK map failed: %s: %s", type(e).__name__, e)
        with _CIK_LOCK:
            if t in _CIK_MAP:
                return _CIK_MAP[t]
            if _CIK_LOADED:
                return _CIK_MAP.get(t)
            try:
                from .common import shared_http_client

                url = "https://www.sec.gov/files/company_tickers.json"
                headers = {
                    "User-Agent": "equity-research-agentResearch research@raven.trade",
                    "Accept": "application/json",
                }
                client = shared_http_client(timeout=20.0)
                r = client.get(url, headers=headers)
                r.raise_for_status()
                data = r.json()
                for row in data.values() if isinstance(data, dict) else data:
                    if not isinstance(row, dict):
                        continue
                    tk = str(row.get("ticker") or "").upper()
                    if not tk:
                        continue
                    cik_raw = row.get("cik_str")
                    if cik_raw is None:
                        continue
                    _CIK_MAP[tk] = f"{int(cik_raw):010d}"
                _CIK_LOADED = True
                return _CIK_MAP.get(t)
            except Exception as e:
                log.warning(
                    "SEC CIK resolve failed for %s (%s: %s)",
                    t,
                    type(e).__name__,
                    e,
                )
                return None

    def _get_sec_filings(
        self,
        ticker: str,
        limit: int = 10,
        form_types: str = "",
    ) -> dict[str, Any]:
        """Recent EDGAR submissions for ticker via data.sec.gov."""
        t = self._tk(ticker)
        limit = max(1, min(int(limit), 50))
        cik = self._resolve_cik(t)
        if not cik:
            return _wrap(
                "get_sec_filings",
                "sec_edgar",
                {"ticker": t, "filings": [], "note": "CIK not found"},
            )

        allowed = None
        if form_types and str(form_types).strip():
            allowed = {x.strip().upper() for x in str(form_types).split(",") if x.strip()}
        else:
            allowed = {
                "8-K",
                "10-Q",
                "10-K",
                "4",
                "3",
                "5",
                "SC 13D",
                "SC 13G",
                "13F-HR",
                "6-K",
                "20-F",
            }

        url = f"https://data.sec.gov/submissions/CIK{cik}.json"
        headers = {
            "User-Agent": "equity-research-agentResearch research@raven.trade",
            "Accept": "application/json",
        }
        try:
            from .common import shared_http_client

            client = shared_http_client(timeout=20.0)
            r = client.get(url, headers=headers)
            r.raise_for_status()
            data = r.json()
        except Exception as e:
            return _err("get_sec_filings", e)

        recent = (data.get("filings") or {}).get("recent") or {}
        forms = recent.get("form") or []
        dates = recent.get("filingDate") or []
        accessions = recent.get("accessionNumber") or []
        primaries = recent.get("primaryDocument") or []
        descriptions = recent.get("primaryDocDescription") or []
        items_list = recent.get("items") or []

        from src.agent.filing_summary import brief_filing_summary

        filings = []
        for i, form in enumerate(forms):
            form_u = (form or "").upper()
            if allowed and form_u not in allowed and form not in allowed:
                # allow prefix match e.g. 8-K/A
                if not any(form_u.startswith(a) for a in allowed):
                    continue
            acc = (accessions[i] if i < len(accessions) else "") or ""
            acc_nodash = acc.replace("-", "")
            primary = primaries[i] if i < len(primaries) else ""
            link = None
            if acc_nodash:
                link = (
                    f"https://www.sec.gov/Archives/edgar/data/"
                    f"{int(cik)}/{acc_nodash}/{primary or ''}"
                ).rstrip("/")
            desc = descriptions[i] if i < len(descriptions) else None
            items = items_list[i] if i < len(items_list) else None
            summary = brief_filing_summary(
                form,
                description=desc if isinstance(desc, str) else None,
                items=items,
            )
            filings.append(
                {
                    "form": form,
                    "filed": dates[i] if i < len(dates) else None,
                    "accession": acc,
                    "description": desc,
                    "items": items or None,
                    "summary": summary,
                    "url": link,
                }
            )
            if len(filings) >= limit:
                break

        return _wrap(
            "get_sec_filings",
            "data.sec.gov/submissions",
            {
                "ticker": t,
                "cik": cik,
                "company": data.get("name"),
                "filings": filings,
                "count": len(filings),
                "note": (
                    "Each filing has summary (brief) + url. Always cite as markdown "
                    "link: [FORM DATE — summary](url) [PROBABLE]."
                ),
            },
        )

    def _get_sec_filing_body(
        self,
        ticker: str = "",
        url: str = "",
        form: str = "8-K",
        max_chars: int = 12000,
        focus: str = "",
    ) -> dict[str, Any]:
        """EDGAR document body (plain text Item-focused excerpt)."""
        from src.agent.edgar_body import fetch_filing_body, pick_filing_url

        raw_url = (url or "").strip()
        form_u = (form or "8-K").strip()
        focus_s = (focus or "").strip() or None
        # Earnings 8-Ks: bias excerpt toward Item 2.02
        if not focus_s and form_u.upper().startswith("8-K"):
            focus_s = "2.02"
        if not raw_url:
            t = self._tk(ticker) if ticker else ""
            if not t:
                return {
                    "tool": "get_sec_filing_body",
                    "as_of": _now_iso(),
                    "error": "provide url or ticker",
                }
            listing = self._get_sec_filings(t, limit=15, form_types=form_u or "")
            if listing.get("error"):
                return listing
            val = listing.get("value") or {}
            filings = val.get("filings") or []
            raw_url = pick_filing_url(filings, form_prefix=(form_u or "8-K")) or ""
            if not raw_url and filings:
                raw_url = (filings[0].get("url") or "") if isinstance(filings[0], dict) else ""
            if not raw_url:
                return _wrap(
                    "get_sec_filing_body",
                    "sec_edgar",
                    {"ticker": t, "filings": filings, "note": "no filing url to fetch"},
                )

        body = fetch_filing_body(raw_url, max_chars=max_chars, focus=focus_s)
        if not body.get("ok"):
            return {
                "tool": "get_sec_filing_body",
                "as_of": _now_iso(),
                "error": body.get("error") or "fetch failed",
                "value": body,
            }
        return _wrap("get_sec_filing_body", "sec.gov/Archives", body)

    def _audit_claim(
        self,
        claim: str,
        filing_url: str = "",
        body_text: str = "",
        ticker: str = "",
        form: str = "8-K",
    ) -> dict[str, Any]:
        """Phrase-match a claim against EDGAR body."""
        from src.agent.claim_audit import audit_claim
        from src.agent.edgar_body import pick_filing_url

        c = (claim or "").strip()
        if not c:
            return {"tool": "audit_claim", "as_of": _now_iso(), "error": "empty claim"}
        url = (filing_url or "").strip()
        body = (body_text or "").strip()
        if not body and not url and ticker:
            listing = self._get_sec_filings(self._tk(ticker), limit=10, form_types=form or "")
            val = (listing.get("value") or {}) if isinstance(listing, dict) else {}
            filings = val.get("filings") or []
            url = pick_filing_url(filings, form_prefix=(form or "8-K")) or ""
            if not url and filings and isinstance(filings[0], dict):
                url = filings[0].get("url") or ""
        result = audit_claim(c, filing_url=url, body_text=body)
        return _wrap("audit_claim", "edgar_phrase_match", result)

    def _dossier_deep(self, ticker: str) -> dict[str, Any]:
        """Multi-source deep research bundle with per-section grounding.

        Independent sections run in parallel (same fields as the serial path).
        History cache still collapses duplicate OHLCV bar fetches.
        """
        t = self._tk(ticker)
        pack: dict[str, Any] = {"ticker": t, "sections": {}}
        sources: list[str] = []

        def _run(name: str, fn: Callable[[], Any]) -> tuple[str, Any, str | None]:
            try:
                return name, fn(), None
            except Exception as e:
                return name, None, f"{type(e).__name__}: {e}"

        def _ohlcv():
            from src.analysis.toolkit import get_ohlcv

            return get_ohlcv(t, period="6mo")

        def _tech():
            from src.analysis.toolkit import get_technicals

            return get_technicals(t, period="6mo")

        def _fund():
            from src.analysis.toolkit import get_fundamentals

            return get_fundamentals(t)

        def _news():
            from src.analysis.toolkit import get_news

            return get_news(t, max_items=8)

        def _si():
            from src.feeds.short_interest import get_short_data

            return get_short_data(t)

        def _opt():
            from src.analysis.toolkit import get_options_summary

            return get_options_summary(t)

        def _sec():
            out = self._get_sec_filings(t, limit=8)
            return out.get("value") if isinstance(out, dict) else out

        jobs: list[tuple[str, Callable[[], Any]]] = [
            ("ohlcv", _ohlcv),
            ("technicals", _tech),
            ("fundamentals", _fund),
            ("news", _news),
            ("short_interest", _si),
            ("options", _opt),
            ("sec_filings", _sec),
        ]

        # Warm hist once so ohlcv+technicals share one network hit when parallel.
        try:
            from src.analysis.toolkit import _get_history

            _get_history(t, period="6mo", interval="1d")
        except Exception:
            pass

        workers = min(7, max(2, len(jobs)))
        try:
            with ThreadPoolExecutor(
                max_workers=workers, thread_name_prefix="era-deep"
            ) as ex:
                futs = [ex.submit(_run, name, fn) for name, fn in jobs]
                for fut in as_completed(futs):
                    name, val, err = fut.result()
                    if err is not None:
                        pack["sections"][name] = {"error": err}
                        continue
                    pack["sections"][name] = val
                    if isinstance(val, dict) and val.get("error"):
                        pack["sections"][name] = {"error": val["error"]}
                    else:
                        sources.append(name)
        except Exception:
            # Fallback serial (same semantics as pre-parallel path).
            for name, fn in jobs:
                n, val, err = _run(name, fn)
                if err is not None:
                    pack["sections"][n] = {"error": err}
                    continue
                pack["sections"][n] = val
                if isinstance(val, dict) and val.get("error"):
                    pack["sections"][n] = {"error": val["error"]}
                else:
                    sources.append(n)

        # Stable source order for agent grounding (not wall-time completion order).
        order = [n for n, _ in jobs]
        sources = [s for s in order if s in sources]

        pack["sources_ok"] = sources
        pack["source_count"] = len(sources)
        pack["grounding"] = [{"section": s, "tool": s, "as_of": _now_iso()} for s in sources]
        return _wrap("dossier_deep", "raven_deep_bundle", pack)

    def _catalyst_pack(self, ticker: str) -> dict[str, Any]:
        """Catalyst bundle: independent parts fetch in parallel.

        Wall time ≈ max(part) not sum. Output keys match the serial path.
        X stays soft-fail via shared cache / single-flight with x_search_ticker.
        """
        t = self._tk(ticker)
        pack: dict[str, Any] = {"ticker": t, "parts": {}}
        sources: list[str] = []

        def _price() -> tuple[str, Any, str | None]:
            try:
                from src.analysis.toolkit import get_ohlcv

                o = get_ohlcv(t, period="5d")
                return (
                    "price",
                    {
                        "current_price": o.get("current_price"),
                        "change_pct": o.get("change_pct"),
                        "volume_ratio": o.get("volume_ratio"),
                    },
                    "ohlcv",
                )
            except Exception as e:
                return "price", {"error": str(e)}, None

        def _news() -> tuple[str, Any, str | None]:
            try:
                from src.analysis.toolkit import get_news

                return "news", get_news(t, max_items=6), "news"
            except Exception as e:
                return "news", {"error": str(e)}, None

        def _web() -> tuple[str, Any, str | None]:
            try:
                w = self._web_search_ticker(t, angle="news", limit=6)
                val = w.get("value") if isinstance(w, dict) else w
                return "web_headlines", val, "web_search_ticker"
            except Exception as e:
                return "web_headlines", {"error": str(e)}, None

        def _si() -> tuple[str, Any, str | None]:
            try:
                from src.feeds.short_interest import get_short_data

                return "short_interest", get_short_data(t), "short_interest"
            except Exception as e:
                return "short_interest", {"error": str(e)}, None

        def _opt() -> tuple[str, Any, str | None]:
            try:
                from src.analysis.toolkit import get_options_summary

                return "options", get_options_summary(t), "options"
            except Exception as e:
                return "options", {"error": str(e)}, None

        def _sec() -> tuple[str, Any, str | None]:
            try:
                sec = self._get_sec_filings(t, limit=5)
                val = sec.get("value") if isinstance(sec, dict) else sec
                src = (
                    "sec_filings"
                    if isinstance(sec, dict) and not sec.get("error")
                    else None
                )
                return "sec_filings", val, src
            except Exception as e:
                return "sec_filings", {"error": str(e)}, None

        def _x() -> tuple[str, Any, str | None]:
            """X is the catalyst long pole (SuperGrok). Cap wait so other parts win wall."""
            import os
            from concurrent.futures import ThreadPoolExecutor as _Pool
            from concurrent.futures import TimeoutError as FuturesTimeout

            try:
                x_timeout = float(os.environ.get("FINBOT_CATALYST_X_TIMEOUT", "5") or 5)
            except (TypeError, ValueError):
                x_timeout = 5.0
            x_timeout = max(1.0, min(x_timeout, 30.0))

            def _x_inner() -> tuple[str, Any, str | None]:
                try:
                    from src.agent.tool_cache import cached_invoke

                    def _x_live() -> dict[str, Any]:
                        return self._x_search(ticker=t, limit=3)

                    xout = cached_invoke(
                        _x_live,
                        "x_search",
                        {"ticker": t, "limit": 3},
                    )
                    val = xout.get("value") if isinstance(xout, dict) else xout
                    if isinstance(val, dict) and val.get("ok"):
                        return "x_posts", val, "x_search"
                    if isinstance(val, dict) and val.get("error"):
                        return (
                            "x_posts",
                            {"ok": False, "error": val.get("error"), "posts": []},
                            None,
                        )
                    return "x_posts", val, None
                except Exception as e:
                    return "x_posts", {"ok": False, "error": str(e), "posts": []}, None

            # Do NOT use `with ThreadPoolExecutor` here: on timeout the context
            # manager shutdown(wait=True) would block until SuperGrok finishes.
            xp = _Pool(max_workers=1, thread_name_prefix="era-cat-x")
            try:
                fut = xp.submit(_x_inner)
                return fut.result(timeout=x_timeout)
            except FuturesTimeout:
                return (
                    "x_posts",
                    {
                        "ok": False,
                        "error": f"x_timeout_{x_timeout:.0f}s",
                        "posts": [],
                        "note": "catalyst continues without X; call x_search separately if needed",
                    },
                    None,
                )
            except Exception as e:
                return "x_posts", {"ok": False, "error": str(e), "posts": []}, None
            finally:
                try:
                    xp.shutdown(wait=False, cancel_futures=True)
                except TypeError:
                    # py<3.9 cancel_futures missing
                    xp.shutdown(wait=False)
                except Exception:
                    pass

        jobs = [_price, _news, _web, _si, _opt, _sec, _x]
        part_order = [
            "price",
            "news",
            "web_headlines",
            "short_interest",
            "options",
            "sec_filings",
            "x_posts",
        ]
        src_by_part: dict[str, str] = {}

        workers = min(7, max(2, len(jobs)))
        try:
            with ThreadPoolExecutor(
                max_workers=workers, thread_name_prefix="era-catalyst"
            ) as ex:
                futs = [ex.submit(fn) for fn in jobs]
                for fut in as_completed(futs):
                    part, val, src = fut.result()
                    pack["parts"][part] = val
                    if src:
                        src_by_part[part] = src
        except Exception:
            for fn in jobs:
                part, val, src = fn()
                pack["parts"][part] = val
                if src:
                    src_by_part[part] = src

        # Fill any missing keys (should not happen) and stable sources_ok order.
        for p in part_order:
            pack["parts"].setdefault(p, {"error": "missing"})
            if p in src_by_part:
                sources.append(src_by_part[p])

        pack["sources_ok"] = sources
        pack["source_count"] = len(sources)
        return _wrap("catalyst_pack", "raven_catalyst_bundle", pack)

    def _get_earnings(self, ticker: str) -> dict[str, Any]:
        """Earnings pack for a ticker (next event, last print, implied move)."""
        from src.analysis.earnings_pack import fetch_earnings_pack

        try:
            t = self._tk(ticker)
        except Exception:
            t = (ticker or "").strip().upper()
        try:
            pack = fetch_earnings_pack(t)
        except Exception as e:
            return _err("get_earnings", e)
        return _wrap("get_earnings", "earnings_pack", pack)

    def _get_customer_concentration(self, ticker: str) -> dict[str, Any]:
        """Customer concentration from latest 10-K/10-Q body language."""
        from src.analysis.toolkit import get_customer_concentration

        try:
            t = self._tk(ticker)
        except Exception:
            t = (ticker or "").strip().upper()
        try:
            out = get_customer_concentration(t)
        except Exception as e:
            return _err("get_customer_concentration", e)
        return _wrap("get_customer_concentration", "edgar_10k_text", out)

    def _macro_sec_pack(
        self,
        theme: str = "rates",
        tickers: str = "",
        max_tickers: int = 6,
        include_snippets: bool = True,
    ) -> dict[str, Any]:
        """Always-on pack: rate/macro-relevant EDGAR listings + risk snips.

        Theme universes: rates, banks, mreits, housing, consumer, macro.
        Optional tickers CSV overrides/extends the default universe.
        """
        from src.agent.macro_sec import build_macro_sec_pack, parse_ticker_csv

        extra = parse_ticker_csv(tickers)
        max_n = max(1, min(int(max_tickers or 6), 12))

        def _list(tk: str, limit: int, form_types: str) -> dict[str, Any]:
            return self._get_sec_filings(tk, limit=limit, form_types=form_types)

        def _body(url: str, max_chars: int) -> dict[str, Any]:
            from src.agent.edgar_body import fetch_filing_body

            return fetch_filing_body(url, max_chars=max_chars)

        # Prefer explicit tickers when provided; else theme universe.
        names = extra or None
        try:
            pack = build_macro_sec_pack(
                theme=theme or "rates",
                tickers=names,
                max_tickers=max_n,
                filings_per=4,
                include_snippets=bool(include_snippets),
                fetch_filings=_list,
                fetch_body=_body if include_snippets else None,
            )
        except Exception as e:
            return _err("macro_sec_pack", e)
        return _wrap("macro_sec_pack", "sec_edgar_aggregate", pack)

    def _deep_research(
        self,
        ticker: str,
        save_thesis: bool = True,
        include_chart: bool = True,
        include_sec_body: bool = True,
    ) -> dict[str, Any]:
        """Phased deep research → Discord-ready report.

        Per-user cooldown (default 180s). FINBOT_DEEP_RESEARCH_COOLDOWN_S=0 disables.
        """
        from src.agent.deep_research import DeepResearchRunner
        from src.agent.user_prefs import bound_is_owner, bound_user_id

        owner = bool(bound_is_owner())
        uid = str(bound_user_id() or "0")
        try:
            cooldown = float(os.environ.get("FINBOT_DEEP_RESEARCH_COOLDOWN_S", "180"))
        except ValueError:
            cooldown = 180.0
        if cooldown > 0:
            wait = cooldown - (time.time() - _DEEP_LAST.get(uid, 0.0))
            if wait > 0 and uid in _DEEP_LAST:
                return {
                    "tool": "deep_research",
                    "as_of": _now_iso(),
                    "error": (
                        f"deep_research rate limited: wait {int(wait) + 1}s "
                        f"(cooldown {int(cooldown)}s). Prefer dossier_quick / get_ohlcv."
                    ),
                    "retry_after_s": int(wait) + 1,
                }

        def call_tool(name: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
            if kwargs:
                return self.call(name, kwargs, is_owner=owner)
            if args and isinstance(args[0], dict):
                return self.call(name, args[0], is_owner=owner)
            return self.call(name, {}, is_owner=owner)

        runner = DeepResearchRunner(
            call_tool,
            save_thesis=bool(save_thesis),
            include_chart=bool(include_chart),
            include_sec_body=bool(include_sec_body),
        )
        result = runner.run(self._tk(ticker))
        if cooldown > 0:
            _DEEP_LAST[uid] = time.time()
        out = result.to_dict()
        if result.attachment_paths:
            path = result.attachment_paths[0]
            out["image_path"] = path
            out["image_ready"] = True
            out["attachment_path"] = path
        wrapped = _wrap("deep_research", "phased_pack", out)
        if result.attachment_paths:
            wrapped["attachment_path"] = result.attachment_paths[0]
        return wrapped

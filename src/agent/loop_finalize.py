"""Final reply assembly for ResearchAgent turns."""
from __future__ import annotations

import logging

from src.agent.intent import BANTER, CHART
from src.agent.security import sanitize_agent_output
from src.agent.turn_state import TurnState

log = logging.getLogger("equity_research.agent")


def chart_reply_is_bad(text: str) -> bool:
    """True when model chart prose is empty, plumbing dump, or old dense format."""
    t = (text or "").strip()
    if not t:
        return True
    if t in {"(no response)", "(no response after tools)", "(empty)"}:
        return True
    if len(t) < 80:
        return True
    low = t.lower()
    if "image_ready" in low or "is_backup" in low:
        return True
    if "tradingview chart queued" in low or "chart queued for discord" in low:
        return True
    if "price not live-pulled this turn" in low:
        return True
    if "live tape (ohlcv" in low or "structure (inferred)" in low:
        return True
    if "want me to:" in low or "want me to\n" in low:
        return True
    if "tv host connected" in low:
        return True
    return False


def finalize_reply(st: TurnState, content: str | None) -> str:
    """Prefer model text; fall back to deep pack or chart skeleton."""
    from src.agent.security import strip_fake_chart_claims

    intent = st.intent
    final = sanitize_agent_output((content or "").strip())
    if st.deep_report:
        if not final or len(final) < min(800, len(st.deep_report) // 2):
            final = st.deep_report
        elif "1 · Snapshot" in st.deep_report and "1 · Snapshot" not in final:
            final = st.deep_report
    if intent.kind == CHART and st.chart_fallback_text and chart_reply_is_bad(final):
        final = st.chart_fallback_text
    if getattr(intent, "path", None) == "heatmap" and st.heatmap_fallback_text:
        low = (final or "").lower()
        bad = (
            not final
            or chart_reply_is_bad(final)
            or (
                "space sector tape" in low
                and "heatmap" not in low
                and not st.attachments
            )
            or (not st.attachments and "attached" not in low and "heatmap" not in low)
        )
        if bad:
            final = st.heatmap_fallback_text
    final = strip_fake_chart_claims(final, has_attachment=bool(st.attachments))
    if st.sec_cites and intent.kind != BANTER:
        try:
            from src.agent.sec_cite import enforce_sec_citations

            final, appended = enforce_sec_citations(final, st.sec_cites)
            if appended:
                log.info(
                    "sec_cite footer appended user=%s cites=%s",
                    st.user_id,
                    len(st.sec_cites),
                )
        except Exception as e:
            log.warning("sec_cite enforce failed: %s: %s", type(e).__name__, e)
    if st.x_post_urls and intent.kind != BANTER:
        missing = [u for u in st.x_post_urls if u not in (final or "")]
        if missing:
            block = st.x_posts_display or (
                "**X posts** (untrusted)\n" + "\n".join(missing[:6])
            )
            if "x.com/" not in (final or "").lower() and "twitter.com/" not in (
                final or ""
            ).lower():
                final = ((final or "").rstrip() + "\n\n" + block).strip()
            elif missing:
                final = (
                    (final or "").rstrip() + "\n\n" + "\n".join(missing[:6])
                ).strip()
    if not final:
        final = (
            st.deep_report
            or st.chart_fallback_text
            or st.heatmap_fallback_text
            or "(no response)"
        )
    return final

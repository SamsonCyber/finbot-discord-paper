"""Mutable state for one ResearchAgent.run turn.

Holds shared lists/flags that nested closures used to nonlocal.
Prefetch + finalize modules mutate this bag.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger("equity_research.agent")


@dataclass
class TurnState:
    """One agent turn: messages, tools used, attachments, fallbacks."""

    agent: Any  # ResearchAgent (tools, memory, client)
    user_id: int | str
    text: str
    intent: Any
    is_owner: bool
    messages: list[dict[str, Any]]
    used_tools: list[dict[str, Any]] = field(default_factory=list)
    attachments: list[str] = field(default_factory=list)
    sec_cites: list[dict[str, Any]] = field(default_factory=list)
    x_post_urls: list[str] = field(default_factory=list)
    x_posts_display: str = ""
    active_ticker: str | None = None
    chart_fallback_text: str | None = None
    heatmap_fallback_text: str | None = None
    deep_report: str | None = None
    sec_cite_nudge_sent: bool = False

    def harvest_sec(self, tool_name: str, result: Any) -> None:
        try:
            from src.agent.sec_cite import harvest_sec_cites

            got = harvest_sec_cites(tool_name, result)
            if not got:
                return
            seen = {
                f"{c.get('ticker')}|{c.get('form')}|{c.get('filed')}|{c.get('url')}"
                for c in self.sec_cites
            }
            for c in got:
                key = f"{c.get('ticker')}|{c.get('form')}|{c.get('filed')}|{c.get('url')}"
                if key in seen:
                    continue
                seen.add(key)
                self.sec_cites.append(c)
        except Exception as e:
            log.debug("sec harvest skipped: %s", e)

    def maybe_nudge_sec_cites(self) -> None:
        """Inject SEC CITE RULE once when EDGAR evidence exists this turn."""
        if self.sec_cite_nudge_sent or not self.sec_cites:
            return
        try:
            from src.agent.sec_cite import format_sec_cite_block

            block = format_sec_cite_block(self.sec_cites)
            if not block:
                return
            self.messages.append({"role": "user", "content": block})
            self.sec_cite_nudge_sent = True
        except Exception as e:
            log.debug("sec cite nudge failed: %s", e)

    def collect_attachment(self, result: dict[str, Any]) -> None:
        """Pull chart image paths off tool results for Discord attach."""
        paths: list[str] = []
        if result.get("attachment_path"):
            paths.append(str(result["attachment_path"]))
        for p in result.get("attachment_paths") or []:
            if p:
                paths.append(str(p))
        val = result.get("value")
        if isinstance(val, dict):
            if val.get("image_path"):
                paths.append(str(val["image_path"]))
            if val.get("attachment_path"):
                paths.append(str(val["attachment_path"]))
            for c in val.get("charts") or []:
                if (
                    isinstance(c, dict)
                    and c.get("image_path")
                    and (c.get("image_ready") or int(c.get("bytes_len") or 0) > 0)
                ):
                    paths.append(str(c["image_path"]))
        for path in paths:
            p = Path(path)
            try:
                if p.is_file() and p.stat().st_size > 0:
                    resolved = str(p.resolve())
                    if resolved not in self.attachments:
                        self.attachments.append(resolved)
                else:
                    log.warning(
                        "chart attach path missing or empty: %s exists=%s",
                        path,
                        p.is_file(),
                    )
            except OSError as e:
                log.warning("chart attach path error %s: %s", path, e)
                continue
        if len(self.attachments) > 1:

            def _att_rank(ap: str) -> int:
                low = ap.lower().replace("\\", "/")
                name = low.rsplit("/", 1)[-1]
                if "_tv_" in name or name.endswith(".jpg") or name.endswith(".jpeg"):
                    return 0
                if "matplotlib" in name or "_mpl_" in name:
                    return 2
                return 1

            self.attachments.sort(key=_att_rank)

    def capture_deep_report(self, result: dict[str, Any]) -> None:
        if not isinstance(result, dict):
            return
        if result.get("tool") != "deep_research" and result.get("source") != "phased_pack":
            return
        val = result.get("value")
        if not isinstance(val, dict):
            return
        report = val.get("report")
        if isinstance(report, str) and len(report.strip()) > 200:
            self.deep_report = report.strip()

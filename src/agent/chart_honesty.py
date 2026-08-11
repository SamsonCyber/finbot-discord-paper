"""Never ship 'chart queued / attached / I'll pull it' without a real PNG.

Defense in depth for Discord: agent finalize + gateway re-check after
load_discord_files (missing files must not leave fake success text).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

# Success / promise language the model invents when no file exists
_CHART_SUCCESS_RE = re.compile(
    r"(?ix)"
    r"("
    r"tradingview\s+chart\s+queued"
    r"|chart\s+queued\s+(for\s+)?discord"
    r"|chart\s+queued"
    r"|png\s+queued"
    r"|image_ready\s*=\s*true"
    r"|is_backup\s*=\s*(?:true|false|null)"
    r"|error\s*=\s*null"
    r"|tv\s+host\s+connected"
    r"|chart\s+(is\s+)?(attached|attached\s+below|on\s+the\s+way|coming\s+(up|through)|ready)"
    r"|here'?s\s+(the\s+)?(chart|png|image)"
    r"|chart\s+(image\s+)?(is\s+)?ready"
    r"|(i'?ll|i\s+will|i\s+am\s+going\s+to|i'?m\s+going\s+to|gonna|going\s+to)"
    r"\s+(pull|send|post|queue|attach|grab|fetch)\s+(you\s+)?(a\s+|the\s+)?chart"
    r"|(pulling|sending|posting|queueing|queuing|attaching)\s+(a\s+|the\s+)?chart"
    r"|chart\s+will\s+(be\s+)?(attached|queued|posted|sent)"
    r"|discord\s+already\s+has\s+the\s+chart"
    r"|image\s+is\s+queued"
    r")"
)

# Plumbing lines (strip even when a real chart exists)
_PLUMBING_LINE_RE = re.compile(
    r"(?im)^[^\n]*(?:"
    r"image_ready\s*="
    r"|is_backup\s*="
    r"|error\s*=\s*null"
    r"|tv\s+host\s+connected"
    r"|source\s*=\s*`?(?:tv|matplotlib|none)"
    r")[^\n]*\n?"
)

# Full-line success claims when no attachment
_SUCCESS_LINE_RE = re.compile(
    r"(?im)^[^\n]*(?:"
    r"tradingview\s+chart\s+queued"
    r"|chart\s+queued"
    r"|png\s+queued"
    r"|image_ready"
    r"|chart\s+(is\s+)?attached"
    r"|here'?s\s+(the\s+)?chart"
    r"|chart\s+is\s+ready"
    r"|discord\s+already\s+has\s+the\s+chart"
    r"|image\s+is\s+queued"
    r"|(?:i'?ll|i\s+will|gonna|going\s+to)\s+(?:pull|send|post|queue|attach).{0,40}chart"
    r"|(?:pulling|sending|posting|queuing|queueing|attaching).{0,20}chart"
    r")[^\n]*\n?"
)

_HONEST_FAIL = (
    "**Chart:** no PNG attached this turn "
    "(fetch failed, path missing, or no chart tool ran). "
    "Not inventing a queue — say the ticker again if you want a retry."
)


def paths_with_real_files(paths: list[Any] | None) -> list[str]:
    """Keep only jail-safe existing images (Discord upload path jail).

    Uses is_safe_attachment_path: under agent_charts roots, image suffix,
    no secret path markers. Prevents secret-file exfil via attachment_path.
    """
    from src.agent.security import is_safe_attachment_path

    out: list[str] = []
    for raw in paths or []:
        ok, reason = is_safe_attachment_path(raw)
        if not ok:
            continue
        try:
            out.append(str(Path(str(raw)).expanduser().resolve()))
        except OSError:
            continue
    return out


def claims_chart_success(text: str) -> bool:
    """True if prose claims a chart was/will be delivered."""
    return bool(text and _CHART_SUCCESS_RE.search(text))


def enforce_chart_honesty(
    text: str,
    *,
    has_attachment: bool,
    force_fail_note: bool = False,
) -> str:
    """Return text safe to ship to Discord re: chart claims.

    has_attachment must mean a real file on disk (use paths_with_real_files).
    """
    raw = (text or "").strip()
    if not raw:
        if force_fail_note:
            return _HONEST_FAIL
        return raw

    # Detect lies on the original text (plumbing strip would erase the evidence)
    had_claim = claims_chart_success(raw)

    # Always strip plumbing dumps
    out = _PLUMBING_LINE_RE.sub("", raw)

    if has_attachment:
        # Real file: strip "queued" queue language (image is attached, not queued)
        out = re.sub(
            r"(?im)^[^\n]*(?:chart\s+queued|png\s+queued|image_ready|queued\s+for\s+discord|"
            r"tv\s+host\s+connected)[^\n]*\n?",
            "",
            out,
        )
        out = out.strip()
        return out or raw

    # No file: remove success/promise language line-by-line so we keep the rest of the take
    kept: list[str] = []
    for line in out.splitlines():
        if not claims_chart_success(line) and not _PLUMBING_LINE_RE.search(line + "\n"):
            kept.append(line)
            continue
        # Drop pure claim lines; keep residue if the line had real content
        residue = _CHART_SUCCESS_RE.sub("", line)
        residue = _PLUMBING_LINE_RE.sub("", residue + "\n").strip()
        residue = re.sub(r"^[.\s,;:—\-]+", "", residue).strip()
        if len(residue) >= 12:
            kept.append(residue)
    out = "\n".join(kept)
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"\n{3,}", "\n\n", out).strip()

    if had_claim or force_fail_note:
        if not out:
            return _HONEST_FAIL
        if "**Chart:**" not in out:
            out = out.rstrip() + "\n\n" + _HONEST_FAIL
    return out


# Back-compat name used by loop.py
def strip_fake_chart_claims(text: str, *, has_attachment: bool) -> str:
    return enforce_chart_honesty(text, has_attachment=has_attachment)

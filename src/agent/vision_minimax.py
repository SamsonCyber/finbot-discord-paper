"""MiniMax M3 vision: describe local chart images for Finbot / GB10 text models.

DeepSeek-V4-Flash on GB10 is text-only. Pattern:
  chart PNG/JPEG on disk → MiniMax M3 multimodal chat → prose read
  → inject as tool field `vision_read` for the agent (or any text LLM).

Uses OpenAI-compatible POST {base}/chat/completions with image_url data URIs.
"""

from __future__ import annotations

import base64
import logging
import mimetypes
import os
from pathlib import Path
from typing import Any

log = logging.getLogger("finbot.agent.vision_minimax")

DEFAULT_CHART_VISION_PROMPT = """You are a trading chart reader. Look at this market chart image only.

Write a tight visual read for a human trader (8-14 short sentences or bullets):
1. Asset/timeframe if labeled on the chart.
2. Price location vs recent range (high/low of visible window, % if readable).
3. Candles: trend / range / flush / squeeze feel from what is drawn.
4. Visible overlays: MAs, VWAP, volume bars, RSI/MACD panels if present.
5. Obvious support/resistance or boxes/lines if drawn on the chart.
6. Volume character if a volume pane is visible (quiet / expanding / climax).
7. What a careful trader would wait for next (level hold/break) based on the picture.

Rules:
- Only state what you can see. If a number is unreadable, say so.
- No tool plumbing. No "as an AI". No investment disclaimer essay.
- Prefer specific prices when digits are legible.
"""


def vision_enabled() -> bool:
    raw = (os.environ.get("FINBOT_CHART_VISION") or "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _mime_for(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if ext == ".png":
        return "image/png"
    if ext == ".webp":
        return "image/webp"
    if ext == ".gif":
        return "image/gif"
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "image/png"


def file_to_data_url(path: Path, *, max_bytes: int = 9_500_000) -> str:
    data = path.read_bytes()
    if len(data) > max_bytes:
        raise ValueError(f"image too large ({len(data)} bytes > {max_bytes})")
    if not data:
        raise ValueError("empty image file")
    b64 = base64.standard_b64encode(data).decode("ascii")
    return f"data:{_mime_for(path)};base64,{b64}"


def describe_image_file(
    path: str | Path,
    *,
    prompt: str | None = None,
    ticker: str | None = None,
    timeframe: str | None = None,
    max_tokens: int = 900,
    temperature: float = 0.2,
) -> dict[str, Any]:
    """Call MiniMax vision on a local image file.

    Returns:
      {ok, text, model, provider, path, error?}
    """
    import httpx

    out: dict[str, Any] = {
        "ok": False,
        "text": "",
        "model": "",
        "provider": "minimax",
        "path": str(path),
        "error": None,
    }
    if not vision_enabled():
        out["error"] = "FINBOT_CHART_VISION disabled"
        return out
    # Fail closed: only files under data/agent_charts with image suffix.
    try:
        from src.agent.chart_tools import resolve_safe_chart_image

        p = resolve_safe_chart_image(path)
        out["path"] = str(p)
    except ValueError as e:
        out["error"] = f"path denied: {e}"
        return out
    except Exception as e:
        out["error"] = f"path check failed: {type(e).__name__}: {e}"
        return out
    if not p.is_file():
        out["error"] = f"image not found: {p}"
        return out

    try:
        from src.agent.grok_client import (
            MINIMAX_DEFAULT_MODEL,
            GrokAuthError,
            resolve_minimax_credentials,
            strip_model_think,
        )
    except Exception as e:
        out["error"] = f"import grok_client failed: {type(e).__name__}: {e}"
        return out

    try:
        creds = resolve_minimax_credentials()
    except GrokAuthError as e:
        out["error"] = f"minimax auth: {e}"
        return out
    except Exception as e:
        out["error"] = f"minimax resolve: {type(e).__name__}: {e}"
        return out

    try:
        data_url = file_to_data_url(p)
    except Exception as e:
        out["error"] = f"image encode: {type(e).__name__}: {e}"
        return out

    model = (
        (os.environ.get("FINBOT_VISION_MODEL") or "").strip()
        or (os.environ.get("FINBOT_LLM_MODEL") or "").strip()
        or MINIMAX_DEFAULT_MODEL
    )
    # Force MiniMax family for vision; SuperGrok text fallback is not a VLM path here
    if not model.lower().startswith("minimax") and "m3" not in model.lower():
        model = MINIMAX_DEFAULT_MODEL

    user_bits = [prompt or DEFAULT_CHART_VISION_PROMPT]
    if ticker or timeframe:
        user_bits.append(
            f"Context from tools (may or may not match labels on chart): "
            f"ticker={ticker or '?'} timeframe={timeframe or '?'}."
        )
    text_prompt = "\n\n".join(user_bits)

    body = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max(200, min(int(max_tokens), 2000)),
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": text_prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": data_url, "detail": "high"},
                    },
                ],
            }
        ],
    }
    url = f"{creds.base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {creds.api_key}",
        "Content-Type": "application/json",
        "User-Agent": "Finbot-ChartVision/1.0",
    }
    timeout = float(os.environ.get("FINBOT_VISION_TIMEOUT", "90") or "90")

    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(url, headers=headers, json=body)
        if resp.status_code >= 400:
            out["error"] = f"HTTP {resp.status_code}: {resp.text[:400]}"
            log.warning("minimax vision fail status=%s body=%s", resp.status_code, resp.text[:200])
            return out
        data = resp.json()
    except Exception as e:
        out["error"] = f"request: {type(e).__name__}: {e}"
        log.warning("minimax vision request error: %s", e)
        return out

    try:
        msg = (data.get("choices") or [{}])[0].get("message") or {}
        content = msg.get("content") or msg.get("reasoning") or ""
        if isinstance(content, list):
            # Some multimodal replies return content parts
            parts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    parts.append(str(part.get("text") or ""))
                elif isinstance(part, str):
                    parts.append(part)
            content = "\n".join(p for p in parts if p)
        text = (strip_model_think(str(content)) or "").strip()
    except Exception as e:
        out["error"] = f"parse: {type(e).__name__}: {e}"
        return out

    if not text:
        out["error"] = "empty vision response"
        return out

    out["ok"] = True
    out["text"] = text
    out["model"] = model
    out["provider"] = str(creds.provider or "minimax")
    usage = data.get("usage") if isinstance(data, dict) else None
    if isinstance(usage, dict):
        out["usage"] = usage
    return out


def maybe_attach_vision_read(
    chart_value: dict[str, Any],
    *,
    ticker: str | None = None,
    timeframe: str | None = None,
) -> dict[str, Any]:
    """If chart has an image path and vision is on, add vision_read fields."""
    if not isinstance(chart_value, dict):
        return chart_value
    if not chart_value.get("image_ready"):
        return chart_value
    if not vision_enabled():
        chart_value["vision_read"] = None
        chart_value["vision_error"] = "disabled"
        return chart_value
    path = chart_value.get("image_path") or chart_value.get("attachment_path")
    if not path:
        chart_value["vision_error"] = "no image_path"
        return chart_value

    # Optional: only vision-describe real TV captures (skip matplotlib)
    only_tv = (os.environ.get("FINBOT_CHART_VISION_TV_ONLY") or "1").strip().lower()
    if only_tv not in ("0", "false", "no", "off"):
        src = str(chart_value.get("source") or "").lower()
        if src and src not in ("tv", "tradingview"):
            chart_value["vision_error"] = f"skipped non-tv source={src}"
            return chart_value

    result = describe_image_file(
        path,
        ticker=ticker or chart_value.get("ticker"),
        timeframe=timeframe or chart_value.get("timeframe") or chart_value.get("applied_timeframe"),
    )
    if result.get("ok"):
        chart_value["vision_read"] = result["text"]
        chart_value["vision_model"] = result.get("model")
        chart_value["vision_provider"] = result.get("provider")
        chart_value["vision_error"] = None
        # Hint for the text model (DeepSeek/MiniMax agent turn)
        note = (chart_value.get("note") or "").strip()
        extra = "MiniMax vision_read attached (use for visual structure; tape numbers from tools)."
        chart_value["note"] = f"{note}; {extra}" if note else extra
    else:
        chart_value["vision_read"] = None
        chart_value["vision_error"] = result.get("error") or "vision failed"
        log.info("chart vision skipped/fail: %s", chart_value["vision_error"])
    return chart_value

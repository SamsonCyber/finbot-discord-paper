"""MiniMax chart vision unit tests (no live network)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.agent import vision_minimax as vm


def test_vision_enabled_default(monkeypatch):
    monkeypatch.delenv("FINBOT_CHART_VISION", raising=False)
    assert vm.vision_enabled() is True
    monkeypatch.setenv("FINBOT_CHART_VISION", "0")
    assert vm.vision_enabled() is False


def test_file_to_data_url_png(tmp_path: Path):
    p = tmp_path / "c.png"
    p.write_bytes(b"\x89PNG\r\n\x1a\n" + b"x" * 20)
    url = vm.file_to_data_url(p)
    assert url.startswith("data:image/png;base64,")


def test_maybe_attach_skips_non_tv(monkeypatch, tmp_path: Path):
    p = tmp_path / "x.png"
    p.write_bytes(b"\x89PNG\r\n\x1a\n" + b"x" * 20)
    monkeypatch.setenv("FINBOT_CHART_VISION", "1")
    monkeypatch.setenv("FINBOT_CHART_VISION_TV_ONLY", "1")
    called = {"n": 0}

    def boom(*_a, **_k):
        called["n"] += 1
        return {"ok": True, "text": "nope"}

    monkeypatch.setattr(vm, "describe_image_file", boom)
    out = vm.maybe_attach_vision_read(
        {"image_ready": True, "image_path": str(p), "source": "matplotlib"}
    )
    assert called["n"] == 0
    assert out.get("vision_error", "").startswith("skipped")


def test_maybe_attach_calls_for_tv(monkeypatch, tmp_path: Path):
    p = tmp_path / "x.png"
    p.write_bytes(b"\x89PNG\r\n\x1a\n" + b"x" * 20)
    monkeypatch.setenv("FINBOT_CHART_VISION", "1")
    monkeypatch.setenv("FINBOT_CHART_VISION_TV_ONLY", "1")

    def fake(*_a, **_k):
        return {"ok": True, "text": "bullish pullback", "model": "MiniMax-M3", "provider": "minimax"}

    monkeypatch.setattr(vm, "describe_image_file", fake)
    out = vm.maybe_attach_vision_read(
        {"image_ready": True, "image_path": str(p), "source": "tv", "ticker": "NVDA"}
    )
    assert out.get("vision_read") == "bullish pullback"
    assert out.get("vision_model") == "MiniMax-M3"

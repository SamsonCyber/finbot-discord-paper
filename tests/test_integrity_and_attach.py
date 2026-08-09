"""Tokenizer integrity + Discord attachment path jail."""

from __future__ import annotations

from src.agent.security import is_safe_attachment_path
from src.models.token_chart import (
    _integrity_path,
    _save_integrity,
    _verify_integrity,
)


def test_verify_integrity_refuses_missing_sidecar(tmp_path, monkeypatch):
    monkeypatch.delenv("FINBOT_ALLOW_UNSIGNED_TOKENIZER", raising=False)
    pkl = tmp_path / "candle_tokenizer.pkl"
    pkl.write_bytes(b"not-a-real-pickle-but-enough")
    assert _verify_integrity(pkl) is False


def test_verify_integrity_allows_missing_with_opt_in(tmp_path, monkeypatch):
    monkeypatch.setenv("FINBOT_ALLOW_UNSIGNED_TOKENIZER", "1")
    pkl = tmp_path / "candle_tokenizer.pkl"
    pkl.write_bytes(b"bytes")
    assert _verify_integrity(pkl) is True


def test_verify_integrity_match_and_mismatch(tmp_path, monkeypatch):
    monkeypatch.delenv("FINBOT_ALLOW_UNSIGNED_TOKENIZER", raising=False)
    pkl = tmp_path / "model.pkl"
    pkl.write_bytes(b"abc123")
    _save_integrity(pkl)
    assert _integrity_path(pkl).exists()
    assert _verify_integrity(pkl) is True
    # Corrupt
    pkl.write_bytes(b"tampered")
    assert _verify_integrity(pkl) is False


def test_attachment_jail_accepts_image_under_root(tmp_path, monkeypatch):
    root = tmp_path / "agent_charts"
    root.mkdir()
    img = root / "spy.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)
    monkeypatch.setenv("FINBOT_ATTACHMENT_ROOTS", str(root))
    # Clear any cached behavior by calling after env set
    ok, reason = is_safe_attachment_path(img)
    assert ok is True, reason


def test_attachment_jail_rejects_outside_root(tmp_path, monkeypatch):
    root = tmp_path / "agent_charts"
    root.mkdir()
    outside = tmp_path / "secrets"
    outside.mkdir()
    evil = outside / "key.png"
    evil.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    monkeypatch.setenv("FINBOT_ATTACHMENT_ROOTS", str(root))
    ok, reason = is_safe_attachment_path(evil)
    assert ok is False
    assert "outside" in reason or "root" in reason


def test_attachment_jail_rejects_non_image(tmp_path, monkeypatch):
    root = tmp_path / "agent_charts"
    root.mkdir()
    f = root / "notes.txt"
    f.write_text("hello")
    monkeypatch.setenv("FINBOT_ATTACHMENT_ROOTS", str(root))
    ok, reason = is_safe_attachment_path(f)
    assert ok is False
    assert "suffix" in reason

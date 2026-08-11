"""Regression tests for red-team findings (path LFI, egress userinfo)."""

from __future__ import annotations

from pathlib import Path

import pytest


def test_validate_url_rejects_userinfo():
    from src.agent.egress import validate_url

    for u in (
        "https://evil.com@sec.gov/",
        "https://user:pass@www.sec.gov/Archives/",
        "https://sec.gov@evil.com/",
        "https://www.sec.gov@127.0.0.1/",
    ):
        v = validate_url(u, resolve_dns=False)
        assert v.ok is False, u
        assert "userinfo" in (v.reason or "").lower() or "allowlist" in (v.reason or "").lower() or "private" in (v.reason or "").lower(), (
            u,
            v.reason,
        )


def test_validate_url_still_allows_clean_sec():
    from src.agent.egress import validate_url

    u = "https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/aapl-20240928.htm"
    v = validate_url(u, resolve_dns=False)
    assert v.ok is True, v.reason


def test_resolve_safe_chart_image_blocks_secrets(tmp_path, monkeypatch):
    from src.agent import chart_tools as ct

    charts = tmp_path / "agent_charts"
    charts.mkdir()
    good = charts / "AAPL_D.png"
    good.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)

    secrets = tmp_path / "secrets"
    secrets.mkdir()
    secret = secrets / "minimax_api_key.txt"
    secret.write_text("sk-secret-value-should-not-read", encoding="utf-8")

    monkeypatch.setattr(ct, "chart_dir", lambda: charts)

    ok = ct.resolve_safe_chart_image(str(good))
    assert ok == good.resolve()

    with pytest.raises(ValueError, match="outside|agent_charts"):
        ct.resolve_safe_chart_image(str(secret))

    with pytest.raises(ValueError, match="outside|agent_charts"):
        ct.resolve_safe_chart_image("/etc/passwd")

    # symlink escape if supported
    link = charts / "escape.png"
    try:
        link.symlink_to(secret)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not available")
    with pytest.raises(ValueError):
        ct.resolve_safe_chart_image(str(link))


def test_describe_image_file_denies_secret_path(tmp_path, monkeypatch):
    from src.agent import chart_tools as ct
    from src.agent import vision_minimax as vm

    charts = tmp_path / "agent_charts"
    charts.mkdir()
    monkeypatch.setattr(ct, "chart_dir", lambda: charts)
    monkeypatch.setattr(vm, "vision_enabled", lambda: True)

    secret = tmp_path / "key.txt"
    secret.write_text("super-secret-key-material", encoding="utf-8")
    out = vm.describe_image_file(str(secret))
    assert out.get("ok") is False
    assert "path denied" in str(out.get("error") or "").lower() or "outside" in str(
        out.get("error") or ""
    ).lower()
    # Must not leak file body into text
    assert "super-secret-key-material" not in str(out)


def test_paths_with_real_files_jails_secrets(tmp_path, monkeypatch):
    from src.agent import chart_honesty as ch
    from src.agent import security as sec

    charts = tmp_path / "agent_charts"
    charts.mkdir()
    good = charts / "ok.png"
    good.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    secrets = tmp_path / "secrets"
    secrets.mkdir()
    bad = secrets / "token.txt"
    bad.write_text("secret", encoding="utf-8")
    bad_img = secrets / "token.png"
    bad_img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)

    monkeypatch.setattr(sec, "attachment_roots", lambda: [charts.resolve()])
    kept = ch.paths_with_real_files([str(good), str(bad), str(bad_img), "/etc/passwd"])
    assert any(Path(p).name == "ok.png" for p in kept)
    assert not any("token" in p.lower() or "passwd" in p.lower() for p in kept)


def test_is_safe_attachment_path_blocks_secret_markers(tmp_path, monkeypatch):
    from src.agent import security as sec

    charts = tmp_path / "agent_charts"
    charts.mkdir()
    monkeypatch.setattr(sec, "attachment_roots", lambda: [charts.resolve()])
    ok_png = charts / "AAPL_D.png"
    ok_png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"x" * 40)
    assert sec.is_safe_attachment_path(ok_png)[0] is True
    assert sec.is_safe_attachment_path("/opt/finbot/secrets/minimax_api_key.txt")[0] is False


def test_describe_chart_image_tool_denies_etc_passwd(monkeypatch, tmp_path):
    from src.agent import chart_tools as ct
    from src.agent.tools.charts import ChartToolsMixin
    from src.agent.tools.registry import ToolRegistry

    charts = tmp_path / "agent_charts"
    charts.mkdir()
    monkeypatch.setattr(ct, "chart_dir", lambda: charts)

    reg = ToolRegistry()
    if "describe_chart_image" not in reg._handlers:
        # Ensure mixin method exists for registration
        assert hasattr(ChartToolsMixin, "_describe_chart_image")
        # re-init may still need hasattr at register time - force call path
        mixin = ChartToolsMixin()
        res = mixin._describe_chart_image(path="/etc/passwd")
        assert res.get("error")
        assert "denied" in str(res.get("error")).lower() or "path" in str(res.get("error")).lower()
        return

    res = reg.call("describe_chart_image", {"path": "/etc/passwd"}, is_owner=True)
    err = str(res.get("error") or "")
    val = res.get("value") if isinstance(res.get("value"), dict) else {}
    blob = err + str(val)
    assert "denied" in blob.lower() or "path" in blob.lower() or "error" in res
    assert "root:" not in blob

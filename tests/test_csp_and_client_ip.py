"""CSP toggle + client IP helper consistency (source + unit)."""

from __future__ import annotations

from src.auth_middleware import _get_client_ip, _is_localhost


class _FakeClient:
    def __init__(self, host):
        self.host = host


class _FakeRequest:
    def __init__(self, host, headers=None):
        self.client = _FakeClient(host)
        self.headers = headers or {}


def test_get_client_ip_ignores_xff_by_default(monkeypatch):
    monkeypatch.setattr("src.auth_middleware._TRUST_PROXY", False)
    req = _FakeRequest("10.0.0.5", {"x-forwarded-for": "1.2.3.4"})
    assert _get_client_ip(req) == "10.0.0.5"


def test_get_client_ip_honors_xff_when_trust_proxy(monkeypatch):
    monkeypatch.setattr("src.auth_middleware._TRUST_PROXY", True)
    req = _FakeRequest("10.0.0.5", {"x-forwarded-for": "8.8.8.8, 9.9.9.9"})
    assert _get_client_ip(req) == "8.8.8.8"


def test_is_localhost_variants():
    assert _is_localhost("127.0.0.1") is True
    assert _is_localhost("::1") is True
    assert _is_localhost("10.0.0.1") is False

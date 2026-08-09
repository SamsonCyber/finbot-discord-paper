"""X search must use SuperGrok when chat primary is MiniMax.

Regression: resolve_grok_credentials() under FINBOT_LLM_PROVIDER=minimax
returned MiniMax keys; x_search then POSTed tools=x_search to MiniMax and
failed with unknown model.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.agent.grok_client import GrokCredentials


class TestXSearchUsesSuperGrok:
    def test_x_search_via_grok_calls_resolve_supergrok_not_primary(self, monkeypatch):
        monkeypatch.setenv("FINBOT_LLM_PROVIDER", "minimax")
        monkeypatch.delenv("LLM_MODEL", raising=False)
        monkeypatch.setenv("FINBOT_X_SEARCH_MODEL", "grok-4-1-fast")

        fake_creds = GrokCredentials(
            api_key="eyJtest.super.grok",
            base_url="https://api.x.ai/v1",
            provider="supergrok-oauth",
        )

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "output_text": (
                "- **@marketuser**: AAPL looking strong into print "
                "https://x.com/marketuser/status/1234567890123456789"
            ),
            "output": [],
        }

        with (
            patch(
                "src.agent.grok_client.resolve_supergrok_credentials",
                return_value=fake_creds,
            ) as res_sg,
            patch("src.agent.grok_client.resolve_grok_credentials") as res_primary,
            patch("httpx.Client") as client_cls,
        ):
            client = MagicMock()
            client.__enter__ = MagicMock(return_value=client)
            client.__exit__ = MagicMock(return_value=False)
            client.post.return_value = mock_resp
            client_cls.return_value = client

            from src.agent.x_client import _x_search_via_grok

            out = _x_search_via_grok("$AAPL stock", 5, "Latest")

            res_sg.assert_called()
            res_primary.assert_not_called()
            assert out.get("ok") is True
            assert out.get("backend") == "supergrok_responses"
            # Posted to xAI, not MiniMax
            call_kw = client.post.call_args
            url = call_kw[0][0] if call_kw[0] else call_kw.kwargs.get("url")
            assert "x.ai" in str(url)
            assert "minimax" not in str(url).lower()
            body = call_kw.kwargs.get("json") or (call_kw[1].get("json") if len(call_kw) > 1 else None)
            if body is None and call_kw[0] and len(call_kw[0]) > 1:
                body = None
            # httpx Client.post(url, headers=..., json=body)
            body = client.post.call_args.kwargs.get("json")
            assert body is not None
            assert body.get("model") == "grok-4-1-fast"
            assert body.get("tools") == [{"type": "x_search"}]
            assert any(
                "AAPL" in (p.get("text") or "") or p.get("username") == "marketuser"
                for p in (out.get("posts") or [])
            )

    def test_x_search_refuses_minimax_base_url(self, monkeypatch):
        monkeypatch.setenv("FINBOT_LLM_PROVIDER", "minimax")
        bad = GrokCredentials(
            api_key="sk-cp-fake",
            base_url="https://api.minimax.io/v1",
            provider="minimax",
        )
        with patch(
            "src.agent.grok_client.resolve_supergrok_credentials",
            return_value=bad,
        ):
            from src.agent.x_client import _x_search_via_grok

            out = _x_search_via_grok("NVDA", 3, "Latest")
            assert out.get("ok") is False
            assert "MiniMax" in (out.get("error") or "") or "minimax" in (
                out.get("error") or ""
            ).lower()

    def test_x_search_ticker_calls_x_search(self, monkeypatch):
        monkeypatch.setenv("FINBOT_LLM_PROVIDER", "minimax")
        captured: dict = {}

        def fake_search(query, *, limit=10, mode="Latest"):
            captured["query"] = query
            captured["limit"] = limit
            return {
                "ok": True,
                "backend": "supergrok_responses",
                "posts": [{"text": "hi", "username": "u"}],
                "count": 1,
                "query": query,
            }

        with patch("src.agent.x_client.x_search", side_effect=fake_search):
            from src.agent.x_client import x_search_ticker

            out = x_search_ticker("aapl", limit=4)
            assert out["ok"] is True
            assert "AAPL" in captured["query"].upper() or "$AAPL" in captured["query"].upper()
            assert captured["limit"] == 4

    def test_tool_mixin_x_search_surfaces_backend(self, monkeypatch):
        monkeypatch.setenv("FINBOT_LLM_PROVIDER", "minimax")

        class Reg:
            def _tk(self, t):
                return (t or "").upper()

        from src.agent.tools.x_tools import XToolsMixin

        class T(Reg, XToolsMixin):
            pass

        with patch(
            "src.agent.x_client.x_search",
            return_value={
                "ok": True,
                "backend": "supergrok_responses",
                "posts": [],
                "count": 0,
                "query": "test",
            },
        ):
            t = T()
            out = t._x_search("NVDA news", limit=3)
            assert out["tool"] == "x_search"
            assert out["source"] == "supergrok_responses"
            assert out["value"]["ok"] is True

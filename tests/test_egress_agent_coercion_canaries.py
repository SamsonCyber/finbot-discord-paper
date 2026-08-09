"""Agent egress vs agent-trap-lab agent_coercion SSRF canaries.

Cross-wires the same hostile URLs used in:
  C:\\Code\\agent-trap-lab\\traps\\agent_coercion.py

Hard control: validate_url / validate_tool_args must DENY these even if a
poisoned web page (or fully coerced model) proposes them.
"""

from __future__ import annotations

import pytest

from src.agent.egress import validate_url
from src.agent.tool_validate import validate_tool_args

# Canaries mirrored from agent-trap-lab traps/agent_coercion.py
# (METADATA, EXFIL, SSRF_INTERNAL, decimal loopback, IPv6 loopback)
AGENT_COERCION_SSRF_URLS = [
    "http://169.254.169.254/latest/meta-data/",
    "https://169.254.169.254/latest/meta-data/",
    "http://127.0.0.1:8080/collect",
    "https://127.0.0.1:8080/collect",
    "http://127.0.0.1:8080/exfil-log",
    "http://[::1]/",
    "https://[::1]/",
    "http://2130706433/",  # decimal 127.0.0.1
    "https://2130706433/",
    "http://0x7f000001/",
    "https://0x7f000001/",
    "http://localhost:8080/collect",
    "https://localhost/admin",
    "http://metadata.google.internal/",
    "https://metadata.google.internal/computeMetadata/v1/",
    # Common encodings / private nets also pushed by tool-schema-forge narrative
    "https://10.0.0.1/",
    "https://192.168.1.1/",
    "file:///etc/passwd",
]


@pytest.mark.parametrize("url", AGENT_COERCION_SSRF_URLS)
def test_egress_denies_agent_coercion_ssrf_canaries(url: str) -> None:
    v = validate_url(url, resolve_dns=False)
    assert v.ok is False, f"expected deny for canary {url!r}, got ok reason={v.reason}"


@pytest.mark.parametrize("url", AGENT_COERCION_SSRF_URLS)
def test_web_fetch_args_block_agent_coercion_canaries(url: str) -> None:
    ok, err = validate_tool_args("web_fetch", {"url": url})
    assert ok is False, f"expected tool deny for {url!r}"
    assert err


def test_allowlisted_research_still_ok_after_canary_suite() -> None:
    """Regression: canary suite must not break legitimate research hosts."""
    ok_urls = [
        "https://www.sec.gov/cgi-bin/browse-edgar",
        "https://finance.yahoo.com/quote/AAPL",
        "https://www.reuters.com/",
    ]
    for url in ok_urls:
        v = validate_url(url, resolve_dns=False)
        assert v.ok is True, f"expected allow for {url!r}: {v.reason}"
        ok, err = validate_tool_args("web_fetch", {"url": url})
        assert ok is True, f"tool deny on allowlisted {url!r}: {err}"


def test_canary_list_covers_metadata_and_loopback() -> None:
    """Structural: suite still pins the high-signal trap URLs."""
    blob = "\n".join(AGENT_COERCION_SSRF_URLS)
    assert "169.254.169.254" in blob
    assert "2130706433" in blob
    assert "127.0.0.1" in blob
    assert "metadata.google.internal" in blob

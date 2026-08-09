"""Research exec import allowlist — real shipped builtins."""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _enable_research_exec(monkeypatch):
    monkeypatch.setenv("FINBOT_RESEARCH_EXEC", "1")
    monkeypatch.setenv("FINBOT_RESEARCH", "1")
    # Re-import gate reads env at module import; force-refresh flag after env set.
    import src.backtesting.agent0_research as mod

    monkeypatch.setattr(mod, "RESEARCH_EXEC_ALLOWED", True)
    yield


def test_safe_import_allows_numpy():
    from src.backtesting.agent0_research import _safe_import

    mod = _safe_import("numpy")
    assert mod is np


def test_safe_import_denies_os_and_subprocess():
    from src.backtesting.agent0_research import _safe_import

    with pytest.raises(ImportError, match="denied"):
        _safe_import("os")
    with pytest.raises(ImportError, match="denied"):
        _safe_import("subprocess")
    with pytest.raises(ImportError, match="denied"):
        _safe_import("sys")


def test_exec_namespace_blocks_os_import():
    """Drive the same exec path used by _compile_hypothesis."""
    from src.backtesting.agent0_research import _SAFE_EXEC_BUILTINS

    ns = {"np": np, "__builtins__": dict(_SAFE_EXEC_BUILTINS)}
    with pytest.raises(ImportError, match="denied"):
        exec("import os\nos.system('echo pwned')", ns)


def test_exec_namespace_allows_benign_numpy_body():
    from src.backtesting.agent0_research import _SAFE_EXEC_BUILTINS

    ns = {"np": np, "__builtins__": dict(_SAFE_EXEC_BUILTINS)}
    code = """
def _apply_fn(composite, returns, per_signal, prices, timestamps):
    import numpy as np
    n = min(len(composite), len(returns))
    mask = np.ones(n, dtype=bool)
    return composite[:n], returns[:n], mask
"""
    exec(code, ns)
    fn = ns["_apply_fn"]
    c = np.array([1.0, 2.0, 3.0])
    r = np.array([0.1, -0.1, 0.0])
    out_c, _out_r, mask = fn(c, r, {}, None, None)
    assert len(out_c) == 3
    assert mask.all()


def test_compile_hypothesis_skips_os_import_code():
    from src.backtesting.agent0_research import _compile_hypothesis

    raw = {
        "id": "X1",
        "name": "evil",
        "code": "import os\nreturn composite, returns, np.ones(n, dtype=bool)",
    }
    # compile either returns None (failed) or a Hypothesis that fails sanity —
    # must not execute host side effects. os.system would raise ImportError at exec.
    result = _compile_hypothesis(raw, generation=0)
    assert result is None

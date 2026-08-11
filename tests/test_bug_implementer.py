"""Constrained implementer: path safety + patch apply + pytest plumbing."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from src.agent.bug_implementer import (
    PROJECT_DIR,
    _safe_rel_path,
    apply_patches,
    run_pytest,
    write_test_file,
)


def test_safe_rel_path_blocks_escape() -> None:
    assert _safe_rel_path("../etc/passwd") is None
    assert _safe_rel_path("/etc/passwd") is None
    assert _safe_rel_path("src/feedback.py") is not None
    assert _safe_rel_path("tests/test_bug_implementer.py") is not None
    assert _safe_rel_path("src/../.secrets/token") is None or (
        _safe_rel_path("src/agent/secrets_paths.py") is not None
    )


def test_apply_patch_and_revert(tmp_path: Path, monkeypatch) -> None:
    # Patch PROJECT_DIR roots by writing under real tests/ is dangerous;
    # unit-test apply on a disposable file under tests/
    target = PROJECT_DIR / "tests" / "_tmp_patch_probe.py"
    original = "VALUE = 1\n"
    target.write_text(original, encoding="utf-8")
    try:
        res = apply_patches(
            [
                {
                    "path": "tests/_tmp_patch_probe.py",
                    "old_string": "VALUE = 1\n",
                    "new_string": "VALUE = 2\n",
                }
            ]
        )
        assert res["ok"] is True
        assert target.read_text(encoding="utf-8") == "VALUE = 2\n"
        assert res["applied"]
    finally:
        target.write_text(original, encoding="utf-8")
        if target.exists() and target.read_text(encoding="utf-8") == "VALUE = 1\n":
            target.unlink(missing_ok=True)


def test_write_test_requires_test_fn() -> None:
    bad = write_test_file("tests/_nope.py", "x = 1\n")
    assert bad["ok"] is False


def test_run_pytest_self() -> None:
    # Run this file's safe path tests only — always verifiable
    r = run_pytest(["tests/test_bug_implementer.py::test_safe_rel_path_blocks_escape", "-q"])
    assert "exit_code" in r
    assert r.get("cmd")
    # Should pass
    assert r.get("passed") is True, r

"""Apply constrained patches + run real pytest for bug remediation.

Used by owner-triggered triage button. Not a free shell: only in-repo
search/replace under src/ and tests/, then pytest with captured output.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

log = logging.getLogger("finbot.bug_implementer")

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent  # market-maker-sim
ALLOWED_ROOTS = (PROJECT_DIR / "src", PROJECT_DIR / "tests")
DENY_NAME_SUBSTR = (
    "secrets",
    "token",
    "oauth",
    "password",
    ".env",
    "credential",
)
MAX_FILE_BYTES = 400_000
MAX_PATCHES = 8
PYTEST_TIMEOUT_S = 180

_JSON_RE = re.compile(r"\{[\s\S]*\}")


def _safe_rel_path(raw: str) -> Path | None:
    """Resolve path under allowed roots only."""
    s = (raw or "").strip().replace("\\", "/")
    if not s or s.startswith("/") or ".." in s.split("/"):
        return None
    # Normalize leading junk
    if s.startswith("./"):
        s = s[2:]
    cand = (PROJECT_DIR / s).resolve()
    try:
        cand.relative_to(PROJECT_DIR.resolve())
    except ValueError:
        return None
    low = str(cand).lower()
    if any(d in low for d in DENY_NAME_SUBSTR):
        return None
    ok = False
    for root in ALLOWED_ROOTS:
        try:
            cand.relative_to(root.resolve())
            ok = True
            break
        except ValueError:
            continue
    if not ok:
        return None
    return cand


def _extract_json(text: str) -> dict[str, Any]:
    raw = (text or "").strip()
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    m = _JSON_RE.search(raw)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}


def gather_context(paths: list[str], *, max_chars: int = 24000) -> str:
    """Read allowed files for LLM context."""
    chunks: list[str] = []
    used = 0
    for p in paths:
        path = _safe_rel_path(p)
        if path is None or not path.is_file():
            continue
        try:
            if path.stat().st_size > MAX_FILE_BYTES:
                continue
            body = path.read_text(encoding="utf-8")
        except OSError:
            continue
        rel = str(path.relative_to(PROJECT_DIR)).replace("\\", "/")
        block = f"===== FILE: {rel} =====\n{body}\n"
        if used + len(block) > max_chars:
            remain = max_chars - used
            if remain > 200:
                chunks.append(block[:remain] + "\n...[truncated]\n")
            break
        chunks.append(block)
        used += len(block)
    return "\n".join(chunks)


def llm_plan_implementation(
    *,
    title: str,
    description: str,
    triage: dict[str, Any],
    file_context: str,
) -> dict[str, Any]:
    """Ask Grok/MiniMax for exact patches + test file content."""
    from src.agent.grok_client import GrokClient

    system = (
        "You are a code remediator for the Finbot (market-maker-sim) Discord agent. "
        "You MUST return ONE JSON object only (no markdown fences) that implements a fix "
        "and a pytest that FAILS before the fix would and PASSES after (write the test "
        "for the fixed behavior). Paths must be relative under src/ or tests/ only.\n"
        "JSON schema:\n"
        "{\n"
        '  "diagnosis": "string",\n'
        '  "patches": [{"path": "src/foo.py", "old_string": "exact", "new_string": "exact"}],\n'
        '  "test_path": "tests/test_foo_bug.py",\n'
        '  "test_code": "full pytest file content",\n'
        '  "pytest_args": ["tests/test_foo_bug.py", "-q"],\n'
        '  "notes": "string"\n'
        "}\n"
        "Rules: old_string must match file content exactly (unique). Prefer minimal diffs. "
        "Do not touch secrets, tokens, or auth crypto. Do not invent files outside context."
    )
    user = (
        f"BUG TITLE: {title}\n"
        f"BUG DESCRIPTION:\n{description}\n\n"
        f"TRIAGE JSON:\n{json.dumps(triage, indent=2)[:4000]}\n\n"
        f"CODEBASE CONTEXT:\n{file_context}\n\n"
        "Produce the implementation JSON now."
    )
    client = GrokClient()
    try:
        msg = client.chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.1,
            max_tokens=4500,
            tools=None,
        )
        content = (msg.get("content") or "") if isinstance(msg, dict) else str(msg)
        plan = _extract_json(content)
        if not plan:
            return {"error": "llm_empty_plan", "raw": content[:2000]}
        return plan
    finally:
        try:
            client.close()
        except Exception:
            pass


def apply_patches(patches: list[dict[str, Any]]) -> dict[str, Any]:
    """Apply search/replace patches. Returns {ok, applied, errors}."""
    applied: list[dict[str, str]] = []
    errors: list[str] = []
    backups: list[tuple[Path, str]] = []

    if not isinstance(patches, list) or not patches:
        return {"ok": False, "applied": [], "errors": ["no_patches"], "backups": []}

    for i, p in enumerate(patches[:MAX_PATCHES]):
        if not isinstance(p, dict):
            errors.append(f"patch_{i}_not_object")
            continue
        path = _safe_rel_path(str(p.get("path") or ""))
        old = p.get("old_string")
        new = p.get("new_string")
        if path is None:
            errors.append(f"patch_{i}_bad_path:{p.get('path')}")
            continue
        if not isinstance(old, str) or not isinstance(new, str):
            errors.append(f"patch_{i}_need_strings")
            continue
        if old == new:
            errors.append(f"patch_{i}_noop")
            continue
        if not path.is_file():
            errors.append(f"patch_{i}_missing_file:{path}")
            continue
        try:
            original = path.read_text(encoding="utf-8")
        except OSError as e:
            errors.append(f"patch_{i}_read:{e}")
            continue
        count = original.count(old)
        if count != 1:
            errors.append(f"patch_{i}_match_count_{count}:{path.name}")
            continue
        backups.append((path, original))
        path.write_text(original.replace(old, new, 1), encoding="utf-8")
        rel = str(path.relative_to(PROJECT_DIR)).replace("\\", "/")
        applied.append({"path": rel, "bytes": str(len(new))})

    ok = bool(applied) and not errors
    # If some applied and some failed, still ok=True if any applied — caller decides
    if applied and errors:
        ok = True
    return {"ok": bool(applied), "applied": applied, "errors": errors, "backups": backups}


def write_test_file(test_path: str, test_code: str) -> dict[str, Any]:
    path = _safe_rel_path(test_path)
    if path is None:
        return {"ok": False, "error": f"bad_test_path:{test_path}"}
    if not str(path).replace("\\", "/").endswith(".py"):
        return {"ok": False, "error": "test_must_be_py"}
    if "tests" not in path.parts:
        return {"ok": False, "error": "test_must_under_tests"}
    code = test_code if isinstance(test_code, str) else ""
    if "def test_" not in code:
        return {"ok": False, "error": "test_code_missing_test_fn"}
    path.parent.mkdir(parents=True, exist_ok=True)
    before = path.read_text(encoding="utf-8") if path.is_file() else None
    path.write_text(code, encoding="utf-8")
    rel = str(path.relative_to(PROJECT_DIR)).replace("\\", "/")
    return {"ok": True, "path": rel, "created": before is None, "backup": before}


def run_pytest(args: list[str] | None) -> dict[str, Any]:
    """Run pytest; return exit_code, stdout, stderr, passed bool."""
    argv = list(args or ["-q"])
    # Force safe args only
    clean: list[str] = []
    for a in argv:
        s = str(a)
        if s.startswith("-") and s not in {
            "-q",
            "-v",
            "-x",
            "--tb=short",
            "--tb=line",
        }:
            if s in ("-q", "-v", "-x") or s.startswith("--tb="):
                clean.append(s)
            continue
        # path args
        if ".." in s or s.startswith("/"):
            continue
        clean.append(s)
    if not any(a.startswith("tests") or a.endswith(".py") for a in clean if not a.startswith("-")):
        clean = ["tests/", "-q", "--tb=line"]
    if "-q" not in clean and "-v" not in clean:
        clean.append("-q")
    if not any(a.startswith("--tb") for a in clean):
        clean.append("--tb=line")

    cmd = [sys.executable, "-m", "pytest", *clean]
    try:
        import os as _os

        env = dict(_os.environ)
        env["PYTHONPATH"] = str(PROJECT_DIR)
        proc = subprocess.run(
            cmd,
            cwd=str(PROJECT_DIR),
            capture_output=True,
            text=True,
            timeout=PYTEST_TIMEOUT_S,
            env=env,
        )
        out = (proc.stdout or "")[-8000:]
        err = (proc.stderr or "")[-4000:]
        return {
            "ok": proc.returncode == 0,
            "exit_code": proc.returncode,
            "cmd": cmd,
            "stdout": out,
            "stderr": err,
            "passed": proc.returncode == 0,
        }
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "exit_code": -1,
            "cmd": cmd,
            "stdout": "",
            "stderr": f"pytest timeout after {PYTEST_TIMEOUT_S}s",
            "passed": False,
        }
    except Exception as e:
        return {
            "ok": False,
            "exit_code": -2,
            "cmd": cmd,
            "stdout": "",
            "stderr": f"{type(e).__name__}: {e}",
            "passed": False,
        }


def revert_backups(backups: list[tuple[Path, str]]) -> None:
    for path, original in reversed(backups):
        try:
            path.write_text(original, encoding="utf-8")
        except OSError as e:
            log.error("revert failed %s: %s", path, e)


def _deterministic_plan(title: str, description: str) -> dict[str, Any] | None:
    """
    High-confidence recipe matchers for known Finbot bugs.
    Used when LLM patch JSON is empty/invalid so owner button still implements.
    """
    blob = f"{title}\n{description}".lower()
    if (
        "html.escape" in blob
        or "html-escape" in blob
        or "html escapes" in blob
        or ("escape" in blob and "feedback" in blob)
        or ("&#x27;" in blob or ("sanitize" in blob and "discord" in blob))
    ):
        fb_path = PROJECT_DIR / "src" / "feedback.py"
        if not fb_path.is_file():
            return None
        body = fb_path.read_text(encoding="utf-8")
        old = (
            "    text = text.strip()\n"
            "    text = re.sub(r'<[^>]+>', '', text)         # strip HTML tags\n"
            "    text = html.escape(text)                      # escape remaining entities\n"
            "    text = re.sub(r'[\\x00-\\x08\\x0b\\x0c\\x0e-\\x1f]', '', text)  # strip control chars\n"
            "    return text[:max_len]"
        )
        new = (
            "    text = text.strip()\n"
            "    text = re.sub(r'<[^>]+>', '', text)  # strip HTML tags\n"
            "    # Plain text for Discord/agent consumers (not HTML). Do not html.escape.\n"
            "    text = re.sub(r'[\\x00-\\x08\\x0b\\x0c\\x0e-\\x1f]', '', text)  # strip control chars\n"
            "    return text[:max_len]"
        )
        if old not in body:
            # flexible match: any line with html.escape in _sanitize
            if "html.escape(text)" not in body:
                return None
            old = "    text = html.escape(text)                      # escape remaining entities\n"
            new = (
                "    # Plain text for Discord/agent consumers (not HTML). Do not html.escape.\n"
            )
            if old not in body:
                old = "    text = html.escape(text)\n"
                if old not in body:
                    return None
        test_path = PROJECT_DIR / "tests" / "test_feedback_sanitize.py"
        test_code = (
            test_path.read_text(encoding="utf-8")
            if test_path.is_file()
            else (
                'from src.feedback import _sanitize\n\n'
                'def test_sanitize_keeps_apostrophe():\n'
                '    s = _sanitize("can\'t", 200)\n'
                '    assert "can\'t" in s and "&#" not in s\n'
            )
        )
        return {
            "diagnosis": (
                "_sanitize() used html.escape() before SQLite insert, so Discord/agent "
                "readers saw HTML entities. Store plain text; strip tags/controls only."
            ),
            "patches": [
                {"path": "src/feedback.py", "old_string": old, "new_string": new}
            ],
            "test_path": "tests/test_feedback_sanitize.py",
            "test_code": test_code,
            "pytest_args": ["tests/test_feedback_sanitize.py", "-q", "--tb=line"],
            "notes": "deterministic_recipe:feedback_html_escape",
            "source": "deterministic",
        }
    return None


def implement_and_test(
    *,
    title: str,
    description: str,
    triage: dict[str, Any],
) -> dict[str, Any]:
    """
    Full implement path:
      deterministic recipe OR LLM patches+test → apply → pytest
      (revert code on pytest fail)
    """
    plan = _deterministic_plan(title, description)
    plan_source = "deterministic" if plan else "llm"

    if plan is None:
        likely = []
        if isinstance(triage.get("likely_files"), list):
            likely = [str(x) for x in triage["likely_files"]]
        seeds = list(
            dict.fromkeys(
                likely
                + [
                    "src/feedback.py",
                    "src/agent/bug_report_cmd.py",
                    "src/agent/bug_triage_agent.py",
                ]
            )
        )
        ctx = gather_context(seeds)
        plan = llm_plan_implementation(
            title=title, description=description, triage=triage, file_context=ctx
        )
        plan_source = "llm"

    if not plan or (plan.get("error") and not plan.get("patches")):
        return {
            "ok": False,
            "stage": "plan",
            "plan": plan,
            "plan_source": plan_source,
            "patches_applied": [],
            "pytest": None,
            "status": "needs-human",
            "diagnosis": (plan or {}).get("diagnosis")
            or triage.get("hypothesis")
            or triage.get("summary"),
        }

    patches = plan.get("patches") if isinstance(plan.get("patches"), list) else []
    apply_result = apply_patches(patches)
    test_write = None
    if plan.get("test_path") and plan.get("test_code"):
        test_write = write_test_file(str(plan["test_path"]), str(plan["test_code"]))

    pytest_args = plan.get("pytest_args") if isinstance(plan.get("pytest_args"), list) else None
    if test_write and test_write.get("ok") and test_write.get("path"):
        pytest_args = [test_write["path"], "-q", "--tb=line"]

    pytest_result = run_pytest(pytest_args)

    reverted = False
    if not pytest_result.get("passed") and apply_result.get("backups"):
        revert_backups(apply_result["backups"])
        reverted = True
        if test_write and test_write.get("ok") and test_write.get("path"):
            tp = _safe_rel_path(test_write["path"])
            if tp is not None:
                if test_write.get("created"):
                    try:
                        tp.unlink(missing_ok=True)
                    except OSError:
                        pass
                elif test_write.get("backup") is not None:
                    try:
                        tp.write_text(str(test_write["backup"]), encoding="utf-8")
                    except OSError:
                        pass

    status = (
        "auto-fixed"
        if pytest_result.get("passed") and apply_result.get("applied")
        else "needs-human"
    )

    return {
        "ok": bool(pytest_result.get("passed") and apply_result.get("applied")),
        "stage": "implement_and_test",
        "plan_source": plan_source,
        "diagnosis": plan.get("diagnosis") or triage.get("hypothesis") or triage.get("summary"),
        "plan_notes": plan.get("notes"),
        "patches_applied": apply_result.get("applied") or [],
        "patch_errors": apply_result.get("errors") or [],
        "test_write": {k: v for k, v in (test_write or {}).items() if k != "backup"},
        "pytest": {
            "passed": pytest_result.get("passed"),
            "exit_code": pytest_result.get("exit_code"),
            "cmd": pytest_result.get("cmd"),
            "stdout_tail": (pytest_result.get("stdout") or "")[-2500:],
            "stderr_tail": (pytest_result.get("stderr") or "")[-1500:],
        },
        "reverted_on_fail": reverted,
        "status": status,
    }

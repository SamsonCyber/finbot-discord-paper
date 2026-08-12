"""
Universal Crash Monitor — Drop into any Python app for auto error reporting.

When an unhandled exception occurs:
1. Captures full traceback + context (request info, system state)
2. Emails you immediately with formatted report
3. Logs to local crash history for pattern detection
4. Rate-limits to avoid inbox flooding (max 5 emails per 10 min)

Usage in FastAPI:
    from crash_monitor import install_crash_monitor
    install_crash_monitor(app, app_name="Raven")

Usage in any Python script:
    from crash_monitor import watch
    with watch("my_script"):
        main()

Or as a decorator:
    @crash_monitored("worker_task")
    async def do_work():
        ...
"""

import asyncio
import json
import platform
import sys
import time
import traceback
from collections.abc import Callable
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path

# ─── Config ───

CRASH_DIR = Path.home() / ".secrets" / "crash_logs"
CRASH_DIR.mkdir(parents=True, exist_ok=True)
RATE_LIMIT_FILE = CRASH_DIR / "rate_limit.json"
MAX_EMAILS_PER_WINDOW = 5
RATE_WINDOW_SECONDS = 600  # 10 minutes

# Try importing our email helper — check multiple locations
_email_helper = None
_email_search_paths = [
    Path(__file__).parent,                                          # Same directory
    Path.home() / "OneDrive" / "Desktop" / "Code" / "pentestsidekick" / ".claude",  # PSK
    Path(__file__).resolve().parents[1] / ".claude",                # Project .claude/
]
for _p in _email_search_paths:
    if (_p / "email_helper.py").exists():
        sys.path.insert(0, str(_p))
        try:
            from email_helper import send_report
            _email_helper = send_report
            break
        except ImportError:
            continue


# ─── Rate Limiter ───

def _check_rate_limit() -> bool:
    """Returns True if we can send another email."""
    now = time.time()
    try:
        if RATE_LIMIT_FILE.exists():
            data = json.loads(RATE_LIMIT_FILE.read_text())
            timestamps = [t for t in data.get("timestamps", []) if now - t < RATE_WINDOW_SECONDS]
        else:
            timestamps = []
    except Exception:
        timestamps = []

    if len(timestamps) >= MAX_EMAILS_PER_WINDOW:
        return False

    timestamps.append(now)
    try:
        RATE_LIMIT_FILE.write_text(json.dumps({"timestamps": timestamps}))
    except Exception:
        pass
    return True


# ─── Crash Report Builder ───

def _build_crash_report(
    exc: Exception,
    app_name: str,
    context: dict | None = None,
) -> tuple[str, str]:
    """Build a markdown crash report. Returns (title, body_md)."""
    tb = traceback.format_exception(type(exc), exc, exc.__traceback__)
    tb_str = "".join(tb)

    # Extract the last frame for a concise title
    exc_type = type(exc).__name__
    exc_msg = str(exc)[:100]
    title = f"[CRASH] {app_name}: {exc_type}: {exc_msg}"

    # System info
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    hostname = platform.node()
    py_version = platform.python_version()
    os_info = f"{platform.system()} {platform.release()}"

    body = f"""# Crash Report — {app_name}

**Time:** {now}
**Host:** {hostname}
**Python:** {py_version}
**OS:** {os_info}
**Exception:** `{exc_type}: {exc_msg}`

---

## Traceback

```python
{tb_str.strip()}
```

"""

    # Add context if provided
    if context:
        body += "## Request Context\n\n"
        for key, val in context.items():
            val_str = str(val)[:500]
            body += f"- **{key}:** `{val_str}`\n"
        body += "\n"

    # Try to read the source file where the crash happened
    if exc.__traceback__:
        frame = exc.__traceback__
        while frame.tb_next:
            frame = frame.tb_next
        filename = frame.tb_frame.f_code.co_filename
        lineno = frame.tb_lineno

        try:
            src_path = Path(filename)
            if src_path.exists() and src_path.stat().st_size < 500_000:
                lines = src_path.read_text(encoding="utf-8", errors="replace").splitlines()
                start = max(0, lineno - 8)
                end = min(len(lines), lineno + 5)
                snippet = "\n".join(
                    f"{'>>>' if i + 1 == lineno else '   '} {i + 1:4d} | {lines[i]}"
                    for i in range(start, end)
                )
                body += f"""## Source Context

`{filename}` line {lineno}:

```python
{snippet}
```

"""
        except Exception:
            pass

    # Add recent crash history
    history = _get_recent_crashes(app_name)
    if history:
        body += "## Recent Crash History (last 24h)\n\n"
        for crash in history[-5:]:
            body += f"- `{crash['time']}` — {crash['type']}: {crash['msg'][:80]}\n"
        body += f"\n**Total crashes (24h):** {len(history)}\n"

    return title, body


# ─── Crash History ───

def _log_crash(app_name: str, exc: Exception):
    """Log crash to local history for pattern detection."""
    history_file = CRASH_DIR / f"{app_name}_history.jsonl"
    entry = {
        "time": datetime.now(timezone.utc).isoformat(),
        "type": type(exc).__name__,
        "msg": str(exc)[:200],
        "file": "",
        "line": 0,
    }
    if exc.__traceback__:
        frame = exc.__traceback__
        while frame.tb_next:
            frame = frame.tb_next
        entry["file"] = frame.tb_frame.f_code.co_filename
        entry["line"] = frame.tb_lineno

    try:
        with open(history_file, "a") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception:
        pass


def _get_recent_crashes(app_name: str, hours: int = 24) -> list:
    """Get crashes from the last N hours."""
    history_file = CRASH_DIR / f"{app_name}_history.jsonl"
    if not history_file.exists():
        return []

    cutoff = time.time() - hours * 3600
    crashes = []
    try:
        for line in history_file.read_text().splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            entry_time = datetime.fromisoformat(entry["time"]).timestamp()
            if entry_time > cutoff:
                crashes.append(entry)
    except Exception:
        pass
    return crashes


# ─── Email Sender ───

async def _send_crash_email(title: str, body_md: str):
    """Send crash report via email."""
    if not _email_helper:
        print(f"[CrashMonitor] No email helper available. Crash: {title}", file=sys.stderr)
        return

    if not _check_rate_limit():
        print(f"[CrashMonitor] Rate limited. Crash: {title}", file=sys.stderr)
        return

    try:
        await _email_helper(title, body_md)
        print(f"[CrashMonitor] Crash report emailed: {title}", file=sys.stderr)
    except Exception as e:
        print(f"[CrashMonitor] Failed to email crash report: {e}", file=sys.stderr)


def _send_crash_email_sync(title: str, body_md: str):
    """Sync wrapper for sending crash email."""
    try:
        from src.agent.task_refs import spawn_bg

        spawn_bg(_send_crash_email(title, body_md))
    except RuntimeError:
        asyncio.run(_send_crash_email(title, body_md))


# ─── Auto-Fix Agent ───

AUTO_FIX_ENABLED = True
_fix_lock_file = CRASH_DIR / "fix_in_progress.lock"

def _extract_crash_file_and_line(exc: Exception) -> tuple[str, int]:
    """Extract the file path and line number from the deepest traceback frame."""
    if not exc.__traceback__:
        return "", 0
    frame = exc.__traceback__
    while frame.tb_next:
        frame = frame.tb_next
    return frame.tb_frame.f_code.co_filename, frame.tb_lineno


def _get_source_context(filepath: str, lineno: int, context: int = 30) -> str:
    """Read source code around the crash site."""
    try:
        p = Path(filepath)
        if not p.exists() or p.stat().st_size > 500_000:
            return ""
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        start = max(0, lineno - context)
        end = min(len(lines), lineno + context)
        return "\n".join(f"{i+1:4d} | {lines[i]}" for i in range(start, end))
    except Exception:
        return ""


async def _spawn_auto_fix(exc: Exception, app_name: str, project_dir: str = ""):
    """Spawn a Claude Code agent to auto-fix the crash.

    The agent:
    1. Reads the crashed file
    2. Understands the bug from the traceback
    3. Writes a minimal fix
    4. Commits to a fix branch
    5. Emails you the diff
    """
    if not AUTO_FIX_ENABLED:
        return

    # Prevent concurrent fix attempts
    if _fix_lock_file.exists():
        try:
            lock_age = time.time() - _fix_lock_file.stat().st_mtime
            if lock_age < 300:  # 5 min lock
                print("[CrashMonitor] Fix already in progress, skipping", file=sys.stderr)
                return
        except Exception:
            pass

    filepath, lineno = _extract_crash_file_and_line(exc)
    if not filepath or not Path(filepath).exists():
        print("[CrashMonitor] Cannot auto-fix: source file not found", file=sys.stderr)
        return

    # Determine project root from the crashed file
    if not project_dir:
        # Walk up to find a git repo
        p = Path(filepath).resolve()
        for parent in [p] + list(p.parents):
            if (parent / ".git").exists():
                project_dir = str(parent)
                break
        if not project_dir:
            print("[CrashMonitor] Cannot auto-fix: no git repo found", file=sys.stderr)
            return

    tb_str = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    source = _get_source_context(filepath, lineno)
    exc_type = type(exc).__name__
    exc_msg = str(exc)[:200]
    ts = int(time.time())
    branch_name = f"fix/crash-{ts}"

    prompt = f"""A crash occurred in {app_name}. Fix the bug with a minimal code change.

## Exception
{exc_type}: {exc_msg}

## Full Traceback
```
{tb_str.strip()}
```

## Source Code ({filepath} around line {lineno})
```python
{source}
```

## Instructions
1. Read the file `{filepath}` to understand the full context
2. Identify the root cause from the traceback
3. Write a MINIMAL fix — do not refactor or add features
4. Create a new git branch called `{branch_name}`
5. Commit the fix with a clear message like "fix: handle KeyError in price lookup"
6. Do NOT push to remote
7. When done, output a summary of what you fixed and why

IMPORTANT: Only fix the bug. Do not change anything else. Do not add error handling for unrelated code."""

    # Write prompt to temp file
    prompt_file = CRASH_DIR / f"fix_prompt_{ts}.md"
    try:
        prompt_file.write_text(prompt, encoding="utf-8")
        _fix_lock_file.write_text(str(ts))
    except Exception as e:
        print(f"[CrashMonitor] Failed to write fix prompt: {e}", file=sys.stderr)
        return

    # Spawn Claude Code in the background
    # Find claude CLI — check common locations
    import shutil
    claude_bin = shutil.which("claude")
    if not claude_bin:
        # Check known Windows npm global path
        npm_claude = Path.home() / "AppData" / "Roaming" / "npm" / "claude.cmd"
        if npm_claude.exists():
            claude_bin = str(npm_claude)
        else:
            npm_claude2 = Path.home() / "AppData" / "Roaming" / "npm" / "claude"
            if npm_claude2.exists():
                claude_bin = str(npm_claude2)

    if not claude_bin:
        print("[CrashMonitor] 'claude' CLI not found — auto-fix requires Claude Code installed", file=sys.stderr)
        return

    cmd = [
        claude_bin,
        "--print",
        "--dangerously-skip-permissions",
        prompt,
    ]

    try:
        print(f"[CrashMonitor] Spawning auto-fix agent for {exc_type} in {filepath}:{lineno}", file=sys.stderr)
        result = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=project_dir,
        )

        # Wait for completion with timeout (5 minutes max)
        try:
            stdout, stderr = await asyncio.wait_for(result.communicate(), timeout=300)
            output = stdout.decode("utf-8", errors="replace") if stdout else ""
            err_output = stderr.decode("utf-8", errors="replace") if stderr else ""

            if result.returncode == 0 and output:
                # Get the git diff
                diff_proc = await asyncio.create_subprocess_exec(
                    "git", "diff", "HEAD~1", "--stat",
                    stdout=asyncio.subprocess.PIPE,
                    cwd=project_dir,
                )
                diff_out, _ = await diff_proc.communicate()
                diff_text = diff_out.decode("utf-8", errors="replace") if diff_out else "No diff available"

                # Email the fix report
                fix_title = f"[AUTO-FIX] {app_name}: {exc_type} fixed on {branch_name}"
                fix_body = f"""# Auto-Fix Report — {app_name}

**Bug:** `{exc_type}: {exc_msg}`
**File:** `{filepath}` line {lineno}
**Branch:** `{branch_name}`
**Status:** Fix committed

---

## Agent Output

{output[:3000]}

## Git Diff

```
{diff_text}
```

## How to Merge

```bash
cd {project_dir}
git checkout main
git merge {branch_name}
```

Or reject:
```bash
git branch -D {branch_name}
```
"""
                if _email_helper:
                    await _email_helper(fix_title, fix_body)
                    print(f"[CrashMonitor] Auto-fix complete, emailed: {fix_title}", file=sys.stderr)
                else:
                    print(f"[CrashMonitor] Auto-fix complete but no email helper. Branch: {branch_name}", file=sys.stderr)
            else:
                print(f"[CrashMonitor] Auto-fix agent failed (rc={result.returncode}): {err_output[:500]}", file=sys.stderr)

        except asyncio.TimeoutError:
            print("[CrashMonitor] Auto-fix agent timed out after 5 minutes", file=sys.stderr)
            result.kill()

    except FileNotFoundError:
        print("[CrashMonitor] 'claude' CLI not found — auto-fix requires Claude Code installed", file=sys.stderr)
    except Exception as e:
        print(f"[CrashMonitor] Auto-fix spawn failed: {e}", file=sys.stderr)
    finally:
        try:
            _fix_lock_file.unlink(missing_ok=True)
            prompt_file.unlink(missing_ok=True)
        except Exception:
            pass


# ─── FastAPI Integration ───

def install_crash_monitor(app, app_name: str = "App"):
    """Install crash monitoring on a FastAPI app.

    Catches unhandled exceptions in routes and middleware,
    emails you a crash report, and returns a 500 to the client.
    """
    from starlette.middleware.base import BaseHTTPMiddleware
    from starlette.responses import JSONResponse

    class CrashMiddleware(BaseHTTPMiddleware):
        async def dispatch(self, request, call_next):
            try:
                response = await call_next(request)
                return response
            except Exception as exc:
                # Build context from request
                context = {
                    "method": request.method,
                    "url": str(request.url),
                    "path": request.url.path,
                    "client": request.client.host if request.client else "unknown",
                    "headers": dict(request.headers),
                }

                # Remove sensitive headers
                for key in ["authorization", "cookie", "x-api-key"]:
                    context["headers"].pop(key, None)

                # Log, email, and auto-fix
                _log_crash(app_name, exc)
                title, body = _build_crash_report(exc, app_name, context)
                await _send_crash_email(title, body)

                # Spawn auto-fix agent in background (don't block the response)
                from src.agent.task_refs import spawn_bg

                spawn_bg(_spawn_auto_fix(exc, app_name))

                return JSONResponse(
                    {"error": "Internal server error", "crash_id": int(time.time())},
                    status_code=500,
                )

    app.add_middleware(CrashMiddleware)
    print(f"[CrashMonitor] Installed on {app_name}", file=sys.stderr)


# ─── Context Manager ───

@contextmanager
def watch(app_name: str = "Script", context: dict | None = None):
    """Context manager for crash monitoring any code block.

    Usage:
        with watch("my_script"):
            main()
    """
    try:
        yield
    except KeyboardInterrupt:
        raise  # Don't report Ctrl+C
    except SystemExit:
        raise  # Don't report sys.exit()
    except Exception as exc:
        _log_crash(app_name, exc)
        title, body = _build_crash_report(exc, app_name, context)
        _send_crash_email_sync(title, body)
        raise  # Re-raise so the app still crashes visibly


# ─── Decorator ───

def crash_monitored(app_name: str = "Task", context_fn: Callable | None = None):
    """Decorator for crash monitoring async/sync functions.

    Usage:
        @crash_monitored("worker")
        async def do_work(ticker):
            ...

        @crash_monitored("processor", context_fn=lambda t: {"ticker": t})
        def process(ticker):
            ...
    """
    def decorator(fn):
        if asyncio.iscoroutinefunction(fn):
            @wraps(fn)
            async def wrapper(*args, **kwargs):
                try:
                    return await fn(*args, **kwargs)
                except Exception as exc:
                    ctx = context_fn(*args, **kwargs) if context_fn else None
                    _log_crash(app_name, exc)
                    title, body = _build_crash_report(exc, app_name, ctx)
                    await _send_crash_email(title, body)
                    raise
            return wrapper
        else:
            @wraps(fn)
            def wrapper(*args, **kwargs):
                try:
                    return fn(*args, **kwargs)
                except Exception as exc:
                    ctx = context_fn(*args, **kwargs) if context_fn else None
                    _log_crash(app_name, exc)
                    title, body = _build_crash_report(exc, app_name, ctx)
                    _send_crash_email_sync(title, body)
                    raise
            return wrapper
    return decorator


# ─── Global Exception Handler ───

def install_global_handler(app_name: str = "App"):
    """Install a global exception handler for the entire Python process.

    Catches any unhandled exception and emails a crash report.
    Use this for scripts, workers, bots — anything that isn't FastAPI.
    """
    original_hook = sys.excepthook

    def crash_hook(exc_type, exc_value, exc_tb):
        if issubclass(exc_type, (KeyboardInterrupt, SystemExit)):
            original_hook(exc_type, exc_value, exc_tb)
            return

        exc_value.__traceback__ = exc_tb
        _log_crash(app_name, exc_value)
        title, body = _build_crash_report(exc_value, app_name)
        _send_crash_email_sync(title, body)

        # Still show the traceback in terminal
        original_hook(exc_type, exc_value, exc_tb)

    sys.excepthook = crash_hook
    print(f"[CrashMonitor] Global handler installed for {app_name}", file=sys.stderr)


if __name__ == "__main__":
    # Test the crash monitor
    print("Testing crash monitor...")

    @crash_monitored("TestApp")
    def test_crash():
        _ = 1 / 0  # noqa: intentional ZeroDivisionError

    try:
        test_crash()
    except ZeroDivisionError:
        print("Crash caught, report sent (if email configured)")

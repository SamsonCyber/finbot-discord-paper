"""
Bugfix Agent — Auto-investigates bug reports using Claude Code.

When a user submits a bug report, this spawns a Claude Code subprocess that:
1. Reads the bug description
2. Searches the codebase for the likely cause
3. Attempts to write a failing test
4. If reproducible: attempts fix, runs tests
5. Emails a structured report (fixed / needs-human / unfixable)
6. Updates feedback status in the DB
"""

import asyncio
import json
import logging
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional

log = logging.getLogger("bugfix-agent")

PROJECT_DIR = Path(__file__).parent.parent  # equity-research-agent root
TIMEOUT = 300  # 5 minutes max
REPORT_DIR = Path(tempfile.gettempdir())


async def spawn_bugfix_agent(feedback_id: int, title: str, description: str, username: str) -> dict:
    """Spawn a Claude Code worker to investigate a bug report.

    This runs asynchronously — fire and forget from the API endpoint.
    Updates the feedback DB and sends email when done.
    """
    # Build the agent prompt
    prompt = f"""You are a bug-fixing agent for the Raven (MiroFish) trading platform.

BUG REPORT #{feedback_id}:
  Title: {title}
  Description: {description}
  Submitted by: {username}

YOUR PROTOCOL:
1. Read CLAUDE.md for project context
2. Search the codebase for code related to this bug description
   - Use grep/read to find relevant files
   - Check server.py, src/ directory, frontend/src/ for the area mentioned
3. Form a hypothesis about the root cause
4. Try to write a failing test that reproduces the bug (if applicable)
5. If you can reproduce it: fix the code, run tests, verify the fix
6. If you cannot reproduce it: document what you investigated and your best guess

IMPORTANT:
- Do NOT deploy anything or push to git
- Do NOT modify auth, security, or database schema files
- Focus on the specific bug described, don't refactor unrelated code
- Be thorough but stay within the 5-minute window

When done, write your findings to {REPORT_DIR}/bugfix_report_{feedback_id}.json with this EXACT format:
{{
  "feedback_id": {feedback_id},
  "status": "auto-fixed" or "needs-human" or "unfixable",
  "diagnosis": "what you found (2-3 sentences)",
  "root_cause": "the specific cause if identified",
  "files_investigated": ["list", "of", "files", "you", "read"],
  "files_changed": ["list", "of", "files", "you", "modified"],
  "test_added": "path to test file if you wrote one, or null",
  "test_result": "pass" or "fail" or "not-applicable",
  "recommendation": "what the developer should do next"
}}
"""

    report_path = REPORT_DIR / f"bugfix_report_{feedback_id}.json"

    # Update status to investigating
    try:
        from src.feedback import get_feedback_db
        db = get_feedback_db()
        db.update_status(feedback_id, "investigating")
    except Exception as e:
        log.error("Failed to update status: %s", e)

    # Spawn Claude Code as subprocess
    result = await _run_claude_code(prompt, report_path, feedback_id)

    # Read the report
    report = _read_report(report_path, feedback_id)

    # Update DB with results
    try:
        from src.feedback import get_feedback_db
        db = get_feedback_db()
        agent_status = report.get("status", "needs-human")
        diagnosis = report.get("diagnosis", "Agent completed but no report generated")
        db.set_agent_report(feedback_id, json.dumps(report, indent=2), agent_status)
    except Exception as e:
        log.error("Failed to update DB with agent report: %s", e)

    # Send email
    await _email_report(feedback_id, title, username, report)

    # Notify Discord
    await _notify_discord(feedback_id, title, report)

    return report


async def _run_claude_code(prompt: str, report_path: Path, feedback_id: int) -> bool:
    """Run Claude Code CLI with the investigation prompt. Returns True if completed."""
    # Write prompt to temp file (avoids shell escaping issues)
    prompt_file = REPORT_DIR / f"bugfix_prompt_{feedback_id}.txt"
    prompt_file.write_text(prompt, encoding="utf-8")

    cmd = [
        "claude",
        "--print",  # non-interactive, print output
        "--max-turns", "20",  # limit agent loops
        str(prompt_file),
    ]

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(PROJECT_DIR),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=TIMEOUT)
            log.info("Bugfix agent #%d exited with code %d", feedback_id, proc.returncode)

            # Save raw output for debugging
            output_file = REPORT_DIR / f"bugfix_output_{feedback_id}.txt"
            output_file.write_text(
                f"=== STDOUT ===\n{stdout.decode(errors='replace')}\n\n=== STDERR ===\n{stderr.decode(errors='replace')}",
                encoding="utf-8",
            )
            return proc.returncode == 0

        except asyncio.TimeoutError:
            log.warning("Bugfix agent #%d timed out after %ds, killing", feedback_id, TIMEOUT)
            proc.kill()
            await proc.wait()
            return False

    except FileNotFoundError:
        log.error("Claude CLI not found. Install with: npm install -g @anthropic-ai/claude-code")
        return False
    except Exception as e:
        log.error("Failed to spawn bugfix agent: %s", e)
        return False
    finally:
        # Cleanup prompt file
        try:
            prompt_file.unlink(missing_ok=True)
        except Exception:
            pass


def _read_report(report_path: Path, feedback_id: int) -> dict:
    """Read the JSON report the agent wrote. Returns fallback if missing/invalid."""
    fallback = {
        "feedback_id": feedback_id,
        "status": "needs-human",
        "diagnosis": "Agent ran but did not produce a structured report. Check raw output.",
        "root_cause": None,
        "files_investigated": [],
        "files_changed": [],
        "test_added": None,
        "test_result": "not-applicable",
        "recommendation": "Manual investigation needed. Check /tmp/bugfix_output_{}.txt for raw agent output.".format(feedback_id),
    }

    if not report_path.exists():
        return fallback

    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
        # Validate required fields
        if "status" not in data or "diagnosis" not in data:
            return fallback
        return data
    except (json.JSONDecodeError, Exception):
        return fallback


async def _email_report(feedback_id: int, title: str, username: str, report: dict):
    """Email the bugfix report to the developer."""
    try:
        # Import PSK's email helper
        import sys
        psk_dir = Path(__file__).parent.parent.parent / "pentestsidekick"
        claude_dir = str(psk_dir / ".claude")
        if claude_dir not in sys.path:
            sys.path.insert(0, claude_dir)

        from email_helper import send_report

        status_emoji = {
            "auto-fixed": "\u2705",
            "needs-human": "\u26a0\ufe0f",
            "unfixable": "\u274c",
        }.get(report.get("status", ""), "\u2753")

        subject = f"{status_emoji} Bug #{feedback_id}: {title}"

        body = f"""# Bugfix Agent Report — #{feedback_id}

## Status: {report.get('status', 'unknown').upper()}

**Bug:** {title}
**Reported by:** {username}

## Diagnosis
{report.get('diagnosis', 'No diagnosis available')}

## Root Cause
{report.get('root_cause', 'Not identified')}

## Files Investigated
{chr(10).join(f'- `{f}`' for f in report.get('files_investigated', [])) or '- None'}

## Files Changed
{chr(10).join(f'- `{f}`' for f in report.get('files_changed', [])) or '- None (no fix attempted)'}

## Test
- **Added:** {report.get('test_added', 'None')}
- **Result:** {report.get('test_result', 'N/A')}

## Recommendation
{report.get('recommendation', 'Review manually')}

---
*Auto-generated by Raven Bugfix Agent*
"""

        await send_report(subject, body)
        log.info("Bugfix email sent for #%d", feedback_id)

    except ImportError:
        log.warning("email_helper not available — skipping email for #%d", feedback_id)
    except Exception as e:
        log.error("Failed to email bugfix report #%d: %s", feedback_id, e)


async def _notify_discord(feedback_id: int, title: str, report: dict):
    """Post the bugfix result to Discord #user-feedback."""
    try:
        from src.discord.feeds import deliver_bugfix_result
        await deliver_bugfix_result({
            "feedback_id": feedback_id,
            "title": title,
            "status": report.get("status", "needs-human"),
            "diagnosis": report.get("diagnosis", ""),
            "recommendation": report.get("recommendation", ""),
            "files_changed": report.get("files_changed", []),
        })
    except ImportError:
        log.warning("Discord feeds not available — skipping notification for #%d", feedback_id)
    except Exception as e:
        log.error("Failed to notify Discord for #%d: %s", feedback_id, e)

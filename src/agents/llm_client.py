"""
LLM Client — Supports Anthropic (Claude) and OpenAI-compatible APIs.

Used by:
- All 12 agents (LLM reasoning layer)
- ScenarioEngine (natural language -> scenario parameters)
- ReportGenerator (post-simulation narrative reports)

Provider auto-detection:
- If ANTHROPIC_API_KEY is set -> uses Claude via anthropic SDK
- If LLM_API_KEY is set -> uses OpenAI-compatible endpoint via httpx
- If neither -> agents fall back to heuristics (no API needed)

Concurrency:
- Global asyncio.Semaphore limits concurrent Ollama requests (default: 2)
- threading.Lock protects rate-limit state from race conditions
- Persistent httpx.Client for connection pooling (reuses TCP connections)
- Non-blocking async variant for parallel analyst calls
"""

import asyncio
import os
import json
import logging
import threading
import time
import httpx
from typing import Optional, Dict, Any

log = logging.getLogger(__name__)

# ── User context for cost attribution ──────────────────────────────
# Set via set_llm_user() before triggering LLM calls from request handlers.
# The cost tracker reads this to attribute costs to the right user.
import contextvars
_current_user: contextvars.ContextVar[tuple] = contextvars.ContextVar(
    '_current_user', default=(0, "system")
)

def set_llm_user(user_id: int, username: str):
    """Set the current user for LLM cost attribution (async-safe)."""
    _current_user.set((user_id, username))

def get_llm_user() -> tuple:
    """Get current (user_id, username) for cost attribution."""
    return _current_user.get()


# ── Cost tracking (per-model pricing in $/1K tokens) ────────────────
# Prices as of March 2026. Update when models change.
_COST_PER_1K = {
    # Anthropic
    "claude-sonnet-4-6": {"input": 0.003, "output": 0.015},
    "claude-haiku-4-5": {"input": 0.0008, "output": 0.004},
    # Local (free)
    "qwen3.5:9b": {"input": 0.0, "output": 0.0},
    "qwen2.5:7b": {"input": 0.0, "output": 0.0},
    "qwen2.5:1.5b": {"input": 0.0, "output": 0.0},
}
_DEFAULT_COST = {"input": 0.001, "output": 0.005}  # fallback for unknown models


class CostTracker:
    """Thread-safe accumulator for LLM inference costs."""

    def __init__(self):
        self._lock = threading.Lock()
        self.total_cost = 0.0
        self.total_calls = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.by_model: Dict[str, dict] = {}  # model -> {cost, calls, input_tok, output_tok}
        self.by_session: Dict[str, float] = {}  # session_id -> cost

    def record(self, model: str, input_tokens: int, output_tokens: int,
               session_id: str = "default", endpoint: str = ""):
        pricing = _COST_PER_1K.get(model, _DEFAULT_COST)
        cost = (input_tokens * pricing["input"] + output_tokens * pricing["output"]) / 1000
        with self._lock:
            self.total_cost += cost
            self.total_calls += 1
            self.total_input_tokens += input_tokens
            self.total_output_tokens += output_tokens
            if model not in self.by_model:
                self.by_model[model] = {"cost": 0, "calls": 0, "input_tok": 0, "output_tok": 0}
            self.by_model[model]["cost"] += cost
            self.by_model[model]["calls"] += 1
            self.by_model[model]["input_tok"] += input_tokens
            self.by_model[model]["output_tok"] += output_tokens
            self.by_session[session_id] = self.by_session.get(session_id, 0) + cost
        # Persist to usage tracker (per-user attribution)
        try:
            from src.usage_tracker import get_usage_tracker
            uid, uname = get_llm_user()
            get_usage_tracker().record_llm_call(
                uid, uname, model, input_tokens, output_tokens, cost, endpoint
            )
        except Exception:
            pass  # usage tracking is non-critical
        return cost

    def summary(self) -> dict:
        with self._lock:
            return {
                "total_cost": round(self.total_cost, 4),
                "total_calls": self.total_calls,
                "total_input_tokens": self.total_input_tokens,
                "total_output_tokens": self.total_output_tokens,
                "by_model": {k: {**v, "cost": round(v["cost"], 4)} for k, v in self.by_model.items()},
            }


# Global cost tracker instance
cost_tracker = CostTracker()


# ── Circuit Breaker ─────────────────────────────────────────────────
class CircuitBreaker:
    """Prevents hammering dead services. Opens after N failures, auto-resets after cooldown."""

    def __init__(self, failure_threshold: int = 3, cooldown_seconds: float = 60.0):
        self._lock = threading.Lock()
        self._failures = 0
        self._threshold = failure_threshold
        self._cooldown = cooldown_seconds
        self._opened_at: Optional[float] = None

    @property
    def is_open(self) -> bool:
        with self._lock:
            if self._opened_at is None:
                return False
            if time.time() - self._opened_at > self._cooldown:
                # Auto-reset: try again after cooldown
                self._opened_at = None
                self._failures = 0
                log.info("Circuit breaker reset (cooldown elapsed)")
                return False
            return True

    def record_success(self):
        with self._lock:
            self._failures = 0
            self._opened_at = None

    def record_failure(self):
        with self._lock:
            self._failures += 1
            if self._failures >= self._threshold and self._opened_at is None:
                self._opened_at = time.time()
                log.warning("Circuit breaker OPEN after %d failures (cooldown %ds)",
                           self._failures, self._cooldown)


# Per-provider circuit breakers
_breaker_ollama = CircuitBreaker(failure_threshold=3, cooldown_seconds=30.0)
_breaker_anthropic = CircuitBreaker(failure_threshold=3, cooldown_seconds=60.0)


# ── Global concurrency controls ─────────────────────────────────────
# These are shared across ALL LLM clients (sync and async).
# Ollama typically handles 1 concurrent inference; we allow 2 to pipeline.

_MAX_CONCURRENT_LLM = int(os.environ.get("LLM_MAX_CONCURRENT", "2"))
_llm_semaphore: Optional[asyncio.Semaphore] = None
_llm_thread_semaphore = threading.Semaphore(_MAX_CONCURRENT_LLM)


def _get_async_semaphore() -> asyncio.Semaphore:
    """Get or create the async semaphore (must be called from event loop)."""
    global _llm_semaphore
    if _llm_semaphore is None:
        _llm_semaphore = asyncio.Semaphore(_MAX_CONCURRENT_LLM)
    return _llm_semaphore


class LLMClient:
    """
    Unified LLM client. Auto-detects provider:
    - Anthropic SDK (claude-sonnet-4-6, claude-haiku-4-5, etc.)
    - OpenAI-compatible REST API (GPT, Ollama, etc.)

    Thread-safe, rate-limited, connection-pooled, and fault-tolerant.
    """

    def __init__(
        self,
        api_key: str = None,
        base_url: str = None,
        model: str = None,
        timeout: float = 30.0,
        min_interval: float = 0.5,
    ):
        # Check for Anthropic first (preferred)
        self._anthropic_key = api_key if api_key and api_key.startswith("sk-ant-") else os.environ.get("ANTHROPIC_API_KEY", "")
        self._openai_key = api_key if api_key and not api_key.startswith("sk-ant-") else os.environ.get("LLM_API_KEY", "")

        self._provider = None  # "anthropic" or "openai"
        self._anthropic_client = None

        if self._anthropic_key:
            try:
                import anthropic
                self._anthropic_client = anthropic.Anthropic(api_key=self._anthropic_key)
                self._provider = "anthropic"
                self.model = model or os.environ.get("LLM_MODEL", "claude-sonnet-4-6")
            except ImportError:
                # anthropic package not installed, fall through to OpenAI
                self._openai_key = self._anthropic_key  # try as generic key
                self._anthropic_key = ""

        if not self._provider and self._openai_key:
            self._provider = "openai"
            self.model = model or os.environ.get("LLM_MODEL", "gpt-4o-mini")

        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.timeout = timeout
        self.min_interval = min_interval
        self._last_call_time = 0.0
        self._rate_lock = threading.Lock()
        self._available = self._provider is not None

        # Persistent HTTP client for connection pooling (OpenAI-compat only)
        self._http_client: Optional[httpx.Client] = None
        if self._provider == "openai":
            self._http_client = httpx.Client(
                timeout=self.timeout,
                limits=httpx.Limits(
                    max_connections=_MAX_CONCURRENT_LLM + 1,
                    max_keepalive_connections=_MAX_CONCURRENT_LLM,
                ),
                headers={
                    "Authorization": f"Bearer {self._openai_key}",
                    "Content-Type": "application/json",
                },
            )

    def __del__(self):
        client = getattr(self, '_http_client', None)
        if client:
            try:
                client.close()
            except Exception:
                pass

    @property
    def available(self) -> bool:
        return self._available

    @property
    def provider(self) -> Optional[str]:
        return self._provider

    def _rate_limit(self):
        """Enforce minimum interval between calls (thread-safe)."""
        with self._rate_lock:
            now = time.time()
            elapsed = now - self._last_call_time
            if elapsed < self.min_interval:
                time.sleep(self.min_interval - elapsed)
            self._last_call_time = time.time()

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.3,
        max_tokens: int = 1024,
    ) -> Optional[str]:
        """
        Send a chat completion request. Returns the response text,
        or None if the call fails or no API key is configured.

        Thread-safe: uses threading.Semaphore to limit concurrent calls.
        """
        if not self._available:
            return None

        self._rate_limit()

        # Acquire global semaphore to limit concurrent Ollama requests
        _llm_thread_semaphore.acquire()
        try:
            if self._provider == "anthropic":
                return self._chat_anthropic(system_prompt, user_prompt, temperature, max_tokens)
            else:
                return self._chat_openai(system_prompt, user_prompt, temperature, max_tokens)
        finally:
            _llm_thread_semaphore.release()

    def _chat_anthropic(self, system_prompt: str, user_prompt: str,
                        temperature: float, max_tokens: int) -> Optional[str]:
        """Call Claude via the Anthropic SDK. Tracks cost, respects circuit breaker."""
        if _breaker_anthropic.is_open:
            log.debug("Anthropic circuit breaker open, skipping call")
            return None
        try:
            response = self._anthropic_client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
                temperature=temperature,
            )
            # Track cost
            usage = getattr(response, 'usage', None)
            if usage:
                cost_tracker.record(self.model, usage.input_tokens, usage.output_tokens)
            _breaker_anthropic.record_success()
            for block in response.content:
                if block.type == "text":
                    return block.text
            return None
        except Exception as e:
            _breaker_anthropic.record_failure()
            log.warning("Anthropic call failed: %s", e)
            return None

    def _chat_openai(self, system_prompt: str, user_prompt: str,
                     temperature: float, max_tokens: int) -> Optional[str]:
        """Call any OpenAI-compatible API. Tracks cost, respects circuit breaker."""
        if _breaker_ollama.is_open:
            log.debug("Ollama circuit breaker open, skipping call")
            return None
        try:
            client = self._http_client or httpx
            response = client.post(
                f"{self.base_url}/chat/completions",
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
                **({"timeout": self.timeout} if not self._http_client else {}),
                **({"headers": {
                    "Authorization": f"Bearer {self._openai_key}",
                    "Content-Type": "application/json",
                }} if not self._http_client else {}),
            )
            response.raise_for_status()
            data = response.json()
            # Track cost (Ollama returns usage in response)
            usage = data.get("usage", {})
            cost_tracker.record(
                self.model,
                usage.get("prompt_tokens", 0),
                usage.get("completion_tokens", 0),
            )
            _breaker_ollama.record_success()
            return data["choices"][0]["message"]["content"]
        except Exception as e:
            _breaker_ollama.record_failure()
            log.warning("OpenAI-compat call failed: %s", e)
            return None

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        default: Dict = None,
    ) -> Dict[str, Any]:
        """
        Send a chat request expecting JSON output. Parses the response
        and returns a dict. Falls back to `default` on any failure.
        """
        if default is None:
            default = {}

        text = self.chat(system_prompt, user_prompt, temperature, max_tokens)
        if not text:
            return default

        # Try to extract JSON from the response (handles ```json blocks)
        text = text.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            lines = [l for l in lines if not l.strip().startswith("```")]
            text = "\n".join(lines)

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Try to find JSON object in the text
            start = text.find("{")
            end = text.rfind("}") + 1
            if start >= 0 and end > start:
                try:
                    return json.loads(text[start:end])
                except json.JSONDecodeError:
                    pass
            return default


# ── Async LLM Client (shared, connection-pooled) ────────────────────

class AsyncLLMClient:
    """
    Async LLM client with connection pooling and global semaphore.

    Used by AnalysisOrchestrator, ChartAgent, and any async code path.
    Reuses a persistent httpx.AsyncClient instead of creating one per call.
    Respects the global LLM concurrency semaphore.
    """

    def __init__(
        self,
        api_key: str = "",
        base_url: str = "http://localhost:11434/v1",
        model: str = "qwen3.5:9b",
        timeout: float = 60.0,
    ):
        self.api_key = api_key or os.environ.get("LLM_API_KEY", "ollama")
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1")).rstrip("/")
        self.model = model or os.environ.get("LLM_MODEL", "qwen3.5:9b")
        self.timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create the persistent async HTTP client."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=self.timeout,
                limits=httpx.Limits(
                    max_connections=_MAX_CONCURRENT_LLM + 1,
                    max_keepalive_connections=_MAX_CONCURRENT_LLM,
                ),
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
            )
        return self._client

    async def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.4,
        max_tokens: int = 512,
    ) -> str:
        """Send async chat completion with global concurrency control, cost tracking, and circuit breaker."""
        if _breaker_ollama.is_open:
            return "[ERROR: circuit breaker open]"
        sem = _get_async_semaphore()
        async with sem:
            client = await self._get_client()
            try:
                resp = await client.post(
                    f"{self.base_url}/chat/completions",
                    json={
                        "model": self.model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                # Track cost
                usage = data.get("usage", {})
                cost_tracker.record(
                    self.model,
                    usage.get("prompt_tokens", 0),
                    usage.get("completion_tokens", 0),
                )
                _breaker_ollama.record_success()
                return data["choices"][0]["message"]["content"]
            except Exception as e:
                _breaker_ollama.record_failure()
                return f"[ERROR: {e}]"

    async def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        default: Dict = None,
    ) -> Dict[str, Any]:
        """
        Send async chat request expecting JSON output. Parses the response
        and returns a dict. Falls back to `default` on any failure.
        """
        if default is None:
            default = {}

        text = await self.chat(system_prompt, user_prompt, temperature, max_tokens)
        if not text or text.startswith("[ERROR:"):
            return default

        # Strip <think>...</think> tags (Qwen 3.x thinking mode)
        import re
        text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
        text = text.strip()

        # Strip markdown code fences if present
        if text.startswith("```"):
            lines = text.split("\n")
            lines = [l for l in lines if not l.strip().startswith("```")]
            text = "\n".join(lines)

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Try to find JSON object in the text
            start = text.find("{")
            end = text.rfind("}") + 1
            if start >= 0 and end > start:
                try:
                    return json.loads(text[start:end])
                except json.JSONDecodeError:
                    pass
            return default

    async def close(self):
        """Close the persistent HTTP client."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()


# ── Singleton instances ──────────────────────────────────────────────

_global_client: Optional[LLMClient] = None
_global_async_client: Optional[AsyncLLMClient] = None


def get_llm_client() -> LLMClient:
    """Get or create the global LLM client instance."""
    global _global_client
    if _global_client is None:
        _global_client = LLMClient()
    return _global_client


def get_async_llm_client(**kwargs) -> AsyncLLMClient:
    """Get or create the global async LLM client instance."""
    global _global_async_client
    if _global_async_client is None:
        _global_async_client = AsyncLLMClient(**kwargs)
    return _global_async_client

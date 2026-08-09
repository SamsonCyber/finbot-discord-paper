"""
Auth Middleware — FastAPI integration for invite-based authentication.

Provides:
- Auth dependency for route protection
- Auth endpoints (login, register, invite management)
- WebSocket auth via token query parameter
- Security headers middleware
- Rate limiting on auth endpoints
"""

import os
import time
import json
from collections import defaultdict
from typing import Optional

from fastapi import Request, WebSocket, HTTPException, Depends
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from pydantic import BaseModel, field_validator

from src.auth import get_auth_db, AuthDB, Session

# Cookie secure flag — True when behind HTTPS (Caddy), False for local dev
COOKIE_SECURE = os.environ.get("HTTPS_ENABLED", "").lower() in ("1", "true", "yes")


# ─── Rate Limiting ───

class RateLimiter:
    """Simple in-memory rate limiter per IP."""

    def __init__(self, max_attempts: int = 5, window_seconds: int = 300):
        self.max_attempts = max_attempts
        self.window = window_seconds
        self._attempts: dict = defaultdict(list)

    def check(self, key: str) -> bool:
        """Returns True if request is allowed, False if rate limited."""
        now = time.time()
        # Evict stale IPs periodically to prevent unbounded memory growth
        if len(self._attempts) > 10000:
            cutoff = now - self.window
            self._attempts = defaultdict(list, {
                k: [t for t in v if t > cutoff]
                for k, v in self._attempts.items()
                if any(t > cutoff for t in v)
            })
        # Clean old entries for this key
        self._attempts[key] = [
            t for t in self._attempts[key] if t > now - self.window
        ]
        if len(self._attempts[key]) >= self.max_attempts:
            return False
        self._attempts[key].append(now)
        return True

    def reset(self, key: str):
        """Reset rate limit for a key (on successful auth)."""
        self._attempts.pop(key, None)


# Global rate limiters
login_limiter = RateLimiter(max_attempts=5, window_seconds=300)     # 5 per 5min
register_limiter = RateLimiter(max_attempts=3, window_seconds=600)  # 3 per 10min
invite_limiter = RateLimiter(max_attempts=10, window_seconds=3600)  # 10 per hour


# ─── Account Lockout ───
# Separate from rate limiting. Rate limiting (above) slows attackers down by
# enforcing a cooldown between bursts. Account lockout is a hard block: after
# 10 cumulative failed login attempts from the same IP, that IP is completely
# locked out for 30 minutes. This stops brute-force password attacks cold.
#
# The lockout counter only tracks FAILED attempts — successful logins reset it.
# This means a legitimate user who fat-fingers their password a few times won't
# get permanently locked out (they reset the counter on successful login).

LOCKOUT_THRESHOLD = int(os.environ.get("LOCKOUT_THRESHOLD", 10))
LOCKOUT_DURATION = int(os.environ.get("LOCKOUT_DURATION", 1800))  # 30 minutes


class AccountLockout:
    """Hard IP lockout after too many failed login attempts."""

    def __init__(self, threshold: int = LOCKOUT_THRESHOLD,
                 lockout_seconds: int = LOCKOUT_DURATION):
        self.threshold = threshold
        self.lockout_seconds = lockout_seconds
        # {ip: [timestamp, timestamp, ...]} — only failed attempts
        self._failures: dict = defaultdict(list)
        # {ip: lockout_expiry_timestamp}
        self._locked: dict = {}

    def is_locked(self, ip: str) -> bool:
        """Check if an IP is currently locked out."""
        expiry = self._locked.get(ip)
        if expiry and time.time() < expiry:
            return True
        elif expiry:
            # Lockout expired — clean up
            del self._locked[ip]
            self._failures.pop(ip, None)
        return False

    def record_failure(self, ip: str):
        """Record a failed login attempt. Triggers lockout if threshold reached."""
        now = time.time()
        # Only keep failures within the lockout window
        self._failures[ip] = [
            t for t in self._failures[ip] if t > now - self.lockout_seconds
        ]
        self._failures[ip].append(now)
        if len(self._failures[ip]) >= self.threshold:
            self._locked[ip] = now + self.lockout_seconds

    def reset(self, ip: str):
        """Reset lockout state for an IP (called on successful login)."""
        self._failures.pop(ip, None)
        self._locked.pop(ip, None)

    def lockout_remaining(self, ip: str) -> int:
        """Seconds remaining on lockout, or 0 if not locked."""
        expiry = self._locked.get(ip, 0)
        remaining = expiry - time.time()
        return max(0, int(remaining))


account_lockout = AccountLockout()


# ─── Request Models ───

class LoginRequest(BaseModel):
    username: str
    password: str

    @field_validator('username')
    @classmethod
    def validate_username(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 3 or len(v) > 32:
            raise ValueError('Username must be 3-32 characters')
        return v

    @field_validator('password')
    @classmethod
    def validate_password(cls, v: str) -> str:
        if len(v) < 8 or len(v) > 128:
            raise ValueError('Password must be 8-128 characters')
        return v


class RegisterRequest(BaseModel):
    invite_code: str
    username: str
    password: str

    @field_validator('username')
    @classmethod
    def validate_username(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 3 or len(v) > 32:
            raise ValueError('Username must be 3-32 characters')
        if not all(c.isalnum() or c == '_' for c in v):
            raise ValueError('Username can only contain letters, numbers, and underscores')
        return v

    @field_validator('password')
    @classmethod
    def validate_password(cls, v: str) -> str:
        if len(v) < 8 or len(v) > 128:
            raise ValueError('Password must be 8-128 characters')
        return v

    @field_validator('invite_code')
    @classmethod
    def validate_invite(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError('Invite code is required')
        return v


class CreateInviteRequest(BaseModel):
    expires_hours: int = 72


class ChangePasswordRequest(BaseModel):
    old_password: str
    new_password: str

    @field_validator('new_password')
    @classmethod
    def validate_password(cls, v: str) -> str:
        if len(v) < 8 or len(v) > 128:
            raise ValueError('Password must be 8-128 characters')
        return v


class DeactivateRequest(BaseModel):
    user_id: int


# TRUST_PROXY — set to "1" or "true" ONLY when running behind a trusted reverse
# proxy (Caddy, nginx, etc.) that sets X-Forwarded-For. When disabled (default),
# we ignore X-Forwarded-For entirely and use the TCP-level client IP.
#
# WHY: X-Forwarded-For is trivially spoofable by any client. If we trust it
# unconditionally, an attacker can send "X-Forwarded-For: 1.2.3.4" with every
# request to bypass rate limiting (each request appears to come from a different
# IP). Even worse, they could send "X-Forwarded-For: 127.0.0.1" to try to
# impersonate localhost. The TCP source IP (request.client.host) cannot be
# spoofed without controlling network infrastructure, so it's the safe default.
_TRUST_PROXY = os.environ.get("TRUST_PROXY", "").lower() in ("1", "true", "yes")


def _get_client_ip(request: Request) -> str:
    """Get client IP from the TCP connection (safe default).

    Only checks X-Forwarded-For when TRUST_PROXY=1, meaning we're behind a
    trusted reverse proxy that strips/overwrites the header. Without a trusted
    proxy, X-Forwarded-For is attacker-controlled and MUST be ignored.
    """
    if _TRUST_PROXY:
        forwarded = request.headers.get("x-forwarded-for")
        if forwarded:
            # Take the leftmost IP — this is the original client IP as seen
            # by the first trusted proxy in the chain.
            return forwarded.split(",")[0].strip()
    if request.client:
        return request.client.host
    return "unknown"


def _extract_token(request: Request) -> Optional[str]:
    """Extract auth token from cookie or Authorization header."""
    # Check cookie first (browser sessions)
    token = request.cookies.get("raven_token")
    if token:
        return token

    # Check Authorization header (API clients)
    auth_header = request.headers.get("authorization", "")
    if auth_header.startswith("Bearer "):
        return auth_header[7:]

    return None


def _extract_ws_token(websocket: WebSocket) -> Optional[str]:
    """Extract auth token from WebSocket query parameter or cookie.
    NOTE (CWE-598): Token in URL query params is logged by proxies and browser
    history. This is a known tradeoff — WebSocket doesn't support custom headers
    during the handshake, so query params are the standard approach. Cookie
    fallback is preferred when available."""
    # Query parameter: ws://host/ws?token=xxx
    token = websocket.query_params.get("token")
    if token:
        return token

    # Cookie fallback
    token = websocket.cookies.get("raven_token")
    return token


# ─── Localhost Detection ───

def _is_localhost(host: Optional[str]) -> bool:
    """Check if a client host is any form of localhost.

    Windows + uvicorn can report the loopback address in multiple forms:
      IPv4: 127.0.0.1
      IPv6 short: ::1
      IPv6 long: 0:0:0:0:0:0:0:1
      IPv4-mapped IPv6: ::ffff:127.0.0.1
      hostname: localhost
    """
    if not host:
        return False
    # Normalize: strip brackets, lowercase
    h = host.strip("[]").lower()
    return h in (
        "127.0.0.1",
        "::1",
        "localhost",
        "0:0:0:0:0:0:0:1",
        "0000:0000:0000:0000:0000:0000:0000:0001",
    ) or h in ("::ffff:127.0.0.1",)


# ─── Dependencies ───

async def require_auth(request: Request) -> Session:
    """FastAPI dependency: require authenticated session.

    Also handles transparent session token rotation — if the token is older
    than 1 hour, a new token is issued and sent back via X-Token-Rotation
    header and a refreshed cookie. The old token stays valid for 5 minutes
    (grace period) so in-flight requests don't break.
    """
    # NOTE: Localhost bypass removed (security audit 2026-03-24).
    # All requests — local or remote — must authenticate with valid credentials.
    token = _extract_token(request)
    if not token:
        raise HTTPException(status_code=401, detail="Authentication required")

    db = get_auth_db()
    session = db.verify_session(token)
    if not session:
        raise HTTPException(status_code=401, detail="Invalid or expired session")

    # Stash session on request.state for usage tracking middleware
    request.state._usage_session = session

    # Set LLM user context for cost attribution (async-safe via contextvars)
    try:
        from src.agents.llm_client import set_llm_user
        set_llm_user(session.user_id, session.username)
    except Exception:
        pass

    # Check if the token needs rotation (older than 1 hour)
    client_ip = _get_client_ip(request)
    new_token = db.rotate_session_if_needed(token, session, client_ip)
    if new_token:
        # Stash the new token on the request state so middleware can set it
        # on the response (we can't set response headers from a dependency).
        request.state.rotated_token = new_token

    return session


async def require_admin(session: Session = Depends(require_auth)) -> Session:
    """FastAPI dependency: require admin role."""
    if session.role != "admin":
        raise HTTPException(status_code=403, detail="Admin access required")
    return session


def verify_ws_auth(websocket: WebSocket) -> Optional[Session]:
    """Verify WebSocket authentication. Returns Session or None."""
    # NOTE: Localhost bypass removed (security audit 2026-03-24).
    token = _extract_ws_token(websocket)
    if not token:
        return None
    db = get_auth_db()
    return db.verify_session(token)


# ─── Security Headers Middleware ───

class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Add security headers to all responses."""

    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        if COOKIE_SECURE:
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        # Content Security Policy — blocks inline scripts, restricts sources.
        # unsafe-inline only when FINBOT_CSP_UNSAFE_INLINE=1 (legacy vanilla HTML
        # onclick pages). Production should migrate to nonces and leave this off.
        _allow_inline = os.environ.get("FINBOT_CSP_UNSAFE_INLINE", "0").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        _script_unsafe = "'unsafe-inline' " if _allow_inline else ""
        _cors_origins = os.environ.get("CORS_ORIGINS", "")
        _ws_hosts = " ".join(
            origin.replace("https://", "wss://").replace("http://", "ws://")
            for origin in _cors_origins.split(",") if origin.strip()
        ) if _cors_origins else ""
        _ws_connect = f"ws://localhost:* wss://localhost:* {_ws_hosts}".strip()
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            f"script-src 'self' {_script_unsafe}"
            "https://cdn.jsdelivr.net/npm/lightweight-charts@4/ "
            "https://cdn.jsdelivr.net/npm/chart.js@4.4.0/ "
            "https://cdn.jsdelivr.net/npm/katex@0.16.21/ "
            "https://cdn.jsdelivr.net/npm/katex@0.16.21/dist/contrib/; "
            "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com "
            "https://cdn.jsdelivr.net/npm/katex@0.16.21/; "
            "font-src 'self' https://fonts.gstatic.com "
            "https://cdn.jsdelivr.net/npm/katex@0.16.21/; "
            "img-src 'self' data: blob:; "
            f"connect-src 'self' {_ws_connect} "
            "https://api.alpaca.markets https://stream.data.alpaca.markets "
            "https://fonts.googleapis.com https://fonts.gstatic.com "
            "https://cdn.jsdelivr.net/; "
            "frame-ancestors 'none';"
        )
        # Cache control for API responses
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
            response.headers["Pragma"] = "no-cache"
        return response


# ─── Rate Limiting Middleware ───

class APIRateLimiter:
    """Simple per-IP rate limiter for API endpoints."""

    def __init__(self, max_requests: int = 60, window_seconds: int = 60):
        self.max_requests = max_requests
        self.window = window_seconds
        self._requests: dict = defaultdict(list)

    def is_allowed(self, ip: str) -> bool:
        now = time.time()
        # Evict stale IPs to prevent unbounded memory growth
        if len(self._requests) > 10000:
            cutoff = now - self.window
            self._requests = defaultdict(list, {
                k: [t for t in v if t > cutoff]
                for k, v in self._requests.items()
                if any(t > cutoff for t in v)
            })
        self._requests[ip] = [t for t in self._requests[ip] if t > now - self.window]
        if len(self._requests[ip]) >= self.max_requests:
            return False
        self._requests[ip].append(now)
        return True


_api_rate_limiter = APIRateLimiter(max_requests=120, window_seconds=60)  # 120/min — safe for 30 users


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Rate limit API endpoints to prevent abuse."""

    async def dispatch(self, request: Request, call_next):
        # Only rate-limit API endpoints
        if request.url.path.startswith("/api/"):
            # Same client identity as login/lockout (honors TRUST_PROXY).
            client_ip = _get_client_ip(request)
            # Don't rate-limit localhost
            if not _is_localhost(client_ip):
                if not _api_rate_limiter.is_allowed(client_ip):
                    return JSONResponse(
                        {"error": "Rate limit exceeded. Max 120 requests per minute."},
                        status_code=429,
                    )
        return await call_next(request)


# ─── Token Rotation Middleware ───
# When require_auth detects an old token and rotates it, the new token is
# stashed on request.state.rotated_token. This middleware picks it up and
# sets it on the response via both a header and a refreshed cookie.
# The client should watch for X-Token-Rotation and use the new token
# for subsequent requests (especially WebSocket reconnections).

class TokenRotationMiddleware(BaseHTTPMiddleware):
    """Deliver rotated session tokens to the client transparently."""

    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)

        new_token = getattr(request.state, "rotated_token", None)
        if new_token:
            response.headers["X-Token-Rotation"] = new_token
            response.set_cookie(
                key="raven_token",
                value=new_token,
                httponly=True,
                samesite="lax",
                max_age=7 * 24 * 3600,
                secure=COOKIE_SECURE,
            )

        return response


# ─── Auth Route Registration ───

def register_auth_routes(app):
    """Register all auth-related routes on a FastAPI app."""

    @app.post("/api/auth/login")
    async def login(req: LoginRequest, request: Request):
        ip = _get_client_ip(request)

        # Check hard lockout first — locked IPs get a flat rejection
        if account_lockout.is_locked(ip):
            remaining = account_lockout.lockout_remaining(ip)
            return JSONResponse(
                {"error": f"Account locked due to too many failed attempts. "
                          f"Try again in {remaining // 60} minutes."},
                status_code=429,
            )

        if not login_limiter.check(ip):
            return JSONResponse(
                {"error": "Too many login attempts. Try again in 5 minutes."},
                status_code=429,
            )

        db = get_auth_db()
        token = db.authenticate(req.username, req.password, ip)
        if not token:
            # Record the failure for lockout tracking
            account_lockout.record_failure(ip)
            return JSONResponse(
                {"error": "Invalid username or password"},
                status_code=401,
            )

        login_limiter.reset(ip)
        account_lockout.reset(ip)  # Successful login clears the lockout counter

        response = JSONResponse({
            "status": "ok",
            "username": req.username,
            "token": token,  # Returned for WebSocket auth
        })
        response.set_cookie(
            key="raven_token",
            value=token,
            httponly=True,
            samesite="lax",
            max_age=7 * 24 * 3600,
            secure=COOKIE_SECURE,
        )
        return response

    @app.post("/api/auth/register")
    async def register(req: RegisterRequest, request: Request):
        ip = _get_client_ip(request)

        if not register_limiter.check(ip):
            return JSONResponse(
                {"error": "Too many registration attempts. Try again later."},
                status_code=429,
            )

        db = get_auth_db()
        token = db.register_with_invite(
            req.invite_code, req.username, req.password, ip
        )
        if not token:
            return JSONResponse(
                {"error": "Invalid invite code, username taken, or password too short (min 8 chars)"},
                status_code=400,
            )

        register_limiter.reset(ip)

        response = JSONResponse({
            "status": "ok",
            "username": req.username,
            "token": token,
        })
        response.set_cookie(
            key="raven_token",
            value=token,
            httponly=True,
            samesite="lax",
            max_age=7 * 24 * 3600,
            secure=COOKIE_SECURE,
        )
        return response

    @app.post("/api/auth/logout")
    async def logout(request: Request):
        token = _extract_token(request)
        if token:
            db = get_auth_db()
            db.logout(token)

        response = JSONResponse({"status": "ok"})
        response.delete_cookie("raven_token")
        return response

    @app.get("/api/auth/me")
    async def get_me(session: Session = Depends(require_auth)):
        return {
            "user_id": session.user_id,
            "username": session.username,
            "role": session.role,
            "expires_at": session.expires_at,
        }

    @app.post("/api/auth/change-password")
    async def change_password(req: ChangePasswordRequest,
                             session: Session = Depends(require_auth)):
        db = get_auth_db()
        if db.change_password(session.user_id, req.old_password, req.new_password):
            response = JSONResponse({"status": "ok", "message": "Password changed. Please log in again."})
            response.delete_cookie("raven_token")
            return response
        return JSONResponse(
            {"error": "Current password is incorrect or new password too short"},
            status_code=400,
        )

    # ─── Admin Routes ───

    @app.post("/api/auth/invite")
    async def create_invite(req: CreateInviteRequest, request: Request,
                           session: Session = Depends(require_admin)):
        ip = _get_client_ip(request)

        if not invite_limiter.check(ip):
            return JSONResponse(
                {"error": "Too many invite codes created. Try again later."},
                status_code=429,
            )

        db = get_auth_db()
        code = db.create_invite(session.user_id, req.expires_hours)
        if not code:
            return JSONResponse({"error": "Failed to create invite"}, status_code=500)
        return {"code": code, "expires_hours": req.expires_hours}

    @app.get("/api/auth/invites")
    async def list_invites(session: Session = Depends(require_admin)):
        db = get_auth_db()
        return db.list_invites(session.user_id)

    @app.get("/api/auth/users")
    async def list_users(session: Session = Depends(require_admin)):
        db = get_auth_db()
        return db.list_users(session.user_id)

    @app.post("/api/auth/deactivate")
    async def deactivate_user(req: DeactivateRequest,
                             session: Session = Depends(require_admin)):
        db = get_auth_db()
        if db.deactivate_user(session.user_id, req.user_id):
            return {"status": "ok"}
        return JSONResponse(
            {"error": "Cannot deactivate user (may be self or not admin)"},
            status_code=400,
        )

    @app.post("/api/auth/reactivate")
    async def reactivate_user(req: DeactivateRequest,
                             session: Session = Depends(require_admin)):
        db = get_auth_db()
        if db.reactivate_user(session.user_id, req.user_id):
            return {"status": "ok"}
        return JSONResponse({"error": "Failed to reactivate"}, status_code=400)

    @app.get("/api/auth/audit")
    async def get_audit_log(limit: int = 100,
                           session: Session = Depends(require_admin)):
        db = get_auth_db()
        return db.get_audit_log(session.user_id, min(limit, 500))

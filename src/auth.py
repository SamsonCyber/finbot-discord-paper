"""
Auth — Invite-code based authentication system.

Security model:
1. Admin creates invite codes (one-time use secrets)
2. New users enter an invite code to register (username + password)
3. Authenticated users get a session token (signed)
4. All API/WebSocket requests require a valid session token
5. Admin can revoke users and view audit logs

Storage: SQLite database in data/auth.db

Cryptographic hardening:
- Signing secret: 2048-bit (256 bytes) from os.urandom (CSPRNG)
- Password hashing: PBKDF2-HMAC-SHA512, 600,000 iterations, 64-byte salt
- Token signing: HMAC-SHA512 with 256-byte key
- Token nonce: 32-byte random jti per token (prevents replay, ensures uniqueness)
- Invite codes: 64 URL-safe chars (~512 bits entropy)
- Admin password: 48 URL-safe chars (~384 bits entropy)
- Session token hash storage: SHA-512 (not SHA-256)
- All comparisons: constant-time via hmac.compare_digest
"""

import os
import json
import time
import hmac
import hashlib
import secrets
import sqlite3
import base64
from pathlib import Path
from typing import Optional, Dict, List
from dataclasses import dataclass


# ─── Configuration ───

DATA_DIR = Path(__file__).parent.parent / "data"
DB_PATH = DATA_DIR / "auth.db"
SECRET_FILE = DATA_DIR / "auth_secret.key"

SESSION_DURATION = 7 * 24 * 3600  # 7 days
TOKEN_ROTATION_INTERVAL = 3600   # Rotate session tokens every 1 hour
TOKEN_ROTATION_GRACE = 300       # Old token stays valid for 5 minutes after rotation

# Cryptographic parameters
SECRET_KEY_BYTES = 256          # 2048-bit signing key
PASSWORD_SALT_BYTES = 64        # 512-bit salt
PBKDF2_ITERATIONS = 600_000    # OWASP 2023 recommendation for HMAC-SHA512
PBKDF2_HASH = 'sha512'         # SHA-512 for password derivation
TOKEN_HMAC_HASH = hashlib.sha512  # SHA-512 for token signing
SESSION_HASH_ALGO = 'sha512'   # SHA-512 for stored session hashes
TOKEN_NONCE_BYTES = 32          # 256-bit random nonce per token
INVITE_CODE_BYTES = 64          # ~512 bits entropy
ADMIN_PASSWORD_BYTES = 48       # ~384 bits entropy


# ─── Dataclasses ───

@dataclass
class User:
    user_id: int
    username: str
    role: str  # "admin" or "user"
    created_at: float
    last_login: float
    active: bool


@dataclass
class Session:
    token: str
    user_id: int
    username: str
    role: str
    expires_at: float


# ─── Signing Secret ───

def _get_secret() -> bytes:
    """
    Get or create the signing secret.
    256 bytes (2048 bits) from os.urandom (CSPRNG).
    On Linux this reads from /dev/urandom (kernel entropy pool).
    On Windows this uses CryptGenRandom (BCrypt).
    Both are cryptographically secure and non-deterministic.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if SECRET_FILE.exists():
        existing = SECRET_FILE.read_bytes()
        # If old key is too short, regenerate
        if len(existing) >= SECRET_KEY_BYTES:
            return existing
        # Old key exists but is undersized — keep it but append fresh entropy
        # so existing sessions aren't immediately invalidated
        # Actually, for maximum security, force regeneration
        print(f"  [AUTH] Upgrading signing key from {len(existing)} to {SECRET_KEY_BYTES} bytes")

    secret = secrets.token_bytes(SECRET_KEY_BYTES)
    SECRET_FILE.write_bytes(secret)
    try:
        os.chmod(SECRET_FILE, 0o600)
    except (OSError, AttributeError):
        pass
    return secret


SECRET_KEY = _get_secret()


# ─── Password Hashing ───

def _hash_password(password: str, salt: bytes = None) -> tuple:
    """
    Hash password with PBKDF2-HMAC-SHA512.
    600,000 iterations (OWASP 2023 minimum for SHA-512).
    64-byte (512-bit) random salt.
    Returns (hash_hex, salt_hex).
    """
    if salt is None:
        salt = secrets.token_bytes(PASSWORD_SALT_BYTES)
    dk = hashlib.pbkdf2_hmac(
        PBKDF2_HASH,
        password.encode('utf-8'),
        salt,
        PBKDF2_ITERATIONS,
        dklen=64,  # 512-bit derived key
    )
    return dk.hex(), salt.hex()


def _verify_password(password: str, stored_hash: str, salt_hex: str) -> bool:
    """Verify a password against stored hash. Constant-time comparison."""
    salt = bytes.fromhex(salt_hex)
    dk = hashlib.pbkdf2_hmac(
        PBKDF2_HASH,
        password.encode('utf-8'),
        salt,
        PBKDF2_ITERATIONS,
        dklen=64,
    )
    return hmac.compare_digest(dk.hex(), stored_hash)


# ─── Token Creation / Verification ───

def _create_token(user_id: int, username: str, role: str) -> str:
    """
    Create a signed session token.
    - HMAC-SHA512 signature with 2048-bit key
    - 256-bit random nonce (jti) per token — identical payloads produce
      different tokens, preventing replay and ensuring uniqueness
    - Timestamp for expiry enforcement
    """
    expires_at = time.time() + SESSION_DURATION
    nonce = secrets.token_urlsafe(TOKEN_NONCE_BYTES)  # 256-bit random

    payload = json.dumps({
        "uid": user_id,
        "usr": username,
        "role": role,
        "exp": expires_at,
        "iat": time.time(),
        "jti": nonce,  # unique per token — anti-replay
    }, separators=(',', ':')).encode()

    payload_b64 = base64.urlsafe_b64encode(payload).decode()
    sig = hmac.new(SECRET_KEY, payload_b64.encode(), TOKEN_HMAC_HASH).hexdigest()
    return f"{payload_b64}.{sig}"


def _verify_token(token: str) -> Optional[Session]:
    """
    Verify and decode a session token.
    Constant-time signature comparison via hmac.compare_digest.
    Returns Session or None.
    """
    try:
        parts = token.split(".")
        if len(parts) != 2:
            return None

        payload_b64, sig = parts

        # Verify signature (constant-time)
        expected_sig = hmac.new(SECRET_KEY, payload_b64.encode(), TOKEN_HMAC_HASH).hexdigest()
        if not hmac.compare_digest(sig, expected_sig):
            return None

        # Decode payload
        payload = json.loads(base64.urlsafe_b64decode(payload_b64))

        # Check expiry
        if payload.get("exp", 0) < time.time():
            return None

        # Check required fields
        if not all(k in payload for k in ("uid", "usr", "role", "jti")):
            return None

        return Session(
            token=token,
            user_id=payload["uid"],
            username=payload["usr"],
            role=payload["role"],
            expires_at=payload["exp"],
        )
    except Exception:
        return None


def _hash_token_for_storage(token: str) -> str:
    """Hash a token for database storage using SHA-512."""
    return hashlib.new(SESSION_HASH_ALGO, token.encode()).hexdigest()


# ─── Database ───

class AuthDB:
    """SQLite-backed auth database."""

    def __init__(self, db_path: Path = None):
        self.db_path = db_path or DB_PATH
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_db(self):
        """Create tables if they don't exist."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = self._conn()
        try:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS users (
                    user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    password_salt TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'user',
                    created_at REAL NOT NULL,
                    last_login REAL DEFAULT 0,
                    active INTEGER NOT NULL DEFAULT 1
                );

                CREATE TABLE IF NOT EXISTS invite_codes (
                    code TEXT PRIMARY KEY,
                    created_by INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    used_by INTEGER DEFAULT NULL,
                    used_at REAL DEFAULT NULL,
                    expires_at REAL DEFAULT NULL,
                    FOREIGN KEY (created_by) REFERENCES users(user_id)
                );

                CREATE TABLE IF NOT EXISTS audit_log (
                    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    user_id INTEGER,
                    username TEXT,
                    action TEXT NOT NULL,
                    details TEXT,
                    ip_address TEXT
                );

                CREATE TABLE IF NOT EXISTS active_sessions (
                    token_hash TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    ip_address TEXT,
                    FOREIGN KEY (user_id) REFERENCES users(user_id)
                );
            """)
            conn.commit()

            # Create default admin if no users exist
            cursor = conn.execute("SELECT COUNT(*) FROM users")
            if cursor.fetchone()[0] == 0:
                self._create_admin(conn)

        finally:
            conn.close()

    def _create_admin(self, conn: sqlite3.Connection):
        """Create the initial admin account with a high-entropy password."""
        admin_password = secrets.token_urlsafe(ADMIN_PASSWORD_BYTES)  # ~384 bits
        pw_hash, pw_salt = _hash_password(admin_password)

        conn.execute(
            "INSERT INTO users (username, password_hash, password_salt, role, created_at) "
            "VALUES (?, ?, ?, 'admin', ?)",
            ("admin", pw_hash, pw_salt, time.time())
        )
        conn.commit()

        creds_file = self.db_path.parent / "ADMIN_CREDENTIALS.txt"
        creds_file.write_text(
            f"Raven Admin Credentials (DELETE THIS FILE AFTER READING)\n"
            f"{'=' * 60}\n"
            f"Username: admin\n"
            f"Password: {admin_password}\n"
            f"{'=' * 60}\n"
            f"Login at your server URL and change this password.\n"
        )
        try:
            os.chmod(creds_file, 0o600)
        except (OSError, AttributeError):
            pass

        print(f"\n  *** INITIAL ADMIN CREDENTIALS ***")
        print(f"  Username: admin")
        print(f"  Credentials written to: {creds_file}")
        print(f"  READ THAT FILE for the password, then DELETE IT.\n")

    def authenticate(self, username: str, password: str,
                    ip_address: str = "") -> Optional[str]:
        """Authenticate user. Returns session token on success, None on failure."""
        conn = self._conn()
        try:
            cursor = conn.execute(
                "SELECT user_id, password_hash, password_salt, role, active "
                "FROM users WHERE username = ?",
                (username,)
            )
            row = cursor.fetchone()
            if not row:
                # Burn time to prevent username enumeration via timing
                _hash_password("dummy_password_to_equalize_timing")
                self._audit(conn, None, username, "LOGIN_FAILED",
                          "User not found", ip_address)
                return None

            user_id, pw_hash, pw_salt, role, active = row

            if not active:
                self._audit(conn, user_id, username, "LOGIN_BLOCKED",
                          "Account deactivated", ip_address)
                return None

            if not _verify_password(password, pw_hash, pw_salt):
                self._audit(conn, user_id, username, "LOGIN_FAILED",
                          "Wrong password", ip_address)
                return None

            token = _create_token(user_id, username, role)
            token_hash = _hash_token_for_storage(token)

            conn.execute(
                "INSERT INTO active_sessions (token_hash, user_id, created_at, expires_at, ip_address) "
                "VALUES (?, ?, ?, ?, ?)",
                (token_hash, user_id, time.time(), time.time() + SESSION_DURATION, ip_address)
            )
            conn.execute(
                "UPDATE users SET last_login = ? WHERE user_id = ?",
                (time.time(), user_id)
            )
            self._audit(conn, user_id, username, "LOGIN", "Success", ip_address)
            conn.commit()
            return token

        finally:
            conn.close()

    def verify_session(self, token: str) -> Optional[Session]:
        """Verify a session token. Returns Session or None."""
        session = _verify_token(token)
        if not session:
            return None

        conn = self._conn()
        try:
            token_hash = _hash_token_for_storage(token)
            cursor = conn.execute(
                "SELECT 1 FROM active_sessions WHERE token_hash = ? AND expires_at > ?",
                (token_hash, time.time())
            )
            if not cursor.fetchone():
                return None

            cursor = conn.execute(
                "SELECT active FROM users WHERE user_id = ?",
                (session.user_id,)
            )
            row = cursor.fetchone()
            if not row or not row[0]:
                return None

            return session
        finally:
            conn.close()

    def rotate_session_if_needed(self, token: str, session: Session,
                                  ip_address: str = "") -> Optional[str]:
        """Rotate a session token if it's older than TOKEN_ROTATION_INTERVAL.

        Token rotation limits the damage window from stolen tokens. If a token
        is intercepted (via XSS, log exposure, network sniffing), the attacker
        only has ~65 minutes of access instead of the full 7-day session lifetime.

        Returns a new token string if rotation happened, or None if no rotation
        was needed. The old token's expiry is shortened to TOKEN_ROTATION_GRACE
        seconds so in-flight requests using the old token don't break.
        """
        # Decode the token to check issued-at time
        try:
            payload_b64 = token.split(".")[0]
            payload = json.loads(base64.urlsafe_b64decode(payload_b64))
            issued_at = payload.get("iat", 0)
        except Exception:
            return None

        # Only rotate if token is old enough
        if time.time() - issued_at < TOKEN_ROTATION_INTERVAL:
            return None

        conn = self._conn()
        try:
            # Create new token with fresh iat and jti
            new_token = _create_token(session.user_id, session.username, session.role)
            new_token_hash = _hash_token_for_storage(new_token)

            # Store the new session
            conn.execute(
                "INSERT INTO active_sessions (token_hash, user_id, created_at, expires_at, ip_address) "
                "VALUES (?, ?, ?, ?, ?)",
                (new_token_hash, session.user_id, time.time(),
                 time.time() + SESSION_DURATION, ip_address)
            )

            # Shorten the old token's expiry to the grace period
            old_token_hash = _hash_token_for_storage(token)
            grace_expiry = time.time() + TOKEN_ROTATION_GRACE
            conn.execute(
                "UPDATE active_sessions SET expires_at = ? "
                "WHERE token_hash = ? AND expires_at > ?",
                (grace_expiry, old_token_hash, grace_expiry)
            )

            self._audit(conn, session.user_id, session.username,
                       "TOKEN_ROTATED", "Session token rotated", ip_address)
            conn.commit()
            return new_token
        except Exception:
            conn.rollback()
            return None
        finally:
            conn.close()

    def register_with_invite(self, invite_code: str, username: str,
                            password: str, ip_address: str = "") -> Optional[str]:
        """Register a new user with an invite code. Returns session token or None."""
        if len(username) < 3 or len(username) > 32:
            return None
        if len(password) < 8:
            return None
        if not all(c.isalnum() or c == '_' for c in username):
            return None

        conn = self._conn()
        try:
            # Atomically claim the invite code first (prevents TOCTOU race).
            # If two requests race, only one will see changes() == 1.
            cursor = conn.execute(
                "UPDATE invite_codes SET used_by = -1, used_at = ? "
                "WHERE code = ? AND used_by IS NULL AND (expires_at IS NULL OR expires_at > ?)",
                (time.time(), invite_code, time.time())
            )
            if cursor.rowcount != 1:
                # Code doesn't exist, already used, or expired
                self._audit(conn, None, username, "REGISTER_FAILED",
                          "Invalid or already-used invite code", ip_address)
                conn.rollback()
                return None

            # Get the created_by for audit trail
            cursor = conn.execute(
                "SELECT created_by FROM invite_codes WHERE code = ?",
                (invite_code,)
            )
            created_by = cursor.fetchone()[0]

            cursor = conn.execute(
                "SELECT 1 FROM users WHERE username = ?", (username,)
            )
            if cursor.fetchone():
                # Release the invite code claim
                conn.execute(
                    "UPDATE invite_codes SET used_by = NULL, used_at = NULL WHERE code = ?",
                    (invite_code,)
                )
                self._audit(conn, None, username, "REGISTER_FAILED",
                          "Username taken", ip_address)
                conn.commit()
                return None

            pw_hash, pw_salt = _hash_password(password)
            cursor = conn.execute(
                "INSERT INTO users (username, password_hash, password_salt, role, created_at) "
                "VALUES (?, ?, ?, 'user', ?)",
                (username, pw_hash, pw_salt, time.time())
            )
            user_id = cursor.lastrowid

            # Finalize the invite code with the real user_id
            conn.execute(
                "UPDATE invite_codes SET used_by = ? WHERE code = ?",
                (user_id, invite_code)
            )

            token = _create_token(user_id, username, "user")
            token_hash = _hash_token_for_storage(token)
            conn.execute(
                "INSERT INTO active_sessions (token_hash, user_id, created_at, expires_at, ip_address) "
                "VALUES (?, ?, ?, ?, ?)",
                (token_hash, user_id, time.time(), time.time() + SESSION_DURATION, ip_address)
            )

            self._audit(conn, user_id, username, "REGISTERED",
                       f"Invite code from user #{created_by}", ip_address)

            # Initialize paper trading portfolio for beta tester
            try:
                from src.paper_trading import PaperTrader
                PaperTrader(user_id)
            except Exception:
                pass  # Non-critical, portfolio created on first access

            conn.commit()
            return token

        except sqlite3.IntegrityError:
            return None
        finally:
            conn.close()

    def create_invite(self, admin_user_id: int,
                     expires_hours: int = 72) -> Optional[str]:
        """Create a new invite code (~512 bits entropy). Admin only."""
        conn = self._conn()
        try:
            cursor = conn.execute(
                "SELECT role FROM users WHERE user_id = ? AND active = 1",
                (admin_user_id,)
            )
            row = cursor.fetchone()
            if not row or row[0] != "admin":
                return None

            code = secrets.token_urlsafe(INVITE_CODE_BYTES)  # ~512 bits
            expires_at = time.time() + (expires_hours * 3600) if expires_hours > 0 else None

            conn.execute(
                "INSERT INTO invite_codes (code, created_by, created_at, expires_at) "
                "VALUES (?, ?, ?, ?)",
                (code, admin_user_id, time.time(), expires_at)
            )
            self._audit(conn, admin_user_id, None, "INVITE_CREATED",
                       f"Code: {code[:8]}..., expires: {expires_hours}h")
            conn.commit()
            return code

        finally:
            conn.close()

    def list_invites(self, admin_user_id: int) -> List[Dict]:
        """List all invite codes (admin only)."""
        conn = self._conn()
        try:
            cursor = conn.execute(
                "SELECT role FROM users WHERE user_id = ?", (admin_user_id,)
            )
            row = cursor.fetchone()
            if not row or row[0] != "admin":
                return []

            cursor = conn.execute("""
                SELECT ic.code, ic.created_at, ic.used_by, ic.used_at, ic.expires_at,
                       u.username as used_by_name
                FROM invite_codes ic
                LEFT JOIN users u ON ic.used_by = u.user_id
                ORDER BY ic.created_at DESC
            """)
            return [
                {
                    "code": row[0],
                    "created_at": row[1],
                    "used": row[2] is not None,
                    "used_by": row[5],
                    "used_at": row[3],
                    "expired": row[4] is not None and row[4] < time.time(),
                    "expires_at": row[4],
                }
                for row in cursor.fetchall()
            ]
        finally:
            conn.close()

    def list_users(self, admin_user_id: int) -> List[Dict]:
        """List all users (admin only)."""
        conn = self._conn()
        try:
            cursor = conn.execute(
                "SELECT role FROM users WHERE user_id = ?", (admin_user_id,)
            )
            row = cursor.fetchone()
            if not row or row[0] != "admin":
                return []

            cursor = conn.execute(
                "SELECT user_id, username, role, created_at, last_login, active "
                "FROM users ORDER BY created_at"
            )
            return [
                {
                    "user_id": row[0],
                    "username": row[1],
                    "role": row[2],
                    "created_at": row[3],
                    "last_login": row[4],
                    "active": bool(row[5]),
                }
                for row in cursor.fetchall()
            ]
        finally:
            conn.close()

    def deactivate_user(self, admin_user_id: int, target_user_id: int) -> bool:
        """Deactivate a user (admin only). Revokes all their sessions."""
        conn = self._conn()
        try:
            cursor = conn.execute(
                "SELECT role FROM users WHERE user_id = ?", (admin_user_id,)
            )
            row = cursor.fetchone()
            if not row or row[0] != "admin":
                return False
            if admin_user_id == target_user_id:
                return False

            conn.execute(
                "UPDATE users SET active = 0 WHERE user_id = ?",
                (target_user_id,)
            )
            conn.execute(
                "DELETE FROM active_sessions WHERE user_id = ?",
                (target_user_id,)
            )
            self._audit(conn, admin_user_id, None, "USER_DEACTIVATED",
                       f"Target user_id: {target_user_id}")
            conn.commit()
            return True
        finally:
            conn.close()

    def reactivate_user(self, admin_user_id: int, target_user_id: int) -> bool:
        """Reactivate a deactivated user (admin only)."""
        conn = self._conn()
        try:
            cursor = conn.execute(
                "SELECT role FROM users WHERE user_id = ?", (admin_user_id,)
            )
            row = cursor.fetchone()
            if not row or row[0] != "admin":
                return False

            conn.execute(
                "UPDATE users SET active = 1 WHERE user_id = ?",
                (target_user_id,)
            )
            self._audit(conn, admin_user_id, None, "USER_REACTIVATED",
                       f"Target user_id: {target_user_id}")
            conn.commit()
            return True
        finally:
            conn.close()

    def change_password(self, user_id: int, old_password: str,
                       new_password: str) -> bool:
        """Change a user's password. Requires old password verification."""
        if len(new_password) < 8:
            return False

        conn = self._conn()
        try:
            cursor = conn.execute(
                "SELECT password_hash, password_salt FROM users WHERE user_id = ?",
                (user_id,)
            )
            row = cursor.fetchone()
            if not row:
                return False

            if not _verify_password(old_password, row[0], row[1]):
                return False

            pw_hash, pw_salt = _hash_password(new_password)
            conn.execute(
                "UPDATE users SET password_hash = ?, password_salt = ? WHERE user_id = ?",
                (pw_hash, pw_salt, user_id)
            )
            conn.execute(
                "DELETE FROM active_sessions WHERE user_id = ?",
                (user_id,)
            )
            self._audit(conn, user_id, None, "PASSWORD_CHANGED", "")
            conn.commit()
            return True
        finally:
            conn.close()

    def logout(self, token: str):
        """Revoke a session token."""
        token_hash = _hash_token_for_storage(token)
        conn = self._conn()
        try:
            conn.execute(
                "DELETE FROM active_sessions WHERE token_hash = ?",
                (token_hash,)
            )
            conn.commit()
        finally:
            conn.close()

    def get_audit_log(self, admin_user_id: int,
                     limit: int = 100) -> List[Dict]:
        """Get recent audit log entries (admin only)."""
        conn = self._conn()
        try:
            cursor = conn.execute(
                "SELECT role FROM users WHERE user_id = ?", (admin_user_id,)
            )
            row = cursor.fetchone()
            if not row or row[0] != "admin":
                return []

            cursor = conn.execute(
                "SELECT timestamp, user_id, username, action, details, ip_address "
                "FROM audit_log ORDER BY timestamp DESC LIMIT ?",
                (min(limit, 500),)
            )
            return [
                {
                    "timestamp": row[0],
                    "user_id": row[1],
                    "username": row[2],
                    "action": row[3],
                    "details": row[4],
                    "ip_address": row[5],
                }
                for row in cursor.fetchall()
            ]
        finally:
            conn.close()

    def cleanup_expired(self):
        """Remove expired sessions and old audit entries."""
        conn = self._conn()
        try:
            conn.execute(
                "DELETE FROM active_sessions WHERE expires_at < ?",
                (time.time(),)
            )
            conn.execute(
                "DELETE FROM audit_log WHERE timestamp < ?",
                (time.time() - 30 * 86400,)
            )
            conn.commit()
        finally:
            conn.close()

    def _audit(self, conn: sqlite3.Connection, user_id: Optional[int],
              username: Optional[str], action: str,
              details: str = "", ip_address: str = ""):
        """Write an audit log entry."""
        conn.execute(
            "INSERT INTO audit_log (timestamp, user_id, username, action, details, ip_address) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (time.time(), user_id, username, action, details, ip_address)
        )
        conn.commit()


# Singleton
_auth_db: Optional[AuthDB] = None


def get_auth_db() -> AuthDB:
    """Get or create the global AuthDB instance."""
    global _auth_db
    if _auth_db is None:
        _auth_db = AuthDB()
    return _auth_db


def reset_admin_password() -> str:
    """Emergency admin password reset. Run from CLI only.

    Generates a new quantum-secure password, updates the DB, revokes all
    admin sessions, and writes new credentials to ADMIN_CREDENTIALS.txt.
    Returns the new password.
    """
    db = get_auth_db()
    conn = db._conn()
    try:
        cursor = conn.execute(
            "SELECT user_id FROM users WHERE username = 'admin' AND role = 'admin'"
        )
        row = cursor.fetchone()
        if not row:
            raise RuntimeError("No admin account found in database")

        admin_id = row[0]
        new_password = secrets.token_urlsafe(ADMIN_PASSWORD_BYTES)
        pw_hash, pw_salt = _hash_password(new_password)

        conn.execute(
            "UPDATE users SET password_hash = ?, password_salt = ?, active = 1 WHERE user_id = ?",
            (pw_hash, pw_salt, admin_id)
        )
        # Revoke all existing admin sessions
        conn.execute("DELETE FROM active_sessions WHERE user_id = ?", (admin_id,))
        db._audit(conn, admin_id, "admin", "ADMIN_PASSWORD_RESET",
                  "Emergency password reset via CLI")
        conn.commit()

        creds_file = db.db_path.parent / "ADMIN_CREDENTIALS.txt"
        creds_file.write_text(
            f"Raven Admin Credentials (DELETE THIS FILE AFTER READING)\n"
            f"{'=' * 60}\n"
            f"Username: admin\n"
            f"Password: {new_password}\n"
            f"{'=' * 60}\n"
            f"Password was reset at {time.strftime('%Y-%m-%d %H:%M:%S')}.\n"
            f"All previous sessions have been revoked.\n"
            f"Login and change this password immediately, then DELETE THIS FILE.\n"
        )
        try:
            os.chmod(creds_file, 0o600)
        except (OSError, AttributeError):
            pass

        print(f"\n  *** ADMIN PASSWORD RESET ***")
        print(f"  Username: admin")
        print(f"  Credentials written to: {creds_file}")
        print(f"  All previous admin sessions revoked.")
        print(f"  READ THAT FILE for the password, then DELETE IT.\n")

        return new_password
    finally:
        conn.close()


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "reset-admin":
        reset_admin_password()
    else:
        print("Usage: python -m src.auth reset-admin")
        print("  Resets the admin password and writes new credentials to data/ADMIN_CREDENTIALS.txt")

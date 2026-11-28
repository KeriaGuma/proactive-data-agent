"""Timing-safe scrypt authentication, HMAC-SHA256 session tokens, and tenant RLS registry."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from dataclasses import dataclass
from typing import Literal

from chatbi.contracts import TenantScope


def hash_password(password: str, salt: str | None = None) -> str:
    salt = salt or secrets.token_hex(16)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=bytes.fromhex(salt),
        n=32768,
        r=8,
        p=1,
        maxmem=67_108_864,
    ).hex()
    return f"{salt}:{derived}"


def verify_password(password: str, stored: str) -> bool:
    parts = stored.split(":", 1)
    if len(parts) != 2:
        return False
    try:
        candidate = hash_password(password, parts[0])
    except ValueError:
        return False
    return hmac.compare_digest(candidate, stored)


def issue_session_token(username: str, secret: bytes, ttl_seconds: int = 28_800) -> str:
    payload = json.dumps(
        {"sub": username, "exp": int(time.time()) + ttl_seconds, "jti": secrets.token_hex(8)},
        separators=(",", ":"),
    ).encode("utf-8")
    b64 = base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")
    sig = hmac.new(secret, b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{b64}.{sig}"


def verify_session_token(token: str, secret: bytes) -> str | None:
    if not token or "." not in token:
        return None
    b64, sig = token.rsplit(".", 1)
    expected = hmac.new(secret, b64.encode("ascii"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected):
        return None
    try:
        padded = b64 + "=" * (-len(b64) % 4)
        data = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        if int(data.get("exp", 0)) <= int(time.time()):
            return None
        sub = data.get("sub")
        return str(sub) if isinstance(sub, str) and sub else None
    except Exception:
        return None


@dataclass(frozen=True)
class Principal:
    username: str
    display_name: str
    role: Literal["admin", "analyst"]
    scope: TenantScope
    password_hash: str


# Deterministic demo hashes computed once at import for built-in showcase accounts;
# production deployments override credentials or inject external SSO/JWT verification.
_DEMO_SALT = "4368617442495f506f7274666f6c696f"
DEFAULT_PASSWORDS: dict[str, str] = {
    "hq_analyst": os.getenv("CHATBI_PASS_HQ_ANALYST", "chatbi-hq-2026"),
    "southeast_lead": os.getenv("CHATBI_PASS_SOUTHEAST_LEAD", "chatbi-se-2026"),
    "sp_manager": os.getenv("CHATBI_PASS_SP_MANAGER", "chatbi-sp-2026"),
}

DEFAULT_PRINCIPALS: dict[str, Principal] = {
    "hq_analyst": Principal(
        username="hq_analyst",
        display_name="HQ Global Analyst (Admin · Unrestricted)",
        role="admin",
        scope=TenantScope(principal="hq_analyst", department="hq", dimension=None, allowed_values=[]),
        password_hash=hash_password(DEFAULT_PASSWORDS["hq_analyst"], _DEMO_SALT),
    ),
    "southeast_lead": Principal(
        username="southeast_lead",
        display_name="Southeast Region Lead (SP, RJ)",
        role="analyst",
        scope=TenantScope(
            principal="southeast_lead",
            department="southeast",
            dimension="buyer_state",
            allowed_values=["SP", "RJ"],
        ),
        password_hash=hash_password(DEFAULT_PASSWORDS["southeast_lead"], _DEMO_SALT),
    ),
    "sp_manager": Principal(
        username="sp_manager",
        display_name="São Paulo Branch Manager (SP Only)",
        role="analyst",
        scope=TenantScope(
            principal="sp_manager",
            department="sp_branch",
            dimension="buyer_state",
            allowed_values=["SP"],
        ),
        password_hash=hash_password(DEFAULT_PASSWORDS["sp_manager"], _DEMO_SALT),
    ),
}


class PrincipalRegistry:
    def __init__(self, principals: dict[str, Principal] | None = None, secret: bytes | None = None):
        self._principals = dict(principals or DEFAULT_PRINCIPALS)
        env_secret = os.getenv("CHATBI_AUTH_SECRET", "").encode("utf-8")
        self._secret = secret or env_secret or secrets.token_bytes(32)
        self._dummy_hash = hash_password("invalid-account-placeholder", _DEMO_SALT)

    def authenticate(self, username: str, password: str, ttl_seconds: int = 28_800) -> tuple[Principal, str]:
        target = self._principals.get(username.strip())
        if target is None:
            verify_password(password, self._dummy_hash)
            raise PermissionError("账号或密码错误")
        if not verify_password(password, target.password_hash):
            raise PermissionError("账号或密码错误")
        return target, self.issue_token(target.username, ttl_seconds=ttl_seconds)

    def issue_token(self, username: str, ttl_seconds: int = 28_800) -> str:
        principal = self.resolve(username)
        return issue_session_token(principal.username, self._secret, ttl_seconds=ttl_seconds)

    def resolve_token(self, token: str | None) -> Principal | None:
        if not token:
            return None
        username = verify_session_token(token.strip(), self._secret)
        if not username or username not in self._principals:
            return None
        return self._principals[username]

    def resolve(self, principal_id: str | None) -> Principal:
        key = (principal_id or "hq_analyst").strip()
        if key not in self._principals:
            raise KeyError(f"Unknown tenant principal: {key}")
        return self._principals[key]

    def list_profiles(self) -> list[dict]:
        return [
            {
                "id": p.username,
                "display_name": p.display_name,
                "role": p.role,
                "scope": p.scope.model_dump(),
            }
            for p in self._principals.values()
        ]

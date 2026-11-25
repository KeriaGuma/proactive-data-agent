"""Timing-safe scrypt authentication and tenant Row-Level Security (RLS) principal registry."""
from __future__ import annotations

import hashlib
import hmac
import secrets
from dataclasses import dataclass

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
    candidate = hash_password(password, parts[0])
    return hmac.compare_digest(candidate, stored)


@dataclass(frozen=True)
class Principal:
    username: str
    display_name: str
    scope: TenantScope


# Built-in tenant profiles demonstrating zero-copy AST Row-Level Security across departments
DEFAULT_PRINCIPALS: dict[str, Principal] = {
    "hq_analyst": Principal(
        username="hq_analyst",
        display_name="HQ Global Analyst (Unrestricted)",
        scope=TenantScope(principal="hq_analyst", department="hq", dimension=None, allowed_values=[]),
    ),
    "southeast_lead": Principal(
        username="southeast_lead",
        display_name="Southeast Region Lead (SP, RJ)",
        scope=TenantScope(
            principal="southeast_lead",
            department="southeast",
            dimension="buyer_state",
            allowed_values=["SP", "RJ"],
        ),
    ),
    "sp_manager": Principal(
        username="sp_manager",
        display_name="São Paulo Branch Manager (SP Only)",
        scope=TenantScope(
            principal="sp_manager",
            department="sp_branch",
            dimension="buyer_state",
            allowed_values=["SP"],
        ),
    ),
}


class PrincipalRegistry:
    def __init__(self, principals: dict[str, Principal] | None = None):
        self._principals = dict(principals or DEFAULT_PRINCIPALS)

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
                "scope": p.scope.model_dump(),
            }
            for p in self._principals.values()
        ]

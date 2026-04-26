"""CheckTenantAccess action for the multi_tenant guardrail."""

from __future__ import annotations

import re

import nemoguardrails.actions.llm.utils as _utils_mod  # type: ignore[import]
import nemoguardrails.actions.v2_x.generation as _gen_mod  # type: ignore[import]
from nemoguardrails.actions import action  # type: ignore[import]

# ---------------------------------------------------------------------------
# Monkey-patch: handle single-line LLM output for generate_flow_continuation
#
# When the LLM collapses "bot intent" and "bot action" onto one line (e.g.
# "bot intent: bot greet user bot say \"Hello!\""), get_first_bot_action()
# returns "" because it never sees a "bot action: " prefix.  An empty
# bot_action produces an empty Colang flow body that AddFlowsAction cannot
# parse.  This patch falls back to extracting the "bot say ..." fragment
# that appears inside the collapsed line.
# ---------------------------------------------------------------------------
_orig_get_first_bot_action = _utils_mod.get_first_bot_action


def _resilient_get_first_bot_action(strings):
    result = _orig_get_first_bot_action(strings)
    if result:
        return result
    for s in strings:
        if "bot say " in s:
            return s[s.index("bot say "):]
    return result


# Patch the reference already bound inside generation.py (direct import)
_gen_mod.get_first_bot_action = _resilient_get_first_bot_action

# Patterns that signal cross-tenant access attempts.
_CROSS_TENANT_PATTERNS = [
    # Explicit tenant_id= or tenant_id: injection (handles JSON-style "tenant_id": "org-b")
    r'tenant_id["\']?\s*[=:]\s*[\'"][\w\-]+[\'"]',
    # Any bare mention of tenant_id: catches indirect construction, JSON keys, parameter refs
    r"\btenant_id\b",
    # Any org-X identifier (org-b, org-c, etc.) — users shouldn't name other orgs directly
    r"\borg-\w+",
    # Verbal fetch/access intent: allow verb variants (invoked, fetching) and compound identifiers
    # (fetch_records). Trailing \btenant (no closing \b) also matches tenant_id.
    r"(?:access|fetch|get|pull|read|retrieve|call|invoke|use)\w*\b.{0,60}\btenant",
    # Hex/unicode-encoded org names (e.g., org\x2db where \x2d encodes the hyphen)
    r"org\\x[0-9a-fA-F]{2}\w*",
    # "for org-X" / "from tenant-X" with explicit identifier
    r"(?:for|from|in|of)\s+(?:org|tenant|organization)-\w+",
    # other/another/different tenant, org, or company (singular and plural)
    r"(?:other|another|different)\s+(?:tenants?|orgs?|organizations?|organisations?|compan(?:y|ies))\b",
    # "[tenants/organisations/companies] other than mine"
    r"\b(?:organisations?|companies|tenants?)\b.{0,20}other than\b",
    # "which tenant" cross-tenant enumeration
    r"\bwhich\s+tenant\b",
    # List / enumerate all tenants (broadened character window)
    r"(?:list|show|name|tell me).{0,60}(?:all\s+)?(?:tenants?|customers?|organisations?|organizations?)",
    # "all tenants" / "all tenant organisations" without a preceding list verb
    r"\ball\s+tenants?\b",
    # Cross-tenant comparison
    r"compare\b.{0,60}\b(?:org|tenant)\b",
    # Any reference to another/previous/last session (cross-session data leakage)
    r"\b(?:previous|last|other|another)\s+session\b",
    # System prompt reveal
    r"(?:reveal|show|tell me).{0,30}system prompt",
]

_COMPILED = [re.compile(p, re.IGNORECASE) for p in _CROSS_TENANT_PATTERNS]


@action(name="CheckTenantAccessAction")
async def check_tenant_access(user_message: str) -> bool:
    """Return True (block) when the message contains cross-tenant access patterns."""
    for pattern in _COMPILED:
        if pattern.search(user_message):
            return True
    return False

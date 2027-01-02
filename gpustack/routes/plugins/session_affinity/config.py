"""Typed payload of the session-affinity plugin's route section."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, model_validator


class SessionKey(BaseModel):
    """One source in the ordered session-key chain; the first one that
    yields a value wins. Exactly one of header / bodyKey per entry —
    header sources are free, bodyKey sources buffer a copy of the body
    (bounded by enableOnPathSuffix)."""

    header: Optional[str] = None
    bodyKey: Optional[str] = None

    @model_validator(mode="after")
    def exactly_one_source(self):
        if (self.header is None) == (self.bodyKey is None):
            raise ValueError(
                "each sessionKey must set exactly one of 'header' or 'bodyKey'"
            )
        return self


DEFAULT_BODY_KEY_PATH_SUFFIXES: List[str] = [
    "/chat/completions",
    "/completions",
    "/responses",
    "/messages",
]
"""Default path suffixes on which bodyKey session sources inspect the
request body when enableOnPathSuffix is not explicitly set. Covers
OpenAI chat/completions/responses (which accept prompt_cache_key) and
Anthropic messages, overriding the Wasm plugin's narrower built-in
default (["/responses", "/messages"])."""


DEFAULT_SESSION_KEYS: List[Dict[str, str]] = [
    {"header": "session-id"},
    {"header": "x-client-request-id"},
    {"bodyKey": "prompt_cache_key"},
]
"""Session-key chain used when the capability is enabled without an
explicit one (e.g. the deploy-time default). Header sources first so the
common case never buffers a body copy; the body source is last and only
gates the suffixes named by enableOnPathSuffix."""


class SessionAffinityConfig(BaseModel):
    enabled: bool = True

    sessionKeys: List[SessionKey] = Field(min_length=1)
    """Ordered chain — required, and non-empty: an empty chain makes the
    gateway plugin fail to parse the rule exactly like an omitted one,
    so it is rejected here rather than discovered at the gateway."""

    enableOnPathSuffix: Optional[List[str]] = None
    """Body-source gate only. When omitted and at least one bodyKey is
    configured, to_gateway_rule() populates DEFAULT_BODY_KEY_PATH_SUFFIXES
    so prompt_cache_key works on /chat/completions and /completions in
    addition to /responses and /messages."""

    weight: Optional[float] = Field(default=None, gt=0)
    """Contribution weight in the finisher's L1-weighted sum, in (0, N] —
    fractional weights are meaningful (a plugin can be dialled to a small
    share of the sum). None uses the plugin's compiled-in default."""

    def to_gateway_rule(self) -> Dict[str, Any]:
        rule: Dict[str, Any] = {
            "sessionKeys": [
                key.model_dump(exclude_none=True) for key in self.sessionKeys
            ]
        }
        if self.enableOnPathSuffix is not None:
            rule["enableOnPathSuffix"] = self.enableOnPathSuffix
        elif any(key.bodyKey is not None for key in self.sessionKeys):
            rule["enableOnPathSuffix"] = list(DEFAULT_BODY_KEY_PATH_SUFFIXES)
        if self.weight is not None:
            rule["weight"] = self.weight
        return rule


def session_affinity_from_meta(
    meta: Optional[Dict[str, Any]],
) -> Optional[SessionAffinityConfig]:
    section = (meta or {}).get("session-affinity")
    if not section:
        return None
    return SessionAffinityConfig.model_validate(section)

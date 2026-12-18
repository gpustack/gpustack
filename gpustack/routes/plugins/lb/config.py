"""Typed payload of the LB route plugin's policy section.

This is the server-side schema of what rides in
``PUT /model-routes/{id}`` under ``plugins.lb`` and is stored verbatim
in ``ModelRoute.meta["lb"]`` (see lb/plugin.py). Field names and nesting
follow the gateway plugin's config contract (extensions/gpustack-lb in
gpustack-higress-plugins): everything here is handed to the CR config
as-is, so a name drift between the two sides is a silent behavior gap —
keep them in step.
"""

from typing import Any, ClassVar, Dict, List, Optional, Set

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from gpustack.schemas.model_routes import lb_group_name_pattern

# Capability plugin names as they appear in the gateway framework
# (gpustack-lb-least-load, gpustack-lb-session-affinity, the enterprise
# gpustack-lb-prefix-affinity). The name is open, not an enum: the
# enterprise plugin ships separately and this server must accept it.
lb_capability_name_pattern = r'^[a-z][a-z0-9\-]*$'


class LBHealthConfig(BaseModel):
    """Health windows. All optional — an absent knob means the gateway
    plugin's compiled-in default."""

    fail_open: Optional[bool] = Field(default=None)
    unhealthy_threshold: Optional[int] = Field(default=None, ge=1)
    cooldown_ms: Optional[int] = Field(default=None, ge=1)
    ramp_ms: Optional[int] = Field(default=None, ge=1)

    def to_gateway(self) -> Dict[str, Any]:
        # Gateway field names are lowerCamel; only include knobs that
        # were actually set — an absent key keeps the plugin's
        # compiled-in default, and an explicit null is not the same
        # contract.
        dump = self.model_dump(exclude_none=True)
        return {
            camel: dump.pop(snake)
            for camel, snake in (
                ("failOpen", "fail_open"),
                ("unhealthyThreshold", "unhealthy_threshold"),
                ("cooldownMs", "cooldown_ms"),
                ("rampMs", "ramp_ms"),
            )
            if snake in dump
        }


class LBRejectConfig(BaseModel):
    status: int = Field(default=503, ge=400, le=599)
    message: str = Field(default="no healthy model instance available", max_length=255)


class LBGroupHeaderMatch(BaseModel):
    """One header condition on a group. Exactly one of exact / prefix,
    mirroring the gateway plugin's own check: both set is ambiguous,
    neither set matches nothing."""

    # Strict: an unknown key is refused, not dropped. A misspelled condition
    # left behind would render as an empty match -- a catch-all.
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=256)
    exact: Optional[str] = None
    prefix: Optional[str] = None

    @model_validator(mode="after")
    def exactly_one_matcher(self):
        has_exact = self.exact not in (None, "")
        has_prefix = self.prefix not in (None, "")
        if has_exact == has_prefix:
            raise ValueError("exactly one of exact / prefix must be set")
        return self

    def to_gateway(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"name": self.name}
        if self.exact:
            out["exact"] = self.exact
        else:
            # The plugin strips a trailing '*' itself; the writer's value
            # is passed verbatim rather than second-guessed here.
            out["prefix"] = self.prefix
        return out


class LBGroupBounds(BaseModel):
    """A ``{min, max}`` pair with either side allowed to stay open: the
    shape the plugin reads for every condition it bounds (bytes, estimated
    tokens). ``_label`` names the stored key in error messages."""

    model_config = ConfigDict(extra="forbid")

    _label: ClassVar[str] = "bounds"

    min: Optional[int] = Field(default=None, ge=0)
    max: Optional[int] = Field(default=None, ge=0)

    @model_validator(mode="after")
    def min_not_above_max(self):
        # At least one bound: an empty pair renders no condition, and the
        # group left behind would be an empty match -- a catch-all.
        if self.min is None and self.max is None:
            raise ValueError(f"{self._label} needs min or max")
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError(f"{self._label}.min must not be greater than max")
        return self

    def to_gateway(self) -> Dict[str, Any]:
        return self.model_dump(exclude_none=True)


class LBGroupContextLength(LBGroupBounds):
    """Request body length bounds in bytes. A bound with no measurement
    available never matches, so the request stays on the full pool."""

    _label = "context_length"


class LBGroupContextTokens(LBGroupBounds):
    """Bounds on the request's ESTIMATED prompt token count (a real BPE
    over the request text, measured by the gateway's proxy router and
    published in the request context). A request the router did not
    measure matches neither bound."""

    _label = "context_tokens"


class LBGroupMatch(BaseModel):
    """A group's conditions, AND-ed together. An empty match is a
    catch-all that narrows every request to the group's members."""

    model_config = ConfigDict(extra="forbid")

    headers: List[LBGroupHeaderMatch] = Field(default_factory=list)
    # Declared only so that a definition carrying it is refused by name
    # (see `no_model_condition`) instead of being silently dropped as an
    # unknown key.
    model: Optional[str] = Field(default=None, max_length=256)
    context_length: Optional[LBGroupContextLength] = None
    context_tokens: Optional[LBGroupContextTokens] = None
    # Strict: pydantic's lax mode reads "yes" / "on" as True, and False is a
    # real condition -- a coerced value would silently move traffic.
    has_image: Optional[bool] = Field(default=None, strict=True)
    """Whether the request carries image content parts. ``False`` is a real
    condition (\"this pool has no vision\"), not \"unset\"."""

    @field_validator("model")
    @classmethod
    def no_model_condition(cls, value):
        # The plugin contract has a request-model condition, but a route
        # serves one model name, so a group keyed on it has no scenario to
        # serve; refusing it keeps the stored definitions to what the form
        # can show and edit.
        if value is not None:
            raise ValueError(
                "group match.model is not supported; match on headers, "
                "context_length, context_tokens or has_image"
            )
        return value

    @model_validator(mode="after")
    def one_size_condition(self):
        # The plugin evaluates a group that sets both on bytes only and
        # drops the token bounds with a warning; refuse it here so a saved
        # condition is never one the gateway silently ignores.
        if self.context_length is not None and self.context_tokens is not None:
            raise ValueError("set at most one of context_length / context_tokens")
        return self

    def to_gateway(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        if self.headers:
            out["headers"] = [h.to_gateway() for h in self.headers]
        if self.context_length is not None:
            bounds = self.context_length.to_gateway()
            if bounds:
                out["contextLength"] = bounds
        if self.context_tokens is not None:
            bounds = self.context_tokens.to_gateway()
            if bounds:
                out["contextTokens"] = bounds
        if self.has_image is not None:
            out["hasImage"] = self.has_image
        return out


class LBGroupConfig(BaseModel):
    """A named matcher: the group narrows to the targets whose ``groups``
    list its name. The name is the selector — there is no separate field —
    so it follows the same shape rule as the target-side names."""

    # Strict like the match: a key misplaced one level up (``matches``,
    # ``headers``) must be refused, not dropped into a catch-all group.
    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=lb_group_name_pattern)
    match: LBGroupMatch = Field(default_factory=LBGroupMatch)

    def to_gateway(self) -> Dict[str, Any]:
        return {"name": self.name, "match": self.match.to_gateway()}


class LBPolicyConfig(BaseModel):
    enabled: bool = True
    """Row presence stores the configuration; ``enabled`` is the switch
    that lets a route keep its LB settings while temporarily falling
    back to plain weighted-cluster routing."""

    health: LBHealthConfig = Field(default_factory=LBHealthConfig)
    reject: LBRejectConfig = Field(default_factory=LBRejectConfig)
    max_body_bytes: Optional[int] = Field(default=None, ge=1)
    """Body buffer ceiling shared by the lb plugin and any body-reading
    capability plugin; they must be configured together."""

    max_reselections: Optional[int] = Field(default=None, ge=0, le=100)
    """How many times a failing request may be moved to a DIFFERENT
    main-tier target before it is answered. A re-selection count, not a
    retry count: the plugin never dispatches the same cluster twice, so the
    effective number is also bounded by the tier's size.

    Unset means the reconciler's adaptive default: the main tier's cluster
    count minus one when the route has no fallback tier (every transient
    failure — a scale-up race, a dying endpoint — re-selects to a healthy
    peer invisibly instead of surfacing the 503 to the client), and 0 when
    it does (configuring a fallback tier means the first failure goes
    straight to it, not through the main pool). An explicit 0 disables
    main-tier re-selection either way. Read by the plugin's context role, so
    it rides the matchRule (to_gateway_rule)."""

    fallback_max_reselections: Optional[int] = Field(default=None, ge=0, le=100)
    """The same budget for the fallback tier, counted independently of
    the main tier: entering the fallback tier is not a re-selection of the
    main tier, and spending the main budget never decides whether a
    fallback target is reached. Unset renders 0, which makes the fallback
    tier's first target the whole attempt."""

    groups: Optional[List[LBGroupConfig]] = Field(default=None)
    """Route-level group definitions, in first-match order. A target joins a
    group by listing its name (``ModelRouteTarget.groups``). The reconciler
    renders only the groups some target actually lists — an unreferenced
    definition selects nothing and is dropped with a warning."""

    @field_validator("groups")
    @classmethod
    def group_names_unique(cls, v):
        if v is None:
            return v
        seen: Set[str] = set()
        for group in v:
            if group.name in seen:
                raise ValueError(f"duplicate LB group name: {group.name}")
            seen.add(group.name)
        return v

    def group_names(self) -> Set[str]:
        return {group.name for group in self.groups or []}

    def to_gateway_rule(
        self,
        keep_groups: Optional[Set[str]] = None,
        default_max_reselections: int = 0,
    ) -> Dict[str, Any]:
        """The policy knobs for a route's matchRule config — health
        windows (only the ones actually set; an absent key keeps the
        plugin's compiled-in default), the reject response, the shared
        body-buffer ceiling, the two re-selection budgets, and the group
        definitions. ``default_max_reselections`` is what an unset
        ``max_reselections`` renders as — the reconciler passes the
        adaptive default computed from the route's candidates; every other
        caller wants 0. The fallback budget has no adaptive default.
        Rendered into the
        per-route rule by the reconciler (a Higress matchRule config
        overrides the CR's defaultConfig), so each route's ``plugins.lb``
        knobs take effect on that route alone. The shared state backend is
        deliberately not here: redis is deployment-level only
        (``--redis-url`` / GPUSTACK_REDIS_URL, rendered onto both
        gateway CRs by lb/gateway.py), because the plugin requires it
        on both roles at once and a per-route override cannot satisfy
        that. ``mode`` is role-level, never per-route.

        ``keep_groups`` narrows the rendered definitions to the names in
        the set; None renders all of them. The caller passes the names the
        rendered candidates actually list, so a definition nothing joins
        never reaches the plugin."""
        config: Dict[str, Any] = {}
        health = self.health.to_gateway()
        if health:
            config["health"] = health
        config["reject"] = self.reject.model_dump()
        if self.max_body_bytes is not None:
            config["maxBodyBytes"] = self.max_body_bytes
        # Always written, 0 included: the budgets decide routing, and a
        # route's stored policy is what the UI shows -- omitting the default
        # would leave the rule to the plugin's compiled-in value instead.
        # Unset takes the caller's default (the reconciler's adaptive one),
        # never the plugin's compiled-in value: what a route runs must be
        # readable off its rendered rule.
        config["maxReselections"] = (
            self.max_reselections
            if self.max_reselections is not None
            else default_max_reselections
        )
        config["fallbackMaxReselections"] = self.fallback_max_reselections or 0
        if self.groups:
            groups = [
                group.to_gateway()
                for group in self.groups
                if keep_groups is None or group.name in keep_groups
            ]
            if groups:
                config["groups"] = groups
        return config


def lb_policy_from_meta(meta: Optional[Dict[str, Any]]) -> Optional["LBPolicyConfig"]:
    """The policy out of ``ModelRoute.meta["lb"]``, or None when the
    route carries no LB section. Lives here (config) rather than the
    plugin module so the reconciler can import it without a cycle."""
    section = (meta or {}).get("lb")
    if not section:
        return None
    return LBPolicyConfig.model_validate(section)


# The context role keeps the pre-plugin model-mapper CR name (in-place
# upgrade: same CR, new module and role); the reconciler and the
# gateway entries share this one definition.
LB_CONTEXT_CR_NAME = "gpustack-model-mapper"

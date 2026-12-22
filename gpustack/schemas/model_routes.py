import re
from enum import Enum
from typing import ClassVar, Optional, Dict, Any, List, Set
from pydantic import (
    BaseModel,
    Field as PydanticField,
    field_validator,
    model_validator,
)
from sqlmodel import (
    Field,
    Relationship,
    Column,
    SQLModel,
    Integer,
    ForeignKey,
    JSON,
)

from typing import TYPE_CHECKING
from gpustack.mixins import BaseModelMixin
from gpustack.schemas.common import (
    DatabaseId,
    ListParams,
    PaginatedList,
    PublicFields,
    ItemList,
)
from gpustack.schemas.principals import _platform_principal_id, PrincipalType

if TYPE_CHECKING:
    from gpustack.schemas.models import Model
    from gpustack.schemas.model_provider import ModelProvider


# Route names intentionally exclude `/` — the dispatch parser
# (`ModelRouteService.resolve_route_targets`) splits the inbound
# `model` string on the first `/` to separate the owner's ``name``
# (k8s-style identifier) from the raw route name. Allowing `/` inside
# route names would create irresolvable ambiguity (e.g. literal route
# "a/b" in platform Org vs. route "b" in Org with ``name="a"``). `:`
# IS allowed — LoRA child routes use the form `<base>:<lora>`, which
# is unambiguous since the owner-prefix split happens before `:` is
# ever consulted.
name_pattern = r'^[A-Za-z](?:[A-Za-z0-9_\-\.:]*[A-Za-z0-9])?$'


def validate_model_route_name(name: str, field_name: str = "name") -> str:
    """Validate a raw route name before adding an optional owner prefix."""
    if not isinstance(name, str):
        raise ValueError(f"{field_name} must be a string")
    if not re.fullmatch(name_pattern, name):
        raise ValueError(
            f"{field_name} must start with a letter, "
            "end with a letter or number, and contain only letters, numbers, "
            "hyphens, underscores, dots, or colons"
        )
    return name


def effective_route_name(
    route_name: str,
    owner_name: Optional[str],
    is_platform_org: bool,
) -> str:
    """The model name clients see and gateways route on.

    The platform Org keeps unprefixed names (backward compat — existing
    clients calling `model: "qwen3-0.6b"` keep working). Other Orgs get
    an owner-name prefix (`org1/qwen3-0.6b`) so two Orgs can use the
    same route name without colliding in Higress's AI proxy match
    rules.

    Format follows the OpenAI / HuggingFace / OpenRouter convention
    (`namespace/model`); the owner's ``name`` column is constrained to
    `^[a-z](?:[a-z0-9\\-]*[a-z0-9])?$` and route names exclude `/` (see
    ``name_pattern``) so the joined string parses unambiguously.
    """
    if is_platform_org or not owner_name:
        return route_name
    return f"{owner_name}/{route_name}"


class AccessPolicyEnum(str, Enum):
    PUBLIC = "public"
    AUTHED = "authed"
    # Per-principal grants (user / org / group) via
    # ``model_route_principals``. The single "specific grants" policy:
    #
    #   * "specific users": grants are USER-kind rows. The OSS UI keeps
    #     its user-only picker and the ``/access`` endpoint writes this
    #     policy — for a USER grant the visibility view behaves exactly
    #     like the released ``allowed_users`` policy it replaces.
    #   * Org / group grants for the multi-tenant tier, managed via
    #     ``/principals``.
    #
    # Also serves as the "team-private" scope: a new route in a
    # non-platform Org defaults to ALLOWED_PRINCIPALS with its owning
    # Org auto-granted (see ``create_model_route``), so the route is
    # visible to that Org's members and the grant is editable like any
    # other principal grant.
    ALLOWED_PRINCIPALS = "allowed_principals"

    @classmethod
    def _missing_(cls, value):
        # Back-compat for the released v2.1.x OSS API, which used
        # ``allowed_users`` as a distinct policy. It is folded into
        # ALLOWED_PRINCIPALS (a USER-kind grant resolves identically)
        # and stored rows were converted by the multi-tenancy
        # migration, so the only place the legacy string can still
        # appear is an older API client's request body — accept and
        # coerce it instead of 422-ing.
        if value == "allowed_users":
            return cls.ALLOWED_PRINCIPALS
        return None


class TargetStateEnum(str, Enum):
    ACTIVE = "active"
    UNAVAILABLE = "unavailable"


class FallbackStatusEnum(str, Enum):
    ERROR_400 = "4xx"
    ERROR_500 = "5xx"


# An LB group name is one routing identity used from two sides — the route's
# group definitions (``meta["lb"]["groups"][].name``) and its targets'
# membership (``ModelRouteTarget.groups``) — so both validate against this
# one pattern: lowercase DNS-label style, 1-63 characters, letter-first.
lb_group_name_pattern = r'^[a-z][a-z0-9\-]{0,62}$'


class ModelRouteTargetUpdate(SQLModel):
    overridden_model_name: Optional[str] = Field(default=None, nullable=True)
    weight: int = Field(default=0, nullable=False, ge=0)
    model_id: Optional[int] = Field(
        default=None,
        sa_column=Column(
            Integer,
            ForeignKey(
                "models.id",
                ondelete="CASCADE",
            ),
            nullable=True,
        ),
    )
    provider_id: Optional[int] = Field(
        default=None,
        sa_column=Column(
            Integer,
            ForeignKey(
                "model_providers.id",
                ondelete="CASCADE",
            ),
            nullable=True,
        ),
    )
    # LB base-capability knobs. max_running_requests is deploy-level
    # (one value per instance of the target): the engine's max_num_seqs
    # is a start argument, not a metric, so it cannot be collected.
    # None means no concurrency filtering — the default and recommended
    # behavior.
    max_running_requests: Optional[int] = Field(default=None, nullable=True)

    @field_validator("max_running_requests", mode="before")
    def validate_max_running_requests(cls, v):
        if v is None:
            return v
        if not isinstance(v, int):
            raise ValueError("max_running_requests must be an integer")
        if v < 0:
            raise ValueError("max_running_requests must not be negative")
        return v

    # LB target grouping: the route-level group names this target belongs
    # to. Whether a name is actually defined is checked at render time
    # against the route's ``meta["lb"]["groups"]`` — the two are edited
    # independently, so a column-level check could only ever be stale.
    # None and [] both mean "in no group".
    groups: Optional[List[str]] = Field(
        default=None,
        sa_column=Column(JSON, nullable=True),
    )

    @field_validator("groups", mode="before")
    def validate_groups(cls, v):
        if v is None:
            return v
        if isinstance(v, (str, bytes)) or not isinstance(v, (list, tuple, set)):
            raise ValueError("groups must be an array of group names")
        names: List[str] = []
        for name in v:
            if not isinstance(name, str):
                raise ValueError("groups entries must be strings")
            # fullmatch, not match: ``$`` also stops before a trailing
            # newline, and the plugin compares a name by exact string.
            if not re.fullmatch(lb_group_name_pattern, name):
                raise ValueError(
                    f"Invalid group name {name!r}: use 1-63 lowercase "
                    "alphanumerics or '-', starting with a letter"
                )
            if name not in names:
                names.append(name)
        return names

    @model_validator(mode="before")
    @classmethod
    def _accept_legacy_provider_model_name(cls, data):
        # Accept the pre-v2.2.0 ``provider_model_name`` key as a
        # deprecated alias for ``overridden_model_name``. Conflicting
        # values on both keys are rejected to avoid silent picking.
        if not isinstance(data, dict) or "provider_model_name" not in data:
            return data
        legacy = data.pop("provider_model_name")
        if "overridden_model_name" in data:
            canonical = data["overridden_model_name"]
            if canonical != legacy:
                raise ValueError(
                    "Got both 'overridden_model_name' and the legacy alias "
                    "'provider_model_name' with different values. Drop "
                    "'provider_model_name' (deprecated) and send only "
                    "'overridden_model_name'."
                )
        else:
            data["overridden_model_name"] = legacy
        return data

    @field_validator("overridden_model_name", mode="before")
    def validate_overridden_model_name(cls, v):
        if v is None:
            return v
        if not isinstance(v, str):
            raise ValueError("overridden_model_name must be a string")
        return v

    @model_validator(mode="after")
    def check_provider_or_model(self):
        both_set = self.provider_id is not None and self.model_id is not None
        both_none = self.provider_id is None and self.model_id is None

        if both_none:
            raise ValueError("Either provider_id or model_id must be provided.")
        if both_set:
            raise ValueError("Only one of provider_id or model_id can be provided.")
        if self.provider_id is not None and self.overridden_model_name is None:
            raise ValueError(
                "overridden_model_name must be provided when provider_id is set."
            )
        if self.provider_id is not None and not self.overridden_model_name.strip():
            raise ValueError(
                "overridden_model_name must not be empty or blank when provider_id is set."
            )
        # Local-model targets only accept overridden_model_name shaped like
        # "<base_model_name>:<lora_name>". The full base-prefix check lives in
        # the service layer (lora_route_name_for); schema only enforces shape.
        if self.model_id is not None and self.overridden_model_name is not None:
            validate_model_route_name(
                self.overridden_model_name,
                "overridden_model_name for a local-model target",
            )
            if ":" not in self.overridden_model_name:
                raise ValueError(
                    "overridden_model_name for a local-model target must be of the "
                    "form '<base_model_name>:<lora_name>'."
                )
        return self


class ModelRouteTargetCreate(ModelRouteTargetUpdate):
    fallback_status_codes: Optional[List[str]] = Field(
        default=None,
        sa_column=Column(
            JSON,
            nullable=True,
        ),
    )

    @field_validator("fallback_status_codes", mode="before")
    def validate_fallback_status_codes(cls, v):
        if v is None:
            return v
        deduped: Set[str] = set(v)
        for status in deduped:
            if status not in [
                FallbackStatusEnum.ERROR_400,
                FallbackStatusEnum.ERROR_500,
            ]:
                raise ValueError(f"Invalid fallback status code: {status}")
        return list(deduped)


class ModelRouteTargetBase(ModelRouteTargetCreate):
    name: str = Field(nullable=False)
    route_name: str = Field(nullable=False)
    route_id: int = Field(
        sa_column=Column(
            Integer,
            ForeignKey(
                "model_routes.id",
                ondelete="CASCADE",
            ),
            nullable=False,
        )
    )
    state: TargetStateEnum = Field(default=TargetStateEnum.ACTIVE, nullable=False)

    @field_validator("route_name", mode="before")
    def validate_route_name(cls, v):
        return validate_model_route_name(v, "route_name")


class ModelRouteTarget(ModelRouteTargetBase, BaseModelMixin, table=True):
    __tablename__: ClassVar[str] = "model_route_targets"
    id: Optional[int] = Field(default=None, primary_key=True)
    model_route: "ModelRoute" = Relationship(
        back_populates="route_targets",
        sa_relationship_kwargs={"lazy": "noload"},
    )
    provider: Optional["ModelProvider"] = Relationship(
        back_populates="model_route_targets",
        sa_relationship_kwargs={"lazy": "noload"},
    )
    model: Optional["Model"] = Relationship(
        back_populates="model_route_targets",
        sa_relationship_kwargs={"lazy": "noload"},
    )


class ModelRouteTargetPublic(ModelRouteTargetBase, PublicFields):
    # Route-plugin response sections; see ModelRoutePublic.plugins.
    plugins: Optional[Dict[str, Any]] = None


ModelRouteTargetsPublic = PaginatedList[ModelRouteTargetPublic]


class ModelRouteTargetListParams(ListParams):
    route_id: Optional[DatabaseId] = None
    route_name: Optional[str] = None
    model_id: Optional[DatabaseId] = None
    provider_id: Optional[DatabaseId] = None
    sortable_fields: ClassVar[List[str]] = [
        "id",
        "created_at",
        "updated_at",
        "name",
        "weight",
        "state",
    ]


class ModelRouteTargetUpdateItem(ModelRouteTargetCreate):
    id: Optional[int] = None
    # Route-plugin payload sections, same contract as
    # ``ModelRouteUpdate.plugins``. Not persisted on the target row.
    plugins: Optional[Dict[str, Any]] = Field(default=None, nullable=True)


# Body of the single-target PUT endpoint. ``ModelRouteTargetUpdate``
# itself is in the ModelRouteTarget table's inheritance chain, so the
# plugin-section field lives on this request-only subclass instead of
# becoming a column.
class ModelRouteTargetUpdateWithPlugins(ModelRouteTargetUpdate):
    plugins: Optional[Dict[str, Any]] = Field(default=None, nullable=True)


class ModelRouteUpdateBase(SQLModel):
    name: str = Field(nullable=False)
    description: Optional[str] = Field(default=None, nullable=True)
    categories: List[str] = Field(sa_type=JSON, default=[])
    meta: Optional[Dict[str, Any]] = Field(sa_type=JSON, default={})
    generic_proxy: Optional[bool] = Field(default=False)

    @field_validator("categories", mode="before")
    def validate_categories(cls, v):
        if v is None:
            return v
        for category in v:
            if category not in [
                "llm",
                "embedding",
                "image",
                "video",
                "reranker",
                "speech_to_text",
                "text_to_speech",
                "decision",
                "unknown",
            ]:
                raise ValueError(f"Invalid category: {category}")
        return v


class ModelRouteUpdate(ModelRouteUpdateBase):
    targets: Optional[List[ModelRouteTargetUpdateItem]] = Field(
        default=None, nullable=True
    )
    # Route-plugin payload sections: ``{plugin_name: section}``, each
    # dispatched to the registered plugin's CRUD hooks. Not persisted on
    # the route row — plugins own their storage. Absent means "no plugin
    # was touched"; an explicit null section means "clear", per plugin.
    plugins: Optional[Dict[str, Any]] = Field(default=None, nullable=True)

    # Name validation lives on the write path only. Read-side classes
    # (``ModelRouteBase`` and descendants — ``ModelRoute``, ``MyModel``,
    # ``ModelRoutePublic``) skip it so the server-side enrichment in
    # ``_apply_effective_name_to_my_models`` can surface
    # ``<owner-name>/<name>`` without tripping the no-slash rule that
    # only ever applied to user-supplied input.
    @model_validator(mode="after")
    def validate_name(self):
        validate_model_route_name(self.name)
        return self


class ModelRouteCreate(ModelRouteUpdate):
    pass


class ModelRouteBase(ModelRouteUpdateBase):
    # NULL for hand-created routes.
    created_model_id: Optional[int] = Field(default=None, nullable=True)
    targets: int = Field(default=0, nullable=False, ge=0)
    ready_targets: int = Field(default=0, nullable=False, ge=0)
    access_policy: AccessPolicyEnum = Field(default=AccessPolicyEnum.AUTHED)
    owner_principal_id: int = Field(
        default_factory=_platform_principal_id,
        foreign_key="principals.id",
        nullable=False,
    )


class ModelRoute(ModelRouteBase, BaseModelMixin, table=True):
    __tablename__: ClassVar[str] = "model_routes"
    id: Optional[int] = Field(default=None, primary_key=True)

    route_targets: List[ModelRouteTarget] = Relationship(
        back_populates="model_route",
        sa_relationship_kwargs={"cascade": "delete", "lazy": "noload"},
    )

    models: List["Model"] = Relationship(
        back_populates="model_routes",
        link_model=ModelRouteTarget,
        sa_relationship_kwargs={
            "lazy": "noload",
            "overlaps": "route_targets,model_route,model",
        },
    )


class ModelRoutePublic(ModelRouteBase, PublicFields):
    @field_validator("categories", mode="before")
    @classmethod
    def _normalize_categories(cls, v):
        return [] if v is None else v

    # The model name clients should send in their request body. Equals
    # `name` for the platform Org (backward compat); for other Orgs it
    # is `<owner-name>/<name>`. Frontends currently derive this
    # themselves via `effectiveRouteName(name, org)` since they have
    # the owning Org row in hand from a separate fetch — the field is
    # reserved here so a future server-side enrichment can populate it
    # without breaking consumers.
    effective_name: Optional[str] = None
    # Route-plugin response sections, filled by the read-path
    # enrichment from each registered plugin. Detail only — the list
    # carries just the hoisted ``lb_mode`` badge.
    plugins: Optional[Dict[str, Any]] = None
    # What the route's targets currently add up to on the gateway:
    # weighted (business split) / scoring (capability policies) /
    # invalid (mixed — LB refused to render). None when the route has
    # neither weights nor capability policies: plain round-robin has
    # nothing to report. Hoisted to the top level because every list
    # row wants it and nothing else from the plugin sections.
    lb_mode: Optional[str] = None


ModelRoutesPublic = PaginatedList[ModelRoutePublic]


class ModelRouteListParams(ListParams):
    sortable_fields: ClassVar[List[str]] = [
        "id",
        "created_at",
        "updated_at",
        "name",
        "targets",
        "ready_targets",
    ]


class SetFallbackTargetInput(BaseModel):
    fallback_status_codes: Optional[List[str]] = Field(
        default=None,
        sa_column=Column(
            JSON,
            nullable=True,
        ),
    )

    @field_validator("fallback_status_codes", mode="before")
    def validate_fallback_status_codes(cls, v):
        if v is None:
            return v
        deduped: Set[FallbackStatusEnum] = set(v)
        for status in deduped:
            if status not in [
                FallbackStatusEnum.ERROR_400,
                FallbackStatusEnum.ERROR_500,
            ]:
                raise ValueError(f"Invalid fallback status code: {status}")
        # An empty list is the same declaration as no codes at all, and
        # the rest of the code reads it that way (``bool(...)``). Return
        # None so the clearing path treats it identically instead of
        # storing a falsy-but-present value.
        if not deduped:
            return None
        return list(deduped)


class ModelUserAccess(BaseModel):
    id: int
    # More custom fields can be added here, e.g., quota, rate_limit, etc.


class ModelPrincipalRef(BaseModel):
    principal_type: PrincipalType
    principal_id: int


class ModelPrincipalAccess(ModelPrincipalRef):
    # Stable name + optional human label from the joined principals row,
    # so the client can render a grant without a second round trip.
    principal_name: Optional[str] = None
    principal_display_name: Optional[str] = None


class ModelAuthorizationUpdate(BaseModel):
    access_policy: Optional[AccessPolicyEnum] = None
    # ``principals``, when provided, replaces the route's ENTIRE grant
    # set (any kind — user / org / group) with exactly this list. This is
    # the unified surface; an empty list clears all grants.
    principals: Optional[List[ModelPrincipalRef]] = None
    # ``users`` is the deprecated, released (v2.1.x) per-user surface: it
    # replaces only the route's USER-kind grants, leaving org / group
    # grants alone. Ignored when ``principals`` is provided. ``None`` for
    # both means "don't touch grants" (e.g. a plain policy switch).
    # Marked deprecated in the schema (no runtime warning — it's read on
    # every request) to steer clients toward ``principals``.
    users: Optional[List[ModelUserAccess]] = PydanticField(
        default=None, json_schema_extra={"deprecated": True}
    )


class ModelUserAccessExtended(ModelUserAccess):
    username: Optional[str] = None
    full_name: Optional[str] = None
    avatar_url: Optional[str] = None
    # More user fields can be added here. e.g. quota, rate_limit, etc.


class ModelAuthorizationList(ItemList[ModelUserAccessExtended]):
    # Deprecated USER-only subset, kept for released (v2.1.x) clients.
    # Prefer ``principals`` (the full grant set). Schema-only deprecation
    # marker — no runtime warning, since it's read on every response.
    items: List[ModelUserAccessExtended] = PydanticField(
        default_factory=list, json_schema_extra={"deprecated": True}
    )
    # The route's current access_policy is returned alongside the
    # grants list so a single GET refreshes both halves of the
    # Access Settings dialog (some clients open it from a stale list
    # snapshot where the row's policy may not reflect the latest
    # save).
    access_policy: Optional[AccessPolicyEnum] = None
    # Full grant set (any kind), the unified view going forward.
    principals: Optional[List[ModelPrincipalAccess]] = None


class MyModel(ModelRouteBase, BaseModelMixin, table=True):
    __tablename__ = 'non_admin_user_models'
    __mapper_args__ = {'primary_key': ["pid"]}
    pid: str
    id: int
    user_id: int = Field(default=0)
    # Records which principal granted this (user, route) row visibility.
    # NULL on PUBLIC/AUTHED rows (not principal-mediated). The kind is
    # stored as plain text — see ``model_user_after_create_view_stmt``
    # for why it isn't the ``principaltype`` enum. Server-side only;
    # not surfaced via ``MyModelPublic``.
    via_principal_id: Optional[int] = None
    via_principal_kind: Optional[str] = None


class MyModelPublic(ModelRoutePublic):
    pass

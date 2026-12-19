import asyncio
import httpx
import logging
import hashlib
from urllib.parse import urlparse, urlsplit
from typing import List, Dict, Any, Optional, Union
from datetime import datetime, timezone
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload
from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import TypeAdapter, ValidationError
from gpustack import envs
from gpustack.utils import network
from gpustack.schemas.model_provider import (
    ANTHROPIC_API_VERSION,
    BaseProviderConfig,
    ClaudeConfig,
    MaskedAPIToken,
    ModelProvider,
    ModelProviderCreate,
    ModelProviderUpdate,
    ModelProviderPublic,
    ModelProvidersPublic,
    ModelProviderListParams,
    ProviderConfigType,
    ProviderModelsInput,
    ModelProviderTypeEnum,
    TypesafeConfig,
    TestDecisionModelInput,
    TestProviderModelInput,
    TestProviderModelResult,
    ProviderModel,
    OpenAIConfig,
    V1_MODELS_URI,
    get_openai_output_token_limit,
    requires_qwen_thinking,
)
from gpustack.routes.plugins.decision_service.providers import (
    DECISION_PROVIDER_TYPES,
    assert_routes_accept_decision_contract,
    is_decision_config,
    provider_target_route_ids,
    refresh_routes_decision_image_input,
)
from gpustack.routes.plugins.decision_service.plugin import (
    decision_referencing_route_ids,
)
from gpustack.routes.plugins.capability_policy import CapabilityPolicy
from gpustack.schemas.models import CategoryEnum
from gpustack.schemas.model_routes import ModelRoute, ModelRouteTarget
from gpustack.api.streaming import tenant_streaming
from gpustack.api.exceptions import (
    AlreadyExistsException,
    BadRequestException,
    InternalServerErrorException,
    NotFoundException,
    InvalidException,
)
from gpustack.api.tenant import (
    assert_resource_visible,
    tenant_list_conditions,
)
from gpustack.schemas.principals import platform_principal_id
from gpustack.server.db import async_session
from gpustack.server.deps import SessionDep, TenantContextDep
from openai.types import Model as OAIModel
from openai.pagination import SyncPage

router = APIRouter()
logger = logging.getLogger(__name__)
_PROVIDER_CONFIG_ADAPTER = TypeAdapter(ProviderConfigType)


def _normalize_destination_url(url: Optional[str]) -> Any:
    """Normalize a URL into a canonical comparison key for credential binding.

    Scheme, host (IDNA-normalized to match what httpx dials), and default ports
    (80/443) are canonicalized so formatting-only edits remain idempotent,
    while any change to scheme, userinfo, host, port, path (including semicolon
    parameters), query, or fragment produces a distinct key. URLs containing
    ASCII control characters or rejected by ``httpx.URL`` fall back to the raw
    string so they never alias a clean URL.
    """
    if url is None:
        return None
    if any(ch in url for ch in "\t\r\n"):
        return url
    stripped = url.strip()
    if not stripped:
        return ""
    parsed = urlsplit(stripped)
    scheme = parsed.scheme.lower()
    if not scheme or not parsed.hostname:
        return stripped
    try:
        port = parsed.port
    except ValueError:
        return stripped
    try:
        httpx_url = httpx.URL(stripped)
        hostname = httpx_url.raw_host.decode("ascii").lower()
    except (httpx.InvalidURL, UnicodeDecodeError):
        return stripped
    if not hostname:
        return stripped
    if (scheme == "http" and port == 80) or (scheme == "https" and port == 443):
        port = None
    return (
        scheme,
        parsed.username,
        parsed.password,
        httpx_url.userinfo,
        hostname,
        port,
        parsed.path.rstrip("/"),
        parsed.query,
        parsed.fragment,
    )


def _coerce_provider_config(config: Any) -> Optional[BaseProviderConfig]:
    if config is None:
        return None
    if isinstance(config, BaseProviderConfig):
        return config
    if isinstance(config, dict):
        try:
            return _PROVIDER_CONFIG_ADAPTER.validate_python(config)
        except ValidationError:
            return None
    return None


def _provider_credential_destination(
    config: BaseProviderConfig, proxy_url: Optional[str]
) -> Dict[str, Any]:
    """Return the normalized outbound destination bound to a provider's tokens."""
    chat_base, chat_uri = config.get_chat_url()
    model_base, model_uri = config.get_model_url()
    raw_custom_url = None
    if isinstance(config, OpenAIConfig):
        raw_custom_url = (
            config.openaiCustomUrl
            if config.openaiCustomUrl is not None
            else f"{config.get_base_url()}/v1"
        )
    elif isinstance(config, ClaudeConfig):
        raw_custom_url = (
            config.claudeCustomUrl
            if config.claudeCustomUrl is not None
            else config.get_base_url()
        )
    return {
        "type": config.type,
        "base_url": _normalize_destination_url(config.get_base_url()),
        "chat_url": (
            _normalize_destination_url(chat_base),
            chat_uri.rstrip("/") if isinstance(chat_uri, str) else chat_uri,
        ),
        "model_url": (
            _normalize_destination_url(model_base),
            model_uri.rstrip("/") if isinstance(model_uri, str) else model_uri,
        ),
        "custom_url": _normalize_destination_url(raw_custom_url),
        "proxy_url": _normalize_destination_url(proxy_url),
        "cloudflare_account_id": getattr(config, "cloudflareAccountId", None),
        "extra": dict(config.model_extra or {}),
    }


def _assert_stored_token_destination_unchanged(
    *,
    stored_config: Any,
    stored_proxy_url: Optional[str],
    target_config: Any,
    target_proxy_url: Optional[str],
) -> None:
    """Reject reusing stored masked tokens with a different endpoint or proxy.

    Provider API tokens are write-only (reads return SHA-256 hashes only).
    Binding stored tokens to the configured destination prevents a caller
    without the plaintext secret from retargeting requests or proxying them
    through an attacker-controlled host.
    """
    resolved_stored = _coerce_provider_config(stored_config)
    resolved_target = _coerce_provider_config(target_config)
    if resolved_stored is None or resolved_target is None:
        raise InvalidException(
            message=(
                "Cannot reuse stored API tokens when changing provider type, "
                "endpoint, or proxy URL; provide explicit API tokens instead"
            )
        )
    if _provider_credential_destination(
        resolved_stored, stored_proxy_url
    ) != _provider_credential_destination(resolved_target, target_proxy_url):
        raise InvalidException(
            message=(
                "Cannot reuse stored API tokens with a different provider type, "
                "endpoint, or proxy URL; provide explicit API tokens instead"
            )
        )


def _assert_stored_tokens_not_retargeted(
    *,
    stored_tokens: Optional[List[str]],
    stored_config: Any,
    stored_proxy_url: Optional[str],
    incoming_tokens: Optional[List[MaskedAPIToken]],
    target_config: Any,
    target_proxy_url: Optional[str],
    omitted_retains_stored: bool,
) -> None:
    if not stored_tokens:
        return
    if incoming_tokens is None:
        retains = omitted_retains_stored
    else:
        retains = any(token.hash is not None for token in incoming_tokens)
    if retains:
        _assert_stored_token_destination_unchanged(
            stored_config=stored_config,
            stored_proxy_url=stored_proxy_url,
            target_config=target_config,
            target_proxy_url=target_proxy_url,
        )


def _resolve_provider_request_token(
    provider: ModelProvider,
    provider_id: int,
    input: ProviderModelsInput,
    *,
    config: BaseProviderConfig,
    proxy_url: Optional[str],
    require_token: bool,
) -> Optional[str]:
    """Resolve the API token for a provider-scoped probe/test request.

    When falling back to ``provider.api_tokens[0]``, enforce that neither the
    provider destination nor the proxy URL differs from the stored provider.
    """
    if require_token:
        if input.api_token:
            return input.api_token
        if not provider.api_tokens:
            raise InvalidException(
                message=(
                    f"provider {provider.name} id: {provider_id} "
                    "has no API tokens configured"
                )
            )
        stored_token = provider.api_tokens[0]
    else:
        if input.api_token is not None:
            return input.api_token
        stored_token = provider.api_tokens[0] if provider.api_tokens else None
        if not stored_token:
            return None

    _assert_stored_token_destination_unchanged(
        stored_config=provider.config,
        stored_proxy_url=provider.proxy_url,
        target_config=config,
        target_proxy_url=proxy_url,
    )
    return stored_token


def _is_provider_default_endpoint(config, endpoint: Optional[str]) -> bool:
    """Whether ``endpoint`` is exactly the config class's own hosted default.

    The hosted defaults (`_public_endpoint` + `_default_schema`) are constants
    this server ships, not values the caller chose, so they are outside what
    the egress gate protects against and must keep working out of the box
    once the gate is on -- an operator should not have to allowlist
    api.typesafe.ai to test a decision config that never named a custom
    endpoint. The match is on the full origin (scheme, host, port): a
    caller-supplied URL on the same host but a different scheme or port is
    not the default and stays subject to the gate.
    """
    default_host = getattr(config, "_public_endpoint", None)
    if not default_host or not endpoint:
        return False
    default_scheme = getattr(config, "_default_schema", "https") or "https"
    parsed = urlparse(endpoint)
    if parsed.scheme != default_scheme:
        return False
    if (parsed.hostname or "").lower() != default_host.lower():
        return False
    default_port = {"http": 80, "https": 443}[default_scheme]
    return parsed.port is None or parsed.port == default_port


async def _assert_provider_egress_allowed(
    endpoint: Optional[str], proxy_url: Optional[str] = None
) -> None:
    """Reject caller-supplied URLs the deployment has gated off.

    ``PROVIDER_TEST_EGRESS_ALLOWLIST`` is the gate: once non-empty it is the
    whole rule -- a base URL (and, when the request carries one, the proxy
    URL) that does not use an allowed scheme, or whose host matches no name
    entry and resolves to any address outside the CIDR entries, is refused
    before any connection is opened. A base URL that equals the config
    class's hosted default is not caller-supplied and is passed in as None
    by the callers. Errors name the hostname only: the URL itself may embed
    credentials in its userinfo, which has no place in a response.

    Resolving the host here and letting httpx resolve it again is still a
    DNS-rebinding window -- the address checked is not the address dialed.
    Closing that would mean pinning the verified address into the connection
    (at the cost of TLS SNI/certificate handling), which this gate does not
    attempt; it raises the bar for probing, it is not an airlock. Proxies
    configured through the environment are the operator's own and are not
    checked.
    """
    allowlist = envs.PROVIDER_TEST_EGRESS_ALLOWLIST
    if not allowlist:
        return
    targets = [
        ("provider base URL", endpoint, ("http", "https")),
        ("proxy URL", proxy_url, network.PROXY_URL_SCHEMES),
    ]
    for kind, url, schemes in targets:
        if url is None:
            continue
        parsed = urlparse(url)
        if parsed.scheme not in schemes or not parsed.hostname:
            raise InvalidException(
                message=(f"{kind} is empty or not a URL of an allowed scheme")
            )
        hostname = parsed.hostname
        # httpx normalizes the host through IDNA before dialing (faß.example
        # becomes xn--fa-hia.example), while getaddrinfo would encode it
        # differently (fass.example) -- validate the name the client will
        # actually dial, so the two never disagree. The raw host comes from
        # re-parsing the full URL: rebuilding it from parsed.hostname would
        # drop the brackets of an IPv6 literal and fail to parse.
        hostname = httpx.URL(url).raw_host.decode("ascii")
        disallowed = await asyncio.to_thread(
            network.egress_disallowed_address, hostname, allowlist
        )
        if disallowed == network.EGRESS_HOST_UNRESOLVED:
            raise InvalidException(
                message=(
                    f"{kind} host {hostname!r} could not be resolved for verification "
                    "against GPUSTACK_PROVIDER_TEST_EGRESS_ALLOWLIST"
                )
            )
        if disallowed is not None:
            raise InvalidException(
                message=(
                    f"{kind} host {hostname!r} resolves to {disallowed}, which is "
                    "outside GPUSTACK_PROVIDER_TEST_EGRESS_ALLOWLIST"
                )
            )


@router.get("", response_model=ModelProvidersPublic, response_model_exclude_none=True)
async def get_model_providers(
    ctx: TenantContextDep,
    params: ModelProviderListParams = Depends(),
    name: str = None,
    search: str = None,
):
    fuzzy_fields = {}
    if search:
        fuzzy_fields = {"name": search}

    fields = {'deleted_at': None}
    if name:
        fields = {"name": name}

    extra_conditions = list(tenant_list_conditions(ctx, ModelProvider))

    if params.watch:
        return StreamingResponse(
            tenant_streaming(
                ModelProvider,
                ctx,
                fields=fields,
                fuzzy_fields=fuzzy_fields,
            ),
            media_type="text/event-stream",
        )

    async with async_session() as session:
        provider_list = await ModelProvider.paginated_by_query(
            session=session,
            fields=fields,
            fuzzy_fields=fuzzy_fields,
            extra_conditions=extra_conditions,
            page=params.page,
            per_page=params.perPage,
            order_by=params.order_by,
        )
        provider_list.items = [
            ModelProvider._convert_to_public_class(provider)
            for provider in provider_list.items
        ]

    return provider_list


# Config fields that replace get_base_url()'s hosted default, in the order
# they are checked. A 400 naming the field tells the operator which value to
# fix: a stored bad row blocks every later update to that provider.
_ENDPOINT_FIELD_LABELS = (
    ("openaiCustomUrl", "openaiCustomUrl"),
    ("claudeCustomUrl", "claudeCustomUrl"),
    ("azureServiceUrl", "azureServiceUrl"),
    ("difyApiUrl", "difyApiUrl"),
    ("doubaoDomain", "doubaoDomain"),
    ("qwenDomain", "qwenDomain"),
    ("tritonDomain", "tritonDomain"),
    ("ollamaServerHost", "ollamaServerHost/ollamaServerPort"),
    ("endpoint", "endpoint"),
)


def _endpoint_field_label(config) -> str:
    for field, label in _ENDPOINT_FIELD_LABELS:
        if getattr(config, field, None):
            return label
    return "provider URL"


def validate_provider(provider: Union[ModelProviderCreate, ModelProviderUpdate]):
    if provider.config is not None and len(provider.config.model_extra or {}) > 0:
        raise InvalidException(
            message=f"fields {', '.join(provider.config.model_extra.keys())} are not allowed in {provider.config.type.value} config"
        )
    try:
        provider.config.check_required_fields()
    except ValueError as e:
        raise InvalidException(message=f"{e}")

    # Decision services fail over their keys inside the wasm plugin, not
    # through ai-proxy's failover config, so they never need an llm model
    # for the multi-token requirement.
    if len(provider.api_tokens or []) > 1 and not is_decision_config(provider.config):
        llm_model = next(
            (model for model in provider.models or [] if model.category == "llm"),
            None,
        )
        if not llm_model:
            raise InvalidException(
                message="At least one llm model is required when api_tokens has more than 1 token for failover"
            )
    if len(provider.models or []) == 0:
        raise InvalidException(message="At least one model is required for a provider")

    # provider_registry() renders its registry from config.get_base_url() and
    # provider_proxy() from proxy_url, so a value either would decline is
    # refused here rather than written and then skipped on every pass. Parsing
    # the base URL covers every provider type, not only the OpenAI custom URL.
    try:
        if (
            isinstance(provider.config, OpenAIConfig)
            and provider.config.openaiCustomUrl
        ):
            # get_base_url() reduces openaiCustomUrl to scheme://netloc, which
            # would drop a query or fragment before it is checked, while the
            # raw value is written into the ai-proxy plugin config verbatim.
            network.parse_provider_url(
                provider.config.openaiCustomUrl, "openaiCustomUrl"
            )
        base_url = provider.config.get_base_url()
        if base_url is not None:
            network.parse_provider_url(base_url, _endpoint_field_label(provider.config))
        if provider.proxy_url:
            network.parse_provider_url(
                provider.proxy_url,
                "proxy_url",
                network.PROXY_URL_SCHEMES,
                allow_credentials=True,
            )
    except ValueError as e:
        raise InvalidException(message=f"{e}")
    if isinstance(provider.config, OpenAIConfig) and provider.config.openaiCustomUrl:
        parsed_url = urlparse(provider.config.openaiCustomUrl)
        if parsed_url.path.rstrip("/") == "":
            raise InvalidException(
                message="openaiCustomUrl must include a path, e.g. http://my-openai.com/v1"
            )


def parse_api_tokens(
    existing_tokens: List[str], api_tokens: List[MaskedAPIToken]
) -> List[str]:
    target_tokens = []
    hashed_token_dict = {
        hashlib.sha256(token.encode()).hexdigest(): token for token in existing_tokens
    }
    for index, api_token in enumerate(api_tokens):
        token_value = api_token.input
        if api_token.hash is not None:
            token_value = hashed_token_dict.get(api_token.hash)
        if not token_value or not token_value.strip():
            raise InvalidException(
                message=f"API token at index {index} is invalid, empty, or does not match any existing token"
            )
        target_tokens.append(token_value)
    return target_tokens


@router.post(
    "",
    response_model=ModelProviderPublic,
    response_model_exclude_none=True,
)
async def create_model_provider(
    session: SessionDep, ctx: TenantContextDep, input: ModelProviderCreate
):
    # Every provider belongs to one Org. Admin in "All" mode (no
    # current principal) falls back to the platform Org so the row has
    # a concrete owner — provider does not carry a NULL-owner Global
    # notion (unlike Instance Template / Inference Backend).
    target_org_id = ctx.current_principal_id or platform_principal_id()

    # Provider names are unique within their owning Org.
    existing = await ModelProvider.one_by_fields(
        session,
        {
            'deleted_at': None,
            "name": input.name,
            "owner_principal_id": target_org_id,
        },
    )
    if existing:
        raise AlreadyExistsException(
            message=f"Model provider with name '{input.name}' already exists."
        )
    validate_provider(input)
    input_dict = input.model_dump(exclude={"api_tokens", "clone_from_id"})
    existing_tokens = []
    if input.clone_from_id is not None:
        clone_from = await ModelProvider.one_by_id(
            session=session,
            id=input.clone_from_id,
        )
        if not clone_from or clone_from.deleted_at is not None:
            raise NotFoundException(
                message=f"provider {input.clone_from_id} to clone from not found"
            )
        assert_resource_visible(
            ctx,
            clone_from,
            not_found_message=f"provider {input.clone_from_id} to clone from not found",
        )
        existing_tokens = clone_from.api_tokens or []
        _assert_stored_tokens_not_retargeted(
            stored_tokens=existing_tokens,
            stored_config=clone_from.config,
            stored_proxy_url=clone_from.proxy_url,
            incoming_tokens=input.api_tokens,
            target_config=input.config,
            target_proxy_url=input.proxy_url,
            omitted_retains_stored=False,
        )
    input_dict["api_tokens"] = parse_api_tokens(
        existing_tokens=existing_tokens, api_tokens=input.api_tokens or []
    )
    input_dict["owner_principal_id"] = target_org_id
    try:
        created = await ModelProvider.create(session=session, source=input_dict)
        return ModelProvider._convert_to_public_class(created)
    except Exception as e:
        raise InternalServerErrorException(
            message=f"Failed to create provider {input.name}: {e}"
        )


@router.get(
    "/{id}", response_model=ModelProviderPublic, response_model_exclude_none=True
)
async def get_model_provider(session: SessionDep, ctx: TenantContextDep, id: int):
    provider = await ModelProvider.one_by_id(session=session, id=id)
    assert_resource_visible(
        ctx,
        provider,
        not_found_message=f"provider {id} not found",
    )
    return ModelProvider._convert_to_public_class(provider)


def deleted_model_names(
    existing_models: List[ProviderModel],
    input_models: List[ProviderModel],
) -> List[str]:
    input_model_names = {model.name for model in input_models}
    deleted_names = [
        model.name for model in existing_models if model.name not in input_model_names
    ]
    return deleted_names


@router.put(
    "/{id}",
    response_model=ModelProviderPublic,
    response_model_exclude_none=True,
)
async def update_model_provider(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    input: ModelProviderUpdate,
):
    provider = await ModelProvider.one_by_id(session=session, id=id)
    assert_resource_visible(
        ctx,
        provider,
        not_found_message=f"provider {id} not found",
    )
    validate_provider(input)
    # The provider row is locked before its targets, the order documented on
    # ``_lock_route`` in routes/model_routes.py. Target writers hold the same
    # lock while they validate a target's model against the provider, so a
    # target cannot name a model this write removes once its targets are
    # deleted below. The commit ends the visibility read's transaction, so
    # the lock is the first statement of a new one.
    await session.commit()
    provider = await ModelProvider.one_by_id(
        session=session, id=id, for_update=True, refresh=True
    )
    if provider is None:
        raise NotFoundException(message=f"provider {id} not found")
    _assert_stored_tokens_not_retargeted(
        stored_tokens=provider.api_tokens,
        stored_config=provider.config,
        stored_proxy_url=provider.proxy_url,
        incoming_tokens=input.api_tokens,
        target_config=input.config,
        target_proxy_url=input.proxy_url,
        omitted_retains_stored=True,
    )
    # Rename check: if the caller is changing ``name``, make sure the
    # new name doesn't collide with another provider under the same
    # owner. The composite UNIQUE on the table would catch this at
    # commit time, but we surface a friendly 409 first.
    if input.name != provider.name:
        clash = await ModelProvider.one_by_fields(
            session,
            {
                'deleted_at': None,
                "name": input.name,
                "owner_principal_id": provider.owner_principal_id,
            },
        )
        if clash and clash.id != provider.id:
            raise AlreadyExistsException(
                message=f"Model provider with name '{input.name}' already exists."
            )
    deleted_models = deleted_model_names(provider.models or [], input.models or [])
    # A decision service is a legitimate inference target too (a passthrough
    # provider), so a provider may move onto or off the decision types while
    # targets reference it. The move changes the decision image spelling the
    # referencing routes publish, so they are refreshed once the write lands.
    was_decision = is_decision_config(provider.config)
    type_changes = is_decision_config(input.config) != was_decision
    # Collected before the write: removing models deletes their targets,
    # and a route that loses its last one is no longer found afterwards.
    route_ids = []
    if type_changes or deleted_models:
        route_ids = await provider_target_route_ids(session, id)
    if not was_decision and is_decision_config(input.config):
        # Target validation only runs on target writes: a route already
        # sharing this provider with an images-only decision deployment
        # must not gain an assets-only target by moving the provider. Only
        # routes with a target that survives this write's model removals
        # count: one losing its last target on the provider is not mixed
        # once the write lands.
        await assert_routes_accept_decision_contract(
            session,
            (
                route_ids
                if not deleted_models
                else await provider_target_route_ids(
                    session, id, dropping_model_names=deleted_models
                )
            ),
        )
    try:
        input_dict = input.model_dump(exclude={"api_tokens"})
        if input.api_tokens is not None:
            input_dict["api_tokens"] = parse_api_tokens(
                existing_tokens=provider.api_tokens or [],
                api_tokens=input.api_tokens or [],
            )
        if len(deleted_models) > 0:
            targets = await ModelRouteTarget.all_by_field(
                session=session, field="provider_id", value=id, for_update=True
            )
            for target in targets:
                if target.overridden_model_name in deleted_models:
                    await target.delete(session=session, auto_commit=False)
        await provider.update(
            session=session, source=input_dict, auto_commit=len(deleted_models) == 0
        )
        if len(deleted_models) > 0:
            await session.commit()
    except Exception as e:
        raise InternalServerErrorException(
            message=f"Failed to update provider {id}: {e}"
        )
    # Reloaded: ``update`` leaves the ORM ``config`` as the raw input dict,
    # which the decision predicate would read as non-decision -- both the
    # type-change check below and the route derivation (the same instance
    # through the identity map) need the hydrated config.
    updated_provider = await ModelProvider.one_by_id(
        session=session, id=id, refresh=True
    )
    # Serialized before the refresh: its rollback expires the instance, and
    # the response must describe the write that committed regardless.
    result = (
        ModelProvider._convert_to_public_class(updated_provider)
        if updated_provider is not None
        else None
    )
    # Either the spelling the provider serves changed, or the targets the
    # routes add up to did; both can move the declaration.
    if updated_provider is not None and (type_changes or deleted_models):
        await _refresh_routes_decision_image_input_best_effort(session, id, route_ids)
    return result


async def _refresh_routes_decision_image_input_best_effort(
    session: AsyncSession, provider_id: int, route_ids: List[int]
) -> None:
    """Refresh the routes' decision image declaration after a provider write
    has committed, without failing the request on a refresh error.

    The provider write is already durable when this runs: a DB error while
    re-deriving meta must not turn it into a 500, and the session must be
    rolled back so the caller's remaining work does not hit
    PendingRollbackError. The route reconcile re-runs the same derivation
    (route events and the periodic resync), so a missed refresh is
    repaired there.

    Args:
        session: Database session.
        provider_id: The provider whose routes are refreshed; for the log.
        route_ids: The routes to refresh.
    """
    try:
        await refresh_routes_decision_image_input(session, route_ids)
    except Exception:
        try:
            await session.rollback()
        except Exception:
            logger.exception(
                "Rollback failed while recovering the decision_image_input "
                "refresh for provider %s routes",
                provider_id,
            )
        logger.exception(
            "Failed to refresh decision_image_input for the routes of "
            "provider %s after the write; the reconcile will retry",
            provider_id,
        )


@router.delete(
    "/{id}",
)
async def delete_model_provider(session: SessionDep, ctx: TenantContextDep, id: int):
    existing = await ModelProvider.one_by_id(session=session, id=id)
    if not existing or existing.deleted_at is not None:
        raise NotFoundException(message=f"provider {id} not found")
    assert_resource_visible(
        ctx,
        existing,
        not_found_message=f"provider {id} not found",
    )
    # Ends the transaction of the visibility read, so on MySQL's REPEATABLE
    # READ the reference checks below read a snapshot taken after the locks,
    # which includes what a route write committed while this one waited.
    await session.commit()
    # The provider row is locked before the target rows the cascade deletes,
    # the order documented on ``_lock_route`` in routes/model_routes.py.
    existing = await ModelProvider.one_by_id(
        session=session, id=id, for_update=True, refresh=True
    )
    if not existing or existing.deleted_at is not None:
        raise NotFoundException(message=f"provider {id} not found")
    await ModelRouteTarget.all_by_field(
        session=session, field="provider_id", value=id, for_update=True
    )
    # Reloaded with the targets the cascade deletes once they are locked, so
    # a target another writer deleted before the lock is not deleted again.
    existing = await ModelProvider.one_by_id(
        session=session,
        id=id,
        for_update=True,
        options=[selectinload(ModelProvider.model_route_targets)],
        refresh=True,
    )
    # A decision-service provider pinned by a route's decision policy would
    # leave the route rendering a dangling providerId after deletion. The
    # row lock above serializes this check with the route-write path:
    # `_validate_provider_id` takes the same lock on the provider row, so a
    # concurrent route write cannot validate and store a new providerId
    # between the reference scan and the delete commit.
    if is_decision_config(existing.config):
        policies = await CapabilityPolicy.all_by_fields(
            # deleted_at: None matches every other policy read
            # (`policy_for_route`, `capability_sections`): a soft-deleted
            # row keeps its old providerId but no longer pins anything.
            session,
            fields={"capability": "decision-service", "deleted_at": None},
        )
        route_ids = decision_referencing_route_ids(policies, id)
        if route_ids:
            # CapabilityPolicy rows carry no owner column, so the route
            # lookup itself is scoped to the caller: a stale or foreign
            # policy can neither leak another Org's route names nor block
            # this delete. References the caller cannot see render inert
            # (the plugin strips an unresolvable providerId), so deleting
            # past them is safe.
            routes = await ModelRoute.all_by_fields(
                session,
                extra_conditions=[
                    ModelRoute.id.in_(route_ids),
                    *tenant_list_conditions(ctx, ModelRoute),
                ],
            )
            names = sorted(route.name for route in routes)
            if names:
                raise BadRequestException(
                    message=(
                        "Decision service provider is in use by route(s): "
                        + ", ".join(names)
                    )
                )
    # The cascade removes the provider's targets, so the routes to refresh
    # are collected first; a decision provider's routes drop their ``assets``
    # declaration (or fall back to a remaining deployment's) right here
    # rather than at their next write.
    decision_route_ids = (
        await provider_target_route_ids(session, id)
        if is_decision_config(existing.config)
        else []
    )
    try:
        await existing.delete(session=session)
    except Exception as e:
        raise InternalServerErrorException(
            message=f"Failed to delete provider {id}: {e}"
        )
    await _refresh_routes_decision_image_input_best_effort(
        session, id, decision_route_ids
    )


def get_model_name(model: Dict[str, Any]) -> Optional[str]:
    return model.get("id", model.get("name", None))


def _normalize_provider_model_id(
    provider_type: ModelProviderTypeEnum,
    model_id: Optional[str],
) -> Optional[str]:
    """Return the bare model identifier expected by inference and test-model.

    Gemini's ``/v1beta/openai/models`` endpoint prefixes each returned ``id``
    with ``models/`` (e.g. ``models/gemini-2.5-flash``), whereas both
    ``/v1beta/openai/chat/completions`` and ai-proxy's
    ``/{apiVersion}/models/{model}:generateContent`` path take the unprefixed
    model name.
    """
    if not isinstance(model_id, str):
        return None
    if provider_type == ModelProviderTypeEnum.GEMINI and model_id.startswith("models/"):
        model_id = model_id.removeprefix("models/")
    return model_id or None


categories_to_infer = [
    CategoryEnum.IMAGE,
    CategoryEnum.EMBEDDING,
    CategoryEnum.RERANKER,
]

category_values = {e.value for e in CategoryEnum}


def determine_model_category(
    provider_type: ModelProviderTypeEnum,
    model: Dict[str, Any],
) -> List[str]:
    if provider_type in DECISION_PROVIDER_TYPES:
        # Decision-engine versions (jev-latest, ...), not servable models:
        # the one category the UI filters the decision-model dropdowns by.
        return ["decision"]
    if provider_type == ModelProviderTypeEnum.DOUBAO:
        domain: str = model.get("domain", "").lower()
        if domain in category_values:
            return [domain]
    model_id: str = get_model_name(model) or ""
    model_name = model_id.rsplit("/", 1)[-1]

    for category_enum in categories_to_infer:
        if category_enum.value in model_name:
            return [category_enum.value]

    return [CategoryEnum.LLM.value]


class CustomOAIModel(OAIModel):
    categories: Optional[List[str]] = None


def _model_list(response: httpx.Response) -> List[Dict[str, Any]]:
    """The model array of a model-list response.

    A path that is not a model list often answers 200 anyway -- a gateway's UI,
    an error object, a bare array -- so a body that cannot be read as one counts
    as a failed candidate rather than a 500. Both the decode and the shape raise
    ``ValueError``, leaving the caller one thing to catch.

    OpenAI-compatible servers answer ``{"data": [...]}``; the Jev decision
    services answer ``{"models": [...]}`` (jevcompat SPEC) -- both are model
    lists, so both are accepted. Item shape differences do not matter here:
    ``get_model_name`` already reads ``id`` or ``name``.
    """
    content = response.json()
    if not isinstance(content, dict):
        raise ValueError(
            "expected a JSON object with a data or models array, got "
            f"{type(content).__name__}"
        )
    data = content.get("data")
    if isinstance(data, list):
        # An empty data array is an empty model list, not a missing key --
        # the models fallback must not turn it into someone else's list.
        return data
    models = content.get("models")
    if isinstance(models, list):
        return models
    raise ValueError(
        "expected a data or models array, got "
        f"{type(data if data is not None else models).__name__}"
    )


async def _first_model_list(
    client: httpx.AsyncClient,
    uris: List[str],
    headers: Dict[str, str],
    provider_type: ModelProviderTypeEnum,
) -> List[Dict[str, Any]]:
    """The model list from the first candidate path that has one.

    The first failure is the one reported, because that is the path the provider
    config points at -- any candidate after it is a guess at a different way of
    mounting the same API. A transport failure ends the walk instead of
    contributing to it: that is about the host, and another path on the same host
    cannot do better.
    """
    failure: Optional[Exception] = None
    failure_detail: Optional[str] = None
    for uri in uris:
        try:
            response = await client.get(url=uri, headers=headers, timeout=30)
            response.raise_for_status()
            return _model_list(response)
        except (httpx.HTTPStatusError, ValueError) as exc:
            detail = (
                f"{exc.response.status_code} {exc.response.text}"
                if isinstance(exc, httpx.HTTPStatusError)
                else f"{exc}"
            )
            if failure is None:
                failure, failure_detail = exc, detail
            logger.debug(
                f"Failed to get models from {provider_type} at {uri}: {detail}"
            )
        except httpx.RequestError as exc:
            raise InternalServerErrorException(
                message=f"Network error: {exc.__class__.__name__}: {exc}"
            ) from exc
    raise InvalidException(
        message=f"Failed to get models from {provider_type}: {failure_detail}"
    ) from failure


@router.post(
    "/get-models",
)
async def get_models_from_provider(
    input: ProviderModelsInput,
):
    if input.api_token is None or input.config is None:
        raise InvalidException(
            message="api_token and config are required to fetch models from provider"
        )

    result = SyncPage[CustomOAIModel](data=[], object="list")
    try:
        input.config.check_required_fields()
    except ValueError as e:
        logger.error(f"{e}")
        raise InvalidException(message=f"{e}")
    base_url, model_uri = input.config.get_model_url()
    if not base_url or not model_uri:
        logger.warning(
            f"provider type {input.config.type} not supported for fetching models"
        )
        return result
    await _assert_provider_egress_allowed(
        None if _is_provider_default_endpoint(input.config, base_url) else base_url,
        input.proxy_url,
    )

    model_uris = [model_uri]
    async with httpx.AsyncClient(
        base_url=base_url,
        proxy=input.proxy_url,
        trust_env=True,
    ) as client:
        headers = {}
        if input.config.type == ModelProviderTypeEnum.CLAUDE:
            headers["X-API-Key"] = input.api_token
            headers["anthropic-version"] = (
                getattr(input.config, "claudeVersion", None) or ANTHROPIC_API_VERSION
            )
            # An Anthropic-compatible endpoint behind a base path may mount its
            # whole API under that prefix, or only /v1/messages while the model
            # list stays at the root -- both shapes exist in the wild and the
            # config cannot tell them apart. The path the config derives is tried
            # first and the bare one only as a fallback, so the common case (they
            # are the same path, or the first one answers) is one request.
            if model_uri != V1_MODELS_URI:
                model_uris.append(V1_MODELS_URI)
        else:
            headers["Authorization"] = f"Bearer {input.api_token}"
        data = await _first_model_list(client, model_uris, headers, input.config.type)
    fallback_created = int(datetime.now(timezone.utc).timestamp())
    for item in data:
        if input.config.type == ModelProviderTypeEnum.DOUBAO:
            # Ark stamps a lifecycle status on every entry of its model
            # list ("Published", "Retiring", ...). Both of those still serve
            # requests -- "Retiring" is scheduled for deprecation, not gone --
            # so only statuses outside the serving window are hidden.
            status = item.get("status")
            if isinstance(status, str) and status:
                if status.lower() not in ("published", "retiring"):
                    continue
        model_id = _normalize_provider_model_id(input.config.type, get_model_name(item))
        if not model_id:
            continue
        categories = determine_model_category(input.config.type, item)
        model = CustomOAIModel(
            id=model_id,
            created=item.get("created") or fallback_created,
            object=item.get("object") or "model",
            owned_by=item.get("owned_by") or input.config.type.value,
            categories=categories,
        )
        result.data.append(model)
    return result


@router.post(
    "/{id}/get-models",
)
async def get_models_from_specific_provider(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    input: ProviderModelsInput,
):
    provider = await ModelProvider.one_by_id(session=session, id=id)
    if not provider or provider.deleted_at is not None:
        raise NotFoundException(message=f"provider {id} not found")
    assert_resource_visible(
        ctx,
        provider,
        not_found_message=f"provider {id} not found",
    )
    config = input.config or provider.config
    proxy_url = (
        input.proxy_url if 'proxy_url' in input.model_fields_set else provider.proxy_url
    )
    api_token = _resolve_provider_request_token(
        provider,
        id,
        input,
        config=config,
        proxy_url=proxy_url,
        require_token=True,
    )
    return await get_models_from_provider(
        ProviderModelsInput(
            api_token=api_token,
            config=config,
            proxy_url=proxy_url,
        )
    )


@router.post(
    "/test-model",
    response_model=TestProviderModelResult,
    response_model_exclude_none=True,
)
async def try_model_with_provider(
    input: TestProviderModelInput,
):
    if input.api_token is None or input.config is None:
        raise InvalidException(
            message="api_token and config are required to fetch models from provider"
        )

    endpoint, completion_url = input.config.get_chat_url()
    if not endpoint or not completion_url:
        raise InvalidException(
            message=f"provider type {input.config.type} does not support testing model accessibility"
        )
    await _assert_provider_egress_allowed(
        None if _is_provider_default_endpoint(input.config, endpoint) else endpoint,
        input.proxy_url,
    )
    max_output_token_dict = (
        {"max_tokens": 16}
        if input.config.type == ModelProviderTypeEnum.CLAUDE
        else get_openai_output_token_limit(input.config, input.model_name, 16)
    )
    data = {
        "model": input.model_name,
        "messages": [{"role": "user", "content": "Ping"}],
        **max_output_token_dict,
    }
    async with httpx.AsyncClient(
        base_url=f"{endpoint}",
        proxy=input.proxy_url,
        trust_env=True,
    ) as client:
        headers = input.config.get_chat_headers(input.api_token)
        for attempt in range(2):
            try:
                response = await client.post(
                    url=completion_url, json=data, headers=headers, timeout=60
                )
                response.raise_for_status()
                return TestProviderModelResult(
                    model_name=input.model_name,
                    accessible=True,
                )
            except httpx.HTTPStatusError as exc:
                if (
                    attempt == 0
                    and requires_qwen_thinking(
                        input.config.type, exc.response.status_code, exc.response.text
                    )
                    and "enable_thinking" not in data
                ):
                    # A thinking-only Qwen model (e.g. qwen3.7-max) rejects the
                    # parameterless ping -- DashScope defaults enable_thinking to
                    # False while the model requires True. Retry once with it
                    # explicit instead of failing the provider test.
                    data = {**data, "enable_thinking": True}
                    continue
                return TestProviderModelResult(
                    model_name=input.model_name,
                    accessible=False,
                    error_message=f"Provider API error: {exc.response.status_code} {exc.response.text}",
                )
            except httpx.RequestError as exc:
                raise InternalServerErrorException(
                    message=f"Network error: {exc.__class__.__name__}: {exc}"
                )


# The decision-service ping question: two synthetic candidates, so the
# service exercises the same model_selection path a route's request would
# take (criteria < 2 would be skipped by the plugin as not worth an opinion,
# and the same shape is what the service itself reasons over).
_DECISION_TEST_QUESTION = {
    "type": "choice",
    "instructions": (
        "This is a connectivity test sent by GPUStack. Pick either candidate."
    ),
    "criteria": {
        "candidate-a": "A synthetic candidate used only for testing.",
        "candidate-b": "Another synthetic candidate used only for testing.",
    },
}


async def _try_decision_model(
    config: TypesafeConfig,
    api_token: Optional[str],
    model_name: Optional[str],
    proxy_url: Optional[str],
) -> TestProviderModelResult:
    """Ping a Jev decision service through its real decision path.

    POSTs the service's own ``/v1/systemone`` endpoint a minimal
    model_selection question — the same call the gateway plugin makes per
    request — so a pass certifies endpoint, token and the decision path at
    once, strictly more than the ``/v1/models`` fetch the provider form
    uses. Any 2xx counts as a pass: the verdict body is the plugin's to
    consume, not ours. The request shape is the jevcompat wire contract:
    ``model`` (the decision-engine alias, omitted when neither the caller
    nor the provider config names one), ``state``, and the question under
    ``questions.model_selection``. The endpoint is the provider's custom
    base url or the TypeSafe hosted default.
    """
    endpoint, decision_url = config.get_chat_url()
    await _assert_provider_egress_allowed(
        None if _is_provider_default_endpoint(config, endpoint) else endpoint,
        proxy_url,
    )
    alias = model_name or config.model
    data: Dict[str, Any] = {
        "state": "GPUStack decision-service connectivity test.",
        "questions": {"model_selection": _DECISION_TEST_QUESTION},
    }
    if alias:
        data["model"] = alias
    headers = {}
    if api_token:
        headers["Authorization"] = f"Bearer {api_token}"
    # Never logs the token: the body is what a 400 "Invalid request" comes
    # down to, and the URL carries no secret either.
    logger.info(
        "testing decision service %s: POST %s body=%s",
        config.type.value,
        decision_url,
        data,
    )
    async with httpx.AsyncClient(
        base_url=f"{endpoint}",
        proxy=proxy_url,
        trust_env=True,
    ) as client:
        try:
            response = await client.post(
                url=decision_url, json=data, headers=headers, timeout=30
            )
            response.raise_for_status()
            # Reachable is not the same as usable: a proxy's HTML error
            # page answers 200 on some deployments, and a JSON body that is
            # an error envelope is a failed decision, not a verdict. A
            # JSON object without an error key is the minimum shape every
            # jevcompat verdict shares.
            try:
                verdict = response.json()
            except ValueError:
                return TestProviderModelResult(
                    model_name=model_name or config.model or "",
                    accessible=False,
                    error_message=(
                        "Decision service answered 2xx with a non-JSON "
                        f"body: {response.text[:200]!r}"
                    ),
                )
            if not isinstance(verdict, dict):
                return TestProviderModelResult(
                    model_name=model_name or config.model or "",
                    accessible=False,
                    error_message=(
                        "Decision service answered 2xx without a JSON "
                        f"object: {str(verdict)[:200]}"
                    ),
                )
            if "error" in verdict:
                return TestProviderModelResult(
                    model_name=model_name or config.model or "",
                    accessible=False,
                    error_message=(
                        "Decision service answered 2xx with an error "
                        f"envelope: {str(verdict)[:200]}"
                    ),
                )
            # The official ChoiceAnswer contract nests the verdict under
            # answers.<question> with choice, confidence and probabilities
            # all required -- anything else is reachable but not usable.
            answers = verdict.get("answers")
            answer = (
                answers.get("model_selection") if isinstance(answers, dict) else None
            )
            if not isinstance(answer, dict):
                return TestProviderModelResult(
                    model_name=model_name or config.model or "",
                    accessible=False,
                    error_message=(
                        "Decision service answered 2xx without a "
                        "model_selection answer: " + str(verdict)[:200]
                    ),
                )
            choice = answer.get("choice")
            if not isinstance(choice, str) or not choice.strip():
                return TestProviderModelResult(
                    model_name=model_name or config.model or "",
                    accessible=False,
                    error_message=(
                        "Decision service answered 2xx without a usable "
                        f"verdict (no choice): {str(verdict)[:200]}"
                    ),
                )
            confidence = answer.get("confidence")
            probabilities = answer.get("probabilities")
            if (
                not isinstance(confidence, (int, float))
                or not isinstance(probabilities, dict)
                or not probabilities
            ):
                return TestProviderModelResult(
                    model_name=model_name or config.model or "",
                    accessible=False,
                    error_message=(
                        "Decision service verdict is missing required "
                        "confidence/probabilities: " + str(verdict)[:200]
                    ),
                )
            return TestProviderModelResult(
                model_name=model_name or config.model or "",
                accessible=True,
            )
        except httpx.HTTPStatusError as exc:
            return TestProviderModelResult(
                model_name=model_name or config.model or "",
                accessible=False,
                # truncated: an HTML error page from a proxy in front of
                # the service can be arbitrarily large
                error_message=(
                    "Decision service error: "
                    f"{exc.response.status_code} {exc.response.text[:500]}"
                ),
            )
        except httpx.RequestError as exc:
            raise InternalServerErrorException(
                message=f"Network error: {exc.__class__.__name__}: {exc}"
            )


@router.post(
    "/test-decision-model",
    response_model=TestProviderModelResult,
    response_model_exclude_none=True,
)
async def try_decision_model_with_provider(
    input: TestDecisionModelInput,
):
    if input.config is None:
        raise InvalidException(message="config is required to test a decision service")
    if not is_decision_config(input.config):
        raise InvalidException(
            message=(
                f"provider type {input.config.type} is not a decision service "
                "(gpustack-lb-typesafe type)"
            )
        )
    return await _try_decision_model(
        input.config, input.api_token, input.model_name, input.proxy_url
    )


@router.post(
    "/{id}/test-decision-model",
    response_model=TestProviderModelResult,
    response_model_exclude_none=True,
)
async def try_decision_model_with_specific_provider(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    input: TestDecisionModelInput,
):
    provider = await ModelProvider.one_by_id(session=session, id=id)
    if not provider or provider.deleted_at is not None:
        raise NotFoundException(message=f"provider {id} not found")
    assert_resource_visible(
        ctx,
        provider,
        not_found_message=f"provider {id} not found",
    )
    if not is_decision_config(provider.config):
        raise InvalidException(
            message=(
                f"provider {provider.name} is not a decision service "
                "(gpustack-lb-typesafe type)"
            )
        )
    config = provider.config
    if input.config is not None:
        # an override that is not a decision config is a caller error, not
        # something to silently swap back for the stored config
        if not is_decision_config(input.config):
            raise InvalidException(
                message=(
                    f"provider type {input.config.type} is not a decision "
                    "service (gpustack-lb-typesafe type)"
                )
            )
        config = input.config
    proxy_url = (
        input.proxy_url if "proxy_url" in input.model_fields_set else provider.proxy_url
    )
    api_token = _resolve_provider_request_token(
        provider,
        id,
        input,
        config=config,
        proxy_url=proxy_url,
        require_token=False,
    )
    return await _try_decision_model(
        config,
        api_token,
        input.model_name,
        proxy_url,
    )


@router.post(
    "/{id}/test-model",
    response_model=TestProviderModelResult,
    response_model_exclude_none=True,
)
async def try_model_with_specific_provider(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    input: TestProviderModelInput,
):
    provider = await ModelProvider.one_by_id(session=session, id=id)
    if not provider or provider.deleted_at is not None:
        raise NotFoundException(message=f"provider {id} not found")
    assert_resource_visible(
        ctx,
        provider,
        not_found_message=f"provider {id} not found",
    )
    config = input.config or provider.config
    proxy_url = (
        input.proxy_url if 'proxy_url' in input.model_fields_set else provider.proxy_url
    )
    api_token = _resolve_provider_request_token(
        provider,
        id,
        input,
        config=config,
        proxy_url=proxy_url,
        require_token=True,
    )
    return await try_model_with_provider(
        TestProviderModelInput(
            api_token=api_token,
            config=config,
            proxy_url=proxy_url,
            model_name=input.model_name,
        )
    )

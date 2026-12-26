"""Where requests for a deployment without replicas go.

A deployment that scaled itself to zero keeps its place in its routes. As long
as none of its replicas can take requests, the gateway sends them to this Server
instead, under a service name that looks like one of the deployment's instances
(``model-<id>-0``). Everything the gateway does per instance -- authentication,
quotas, credentials, protocol conversion, usage records -- therefore applies to
them unchanged, and has been done by the time they arrive.

It takes the gateway a while to learn of a new entry. Until then it hands requests
for the deployment to the Server's own API like those for any model it does not
know. They authenticate there, and go to the gate as well, see
:class:`GateResponse`.

What becomes of such a request is up to a :class:`ColdStartGate`, which a plugin
provides. Without one nothing here has any effect: a deployment without replicas
has no upstream.
"""

import asyncio
import hmac
import logging
import re
from typing import (
    Any,
    Callable,
    Dict,
    List,
    NamedTuple,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    TypeVar,
)

import uvicorn
from starlette.datastructures import Headers
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from gpustack.api.auth import GATEWAY_ENTRY_TOKEN_HEADER
from gpustack.api.exceptions import OpenAIAPIException
from gpustack.config.config import Config, get_global_config
from gpustack.gateway.client import McpBridgeRegistry
from gpustack.gateway.client.networking_istio_io_v1alpha3_api import (
    ENVOY_RATELIMITED_HEADER,
    LB_REJECTION_HEADER,
    RETRY_ELSEWHERE_HEADER,
)
from gpustack.gateway.utils import (
    DestinationTupleList,
    model_entry_name,
    router_header_key,
)
from gpustack.observability.tracing import (
    PUBLIC_INFERENCE_PATHS,
    trace_inference_http,
)
from gpustack.schemas.config import GatewayModeEnum
from gpustack.schemas.model_routes import ModelRouteTarget
from gpustack.schemas.models import (
    Model,
    ScalingRunIntentEnum,
    ScalingStoppedByEnum,
    schedule_sets_floor,
)
from gpustack.utils.network import check_gateway_upstream, split_gateway_upstream

logger = logging.getLogger(__name__)

MODEL_STOPPED = "model_stopped"
SCHEDULED_OFF = "scheduled_off"
MODEL_ASLEEP = "model_asleep"

_MESSAGES = {
    MODEL_STOPPED: "The model was stopped. Start it to use it again.",
    SCHEDULED_OFF: "The model is stopped by its schedule at this time.",
    MODEL_ASLEEP: "The model was put to sleep. Wake it to use it again.",
}

GATEWAY_NOT_READY = "gateway_not_ready"

# The gateway names the upstream it chose in this form, see
# gpustack.gateway.utils.model_instance_prefix. No instance has the id 0.
_ENTRY_NAME = re.compile(r"model-(\d+)-0\.(?:static|dns)")

# What a caller must not decide about a request that did not come through an entry,
# and what describes the body before the Server read it.
_REPLACED_REQUEST_HEADERS = frozenset(
    {
        router_header_key.lower(),
        "x-higress-llm-model",
        "content-type",
        "content-length",
        "content-encoding",
        "transfer-encoding",
    }
)
# Tells the gateway what to make of an answer. Only an entry's route removes it.
_GATEWAY_ONLY_HEADERS = frozenset(
    {
        ENVOY_RATELIMITED_HEADER.lower(),
        LB_REJECTION_HEADER.lower(),
        RETRY_ELSEWHERE_HEADER.lower(),
    }
)

# For how long a Server that ends goes on answering, so that the gateway gets the
# same answer when it asks once more. Its retries are over by then.
ANSWERING_SECONDS = 1

_Pair = TypeVar("_Pair", bound=Tuple)


class Caller(NamedTuple):
    """Who asks for what, of a request that only the Server's own API admitted."""

    route_id: Optional[int]
    user_id: Optional[int]
    api_key_id: Optional[int]


CALLER_KEY = "gpustack.cold_start_caller"


class ColdStartGate(Protocol):
    """Decides what happens to requests nobody can serve yet."""

    def prepares(self, model: Model) -> bool:
        """Whether the deployment may ever need the entry.

        Its upstream is registered for that long, so that the gateway knows it
        before the first route points at it.
        """

    def covers(self, model: Model) -> bool:
        """Whether requests for the deployment go to the entry right now."""

    def entry_address(self) -> Optional[str]:
        """Where entries lead, None for the Servers themselves.

        It is ``host:port``, or several of them with IP addresses, separated by
        commas.

        Whatever answers there has to do so for as long as the address is given.
        The Servers go on taking requests that arrive through an entry: the
        gateway learns of another address only after a while.
        """
        return None

    async def limits(self, caller: "Caller") -> bool:
        """Whether a quota or a rate limit may apply to a caller's requests.

        Only the gateway enforces those. What cannot be ruled out applies.
        """

    async def handle(
        self, model_id: int, scope: Scope, receive: Receive, send: Send
    ) -> None:
        """Answer one request that was admitted.

        A request the gateway has not admitted itself has a :class:`Caller` in its
        scope, under ``CALLER_KEY``. It must start nothing once a limit applies.
        """

    async def stop(self) -> None:
        """Answer the requests that wait, and turn away those that still arrive.

        The Server ends. It returns once no request is left that waits, and does
        not wait for those an engine works on. It may be asked more than once.
        """


_gate: Optional[ColdStartGate] = None


def install_gate(gate: Optional[ColdStartGate]) -> None:
    """Set the gate of this process; None takes it away."""
    global _gate
    _gate = gate


async def stop_gate(
    http_server: uvicorn.Server, stop_listening: Callable[[], None]
) -> None:
    """Have the gate answer what it holds, before everything is cancelled.

    A cancelled request is answered 500, which tells neither the client nor the
    gateway that it may be sent again.

    Args:
        http_server: Where the requests arrive.
        stop_listening: Has it close its port, and does not wait for that.
    """
    # A gate of a plugin may not know of this.
    stop = getattr(_gate, "stop", None)
    if stop is None:
        return
    # The HTTP server goes on listening until then. A gateway that knows no other
    # Server would otherwise report a failed connection.
    await asyncio.gather(stop(), asyncio.sleep(ANSWERING_SECONDS))
    stop_listening()
    # From then on the gateway cannot connect, and asks another Server by itself.
    while http_server.started and any(s.is_serving() for s in http_server.servers):
        await asyncio.sleep(0.02)
    # For requests that arrived in the meantime.
    await stop()


def gate_installed() -> bool:
    return _gate is not None


def covers(model: Optional[Model]) -> bool:
    return _gate is not None and model is not None and _gate.covers(model)


def takes_over(model: Optional[Model]) -> bool:
    """Whether a request the Server's own API has admitted goes to the gate."""
    config = get_global_config()
    return (
        covers(model)
        and config is not None
        and config.gateway_mode != GatewayModeEnum.disabled
    )


async def is_limited(caller: Caller) -> bool:
    """Whether a limit that only the gateway enforces may apply to a request."""
    try:
        return await _gate.limits(caller)
    except Exception as e:
        logger.warning("Cannot read the limits of a request: %s", type(e).__name__)
        return True


def prepares(model: Optional[Model]) -> bool:
    return _gate is not None and model is not None and _gate.prepares(model)


def entry_registry(model_id: int, cfg: Optional[Config] = None) -> McpBridgeRegistry:
    """The upstream of a deployment nobody serves, named after the deployment.

    It leads back to the Servers unless the gate names another address. Only the
    address differs then, so that the routes stay as they are.
    """
    from gpustack.gateway import get_gpustack_higress_registry, mcp_registry_port

    registry = get_gpustack_higress_registry(cfg or get_global_config())
    changes: Dict[str, Any] = {"name": model_entry_name(model_id)}
    # A gate of a plugin may not know of this question.
    address = getattr(_gate, "entry_address", lambda: None)()
    if address:
        try:
            check_gateway_upstream(address)
        except ValueError as e:
            # The Servers take the requests of every entry.
            logger.error("Cannot lead waiting requests to %r: %s", address, e)
            address = None
    if address:
        names, port = split_gateway_upstream(address)
        if names:
            changes.update(type="dns", domain=names, port=port)
        else:
            changes.update(type="static", domain=address, port=mcp_registry_port)
    return registry.model_copy(update=changes)


def is_entry(registry: McpBridgeRegistry) -> bool:
    return _ENTRY_NAME.fullmatch(registry.get_service_name()) is not None


def may_ask_another_server(cfg: Config, destinations: DestinationTupleList) -> bool:
    """Whether the gateway may repeat a request that a stopping Server hands back.

    The gateway takes the word of whoever answers, so nobody else may answer on
    that route: one engine or provider among the destinations rules it out.

    Args:
        cfg: The config. An embedded gateway runs next to its Server and knows no
            other.
        destinations: Everything the route may lead to, its backups included.
    """
    return (
        cfg.gateway_mode != GatewayModeEnum.embedded
        and bool(destinations)
        and all(is_entry(registry) for _, _, registry in destinations)
    )


def choose_targets(
    rendered: List[_Pair],
) -> List[_Pair]:
    """Drop the entries a route without weights must not use.

    Args:
        rendered: ``(target, destinations, ...)`` of each main target of one route.

    Weights say how often a target is drawn, so each keeps its share and only
    the deployment that was drawn is started. Without weights the least busy
    candidate wins, which a deployment without replicas always is: its entry is
    then used only while no other target serves, and only one of them is.
    """
    if not rendered or any(item[0].weight for item in rendered):
        return rendered
    entries = [
        item for item in rendered if item[1] and all(is_entry(d[2]) for d in item[1])
    ]
    if not entries:
        return rendered
    serving = [item for item in rendered if item not in entries]
    return serving or [min(entries, key=lambda item: item[0].id)]


def stop_code(model: Optional[Model]) -> Optional[str]:
    """Why a deployment was stopped on purpose, None when it was not."""
    if model is None:
        return None
    status = model.scaling_status
    if status is not None and status.run_intent == ScalingRunIntentEnum.SLEEP_HELD:
        return MODEL_ASLEEP
    if model.replicas > 0:
        return None
    if status is not None and status.run_intent == ScalingRunIntentEnum.ACTIVE:
        return None
    if status is not None and status.stopped_by == ScalingStoppedByEnum.USER:
        return MODEL_STOPPED
    schedule = model.scaling_schedule
    if (
        schedule is not None
        and schedule.enabled
        and not schedule.paused
        and not schedule_sets_floor(model.autoscaling_policy, schedule)
    ):
        return SCHEDULED_OFF
    if status is not None and status.stopped_by == ScalingStoppedByEnum.SCHEDULE:
        return SCHEDULED_OFF
    return MODEL_STOPPED


async def _main_models(session, targets: Sequence[ModelRouteTarget]) -> List[Model]:
    """The deployments a route serves by itself; empty when a provider does."""
    models = []
    for target in targets:
        if target.deleted_at is not None or target.fallback_status_codes:
            continue
        if target.model_id is None:
            return []
        model = await Model.one_by_id(session, target.model_id)
        if model is not None and model.deleted_at is None:
            models.append(model)
    return models


async def withholds_route(session, targets: Sequence[ModelRouteTarget]) -> bool:
    """Whether a route must not be served although its backup could.

    A backup stands in for a deployment that fails, not for one that was stopped
    on purpose. Only deployments with a scaling policy follow this rule; the
    routes of all others keep working the way they do.
    """
    if _gate is None:
        return False
    return _are_withheld(await _main_models(session, targets))


def _are_withheld(models: Sequence[Model]) -> bool:
    return bool(models) and all(
        model.autoscaling_policy is not None and stop_code(model) for model in models
    )


async def refuse_stopped_route(
    session, targets: Sequence[ModelRouteTarget], has_backup: bool
) -> None:
    """Say that a route is stopped on purpose, if it is.

    Args:
        targets: All targets of the route.
        has_backup: Whether something could serve the request nevertheless.

    Raises:
        OpenAIAPIException: 503 with one of the codes above.
    """
    if _gate is None:
        return
    models = await _main_models(session, targets)
    codes = [stop_code(model) for model in models]
    if not codes or not all(codes):
        return
    if has_backup and not _are_withheld(models):
        return
    code = codes[0]
    raise OpenAIAPIException(status_code=503, reason=code, message=_MESSAGES[code])


def names_entry(headers: Headers) -> bool:
    return _ENTRY_NAME.fullmatch(headers.get(router_header_key) or "") is not None


def entered_model(headers: Headers, entry_token: str) -> Optional[int]:
    """The deployment whose entry a request came through, None for any other.

    The gateway removes the two headers this relies on from whatever a client
    sends and writes them itself once it has admitted the request.
    """
    match = _ENTRY_NAME.fullmatch(headers.get(router_header_key) or "")
    token = headers.get(GATEWAY_ENTRY_TOKEN_HEADER) or ""
    if match is None or not hmac.compare_digest(token.encode(), entry_token.encode()):
        return None
    return int(match.group(1))


def not_entered() -> Response:
    """The answer to a request for an entry that does not prove where it is from.

    The gateway has taken the caller's credentials off, so asking for them would
    blame the caller. It lacks the proof while its configuration is the one of a
    server version without entries, which the next server to start replaces.
    """
    message = "The gateway is not ready to start this model. Try again shortly."
    error = {"message": message, "code": 503, "type": GATEWAY_NOT_READY}
    return JSONResponse({"error": error}, 503, {"Retry-After": "5"})


async def hand_over(
    gate: ColdStartGate, model_id: int, scope: Scope, receive: Receive, send: Send
) -> None:
    """Give a request that came through an entry to a gate, and trace it if the
    application has a tracer."""
    state = getattr(scope.get("app"), "state", None)
    tracer = getattr(state, "inference_tracer", None)
    if (
        tracer is None
        or scope["method"] != "POST"
        or scope["path"] not in PUBLIC_INFERENCE_PATHS
    ):
        await gate.handle(model_id, scope, receive, send)
        return

    async def handle(scope: Scope, receive: Receive, send: Send) -> None:
        await gate.handle(model_id, scope, receive, send)

    await trace_inference_http(
        handle,
        scope,
        receive,
        send,
        tracer,
        "POST cold start entry",
        {"http.request.method": "POST", "gpustack.model_id": model_id},
    )


class GateResponse(Response):
    """The gate's answer to a request the Server's own API has admitted.

    Whoever makes one has checked that the caller may use the deployment, and
    that no limit applies which only the gateway enforces.
    """

    def __init__(
        self,
        model_id: int,
        path: str,
        body: bytes,
        content_type: str,
        caller: Caller,
    ):
        """
        Args:
            path: What the engine is to be asked for.
            body: What it is to be asked, with the name it knows the model by.
        """
        super().__init__()
        self._model_id = model_id
        self._path = path
        self._content = body
        self._content_type = content_type
        self._caller = caller

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        headers = [
            (name, value)
            for name, value in scope["headers"]
            if name.decode("latin-1").lower() not in _REPLACED_REQUEST_HEADERS
        ]
        headers.append((b"content-type", self._content_type.encode("latin-1")))
        headers.append((b"content-length", str(len(self._content)).encode()))
        given = False

        async def body() -> Message:
            nonlocal given
            if given:
                return await receive()
            given = True
            return {"type": "http.request", "body": self._content, "more_body": False}

        async def answer(message: Message) -> None:
            if message["type"] == "http.response.start":
                message = {
                    **message,
                    "headers": [
                        (name, value)
                        for name, value in message.get("headers", ())
                        if name.decode("latin-1").lower() not in _GATEWAY_ONLY_HEADERS
                    ],
                }
            await send(message)

        asked = {
            **scope,
            "path": self._path,
            "raw_path": self._path.encode(),
            "query_string": b"",
            "headers": headers,
            CALLER_KEY: self._caller,
        }
        await _gate.handle(self._model_id, asked, body, answer)


class ColdStartMiddleware:
    """Hands requests that arrive through an entry to the gate.

    A request that names an entry without the gateway's proof is refused. Any other
    is none of this and has to authenticate as usual.
    """

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        config = get_global_config()
        if (
            scope["type"] == "http"
            and _gate is not None
            and config is not None
            and config.gateway_mode != GatewayModeEnum.disabled
            and names_entry(headers := Headers(scope=scope))
        ):
            model_id = entered_model(headers, config.get_derived_entry_token())
            if model_id is not None:
                await hand_over(_gate, model_id, scope, receive, send)
            else:
                await not_entered()(scope, receive, send)
            return
        await self.app(scope, receive, send)

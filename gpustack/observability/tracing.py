import asyncio
from pathlib import Path
import grpc
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Dict, Iterator, Mapping, Optional, Sequence
from urllib.parse import quote, unquote

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.trace.sampling import ALWAYS_ON
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
from starlette.datastructures import Headers
from starlette.requests import ClientDisconnect
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from gpustack.gateway.utils import openai_model_prefixes, anthropic_model_exact

_TRACE_CONTEXT = TraceContextTextMapPropagator()
PUBLIC_INFERENCE_PATHS = frozenset(
    path
    for route in [*openai_model_prefixes, *anthropic_model_exact]
    for path in route.flattened_prefixes()
)
_INFERENCE_TRACER: ContextVar[Optional[trace.Tracer]] = ContextVar(
    "inference_tracer", default=None
)


def allows_managed_engine_tracing(env: Mapping[str, str]) -> bool:
    """Return True when env has no explicit OTLP trace override or non-gRPC protocol."""
    if env.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT") or env.get(
        "OTEL_EXPORTER_OTLP_ENDPOINT"
    ):
        return False
    protocol = (
        env.get("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL")
        or env.get("OTEL_EXPORTER_OTLP_PROTOCOL")
        or "grpc"
    )
    return protocol == "grpc"


def set_engine_trace_service_name(
    env: Dict[str, str], backend: str, role: Optional[str]
) -> None:
    """Set the launcher's default while honoring OpenTelemetry service names."""
    if "OTEL_SERVICE_NAME" in env:
        return

    name = f"{backend}.{role}" if role in ("prefill", "decode") else backend
    for attribute in env.get("OTEL_RESOURCE_ATTRIBUTES", "").split(","):
        key, separator, value = attribute.partition("=")
        if separator and key.strip() == "service.name":
            name = unquote(value.strip())
    env["OTEL_SERVICE_NAME"] = name


def set_engine_trace_instance(
    env: Dict[str, str],
    instance_id: int,
    name: str,
    model_id: int,
    role: Optional[str],
) -> None:
    """Attach the managed instance identity to engine and Router spans."""
    identity = {
        "gpustack.engine_instance_id": str(instance_id),
        "gpustack.engine_instance_name": quote(name, safe=""),
        "gpustack.model_id": str(model_id),
        "gpustack.engine_role": (
            role if role in ("prefill", "decode", "router") else "engine"
        ),
    }
    attributes = [
        attr
        for attr in env.get("OTEL_RESOURCE_ATTRIBUTES", "").split(",")
        if attr and attr.partition("=")[0].strip() not in identity
    ]
    attributes.extend(f"{key}={value}" for key, value in identity.items())
    env["OTEL_RESOURCE_ATTRIBUTES"] = ",".join(attributes)


@asynccontextmanager
async def inference_tracing(
    endpoint: Optional[str],
    role: str,
    *,
    headers: Optional[Mapping[str, str]] = None,
    tls_dir: Optional[str] = None,
) -> AsyncIterator[Optional[trace.Tracer]]:
    """Own the exporter for one API lifespan, including an embedded Worker's API."""
    if not endpoint:
        yield None
        return

    provider = TracerProvider(
        resource=Resource.create({"service.name": f"gpustack.{role}"}),
        sampler=ALWAYS_ON,
        shutdown_on_exit=False,
    )
    provider.add_span_processor(
        BatchSpanProcessor(
            OTLPSpanExporter(
                endpoint=endpoint,
                insecure=not bool(tls_dir),
                timeout=3,
                **({"headers": headers} if headers else {}),
                **(
                    {"credentials": trace_channel_credentials(tls_dir)}
                    if tls_dir
                    else {}
                ),
            ),
            max_queue_size=2048,
            max_export_batch_size=512,
            schedule_delay_millis=500,
        )
    )
    try:
        yield provider.get_tracer(__name__)
    finally:
        await asyncio.to_thread(provider.shutdown)


def current_inference_span() -> trace.Span:
    if _INFERENCE_TRACER.get() is None:
        return trace.INVALID_SPAN
    return trace.get_current_span()


_UNIX_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def _unix_nanoseconds(instant: datetime) -> int:
    elapsed = instant.astimezone(timezone.utc) - _UNIX_EPOCH
    return (elapsed.days * 86400 + elapsed.seconds) * 1_000_000_000 + (
        elapsed.microseconds * 1000
    )


def record_inference_phase(
    name: str,
    started: datetime,
    ended: datetime,
    attributes: Optional[Mapping[str, Any]] = None,
    links: Sequence[trace.SpanContext] = (),
) -> None:
    """Add a span for something the current request went through.

    Meant for phases whose limits are only known once they are over. Does
    nothing while the request is not traced.

    Args:
        links: What else the phase belongs to, such as work that several
            requests waited for together.
    """
    tracer = _INFERENCE_TRACER.get()
    if tracer is None:
        return
    span = tracer.start_span(
        name,
        attributes=attributes,
        links=[trace.Link(context) for context in links if context.is_valid],
        start_time=_unix_nanoseconds(started),
    )
    span.end(end_time=_unix_nanoseconds(ended))


def trace_log_fields() -> dict:
    context = current_inference_span().get_span_context()
    if not context.is_valid:
        return {}
    return {
        "trace_id": f"{context.trace_id:032x}",
        "span_id": f"{context.span_id:016x}",
        "trace_flags": int(context.trace_flags),
    }


def inject_trace_context(headers: dict, span: trace.Span) -> None:
    if not span.is_recording():
        return
    for key in list(headers):
        if key.lower() in ("traceparent", "tracestate", "connection"):
            del headers[key]
    _TRACE_CONTEXT.inject(headers, context=trace.set_span_in_context(span))


def set_span_error(span: trace.Span, error_type: str) -> None:
    span.set_attribute("error.type", error_type)
    span.set_status(trace.StatusCode.ERROR)


def set_http_status(
    span: Optional[trace.Span], status: int, *, client: bool = False
) -> None:
    if span is None:
        return
    span.set_attribute("http.response.status_code", status)
    if status == 499:
        span.set_attribute("gpustack.cancelled", True)
    elif status >= 500 or (client and status >= 400):
        set_span_error(span, str(status))


async def trace_inference_http(
    app: ASGIApp,
    scope: Scope,
    receive: Receive,
    send: Send,
    tracer: trace.Tracer,
    name: str,
    attributes: dict,
) -> None:
    """Keep a server span active through the final ASGI body or disconnect."""
    # Continue the remote trace and parent ID without accepting opaque
    # caller-supplied tracestate or baggage into exported spans.
    parents = Headers(scope=scope).getlist("traceparent")
    parent = _TRACE_CONTEXT.extract(
        {"traceparent": parents[0]} if len(parents) == 1 else {}
    )
    disconnected = False
    complete = False

    async def traced_receive() -> Message:
        nonlocal disconnected
        message = await receive()
        if message["type"] == "http.disconnect" and not complete:
            disconnected = True
        return message

    async def traced_send(message: Message) -> None:
        nonlocal complete, disconnected
        if message["type"] == "http.response.start":
            set_http_status(span, message["status"])
            media_type = Headers(raw=list(message.get("headers", []))).get(
                "content-type"
            )
            if media_type:
                span.set_attribute(
                    "gpustack.stream",
                    media_type.partition(";")[0].strip().lower() == "text/event-stream",
                )
        if message["type"] == "http.response.body" and not message.get("more_body"):
            complete = True
        try:
            await send(message)
        except OSError:
            disconnected = True
            raise

    token = _INFERENCE_TRACER.set(tracer)
    try:
        with tracer.start_as_current_span(
            name,
            context=parent,
            kind=trace.SpanKind.SERVER,
            attributes=attributes,
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            try:
                await app(scope, traced_receive, traced_send)
            except (asyncio.CancelledError, ClientDisconnect):
                span.set_attribute("gpustack.cancelled", True)
                raise
            except Exception as error:
                if not disconnected:
                    set_span_error(span, type(error).__name__)
                raise
            finally:
                if disconnected:
                    span.set_attribute("gpustack.cancelled", True)
    finally:
        _INFERENCE_TRACER.reset(token)


@contextmanager
def worker_request_span(
    headers: dict, method: str, worker_id: int, tunneled: bool
) -> Iterator[Optional[trace.Span]]:
    """Trace one Worker HTTP exchange without holding a context across yields."""
    tracer = _INFERENCE_TRACER.get()
    if tracer is None:
        yield None
        return

    # Use an explicit span for propagation. A response generator can be closed
    # in a different task from the one that opened the HTTP response.
    with tracer.start_span(
        "HTTP request to Worker",
        kind=trace.SpanKind.CLIENT,
        attributes={
            "http.request.method": method,
            "gpustack.worker_id": worker_id,
            "gpustack.tunneled": tunneled,
        },
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        inject_trace_context(headers, span)
        try:
            yield span
        except (asyncio.CancelledError, GeneratorExit):
            span.set_attribute("gpustack.cancelled", True)
            raise
        except Exception as error:
            set_span_error(span, type(error).__name__)
            raise


def trace_channel_credentials(directory: str) -> grpc.ChannelCredentials:
    """Load the platform client identity for OTLP/gRPC."""
    path = Path(directory)
    return grpc.ssl_channel_credentials(
        root_certificates=(path / "ca.crt").read_bytes(),
        private_key=(path / "client.key").read_bytes(),
        certificate_chain=(path / "client.crt").read_bytes(),
    )

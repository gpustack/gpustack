"""External OTLP transports shared by managed forwarding and synthetic tests."""

import asyncio
import os
import secrets
import socket
import ssl
import time
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

import grpc
import httpx
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import (
    ExportLogsServiceRequest,
    ExportLogsServiceResponse,
)
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)

from gpustack.ssl_context import resolve_ca_bundle
from gpustack.utils.url_security import (
    URLSecurityError,
    make_ssrf_request_hook,
    validate_resolved_addresses,
)

_TIMEOUT = 5
_MAX_RESPONSE = 64 * 1024
_PROTOBUF = "application/x-protobuf"
_TRACE_METHOD = "/opentelemetry.proto.collector.trace.v1.TraceService/Export"


def synthetic_batch(key: str) -> tuple[bytes, str]:
    """Create a single identifiable span or log without any request context."""
    trace_id = secrets.token_bytes(16)
    now = time.time_ns()
    if key == "trace_export":
        batch = ExportTraceServiceRequest()
        group = batch.resource_spans.add()
        group.scope_spans.add().spans.add(
            name="gpustack.settings.test",
            trace_id=trace_id,
            span_id=secrets.token_bytes(8),
            start_time_unix_nano=now,
            end_time_unix_nano=now + 1,
        )
    else:
        batch = ExportLogsServiceRequest()
        group = batch.resource_logs.add()
        record = group.scope_logs.add().log_records.add(
            time_unix_nano=now, trace_id=trace_id, severity_text="INFO"
        )
        record.body.string_value = "gpustack.settings.test " + trace_id.hex()
    group.resource.attributes.add(key="service.name").value.string_value = (
        "gpustack.settings.test"
    )
    return batch.SerializeToString(), trace_id.hex()


@lru_cache(maxsize=1)
def _log_context(cafile: str) -> ssl.SSLContext:
    # Online destinations must verify even when --insecure-tls is set.
    return ssl.create_default_context(cafile=cafile)


@lru_cache(maxsize=1)
def _trace_credentials(cafile: str) -> grpc.ChannelCredentials:
    return grpc.ssl_channel_credentials(root_certificates=Path(cafile).read_bytes())


async def _resolve_addresses(host: str, port: int) -> list[str]:
    # Use the checked IP for the actual connection, preserving the authority
    # and TLS name. A second hostname lookup could return an unchecked address.
    addresses = await asyncio.get_running_loop().getaddrinfo(
        host, port, type=socket.SOCK_STREAM
    )
    ips = list(dict.fromkeys(info[4][0] for info in addresses))
    if not ips:
        raise URLSecurityError("No Collector addresses resolved")
    validate_resolved_addresses(host, ips, block_loopback=True)
    return ips


async def _connected(channel: grpc.aio.Channel, timeout: float) -> bool:
    # Fail over only before issuing the RPC. UNAVAILABLE after Export may
    # mean the Collector already accepted the batch.
    try:
        async with asyncio.timeout(timeout):
            state = channel.get_state(try_to_connect=True)
            while state in (
                grpc.ChannelConnectivity.IDLE,
                grpc.ChannelConnectivity.CONNECTING,
            ):
                await channel.wait_for_state_change(state)
                state = channel.get_state(try_to_connect=True)
            return state == grpc.ChannelConnectivity.READY
    except TimeoutError:
        return False


async def _send_traces(value: dict, payload: bytes) -> None:
    endpoint = urlsplit("//" + value["endpoint"])
    host = endpoint.hostname
    ips = await _resolve_addresses(host, endpoint.port)
    options = (
        ("grpc.enable_http_proxy", 0),
        ("grpc.max_receive_message_length", _MAX_RESPONSE),
        ("grpc.default_authority", endpoint.netloc),
    )
    credentials = None
    if value["tls"]:
        cafile = os.getenv("GRPC_DEFAULT_SSL_ROOTS_FILE_PATH") or resolve_ca_bundle()
        credentials = await asyncio.to_thread(_trace_credentials, cafile)
        options += (("grpc.ssl_target_name_override", host),)
    authorization = value.get("authorization")
    metadata = (("authorization", authorization),) if authorization else ()
    for index, ip in enumerate(ips):
        target = f"[{ip}]:{endpoint.port}" if ":" in ip else f"{ip}:{endpoint.port}"
        channel = (
            grpc.aio.secure_channel(target, credentials, options=options)
            if credentials is not None
            else grpc.aio.insecure_channel(target, options=options)
        )
        async with channel:
            if index + 1 < len(ips) and not await _connected(
                channel, _TIMEOUT / len(ips)
            ):
                continue
            export = channel.unary_unary(
                _TRACE_METHOD,
                response_deserializer=ExportTraceServiceResponse.FromString,
            )
            response = await export(payload, metadata=metadata, timeout=_TIMEOUT)
            if response.partial_success.rejected_spans:
                raise ValueError("Collector rejected spans")
            return


async def _send_logs(value: dict, payload: bytes) -> None:
    url = httpx.URL(value["endpoint"])
    host = url.raw_host.decode("ascii")
    ips = await _resolve_addresses(
        host, url.port or (443 if url.scheme == "https" else 80)
    )
    headers = {
        "Content-Type": _PROTOBUF,
        "Accept-Encoding": "identity",
        "Host": url.netloc.decode("ascii"),
    }
    if value.get("authorization"):
        headers["Authorization"] = value["authorization"]
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(_TIMEOUT, connect=_TIMEOUT / len(ips)),
        verify=await asyncio.to_thread(_log_context, resolve_ca_bundle()),
        follow_redirects=False,
        trust_env=False,
        event_hooks={"request": [make_ssrf_request_hook(block_loopback=True)]},
    ) as client:
        for ip in ips:
            try:
                async with client.stream(
                    "POST",
                    url.copy_with(host=ip),
                    content=payload,
                    headers=headers,
                    extensions={"sni_hostname": host},
                ) as response:
                    await _check_log_response(response)
                    return
            except (httpx.ConnectError, httpx.ConnectTimeout):
                if ip == ips[-1]:
                    raise


async def _check_log_response(response: httpx.Response) -> None:
    media = response.headers.get("content-type", "").partition(";")[0]
    if response.status_code != 200 or media.strip().lower() != _PROTOBUF:
        raise ValueError("Invalid OTLP response")
    body = bytearray()
    async for chunk in response.aiter_raw():
        if len(body) + len(chunk) > _MAX_RESPONSE:
            raise ValueError("OTLP response too large")
        body.extend(chunk)
    if ExportLogsServiceResponse.FromString(body).partial_success.rejected_log_records:
        raise ValueError("Collector rejected log records")


async def send_batch(key: str, value: dict, payload: bytes) -> None:
    """Send an OTLP protobuf batch. A rejected or malformed reply fails the send."""
    async with asyncio.timeout(_TIMEOUT):
        if key == "trace_export":
            await _send_traces(value, payload)
        else:
            await _send_logs(value, payload)

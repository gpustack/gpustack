"""Stream assistant responses and summarize tool activity."""

import asyncio
import re
from collections.abc import Awaitable, Callable

import httpx
import httpx2
from pydantic import ValidationError

from gpustack.api.exceptions import ServiceUnavailableException
from gpustack.utils.redaction import redact_text

Emit = Callable[[str, object], Awaitable[None]]

_TOOL_MARKUP = re.compile(
    r"<(?:[|｜]+\s*(?:/\s*)?DSML[|｜]+|/?(?:tool_calls?|function_calls|invoke)(?=[\s/>]))",
    re.IGNORECASE,
)
_THINK = re.compile(r"<\s*(?:(/)\s*)?(?:think|thinking|reasoning)\s*>", re.I)
_TAG_NAMES = (
    "think",
    "thinking",
    "reasoning",
    "tool_call",
    "tool_calls",
    "invoke",
    "function_calls",
)


def _partial_tag(text: str) -> bool:
    name = text[1:].strip().removeprefix("/").strip().lower()
    return any(tag.startswith(name) for tag in _TAG_NAMES) or bool(
        re.fullmatch(r"[|｜]+\s*(?:/\s*)?(?:d|ds|dsm|dsml)?", name)
    )


class VisibleText:
    def __init__(self, emit: Emit | None = None):
        self.emit = emit
        self.pending = ""
        self.parts = []
        self.thinking = False
        self.markup = False

    @classmethod
    async def parse(cls, text: str) -> "VisibleText":
        visible = cls()
        await visible.add(text)
        await visible.finish()
        return visible

    async def add(self, text: str) -> None:
        if self.markup:
            return
        text = self.pending + text
        self.pending = ""
        # A comparison must never consume the next opening or closing tag.
        for match in re.finditer(r"<[^<]*|[^<]+", text):
            part = match[0]
            if not self.thinking and _TOOL_MARKUP.match(part):
                self.markup = True
                return
            if tag := _THINK.match(part):
                self.thinking = not tag[1]
                part = part[tag.end() :]
            elif (
                part.startswith("<") and match.end() == len(text) and _partial_tag(part)
            ):
                self.pending = part
                return
            await self._visible(part)

    async def finish(self) -> None:
        # A comparison can end with any prefix of a tag name.
        await self._visible(self.pending)
        self.pending = ""

    async def _visible(self, text):
        if text and not self.thinking:
            self.parts.append(text)
            if self.emit is not None:
                await self.emit("text", text)

    @property
    def content(self) -> str:
        return "".join(self.parts)


def upstream_error(
    status: int | None, error: object = None
) -> ServiceUnavailableException:
    fields = error if isinstance(error, dict) else {}
    if (
        fields.get("param") == "input_tokens"
        or fields.get("code") == "context_length_exceeded"
    ):
        return ServiceUnavailableException(
            message=(
                "The request exceeded the model's context limit. "
                "Reduce the message history or shorten the request, then retry."
            ),
            details={"code": "context_limit", "upstream_status": status},
        )
    if status is None:
        return ServiceUnavailableException(
            message="The model reported an error during streaming.",
            details={"code": "upstream_stream"},
        )
    return ServiceUnavailableException(
        message=f"The model request failed. Upstream HTTP {status}.",
        details={"code": "upstream_http", "upstream_status": status},
    )


class _ASGIBody(httpx.AsyncByteStream):
    def __init__(self, task, queue):
        self.task = task
        self.queue = queue

    async def __aiter__(self):
        while True:
            chunk = await self.queue.get()
            if chunk is None:
                await self.task
                return
            yield chunk

    async def aclose(self):
        self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)


class StreamingASGITransport(httpx.ASGITransport):
    """Loopback to the authorized inference route, with bounded backpressure."""

    async def handle_async_request(self, request):
        url = request.url
        queue = asyncio.Queue(maxsize=1)
        started = asyncio.get_running_loop().create_future()
        body = await request.aread()
        received = False

        async def receive():
            nonlocal received
            if not received:
                received = True
                return {"type": "http.request", "body": body, "more_body": False}
            await asyncio.Future()

        async def send(message):
            if message["type"] == "http.response.start":
                started.set_result((message["status"], message.get("headers", [])))
            elif message["type"] == "http.response.body" and message.get("body"):
                if not started.done():
                    raise httpx.RemoteProtocolError("Body before http.response.start")
                await queue.put(message["body"])

        async def serve():
            try:
                await self.app(
                    {
                        "type": "http",
                        "asgi": {"version": "3.0", "spec_version": "2.4"},
                        "http_version": "1.1",
                        "method": request.method,
                        "headers": [
                            (key.lower(), value) for key, value in request.headers.raw
                        ],
                        "scheme": url.scheme,
                        "path": url.path,
                        "raw_path": url.raw_path.split(b"?", 1)[0],
                        "query_string": url.query,
                        "server": (url.host, url.port),
                        "client": self.client,
                        "root_path": self.root_path,
                    },
                    receive,
                    send,
                )
                if not started.done():
                    raise httpx.RemoteProtocolError("Missing http.response.start")
            except Exception as exc:
                if not started.done():
                    started.set_exception(exc)
                    return
                raise
            finally:
                if (
                    started.done()
                    and not started.cancelled()
                    and not asyncio.current_task().cancelling()
                ):
                    await queue.put(None)

        task = asyncio.create_task(serve())
        stream = _ASGIBody(task, queue)
        try:
            status, headers = await started
        except BaseException:
            await stream.aclose()
            raise
        return httpx.Response(status, headers=headers, stream=stream)


class _PlatformResponseBody(httpx2.AsyncByteStream):
    def __init__(self, response: httpx.Response):
        self.response = response

    async def __aiter__(self):
        try:
            async for chunk in self.response.aiter_raw():
                yield chunk
        except httpx.TransportError as exc:
            raise _platform_transport_error(exc) from None

    async def aclose(self):
        await self.response.aclose()


def _platform_transport_error(exc: httpx.TransportError) -> httpx2.TransportError:
    if isinstance(exc, httpx.TimeoutException):
        return httpx2.ReadTimeout("The authorized inference route timed out")
    return httpx2.ReadError("The authorized inference route connection failed")


class PlatformModelTransport(httpx2.AsyncBaseTransport):
    """Bridge the SDK to the existing ASGI client with its request auth intact."""

    def __init__(self, api: httpx.AsyncClient):
        self.api = api

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        # The platform client supplies its own cookie, bearer token and tenant.
        # SDK defaults must never override the platform client's headers.
        loopback = self.api.build_request(
            "POST",
            "/v1/chat/completions",
            headers={"content-type": "application/json"},
            content=await request.aread(),
        )
        try:
            response = await self.api.send(loopback, stream=True)
        except httpx.TransportError as exc:
            raise _platform_transport_error(exc) from None
        return httpx2.Response(
            response.status_code,
            headers=response.headers.raw,
            stream=_PlatformResponseBody(response),
        )


def _project(row: dict, fields: str) -> dict:
    return {key: row[key] for key in fields.split() if row.get(key) is not None}


def _validation_detail(loc, message, secrets):
    fields = list(map(str, loc))
    if "env" in fields:
        fields = fields[: fields.index("env") + 1]
        message = "Invalid environment configuration."
    return {
        "field": redact_text(".".join(fields), secrets)[:400],
        "message": redact_text(message, secrets)[:400],
    }


def _tool_error(exc, secrets=()) -> dict:
    if isinstance(exc, ValidationError):
        return {
            "error": "Invalid arguments or configuration.",
            "details": [
                _validation_detail(error["loc"], error["msg"], secrets)
                for error in exc.errors(include_input=False, include_context=False)[:5]
            ],
        }
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        try:
            body = exc.response.json()
        except ValueError:
            body = {}
        detail = (
            body.get("message") or body.get("detail")
            if isinstance(body, dict)
            else None
        )
        result = {"error": f"GPUStack API returned HTTP {status}."}
        if isinstance(detail, str) and detail:
            result["error"] = (
                f"GPUStack API returned HTTP {status}: {redact_text(detail, secrets)[:400]}"
            )
        elif isinstance(detail, list):
            result["details"] = [
                _validation_detail(item.get("loc", []), item["msg"], secrets)
                for item in detail[:5]
                if isinstance(item, dict) and isinstance(item.get("msg"), str)
            ]
        return result
    return {"error": redact_text(str(exc), secrets)[:400]}


_ACTIVITY_ENTRIES = 3
_ACTIVITY_DEPLOYMENT_TOOLS = {
    "plan_deployment",
    "evaluate_deployment",
    "propose_deployment",
}


def _activity_text(value, secrets):
    if isinstance(value, str):
        return " ".join(redact_text(value, secrets)[:160].split())
    return ""


def _activity_entries(rows, fields, secrets):
    entries = []
    for row in rows[:_ACTIVITY_ENTRIES]:
        entry = " · ".join(
            text for key in fields if (text := _activity_text(row.get(key), secrets))
        )
        if entry:
            entries.append(entry)
    return entries


def _activity_count(value):
    return value if type(value) is int and value >= 0 else None


def _activity_resources(result, secrets):
    clusters = result.get("clusters")
    if isinstance(clusters, list):
        summary = {
            "kind": "resources",
            "clusters": len(clusters),
            "entries": _activity_entries(clusters, ("name",), secrets),
        }
        if all("gpu_inventory" in cluster for cluster in clusters):
            groups = [
                group for cluster in clusters for group in cluster["gpu_inventory"]
            ]
            summary["gpus"] = sum(group["count"] for group in groups)
            remaining = _ACTIVITY_ENTRIES - len(summary["entries"])
            summary["entries"].extend(
                _activity_entries(groups, ("name",), secrets)[:remaining]
            )
        if all(
            _activity_count(cluster.get("workers")) is not None for cluster in clusters
        ):
            summary["workers"] = sum(cluster["workers"] for cluster in clusters)
        return summary
    summary = {"kind": "resources"}
    for key in ("clusters", "workers", "gpus"):
        page = result.get(key) or {}
        if (total := _activity_count(page.get("total"))) is not None:
            summary[key] = total
    if len(summary) == 1:
        return None
    summary["entries"] = _activity_entries(
        (clusters or {}).get("items", []), ("name",), secrets
    )
    if result.get("truncated") is True:
        summary["truncated"] = True
    return summary


def _activity_catalog(name, result, secrets):
    total = _activity_count(result.get("total"))
    items = result.get("items")
    if total is None or not isinstance(items, list):
        return None
    summary = {
        "kind": "catalog" if name == "search_catalog" else "specs",
        "total": total,
        "entries": _activity_entries(
            items, ("name", "backend", "quantization"), secrets
        ),
    }
    if (page := _activity_count(result.get("page"))) is not None:
        summary.update(page=page, shown=len(items))
    if result.get("truncated") is True or len(items) < total:
        summary["truncated"] = True
    return summary


def _activity_placement(result, secrets):
    plans = result.get("plans")
    candidates = plans if isinstance(plans, list) else [result]
    summary = {
        "kind": "placement",
        "entries": _activity_entries(
            candidates, ("cluster_name", "backend", "quantization"), secrets
        ),
    }
    if isinstance(plans, list):
        summary["total"] = len(plans)
    selected = next(
        (candidate for candidate in candidates if candidate.get("compatible") is True),
        None,
    )
    if selected is not None and (claim := selected.get("resource_claim_gib")):
        vram = claim.get("vram")
        if type(vram) in (float, int) and 0 <= vram <= 1000000:
            summary["vram_gib"] = vram
    if result.get("status") == "needs_choice":
        summary["needs_choice"] = True
    return summary


def _activity_scope(name, args):
    # Start events precede argument validation. Only expose typed target IDs and rounds.
    if name not in (
        "get_model_instance_logs",
        "inspect_model_instance",
        "inspect_model_diagnostics",
        "get_model_config",
        "get_model_metrics",
        "get_deployments",
    ):
        return {}
    scope = {
        key: args[key]
        for key in ("instance_id", "model_id")
        if _activity_count(args.get(key))
    }
    if name == "get_model_instance_logs" and args.get("log_round") in (
        "current",
        "previous",
    ):
        scope["log_round"] = args["log_round"]
    return scope


def _activity_counts(**values):
    return {
        key: value
        for key, value in values.items()
        if _activity_count(value) is not None
    }


def _activity_model(name, result, secrets):
    if name == "get_deployments":
        models = result.get("models") or {}
        instances = result.get("instances") or {}
        summary = _activity_counts(
            total=models.get("total"), instances=instances.get("total")
        )
        if models.get("truncated") or instances.get("truncated"):
            summary["truncated"] = True
        kind, row, fields = "deployments", models, ("name",)
    elif name == "inspect_model_instance":
        row = result.get("instance") or {}
        summary = _activity_counts(
            instance_id=row.get("id"), restarts=row.get("restart_count")
        )
        kind, fields = "instance", ("worker_name",)
    elif name == "inspect_model_diagnostics":
        row = result.get("model") or {}
        counts = result.get("instance_counts") or {}
        summary = {}
        if counts:
            summary["affected"] = counts.get("error", 0) + counts.get("unreachable", 0)
        kind, fields = "model", ("name",)
    else:
        selector = result.get("gpu_selector") or {}
        summary = _activity_counts(gpus=selector.get("gpus_per_replica"))
        kind, row, fields = "model", result, ("name", "backend")
    if entries := _activity_entries([row], fields, secrets):
        summary["entries"] = entries
    return {"kind": kind, **summary} if summary else None


def _activity_logs(result, secrets):
    previous = result.get("previous_logs") or {}
    summary = _activity_counts(
        instance_id=result.get("instance_id"),
        kept_lines=result.get("kept_lines"),
        previous_lines=previous.get("kept_lines"),
    )
    if result.get("log_round") in ("current", "previous"):
        summary["log_round"] = result["log_round"]
    if result.get("truncated"):
        summary["truncated"] = True
    if previous.get("truncated"):
        summary["previous_truncated"] = True
    if error := _activity_error(previous, secrets):
        summary["previous_error"] = error
    return {"kind": "logs", **summary} if summary else None


def _activity_metrics(result):
    summary = _activity_counts(
        model_id=result.get("model_id"),
        worker_id=(result.get("target") or {}).get("worker_id"),
    )
    if result.get("warnings") == ["no_samples"]:
        summary["total"] = 0
    elif result.get("available") and isinstance(result.get("metrics"), dict):
        summary["total"] = len(result["metrics"])
    window = result.get("window")
    if isinstance(window, str) and re.fullmatch(r"[0-9]{1,5}[mhd]", window):
        summary["window"] = window
    return {"kind": "metrics", **summary} if summary else None


def _activity_error(value, secrets):
    if isinstance(value, dict):
        details = value.get("details")
        if isinstance(details, list) and details and isinstance(details[0], dict):
            first = details[0]
            if first.get("field") and first.get("message"):
                return _activity_text(f'{first["field"]}: {first["message"]}', secrets)
        value = value.get("error")
    return _activity_text(value, secrets)


def _activity_reasons(result, secrets):
    for key in ("preflight_errors", "compatibility_messages", "scheduling_messages"):
        value = result.get(key)
        if isinstance(value, list):
            yield from filter(
                None,
                (_activity_error(item, secrets) for item in value[:_ACTIVITY_ENTRIES]),
            )


def _activity_summary(name, result, secrets):
    if name in ("inspect_cluster_context", "get_resources"):
        return _activity_resources(result, secrets)
    if name in ("search_catalog", "get_catalog_specs"):
        return _activity_catalog(name, result, secrets)
    if name in _ACTIVITY_DEPLOYMENT_TOOLS and (
        "plans" in result or "compatible" in result or "preflight_errors" in result
    ):
        return _activity_placement(result, secrets)
    if name in (
        "get_deployments",
        "get_model_config",
        "inspect_model_instance",
        "inspect_model_diagnostics",
    ):
        return _activity_model(name, result, secrets)
    if name in ("get_model_instance_logs", "query_system_logs"):
        return _activity_logs(result, secrets)
    if name in ("get_resource_metrics", "get_model_metrics"):
        return _activity_metrics(result)
    if (
        name == "search_docs"
        and result.get("available", True)
        and isinstance(result.get("results"), list)
    ):
        return {"kind": "docs", "total": len(result["results"])}
    return None


def _activity_error_kind(error, unavailable):
    if error == "Log fetch timed out.":
        return "timeout"
    if error and error.startswith(
        ("GPUStack API returned HTTP 403", "Log fetch returned HTTP 403")
    ):
        return "forbidden"
    if unavailable and not error:
        return "unavailable"
    return None


def _tool_step_result(name: str, result: dict, secrets: tuple[str, ...] = ()) -> dict:
    summary = _activity_summary(name, result, secrets)
    previous_error = (summary or {}).get("previous_error")
    unavailable = result.get("available") is False and result.get("warnings") != [
        "no_samples"
    ]
    failed_check = (
        result.get("status") == "incompatible"
        or bool(result.get("preflight_errors"))
        or result.get("compatible") is False
    )
    step = {
        "name": name,
        "ok": not ("error" in result or failed_check or unavailable or previous_error),
    }
    if summary is not None:
        step["summary"] = summary
    if step["ok"]:
        return step
    error = _activity_error(result, secrets) or previous_error
    if kind := _activity_error_kind(error, unavailable):
        step["error_kind"] = kind
    if unavailable and not error:
        error = "Data unavailable."
    if failed_check and "error" not in result:
        step["warning"] = True
        reasons = list(_activity_reasons(result, secrets))
        for plan in (result.get("plans") or [])[:_ACTIVITY_ENTRIES]:
            reasons.extend(_activity_reasons(plan, secrets))
        if reasons:
            reasons = list(dict.fromkeys(reasons))[:_ACTIVITY_ENTRIES]
            step["summary"] = {**(summary or {"kind": "placement"}), "reasons": reasons}
            error = reasons[0]
    step["error"] = error or "Tool check failed."
    return step

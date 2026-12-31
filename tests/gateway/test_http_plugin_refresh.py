import copy
import hashlib
from typing import Any, Dict, List, Optional, Tuple

import pytest
from aiohttp import web
from kubernetes_asyncio.client.rest import ApiException

from gpustack.gateway.client import WasmPlugin
from gpustack.gateway.labels_annotations import managed_labels
from gpustack.gateway.plugin_refresh import probe_http_plugin_sha256


class FakeExtensionsApi:
    """In-memory ExtensionsHigressIoV1Api supporting resourceVersion 409 conflicts."""

    def __init__(self, initial: Optional[List[Dict[str, Any]]] = None):
        self.objects: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self.edit_calls: List[str] = []
        self.edit_sha256_history: List[Tuple[str, Optional[str]]] = []
        self.conflict_once: set[str] = set()
        self._rv = 1
        for obj in initial or []:
            meta = obj.setdefault("metadata", {})
            meta.setdefault("resourceVersion", str(self._next_rv()))
            self.objects[(meta["namespace"], meta["name"])] = copy.deepcopy(obj)

    def _next_rv(self) -> int:
        rv = self._rv
        self._rv += 1
        return rv

    def add_cr(self, obj: Dict[str, Any]) -> None:
        meta = obj.setdefault("metadata", {})
        meta.setdefault("resourceVersion", str(self._next_rv()))
        self.objects[(meta["namespace"], meta["name"])] = copy.deepcopy(obj)

    async def list_wasmplugins(
        self, namespace: str, label_selector: Optional[str] = None
    ) -> Dict[str, Any]:
        return {
            "items": [
                copy.deepcopy(obj)
                for (ns, _), obj in self.objects.items()
                if ns == namespace
            ]
        }

    async def get_wasmplugin(self, namespace: str, name: str) -> Dict[str, Any]:
        obj = self.objects.get((namespace, name))
        if obj is None:
            raise ApiException(status=404, reason="Not Found")
        return copy.deepcopy(obj)

    async def create_wasmplugin(
        self, namespace: str, body: WasmPlugin
    ) -> Dict[str, Any]:
        payload = body.model_dump(by_alias=True, exclude_none=True)
        payload.setdefault("metadata", {})["resourceVersion"] = str(self._next_rv())
        self.objects[(namespace, payload["metadata"]["name"])] = copy.deepcopy(payload)
        return copy.deepcopy(payload)

    async def edit_wasmplugin(
        self, namespace: str, name: str, body: WasmPlugin
    ) -> Dict[str, Any]:
        self.edit_calls.append(name)
        if name in self.conflict_once:
            self.conflict_once.remove(name)
            raise ApiException(status=409, reason="Conflict")
        payload = body.model_dump(by_alias=True, exclude_none=True)
        payload.setdefault("metadata", {})["resourceVersion"] = str(self._next_rv())
        self.edit_sha256_history.append((name, payload.get("spec", {}).get("sha256")))
        self.objects[(namespace, name)] = copy.deepcopy(payload)
        return copy.deepcopy(payload)


def _cr_dict(
    name: str,
    url: str,
    *,
    sha256: Optional[str] = None,
    managed: bool = True,
    namespace: str = "higress-system",
) -> Dict[str, Any]:
    spec: Dict[str, Any] = {
        "url": url,
        "phase": "UNSPECIFIED_PHASE",
        "priority": 400,
        "failStrategy": "FAIL_OPEN",
        "defaultConfigDisable": False,
        "defaultConfig": {},
    }
    if sha256 is not None:
        spec["sha256"] = sha256
    return {
        "apiVersion": "extensions.higress.io/v1alpha1",
        "kind": "WasmPlugin",
        "metadata": {
            "name": name,
            "namespace": namespace,
            "labels": dict(managed_labels) if managed else {"custom": "true"},
        },
        "spec": spec,
    }


class TestProbeHttpPluginSha256:
    @pytest.mark.asyncio
    async def test_uses_new_connection_per_probe_and_verifies_exact_body_sha256(self):
        payload = b"wasm-binary-payload-v1"
        expected_sha = hashlib.sha256(payload).hexdigest()
        client_ports: List[int] = []
        connection_headers: List[Optional[str]] = []

        async def handle(request: web.Request) -> web.Response:
            peer = request.transport.get_extra_info("peername")
            client_ports.append(peer[1])
            connection_headers.append(request.headers.get("Connection"))
            if request.path == "/good":
                return web.Response(body=payload)
            if request.path == "/wrong-bytes":
                return web.Response(body=b"stale-old-wasm-bytes")
            return web.Response(status=404, text="not found")

        app = web.Application()
        app.router.add_get("/good", handle)
        app.router.add_get("/wrong-bytes", handle)
        app.router.add_get("/missing", handle)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]

        try:
            for _ in range(4):
                ok, _ = await probe_http_plugin_sha256(
                    f"http://127.0.0.1:{port}/good", expected_sha
                )
                assert ok is True

            # Every probe must open a fresh TCP socket and send Connection: close.
            assert len(set(client_ports)) == 4
            assert all(h == "close" for h in connection_headers)

            # HTTP 200 with different bytes must be rejected.
            ok, detail = await probe_http_plugin_sha256(
                f"http://127.0.0.1:{port}/wrong-bytes", expected_sha
            )
            assert ok is False
            assert "sha256 mismatch" in detail

            # HTTP 404 must be rejected.
            ok, detail = await probe_http_plugin_sha256(
                f"http://127.0.0.1:{port}/missing", expected_sha
            )
            assert ok is False
            assert "HTTP 404" in detail
        finally:
            await runner.cleanup()

import asyncio
import copy
import hashlib
import logging
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from aiohttp import web
from kubernetes_asyncio.client.rest import ApiException

from gpustack.config.config import GatewayPluginEntry
from gpustack.gateway import (
    _spec_diff_for,
    ai_proxy_plugin,
    ext_auth_plugin,
    generic_proxy_router_plugin,
    token_usage_plugin,
)
from gpustack.gateway.client import WasmPlugin
from gpustack.gateway.labels_annotations import managed_labels
from gpustack.gateway.plugin_refresh import (
    HTTP_PLUGIN_REFRESH_MAX_WARN_INTERVAL,
    HTTP_PLUGIN_REFRESH_PERSISTENT_MAX_BACKOFF,
    HTTP_PLUGIN_REFRESH_POST_WRITE_WATCH,
    HTTP_PLUGIN_REFRESH_REQUIRED_SUCCESSES,
    HTTP_PLUGIN_REFRESH_STABILITY_INTERVAL,
    HTTP_PLUGIN_REFRESH_WARN_AFTER,
    http_refresh_targets,
    probe_http_plugin_sha256,
    refresh_http_wasm_plugins,
)
from gpustack.gateway.plugins import resolve_plugin, supported_plugins
from gpustack.schemas.config import GatewayModeEnum
from gpustack.server.server import Server


def _make_cfg(
    plugin_server_url: str = "http://10.0.0.10:80",
    *,
    gateway_mode: GatewayModeEnum = GatewayModeEnum.external,
    gateway_plugin: Optional[Dict[str, Dict[str, Any]]] = None,
) -> MagicMock:
    cfg = MagicMock()
    cfg.gateway_mode = gateway_mode
    cfg.gateway_plugin_server_url = plugin_server_url
    cfg.gateway_namespace = "higress-system"
    cfg.gateway_plugin = {
        name: GatewayPluginEntry.model_validate(entry)
        for name, entry in (gateway_plugin or {}).items()
    }
    cfg.get_namespace.return_value = "higress-system"
    cfg.get_derived_gateway_token.return_value = "gateway-token"
    cfg.get_derived_entry_token.return_value = "entry-token"
    cfg.get_derived_auth_cache_key.return_value = "auth-cache-key"
    cfg.get_derived_gateway_hop_marker.return_value = "hop-marker"
    cfg.usage_ingest_enabled.return_value = False
    cfg.gateway_upstream_server_address = "10.0.0.10:80"
    cfg.service_discovery_name = "server"
    return cfg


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


class TestHttpRefreshScope:
    def test_defaults_spread_probes_over_30_seconds_and_bound_warnings_and_watch(self):
        assert HTTP_PLUGIN_REFRESH_REQUIRED_SUCCESSES >= 4
        span = (
            HTTP_PLUGIN_REFRESH_REQUIRED_SUCCESSES - 1
        ) * HTTP_PLUGIN_REFRESH_STABILITY_INTERVAL
        assert span == pytest.approx(30.0)
        assert HTTP_PLUGIN_REFRESH_WARN_AFTER == pytest.approx(600.0)
        assert HTTP_PLUGIN_REFRESH_MAX_WARN_INTERVAL == pytest.approx(3600.0)
        assert HTTP_PLUGIN_REFRESH_PERSISTENT_MAX_BACKOFF == pytest.approx(300.0)
        assert HTTP_PLUGIN_REFRESH_POST_WRITE_WATCH == pytest.approx(300.0)

    @pytest.mark.parametrize(
        "mode",
        [GatewayModeEnum.disabled, GatewayModeEnum.embedded],
    )
    def test_disabled_and_embedded_modes_return_no_targets(self, mode):
        cfg = _make_cfg("http://127.0.0.1:80", gateway_mode=mode)
        assert http_refresh_targets(cfg) == {}

    @pytest.mark.parametrize(
        "mode",
        [GatewayModeEnum.external, GatewayModeEnum.incluster],
    )
    def test_external_and_incluster_cover_all_bundled_http_plugins(self, mode):
        cfg = _make_cfg("http://10.0.0.10:80", gateway_mode=mode)
        targets = http_refresh_targets(cfg)
        assert len(targets) == len(supported_plugins)
        for plugin in supported_plugins:
            url = plugin.get_path(cfg)
            assert url in targets
            assert targets[url].name == plugin.name
            assert targets[url].sha256 == plugin.get_local_sha256()

    def test_per_plugin_url_or_sha256_override_is_excluded(self):
        cfg = _make_cfg(
            "http://10.0.0.10:80",
            gateway_plugin={
                "gpustack-token-usage": {
                    "url": "oci://registry.example/token-usage:1.7.0"
                },
                "transformer": {"sha256": "deadbeef"},
            },
        )
        targets = http_refresh_targets(cfg)
        names = {t.name for t in targets.values()}
        assert "gpustack-token-usage" not in names
        assert "transformer" not in names
        assert "gpustack-ext-auth" in names

    def test_non_http_custom_plugin_server_url_is_excluded(self):
        cfg = _make_cfg("oci://registry.example/plugins")
        assert http_refresh_targets(cfg) == {}

    @pytest.mark.asyncio
    async def test_logs_skipped_plugins_concisely_at_info(self, caplog):
        cfg = _make_cfg(
            "http://10.0.0.10:80",
            gateway_plugin={
                "gpustack-token-usage": {
                    "url": "oci://registry.example/token-usage:1.7.0"
                },
                "ai-statistics": {"url": "https://mirror.example/ai-statistics.wasm"},
                "transformer": {"sha256": "deadbeef"},
            },
        )
        api = FakeExtensionsApi([])
        with caplog.at_level(logging.INFO, logger="gpustack.gateway.plugins"):
            await refresh_http_wasm_plugins(
                cfg,
                api=api,
                post_write_watch_duration=0.0,
                discovery_window=0.0,
            )

        skip_lines = [
            r.message
            for r in caplog.records
            if "Skipping HTTP WasmPlugin refresh" in r.message
        ]
        assert len(skip_lines) == 1
        assert "gpustack-token-usage (oci url)" in skip_lines[0]
        assert "ai-statistics (custom url)" in skip_lines[0]
        assert "transformer (preset sha256)" in skip_lines[0]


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


class TestRefreshHttpWasmPlugins:
    @pytest.mark.asyncio
    async def test_requires_consecutive_matches_and_resets_streak_on_404_or_mismatch(
        self,
    ):
        cfg = _make_cfg("http://10.0.0.10:80")
        tu = resolve_plugin("gpustack-token-usage")
        tu_url = tu.get_path(cfg)
        tu_sha = tu.get_local_sha256()

        api = FakeExtensionsApi([_cr_dict("gpustack-token-usage", tu_url)])

        sequence = [
            (True, "ok"),
            (True, "ok"),
            (False, "HTTP 404"),
            (True, "ok"),
            (False, "sha256 mismatch"),
            (True, "ok"),
            (True, "ok"),
            (True, "ok"),
            (True, "ok"),
        ]
        calls = 0

        async def fake_probe(url: str, sha: str, timeout: float):
            nonlocal calls
            assert url == tu_url
            assert sha == tu_sha
            res = sequence[calls]
            calls += 1
            return res

        updated = await refresh_http_wasm_plugins(
            cfg,
            api=api,
            required_successes=4,
            stability_interval=0.001,
            initial_backoff=0.001,
            max_backoff=0.005,
            warn_after=600.0,
            post_write_watch_duration=0.0,
            discovery_window=0.0,
            probe_fn=fake_probe,
        )

        assert updated == ["gpustack-token-usage"]
        assert calls == len(sequence)
        stored = await api.get_wasmplugin("higress-system", "gpustack-token-usage")
        assert stored["spec"]["sha256"] == tu_sha

    @pytest.mark.asyncio
    async def test_covers_multiple_plugins_and_shared_module_crs_skips_unmanaged(self):
        cfg = _make_cfg("http://10.0.0.10:80")
        tu = resolve_plugin("gpustack-token-usage")
        lb = resolve_plugin("gpustack-lb")
        ext = resolve_plugin("gpustack-ext-auth")

        api = FakeExtensionsApi(
            [
                _cr_dict("gpustack-token-usage", tu.get_path(cfg)),
                _cr_dict("gpustack-model-mapper", lb.get_path(cfg)),
                _cr_dict("gpustack-lb", lb.get_path(cfg)),
                _cr_dict("custom-ext-auth", ext.get_path(cfg), managed=False),
            ]
        )

        probed_urls: List[str] = []

        async def fake_probe(url: str, sha: str, timeout: float):
            probed_urls.append(url)
            return True, "ok"

        updated = await refresh_http_wasm_plugins(
            cfg,
            api=api,
            required_successes=2,
            stability_interval=0.001,
            initial_backoff=0.001,
            max_backoff=0.005,
            post_write_watch_duration=0.0,
            discovery_window=0.0,
            probe_fn=fake_probe,
        )

        assert set(updated) == {
            "gpustack-token-usage",
            "gpustack-model-mapper",
            "gpustack-lb",
        }
        assert probed_urls.count(tu.get_path(cfg)) == 2
        assert probed_urls.count(lb.get_path(cfg)) == 2
        assert ext.get_path(cfg) not in probed_urls

        for name, expected_sha in [
            ("gpustack-token-usage", tu.get_local_sha256()),
            ("gpustack-model-mapper", lb.get_local_sha256()),
            ("gpustack-lb", lb.get_local_sha256()),
        ]:
            obj = await api.get_wasmplugin("higress-system", name)
            assert obj["spec"]["sha256"] == expected_sha
        unmanaged = await api.get_wasmplugin("higress-system", "custom-ext-auth")
        assert "sha256" not in unmanaged["spec"]

    @pytest.mark.asyncio
    async def test_idempotent_when_sha256_already_present_and_handles_409_conflict(
        self,
    ):
        cfg = _make_cfg("http://10.0.0.10:80")
        tu = resolve_plugin("gpustack-token-usage")
        ext = resolve_plugin("gpustack-ext-auth")

        api = FakeExtensionsApi(
            [
                _cr_dict(
                    "gpustack-token-usage",
                    tu.get_path(cfg),
                    sha256=tu.get_local_sha256(),
                ),
                _cr_dict("gpustack-llm-ext-auth", ext.get_path(cfg)),
            ]
        )
        api.conflict_once.add("gpustack-llm-ext-auth")

        async def ok_probe(url: str, sha: str, timeout: float):
            assert url == ext.get_path(cfg)
            return True, "ok"

        with patch(
            "gpustack.gateway.utils.ensure_wasm_plugin.retry.wait", return_value=0
        ):
            updated = await refresh_http_wasm_plugins(
                cfg,
                api=api,
                required_successes=2,
                stability_interval=0.001,
                initial_backoff=0.001,
                max_backoff=0.005,
                post_write_watch_duration=0.0,
                discovery_window=0.0,
                probe_fn=ok_probe,
            )

        assert updated == ["gpustack-llm-ext-auth"]
        assert "gpustack-token-usage" not in api.edit_calls
        assert api.edit_calls.count("gpustack-llm-ext-auth") == 2
        stored = await api.get_wasmplugin("higress-system", "gpustack-llm-ext-auth")
        assert stored["spec"]["sha256"] == ext.get_local_sha256()

    @pytest.mark.asyncio
    async def test_post_write_watch_detects_lingering_old_server_and_retriggers(self):
        cfg = _make_cfg("http://10.0.0.10:80")
        tu = resolve_plugin("gpustack-token-usage")
        tu_sha = tu.get_local_sha256()
        api = FakeExtensionsApi([_cr_dict("gpustack-token-usage", tu.get_path(cfg))])

        # 2 initial lucky matches -> premature write #1 (sha256=tu_sha).
        # Next watch probe hits lingering old server (404) -> returns to waiting.
        # One more 404, then 2 consecutive matches -> clear sha256 + re-set sha256.
        # Remaining watch probes return ok -> exits cleanly.
        outcomes = [
            (True, "ok"),
            (True, "ok"),
            (False, "HTTP 404"),
            (False, "HTTP 404"),
            (True, "ok"),
            (True, "ok"),
        ]
        idx = [0]

        async def scripted_probe(url: str, sha: str, timeout: float):
            if idx[0] < len(outcomes):
                res = outcomes[idx[0]]
                idx[0] += 1
                return res
            return True, "ok"

        fake_now = [0.0]

        async def fake_sleep(delay: float):
            fake_now[0] += delay

        with (
            patch(
                "gpustack.gateway.plugin_refresh.time.monotonic",
                side_effect=lambda: fake_now[0],
            ),
            patch(
                "gpustack.gateway.plugin_refresh.asyncio.sleep", side_effect=fake_sleep
            ),
        ):
            updated = await refresh_http_wasm_plugins(
                cfg,
                api=api,
                required_successes=2,
                stability_interval=7.5,
                initial_backoff=2.0,
                max_backoff=8.0,
                post_write_watch_duration=30.0,
                post_write_probe_interval=15.0,
                retrigger_pause=1.0,
                relist_interval=60.0,
                discovery_window=0.0,
                probe_fn=scripted_probe,
            )

        assert updated == ["gpustack-token-usage"]
        # Sequence of writes: initial set -> retrigger clear (None) -> retrigger set.
        assert api.edit_sha256_history == [
            ("gpustack-token-usage", tu_sha),
            ("gpustack-token-usage", None),
            ("gpustack-token-usage", tu_sha),
        ]
        stored = await api.get_wasmplugin("higress-system", "gpustack-token-usage")
        assert stored["spec"]["sha256"] == tu_sha

    @pytest.mark.asyncio
    async def test_post_write_retriggers_are_capped_and_do_not_loop_forever(self):
        cfg = _make_cfg("http://10.0.0.10:80")
        tu = resolve_plugin("gpustack-token-usage")
        api = FakeExtensionsApi([_cr_dict("gpustack-token-usage", tu.get_path(cfg))])

        # Always pass waiting (1 probe), always fail watching (1 probe).
        calls = [0]

        async def flapping_probe(url: str, sha: str, timeout: float):
            calls[0] += 1
            return (calls[0] % 2 == 1), ("ok" if calls[0] % 2 == 1 else "HTTP 404")

        fake_now = [0.0]

        async def fake_sleep(delay: float):
            fake_now[0] += delay

        with (
            patch(
                "gpustack.gateway.plugin_refresh.time.monotonic",
                side_effect=lambda: fake_now[0],
            ),
            patch(
                "gpustack.gateway.plugin_refresh.asyncio.sleep", side_effect=fake_sleep
            ),
        ):
            await refresh_http_wasm_plugins(
                cfg,
                api=api,
                required_successes=1,
                stability_interval=1.0,
                initial_backoff=1.0,
                max_backoff=2.0,
                post_write_watch_duration=10.0,
                post_write_probe_interval=5.0,
                retrigger_pause=0.5,
                max_retriggers=2,
                relist_interval=60.0,
                discovery_window=0.0,
                probe_fn=flapping_probe,
            )

        # Initial set (1) + 2 re-triggers (clear+set each = 4) = 5 writes total.
        assert len(api.edit_sha256_history) == 5

    @pytest.mark.asyncio
    async def test_dynamically_discovers_late_created_and_cleared_plugin_crs(self):
        cfg = _make_cfg("http://10.0.0.10:80")
        tu = resolve_plugin("gpustack-token-usage")
        ip_acl = resolve_plugin("gpustack-ip-acl")

        # Startup begins with only core CR already stamped; gpustack-ip-acl
        # is created later by the leader during the discovery window.
        api = FakeExtensionsApi(
            [
                _cr_dict(
                    "gpustack-token-usage",
                    tu.get_path(cfg),
                    sha256=tu.get_local_sha256(),
                )
            ]
        )
        fake_now = [0.0]
        added_late = [False]
        cleared_once = [False]

        async def fake_sleep(delay: float):
            fake_now[0] += delay
            if not added_late[0] and fake_now[0] >= 15.0:
                added_late[0] = True
                api.add_cr(_cr_dict("gpustack-ip-acl", ip_acl.get_path(cfg)))
            if (
                not cleared_once[0]
                and fake_now[0] >= 40.0
                and ("higress-system", "gpustack-ip-acl") in api.objects
            ):
                cleared_once[0] = True
                # Simulate leader restart clearing spec.sha256 on gpustack-ip-acl.
                api.objects[("higress-system", "gpustack-ip-acl")]["spec"].pop(
                    "sha256", None
                )

        async def ok_probe(url: str, sha: str, timeout: float):
            return True, "ok"

        with (
            patch(
                "gpustack.gateway.plugin_refresh.time.monotonic",
                side_effect=lambda: fake_now[0],
            ),
            patch(
                "gpustack.gateway.plugin_refresh.asyncio.sleep", side_effect=fake_sleep
            ),
        ):
            updated = await refresh_http_wasm_plugins(
                cfg,
                api=api,
                required_successes=2,
                stability_interval=5.0,
                initial_backoff=2.0,
                max_backoff=8.0,
                post_write_watch_duration=30.0,
                post_write_probe_interval=15.0,
                relist_interval=15.0,
                discovery_window=60.0,
                probe_fn=ok_probe,
            )

        assert updated == ["gpustack-ip-acl"]
        # Written once when first discovered, then once more after leader cleared sha256.
        assert api.edit_calls.count("gpustack-ip-acl") == 2
        stored = await api.get_wasmplugin("higress-system", "gpustack-ip-acl")
        assert stored["spec"]["sha256"] == ip_acl.get_local_sha256()

    @pytest.mark.asyncio
    async def test_does_not_stamp_old_sha256_if_cr_url_moved_to_newer_version(self):
        cfg = _make_cfg("http://10.0.0.10:80")
        tu = resolve_plugin("gpustack-token-usage")
        api = FakeExtensionsApi([_cr_dict("gpustack-token-usage", tu.get_path(cfg))])

        async def probe_while_newer_server_upgrades(url: str, sha: str, timeout: float):
            api.objects[("higress-system", "gpustack-token-usage")]["spec"][
                "url"
            ] = "http://10.0.0.10:80/wasm-plugins/gpustack-token-usage/9.9.9/plugin.wasm"
            return True, "ok"

        updated = await refresh_http_wasm_plugins(
            cfg,
            api=api,
            required_successes=2,
            stability_interval=0.001,
            initial_backoff=0.001,
            max_backoff=0.005,
            post_write_watch_duration=0.0,
            discovery_window=0.0,
            probe_fn=probe_while_newer_server_upgrades,
        )

        assert updated == []
        assert api.edit_calls == []
        stored = await api.get_wasmplugin("higress-system", "gpustack-token-usage")
        assert stored["spec"]["url"].endswith("/9.9.9/plugin.wasm")
        assert "sha256" not in stored["spec"]

    @pytest.mark.asyncio
    async def test_combined_warning_growing_pauses_capped_at_one_hour_and_slow_backoff(
        self, caplog
    ):
        cfg = _make_cfg("http://10.0.0.10:80")
        tu = resolve_plugin("gpustack-token-usage")
        ext = resolve_plugin("gpustack-ext-auth")
        api = FakeExtensionsApi(
            [
                _cr_dict("gpustack-token-usage", tu.get_path(cfg)),
                _cr_dict("gpustack-llm-ext-auth", ext.get_path(cfg)),
            ]
        )

        fake_now = [0.0]
        warn_times: List[float] = []
        probe_times_tu: List[float] = []

        async def fake_sleep(delay: float):
            fake_now[0] += delay

        async def failing_for_3_hours_then_ok(url: str, sha: str, timeout: float):
            if url == tu.get_path(cfg):
                probe_times_tu.append(fake_now[0])
            # Fail for 3 hours (10800s), then succeed.
            if fake_now[0] < 10800.0:
                return False, "HTTP 404"
            return True, "ok"

        orig_warn = logging.getLogger("gpustack.gateway.plugins").warning

        def track_warn(msg, *args, **kwargs):
            if "Gateway plugins have not stabilized" in str(msg):
                warn_times.append(fake_now[0])
            return orig_warn(msg, *args, **kwargs)

        with (
            patch(
                "gpustack.gateway.plugin_refresh.time.monotonic",
                side_effect=lambda: fake_now[0],
            ),
            patch(
                "gpustack.gateway.plugin_refresh.asyncio.sleep", side_effect=fake_sleep
            ),
            patch(
                "gpustack.gateway.plugin_refresh.logger.warning", side_effect=track_warn
            ),
            caplog.at_level(logging.WARNING, logger="gpustack.gateway.plugins"),
        ):
            updated = await refresh_http_wasm_plugins(
                cfg,
                api=api,
                required_successes=2,
                stability_interval=7.5,
                initial_backoff=2.0,
                max_backoff=30.0,
                persistent_max_backoff=300.0,
                warn_after=600.0,
                max_warn_interval=3600.0,
                post_write_watch_duration=0.0,
                relist_interval=300.0,
                discovery_window=0.0,
                probe_fn=failing_for_3_hours_then_ok,
            )

        assert set(updated) == {"gpustack-token-usage", "gpustack-llm-ext-auth"}
        # Every warning is ONE combined line naming BOTH plugins (not separate lines).
        combined = [
            r.message
            for r in caplog.records
            if "Gateway plugins have not stabilized" in r.message
        ]
        assert len(combined) == len(warn_times)
        assert all(
            "gpustack-ext-auth" in m and "gpustack-token-usage" in m for m in combined
        )
        # Growing pauses: 10m -> +10m -> +20m -> +40m -> +60m (capped at 1 hour).
        # Over 3 hours (10800s), at most 5 combined warnings total!
        assert 4 <= len(warn_times) <= 5
        gaps = [b - a for a, b in zip(warn_times, warn_times[1:])]
        assert gaps[0] >= 600.0
        assert gaps[1] >= 1200.0
        assert gaps[2] >= 2400.0
        assert gaps[-1] >= 3600.0

        # Persistent probe backoff slowed to 300s (not hammering every 30s for 3 hours).
        late_gaps = [
            b - a
            for a, b in zip(probe_times_tu, probe_times_tu[1:])
            if a >= 1800.0 and b < 10800.0
        ]
        assert late_gaps and all(g == pytest.approx(300.0) for g in late_gaps)

    @pytest.mark.asyncio
    async def test_custom_server_with_different_bytes_never_modifies_cr_until_cancelled(
        self,
    ):
        cfg = _make_cfg("http://custom-plugin-server.internal:8080")
        tu = resolve_plugin("gpustack-token-usage")
        api = FakeExtensionsApi([_cr_dict("gpustack-token-usage", tu.get_path(cfg))])
        probes = 0
        saw_mismatch = asyncio.Event()

        async def custom_bytes_probe(url: str, sha: str, timeout: float):
            nonlocal probes
            probes += 1
            if probes >= 3:
                saw_mismatch.set()
            return False, "sha256 mismatch (got 000000000000, expected ...)"

        task = asyncio.create_task(
            refresh_http_wasm_plugins(
                cfg,
                api=api,
                required_successes=2,
                stability_interval=0.001,
                initial_backoff=0.005,
                max_backoff=0.01,
                warn_after=600.0,
                post_write_watch_duration=0.0,
                discovery_window=0.0,
                probe_fn=custom_bytes_probe,
            )
        )
        await asyncio.wait_for(saw_mismatch.wait(), timeout=2.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert api.edit_calls == []
        stored = await api.get_wasmplugin("higress-system", "gpustack-token-usage")
        assert "sha256" not in stored["spec"]


class TestInitDiffAndNextUpgradeRollbackSafety:
    """Verify spec.sha256 preservation on same-version restarts and atomic
    clearing on upgrades or rollbacks across every built-in diff policy."""

    @pytest.mark.parametrize(
        "plugin_builder",
        [
            token_usage_plugin,
            ai_proxy_plugin,
            generic_proxy_router_plugin,
            ext_auth_plugin,
        ],
    )
    def test_same_url_matching_sha256_preserved_new_url_clears_sha256(
        self, plugin_builder
    ):
        cfg = _make_cfg("http://10.0.0.10:80")
        registry = MagicMock()
        registry.get_service_name.return_value = "gpustack.static"
        registry.port = 80
        with patch(
            "gpustack.gateway.get_gpustack_higress_registry", return_value=registry
        ):
            cr_name, expected_spec = plugin_builder(cfg)

        targets = http_refresh_targets(cfg)
        bundled_sha = targets[expected_spec.url].sha256
        diff = _spec_diff_for(cr_name, expected_spec, {}, bundled_sha256=bundled_sha)

        same_live = expected_spec.model_copy(update={"sha256": bundled_sha})
        restarted = diff(copy.deepcopy(same_live))
        assert restarted.url == expected_spec.url
        assert restarted.sha256 == bundled_sha

        old_live = expected_spec.model_copy(
            update={
                "url": expected_spec.url.replace("/plugin.wasm", "-old/plugin.wasm"),
                "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            }
        )
        upgraded = diff(copy.deepcopy(old_live))
        assert upgraded.url == expected_spec.url
        assert upgraded.sha256 is None

        older_diff = _spec_diff_for(cr_name, expected_spec, {}, bundled_sha256=None)
        newer_live = expected_spec.model_copy(
            update={
                "url": expected_spec.url.replace("/plugin.wasm", "-next/plugin.wasm"),
                "sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            }
        )
        rolled_back = older_diff(copy.deepcopy(newer_live))
        assert rolled_back.url == expected_spec.url
        assert rolled_back.sha256 is None


class TestServerRefreshLifecycle:
    @pytest.mark.asyncio
    async def test_refresh_task_cancels_cleanly_outside_async_tasks(self):
        cfg = _make_cfg("http://10.0.0.10:80", gateway_mode=GatewayModeEnum.external)
        srv = Server(config=cfg, worker_process=MagicMock())
        http_server = MagicMock()
        http_server.started = True
        http_server.should_exit = False

        started_event = asyncio.Event()
        cancelled_event = asyncio.Event()

        async def blocking_refresh(_cfg):
            started_event.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                cancelled_event.set()
                raise

        with patch(
            "gpustack.server.server.refresh_http_wasm_plugins",
            side_effect=blocking_refresh,
        ):
            srv._gateway_plugin_refresh_task = asyncio.create_task(
                srv._refresh_gateway_plugins(http_server)
            )
            await asyncio.wait_for(started_event.wait(), timeout=2.0)
            assert srv._gateway_plugin_refresh_task not in srv._async_tasks
            await srv._cancel_gateway_plugin_refresh()

        assert cancelled_event.is_set()
        assert srv._gateway_plugin_refresh_task.cancelled()

    @pytest.mark.asyncio
    async def test_embedded_mode_skips_background_refresh(self):
        cfg = _make_cfg("http://127.0.0.1:80", gateway_mode=GatewayModeEnum.embedded)
        srv = Server(config=cfg, worker_process=MagicMock())
        http_server = MagicMock()
        http_server.started = True
        http_server.should_exit = False

        with patch(
            "gpustack.server.server.refresh_http_wasm_plugins", new_callable=AsyncMock
        ) as mock_refresh:
            await srv._refresh_gateway_plugins(http_server)

        mock_refresh.assert_not_called()

    @pytest.mark.asyncio
    async def test_refresh_exception_does_not_fail_server(self, caplog):
        cfg = _make_cfg("http://10.0.0.10:80", gateway_mode=GatewayModeEnum.external)
        srv = Server(config=cfg, worker_process=MagicMock())
        http_server = MagicMock()
        http_server.started = True
        http_server.should_exit = False

        with (
            patch(
                "gpustack.server.server.refresh_http_wasm_plugins",
                side_effect=RuntimeError("apiserver unreachable"),
            ),
            caplog.at_level(logging.WARNING, logger="gpustack.server.server"),
        ):
            await srv._refresh_gateway_plugins(http_server)

        assert "Background gateway plugin refresh failed" in caplog.text

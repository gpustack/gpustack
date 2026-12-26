"""Having the gateway fetch the plugins of this server once it serves them.

See ``refresh_http_wasm_plugins``.
"""

import asyncio
import hashlib
import logging
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import aiohttp
from kubernetes_asyncio import client as k8s_client

from gpustack.config.config import Config
from gpustack.gateway.client import ExtensionsHigressIoV1Api, WasmPluginSpec
from gpustack.gateway.labels_annotations import managed_labels, match_labels
from gpustack.gateway.plugins import (
    plugin_entry,
    supported_plugins,
    use_local_plugin_modules,
)
from gpustack.gateway.utils import ensure_wasm_plugin
from gpustack.schemas.config import GatewayModeEnum

# It logs under the same name as the rest of what is done about the plugins.
logger = logging.getLogger("gpustack.gateway.plugins")

# Defaults for post-startup HTTP WasmPlugin verification and spec.sha256 refresh.
# Five consecutive probes separated by 7.5s span 30s on fresh TCP connections so
# a single lucky hit behind a VIP cannot pass while older servers still answer.
HTTP_PLUGIN_REFRESH_REQUIRED_SUCCESSES = 5
HTTP_PLUGIN_REFRESH_STABILITY_INTERVAL = 7.5
HTTP_PLUGIN_REFRESH_INITIAL_BACKOFF = 2.0
HTTP_PLUGIN_REFRESH_MAX_BACKOFF = 30.0
HTTP_PLUGIN_REFRESH_PERSISTENT_MAX_BACKOFF = 300.0
HTTP_PLUGIN_REFRESH_WARN_AFTER = 600.0
HTTP_PLUGIN_REFRESH_MAX_WARN_INTERVAL = 3600.0
HTTP_PLUGIN_REFRESH_POST_WRITE_WATCH = 300.0
HTTP_PLUGIN_REFRESH_POST_WRITE_INTERVAL = 15.0
HTTP_PLUGIN_REFRESH_RETRIGGER_PAUSE = 1.0
HTTP_PLUGIN_REFRESH_MAX_RETRIGGERS = 5
HTTP_PLUGIN_REFRESH_RELIST_INTERVAL = 15.0
HTTP_PLUGIN_REFRESH_DISCOVERY_WINDOW = 60.0
HTTP_PLUGIN_REFRESH_PROBE_TIMEOUT = 15.0


@dataclass(frozen=True)
class HttpPluginTarget:
    """Bundled HTTP-served plugin eligible for post-startup spec.sha256 refresh."""

    name: str
    url: str
    sha256: str


@dataclass
class _UrlRefreshState:
    """Mutable per-URL refresh state tracked by the background coordinator."""

    phase: str = "waiting"  # "waiting" | "watching" | "done"
    consecutive_ok: int = 0
    needs_retrigger: bool = False
    retrigger_count: int = 0
    watch_until: float = 0.0
    next_probe_at: float = 0.0
    backoff: float = HTTP_PLUGIN_REFRESH_INITIAL_BACKOFF
    failing_since: Optional[float] = None
    last_error: str = ""
    cr_names: Optional[List[str]] = None


@dataclass(frozen=True)
class _RefreshPolicy:
    """Timing and retry knobs for the HTTP WasmPlugin refresh coordinator."""

    required_successes: int
    stability_interval: float
    initial_backoff: float
    max_backoff: float
    persistent_max_backoff: float
    warn_after: float
    max_warn_interval: float
    post_write_watch_duration: float
    post_write_probe_interval: float
    retrigger_pause: float
    max_retriggers: int
    relist_interval: float
    discovery_window: float
    probe_timeout: float


def _classify_http_refresh_targets(
    cfg: Optional[Config],
) -> Tuple[Dict[str, HttpPluginTarget], List[str]]:
    """Return ``(eligible_targets_by_url, skipped_descriptions)``."""
    if cfg is None or cfg.gateway_mode not in (
        GatewayModeEnum.external,
        GatewayModeEnum.incluster,
    ):
        return {}, []
    if use_local_plugin_modules(cfg):
        return {}, []

    targets: Dict[str, HttpPluginTarget] = {}
    skipped: List[str] = []
    for plugin in supported_plugins:
        entry = plugin_entry(plugin.name, cfg)
        if entry is not None and entry.url:
            scheme = urlparse(entry.url).scheme
            reason = "oci url" if scheme == "oci" else "custom url"
            skipped.append(f"{plugin.name} ({reason})")
            continue
        if entry is not None and entry.sha256:
            skipped.append(f"{plugin.name} (preset sha256)")
            continue
        url = plugin.get_path(cfg)
        if not url.startswith(("http://", "https://")):
            scheme = urlparse(url).scheme or "non-http"
            skipped.append(f"{plugin.name} ({scheme} url)")
            continue
        sha256 = plugin.get_local_sha256()
        if sha256 is None:
            continue
        targets[url] = HttpPluginTarget(name=plugin.name, url=url, sha256=sha256)
    return targets, skipped


def http_refresh_targets(cfg: Optional[Config]) -> Dict[str, HttpPluginTarget]:
    """Return ``{url: HttpPluginTarget}`` for bundled plugins fetched over HTTP.

    Active only in ``external`` and ``incluster`` modes where the gateway fetches
    bundled modules over HTTP. Embedded mode (local ``file://`` modules),
    disabled mode, per-plugin operator overrides (``gateway_plugin.<name>.url``
    or ``.sha256``), and non-HTTP schemes are excluded.
    """
    targets, _ = _classify_http_refresh_targets(cfg)
    return targets


async def probe_http_plugin_sha256(
    url: str,
    expected_sha256: str,
    timeout: float = HTTP_PLUGIN_REFRESH_PROBE_TIMEOUT,
) -> Tuple[bool, str]:
    """Fetch ``url`` on a new connection and verify its body SHA-256."""
    connector = aiohttp.TCPConnector(force_close=True)
    try:
        async with aiohttp.ClientSession(
            connector=connector,
            timeout=aiohttp.ClientTimeout(total=timeout),
        ) as session:
            async with session.get(url, headers={"Connection": "close"}) as resp:
                if resp.status != 200:
                    return False, f"HTTP {resp.status}"
                hasher = hashlib.sha256()
                async for chunk in resp.content.iter_chunked(65536):
                    hasher.update(chunk)
                actual = hasher.hexdigest()
                if actual != expected_sha256:
                    return (
                        False,
                        f"sha256 mismatch (got {actual[:12]}, expected {expected_sha256[:12]})",
                    )
                return True, "ok"
    except asyncio.CancelledError:
        raise
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def _managed_crs_by_url(
    items: List[Dict[str, Any]],
    targets: Dict[str, HttpPluginTarget],
) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    """Partition managed CRs referencing bundled HTTP URLs into all vs mismatched."""
    all_by_url: Dict[str, List[str]] = {}
    mismatched_by_url: Dict[str, List[str]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        metadata = item.get("metadata") or {}
        if not match_labels(metadata.get("labels"), managed_labels):
            continue
        cr_name = metadata.get("name")
        spec = item.get("spec") or {}
        url = spec.get("url")
        if not cr_name or not url or url not in targets:
            continue
        all_by_url.setdefault(url, []).append(cr_name)
        if spec.get("sha256") != targets[url].sha256:
            mismatched_by_url.setdefault(url, []).append(cr_name)
    return all_by_url, mismatched_by_url


def _make_sha256_refresh_diff(
    target: HttpPluginTarget,
    *,
    clear: bool = False,
) -> Callable[[Optional[WasmPluginSpec]], Optional[WasmPluginSpec]]:
    """Build a spec_diff that sets or clears ``spec.sha256`` while ``spec.url`` matches."""

    def _diff(current_spec: Optional[WasmPluginSpec]) -> Optional[WasmPluginSpec]:
        if current_spec is None or current_spec.url != target.url:
            return None
        desired = None if clear else target.sha256
        if current_spec.sha256 == desired:
            return current_spec
        current_spec.sha256 = desired
        return current_spec

    return _diff


async def _apply_sha256_once(
    api: ExtensionsHigressIoV1Api,
    namespace: str,
    target: HttpPluginTarget,
    *,
    retrigger: bool,
    retrigger_pause: float,
) -> List[str]:
    """Write ``spec.sha256`` onto managed CRs referencing ``target.url``.

    When ``retrigger`` is True, clears any already-matching ``spec.sha256``
    first and pauses briefly before re-applying so Pilot observes a genuine
    spec transition and emits a fresh ECDS push.
    """
    listing = await api.list_wasmplugins(namespace=namespace)
    all_by_url, mismatched_by_url = _managed_crs_by_url(
        listing.get("items") or [], {target.url: target}
    )
    all_names = all_by_url.get(target.url) or []
    if not all_names:
        return []

    mismatched_set = set(mismatched_by_url.get(target.url) or [])
    if retrigger:
        already_stamped = [name for name in all_names if name not in mismatched_set]
        if already_stamped:
            clear_diff = _make_sha256_refresh_diff(target, clear=True)
            for cr_name in already_stamped:
                await ensure_wasm_plugin(
                    api=api,
                    name=cr_name,
                    namespace=namespace,
                    spec_diff=clear_diff,
                )
            if retrigger_pause > 0:
                await asyncio.sleep(retrigger_pause)
        to_stamp = all_names
    else:
        to_stamp = mismatched_by_url.get(target.url) or []

    if not to_stamp:
        return []

    set_diff = _make_sha256_refresh_diff(target, clear=False)
    for cr_name in to_stamp:
        await ensure_wasm_plugin(
            api=api,
            name=cr_name,
            namespace=namespace,
            spec_diff=set_diff,
        )
    logger.info(
        "Refreshed spec.sha256 for gateway plugin %s on WasmPlugin CR(s): %s",
        target.name,
        ", ".join(to_stamp),
    )
    return to_stamp


def _sync_tracked_states(
    states: Dict[str, _UrlRefreshState],
    all_by_url: Dict[str, List[str]],
    mismatched_by_url: Dict[str, List[str]],
    *,
    now: float,
    initial_backoff: float,
) -> None:
    """Reconcile tracked per-URL refresh states with the latest WasmPlugin listing."""
    for url in list(states):
        if url not in all_by_url:
            del states[url]

    for url, names in all_by_url.items():
        mismatched = mismatched_by_url.get(url)
        state = states.get(url)
        if state is None:
            if mismatched:
                states[url] = _UrlRefreshState(
                    phase="waiting",
                    next_probe_at=now,
                    backoff=initial_backoff,
                    cr_names=list(mismatched),
                )
            continue
        state.cr_names = list(mismatched or names)
        if mismatched and state.phase != "waiting":
            # A newly created CR shares this URL or a leader write cleared
            # spec.sha256; re-verify and stamp again.
            state.phase = "waiting"
            state.consecutive_ok = 0
            state.needs_retrigger = False
            state.backoff = initial_backoff
            state.next_probe_at = now


def _record_probe_failure(
    state: _UrlRefreshState,
    target: HttpPluginTarget,
    detail: str,
    *,
    now: float,
    policy: _RefreshPolicy,
) -> None:
    """Update per-URL state after a failed probe in either waiting or watching phase."""
    if state.phase == "watching":
        if state.retrigger_count >= policy.max_retriggers:
            logger.warning(
                "Gateway plugin %s (%s) failed post-write check (%s) after %d "
                "re-triggers; stopping post-write watch.",
                target.name,
                target.url,
                detail,
                state.retrigger_count,
            )
            state.phase = "done"
            return
        logger.info(
            "Gateway plugin %s (%s) failed post-write check (%s); waiting for "
            "rollout to stabilize before refreshing spec.sha256 again.",
            target.name,
            target.url,
            detail,
        )
        state.phase = "waiting"
        state.needs_retrigger = True
        state.consecutive_ok = 0
        state.failing_since = now
        state.last_error = detail
        state.backoff = policy.initial_backoff
        state.next_probe_at = now + state.backoff
        state.backoff = min(state.backoff * 2, policy.max_backoff)
        return

    state.consecutive_ok = 0
    state.last_error = detail
    if state.failing_since is None:
        state.failing_since = now
    cap = (
        policy.persistent_max_backoff
        if policy.warn_after > 0 and (now - state.failing_since) >= policy.warn_after
        else policy.max_backoff
    )
    delay = min(state.backoff, cap)
    state.next_probe_at = now + delay
    state.backoff = min(state.backoff * 2, cap)


async def _handle_probe_outcome(
    extensions_api: ExtensionsHigressIoV1Api,
    namespace: str,
    state: _UrlRefreshState,
    target: HttpPluginTarget,
    ok: bool,
    detail: str,
    *,
    now: float,
    policy: _RefreshPolicy,
) -> List[str]:
    """Apply one probe outcome to ``state`` and return any CR names updated."""
    if not ok:
        _record_probe_failure(state, target, detail, now=now, policy=policy)
        return []

    if state.phase == "watching":
        if now >= state.watch_until:
            state.phase = "done"
        else:
            state.next_probe_at = min(
                now + policy.post_write_probe_interval, state.watch_until
            )
        return []

    state.consecutive_ok += 1
    state.backoff = policy.initial_backoff
    state.failing_since = None
    state.last_error = ""
    if state.consecutive_ok < policy.required_successes:
        state.next_probe_at = now + policy.stability_interval
        return []

    try:
        stamped = await _apply_sha256_once(
            extensions_api,
            namespace,
            target,
            retrigger=state.needs_retrigger,
            retrigger_pause=policy.retrigger_pause,
        )
    except asyncio.CancelledError:
        raise
    except Exception as e:
        logger.warning(
            "Failed to update spec.sha256 for gateway plugin %s (%s); "
            "retrying in %.1fs.",
            target.name,
            e,
            state.backoff,
        )
        state.next_probe_at = now + state.backoff
        state.backoff = min(state.backoff * 2, policy.max_backoff)
        return []

    if state.needs_retrigger:
        state.needs_retrigger = False
        state.retrigger_count += 1
    finished_at = time.monotonic()
    if policy.post_write_watch_duration > 0:
        state.phase = "watching"
        state.watch_until = finished_at + policy.post_write_watch_duration
        state.next_probe_at = min(
            finished_at + policy.post_write_probe_interval, state.watch_until
        )
    else:
        state.phase = "done"
    return stamped


def _maybe_emit_combined_warning(
    states: Dict[str, _UrlRefreshState],
    targets: Dict[str, HttpPluginTarget],
    *,
    now: float,
    policy: _RefreshPolicy,
    next_warn_at: float,
    warn_pause: float,
) -> Tuple[float, float]:
    """Emit one combined warning across all persistently failing plugins."""
    failing = [
        (url, state)
        for url, state in states.items()
        if state.phase == "waiting"
        and state.failing_since is not None
        and policy.warn_after > 0
        and (now - state.failing_since) >= policy.warn_after
    ]
    if not failing:
        return 0.0, policy.warn_after
    if next_warn_at != 0.0 and now < next_warn_at:
        return next_warn_at, warn_pause

    failing.sort(key=lambda pair: targets[pair[0]].name)
    max_elapsed = max(
        now - st.failing_since for _, st in failing if st.failing_since is not None
    )
    details = ", ".join(f"{targets[u].name} ({st.last_error})" for u, st in failing)
    logger.warning(
        "Gateway plugins have not stabilized after %.0fs (%d pending): %s; "
        "will keep retrying.",
        max_elapsed,
        len(failing),
        details,
    )
    return now + warn_pause, min(warn_pause * 2, policy.max_warn_interval)


def _next_wakeup_delay(
    states: Dict[str, _UrlRefreshState],
    *,
    now: float,
    next_relist_at: float,
    discovery_deadline: float,
) -> Optional[float]:
    """Seconds until the next due probe, relist, or discovery end, or None if finished."""
    deadlines: List[float] = []
    has_active = False
    for state in states.values():
        if state.phase in ("waiting", "watching"):
            has_active = True
            deadlines.append(state.next_probe_at)
    if has_active:
        deadlines.append(next_relist_at)
    elif now < discovery_deadline:
        deadlines.append(min(next_relist_at, discovery_deadline))
    else:
        return None
    return max(0.0, min(deadlines) - now)


async def _run_http_refresh_loop(
    extensions_api: ExtensionsHigressIoV1Api,
    namespace: str,
    targets: Dict[str, HttpPluginTarget],
    *,
    policy: _RefreshPolicy,
    probe_fn: Callable[[str, str, float], Awaitable[Tuple[bool, str]]],
) -> List[str]:
    """Coordinate dynamic CR discovery, stability probing, writes, and post-write watch."""
    states: Dict[str, _UrlRefreshState] = {}
    updated_set: List[str] = []
    started = time.monotonic()
    discovery_deadline = started + max(0.0, policy.discovery_window)
    next_relist_at = started
    list_backoff = policy.initial_backoff
    next_warn_at = 0.0
    warn_pause = policy.warn_after

    while True:
        now = time.monotonic()
        if now >= next_relist_at:
            try:
                listing = await extensions_api.list_wasmplugins(namespace=namespace)
                all_by_url, mismatched_by_url = _managed_crs_by_url(
                    listing.get("items") or [], targets
                )
                _sync_tracked_states(
                    states,
                    all_by_url,
                    mismatched_by_url,
                    now=now,
                    initial_backoff=policy.initial_backoff,
                )
                list_backoff = policy.initial_backoff
                next_relist_at = now + policy.relist_interval
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning(
                    "Failed to list WasmPlugins in namespace %s for plugin refresh "
                    "(%s); retrying in %.1fs.",
                    namespace,
                    e,
                    list_backoff,
                )
                await asyncio.sleep(list_backoff)
                list_backoff = min(list_backoff * 2, policy.max_backoff)
                continue

        for state in states.values():
            if state.phase == "watching" and now >= state.watch_until:
                state.phase = "done"

        due_urls = [
            url
            for url, state in states.items()
            if state.phase in ("waiting", "watching") and now >= state.next_probe_at
        ]
        if due_urls:
            probe_results = await asyncio.gather(
                *(
                    probe_fn(url, targets[url].sha256, policy.probe_timeout)
                    for url in due_urls
                )
            )
            now = time.monotonic()
            for url, (ok, detail) in zip(due_urls, probe_results):
                state = states.get(url)
                if state is None:
                    continue
                stamped = await _handle_probe_outcome(
                    extensions_api,
                    namespace,
                    state,
                    targets[url],
                    ok,
                    detail,
                    now=now,
                    policy=policy,
                )
                for name in stamped:
                    if name not in updated_set:
                        updated_set.append(name)

        now = time.monotonic()
        next_warn_at, warn_pause = _maybe_emit_combined_warning(
            states,
            targets,
            now=now,
            policy=policy,
            next_warn_at=next_warn_at,
            warn_pause=warn_pause,
        )
        delay = _next_wakeup_delay(
            states,
            now=now,
            next_relist_at=next_relist_at,
            discovery_deadline=discovery_deadline,
        )
        if delay is None:
            return updated_set
        await asyncio.sleep(delay)


async def refresh_http_wasm_plugins(
    cfg: Optional[Config],
    *,
    api: Optional[ExtensionsHigressIoV1Api] = None,
    required_successes: int = HTTP_PLUGIN_REFRESH_REQUIRED_SUCCESSES,
    stability_interval: float = HTTP_PLUGIN_REFRESH_STABILITY_INTERVAL,
    initial_backoff: float = HTTP_PLUGIN_REFRESH_INITIAL_BACKOFF,
    max_backoff: float = HTTP_PLUGIN_REFRESH_MAX_BACKOFF,
    persistent_max_backoff: float = HTTP_PLUGIN_REFRESH_PERSISTENT_MAX_BACKOFF,
    warn_after: float = HTTP_PLUGIN_REFRESH_WARN_AFTER,
    max_warn_interval: float = HTTP_PLUGIN_REFRESH_MAX_WARN_INTERVAL,
    post_write_watch_duration: float = HTTP_PLUGIN_REFRESH_POST_WRITE_WATCH,
    post_write_probe_interval: float = HTTP_PLUGIN_REFRESH_POST_WRITE_INTERVAL,
    retrigger_pause: float = HTTP_PLUGIN_REFRESH_RETRIGGER_PAUSE,
    max_retriggers: int = HTTP_PLUGIN_REFRESH_MAX_RETRIGGERS,
    relist_interval: float = HTTP_PLUGIN_REFRESH_RELIST_INTERVAL,
    discovery_window: float = HTTP_PLUGIN_REFRESH_DISCOVERY_WINDOW,
    probe_timeout: float = HTTP_PLUGIN_REFRESH_PROBE_TIMEOUT,
    probe_fn: Optional[Callable[[str, str, float], Awaitable[Tuple[bool, str]]]] = None,
) -> List[str]:
    """Verify HTTP-served bundled WasmPlugins stabilize and stamp ``spec.sha256``.

    During a rolling upgrade behind a VIP or Service, Higress may fetch a newly
    published module URL once from an older server, receive HTTP 404, and keep
    running the previous module until a ``spec`` change triggers a fresh push.
    This task dynamically discovers managed WasmPlugin CRs, probes each bundled
    HTTP URL on fresh connections until ``required_successes`` consecutive
    responses match the local SHA-256, stamps ``spec.sha256``, and continues
    watching for ``post_write_watch_duration`` to detect any lingering older
    server and re-trigger a fresh push if needed.
    """
    targets, skipped = _classify_http_refresh_targets(cfg)
    if skipped:
        logger.info(
            "Skipping HTTP WasmPlugin refresh for %d plugin(s): %s",
            len(skipped),
            ", ".join(skipped),
        )
    if not targets:
        return []

    policy = _RefreshPolicy(
        required_successes=required_successes,
        stability_interval=stability_interval,
        initial_backoff=initial_backoff,
        max_backoff=max_backoff,
        persistent_max_backoff=persistent_max_backoff,
        warn_after=warn_after,
        max_warn_interval=max_warn_interval,
        post_write_watch_duration=post_write_watch_duration,
        post_write_probe_interval=post_write_probe_interval,
        retrigger_pause=retrigger_pause,
        max_retriggers=max_retriggers,
        relist_interval=relist_interval,
        discovery_window=discovery_window,
        probe_timeout=probe_timeout,
    )
    resolved_probe = probe_fn or probe_http_plugin_sha256
    namespace = cfg.gateway_namespace

    if api is not None:
        return await _run_http_refresh_loop(
            api, namespace, targets, policy=policy, probe_fn=resolved_probe
        )

    from gpustack.gateway import get_async_k8s_config

    k8s_cfg = get_async_k8s_config(cfg)
    if k8s_cfg is None:
        return []
    async with k8s_client.ApiClient(configuration=k8s_cfg) as api_client:
        return await _run_http_refresh_loop(
            ExtensionsHigressIoV1Api(api_client),
            namespace,
            targets,
            policy=policy,
            probe_fn=resolved_probe,
        )

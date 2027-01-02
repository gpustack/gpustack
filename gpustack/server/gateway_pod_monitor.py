import logging
from collections import deque

from kubernetes_asyncio import client, watch
from kubernetes_asyncio.client.exceptions import ApiException

from gpustack.config.config import Config
from gpustack.gateway import get_async_k8s_config
from gpustack.schemas.config import GatewayModeEnum

logger = logging.getLogger(__name__)


class GatewayPodMonitor:
    """Report Higress gateway OOM kills from the server leader."""

    def __init__(self, config: Config):
        self._config = config
        # Keep the current and previous termination across watch reconnects.
        self._reported: dict[str, deque] = {}

    async def start(self) -> None:
        if self._config.gateway_mode not in (
            GatewayModeEnum.incluster,
            GatewayModeEnum.external,
        ):
            return

        config = get_async_k8s_config(self._config)
        async with client.ApiClient(configuration=config) as api_client:
            api = client.CoreV1Api(api_client)
            while True:
                try:
                    await self._list_and_watch(api)
                except ApiException as exc:
                    if exc.status == 410:
                        # The resource version expired. Resume from a fresh list.
                        continue
                    if exc.status == 403:
                        logger.warning(
                            "Gateway OOM monitoring disabled until server restart. "
                            "Grant permission to list and watch pods in namespace %s.",
                            self._config.gateway_namespace,
                        )
                        return
                    raise

    async def _list_and_watch(self, api: client.CoreV1Api) -> None:
        selector = dict(
            namespace=self._config.gateway_namespace,
            label_selector="app=higress-gateway",
        )
        pods = await api.list_namespaced_pod(**selector, _request_timeout=30)
        active_uids = set()
        for pod in pods.items:
            if pod.metadata and pod.metadata.uid:
                active_uids.add(pod.metadata.uid)
            self._observe(pod)

        # Report visible terminations before retrying the list. Starting a
        # watch without a version could miss a restart since the snapshot.
        if not pods.metadata or not pods.metadata.resource_version:
            raise RuntimeError("Gateway Pod list is missing resourceVersion")

        # An incomplete snapshot cannot tell us which Pods disappeared.
        if len(active_uids) == len(pods.items):
            for uid in self._reported.keys() - active_uids:
                del self._reported[uid]

        async with watch.Watch() as watcher:
            async for event in watcher.stream(
                api.list_namespaced_pod,
                **selector,
                resource_version=pods.metadata.resource_version,
                timeout_seconds=300,
                _request_timeout=330,
            ):
                if event["type"] in ("ADDED", "MODIFIED", "DELETED"):
                    self._observe(event["object"])

    def _observe(self, pod: client.V1Pod) -> None:
        if not pod.status or not pod.metadata or not pod.metadata.uid:
            return
        for container in pod.status.container_statuses or ():
            if container.name != "higress-gateway":
                continue
            # The current termination precedes the next restart.
            for restart, state in enumerate(
                (container.last_state, container.state), start=container.restart_count
            ):
                terminated = state and state.terminated
                if not terminated or terminated.reason != "OOMKilled":
                    continue

                # One termination moves from state to lastState on restart.
                # Prefer its stable identity even during CrashLoopBackOff,
                # when the restart count may not have advanced yet.
                key = (
                    terminated.container_id or terminated.finished_at or max(1, restart)
                )
                seen = self._reported.setdefault(pod.metadata.uid, deque(maxlen=2))
                if key in seen:
                    continue
                seen.append(key)
                logger.warning(
                    "Gateway container OOMKilled namespace=%s pod=%s uid=%s "
                    "container=%s restart_count=%s exit_code=%s finished_at=%s",
                    pod.metadata.namespace,
                    pod.metadata.name,
                    pod.metadata.uid,
                    container.name,
                    container.restart_count,
                    terminated.exit_code,
                    terminated.finished_at,
                )

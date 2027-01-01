"""Taking a workload out of Kubernetes the way its owner allows.

A replica that GPUStack itself decides to stop is a voluntary disruption, so it
goes through the Eviction API, which holds it against the PodDisruptionBudgets
of the cluster. A Pod that may not go now is asked for again later and is never
deleted instead. That includes a cluster that does not permit evictions at all,
which waiting does not change, so it is logged as the error it is.
"""

import json
import logging
import threading
import time
from typing import Dict, List, NamedTuple, Optional

import kubernetes
import urllib3
from gpustack_runtime import envs as runtime_envs

from gpustack.worker.port_reservations import (
    _get_kubernetes_deployer,
    _is_kubernetes_deployer,
)

logger = logging.getLogger(__name__)

_WORKLOAD_LABEL = f"{runtime_envs.GPUSTACK_RUNTIME_DEPLOY_LABEL_PREFIX}/workload"
# Seconds until a refused eviction is tried again, and the most it grows to.
_FIRST_PAUSE = 10
_LONGEST_PAUSE = 300


class EvictionRefused(RuntimeError):
    """The cluster does not let the workload go for now."""


class _Refusal(NamedTuple):
    reason: str
    pause: float
    retry_at: float


def applies() -> bool:
    """Whether this Worker runs its workloads as Kubernetes Pods."""
    return _is_kubernetes_deployer()


class WorkloadEvictor:
    """Evicts Pods, waiting longer after each refusal."""

    def __init__(self) -> None:
        self._refusals: Dict[str, _Refusal] = {}
        self._lock = threading.Lock()

    def evict(self, name: str) -> None:
        """Ask the cluster to let every Pod of a workload go.

        Returns once all of them are leaving or gone.

        Raises:
            EvictionRefused: One has to stay for now, or it cannot be asked.
        """
        with self._lock:
            self._forget_old_refusals()
            refusal = self._refusals.get(name)
        if refusal is not None and time.monotonic() < refusal.retry_at:
            raise EvictionRefused(refusal.reason)
        try:
            reason = self._refused(name)
        except urllib3.exceptions.HTTPError as e:
            reason = f"The Kubernetes API does not answer: {type(e).__name__}"
        with self._lock:
            if reason is None:
                self._refusals.pop(name, None)
                return
            pause = (
                _FIRST_PAUSE
                if refusal is None
                else min(refusal.pause * 2, _LONGEST_PAUSE)
            )
            self._refusals[name] = _Refusal(reason, pause, time.monotonic() + pause)
        raise EvictionRefused(reason)

    def _forget_old_refusals(self) -> None:
        """Drop those of workloads that nobody asks for any more.

        They went some other way, and another workload may get the name.
        """
        oldest = time.monotonic() - _LONGEST_PAUSE
        self._refusals = {
            name: refusal
            for name, refusal in self._refusals.items()
            if refusal.retry_at >= oldest
        }

    def _refused(self, name: str) -> Optional[str]:
        """Why the workload stays, None when it goes."""
        api = _core_api()
        namespace = runtime_envs.GPUSTACK_RUNTIME_KUBERNETES_NAMESPACE
        reasons: List[str] = []
        try:
            pods = api.list_namespaced_pod(
                namespace=namespace, label_selector=f"{_WORKLOAD_LABEL}={name}"
            ).items
        except kubernetes.client.ApiException as e:
            if e.status == 403:
                return _forbidden(name, "pods", "list", e)
            return _explain(e)
        for pod in pods or []:
            if pod.metadata.deletion_timestamp is not None:
                continue
            try:
                api.create_namespaced_pod_eviction(
                    name=pod.metadata.name,
                    namespace=namespace,
                    body=kubernetes.client.V1Eviction(
                        metadata=kubernetes.client.V1ObjectMeta(
                            name=pod.metadata.name, namespace=namespace
                        ),
                        # This Pod, not another that has its name by now.
                        delete_options=kubernetes.client.V1DeleteOptions(
                            preconditions=kubernetes.client.V1Preconditions(
                                uid=pod.metadata.uid
                            )
                        ),
                    ),
                )
            except kubernetes.client.ApiException as e:
                if e.status == 403:
                    # Holds for every other Pod as well.
                    return _forbidden(name, "pods/eviction", "create", e)
                if e.status != 404:
                    reasons.append(_explain(e))
        return "; ".join(reasons) or None


def _core_api() -> kubernetes.client.CoreV1Api:
    return kubernetes.client.CoreV1Api(_get_kubernetes_deployer()._client)


def _forbidden(
    workload: str, resource: str, verb: str, error: kubernetes.client.ApiException
) -> str:
    """Log that the Worker lacks a permission, and say so as the reason."""
    reason = (
        f"The {resource} RBAC permission ({verb}) of the Worker is missing. "
        f"Apply the manifests of this version to the cluster. {_explain(error)}"
    )
    logger.error("Cannot evict workload %s: %s", workload, reason)
    return reason


def _explain(error: kubernetes.client.ApiException) -> str:
    """What the cluster answered, including the budget that stands in the way."""
    try:
        status = json.loads(error.body)
        causes = [c["message"] for c in (status.get("details") or {}).get("causes", [])]
        return " ".join([status["message"], *causes])
    except (TypeError, ValueError, KeyError, AttributeError):
        return f"{error.status} {error.reason}"

from __future__ import annotations

import http
import json
import logging
from dataclasses import dataclass, replace
from enum import Enum, auto
from typing import AsyncIterator, Callable, Dict, List, Optional, Set

from kubernetes_asyncio import client, watch

from .cluster_apis_util import (
    DEFAULT_SYSTEM_NAMESPACE,
    get_namespace_name,
    get_k8s_client,
)

from gpustack.k8s.pod_security import NAMESPACE_LABELS

logger = logging.getLogger(__name__)

_DEFAULT_GROUP = "worker.gpustack.ai"
_DEFAULT_VERSION = "v1"

# What that level is, and why, lives beside the other place namespaces are
# created: one definition, so a label added in one and not the other cannot
# leave a whole family of namespaces rejecting its own Pods.
_NAMESPACE_LABELS = NAMESPACE_LABELS


class _Scope(Enum):
    """Where a resource's objects live, which decides *which* namespace the
    generic helpers put on the wire — not merely whether they send one.

    The distinction between the two namespaced members is the reason this is
    an enum rather than a boolean: an Org-namespaced object is per-tenant and
    lands in a namespace GPUStack creates on demand, while a system-namespaced
    one lives beside the operator in the cluster's own system namespace, which
    GPUStack does not own and must never create.
    """

    CLUSTER = auto()
    ORG_NAMESPACED = auto()
    SYSTEM_NAMESPACED = auto()


@dataclass(frozen=True)
class _CRDSpec:
    """Identifies one resource: its GVR plus the scope its objects live at.

    ``group`` / ``version`` default to ``worker.gpustack.ai/v1`` because that
    is what every worker CRD uses; they are per-spec so a resource served by
    another operator API group can be addressed by the same client.
    """

    plural: str
    kind: str
    scope: _Scope
    group: str = _DEFAULT_GROUP
    version: str = _DEFAULT_VERSION

    @property
    def api_version(self) -> str:
        return f"{self.group}/{self.version}"


_SSH_PUBLIC_KEY = _CRDSpec(
    plural="instancesshpublickeys",
    kind="InstanceSSHPublicKey",
    scope=_Scope.ORG_NAMESPACED,
)
_PV_TYPE = _CRDSpec(
    plural="instancepersistentvolumetypes",
    kind="InstancePersistentVolumeType",
    scope=_Scope.CLUSTER,
)
_PV = _CRDSpec(
    plural="instancepersistentvolumes",
    kind="InstancePersistentVolume",
    scope=_Scope.ORG_NAMESPACED,
)
_INSTANCE_TYPE = _CRDSpec(
    plural="instancetypes",
    kind="InstanceType",
    scope=_Scope.CLUSTER,
)
_INSTANCE_TYPE_FLAVOR = _CRDSpec(
    plural="instancetypeflavors",
    kind="InstanceTypeFlavor",
    scope=_Scope.CLUSTER,
)
_INSTANCE = _CRDSpec(
    plural="instances",
    kind="Instance",
    scope=_Scope.ORG_NAMESPACED,
)
_DEVICES = _CRDSpec(
    plural="devices",
    kind="Devices",
    scope=_Scope.CLUSTER,
)
# ``v1`` cannot serve a write to Devices, see ``update_accelerator_pools``.
_DEVICES_STORED = replace(_DEVICES, version="v1alpha1")
# The operator's own settings catalog, and the only resource here outside
# ``worker.gpustack.ai``: it lives in ``gpustack.ai/v1``, namespaced beside the
# operator in the cluster's system namespace rather than in the per-Org
# namespace every other namespaced resource uses. Addressing the wrong
# namespace answers 404, which reads as "absent" everywhere below — see
# :meth:`ClusterOps.patch_setting_value`.
_SETTING = _CRDSpec(
    plural="settings",
    kind="Setting",
    scope=_Scope.SYSTEM_NAMESPACED,
    group="gpustack.ai",
)


ACCELERATOR_POOLS_ANNOTATION = "device.gpustack.ai/accelerator.pools"
"""On a node's Devices: which of its accelerators are set aside for which pool."""
_OPERATOR_SELECTOR = (
    "app.kubernetes.io/part-of=gpustack-operator,app.kubernetes.io/component=operator"
)
_CONFLICT_ATTEMPTS = 5


def accelerator_pools(devices: dict) -> Optional[Dict[str, str]]:
    """The pool of each accelerator of a node that is set aside, by its ID.

    Returns:
        None if the record cannot be read. The operator hands out no accelerator
        of such a node.
    """
    annotations = (devices.get("metadata") or {}).get("annotations") or {}
    raw = annotations.get(ACCELERATOR_POOLS_ANNOTATION)
    if raw is None:
        return {}
    try:
        pools = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(pools, dict) or not all(
        isinstance(pool, str) and pool.strip() and id.strip()
        for id, pool in pools.items()
    ):
        return None
    return pools


class ClusterOps:
    """Raw CRD client for a worker cluster, addressing each resource at the
    group/version its :class:`_CRDSpec` names (``worker.gpustack.ai/v1`` unless
    the spec says otherwise).

    Owns a :class:`kubernetes_asyncio.client.api_client.ApiClient` which must
    be closed. Use as an async context manager so the client is released on
    exit:

        async with ClusterOps(...) as ops:
            await ops.create_instance(...)

    The :func:`cluster_ops` factory is a thin alias kept for callers that
    prefer the explicit context-manager call style.
    """

    cluster_id: int
    cluster_owner_principal_identifier: str
    api_client: client.api_client.ApiClient
    org_namespace: str
    system_namespace: str

    def __init__(
        self,
        server_api_port: int,
        cluster_id: int,
        cluster_registration_token: str,
        cluster_owner_principal_identifier: str,
        system_namespace: Optional[str] = None,
    ):
        """``system_namespace`` is the cluster's ``k8s_options.namespace`` —
        where its operator runs — and is only consulted by
        :attr:`_Scope.SYSTEM_NAMESPACED` resources. It falls back to
        ``gpustack-system``, the same default the manifest renderer applies, so
        a caller that only touches cluster- or Org-scoped resources can leave
        it out.
        """
        self.cluster_id = cluster_id
        self.cluster_owner_principal_identifier = cluster_owner_principal_identifier
        self.api_client = get_k8s_client(
            server_api_port=server_api_port,
            cluster_id=cluster_id,
            cluster_registration_token=cluster_registration_token,
        )
        self.org_namespace = get_namespace_name(
            principal_identifier=cluster_owner_principal_identifier,
        )
        self.system_namespace = system_namespace or DEFAULT_SYSTEM_NAMESPACE

    async def __aenter__(self) -> "ClusterOps":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.close()

    async def close(self) -> None:
        await self.api_client.close()

    #
    # Generic CRD helpers
    #

    def _crd(self) -> client.CustomObjectsApi:
        return client.CustomObjectsApi(self.api_client)

    def _namespace(self, spec: _CRDSpec) -> Optional[str]:
        """The namespace ``spec``'s objects live in, or ``None`` when the
        resource is cluster-scoped and the call must go out without one."""
        if spec.scope is _Scope.ORG_NAMESPACED:
            return self.org_namespace
        if spec.scope is _Scope.SYSTEM_NAMESPACED:
            return self.system_namespace
        return None

    async def _read(self, spec: _CRDSpec, name: str) -> Optional[dict]:
        crd = self._crd()
        namespace = self._namespace(spec)
        try:
            if namespace is not None:
                return await crd.get_namespaced_custom_object(
                    group=spec.group,
                    version=spec.version,
                    plural=spec.plural,
                    namespace=namespace,
                    name=name,
                )
            return await crd.get_cluster_custom_object(
                group=spec.group,
                version=spec.version,
                plural=spec.plural,
                name=name,
            )
        except client.exceptions.ApiException as e:
            if e.status == http.HTTPStatus.NOT_FOUND:
                return None
            raise

    async def _list(
        self, spec: _CRDSpec, resource_version: Optional[str] = None
    ) -> dict:
        """List CRD objects. When ``resource_version`` is given it is passed
        through to the Kubernetes list call (e.g. resume/consistency hints)."""
        crd = self._crd()
        namespace = self._namespace(spec)
        kwargs = {}
        if resource_version is not None:
            kwargs["resource_version"] = resource_version
        if namespace is not None:
            return await crd.list_namespaced_custom_object(
                group=spec.group,
                version=spec.version,
                plural=spec.plural,
                namespace=namespace,
                **kwargs,
            )
        return await crd.list_cluster_custom_object(
            group=spec.group,
            version=spec.version,
            plural=spec.plural,
            **kwargs,
        )

    async def _watch(
        self, spec: _CRDSpec, resource_version: Optional[str] = None
    ) -> AsyncIterator[dict]:
        """Watch CRD objects, yielding native ``kubernetes_asyncio`` watch
        events (dicts with ``type`` and ``raw_object`` keys). Namespaced vs
        cluster-scoped is selected by ``spec``, mirroring :meth:`_list`.

        ``Watch`` sets ``watch=True`` on the same ``list_*_custom_object`` call
        :meth:`_list` uses, so it streams change notifications instead of
        returning a page. A watch ``ERROR`` / expired ``resource_version``
        surfaces as an ``ApiException`` (e.g. ``410 Gone``) raised from the
        stream rather than yielded — there is no built-in retry, so the caller
        decides whether to re-establish the watch. The ``Watch`` is closed when
        the generator exits or is cancelled; ``self.api_client`` stays owned by
        :class:`ClusterOps`.

        A caller that has just listed should pass that list's
        ``metadata.resourceVersion`` so the two join without a gap; when it does
        not, one is fetched here. The intent is to always resume from a version,
        because a version-less watch reads as a WatchList request to the worker
        cluster's aggregated apiserver, which rejects it with ``422
        sendInitialEvents is forbidden ... unless the WatchList feature gate is
        enabled``. When no version is obtainable — the list answers without a
        ``metadata.resourceVersion`` — there is nothing to resume from, so the
        watch goes out without one and fails with that documented 422, which the
        caller handles as a watch failure instead of the watcher crashing.
        """
        crd = self._crd()
        namespace = self._namespace(spec)
        if resource_version is None:
            resource_version = ((await self._list(spec)).get("metadata") or {}).get(
                "resourceVersion"
            )
        kwargs = {}
        if resource_version is not None:
            kwargs["resource_version"] = resource_version
        async with watch.Watch() as w:
            if namespace is not None:
                stream = w.stream(
                    crd.list_namespaced_custom_object,
                    group=spec.group,
                    version=spec.version,
                    plural=spec.plural,
                    namespace=namespace,
                    **kwargs,
                )
            else:
                stream = w.stream(
                    crd.list_cluster_custom_object,
                    group=spec.group,
                    version=spec.version,
                    plural=spec.plural,
                    **kwargs,
                )
            async for evt in stream:
                yield evt

    def _envelope(self, spec: _CRDSpec, body: dict) -> dict:
        """Complete a caller-supplied CR body (``metadata`` + ``spec``) with the
        cluster-plumbing fields the caller can't know: ``apiVersion`` / ``kind``
        and, when namespaced, ``metadata.namespace``.
        """
        metadata = {**body.get("metadata", {})}
        namespace = self._namespace(spec)
        if namespace is not None:
            metadata["namespace"] = namespace
        return {
            **body,
            "apiVersion": spec.api_version,
            "kind": spec.kind,
            "metadata": metadata,
        }

    async def _create(
        self,
        spec: _CRDSpec,
        body: dict,
        ignore_existed: bool,
    ) -> dict:
        """Create a CRD object from a full body and return the server-ack dict.

        ``body`` is the caller-owned CR envelope (``metadata`` + ``spec``); the
        cluster-plumbing fields are filled by :meth:`_envelope`.

        When ``ignore_existed`` is true and the object already exists (either
        observed up-front or raced against another writer), the current
        server state is read back and returned, so callers always see a
        consistent post-condition.
        """
        name = body["metadata"]["name"]
        namespace = self._namespace(spec)
        # Only the Org namespace is ours to create; a system-namespaced
        # resource lives in the operator's own namespace, which is already
        # there and is not GPUStack's to provision.
        if spec.scope is _Scope.ORG_NAMESPACED:
            await self.ensure_org_namespace()

        if ignore_existed:
            existing = await self._read(spec, name)
            if existing is not None:
                return existing

        body = self._envelope(spec, body)

        crd = self._crd()
        try:
            if namespace is not None:
                created = await crd.create_namespaced_custom_object(
                    group=spec.group,
                    version=spec.version,
                    plural=spec.plural,
                    namespace=namespace,
                    body=body,
                )
            else:
                created = await crd.create_cluster_custom_object(
                    group=spec.group,
                    version=spec.version,
                    plural=spec.plural,
                    body=body,
                )
            logger.info(
                "Created %s %s in cluster %s",
                spec.kind,
                name,
                self.cluster_id,
            )
            return created
        except client.exceptions.ApiException as e:
            if ignore_existed and e.status == http.HTTPStatus.CONFLICT:
                existing = await self._read(spec, name)
                if existing is not None:
                    return existing
            raise

    async def _upsert(
        self,
        spec: _CRDSpec,
        body: dict,
    ) -> dict:
        """Patch-then-create-on-404 for a CRD object.

        Returns the server-acknowledged dict (patched or freshly created).

        Race semantics: on a PATCH(404) → CREATE(409) sequence the create's
        409 is swallowed and the current server state is read back, so the
        returned object reflects the concurrent writer's spec. Callers that
        require last-writer-wins must retry on their side.
        """
        name = body["metadata"]["name"]
        namespace = self._namespace(spec)
        # See :meth:`_create`: only the Org namespace is ours to create.
        if spec.scope is _Scope.ORG_NAMESPACED:
            await self.ensure_org_namespace()

        crd = self._crd()
        # Patch spec only — metadata (labels/annotations) the operator may have
        # added downstream is left untouched.
        patch_body = {"spec": body["spec"]}

        try:
            if namespace is not None:
                patched = await crd.patch_namespaced_custom_object(
                    group=spec.group,
                    version=spec.version,
                    plural=spec.plural,
                    namespace=namespace,
                    name=name,
                    body=patch_body,
                    _content_type="application/merge-patch+json",
                )
            else:
                patched = await crd.patch_cluster_custom_object(
                    group=spec.group,
                    version=spec.version,
                    plural=spec.plural,
                    name=name,
                    body=patch_body,
                    _content_type="application/merge-patch+json",
                )
            logger.info(
                "Patched %s %s in cluster %s",
                spec.kind,
                name,
                self.cluster_id,
            )
            return patched
        except client.exceptions.ApiException as e:
            if e.status != http.HTTPStatus.NOT_FOUND:
                raise

        create_body = self._envelope(spec, body)

        try:
            if namespace is not None:
                created = await crd.create_namespaced_custom_object(
                    group=spec.group,
                    version=spec.version,
                    plural=spec.plural,
                    namespace=namespace,
                    body=create_body,
                )
            else:
                created = await crd.create_cluster_custom_object(
                    group=spec.group,
                    version=spec.version,
                    plural=spec.plural,
                    body=create_body,
                )
            logger.info(
                "Created %s %s in cluster %s",
                spec.kind,
                name,
                self.cluster_id,
            )
            return created
        except client.exceptions.ApiException as e:
            if e.status == http.HTTPStatus.CONFLICT:
                existing = await self._read(spec, name)
                if existing is not None:
                    return existing
            raise

    async def _patch_spec(
        self, spec: _CRDSpec, name: str, body_spec: dict
    ) -> Optional[dict]:
        """Merge-patch the spec of a CRD object. Return None when absent.

        Keys set to ``None`` in ``body_spec`` are removed from the live
        spec by merge-patch semantics.
        """
        crd = self._crd()
        namespace = self._namespace(spec)
        body = {"spec": body_spec}
        try:
            if namespace is not None:
                patched = await crd.patch_namespaced_custom_object(
                    group=spec.group,
                    version=spec.version,
                    plural=spec.plural,
                    namespace=namespace,
                    name=name,
                    body=body,
                    _content_type="application/merge-patch+json",
                )
            else:
                patched = await crd.patch_cluster_custom_object(
                    group=spec.group,
                    version=spec.version,
                    plural=spec.plural,
                    name=name,
                    body=body,
                    _content_type="application/merge-patch+json",
                )
            logger.info(
                "Patched %s %s spec in cluster %s",
                spec.kind,
                name,
                self.cluster_id,
            )
            return patched
        except client.exceptions.ApiException as e:
            if e.status == http.HTTPStatus.NOT_FOUND:
                return None
            raise

    async def _delete(self, spec: _CRDSpec, name: str) -> bool:
        """Delete the object by name. Returns whether it existed (``True`` when
        a delete was issued, ``False`` when it was already gone / a 404)."""
        crd = self._crd()
        namespace = self._namespace(spec)
        try:
            if namespace is not None:
                await crd.delete_namespaced_custom_object(
                    group=spec.group,
                    version=spec.version,
                    plural=spec.plural,
                    namespace=namespace,
                    name=name,
                )
            else:
                await crd.delete_cluster_custom_object(
                    group=spec.group,
                    version=spec.version,
                    plural=spec.plural,
                    name=name,
                )
            logger.info(
                "Deleted %s %s in cluster %s",
                spec.kind,
                name,
                self.cluster_id,
            )
            return True
        except client.exceptions.ApiException as e:
            if e.status == http.HTTPStatus.NOT_FOUND:
                return False
            raise

    #
    # Namespace Operations
    #

    async def create_namespace(self, name: str, ignore_existed: bool = True):
        """
        Create the namespace in the cluster if it does not exist.
        If the namespace already exists, reconcile its labels.
        """
        core = client.CoreV1Api(self.api_client)

        if ignore_existed:
            try:
                existing = await core.read_namespace(name=name)
                await self._reconcile_namespace_labels(core, name, existing)
                return
            except client.exceptions.ApiException as e:
                if e.status != http.HTTPStatus.NOT_FOUND:
                    raise

        try:
            await core.create_namespace(
                body=client.V1Namespace(
                    metadata=client.V1ObjectMeta(
                        name=name,
                        labels=dict(_NAMESPACE_LABELS),
                    )
                ),
            )
            logger.info("Created namespace %s in cluster %s", name, self.cluster_id)
        except client.exceptions.ApiException as e:
            if ignore_existed and e.status == http.HTTPStatus.CONFLICT:
                return
            raise

    async def _reconcile_namespace_labels(self, core, name: str, existing) -> None:
        """Bring an existing namespace's labels up to what we require.

        Namespaces created before these labels existed — and every namespace on
        a cluster upgraded into this version — would otherwise never get them,
        and this is the one server-side path that runs on every use of a
        namespace, so it is where the backfill belongs. Patching only when
        something is actually missing keeps the common case a single read.

        A cluster that does not let us label namespaces is not a reason to
        refuse the deployment: the labels only relax admission, so failing to
        set them shows up later as a rejected Pod with a message that says so.
        """
        current = (existing.metadata.labels or {}) if existing.metadata else {}
        missing = {k: v for k, v in _NAMESPACE_LABELS.items() if current.get(k) != v}
        if not missing:
            return
        try:
            await core.patch_namespace(
                name=name, body={"metadata": {"labels": missing}}
            )
            logger.info(
                "Patched labels %s onto namespace %s in cluster %s",
                sorted(missing),
                name,
                self.cluster_id,
            )
        except client.exceptions.ApiException as e:
            logger.warning(
                "Failed to patch labels onto namespace %s in cluster %s: %s",
                name,
                self.cluster_id,
                e,
            )

    async def delete_namespace(self, name: str) -> bool:
        """
        Delete the namespace in the cluster if it exists.
        Returns whether it existed (``False`` when already gone / a 404).
        """
        core = client.CoreV1Api(self.api_client)
        try:
            await core.delete_namespace(name=name)
            logger.info("Deleted namespace %s in cluster %s", name, self.cluster_id)
            return True
        except client.exceptions.ApiException as e:
            if e.status == http.HTTPStatus.NOT_FOUND:
                return False
            raise

    async def ensure_org_namespace(self):
        """
        Ensure the organization namespace exists in the cluster by creating it if it does not exist.
        """
        await self.create_namespace(self.org_namespace)

    #
    # SSH Public Key Operations
    #

    async def read_ssh_public_key(self, name: str) -> Optional[dict]:
        """
        Read the instance ssh public key in the cluster by name.
        If the instance ssh public key does not exist, return None.
        """
        return await self._read(_SSH_PUBLIC_KEY, name)

    async def upsert_ssh_public_key(self, name: str, spec: dict) -> dict:
        """
        Upsert the instance ssh public key in the cluster by patching it if it exists,
        or creating it if it does not exist.

        Returns the server-acknowledged object.
        """
        return await self._upsert(
            _SSH_PUBLIC_KEY, {"metadata": {"name": name}, "spec": spec}
        )

    async def delete_ssh_public_key(self, name: str) -> bool:
        """
        Delete the instance ssh public key in the cluster if it exists.
        Returns whether it existed (``False`` when already gone / a 404).
        """
        return await self._delete(_SSH_PUBLIC_KEY, name)

    #
    # Persistent Volume Type Operations
    #

    async def read_persistent_volume_type(self, name: str) -> Optional[dict]:
        """
        Read the persistent volume type in the cluster by name.
        If the persistent volume type does not exist, return None.
        """
        return await self._read(_PV_TYPE, name)

    async def create_persistent_volume_type(
        self, name: str, spec: dict, ignore_existed: bool = True
    ) -> dict:
        """
        Create the persistent volume type in the cluster.

        Returns the created object, or the existing one when
        ``ignore_existed`` is true and the resource already exists.
        """
        return await self._create(
            _PV_TYPE, {"metadata": {"name": name}, "spec": spec}, ignore_existed
        )

    async def delete_persistent_volume_type(self, name: str) -> bool:
        """
        Delete the persistent volume type in the cluster if it exists.
        Returns whether it existed (``False`` when already gone / a 404).
        """
        return await self._delete(_PV_TYPE, name)

    #
    # Persistent Volume Operations
    #

    async def read_persistent_volume(self, name: str) -> Optional[dict]:
        """
        Read the persistent volume in the cluster by name.
        If the persistent volume does not exist, return None.
        """
        return await self._read(_PV, name)

    async def create_persistent_volume(
        self, name: str, spec: dict, ignore_existed: bool = True
    ) -> dict:
        """
        Create the persistent volume in the cluster.

        Returns the created object, or the existing one when
        ``ignore_existed`` is true and the resource already exists.
        """
        return await self._create(
            _PV, {"metadata": {"name": name}, "spec": spec}, ignore_existed
        )

    async def delete_persistent_volume(self, name: str) -> bool:
        """
        Delete the persistent volume in the cluster if it exists.
        Returns whether it existed (``False`` when already gone / a 404).
        """
        return await self._delete(_PV, name)

    #
    # Instance Types Operations
    #

    async def read_instance_type(self, name: str) -> Optional[dict]:
        """
        Read the instance type in the cluster by name.
        If the instance type does not exist, return None.
        """
        return await self._read(_INSTANCE_TYPE, name)

    async def list_instance_types(self, resource_version: Optional[str] = None) -> dict:
        """
        List the instance types in the cluster.
        """
        return await self._list(_INSTANCE_TYPE, resource_version)

    def watch_instance_types(
        self, resource_version: Optional[str] = None
    ) -> AsyncIterator[dict]:
        """Watch the cluster-scoped instance types as native watch events;
        see :meth:`_watch`."""
        return self._watch(_INSTANCE_TYPE, resource_version)

    async def create_instance_type(
        self, name: str, spec: dict, ignore_existed: bool = True
    ) -> dict:
        """
        Create the instance type in the cluster.

        Returns the created object, or the existing one when
        ``ignore_existed`` is true and the resource already exists.
        """
        return await self._create(
            _INSTANCE_TYPE, {"metadata": {"name": name}, "spec": spec}, ignore_existed
        )

    async def update_instance_type(self, name: str, spec: dict) -> Optional[dict]:
        """Update the editable fields of an instance type by merge-patching its
        spec. The immutable fields (unit resources, local storage) are absent
        from ``spec`` — the update schema omits them — so a merge-patch leaves
        them untouched.

        Returns the server-acknowledged object, or ``None`` if the instance
        type is gone.
        """
        return await self._patch_spec(_INSTANCE_TYPE, name, spec)

    async def delete_instance_type(self, name: str) -> bool:
        """
        Delete the instance type in the cluster if it exists.
        Returns whether it existed (``False`` when already gone / a 404).
        """
        return await self._delete(_INSTANCE_TYPE, name)

    async def deactivate_instance_type(self, name: str) -> Optional[dict]:
        """Deactivate the instance type by patching ``spec.inactive=true``.

        Returns the server-acknowledged object, or ``None`` if the
        instance type is gone.
        """
        return await self._patch_spec(_INSTANCE_TYPE, name, {"inactive": True})

    async def activate_instance_type(self, name: str) -> Optional[dict]:
        """Reactivate the instance type by patching ``spec.inactive=false``.

        Returns the server-acknowledged object, or ``None`` if the
        instance type is gone.
        """
        return await self._patch_spec(_INSTANCE_TYPE, name, {"inactive": False})

    #
    # Devices Operations
    #

    async def read_devices(self, name: str) -> Optional[dict]:
        """
        Read one node's Devices in the cluster by node name.
        If the node has no Devices, return None.
        """
        return await self._read(_DEVICES, name)

    async def list_devices(self, resource_version: Optional[str] = None) -> dict:
        """
        List every node's Devices in the cluster.

        Each item is named after its node and reports, per accelerator group,
        which slicing modes the node has enabled (``spec.groups[].
        acceleratorSlicedDetail.logical`` / ``.physical``) and what each
        accelerator has left (``status.groups[].accelerators[].remaining``) —
        the node-side facts a model's InstanceType claim has to fit into, and
        which the worker's own inventory does not carry.
        """
        return await self._list(_DEVICES, resource_version)

    async def update_accelerator_pools(
        self,
        name: str,
        change: Callable[[Optional[Dict[str, str]]], Dict[str, str]],
    ) -> Optional[dict]:
        """
        Change which accelerators of a node are set aside for pools.

        The record is written as a whole, so it is read first and the write
        refused if somebody else changed it in between; then it starts over.

        Args:
            change: Returns the new record for the present one, which is None if
                it cannot be read. Called again after a conflict.

        Returns:
            The node's Devices, or None if it has none.
        """
        crd = self._crd()
        spec = _DEVICES_STORED
        for attempt in range(_CONFLICT_ATTEMPTS):
            devices = await self._read(spec, name)
            if devices is None:
                return None
            present = accelerator_pools(devices)
            wanted = change(present)
            if wanted == present:
                return devices
            value = json.dumps(wanted, sort_keys=True) if wanted else None
            try:
                return await crd.patch_cluster_custom_object(
                    group=spec.group,
                    version=spec.version,
                    plural=spec.plural,
                    name=name,
                    body={
                        "metadata": {
                            "resourceVersion": devices["metadata"]["resourceVersion"],
                            "annotations": {ACCELERATOR_POOLS_ANNOTATION: value},
                        }
                    },
                    _content_type="application/merge-patch+json",
                )
            except client.exceptions.ApiException as e:
                if e.status == http.HTTPStatus.NOT_FOUND:
                    return None
                if (
                    e.status != http.HTTPStatus.CONFLICT
                    or attempt == _CONFLICT_ATTEMPTS - 1
                ):
                    raise

    #
    # Node and Pod Operations
    #

    async def read_node_labels(self, name: str) -> Optional[Dict[str, str]]:
        """The labels of a node, or None if there is no such node."""
        try:
            node = await client.CoreV1Api(self.api_client).read_node(name=name)
        except client.exceptions.ApiException as e:
            if e.status == http.HTTPStatus.NOT_FOUND:
                return None
            raise
        return node.metadata.labels or {}

    async def list_node_resources(self) -> Dict[str, Set[str]]:
        """The names of the resources each node has for Pods, by node.

        A resource counts even while all of it is in use or none of it is healthy.
        """
        nodes = await client.CoreV1Api(self.api_client).list_node()
        return {
            node.metadata.name: {
                name
                for name, quantity in (node.status.capacity or {}).items()
                if quantity != "0"
            }
            for node in nodes.items
        }

    async def list_operator_images(self) -> List[str]:
        """The images the operator's own Pods run, none if there is no operator."""
        pods = await client.CoreV1Api(self.api_client).list_namespaced_pod(
            namespace=self.system_namespace, label_selector=_OPERATOR_SELECTOR
        )
        return sorted({c.image for pod in pods.items for c in pod.spec.containers})

    async def read_pod(self, name: str) -> Optional[client.V1Pod]:
        """A Pod in the system namespace, where deployments run, None if missing."""
        try:
            return await client.CoreV1Api(self.api_client).read_namespaced_pod(
                name=name, namespace=self.system_namespace
            )
        except client.exceptions.ApiException as e:
            if e.status == http.HTTPStatus.NOT_FOUND:
                return None
            raise

    #
    # Instance Types Flavor Operations
    #

    async def list_instance_type_flavors(
        self, resource_version: Optional[str] = None
    ) -> dict:
        """
        List the instance type flavors in the cluster.
        """
        return await self._list(_INSTANCE_TYPE_FLAVOR, resource_version)

    #
    # Instance Operations
    #

    async def read_instance(self, name: str) -> Optional[dict]:
        """
        Read the instance in the cluster by name.
        If the instance does not exist, return None.
        """
        return await self._read(_INSTANCE, name)

    async def create_instance(self, body: dict, ignore_existed: bool = True) -> dict:
        """
        Create the instance in the cluster from a full CR body
        (:meth:`GPUInstance.convert_to_kuberes`).

        Returns the created object, or the existing one when
        ``ignore_existed`` is true and the resource already exists.
        """
        return await self._create(_INSTANCE, body, ignore_existed)

    async def stop_instance(self, name: str) -> Optional[dict]:
        """Stop the instance by patching ``spec.stop=true``.

        Returns the server-acknowledged object, or ``None`` if the
        instance is gone.
        """
        return await self._patch_spec(_INSTANCE, name, {"stop": True})

    async def start_instance(
        self, name: str, spec: Optional[dict] = None
    ) -> Optional[dict]:
        """Resume the instance by patching ``spec.stop=false``.

        When ``spec`` is given (the instance CR spec from
        :meth:`GPUInstance.convert_to_kuberes`), its fields are re-applied in the
        same merge-patch so a config edit made while the instance was Stopped
        takes effect on resume. Merge-patch semantics mean any of those
        re-applied fields left at ``None`` is untouched rather than cleared;
        ``stop`` itself is always written explicitly as ``false``.

        Returns the server-acknowledged object, or ``None`` if the
        instance is gone.
        """
        body = {**spec, "stop": False} if spec is not None else {"stop": False}
        return await self._patch_spec(_INSTANCE, name, body)

    async def delete_instance(self, name: str) -> bool:
        """
        Delete the instance in the cluster if it exists.
        Returns whether it existed (``False`` when already gone / a 404).
        """
        return await self._delete(_INSTANCE, name)

    #
    # Operator Setting Operations
    #

    async def read_setting(self, name: str) -> Optional[dict]:
        """Read one operator setting by name. Return ``None`` when absent.

        Read and write are asymmetric on this resource: ``spec.value`` is a
        write-only input that always reads back as ``{}``, and ``status.value``
        is the read-back (``"(sensitive)"`` for a sensitive setting). A caller
        comparing a desired value must compare it against ``status.value``.
        """
        return await self._read(_SETTING, name)

    async def patch_setting_value(self, name: str, value: str) -> Optional[dict]:
        """Merge-patch one operator setting's ``spec.value``. Return ``None``
        when absent.

        Deliberately not an upsert: the settings catalog is fixed upstream and
        the resource serves no create, so :meth:`_upsert`'s 404-then-create
        fallthrough would turn a mistake into a ``405 Method Not Allowed``.
        There is nothing to create here — only a value to write.

        ``None`` is not "absent, so nothing to do": every managed name exists in
        a healthy cluster, so it means the namespace or the operator is wrong.
        Callers must treat it as a failure to log and retry, otherwise a
        mis-namespaced writer loops forever writing nothing.
        """
        return await self._patch_spec(_SETTING, name, {"value": value})

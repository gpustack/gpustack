from typing import Optional, Tuple

from kubernetes_asyncio import client

from gpustack import envs
from gpustack.schemas.principals import (
    PLATFORM_PRINCIPAL_NAME,
    Principal,
    PrincipalType,
)

from gpustack.schemas import (
    GPUInstancePersistentVolume,
    GPUInstancePersistentVolumeType,
)


def _hoist_meta(spec: dict, owner) -> dict:
    """Hoist row-level ``display_name`` / ``description`` into ``spec``.

    The Python schemas keep these on the SQLModel row (mirroring the
    table columns), but the Go CRDs declare them on the resource's
    ``spec``. Each CRD-bound dict_* function calls this so the on-wire
    payload matches the Go shape.
    """
    if owner.display_name is not None:
        spec["displayName"] = owner.display_name
    if owner.description is not None:
        spec["description"] = owner.description
    return spec


def spec_persistent_volume(pv: GPUInstancePersistentVolume) -> dict:
    """Convert a :class:`GPUInstancePersistentVolume` row into the dict
    shape expected by the ``worker.gpustack.ai/v1`` InstancePersistentVolume
    CRD's ``spec`` field, suitable for handing to
    :meth:`ClusterOps.create_persistent_volume`.

    Only ``displayName`` / ``description`` need a hoist; the rest of the
    spec (``type``, ``capacity``) already lines up with the Go schema
    once camelCase aliases are applied.
    """
    spec = pv.spec.model_dump(by_alias=True, exclude_none=True)
    _hoist_meta(spec, pv)
    return spec


def spec_persistent_volume_type(
    pvt: GPUInstancePersistentVolumeType, principal_name: str
) -> dict:
    """Convert a :class:`GPUInstancePersistentVolumeType` row into the
    dict shape expected by the ``worker.gpustack.ai/v1``
    InstancePersistentVolumeType CRD's ``spec`` field, suitable for
    handing to :meth:`ClusterOps.create_persistent_volume_type`.

    ``displayName`` / ``description`` are hoisted from the row, and for
    NFS-based specs ``subDirectory`` is always suffixed with
    ``${pvc.metadata.namespace}/${pvc.metadata.name}`` so each PVC mounts
    an isolated path.
    """
    spec = pvt.spec.model_dump(by_alias=True, exclude_none=True)
    _hoist_meta(spec, pvt)
    _inject_nfs_sub_directory(spec, principal_name)
    _inject_s3_bucket_prefix(spec, principal_name)
    return spec


PREFIX = "gpustack"
SUFFIX = "${pvc.metadata.name}"


def _inject_nfs_sub_directory(spec: dict, principal_name: str) -> dict:
    """Ensure ``spec.nfs.subDirectory`` includes a per-PVC path suffix."""
    nfs = spec.get("nfs")
    if not isinstance(nfs, dict):
        return spec

    # Preserve user prefix while ensuring every PVC gets a unique leaf path.
    current = nfs.get("subDirectory")
    if current:
        nfs["subDirectory"] = f"{str(current).rstrip('/')}/{principal_name}/{SUFFIX}"
    else:
        nfs["subDirectory"] = f"{principal_name}/{SUFFIX}"

    return spec


def _inject_s3_bucket_prefix(spec: dict, principal_name: str) -> dict:
    """Ensure ``spec.s3.bucketPrefix`` includes a per-PVC path suffix."""
    s3 = spec.get("s3")
    if not isinstance(s3, dict):
        return spec

    # Preserve user prefix while ensuring every PVC gets a unique leaf path.
    current = s3.get("bucket")
    if current:
        s3["prefix"] = f"{principal_name}/{SUFFIX}"
    else:
        s3["bucket"] = principal_name
        s3["prefix"] = SUFFIX

    return spec


def get_k8s_client_config(
    server_api_port: int,
    cluster_id: int,
    cluster_registration_token: str,
) -> client.Configuration:
    api_config = client.Configuration(
        host=f"http://localhost:{server_api_port}/v2/clusters/{cluster_id}/proxy",
        api_key={
            "BearerToken": cluster_registration_token,
        },
        api_key_prefix={
            "BearerToken": "Bearer",
        },
    )
    api_config.verify_ssl = False
    return api_config


def _is_watch_query(query_params) -> bool:
    if not query_params:
        return False
    items = query_params.items() if isinstance(query_params, dict) else query_params
    for item in items:
        if isinstance(item, (tuple, list)) and len(item) == 2 and item[0] == "watch":
            if str(item[1]).lower() in ("true", "1"):
                return True
    return False


class _BoundedApiClient(client.api_client.ApiClient):
    """ApiClient enforcing a default request timeout on non-watch calls."""

    def __init__(
        self,
        configuration=None,
        *,
        default_request_timeout: Optional[float] = None,
        **kwargs,
    ):
        super().__init__(configuration=configuration, **kwargs)
        self._default_request_timeout = default_request_timeout

    async def request(
        self,
        method,
        url,
        query_params=None,
        headers=None,
        post_params=None,
        body=None,
        _preload_content=True,
        _request_timeout=None,
    ):
        if (
            _request_timeout is None
            and self._default_request_timeout is not None
            and self._default_request_timeout > 0
            and _preload_content is not False
            and not _is_watch_query(query_params)
        ):
            _request_timeout = self._default_request_timeout
        return await super().request(
            method,
            url,
            query_params=query_params,
            headers=headers,
            post_params=post_params,
            body=body,
            _preload_content=_preload_content,
            _request_timeout=_request_timeout,
        )


def get_k8s_client(
    server_api_port: int,
    cluster_id: int,
    cluster_registration_token: str,
    request_timeout: Optional[float] = None,
) -> client.api_client.ApiClient:
    default_timeout = (
        envs.GPU_INSTANCE_CLUSTER_REQUEST_TIMEOUT
        if request_timeout is None
        else request_timeout
    )
    api_config = get_k8s_client_config(
        server_api_port, cluster_id, cluster_registration_token
    )
    api = _BoundedApiClient(
        configuration=api_config,
        default_request_timeout=default_timeout,
    )
    api.user_agent = "gpustack/gpustack"
    return api


def principal_namespace_identifier(principal: Principal) -> str:
    """Stable per-principal identifier that derives the k8s namespace
    (and the PVT name / NFS subdir / S3 prefix that hang off it).

    USER principals key off ``user-<id>`` rather than their ``name``:
    - A USER ``name`` is a login identifier (often an email) that is not
      a valid RFC 1123 namespace label, and — since USER and ORG no
      longer share a name partition — may collide with a same-named Org.
    - The ``user-<id>`` form is reserved against Org names (see
      ``personal_name_pattern``), is numeric-stable across renames, and
      is always a valid k8s label.
    ORG / platform principals use their (already URL-safe) ``name``.
    """
    if principal.kind == PrincipalType.USER:
        return f"user-{principal.id}"
    return principal.name


DEFAULT_SYSTEM_NAMESPACE = "gpustack-system"
"""Namespace a cluster's own GPUStack components (operator, workers) live in
when its ``k8s_options.namespace`` is unset — the same fallback the manifest
renderer applies, mirrored here because the CRD client resolves the namespace
of system-scoped resources without going through a render.
"""


def get_namespace_name(
    principal_identifier: Optional[str] = None,
) -> str:
    """
    Get the Kubernetes Namespace name for the given principal identifier
    (see :func:`principal_namespace_identifier`).
    """

    if principal_identifier is None:
        principal_identifier = PLATFORM_PRINCIPAL_NAME

    return f"{PREFIX}-{principal_identifier}"


def parse_namespace_name(
    namespace_name: str,
) -> Optional[str]:
    """
    Parse the principal name from the given Kubernetes Namespace name.

    Returns the principal name if the name is valid, or None if it is not.
    """

    if not namespace_name.startswith(f"{PREFIX}-"):
        return None

    parts = namespace_name.split("-")
    if len(parts) < 2:
        return None

    if parts[0] != PREFIX:
        return None

    # {principal_name}
    return "-".join(parts[1:])


def get_persistent_volume_type_name(
    name: str,
    principal_identifier: Optional[str] = None,
) -> str:
    """
    Get the GPUStack-Operator InstancePersistentVolumeType name for
    the given GPU instance persistent volume type name and principal
    identifier.
    """

    if principal_identifier is None:
        principal_identifier = PLATFORM_PRINCIPAL_NAME

    return f"{PREFIX}.{principal_identifier}.{name}"


def parse_persistent_volume_type_name(
    persistent_volume_type_name: str,
) -> Optional[Tuple[str, str]]:
    """
    Parse the GPU instance persistent volume type name from the given
    GPUStack-Operator InstancePersistentVolumeType name.

    Returns a tuple of (name, principal_name) if the name is valid,
    or None if it is not.
    """

    if not persistent_volume_type_name.startswith(f"{PREFIX}."):
        return None

    parts = persistent_volume_type_name.split(".")
    if len(parts) < 3:
        return None

    if parts[0] != PREFIX:
        return None

    # {name}, {principal_name}
    return ".".join(parts[2:]), parts[1]

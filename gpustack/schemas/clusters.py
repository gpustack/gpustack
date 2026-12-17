import re
import secrets
from urllib.parse import urlparse
from enum import Enum
from typing import ClassVar, Optional, Dict, Any, List
from pydantic import (
    BaseModel,
    computed_field,
    field_validator,
    ConfigDict,
    PrivateAttr,
    SecretStr,
    Field as PydanticField,
)
from sqlmodel import (
    Field,
    Relationship,
    Column,
    SQLModel,
    Text,
    Integer,
    ForeignKey,
    JSON,
    String,
)
import sqlalchemy as sa
from typing import TYPE_CHECKING

from gpustack.schemas.config import (
    SensitivePredefinedConfig,
    PredefinedConfigNoDefaults,
    PredefinedConfigPublic,
)
from gpustack.mixins import BaseModelMixin
from gpustack.schemas.common import (
    PublicFields,
    ListParams,
    PaginatedList,
    pydantic_column_type,
)

if TYPE_CHECKING:
    from gpustack.schemas.models import Model, ModelInstance
    from gpustack.schemas.workers import Worker
    from gpustack.schemas.principals import Principal


class WorkerPoolUpdate(SQLModel):
    name: str
    batch_size: Optional[int] = Field(default=None, ge=1)
    replicas: int = Field(default=1, ge=0)
    labels: Optional[Dict[str, str]] = Field(sa_column=Column(JSON), default={})


class Volume(BaseModel):
    format: Optional[str] = None
    size_gb: Optional[int] = None
    name: Optional[str] = None

    @field_validator("name")
    def validate_name(cls, v):
        if not v:
            return v
        # the worker id will be appended to the name to ensure uniqueness
        # so the max length is 60 characters to leave room for the worker id
        if len(v) > 60:
            raise ValueError("Volume name too long, max 60 characters")
        # allow alphanumeric characters, dashes, and periods
        allowed_chars = set(
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-."
        )
        if not all(c in allowed_chars for c in v):
            raise ValueError("Volume name contains invalid characters")
        return v


class ImageCredential(BaseModel):
    """
    A docker registry credential. At manifest render time each entry is
    materialized into a ``kubernetes.io/dockerconfigjson`` Secret named
    ``gpustack-image-pull-secret-<index>`` in the worker namespace, which
    every worker DaemonSet then references via ``imagePullSecrets``.

    ``username`` / ``password`` are optional so a credential entry can act
    as a placeholder Secret for a public or pre-configured registry — the
    rendered ``.dockerconfigjson`` falls back to an empty ``{"auths":{}}``
    payload when either is missing, matching the gpustack Helm chart
    convention.
    """

    model_config = ConfigDict(populate_by_name=True, extra="ignore")
    registry: str = PydanticField(
        ...,
        description="Docker registry host (e.g. docker.io, registry.example.com).",
    )
    username: Optional[str] = None
    password: Optional[str] = PydanticField(
        default=None,
        description="Registry password / access token. Stored as-is — handle as a secret.",
    )


class ImageCredentialPublic(ImageCredential):
    model_config = ConfigDict(from_attributes=True)
    password: Optional[SecretStr] = None


class HostPathVolumeSource(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")
    path: str = PydanticField(
        ...,
        description="Path of the directory on the host. If the path is a symlink, it will follow the link to the real path.",
    )
    type: Optional[str] = PydanticField(None, description="Type for HostPath Volume.")


class PersistentVolumeClaimVolumeSource(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")
    claim_name: str = PydanticField(
        ...,
        alias="claimName",
        description="ClaimName is the name of a PersistentVolumeClaim in the same namespace as the pod using this volume.",
    )
    read_only: bool = PydanticField(
        False,
        alias="readOnly",
        description="Will force the ReadOnly setting in VolumeMounts.",
    )


class ConfigMapVolumeSource(BaseModel):
    """
    This source will not be used for now. You won't be able to create this kind of volume through UI.
    """

    model_config = ConfigDict(populate_by_name=True, extra="ignore")
    name: str = PydanticField(..., description="Name of the referent.")
    optional: Optional[bool] = PydanticField(
        None, description="Specify whether the ConfigMap or its keys must be defined."
    )


class VolumeSource(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")
    host_path: Optional[HostPathVolumeSource] = PydanticField(None, alias="hostPath")
    persistent_volume_claim: Optional[PersistentVolumeClaimVolumeSource] = (
        PydanticField(None, alias="persistentVolumeClaim")
    )
    config_map: Optional[ConfigMapVolumeSource] = PydanticField(None, alias="configMap")


class K8sVolumeMount(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")
    name: str
    mount_path: str = PydanticField(..., alias="mountPath")
    read_only: bool = PydanticField(False, alias="readOnly")
    volume_source: Optional[VolumeSource] = PydanticField(
        default=None,
        alias="volumeSource",
        description=(
            "Kubernetes VolumeSource definition. Examples:\n"
            '- hostPath: `{"hostPath": {"path": "/data", "type": "Directory"}}`\n'
            '- persistentVolumeClaim: `{"persistentVolumeClaim": {"claimName": "my-pvc"}}`\n'
            '- configMap: `{"configMap": {"name": "my-configmap"}}`'
        ),
    )

    @field_validator("name")
    def validate_name(cls, v):
        if not v:
            return v
        if len(v) > 63:
            raise ValueError("Volume name must be less than 64 characters")
        if not re.fullmatch(r"[a-z0-9]([-a-z0-9]*[a-z0-9])?", v):
            raise ValueError(
                "Volume name must be a valid DNS-1123 label (e.g. 'my-name', or '123-abc'); "
                "it must consist of lower case alphanumeric characters or '-', "
                "and must start and end with an alphanumeric character."
            )
        return v


class GpuInstanceOptions(BaseModel):
    """
    GPU-instance support knobs for the operator. Its mere presence on
    ``k8s_options.gpu_instance_options`` signals "GPU instances enabled"
    for this cluster — leaving the field unset opts the cluster out, so
    no separate boolean flag is needed.

    Each knob mirrors a gpustack-operator ``Setting`` of the same name and is
    **tri-state**: ``None`` means GPUStack does not manage that setting and the
    cluster's own value is left alone, which is a different instruction from an
    explicit ``True`` or ``False``. The operator catalog is also administered by
    ``kubectl``, so an unmanaged knob must never be asserted.

    Every default stays ``None``. The column persists with ``exclude_none`` /
    ``exclude_unset`` / ``exclude_defaults`` (see ``ClusterUpdate.k8s_options``),
    so a non-``None`` default would be stripped back out of the JSON and read
    back as unmanaged. That same serialization is why an all-unset
    ``GpuInstanceOptions()`` still lands as a *present* ``{}`` rather than
    ``null`` — and its presence is the cluster-purpose signal
    (:func:`is_gpu_service_k8s_options`), so a knob-less GPU Service cluster
    must never serialize itself into a Model Service one.
    """

    model_config = ConfigDict(populate_by_name=True, extra="ignore")
    gpu_instances_access_static_address: Optional[str] = PydanticField(
        default=None,
        alias="gpuInstancesAccessStaticAddress",
        description=(
            "Static address surfaced to the operator for accessing GPU "
            "instances in this cluster (e.g. LoadBalancer VIP). Mirrors the "
            "operator's ``instance-access-static-address`` setting (operator "
            "default: blank, i.e. the address is generated from host IPs). "
            "Keeps its legacy name: renaming it to match the operator would "
            "break the payload for every existing client."
        ),
    )
    gpu_instance_type_derived_from_node: Optional[bool] = PydanticField(
        default=None,
        alias="gpuInstanceTypeDerivedFromNode",
        description=(
            "Whether the operator auto-derives InstanceTypes (and their backing "
            "ClusterQueues) from node hardware. Mirrors the operator's "
            "``instance-type-derived-from-node`` setting (operator default: "
            "true). Unset means GPUStack does not manage it and the cluster's "
            "own value stands."
        ),
    )
    gpu_instance_type_mixed_on_node: Optional[bool] = PydanticField(
        default=None,
        alias="gpuInstanceTypeMixedOnNode",
        description=(
            "Whether one node may surface both an accelerated and a CPU-only "
            "InstanceType. Mirrors the operator's "
            "``instance-type-mixed-on-node`` setting (operator default: true). "
            "Unset means GPUStack does not manage it and the cluster's own "
            "value stands."
        ),
    )


class OperatorOptions(BaseModel):
    """
    Operator-specific deployment options. Nested under ``k8s_options.operator``
    so operator concerns are isolated from worker process configuration.
    """

    model_config = ConfigDict(populate_by_name=True, extra="ignore")
    env: Optional[Dict[str, str]] = PydanticField(
        default=None,
        alias="env",
        description=(
            "Additional environment variables injected into the operator "
            "container. Keys are env var names, values are literal strings."
        ),
    )


class GatherStrategyEnum(str, Enum):
    """What to do when a group does not fit inside one domain of a layer.

    Read as a *failure* policy, not a placement one: the group scheduler
    already places into the tightest domain that fits. ``PreferGather`` lets it
    keep widening until the cluster root; ``MustGather`` stops it at a declared
    layer and refuses the deployment instead of quietly delivering a slower
    one.
    """

    MUST_GATHER = "MustGather"
    PREFER_GATHER = "PreferGather"


class TopologyLayer(BaseModel):
    """One declared layer between the cluster and the worker.

    ``label_keys`` is any-of rather than a single key because the same physical
    layer is spelled differently by every vendor and cloud, and a fleet that
    mixes them should not have to be relabelled before topology works at all.
    The first key present wins.

    **Three fields for three jobs**, because one field could not hold them:
    ``id`` is what other records point at, ``name`` is the canonical word and
    the i18n lookup key, ``display_name`` is whatever the operator decided to
    call it. Collapsing the first two is what left an operator unable to rename
    a layer at all; collapsing the last two would mean a rename either breaks
    every reference or is not a rename.

    A row therefore reads on its own: which id, what it is, what they call it.
    """

    model_config = ConfigDict(populate_by_name=True, extra="ignore")
    id: str = PydanticField(
        description=(
            "Stable identity, fixed at creation and never changed. "
            "`builtin-NNNNNN` for a vocabulary rung, `custom-<6 hex>` for one "
            "the operator added. Referenced by `parentLayer` and by "
            "`Model.gather.layer`, which is why renaming writes `displayName` "
            "instead of touching this."
        )
    )
    name: str = PydanticField(
        description=(
            "Canonical name: the vocabulary slug for a built-in rung, the "
            "operator's original wording for a custom one. Set once at "
            "creation and never rewritten — it is the i18n lookup key, so a "
            "*translated* value here would freeze the row into whichever UI "
            "language last saved it."
        )
    )
    display_name: Optional[str] = PydanticField(
        default=None,
        alias="displayName",
        description=(
            "What the operator renamed this layer to. Unset means never "
            "renamed, which is the only way to say so — the effective label "
            "is `displayName or t(name)`. Shown verbatim, never translated: "
            "these are the operator's words, not ours."
        ),
    )
    label_keys: List[str] = PydanticField(
        default_factory=list,
        alias="labelKeys",
        description=(
            "Worker label keys for this layer, tried in order; the first one "
            "present wins. A worker matching none of them is unclassified, "
            "which costs placement resolution but never schedulability."
        ),
    )
    parent_layer: Optional[str] = PydanticField(
        default=None,
        alias="parentLayer",
        description=(
            "The id of the layer above this one. Left unset on the topmost "
            "layer, which hangs off the implicit cluster root. Stored as a "
            "chain rather than an ordered list so inserting a layer does not "
            "renumber the layers below it — these ids are referenced from "
            "saved model configurations."
        ),
    )
    disabled: bool = PydanticField(
        default=False,
        description=(
            "Built-in rungs only: the operator does not want to group by this "
            "layer even though workers carry its label. Distinct from a layer "
            "nobody filled in, which is a fact about the data and comes back "
            "the moment someone writes the label; this is a decision and "
            "does not. A custom layer is deleted rather than disabled."
        ),
    )


class ClusterTopology(BaseModel):
    """How far apart this cluster's workers are, for the group scheduler.

    **One chain, root to leaf.** The built-in rungs are zone, rack and the
    host; anything else the fabric has — an NVLink/HCCS/UB domain, a blade, a
    cage — is a custom layer the operator inserts where it belongs.

    An accelerator domain is a rung on this chain, not a scope beside it: on
    every shipping generation its boundary is a run of contiguous cabinets,
    which orders against a rack like anything else does.

    The built-in rungs are a fixed vocabulary (see
    `topology.vocabulary`); a cluster fills in values, it does not
    declare them. `layers` is therefore empty in the common case. A non-empty
    list is the Advanced panel's work: an entry named after a vocabulary field
    replaces that field's label keys, and any other entry is a custom layer
    placed by its `parent_layer`.

    Only the root and the leaf are built in. The leaf takes the worker's name
    rather than a label, so a cluster that declares nothing still gets a usable
    tree and still offers the tightest gather choice — every failure in this
    structure costs resolution, never schedulability.
    """

    model_config = ConfigDict(populate_by_name=True, extra="ignore")
    layers: List[TopologyLayer] = PydanticField(
        default_factory=list,
        description=(
            "Key overrides for vocabulary fields and custom layers, as a "
            "parent chain. Empty means the vocabulary as-is (zone, rack)."
        ),
    )
    # A cluster declares its shape here and nothing else: gather is per
    # deployment. `MustGather` is a failure policy, so a cluster-wide default
    # would be an operator pre-setting a rejection condition whose reason the
    # deployer never sees, while the deploy form already derives its tiers from
    # this declaration — the fabric knowledge reaches the deployer either way.


# Value paths the server derives from the cluster's registration, and which a
# caller therefore cannot set: each one decides what the deployment *is* rather
# than how it is configured. Overriding `worker.serverURL` points the workers at
# a different server than the one that issued the token; `server.enabled` adds a
# second control plane to a cluster that registered with one; `image.tag` breaks
# the pairing between the worker image and the templates that render it, which is
# how an install ends up with an operator and a worker of different generations.
# Every path that names an image is here, and for one reason: the chart composes
# an image as `{global.hub}/{image.repository}:{image.tag}`, so leaving any part
# of that writable would redirect what the release deploys while the parts that
# are protected still read as issued. The operator's tree is included because the
# registration manifest's Job runs `operatorImage` directly — an overlay moving
# only the chart's copy would put the installer and the operator it installs on
# different images, which is what requiring a tag on that field exists to stop.
# `gpustack-operator.worker.image` is here for the same reason and not as an
# afterthought: the operator chart resolves it *over* its chart-level image, so
# protecting only the latter is a fence with a gate in it.
#
# The three name overrides are the other invariant this list carries. Adoption is
# by name — the chart calls its sub-chart `operator` precisely so its objects
# land on the names the pre-chart manifest used — so renaming them leaves the old
# operator running, unowned, beside a new one, and leaves this manifest's cleanup
# deleting objects that no longer exist. That is the line: a path is here when it
# breaks how a cluster is adopted or which image it runs, not merely because it
# can be set to something unwise. `worker.disableApplications` is unwise and is
# not here; the operator chart documents what narrowing it costs.
SERVER_OWNED_VALUE_PATHS = frozenset(
    {
        "appliedRevision",
        "global.hub",
        "gpustack-operator.fullnameOverride",
        "gpustack-operator.global.imageNamespace",
        "gpustack-operator.global.imageRegistry",
        "gpustack-operator.image.repository",
        "gpustack-operator.image.tag",
        "gpustack-operator.nameOverride",
        "gpustack-operator.namespaceOverride",
        "gpustack-operator.worker.image",
        "higress-core.enabled",
        "image.repository",
        "image.tag",
        "imagePullSecret.create",
        "registrationTokenSecretName",
        "server.enabled",
        "worker.enabled",
        "worker.serverURL",
    }
)


def _value_path_set(values: Dict[str, Any], path: str) -> bool:
    """Whether ``path`` ("a.b.c") is claimed by ``values``.

    True for the path itself, and for anything standing where the path would
    have to go: ``{"image": "repo:tag"}`` claims ``image.repository`` as surely
    as ``{"image": {"repository": ...}}`` does — the server can no longer put
    its own value there. Refusing only the exact path would accept that one and
    fail later, while merging, on a value the cluster record has already stored.
    """
    cursor: Any = values
    for segment in path.split("."):
        if not isinstance(cursor, dict):
            # A scalar (or list) sits on the way to the path: it occupies it.
            return True
        if segment not in cursor:
            return False
        cursor = cursor[segment]
    return True


class K8sOptions(BaseModel):
    """
    All Kubernetes-side deployment knobs for a cluster's worker DaemonSets:
    pod spec primitives (imageCredentials, nodeSelector, volumeMounts). The
    base ``nodeSelector`` applies to every rendered worker DaemonSet; each
    per-runtime DaemonSet additionally gets a vendor PCI-presence label merged
    on top at render time (see ``manifest_template``). Top-level on the cluster
    (parallel to ``worker_config``) so K8s deployment concerns are isolated
    from worker process behaviour; structure mirrors how Helm chart values are
    usually organised under ``worker.*`` for future chart migration.
    """

    model_config = ConfigDict(populate_by_name=True, extra="ignore")
    image_credentials: Optional[List[ImageCredential]] = PydanticField(
        default=None,
        alias="imageCredentials",
        description=(
            "Docker registry credentials. Each entry becomes a "
            "kubernetes.io/dockerconfigjson Secret named "
            "``gpustack-image-pull-secret-<index>`` in the worker namespace "
            "and is referenced from every worker DaemonSet's imagePullSecrets."
        ),
    )
    node_selector: Optional[Dict[str, str]] = PydanticField(
        default=None,
        alias="nodeSelector",
        description="Pod spec nodeSelector labels applied to manifests rendered for the cluster.",
    )
    volume_mounts: Optional[List[K8sVolumeMount]] = PydanticField(
        default=None,
        alias="volumeMounts",
        description=(
            "Pod spec volumes and volumeMounts applied to every worker "
            "DaemonSet. The first entry is reserved for the gpustack data dir "
            "and is required whenever k8s_options is submitted; the server owns "
            "every field of it but the hostPath it points at, overwriting the "
            "name, mountPath and readOnly it is sent with."
        ),
    )
    operator_image: Optional[str] = PydanticField(
        default=None,
        alias="operatorImage",
        description=(
            "Override for the gpustack-operator container image. Falls back "
            "to the server's GPUSTACK_OPERATOR_IMAGE / built-in default when unset.\n\n"
            "This image is also what the registration manifest's bootstrap Job "
            "runs, so it has to carry the tools that Job needs — bash, helm, "
            "kubectl, jq, curl and sha256sum — which the operator's own image "
            "does. A stripped-down replacement fails in the cluster, naming the "
            "missing one.\n\n"
            "A tag is required when this is set: the same reference is read by "
            "the Job, which needs a concrete image, and by the chart, whose "
            "operator tag otherwise falls back to its own pin — one field "
            "resolving to two different images."
        ),
    )
    gpu_instance_options: Optional[GpuInstanceOptions] = PydanticField(
        default=None,
        alias="gpuInstanceOptions",
        description=(
            "GPU-instance support knobs. Presence of this field enables GPU "
            "instance handling for the cluster; absence opts the cluster out."
        ),
    )
    namespace: Optional[str] = PydanticField(
        default=None,
        description=(
            "Kubernetes namespace this cluster's manifests render into. "
            "Falls back to ``gpustack-system`` at render time when unset."
        ),
    )
    operator: Optional[OperatorOptions] = PydanticField(
        default=None,
        alias="operator",
        description="Operator-specific deployment options for the cluster.",
    )
    helm_values: Optional[Dict[str, Any]] = PydanticField(
        default=None,
        alias="helmValues",
        description=(
            "Values passed to the GPUStack chart the registration manifest "
            "installs, merged over the ones the server derives from this "
            "cluster. Keys are the chart's own, verbatim — see its values.yaml "
            "and, for anything under `gpustack-operator`, the operator chart's.\n\n"
            "Nothing is mirrored into a GPUStack-shaped schema here on purpose: "
            "the chart and its sub-charts carry a large surface that moves with "
            "their releases, and a field-by-field copy would have to be kept in "
            "lockstep with it forever.\n\n"
            "A cluster that already runs Kueue, for example, skips installing a "
            "second one with "
            '`{"gpustack-operator": {"kueue": {"enabled": false}}}`. Note what '
            "that means: the operator still requires Kueue and Node Feature "
            "Discovery to derive the scheduling chain and waits for their CRDs at "
            "startup, so switching one off that is not actually present leaves "
            "the operator unable to start. Switching off one this release "
            "installed removes it — Kueue's CRDs come from its chart, and every "
            "Workload and ClusterQueue goes with them.\n\n"
            "Merging is per key and depth-first; a list replaces rather than "
            "extends. The paths that decide what this deployment *is* are the "
            f"server's and are refused here: {', '.join(sorted(SERVER_OWNED_VALUE_PATHS))}."
        ),
    )

    @field_validator("helm_values")
    def validate_helm_values(cls, v):
        if not v:
            return v
        refused = sorted(
            path for path in SERVER_OWNED_VALUE_PATHS if _value_path_set(v, path)
        )
        if refused:
            raise ValueError(
                f"{', '.join(refused)} cannot be set here: the server derives "
                "them from this cluster's registration, and overriding them "
                "would produce a release that does not match the cluster it was "
                "issued for"
            )
        return v


class K8sOptionsPublic(K8sOptions):
    """Deployment settings with registry passwords masked for readers."""

    model_config = ConfigDict(from_attributes=True)
    image_credentials: Optional[List[ImageCredentialPublic]] = PydanticField(
        default=None, alias="imageCredentials"
    )


def is_gpu_service_k8s_options(k8s_options: Any) -> bool:
    """Whether a ``k8s_options`` value opts the cluster in to GPU Service.

    A cluster carries no purpose column: ``k8s_options.gpu_instance_options``
    being set *is* the signal — present means GPU Service, absent means Model
    Service. This is the single home for that test; the route layer
    (``routes/clusters.py``) and the gateway subscription
    (``gpu_instances/gateway.py``) both delegate here, so the two halves of the
    product can never disagree about what a cluster is for.

    Runs once per cluster on every list/watch tick, so we look at the raw shape
    instead of re-running ``K8sOptions.model_validate`` — a full nested parse on
    the hot path would also propagate any future schema drift as a
    request-level ``ValidationError``. The dict branch tolerates both serialized
    key forms (snake from ``model_dump``, camel from API/UI submissions).

    Presence, not validity, is what is read: a dict carrying an unparseable
    ``gpu_instance_options`` value still counts as GPU Service. Nothing writes
    such a row — the column is only ever written from a validated model — and
    answering by presence keeps a malformed row from raising on a watch tick.
    Any other shape reads as Model Service, so a cluster whose purpose cannot be
    established is excluded from GPU Service rather than included.
    """
    if isinstance(k8s_options, K8sOptions):
        return k8s_options.gpu_instance_options is not None
    if isinstance(k8s_options, dict):
        return (
            k8s_options.get("gpu_instance_options") is not None
            or k8s_options.get("gpuInstanceOptions") is not None
        )
    return False


def is_gpu_service_cluster(cluster: "Cluster") -> bool:
    """Whether the cluster is registered for GPU Service rather than Model Service.

    The cluster-shaped entry point onto :func:`is_gpu_service_k8s_options`,
    which carries the invariant and the reason for the shape.
    """
    return is_gpu_service_k8s_options(cluster.k8s_options)


# The gpustack data dir volume mount is reserved and server-owned: it lives at
# index 0 of ``volume_mounts``, the worker container always reads/writes its
# data dir at DATA_DIR_MOUNT_PATH, and the entry always carries the reserved
# name. Only the *host* path is the caller's to choose.
#
# Index 0 is the single locating rule, shared with the UI, which renders that
# row with its name / mountPath / readOnly / source type locked and only the
# host path editable. Nothing here searches the list for the data dir: one
# definition of "which entry is it", asserted in both halves of the product.
DATA_DIR_MOUNT_NAME = "gpustack-data-dir"
DATA_DIR_MOUNT_PATH = "/var/lib/gpustack"
# Host path the worker DaemonSet hardcoded before the mount became
# configurable (v2.2.0). Clusters created back then hold their data here, so
# it has to stay the default or an upgraded cluster would silently start over
# on a fresh directory.
DEFAULT_DATA_DIR_HOST_PATH = "/var/lib/gpustack"


def claims_data_dir(volume_mount: K8sVolumeMount) -> bool:
    """Whether a mount claims the reserved data dir, by name or mount path.

    A *check*, not a locator: the data dir is always index 0. This answers two
    questions about a submission — does the entry in the reserved slot actually
    look like the data dir (rather than an unrelated mount the caller happened
    to send first, which must not be silently rewritten into the data dir), and
    is some other entry trying to claim the reserved name or path.
    """
    return (
        volume_mount.name == DATA_DIR_MOUNT_NAME
        or volume_mount.mount_path == DATA_DIR_MOUNT_PATH
    )


def mount_host_path(volume_mount: Optional[K8sVolumeMount]) -> Optional[str]:
    """The host path a mount points at, or None if it isn't a hostPath mount."""
    if volume_mount is None or volume_mount.volume_source is None:
        return None
    if volume_mount.volume_source.host_path is None:
        return None
    return volume_mount.volume_source.host_path.path or None


def build_data_dir_mount(host_path: Optional[str] = None) -> K8sVolumeMount:
    """The canonical data-dir mount for a host path."""
    return K8sVolumeMount(
        name=DATA_DIR_MOUNT_NAME,
        mount_path=DATA_DIR_MOUNT_PATH,
        read_only=False,
        volume_source=VolumeSource(
            host_path=HostPathVolumeSource(
                path=host_path or DEFAULT_DATA_DIR_HOST_PATH,
                type="DirectoryOrCreate",
            )
        ),
    )


def ensure_data_dir_mount(
    volume_mounts: Optional[List[K8sVolumeMount]],
) -> List[K8sVolumeMount]:
    """Return the list with the reserved slot filled, defaulting the host path.

    An empty list means the row predates the mount being configurable
    (``volume_mounts`` did not exist before v2.2.0, and every write since then
    goes through :func:`normalize_data_dir_mount`, so a non-empty list always
    holds the data dir at index 0). This is the *render*-side backstop for such
    a row: the DaemonSet template has no fallback of its own, so without this
    it would render with no persistent data dir — worker data lost on every pod
    restart, with nobody to report it to. A list that is already populated is
    passed through untouched; rewriting stored values is the persist path's job.
    """
    mounts = list(volume_mounts or [])
    if mounts:
        return mounts
    return [build_data_dir_mount()]


def normalize_data_dir_mount(k8s_options: "K8sOptions") -> None:
    """Rewrite the reserved slot of ``k8s_options.volume_mounts`` in place.

    Index 0 is replaced with the canonical mount carrying its own host path:
    name, mountPath, readOnly and the hostPath type are the server's, so
    whatever the caller sent for them is dropped. The rest of the list is left
    exactly as submitted — the caller's own mounts, in the caller's order.

    Callers validate the slot first (the route layer refuses a submission whose
    index 0 is missing, is not the data dir, or is not a hostPath mount), so an
    absent host path falls back to :data:`DEFAULT_DATA_DIR_HOST_PATH` rather
    than being an error here.
    """
    mounts = k8s_options.volume_mounts or []
    k8s_options.volume_mounts = [
        build_data_dir_mount(mount_host_path(mounts[0]) if mounts else None),
        *mounts[1:],
    ]


class CloudOptions(BaseModel):
    volumes: Optional[List[Volume]] = None


class WorkerPoolCreate(WorkerPoolUpdate):
    instance_type: str
    os_image: str
    image_name: str
    # ``default_factory``, not ``default={}``: a default is not validated, so
    # an omitted ``cloud_options`` stayed a raw dict on the model and every
    # ``model_dump`` of it -- the create routes dump the input to build the row
    # -- warned ``PydanticSerializationUnexpectedValue``. Both routes already
    # coerce a falsy value to ``CloudOptions()`` before it reaches the column,
    # so what is stored does not change.
    cloud_options: Optional[CloudOptions] = Field(
        default_factory=CloudOptions,
        sa_column=Column(pydantic_column_type(CloudOptions)),
    )
    zone: Optional[str] = None
    # instance_spec is for UI to store the instance_type's extended specifications for display.
    instance_spec: Optional[Dict[str, Any]] = Field(
        default=None, sa_column=Column(JSON)
    )


class WorkerPoolBase(WorkerPoolCreate):
    cluster_id: int = Field(
        sa_column=Column(Integer, ForeignKey("clusters.id", ondelete="CASCADE"))
    )
    # Mirrors the cluster's owner_principal_id (NOT NULL since clusters are
    # always Org-owned). The route layer copies the parent cluster's
    # value so the row can be filtered without a join.
    owner_principal_id: Optional[int] = Field(
        default=None, foreign_key="principals.id", nullable=False
    )


class WorkerPool(WorkerPoolBase, BaseModelMixin, table=True):
    __tablename__ = "worker_pools"
    __table_args__ = (
        sa.Index("idx_worker_pools_deleted_at_created_at", "deleted_at", "created_at"),
    )
    id: Optional[int] = Field(default=None, primary_key=True)
    cluster: Optional["Cluster"] = Relationship(
        back_populates="cluster_worker_pools",
        sa_relationship_kwargs={"lazy": "noload"},
    )
    pool_workers: list["Worker"] = Relationship(
        sa_relationship_kwargs={"lazy": "noload"},
        back_populates="worker_pool",
    )
    _workers: int = PrivateAttr(default=-1)
    _ready_workers: int = PrivateAttr(default=-1)

    @computed_field()
    @property
    def workers(self) -> int:
        try:
            if self._workers >= 0:
                return self._workers
        except TypeError:
            pass
        return len(self.pool_workers or [])

    @computed_field()
    @property
    def ready_workers(self) -> int:
        try:
            if self._ready_workers >= 0:
                return self._ready_workers
        except TypeError:
            pass

        return len([w for w in self.pool_workers or [] if w.state.value == 'ready'])

    def __hash__(self):
        return hash(self.id)

    def __eq__(self, other):
        if super().__eq__(other) and isinstance(other, WorkerPool):
            return self.id == other.id
        return False

    def __init__(
        self,
        workers: int = -1,
        ready_workers: int = -1,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._workers = workers
        self._ready_workers = ready_workers


class WorkerPoolPublic(WorkerPoolBase, PublicFields):
    workers: int = Field(default=0)
    ready_workers: int = Field(default=0)


WorkerPoolsPublic = PaginatedList[WorkerPoolPublic]


class ClusterProvider(Enum):
    Docker = "Docker"
    Kubernetes = "Kubernetes"
    DigitalOcean = "DigitalOcean"
    Shuihua = "Shuihua"
    Fluence = "Fluence"


class CloudCredentialBase(SQLModel):
    """
    Supports providers other than Kubernetes and Docker.
    """

    name: str
    description: Optional[str] = None
    provider: ClusterProvider = Field(default=ClusterProvider.DigitalOcean)
    key: Optional[str] = None
    options: Optional[Dict[str, Any]] = Field(default=None, sa_column=Column(JSON))
    # Every cloud credential belongs to one Org (mirrors cluster scope).
    # The route fills this with ctx.current_principal_id or PLATFORM_ORG when
    # the caller omits it.
    owner_principal_id: Optional[int] = Field(
        default=None, foreign_key="principals.id", nullable=False
    )


class CloudCredentialUpdate(CloudCredentialBase):
    secret: Optional[str] = None


class CloudCredentialCreate(CloudCredentialUpdate):
    pass


class CloudCredential(CloudCredentialCreate, BaseModelMixin, table=True):
    __tablename__ = "cloud_credentials"
    __table_args__ = (
        sa.Index(
            "idx_cloud_credentials_deleted_at_created_at", "deleted_at", "created_at"
        ),
    )
    id: Optional[int] = Field(default=None, primary_key=True)

    def __hash__(self):
        return hash(self.id)

    def __eq__(self, other):
        if super().__eq__(other) and isinstance(other, CloudCredential):
            return self.id == other.id
        return False


class CloudCredentialListParams(ListParams):
    sortable_fields: ClassVar[List[str]] = [
        "name",
        "provider",
        "created_at",
        "updated_at",
    ]


class CloudCredentialPublic(CloudCredentialBase, PublicFields):
    pass


CloudCredentialsPublic = PaginatedList[CloudCredentialPublic]


class ClusterStateEnum(str, Enum):
    PENDING = 'pending'
    PROVISIONING = 'provisioning'
    PROVISIONED = 'provisioned'
    READY = 'ready'


class ClusterUpdate(SQLModel):
    name: str
    description: Optional[str] = None
    gateway_endpoint: Optional[str] = None
    server_url: Optional[str] = None
    # Per-cluster default container registry. Promoted out of worker_config
    # so it can be referenced/overridden independently of the worker process
    # config (image rendering, registration token, worker config response
    # all read this directly). Falls back to the server's
    # GPUSTACK_SYSTEM_DEFAULT_CONTAINER_REGISTRY when unset.
    system_default_container_registry: Optional[str] = Field(
        default=None, sa_column=Column(String(255), nullable=True)
    )
    worker_config: Optional[PredefinedConfigNoDefaults] = Field(
        default=None,
        sa_column=Column(
            pydantic_column_type(
                PredefinedConfigNoDefaults,
                exclude_none=True,
                exclude_unset=True,
                exclude_defaults=True,
            )
        ),
    )
    k8s_options: Optional[K8sOptions] = Field(
        default=None,
        sa_column=Column(
            pydantic_column_type(
                K8sOptions,
                exclude_none=True,
                exclude_unset=True,
                exclude_defaults=True,
            )
        ),
    )
    # Per-cluster, because "how far apart are two workers" is a property of the
    # fleet and a worker belongs to exactly one cluster. Stored alongside
    # `k8s_options` and handled identically.
    topology: Optional[ClusterTopology] = Field(
        default=None,
        sa_column=Column(
            pydantic_column_type(
                ClusterTopology,
                exclude_none=True,
                exclude_unset=True,
                exclude_defaults=True,
            )
        ),
    )

    @field_validator("topology")
    def validate_topology(cls, v: Optional[ClusterTopology]):
        """Refuse a declaration that cannot become a tree.

        Only the declaration is validated, never the data: a custom layer
        naming a parent that does not exist, or taking a vocabulary id as its
        name, means the operator's intent is unknowable, while a worker missing
        a label is a normal state the tree already has a place for. Rejecting
        the second would make labelling a precondition for saving, which is
        exactly backwards — values are filled in *after*, using the tree to see
        who is still missing.
        """
        if v is None:
            return v

        from gpustack.topology.tree import TopologyError
        from gpustack.topology.vocabulary import validate_declaration

        try:
            validate_declaration(v)
        except TopologyError as e:
            raise ValueError(str(e)) from e

        return v

    @field_validator("server_url")
    def validate_server_url(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and len(v) == 0:
            return None
        if v is not None:
            parsed = urlparse(v)
            if not parsed.scheme or not parsed.netloc:
                raise ValueError("Invalid server_url format")
            return v.rstrip("/")
        return v


class ClusterCreateBase(ClusterUpdate):
    provider: ClusterProvider = Field(default=ClusterProvider.Docker)
    credential_id: Optional[int] = Field(
        default=None, foreign_key="cloud_credentials.id"
    )
    region: Optional[str] = None
    # Every cluster belongs to one Org. The route layer fills this with
    # ctx.current_principal_id (or PLATFORM_PRINCIPAL_ID for admin in "All"
    # mode) when callers omit it; sharing across Orgs is expressed via
    # cluster_access rather than NULL ownership.
    owner_principal_id: Optional[int] = Field(
        default=None, foreign_key="principals.id", nullable=False
    )


class ClusterCreate(ClusterCreateBase):
    worker_pools: Optional[List[WorkerPoolCreate]] = Field(default=None)


class ClusterBase(ClusterCreateBase):
    state: ClusterStateEnum = ClusterStateEnum.PROVISIONING
    state_message: Optional[str] = Field(
        default=None, sa_column=Column(Text, nullable=True)
    )
    reported_gateway_endpoint: Optional[str] = None
    is_default: bool = Field(default=False)
    # SYSTEM principal that represents this cluster's bootstrap
    # account. Nullable so a cluster can be created before its service
    # principal is provisioned; SET NULL on principal delete so an
    # orphaned bootstrap row doesn't drag the cluster down with it.
    # UNIQUE: at most one cluster claims a given SYSTEM principal.
    system_principal_id: Optional[int] = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("principals.id", ondelete="SET NULL"),
            nullable=True,
            unique=True,
        ),
    )


class ClusterLoadSummary(BaseModel):
    ready_workers: int = Field(default=0)
    online_gpus: int = Field(default=0)
    gpu_utilization: Optional[float] = Field(default=None)
    gpu_utilization_max: Optional[float] = Field(default=None)
    vram_utilization: Optional[float] = Field(default=None)
    vram_utilization_max: Optional[float] = Field(default=None)
    vram_used: Optional[int] = Field(default=None)
    vram_allocated: Optional[int] = Field(default=None)
    vram_total: Optional[int] = Field(default=None)
    vram_allocation_rate: Optional[float] = Field(default=None)
    cpu_utilization: Optional[float] = Field(default=None)
    cpu_utilization_max: Optional[float] = Field(default=None)
    ram_utilization: Optional[float] = Field(default=None)
    ram_utilization_max: Optional[float] = Field(default=None)
    ram_used: Optional[int] = Field(default=None)
    ram_total: Optional[int] = Field(default=None)


class Cluster(ClusterBase, BaseModelMixin, table=True):
    __tablename__ = "clusters"
    __table_args__ = (
        sa.Index("idx_clusters_deleted_at_created_at", "deleted_at", "created_at"),
        # At most one default cluster per Org (partial unique on
        # is_default + soft-delete predicate). Each Org's deploy form
        # falls back to its own default; admin "All" falls back to the
        # platform Org's default.
        sa.Index(
            "uix_clusters_default_per_org",
            "owner_principal_id",
            unique=True,
            sqlite_where=sa.text("is_default = 1 AND deleted_at IS NULL"),
            postgresql_where=sa.text("is_default = true AND deleted_at IS NULL"),
        ),
    )
    id: Optional[int] = Field(default=None, primary_key=True)
    hashed_suffix: str = Field(nullable=False, default=secrets.token_hex(6))
    registration_token: Optional[str] = Field(
        nullable=True, default=secrets.token_hex(16)
    )
    cluster_worker_pools: List[WorkerPool] = Relationship(
        sa_relationship_kwargs={"cascade": "delete", "lazy": "noload"},
        back_populates="cluster",
    )
    cluster_models: List["Model"] = Relationship(
        sa_relationship_kwargs={"lazy": "noload"}, back_populates="cluster"
    )
    cluster_model_instances: List["ModelInstance"] = Relationship(
        sa_relationship_kwargs={"lazy": "noload"}, back_populates="cluster"
    )
    # The SYSTEM principal this cluster's bootstrap token authenticates
    # as. 1:1 via the UNIQUE ``system_principal_id`` FK above. Back-
    # populated from :attr:`Principal.cluster`. ``cascade="delete"``
    # restores the prior cluster→principal cleanup semantic: the
    # legacy schema had ``principals.cluster_id ON DELETE CASCADE``,
    # so deleting a cluster also dropped its bootstrap principal. The
    # inverted FK can't express that cascade at the DB level
    # (``ON DELETE SET NULL`` only fires the other direction), so the
    # ORM-level cascade in :class:`BaseModelMixin` re-creates it.
    system_principal: Optional["Principal"] = Relationship(
        sa_relationship_kwargs={
            "cascade": "delete",
            "lazy": "noload",
            "uselist": False,
            "foreign_keys": "[Cluster.system_principal_id]",
        },
        back_populates="cluster",
    )
    cluster_workers: List["Worker"] = Relationship(
        sa_relationship_kwargs={"cascade": "delete", "lazy": "noload"},
        back_populates="cluster",
    )
    _models: int = PrivateAttr(default=-1)
    _workers: int = PrivateAttr(default=-1)
    _ready_workers: int = PrivateAttr(default=-1)
    _gpus: int = PrivateAttr(default=-1)
    _load: Optional[ClusterLoadSummary] = PrivateAttr(default=None)

    @computed_field()
    @property
    def load(self) -> Optional[ClusterLoadSummary]:
        try:
            value = self._load
        except (TypeError, AttributeError):
            return None
        return value if isinstance(value, ClusterLoadSummary) else None

    @computed_field()
    @property
    def workers(self) -> int:
        try:
            if self._workers >= 0:
                return self._workers
        except (TypeError, AttributeError):
            pass
        return len(self.cluster_workers or [])

    @computed_field()
    @property
    def ready_workers(self) -> int:
        try:
            if self._ready_workers >= 0:
                return self._ready_workers
        except (TypeError, AttributeError):
            pass
        return len([w for w in self.cluster_workers or [] if w.state.value == 'ready'])

    @computed_field(alias="gpus")
    @property
    def gpus(self) -> int:
        try:
            if self._gpus >= 0:
                return self._gpus
        except (TypeError, AttributeError):
            pass
        count = 0
        for worker in self.cluster_workers or []:
            if worker.status is None or worker.status.gpu_devices is None:
                continue
            count += len(worker.status.gpu_devices)
        return count

    @computed_field(alias="models")
    @property
    def models(self) -> int:
        try:
            if self._models >= 0:
                return self._models
        except (TypeError, AttributeError):
            pass
        return len(self.cluster_models or [])

    def __hash__(self):
        return hash(self.id)

    def __eq__(self, other):
        if super().__eq__(other) and isinstance(other, Cluster):
            return self.id == other.id
        return False

    def __init__(
        self,
        workers: int = -1,
        ready_workers: int = -1,
        gpus: int = -1,
        models: int = -1,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._workers = workers
        self._ready_workers = ready_workers
        self._gpus = gpus
        self._models = models


class ClusterListParams(ListParams):
    sortable_fields: ClassVar[List[str]] = [
        "name",
        "provider",
        "state",
        "workers",
        "ready_workers",
        "gpus",
        "models",
        "load.gpu_utilization",
        "load.vram_utilization",
        "load.vram_allocation_rate",
        "load.cpu_utilization",
        "load.ram_utilization",
        "created_at",
        "updated_at",
    ]


class ClusterPublic(ClusterBase, PublicFields):
    workers: int = Field(default=0)
    ready_workers: int = Field(default=0)
    gpus: int = Field(default=0)
    models: int = Field(default=0)
    load: Optional[ClusterLoadSummary] = Field(default=None)
    worker_config: Optional[PredefinedConfigPublic] = Field(default=None)
    k8s_options: Optional[K8sOptionsPublic] = Field(default=None)


ClustersPublic = PaginatedList[ClusterPublic]


class SensitiveRegistrationConfig(SensitivePredefinedConfig):
    model_config = ConfigDict(extra="ignore")
    token: str


class ClusterRegistrationTokenPublic(BaseModel):
    """
    The arguments of docker run command to register a worker.
    The env attribute is basically a dict of environment variables parsed from SensitiveRegistrationConfig.
    """

    token: str
    server_url: str
    image: str
    env: Dict[str, str]
    args: List[str]


class CredentialType(str, Enum):
    SSH = "ssh"
    CA = "ca"
    X509 = "x509"


class SSHKeyOptions(BaseModel):
    algorithm: str = Field(default="RSA")
    length: int = Field(default=2048)


class CredentialBase(SQLModel):
    external_id: Optional[str] = Field(
        default=None, sa_column=Column(String(255), nullable=True)
    )
    credential_type: CredentialType = Field(default=CredentialType.SSH)
    # pem format public key
    public_key: str = Field(sa_column=Column(Text, nullable=False))
    # base64 encoded private key
    encoded_private_key: str = Field(default="", sa_column=Column(Text, nullable=False))
    # e.g. RSA, ED25519
    ssh_key_options: Optional[SSHKeyOptions] = Field(
        default=None,
        sa_column=Column(pydantic_column_type(SSHKeyOptions), nullable=True),
    )


class Credential(CredentialBase, BaseModelMixin, table=True):
    __tablename__ = "credentials"
    __table_args__ = (sa.Index("idx_credentials_external_id", "external_id"),)
    id: Optional[int] = Field(default=None, primary_key=True)

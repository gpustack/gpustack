"""Deployment documents: the YAML a set of model deployments is exported to
and imported from.

The document holds one entry per YAML document, separated by ``---``. An entry
is a ``ModelCreate`` body minus the server-derived fields, plus the cluster it
belongs to by name, so a document exported here imports unchanged into the
install it came from. Only the schema and the dump live here; the routes do
the visibility checks and the transaction.
"""

from copy import deepcopy
from datetime import datetime, timezone
from enum import Enum
from types import UnionType
from typing import (
    Any,
    Dict,
    Iterable,
    List,
    NamedTuple,
    Optional,
    Set,
    Type,
    Union,
    get_args,
    get_origin,
)

import yaml
from pydantic import BaseModel, NonNegativeInt, ValidationError

from gpustack.utils.yaml_error import describe_yaml_error

from .models import (
    Model,
    ModelCreate,
    ModelPublic,
    ModelSource,
    PDPlanCommit,
    ScalingSchedule,
    default_backend,
    schedule_sets_floor,
)
from .pd_mode_resolution import PDDeploymentResolution
from .source import unknown_keys

# Fields the server derives or that bind a row to one environment. Dropped on
# export and re-derived on import, so a document never carries them.
# ``cluster_id`` among them: the document says which cluster a deployment
# belongs to by name, under ``cluster_name``, and the route resolves it.
# ``resource_pool_id`` names GPUs of one cluster by an id only its install knows:
# an overwrite leaves the deployment in its pool, a new one starts outside.
SERVER_MANAGED_FIELDS = frozenset(
    {
        "id",
        "created_at",
        "updated_at",
        "deleted_at",
        "ready_replicas",
        "meta",
        "cluster_id",
        "resource_pool_id",
        "owner_principal_id",
        "access_policy",
        "revision_history_limit",
        "pd_plan_commit",
    }
)

# LoraListEntry fields populated only once an adapter is mounted on an instance.
LORA_RUNTIME_FIELDS = frozenset({"path", "model_file_id"})

# ``name`` first so a reader can tell entries apart at a glance, then
# ``cluster_name``. The rest keep the schema's declaration order (ModelSource
# fields, then the deployment ones).
#
# ``cluster_name`` names the deployment's cluster instead of carrying its id, and
# has no ``ModelCreate`` counterpart -- hence the literal entry. An id is only
# meaningful in the install that issued it: restoring into a fresh install
# where the ids are numbered differently would place deployments in the wrong
# clusters without failing. A name that does not exist there fails loudly.
ENTRY_FIELDS: List[str] = ["name", "cluster_name"] + [
    field
    for field in ModelCreate.model_fields
    if field != "name" and field not in SERVER_MANAGED_FIELDS
]

# What an overwrite writes onto the existing row. Everything outside this
# list is left alone: a ModelCreate dump also carries owner_principal_id and
# access_policy at their defaults, and writing those would re-home the row to
# the platform Org and drop the grants scoping it to its own.
# ``enable_model_route`` is not a column -- it settles routes instead -- and
# neither is ``cluster_name``, which names what ``cluster_id`` holds. An overwrite
# does write the cluster, from the id the route resolved the name to; see
# ``_persist_model_update``.
#
# Derived, so a new ModelSpecBase field joins both the export and the
# overwrite set on its own. ``test_entry_fields_are_pinned`` holds the list to
# a golden copy so that stays a deliberate act.
OVERWRITABLE_FIELDS: List[str] = [
    field
    for field in ENTRY_FIELDS
    if field not in {"enable_model_route", "cluster_name"}
]


class DeploymentExportRequest(BaseModel):
    ids: Optional[List[int]] = None
    """Deployments to export; omitted means every deployment the caller can see."""
    cluster_id: Optional[int] = None
    """Narrow the export to one cluster."""


def deployment_config_view(
    data: Dict[str, Any], model: Type[BaseModel] = ModelCreate
) -> Dict[str, Any]:
    """Render configuration in schema order, omitting unset model fields.

    Only declared model fields are cleaned. Free-form dictionaries, unknown
    historical fields, and explicit empty overrides keep their values. No
    validation or defaults are applied, so old snapshots remain inspectable.
    The result is detached from the configuration used for persistence.
    """
    result = {}
    for name in dict.fromkeys([*model.model_fields, *data]):
        if name not in data:
            continue
        if model is ScalingSchedule and name == "paused":
            continue
        field = model.model_fields.get(name)
        value = data[name]
        if field is not None and value is None:
            continue
        nested = _nested_model(field.annotation) if field is not None else None
        if nested is not None and isinstance(value, dict):
            result[name] = deployment_config_view(value, nested)
        elif nested is not None and isinstance(value, list):
            result[name] = [
                (
                    deployment_config_view(item, nested)
                    if isinstance(item, dict)
                    else deepcopy(item)
                )
                for item in value
            ]
        else:
            result[name] = deepcopy(value)
    return result


def _bare_lora_entry(entry: Dict[str, Any], prefix: str) -> Dict[str, Any]:
    lora_name = entry.get("lora_name") or ""
    if lora_name.startswith(prefix):
        entry["lora_name"] = lora_name[len(prefix) :]
    return {
        key: value for key, value in entry.items() if key not in LORA_RUNTIME_FIELDS
    }


def _entry_projection(
    data: Dict[str, Any],
    name: str,
    enable_model_route: bool,
    cluster_name: Optional[str],
) -> Dict[str, Any]:
    """Project a dumped model onto the document's fields, in declaration order
    with ``None`` values left out. LoRA names come out as the bare short names
    clients see; import re-adds the stored ``<base>:`` prefix.

    A deployment with no cluster leaves ``cluster_name`` out entirely, like every
    other unset field."""
    data = deployment_config_view(data)
    data["enable_model_route"] = enable_model_route
    if cluster_name is not None:
        data["cluster_name"] = cluster_name
    if data.get("lora_list"):
        prefix = f"{name}:"
        data["lora_list"] = [
            _bare_lora_entry(entry, prefix) for entry in data["lora_list"]
        ]
    return {field: data[field] for field in ENTRY_FIELDS if field in data}


def deployment_entry(
    model: Model, enable_model_route: bool, cluster_name: Optional[str]
) -> Dict[str, Any]:
    """One document entry for a stored deployment."""
    # Export and preview the same effective backend a legacy import resolves,
    # so an untouched backup never asks to overwrite a running deployment.
    data = model.model_dump(mode="json")
    if not model.backend:
        data["backend"] = default_backend(model).value
    schedule = model.scaling_schedule
    if (
        schedule
        and schedule.enabled
        and not schedule_sets_floor(model.autoscaling_policy, schedule)
    ):
        data["replicas"] = schedule.baseline_replicas
    return _entry_projection(
        data,
        model.name,
        enable_model_route,
        cluster_name,
    )


def entry_document_form(
    entry: ModelCreate, cluster_name: Optional[str]
) -> Dict[str, Any]:
    """An import entry in the shape :func:`deployment_entry` renders a row in,
    so a diff between the two speaks the document's vocabulary rather than the
    ORM's. Call it before the create checks run: they normalize LoRA names and
    the replica count in place, and the user is owed a diff against what they
    wrote.

    ``cluster_name`` is the cluster the entry would land in, which is not always
    the one the document names -- an import may force one. The diff has to
    show where the deployment actually goes.
    """
    return _entry_projection(
        entry.model_dump(mode="json"),
        entry.name,
        bool(entry.enable_model_route),
        cluster_name,
    )


def _unset(value: Any) -> bool:
    """Whether a projected field says nothing is configured.

    The two sides spell that differently. A column stored as NULL is left out
    of the export, while re-reading the same document materializes the field's
    ``ModelCreate`` default — an empty ``worker_selector`` against a missing
    one, an empty ``lora_list`` against no key at all. Both mean unset, so
    neither may read as a change.
    """
    return value is None or value == {} or value == []


def diff_entries(
    current: Dict[str, Any], desired: Dict[str, Any]
) -> List["DeploymentChange"]:
    """Fields that differ between two projections, in document order.

    Both sides leave unset fields out, so a field present on one side only
    diffs against ``None`` — which is exactly what deleting it from the
    document means.
    """
    changes: List["DeploymentChange"] = []
    for field in ENTRY_FIELDS:
        before, after = current.get(field), desired.get(field)
        if before == after or (_unset(before) and _unset(after)):
            continue
        changes.append(DeploymentChange(field=field, current=before, desired=after))
    return changes


def dump_deployments(
    models: Iterable[Model],
    route_backed_ids: Set[int],
    cluster_names: Dict[int, str],
    exported_at: Optional[datetime] = None,
) -> str:
    """Render ``models`` as a deployment document.

    ``route_backed_ids`` are the model ids that have a model route created
    alongside them — what ``enable_model_route`` re-creates on import.
    ``cluster_names`` maps cluster id to name, since the document names
    clusters rather than numbering them. Apart from the timestamp in the
    header comment the output is a pure function of the rows, so a re-export
    diffs cleanly.
    """
    # Lazy import: gpustack.extension pulls in the server stack, which imports
    # this module.
    from gpustack.extension import resolve_version_info

    if exported_at is None:
        exported_at = datetime.now(timezone.utc)
    header = (
        f"# Exported from GPUStack {resolve_version_info()[0]} "
        f"at {exported_at:%Y-%m-%dT%H:%M:%SZ}\n"
    )
    entries = [
        deployment_entry(
            model,
            model.id in route_backed_ids,
            cluster_names.get(model.cluster_id),
        )
        for model in models
    ]
    # One YAML document per deployment, so each starts at the left margin and
    # `---` marks where the next begins. A deployment can then be read, copied
    # or hand-edited on its own, without re-indenting it out of a list.
    return header + yaml.safe_dump_all(entries, sort_keys=False, allow_unicode=True)


class DeploymentImportRequest(BaseModel):
    content: str
    """The document text; the client reads the file and uploads it as a string."""
    cluster_id: Optional[int] = None
    """Cluster to force every entry into, whatever the document says.

    Omitted, each entry lands where it belongs: the cluster its own
    ``cluster_name`` names, or -- for a deployment that already exists -- the one
    it already lives in. Either way the cluster is an ordinary field of the
    entry: one that disagrees with the row moves the deployment there, under
    the same stopped-deployment gate as the rest of an overwrite."""
    dry_run: bool = False
    versioned_pd: bool = False
    pd_plan_commits: Dict[str, PDPlanCommit] = {}
    """Plan only, write nothing."""
    overwrite: List[str] = []
    """Deployments the caller agreed to replace, by name. An entry that would
    overwrite one not named here is refused rather than applied.

    Consent is to the *set of rows*, not to the diff that was on screen: a
    name here still authorizes whatever the document says by the time the
    write runs. A name that turns out not to need overwriting is ignored
    rather than rejected -- an entry can go from ``update`` to ``unchanged``
    between the plan and the write, and that is not the caller's mistake.
    ``replica_overrides`` is stricter because an unmatched name there would
    silently fail to apply a value the caller asked for."""
    replica_overrides: Dict[str, NonNegativeInt] = {}
    """Replica counts to use instead of the document's, by deployment name, so
    one document suits environments of different sizes without being edited."""


class DeploymentActionEnum(str, Enum):
    CREATE = "create"
    UPDATE = "update"
    UNCHANGED = "unchanged"


class DeploymentChange(BaseModel):
    field: str
    """The document's own field name. Clients map it to a display label —
    the UI wording lives with the rest of their translations, not here."""
    current: Any = None
    desired: Any = None


class DeploymentPlanEntry(BaseModel):
    index: int
    name: Optional[str] = None
    action: Optional[DeploymentActionEnum] = None
    """None when the entry did not parse, leaving nothing to plan."""
    desired: Dict[str, Any] = {}
    """The entry as the document describes it, in the document's own fields —
    what a client renders the preview row from. Empty when it did not parse."""
    current: Dict[str, Any] = {}
    """The deployment this entry would replace, projected onto the same fields
    in the same order, so the two render as a diff of one document against
    another. Empty when no deployment of that name exists yet."""
    raw: Dict[str, Any] = {}
    """The entry as the file spells it, populated only when it failed to
    validate — exactly when ``desired`` is empty. An invalid entry is the one
    a user most needs to edit, and without this there would be nothing to put
    in front of them to edit."""
    changes: List[DeploymentChange] = []
    """Populated for an overwrite; what replacing the row would alter."""
    pd_preview: Optional[PDDeploymentResolution] = None
    errors: List[str] = []
    """Unlabelled: the entry they belong to is named right here."""


class DeploymentImportResult(BaseModel):
    dry_run: bool
    valid: bool
    """No entry has errors. What gates the client's confirm button."""
    entries: List[DeploymentPlanEntry]
    items: List[ModelPublic] = []
    """The rows as written, in document order; empty on a dry run."""


def entry_label(index: int, name: Optional[str]) -> str:
    """How an entry is named in an error message."""
    return f"deployment[{index}] ({name})" if name else f"deployment[{index}]"


class LoadedEntry(NamedTuple):
    """One item of the document, whether or not it parsed."""

    index: int
    name: Optional[str]
    """The document's ``name``, kept even when the entry failed to validate.
    None when absent or not a string; ``raw`` keeps what the file said."""
    entry: Optional[ModelCreate]
    """None when the entry did not parse."""
    errors: List[str]
    raw: Dict[str, Any] = {}
    """The item as the file spells it, before validation."""
    cluster_name: Optional[str] = None
    """The cluster the entry names, if it names one. Held apart from ``entry``
    because it is the document's field rather than ``ModelCreate``'s: the
    route resolves the name against the caller's Org, which parsing cannot
    reach."""
    raw_backend: Optional[str] = None
    """Backend spelling from the document before canonicalization."""
    raw_role_backends: Optional[Dict[str, Any]] = None
    """Role backend spellings from the document, keyed by role name."""

    @property
    def label(self) -> str:
        return entry_label(self.index, self.name)


def _raw_backend_fields(raw: Dict[str, Any]) -> tuple[Optional[str], Dict[str, Any]]:
    raw_backend = raw.get("backend")
    if not isinstance(raw_backend, str):
        raw_backend = None
    raw_role_backends: Dict[str, Any] = {}
    raw_roles = raw.get("roles")
    if isinstance(raw_roles, list):
        raw_role_backends = {
            item["name"]: item.get("backend")
            for item in raw_roles
            if isinstance(item, dict) and isinstance(item.get("name"), str)
        }
    return raw_backend, raw_role_backends


def preserve_unchanged_import_backends(
    entry: ModelCreate,
    *,
    raw_backend: Optional[str],
    raw_role_backends: Optional[Dict[str, Any]],
    stored: Optional[Model],
) -> None:
    """Keep stored backend spellings for unchanged values unless enabling PD."""
    if stored is None:
        return
    # A new PD plan must use the same canonical engine names for preview,
    # role validation and persistence, including roles that inherit the backend.
    if stored.disaggregation is None and entry.disaggregation is not None:
        return
    if raw_backend and raw_backend == stored.backend:
        entry.backend = stored.backend
    if raw_role_backends and entry.roles and stored.roles:
        stored_backends = {role.name: role.backend for role in stored.roles}
        for role in entry.roles:
            raw_backend_for_role = raw_role_backends.get(role.name)
            stored_backend = stored_backends.get(role.name)
            if (
                isinstance(raw_backend_for_role, str)
                and raw_backend_for_role == stored_backend
            ):
                role.backend = stored_backend


def _validation_error_line(error: Dict[str, Any]) -> str:
    location = ".".join(str(part) for part in error["loc"])
    return f"{location}: {error['msg']}" if location else error["msg"]


def _nested_model(annotation: Any) -> Optional[Type[BaseModel]]:
    """The pydantic model a field holds, seen through Optional / List wrappers."""
    if isinstance(annotation, type):
        return annotation if issubclass(annotation, BaseModel) else None
    if get_origin(annotation) in (Union, UnionType, list):
        for argument in get_args(annotation):
            nested = _nested_model(argument)
            if nested is not None:
                return nested
    return None


def _unknown_paths(
    raw: Dict[str, Any], model: Type[BaseModel], prefix: str = ""
) -> List[str]:
    """Keys ``model`` has no field for, at every depth, as ``a.b[0].c`` paths.

    Pydantic ignores extra keys inside nested models too, so a typo in
    ``gpu_selector`` or a new ``lora_list`` option would otherwise vanish.
    """
    paths = [f"{prefix}{key}" for key in unknown_keys(raw, model)]
    for name, field in model.model_fields.items():
        nested = _nested_model(field.annotation)
        value = raw.get(name)
        if nested is None or value is None:
            continue
        items = value if isinstance(value, list) else [value]
        for position, item in enumerate(items):
            if isinstance(item, dict):
                index = f"[{position}]" if isinstance(value, list) else ""
                paths += _unknown_paths(item, nested, f"{prefix}{name}{index}.")
    return paths


def _lora_runtime_paths(raw: Dict[str, Any]) -> List[str]:
    lora_list = raw.get("lora_list")
    if not isinstance(lora_list, list):
        return []
    return [
        f"lora_list[{position}].{key}"
        for position, item in enumerate(lora_list)
        if isinstance(item, dict)
        for key in sorted(LORA_RUNTIME_FIELDS & {str(key) for key in item})
    ]


def _document_entries(documents: List[Any]) -> List[Any]:
    """The deployments a parsed file carries, in either spelling.

    Export writes one deployment per YAML document. A single document holding
    a list is how it used to be written, and still reads: a file exported
    before the change stays importable, as does a hand-written list.
    """
    if len(documents) == 1 and isinstance(documents[0], list):
        return documents[0]
    # A trailing `---`, or a leading one before the first deployment, parses as
    # an empty document rather than an entry with nothing in it.
    entries = [document for document in documents if document is not None]
    if not entries or not all(isinstance(entry, dict) for entry in entries):
        raise ValueError(
            "the document must hold one deployment per '---' section, "
            "or a single list of deployments"
        )
    return entries


def load_deployments(text: str) -> List[LoadedEntry]:
    """Parse a document strictly, one ``LoadedEntry`` per deployment in order.

    A file that is not valid YAML, or that holds something other than
    deployments, raises ``ValueError`` at once — there is no plan to show for
    it. Entry problems are collected on the entry they belong to instead,
    alongside the entries that did parse, so the route can run its own checks
    on those and report everything in one pass. Unknown and server-managed
    fields are errors at every depth, not silently dropped: a document from a
    newer GPUStack must not lose configuration on the way in.
    """
    try:
        documents = list(yaml.safe_load_all(text))
    except Exception as e:
        raise ValueError(f"the document is not valid YAML: {describe_yaml_error(e)}")
    raw_entries = _document_entries(documents)

    loaded: List[LoadedEntry] = []
    first_index_by_name: Dict[str, int] = {}
    for index, raw in enumerate(raw_entries):
        errors: List[str] = []
        if not isinstance(raw, dict):
            loaded.append(LoadedEntry(index, None, None, ["must be a mapping"]))
            continue
        # Only a string can be looked up or labelled with; anything else is
        # reported by validation below and kept in ``raw``.
        name = raw.get("name")
        if not isinstance(name, str):
            name = None
        managed = sorted(str(key) for key in raw if key in SERVER_MANAGED_FIELDS)
        managed += _lora_runtime_paths(raw)
        if managed:
            errors.append(
                f"server-managed field(s) are not allowed: {', '.join(managed)}"
            )
        cluster_name = raw.get("cluster_name")
        if cluster_name is not None and not isinstance(cluster_name, str):
            errors.append("cluster_name: must be a string")
            cluster_name = None
        # ``cluster_name`` is the document's field, not ``ModelCreate``'s, so it is
        # held out of validation and of the unknown-field check. ``raw`` keeps
        # it: that is the item as the file spells it, which a client edits.
        spec = {key: value for key, value in raw.items() if key != "cluster_name"}
        unknown = sorted(
            path
            for path in _unknown_paths(spec, ModelCreate)
            if path not in SERVER_MANAGED_FIELDS
        )
        if unknown:
            errors.append(f"unknown field(s): {', '.join(unknown)}")
        try:
            # Older exports could leave backend unset. Resolve only those
            # spellings, then apply the full create validation to the entry.
            if spec.get("backend") in (None, ""):
                spec["backend"] = default_backend(ModelSource.model_validate(spec))
            entry = ModelCreate.model_validate(spec)
        except ValidationError as e:
            errors.extend(_validation_error_line(error) for error in e.errors())
            loaded.append(LoadedEntry(index, name, None, errors, raw, cluster_name))
            continue
        if entry.name in first_index_by_name:
            errors.append(
                "duplicate name, already used by "
                f"deployment[{first_index_by_name[entry.name]}]"
            )
            loaded.append(
                LoadedEntry(index, entry.name, None, errors, raw, cluster_name)
            )
            continue
        first_index_by_name[entry.name] = index
        raw_backend, raw_role_backends = _raw_backend_fields(raw)
        loaded.append(
            LoadedEntry(
                index,
                entry.name,
                entry,
                errors,
                cluster_name=cluster_name,
                raw_backend=raw_backend,
                raw_role_backends=raw_role_backends,
            )
        )
    return loaded

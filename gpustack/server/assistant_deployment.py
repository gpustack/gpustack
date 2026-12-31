"""Plan new deployments and evaluate placement for creates and edits.

Reuse model admission and scheduler checks before proposing a deployment.
"""

import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Optional

import httpx
from pydantic import BaseModel, Field

from gpustack.api.exceptions import AlreadyExistsException, HTTPException
from gpustack.policies.worker_filters.label_matching_filter import label_matching
from gpustack.routes import models as model_routes
from gpustack.scheduler.scheduler import model_gpus_per_replica
from gpustack.schemas.assistant import AssistantAction, AssistantDeploymentPayload
from gpustack.schemas.models import (
    BackendEnum,
    GPUSelector,
    ModelCreate,
    ModelUpdate,
    ModelWriteBase,
    PDModeEnum,
    SourceEnum,
    canonical_builtin_backend_name,
    get_backend_family,
    role_effective_model,
)
from gpustack.server.assistant_config import (
    DeploymentEdits,
    _patch_parameters,
    clear_switched_backend_fields,
    compose_model_edits,
    merge_deployment_parameters,
)
from gpustack.server.assistant_stream import (
    _project,
    _tool_error,
)
from gpustack.server.db import async_session
from gpustack.topology.tree import NODE_LAYER
from gpustack.utils.command import find_last_parameter
from gpustack.utils.gpu import make_gpu_id
from gpustack.utils.model_catalog import match_compute_capability
from gpustack.utils.redaction import redact_config, redact_parameters, redact_text

if TYPE_CHECKING:
    from gpustack.server.assistant_tools import AssistantTools, _DeploymentPlan


class Deployment(BaseModel, extra="forbid"):
    cluster_id: int = Field(gt=0)
    name: Optional[str] = None
    source: Literal["huggingface", "model_scope", "local_path"] = "huggingface"
    repo_id: Optional[str] = Field(default=None, max_length=160)
    filename: Optional[str] = None
    local_path: Optional[str] = None
    replicas: Optional[int] = Field(default=None, ge=1, le=100)
    backend: Optional[str] = None
    backend_version: Optional[str] = None
    model_set_id: Optional[int] = Field(default=None, gt=0)
    spec_index: Optional[int] = Field(default=None, ge=0)
    spec_name: Optional[str] = Field(default=None, max_length=160)
    config: Optional[DeploymentEdits] = None


_MEMORY_FRACTION_FLAGS = {
    "vllm": "--gpu-memory-utilization",
    "vllm-ascend": "--gpu-memory-utilization",
    "sglang": "--mem-fraction-static",
}
_GIB = 1024**3
_SOURCE_FIELDS = {
    "huggingface": ("huggingface_repo_id", "huggingface_filename"),
    "model_scope": ("model_scope_model_id", "model_scope_file_path"),
    "local_path": ("local_path",),
}
_PD_PLAN_FIELDS = (
    "pd_mode vendor readiness kv_load_failure_policy gather_layer "
    "prefill_replicas decode_replicas router_replicas prefill_gpu_ids decode_gpu_ids"
).split()


def _matches_catalog_model(query, entry, spec, model_set_id):
    if model_set_id is not None:
        return True
    fields = _SOURCE_FIELDS.get(spec.get("source"), ())
    identifier = spec.get(fields[0]) if fields else None
    if "/" in query:
        return bool(identifier and identifier.casefold() == query)
    names = [entry.get("name"), spec.get("name"), (identifier or "").rsplit("/", 1)[-1]]
    normalized = re.sub(r"[^a-z0-9]", "", query)
    return any(
        name and re.sub(r"[^a-z0-9]", "", name.casefold()) == normalized
        for name in names
    )


def _cached_model_source(query, source, files):
    for row in files:
        fields = _SOURCE_FIELDS.get(row.get("source"))
        if fields and row.get("state") == "ready":
            identifier = row.get(fields[0]) or ""
            if query.casefold() == identifier.casefold() and source in (
                "auto",
                row["source"],
            ):
                return row
    return {}


def _plan_source(args, catalog, files) -> dict:
    query = args.model_query
    local_path = args.local_path or (query if query.startswith("/") else None)
    if args.source == "local_path" or (args.source == "auto" and local_path):
        return {
            "source": "local_path",
            "local_path": local_path or catalog.get("local_path") or query,
        }
    metadata = catalog or _cached_model_source(query, args.source, files)
    source = (
        metadata.get("source", "huggingface") if args.source == "auto" else args.source
    )
    fields = _SOURCE_FIELDS[source]
    if source == "local_path":
        return {"source": source, "local_path": metadata.get("local_path")}
    repo = metadata.get(fields[0])
    if repo and "/" in query and query.casefold() != repo.casefold():
        raise ValueError(
            "The requested model ID differs from the catalog spec. "
            "Choose a matching spec_index."
        )
    if not repo or query.casefold() == repo.casefold():
        repo = query
    return {
        "source": source,
        "repo_id": repo,
        "filename": args.filename or metadata.get(fields[1]),
    }


def _plan_gpu_selector(ids, count) -> dict:
    return {
        key: value
        for key, value in {"gpu_ids": ids, "gpus_per_replica": count}.items()
        if value is not None
    }


def _plan_gather_layer(topology, gpu_count) -> str:
    capacity = {}
    for row in topology["domains"]:
        if row.get("unclassified"):
            continue
        layer = row["layer"]
        capacity[layer] = max(
            capacity.get(layer, 0), row.get("free_gpus", row.get("gpus", 0))
        )
    # The topology API orders the chain from the broadest rung to the node.
    layers = [
        layer["id"]
        for layer in reversed(topology["layers"])
        if layer["id"] != NODE_LAYER
    ]
    return next(
        (
            layer
            for layer in [NODE_LAYER, *layers]
            if capacity.get(layer, 0) >= gpu_count
        ),
        NODE_LAYER,
    )


def _has_pd_engine_parameters(roles) -> bool:
    return any(
        role.name in ("prefill", "decode") and role.backend_parameters is not None
        for role in roles or []
    )


def _free_vram(gpu: dict) -> Optional[int]:
    memory = gpu.get("memory") or {}
    if not memory.get("total") or memory.get("used") is None:
        return None
    return max(0, memory["total"] - max(memory["used"], memory.get("allocated") or 0))


def _memory_gib(memory: dict, prefix: str) -> dict:
    data = {
        f"{prefix}{field}_gib": round(memory[field] / _GIB, 1)
        for field in ("total", "used", "allocated")
        if isinstance(memory.get(field), (int, float))
    }
    free = _free_vram({"memory": memory})
    if free is not None:
        data[f"{prefix}free_gib"] = round(free / _GIB, 1)
    return data


def _gpu_summary(row: dict) -> dict:
    gpu = _project(
        row,
        "index name worker_id worker_name cluster_id vendor type "
        "compute_capability arch_family runtime_version",
    )
    if row.get("labels"):
        gpu["labels"] = redact_config(row["labels"])
    if (row.get("maintenance") or {}).get("enabled"):
        gpu["in_maintenance"] = True
    worker, device, index = (row.get(key) for key in ("worker_name", "type", "index"))
    gpu["gpu_id"] = (
        make_gpu_id(worker, device, index)
        if worker and device and index is not None
        else row.get("id")
    )
    return {**gpu, **_memory_gib(row.get("memory") or {}, "")}


@dataclass(frozen=True)
class _GPUHeadroom:
    gpu_id: str
    total_bytes: int
    free_bytes: int

    @property
    def free_ratio(self) -> float:
        return self.free_bytes / self.total_bytes

    def utilization(self, slots: int = 1, max_steps: int = 17) -> str:
        # Work in 5% steps to reserve a 5% margin without floating-point rounding.
        steps = (20 * self.free_bytes - self.total_bytes) // (slots * self.total_bytes)
        return f"{max(2, min(max_steps, steps)) / 20:.2f}".rstrip("0").rstrip(".")


def _failed_gpu_placement(evaluation: dict) -> bool:
    if evaluation.get("compatible") is True or evaluation.get("preflight_errors"):
        return False
    # The generic no-worker verdict accompanies topology, path and port
    # failures too. Prefer the concrete selector diagnostics when present.
    messages = evaluation.get("scheduling_messages")
    if messages:
        placement = evaluation.get("placement_preview")
        if (
            placement
            and 0 < placement["placeable_replicas"] < placement["requested_replicas"]
        ):
            # A separate topology error cannot be corrected by lowering utilization.
            return len(messages) == 1
        evidence = " ".join(messages).casefold()
        return "model file path" not in evidence and (
            "resource overcommit" in evidence or "allocatable vram" in evidence
        )
    return any(
        "unable to find a schedulable worker" in message.casefold()
        for message in evaluation.get("compatibility_messages") or []
    )


def _gpu_selector_ids(selector: Optional[GPUSelector]) -> set[str]:
    return set(selector.gpu_ids or []) if selector else set()


def _requests_fp8(model, catalog) -> bool:
    def fp8(value):
        return bool(re.search(r"(?<![a-z0-9])fp8(?![a-z0-9])", value or "", re.I))

    if fp8(catalog.get("quantization")) or fp8(model.readable_source):
        return True
    return any(
        fp8(find_last_parameter(spec.backend_parameters, names))
        for spec in [model, *(model.roles or [])]
        for names in (["quantization", "q"], ["dtype"], ["kv-cache-dtype"])
    )


def _memory_fraction_flag(model, roles, families):
    engines = {get_backend_family(model, families, role) for role in roles or [None]}
    if len(engines) != 1:
        return None
    return _MEMORY_FRACTION_FLAGS.get(engines.pop().casefold())


def _vram_limit(
    payload, roles, gpus, placement=None, *, families=None
) -> tuple[Optional[_GPUHeadroom], int]:
    if roles:
        return _pd_vram_limit(payload, roles, gpus, families or {})
    width = model_gpus_per_replica(
        payload, backend_family=get_backend_family(payload, families or {})
    )
    if not width and placement:
        width = max(
            (
                sum(len(worker["gpu_indexes"]) for worker in instance["workers"])
                for instance in placement["instances"]
            ),
            default=0,
        )
    width = width or 1
    replicas = payload.replicas or 1
    # Estimate balanced sharing across full-width groups. The evaluator
    # checks the actual placement, including topology, before any proposal.
    groups = min(replicas, len(gpus) // width)
    if not groups:
        return None, 1
    return gpus[groups * width - 1], math.ceil(replicas / groups)


def _pd_vram_limit(
    payload, roles, gpus, families
) -> tuple[Optional[_GPUHeadroom], int]:
    engines = [role_effective_model(payload, role.name) for role in roles]
    required = [
        engine.replicas
        * (
            model_gpus_per_replica(
                engine, backend_family=get_backend_family(engine, families)
            )
            or 1
        )
        for engine in engines
    ]
    # A shared physical GPU hint cannot replace distinct role-specific pools.
    if any(role.gpu_selector and role.gpu_selector.label_selector for role in roles):
        return None, 1
    selected = [_gpu_selector_ids(engine.gpu_selector) for engine in engines]
    eligible = [
        [gpu for gpu in gpus if not ids or gpu.gpu_id in ids] for ids in selected
    ]
    eligible_gpus = {gpu for pool in eligible for gpu in pool}
    candidates = [gpu for gpu in gpus if gpu in eligible_gpus]
    slots = sum(required)
    if len(candidates) < slots:
        if any(role.replicas != count for role, count in zip(roles, required)):
            return None, 1
        shared = set.intersection(*(set(pool) for pool in eligible))
        gpu = max(shared, key=lambda gpu: (gpu.free_bytes, gpu.gpu_id), default=None)
        return gpu, slots
    if any(len(pool) < count for pool, count in zip(eligible, required)):
        return None, 1
    # Each role must have enough eligible GPUs, including when its selection
    # is tighter than the deployment-wide selection.
    role_limits = [pool[count - 1] for pool, count in zip(eligible, required)]
    limit = min(
        [candidates[slots - 1], *role_limits],
        key=lambda gpu: gpu.free_ratio,
    )
    return limit, 1


@dataclass
class DeploymentPlanner:
    """Evaluate new and existing deployments in the caller's authorized session."""

    tools: "AssistantTools"
    api: httpx.AsyncClient

    async def _plan_catalog(self, args, cluster_id, entries):
        if args.spec_index is not None and args.model_set_id is None:
            raise ValueError(
                "Specify model_set_id with spec_index from get_catalog_specs."
            )
        candidates = []
        query = args.model_query.casefold()
        for entry in entries:
            rows = await self.tools._catalog_rows(self.api, entry["id"], cluster_id)
            if args.spec_index is not None:
                spec = self._select_catalog_spec(args, rows["items"])
                return [(entry["id"], args.spec_index, spec)]
            for index, spec in enumerate(rows["items"]):
                if args.source != "auto" and spec.get("source") != args.source:
                    continue
                if (
                    args.backend
                    and (spec.get("backend") or args.backend).casefold()
                    != args.backend.casefold()
                ):
                    continue
                if _matches_catalog_model(query, entry, spec, args.model_set_id):
                    candidates.append((entry["id"], index, spec))
        if args.model_set_id is not None and not candidates:
            raise ValueError(
                "No matching catalog specs for this cluster and settings. "
                "Check get_catalog_specs."
            )
        return candidates[:3]

    async def _plan_pd_config(
        self, args, cluster_id, backend
    ) -> tuple[dict, list[str]]:
        resolved = await self.tools._resolve_pd(
            self.api, cluster_id, backend, args.vendor
        )
        mode = args.pd_mode or resolved.get("mode")
        options = {option["name"]: option for option in resolved["options"]}
        if not mode or resolved.get("unresolved_code") == "vendor_not_in_cluster":
            raise ValueError(
                resolved.get("unresolved_reason")
                or "Choose a compatible PD mode and vendor."
            )
        if mode not in options or not options[mode]["eligible"]:
            raise ValueError(
                (options.get(mode) or {}).get("ineligible_reason")
                or "Choose a compatible PD mode from resolve_pd_modes."
            )
        vendor = resolved.get("vendor") or args.vendor
        topology = await self.tools._cluster_topology(self.api, cluster_id)
        roles = {}
        gpu_count = 0
        for name in ("prefill", "decode"):
            replicas = getattr(args, f"{name}_replicas") or 1
            ids = getattr(args, f"{name}_gpu_ids") or None
            role = {"replicas": replicas}
            if args.gpu_ids and ids and not set(ids).issubset(args.gpu_ids):
                raise ValueError(
                    f"{name}_gpu_ids must be within the selected GPU pool."
                )
            role_ids = ids or args.gpu_ids or None
            if selector := _plan_gpu_selector(role_ids, args.gpus_per_replica):
                role["gpu_selector"] = selector
            roles[name] = role
            gpu_count += max(len(ids or []), replicas * (args.gpus_per_replica or 1))
        if mode != PDModeEnum.CUSTOM or args.router_replicas is not None:
            roles["router"] = {"replicas": args.router_replicas or 1}
        layer = args.gather_layer or _plan_gather_layer(topology, gpu_count)
        if layer == "node":
            layer = NODE_LAYER
        active = {NODE_LAYER, *(item["id"] for item in topology["layers"])}
        if layer not in active:
            raise ValueError(
                f"Choose an active gather_layer: {', '.join(sorted(active))}."
            )
        disaggregation = {
            key: value
            for key, value in {
                "mode": mode,
                "vendor": vendor,
                "readiness": args.readiness,
                "kv_load_failure_policy": args.kv_load_failure_policy,
            }.items()
            if value is not None
        }
        fixes = ["PD uses top-level replicas=1 and role counts."]
        if not args.pd_mode:
            fixes.append(f"Selected PD mode {mode} for {vendor or backend}.")
        if not args.gather_layer:
            fixes.append(f"Selected PreferGather layer {layer}.")
        if "router" in roles and args.router_replicas is None:
            fixes.append("Added one router using the managed recipe.")
        return {
            "disaggregation": disaggregation,
            "gather": {"strategy": "PreferGather", "layer": layer},
            "roles": roles,
        }, fixes

    async def _build_plan(self, args, cluster, catalog, files, pd):
        source = _plan_source(args, catalog, files)
        backend = (
            canonical_builtin_backend_name(args.backend or catalog.get("backend"))
            or BackendEnum.VLLM
        )
        config = {"parameters": args.parameters}
        if args.worker_selector is not None:
            config["worker_selector"] = args.worker_selector
        if not pd and (
            selector := _plan_gpu_selector(args.gpu_ids, args.gpus_per_replica)
        ):
            config["gpu_selector"] = selector
        if args.distributed_inference_across_workers is not None:
            config["distributed_inference_across_workers"] = (
                args.distributed_inference_across_workers
            )
        elif len(args.gpu_ids or []) == 1 and not pd:
            config["distributed_inference_across_workers"] = False
        fixes = []
        # Plan edits preserve backend overrides from the selected catalog spec.
        role_backends = [
            role.get("backend")
            for role in catalog.get("roles") or []
            if role["name"] in {"prefill", "decode"}
        ]
        families = await self.tools._backend_families(
            self.api, cluster["id"], [backend, *role_backends]
        )
        if pd:
            pd_config, fixes = await self._plan_pd_config(
                args, cluster["id"], families.get(backend, backend)
            )
            config.update(pd_config)
        flat = Deployment(
            cluster_id=cluster["id"],
            name=args.name,
            backend=backend,
            replicas=1 if pd else args.replicas,
            **source,
            config=DeploymentEdits.model_validate(config),
        )
        if "backend_version" in args.model_fields_set:
            flat.backend_version = args.backend_version
        payload = self._deployment_payload(flat, catalog)
        if args.name is None:
            previous = payload.name
            payload.name = await self._unused_deployment_name(payload, cluster)
            if payload.name != previous:
                fixes.append(
                    f"Selected unused name {payload.name} because {previous} is taken."
                )
        payload, evaluation = await self._evaluate_payload(flat, catalog, payload)
        errors, warnings = await self._deployment_preflight(
            payload, cluster, catalog, True
        )
        evaluation.update(preflight_errors=errors, preflight_warnings=warnings)
        if _failed_gpu_placement(evaluation):
            return await self._retry_plan_with_vram(
                args, flat, cluster, catalog, payload, evaluation, fixes, families
            )
        return payload, evaluation, fixes

    async def _deployment_gpu_headroom(self, payload, vendor):
        filters = {"cluster_id": payload.cluster_id, "maintenance": "false"}
        if payload.gpu_selector and payload.gpu_selector.label_selector:
            filters["label"] = [
                f"{key}={value}"
                for key, value in payload.gpu_selector.label_selector.items()
            ]
        inventory = await self.tools._pages(
            self.api, "/gpu-devices", 200, filters, all_pages=True
        )
        selected = _gpu_selector_ids(payload.gpu_selector)
        workers = await self.tools._pages(
            self.api,
            "/workers",
            100,
            {"cluster_id": payload.cluster_id},
            all_pages=True,
        )
        allowed_workers = {
            w["id"]
            for w in workers["items"]
            if w.get("state") == "ready"
            and label_matching(payload.worker_selector or {}, w.get("labels") or {})
        }
        gpus = []
        for row in inventory["items"]:
            if row.get("worker_id") not in allowed_workers:
                continue
            if vendor and (row.get("vendor") or "").casefold() != vendor.casefold():
                continue
            total = (row.get("memory") or {}).get("total") or 0
            free = _free_vram(row)
            if total <= 0 or not free:
                continue
            gpu_id = _gpu_summary(row)["gpu_id"]
            if gpu_id and (not selected or gpu_id in selected):
                gpus.append(_GPUHeadroom(gpu_id, total, free))
        return sorted(gpus, key=lambda gpu: (-gpu.free_ratio, gpu.gpu_id))

    @staticmethod
    def _vram_retry_payload(
        payload, roles, gpus, flag, placement=None, *, families=None
    ):
        limit, slots = _vram_limit(payload, roles, gpus, placement, families=families)
        shared = slots > 1
        if (
            limit is None
            or limit.free_ratio < (2 * slots + 1) / 20
            or (not shared and limit.free_ratio >= 0.9)
        ):
            return None

        utilization = limit.utilization(slots, max_steps=9 if shared else 17)
        setting = f"{flag}={utilization}"
        edits = {flag: [utilization]}
        if roles:
            adapted = {}
            for role in roles:
                parameters = role.backend_parameters
                if parameters is None:
                    parameters = payload.backend_parameters
                updates = {
                    "backend_parameters": _patch_parameters(parameters or [], edits)
                }
                if shared and not (role.gpu_selector or payload.gpu_selector):
                    updates["gpu_selector"] = GPUSelector(
                        gpu_ids=[limit.gpu_id], gpus_per_replica=1
                    )
                adapted[role.name] = role.model_copy(update=updates)
            retry = payload.model_copy(
                update={
                    "roles": [adapted.get(role.name, role) for role in payload.roles]
                }
            )
        else:
            retry = payload.model_copy(
                update={
                    "backend_parameters": _patch_parameters(
                        payload.backend_parameters or [], edits
                    )
                }
            )
        return retry, setting, limit, shared

    async def _retry_plan_with_vram(
        self, args, flat, cluster, catalog, payload, evaluation, fixes, families
    ):
        roles = [
            role for role in payload.roles or [] if role.name in {"prefill", "decode"}
        ]
        flag = _memory_fraction_flag(payload, roles, families)
        if not flag or flag in args.parameters:
            return payload, evaluation, fixes
        vendor = args.vendor or (
            payload.disaggregation and payload.disaggregation.vendor
        )
        try:
            gpus = await self._deployment_gpu_headroom(payload, vendor)
        except httpx.HTTPError:
            gpus = []
            availability = "Could not read eligible GPU headroom."
        else:
            role_ids = [_gpu_selector_ids(role.gpu_selector) for role in roles]
            if role_ids and all(role_ids):
                selected = set.union(*role_ids)
                gpus = [gpu for gpu in gpus if gpu.gpu_id in selected]
            availability = "No eligible GPU reported positive free VRAM."
            if best := max(gpus, key=lambda gpu: gpu.free_bytes, default=None):
                availability = (
                    f"The eligible GPU with the most free VRAM reports "
                    f"{best.free_bytes / _GIB:.1f} GiB ({best.free_ratio:.0%}) free."
                )

        if adaptation := self._vram_retry_payload(
            payload,
            roles,
            gpus,
            flag,
            evaluation.get("placement_preview"),
            families=families,
        ):
            retry, setting, limit, shared = adaptation
            target = " per PD role" if roles else ""
            retry, checked = await self._evaluate_payload(flat, catalog, retry)
            errors, warnings = await self._deployment_preflight(
                retry, cluster, catalog, True
            )
            if checked.get("compatible") is True and not errors:
                if shared and roles:
                    target += f" to allow co-location on GPU {limit.gpu_id}"
                    warnings.append(
                        f"Prefill and decode can share GPU {limit.gpu_id} with lowered VRAM "
                        "utilization for functional testing or shared-GPU measurements. "
                        "Measure isolated production throughput on separate GPUs."
                    )
                fixes.append(
                    f"Set {setting}{target} to fit GPU headroom "
                    f"({limit.free_ratio:.0%} free VRAM reported alongside existing workloads)."
                )
                checked.update(preflight_errors=errors, preflight_warnings=warnings)
                return retry, checked, fixes
            availability += (
                f" The retry with {setting}{target} also failed deployment checks."
            )
        elif gpus and all(gpu.free_ratio >= 0.9 for gpu in gpus):
            return payload, evaluation, fixes
        evaluation["next_action"] = (
            f"{availability} Re-plan with an appropriate {flag}, free VRAM by "
            "stopping an existing deployment, or choose a smaller or quantized model."
        )
        return payload, evaluation, fixes

    async def plan_deployment(
        self,
        args: "_DeploymentPlan",
        *,
        stateless: bool = False,
    ) -> dict:
        clusters = await self.tools._deployable_clusters(self.api)
        if args.cluster_id is None and len(clusters) > 1:
            return self.tools._needs_choice(
                "select a cluster, then retry plan_deployment with its cluster_id.",
                stateless=stateless,
                clusters=[_project(cluster, "id name") for cluster in clusters],
            )
        cluster_id = (
            args.cluster_id
            if args.cluster_id is not None
            else (clusters[0]["id"] if clusters else None)
        )
        if not any(cluster["id"] == cluster_id for cluster in clusters):
            return {
                "status": "incompatible",
                "plans": [],
                "error": "No matching deployable cluster in this organization.",
                "next_action": "Use inspect_cluster_context to find a deployable cluster.",
            }
        cluster = {
            **await self.tools._read(self.api, f"/clusters/{cluster_id}"),
            "id": cluster_id,
        }
        catalog, files = await self.tools._find_model_sources(
            self.api, args.local_path or args.model_query, args.model_set_id
        )
        candidates = await self._plan_catalog(args, cluster_id, catalog["items"])
        pd_fields = any(getattr(args, key) is not None for key in _PD_PLAN_FIELDS)
        pd = args.mode == "pd" or (args.mode == "auto" and pd_fields)
        if pd_fields and not pd:
            raise ValueError("Set mode=pd to use PD-specific fields.")
        return await self._evaluate_plans(
            args,
            cluster,
            candidates,
            files["items"],
            pd,
            stateless=stateless,
        )

    async def _evaluate_plans(
        self, args, cluster, candidates, files, pd, *, stateless=False
    ):
        plans, viable, seen = [], [], set()
        requests_fp8 = False
        for model_set_id, index, catalog in candidates or [(None, None, {})]:
            try:
                payload, evaluation, fixes = await self._build_plan(
                    args, cluster, catalog, files, pd
                )
            except (ValueError, httpx.HTTPStatusError) as exc:
                plans.append(
                    {
                        "compatible": False,
                        "preflight_errors": [
                            _tool_error(
                                exc, self.tools._secrets([catalog, args.model_dump()])
                            )
                        ],
                        "model_set_id": model_set_id,
                        "spec_index": index,
                    }
                )
                continue
            signature = payload.model_dump_json()
            if signature in seen:
                continue
            seen.add(signature)
            requests_fp8 = requests_fp8 or _requests_fp8(payload, catalog)
            summary = self._plan_summary(payload, cluster, evaluation, fixes, catalog)
            summary.update(model_set_id=model_set_id, spec_index=index)
            if stateless:
                summary["payload"] = self.tools._stateless_preview(
                    payload.model_dump(mode="json", exclude_unset=True)
                )
            plans.append(summary)
            if summary["compatible"] and not summary["preflight_errors"]:
                if not stateless:
                    plan_id = f"plan_{len(self.tools._planned_deployments) + 1}"
                    self.tools._planned_deployments[plan_id] = (
                        payload,
                        cluster,
                        evaluation,
                    )
                    summary["plan_id"] = plan_id
                viable.append(summary)
            elif any(
                "already exists" in error for error in evaluation["preflight_errors"]
            ):
                name = await self._unused_deployment_name(payload, cluster)
                summary["next_action"] = f"Ask whether to use the unused name {name!r}."
        return self._plan_result(plans, viable, requests_fp8, stateless=stateless)

    def _plan_summary(self, payload, cluster, evaluation, fixes, catalog):
        errors = list(evaluation["preflight_errors"])
        if evaluation.get("compatible") is not True:
            errors.extend(evaluation.get("compatibility_messages") or [])
            errors.extend(evaluation.get("scheduling_messages") or [])
            if evaluation.get("error"):
                errors.append(evaluation["error"])
            if not errors:
                errors.append("Evaluation did not find a compatible placement.")
        return {
            "name": payload.name,
            "cluster_id": payload.cluster_id,
            "cluster_name": cluster["name"],
            "mode": "pd" if payload.roles else "standalone",
            "pd_mode": payload.disaggregation.mode if payload.disaggregation else None,
            "backend": payload.backend,
            "backend_version": payload.backend_version,
            "source": payload.source,
            "readable_source": payload.readable_source,
            "replicas": payload.replicas,
            "roles_summary": {role.name: role.replicas for role in payload.roles or []},
            "spec_mode": catalog.get("mode") or None,
            "spec_name": catalog.get("name") or None,
            "quantization": catalog.get("quantization"),
            "backend_parameters": redact_parameters(
                payload.backend_parameters or [],
                self.tools._secrets(payload.model_dump()),
            ),
            "compatible": evaluation.get("compatible") is True,
            "resource_claim_gib": evaluation.get("resource_claim_gib"),
            "preflight_errors": errors,
            "preflight_warnings": evaluation["preflight_warnings"],
            "auto_fixes": fixes,
            **_project(evaluation, "next_action placement_preview"),
        }

    def _plan_result(self, plans, viable, requests_fp8, *, stateless: bool = False):
        if not viable:
            next_action = next(
                (plan["next_action"] for plan in plans if "next_action" in plan), None
            )
            if not next_action and requests_fp8:
                next_action = "Ask whether to use a compatible BF16, AWQ or GPTQ spec."
            return {
                "status": "incompatible",
                "plans": plans,
                "next_action": next_action
                or (
                    "Review the preflight errors and call plan_deployment "
                    "with corrected settings."
                ),
            }
        if len(viable) == 1:
            if stateless:
                return {"status": "ready", "plans": plans}
            return {
                "status": "ready",
                "plans": plans,
                "next_action": (
                    f"Call propose_deployment(plan_id='{viable[0]['plan_id']}') "
                    "to prepare the confirmation card."
                ),
            }
        return self.tools._needs_choice(
            "choose among compatible plans without preflight errors unless the "
            "request already identifies one. Distinguish options by their settings. "
            "After the user replies, re-run plan_deployment with cluster_id, "
            "model_set_id, spec_index and the other requested settings.",
            stateless=stateless,
            plans=plans,
        )

    async def deployment(self, tool: str, args: Deployment) -> dict:
        if tool == "propose_deployment" and args.plan_id is not None:
            plan = self.tools._planned_deployments.get(args.plan_id)
            if plan is None:
                return {
                    "error": "Unknown plan_id in this turn.",
                    "next_action": "Call plan_deployment and use a returned plan_id.",
                }
            return self._deployment_confirmation(*plan)
        cluster = await self.tools._read(self.api, f"/clusters/{args.cluster_id}")
        catalog = {}
        if args.model_set_id is not None:
            rows = await self.tools._catalog_rows(
                self.api, args.model_set_id, args.cluster_id
            )
            catalog = self._select_catalog_spec(args, rows["items"])
        payload = self._deployment_payload(args, catalog)
        payload, evaluation = await self._evaluate_payload(args, catalog, payload)
        proposal = tool == "propose_deployment"
        errors, warnings = await self._deployment_preflight(
            payload, cluster, catalog, proposal
        )
        evaluation.update(preflight_errors=errors, preflight_warnings=warnings)
        if any("already exists" in error for error in errors):
            name = await self._unused_deployment_name(payload, cluster)
            evaluation["next_action"] = f"Ask whether to use the unused name {name!r}."
        return (
            self._deployment_confirmation(payload, cluster, evaluation)
            if proposal
            else evaluation
        )

    async def _evaluate_payload(self, args, catalog, payload):
        edits = args.config.parameters if args.config else {}
        evaluation = await self.evaluate_configuration(
            payload,
            discover_parameters=bool(edits and not catalog and not payload.roles),
        )
        defaults = evaluation.pop("default_spec", None)
        if defaults:
            suggested = self._deployment_defaults(payload, defaults, edits)
            if suggested:
                payload = ModelCreate.model_validate(
                    {
                        **payload.model_dump(mode="json", exclude_unset=True),
                        **suggested,
                    }
                )
                evaluation = await self.evaluate_configuration(payload)
                evaluation.pop("default_spec", None)
        return payload, evaluation

    def _deployment_confirmation(self, payload, cluster, evaluation):
        if evaluation["preflight_errors"] or evaluation.get("compatible") is not True:
            return evaluation
        self.tools.actions.append(
            AssistantAction(
                type="deploy_model",
                title=f"Deploy {payload.name}",
                description=(
                    f'{payload.readable_source} on {cluster["name"]}. '
                    "Static placement evaluated."
                ),
                payload=AssistantDeploymentPayload.model_validate(
                    payload.model_dump(exclude_unset=True)
                ),
                **_project(evaluation, "placement_preview"),
            )
        )
        return {
            **evaluation,
            "proposed": payload.name,
            "cluster_id": payload.cluster_id,
            "requires_confirmation": True,
        }

    @staticmethod
    def _select_catalog_spec(args, specs):
        if args.spec_index is not None and args.spec_index < len(specs):
            return specs[args.spec_index]
        if args.spec_index is None and args.spec_name:
            matches = [
                spec
                for spec in specs
                if spec.get("name") and spec["name"] == args.spec_name
            ]
            if len(matches) == 1:
                return matches[0]
        available = [
            {"spec_index": index, **_project(spec, "mode backend quantization")}
            for index, spec in enumerate(specs)
        ]
        raise ValueError(
            f"Choose an available spec_index for this target cluster: {available}"
        )

    @staticmethod
    def _deployment_defaults(payload, defaults, edits):
        suggested = {
            key: defaults[key]
            for key in ("env", "meta", "categories", "gpu_type_selector")
            if key not in payload.model_fields_set and defaults.get(key) is not None
        }
        if defaults.get("backend_parameters") is None:
            return suggested
        if payload.roles:
            if (
                not _has_pd_engine_parameters(payload.roles)
                and "backend_parameters" not in payload.model_fields_set
            ):
                suggested["backend_parameters"] = defaults["backend_parameters"]
        else:
            merged = merge_deployment_parameters(
                defaults["backend_parameters"], payload.backend_parameters, edits
            )
            if merged != payload.backend_parameters:
                suggested["backend_parameters"] = merged
        return suggested

    async def _deployment_preflight(self, model, cluster, catalog, proposal):
        errors = []
        warnings = []
        if model.cluster_id not in await self.tools._deployable_cluster_ids(self.api):
            errors.append(
                "The selected cluster is read-only or unavailable for deployment in "
                "this organization. Choose a deployable cluster."
            )
        else:
            try:
                await self._validate_deployment(model, proposal)
            except AlreadyExistsException as exc:
                # Offer all matching names when either create-time name check fails.
                conflicts = await self._name_conflicts(model, cluster)
                errors.extend(conflicts or [exc.message])
            except HTTPException as exc:
                errors.append(
                    redact_text(exc.message, self.tools._secrets(model.model_dump()))[
                        :400
                    ]
                )
        if model.disaggregation and not any(
            role.name == "router" for role in model.roles or []
        ):
            if model.disaggregation.mode == PDModeEnum.CUSTOM:
                warnings.append(
                    "Custom PD has no router role. GPUStack will not register a "
                    "serving endpoint."
                )
            else:
                target = errors if proposal else warnings
                target.append(
                    "Managed PD without a router role does not register a serving endpoint. "
                    "Declare config.roles.router with replicas: 1. Omit backend to use the "
                    "mode router, or specify a registered independent router backend "
                    "and its desired settings."
                )
        warnings.extend(await self._hardware_warnings(model, catalog))
        return errors, warnings

    async def _name_conflicts(self, model, cluster):
        matches = await self._deployment_names(model, cluster)
        return [
            f"{label} {model.name!r} already exists. Choose an unused name."
            for label, names in matches.items()
            if model.name in names
        ]

    async def _deployment_names(self, model, cluster):
        owner_id = self.tools.ctx.current_principal_id or cluster.get(
            "owner_principal_id"
        )
        endpoints = [("/models", "Model")]
        if model.enable_model_route:
            endpoints.append(("/model-routes", "Model route"))
        matches = {}
        for path, label in endpoints:
            data = await self.tools._pages(
                self.api, path, 50, {"search": model.name}, all_pages=True
            )
            matches[label] = {
                row["name"]
                for row in data["items"]
                if row.get("owner_principal_id", owner_id) == owner_id
            }
        return matches

    async def _unused_deployment_name(self, model, cluster):
        matches = await self._deployment_names(model, cluster)
        occupied = set().union(*matches.values())
        base = model.name
        if base not in occupied:
            return base
        if model.roles and f"{base}-pd" not in occupied:
            return f"{base}-pd"
        index = 2
        while f"{base}-{index}" in occupied:
            index += 1
        return f"{base}-{index}"

    async def _validate_deployment(self, model: ModelCreate, proposal: bool) -> None:
        # Create validation normalizes LoRA names, schedules and cache fields.
        # Preserve the user-facing payload and defer signed PD binding to confirmation.
        draft = model.model_copy(deep=True)
        async with async_session() as session:
            owner, cluster = await model_routes._resolve_target_org(
                self.tools.ctx, session, draft.cluster_id
            )
            if proposal:
                await model_routes._check_model_create(
                    session, self.tools.ctx, draft, owner, cluster, for_evaluation=True
                )
            else:
                # Evaluation can describe a deployment with an existing name.
                await model_routes.validate_shared_kv_cache(
                    session, draft, owner, draft.cluster_id
                )

    async def _hardware_warnings(self, model, catalog):
        if not _requests_fp8(model, catalog):
            return []
        try:
            gpus = await self.tools._pages(
                self.api,
                "/gpu-devices",
                200,
                {"cluster_id": model.cluster_id},
                all_pages=True,
            )
        except httpx.HTTPStatusError:
            return ["Could not read GPU inventory to check FP8 compatibility."]
        gpus = gpus["items"]
        warnings = []
        if gpus and all(
            (gpu.get("vendor") or "").casefold() == "nvidia"
            and match_compute_capability("<8.9", gpu.get("compute_capability"))
            for gpu in gpus
        ):
            warnings.append(
                "The configuration requests FP8, but all GPUs report NVIDIA compute "
                "capability below SM 8.9. Verify engine and kernel support or consider a "
                "compatible BF16, AWQ or GPTQ checkpoint."
            )
        return warnings

    async def evaluate_configuration(
        self,
        model: ModelWriteBase,
        replacement_model_id: Optional[int] = None,
        *,
        discover_parameters: bool = False,
    ) -> dict:
        spec = model.model_dump(
            mode="json",
            exclude={"cluster_id", "enable_model_route", "owner_principal_id"},
            exclude_unset=True,
        )
        specs = [spec]
        if discover_parameters:
            # The evaluator fills catalog flags only when the request omits its flag list.
            specs.append(
                {
                    key: value
                    for key, value in spec.items()
                    if key != "backend_parameters"
                }
            )
        try:
            data = await self.tools._read(
                self.api,
                "/model-evaluations",
                evaluation={
                    "cluster_id": model.cluster_id,
                    **(
                        {"replacement_model_id": replacement_model_id}
                        if replacement_model_id is not None
                        else {}
                    ),
                    "include_placement": True,
                    "model_specs": specs,
                },
            )
            row = data["results"][0]
        except httpx.HTTPStatusError as exc:
            return {"compatible": None, **_tool_error(exc, self.tools._secrets(spec))}
        except (httpx.HTTPError, ValueError, IndexError, KeyError, TypeError):
            return {
                "compatible": None,
                "error": "Deployment evaluation could not verify this configuration. "
                "Check model metadata access, backend version and configuration.",
            }
        return self._evaluation_result(
            row, spec, data["results"][1:2] if discover_parameters else []
        )

    def _evaluation_result(self, row, spec, baseline):
        result = _project(
            row,
            "compatible compatibility_messages scheduling_messages resource_claim "
            "placement_preview role_resource_claims role_resource_claims_by_cluster_id "
            "role_resource_demands_by_cluster_id",
        )
        defaults = row.get("default_spec")
        if baseline and (baseline_spec := baseline[0].get("default_spec")):
            defaults = {
                **(defaults or {}),
                "backend_parameters": baseline_spec.get("backend_parameters"),
            }

        secrets = self.tools._secrets([spec, defaults])
        result = redact_config(result, secrets)
        for field in ("compatibility_messages", "scheduling_messages"):
            if field in result:
                result[field] = [message[:400] for message in result[field]]
        if row.get("error") or not isinstance(row.get("compatible"), bool):
            result["compatible"] = None
            result["error"] = redact_text(
                row.get("error_message")
                or "Deployment evaluation could not verify this configuration.",
                secrets,
            )[:400]
        if claim := result.get("resource_claim"):
            result["resource_claim_gib"] = {
                field: round(claim[field] / _GIB, 2)
                for field in ("ram", "vram")
                if field in claim
            }
        if result.get("compatible") is not True:
            reasons = (result.get("compatibility_messages") or []) + (
                result.get("scheduling_messages") or []
            )
            self.tools.sources["/model-evaluations"].summary = (
                result.get("error")
                or "; ".join(reasons)[:1000]
                or "No compatible placement was found."
            )
        if defaults:
            result["default_spec"] = defaults
        return result

    @staticmethod
    def _deployment_payload(args: Deployment, catalog: dict) -> ModelCreate:
        source, source_fields, source_name = DeploymentPlanner._deployment_source(
            args, catalog
        )
        base_name = source_name.rstrip("/").rsplit("/", 1)[-1].lower()
        base_name = re.sub(r"[^a-z0-9_.-]+", "-", base_name).strip("._-")
        if not base_name or not base_name[0].isalpha():
            base_name = f"model-{base_name}" if base_name else "model"
        values = {
            **{
                key: value
                for key, value in catalog.items()
                if key in ModelCreate.model_fields
                and key
                not in {
                    "owner_principal_id",
                    "source",
                    "huggingface_repo_id",
                    "huggingface_filename",
                    "model_scope_model_id",
                    "model_scope_file_path",
                    "local_path",
                }
                and value is not None
            },
            **source_fields,
            "source": source,
            "name": args.name if args.name is not None else base_name,
            "cluster_id": args.cluster_id,
            "backend": canonical_builtin_backend_name(catalog.get("backend"))
            or BackendEnum.VLLM,
            "enable_model_route": True,
        }
        if args.replicas is not None:
            values["replicas"] = args.replicas
        if args.backend and not (args.config and args.config.backend):
            patch = {"backend": canonical_builtin_backend_name(args.backend)}
            clear_switched_backend_fields(values, patch)
            values.update(patch)
        if args.config:
            patch = compose_model_edits(values, args.config)
            clear_switched_backend_fields(values, patch)
            values.update(patch)
        if "backend_version" in args.model_fields_set and not (
            args.config and "backend_version" in args.config.model_fields_set
        ):
            values["backend_version"] = args.backend_version
        if values.get("roles") and (values.get("replicas") or 1) > 1:
            raise ValueError(
                "PD requires top-level replicas=1. Set replica counts in "
                "roles.prefill.replicas and roles.decode.replicas."
            )
        payload = ModelCreate.model_validate(values)
        if (
            payload.roles
            and payload.gpu_selector is not None
            and (
                payload.gpu_selector.gpu_ids
                or payload.gpu_selector.label_selector
                or payload.gpu_selector.gpus_per_replica is not None
            )
        ):
            raise ValueError(
                "PD deployments do not support top-level gpu_selector. "
                "Configure gpu_selector on each engine role "
                "(roles[].gpu_selector) instead."
            )
        if payload.backend_parameters is None and _has_pd_engine_parameters(
            payload.roles
        ):
            # Keep the evaluator from filling an inherited catalog parameter list
            # on only the engine role that leaves its own list unset.
            payload.backend_parameters = []
        return payload

    @staticmethod
    def _deployment_source(args, catalog):
        source = catalog.get("source") or args.source
        if "source" in args.model_fields_set and source != args.source:
            raise ValueError(
                "The requested source differs from the catalog spec. Choose a matching spec."
            )
        if source == SourceEnum.LOCAL_PATH:
            path = args.local_path or catalog.get("local_path")
            if not path:
                raise ValueError("Set local_path when source is local_path.")
            return source, {"local_path": path}, path
        repo_field, filename_field = (
            ("huggingface_repo_id", "huggingface_filename")
            if source == SourceEnum.HUGGING_FACE
            else ("model_scope_model_id", "model_scope_file_path")
        )
        catalog_repo = catalog.get(repo_field)
        if (
            args.repo_id
            and catalog_repo
            and args.repo_id.casefold() != catalog_repo.casefold()
        ):
            raise ValueError(
                "The requested repo_id differs from the catalog spec. Choose a matching spec."
            )
        repo = args.repo_id or catalog_repo
        if not repo or not re.fullmatch(
            r"[A-Za-z0-9_][A-Za-z0-9_.-]*(?:/[A-Za-z0-9_][A-Za-z0-9_.-]*)?", repo
        ):
            raise ValueError("Set a valid repo_id for the selected source.")
        fields = {repo_field: repo}
        if filename := args.filename or catalog.get(filename_field):
            fields[filename_field] = filename
        return source, fields, repo

    async def update_evaluation_hint(self, model: ModelUpdate, evaluation: dict) -> str:
        hint = (
            "Address the evaluation findings before retrying. "
            "Call ask_user_questions if the user needs to choose between repairs "
            "such as lowering --max-model-len or adjusting the GPU memory fraction."
        )
        if not _failed_gpu_placement(evaluation):
            return hint
        roles = [
            role for role in model.roles or [] if role.name in {"prefill", "decode"}
        ]
        vendor = model.disaggregation and model.disaggregation.vendor
        try:
            gpus = await self._deployment_gpu_headroom(model, vendor)
            families = await self.tools._backend_families(
                self.api,
                model.cluster_id,
                [model.backend, *(role.backend for role in roles)],
            )
        except httpx.HTTPError:
            return "Could not read eligible GPU headroom. " + hint
        limit, slots = _vram_limit(
            model, roles, gpus, evaluation.get("placement_preview"), families=families
        )
        if limit is None:
            return "No eligible GPU placement reported sufficient headroom. " + hint
        headroom = (
            f"The limiting eligible GPU reports {limit.free_ratio:.0%} free VRAM."
        )
        flag = _memory_fraction_flag(model, roles, families)
        if flag and limit.free_ratio >= (2 * slots + 1) / 20:
            fraction = limit.utilization(slots, max_steps=9 if slots > 1 else 17)
            headroom += (
                f" Use {flag}={fraction} as a headroom-based upper estimate "
                "and re-evaluate placement."
            )
        return f"{headroom} {hint}"

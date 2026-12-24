"""Register, authorize and dispatch tools shared by chat and MCP.

Keep planning in assistant_deployment, assistant_config and assistant_optimization.
"""

import asyncio
import logging
import re
from collections import Counter, defaultdict
from functools import partial
from typing import List, Literal, Optional, Union
from urllib.parse import urlsplit

import httpx
from fastapi import Request
from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from gpustack.api.auth import (
    OIDC_ID_TOKEN_COOKIE_NAME,
    OIDC_STATE_COOKIE_NAME,
    SESSION_COOKIE_NAME,
    SSO_LOGIN_COOKIE_NAME,
)
from gpustack.api.tenant import TenantContext
from gpustack.observability.request_traces import HttpStatusFilter, ObservationSource
from gpustack.schemas.assistant import (
    AssistantAction,
    AssistantBenchmarkAction,
    AssistantChatRequest,
    AssistantContext,
    AssistantMention,
    AssistantMentionCatalog,
    AssistantMentionDeployment,
    AssistantMentionWorker,
    AssistantMentions,
    AssistantModelAction,
    AssistantDeployment,
    AssistantQuestion,
    AssistantSource,
)
from gpustack.schemas.cache_services import CacheServiceStateEnum
from gpustack.schemas.inference_backend import is_built_in_backend
from gpustack.schemas.model_provider import BaseProviderConfig, OpenAIConfig
from gpustack.schemas.models import (
    BackendEnum,
    ModelCreate,
    ModelStateEnum,
    ModelUpdate,
    PDModeEnum,
    canonical_builtin_backend_name,
)
from gpustack.schemas.pd_modes import PDRouter, PDRouterProtocolEnum
from gpustack.schemas.principals import OrgRole, PrincipalType
from gpustack.server import (
    assistant_config,
    assistant_diagnosis,
    assistant_docs,
    assistant_optimization,
    assistant_router,
    assistant_source,
    assistant_system_diagnosis,
    assistant_tracing,
)
from gpustack.server.assistant_config import (
    PARAMETER_DESCRIPTION,
    DeploymentEdits,
    ParameterEdits,
)
from gpustack.server.assistant_deployment import (
    Deployment,
    DeploymentPlanner,
    _GIB,
    _free_vram,
    _gpu_summary,
    _memory_gib,
)
from gpustack.server.assistant_stream import (
    StreamingASGITransport,
    _project,
    _tool_error,
)
from gpustack.topology.tree import NODE_LAYER
from gpustack.utils.redaction import (
    collect_secrets,
    redact_config,
    redact_parameters,
    redact_text,
)

logger = logging.getLogger(__name__)

_CATALOG_CATEGORIES = {
    "llm",
    "embedding",
    "reranker",
    "image",
    "speech_to_text",
    "text_to_speech",
    "video",
}
_CATALOG_PAGE_SIZE = 12
_CATALOG_BROWSE_NEXT_ACTION = (
    "Only a partial page of the catalog is shown. Do not conclude that a model "
    "type is absent. Call search_catalog with a task or model keyword (for example "
    "'ocr', 'vision', or 'coder'), or request the next page."
)
_CATALOG_NEXT_ACTION = (
    "If the user has not chosen a specific model, call ask_user_questions with the "
    "top 3-4 options that fit the cluster's GPUs (allow_other=true)."
)


class _Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _DeploymentStatus(_Arguments):
    model_id: Optional[int] = Field(default=None, gt=0)
    search: Optional[str] = Field(
        default=None, max_length=120, description="Optional model name search filter."
    )


class _CatalogSearch(_Arguments):
    search: Optional[str] = Field(default=None, max_length=80)
    categories: Optional[str] = Field(default=None, max_length=40)
    page: int = Field(default=1, ge=1, le=20)

    @field_validator("categories", mode="before")
    @classmethod
    def normalize_categories(cls, value):
        return (value.strip().lower() or None) if isinstance(value, str) else value

    @field_validator("search", mode="before")
    @classmethod
    def normalize_search(cls, value):
        return (value.strip() or None) if isinstance(value, str) else value


class _ClusterFilter(_Arguments):
    cluster_id: Optional[int] = Field(default=None, gt=0)


class _Resources(_ClusterFilter):
    deployable_only: bool = False


class _CatalogSpecs(_ClusterFilter):
    model_set_id: int = Field(gt=0)


class _ClusterTarget(_Arguments):
    cluster_id: int = Field(gt=0)


class _PDResolution(_ClusterTarget):
    backend: Optional[str] = None
    vendor: Optional[str] = None


class _BackendLookup(_ClusterFilter):
    backend_name: Optional[str] = None


class _ModelFiles(_Arguments):
    search: Optional[str] = None
    worker_id: Optional[int] = Field(default=None, gt=0)


class _DeploymentGuide(_Arguments):
    topic: assistant_docs.DeploymentGuideTopic


class _DocsSearch(_Arguments):
    query: str = Field(min_length=1, max_length=512)
    category: Optional[str] = Field(default=None, max_length=80)
    lang: Optional[Literal["en", "zh"]] = None
    limit: int = 5


class _DocRead(_Arguments):
    location: str = Field(max_length=512)
    lang: Optional[Literal["en", "zh"]] = None


class _ClusterContext(_ClusterFilter):
    model_query: Optional[str] = Field(default=None, min_length=1, max_length=512)
    include_pd: bool = False


class _DeploymentPlan(_ClusterFilter):
    model_query: str = Field(
        min_length=1,
        max_length=512,
        description="Model name, exact repo ID or local path.",
    )
    mode: Literal["auto", "standalone", "pd"] = "standalone"
    name: Optional[str] = None
    source: Literal["auto", "huggingface", "model_scope", "local_path"] = "auto"
    filename: Optional[str] = None
    local_path: Optional[str] = None
    backend: Optional[str] = None
    backend_version: Optional[str] = None
    replicas: Optional[int] = Field(default=None, ge=1, le=100)
    prefill_replicas: Optional[int] = Field(default=None, ge=1, le=100)
    decode_replicas: Optional[int] = Field(default=None, ge=1, le=100)
    router_replicas: Optional[int] = Field(default=None, ge=1, le=100)
    pd_mode: Optional[str] = None
    vendor: Optional[str] = None
    readiness: Optional[Literal["any_per_role", "all"]] = None
    kv_load_failure_policy: Optional[Literal["fail", "recompute"]] = None
    gather_layer: Optional[str] = None
    worker_selector: Optional[dict[str, str]] = None
    distributed_inference_across_workers: Optional[bool] = None
    gpu_ids: Optional[list[str]] = None
    prefill_gpu_ids: Optional[list[str]] = None
    decode_gpu_ids: Optional[list[str]] = None
    gpus_per_replica: Optional[int] = Field(
        default=None,
        gt=0,
        description="GPU count for selected IDs, covering both prefill and decode.",
    )
    parameters: ParameterEdits = Field(
        default_factory=dict, description=PARAMETER_DESCRIPTION
    )
    model_set_id: Optional[int] = Field(default=None, gt=0)
    spec_index: Optional[int] = Field(default=None, ge=0)


class _DeploymentProposal(Deployment):
    cluster_id: Optional[int] = Field(default=None, gt=0)
    plan_id: Optional[str] = Field(
        default=None,
        min_length=1,
        description="ID returned by plan_deployment in this turn.",
    )

    @model_validator(mode="after")
    def require_plan_or_cluster(self):
        if self.plan_id is not None and self.model_fields_set != {"plan_id"}:
            raise ValueError(
                "Use plan_id alone. To change settings, call plan_deployment again."
            )
        if self.plan_id is None and self.cluster_id is None:
            raise ValueError("Specify plan_id or cluster_id.")
        return self


class _ModelConfig(_Arguments):
    model_id: int = Field(gt=0)


class _ModelChange(_Arguments):
    model_id: int = Field(gt=0)
    operation: Literal["update", "scale", "restart", "delete", "rollback"]
    replicas: Optional[int] = Field(default=None, ge=0, le=100)
    start: bool = Field(
        default=False,
        description="Update only. Start or resume with confirmed replicas.",
    )
    description: Optional[str] = Field(
        default=None,
        max_length=400,
        validation_alias=AliasChoices("model_description", "description"),
        description="Saved model metadata.",
    )
    backend_version: Optional[str] = Field(default=None, min_length=1, max_length=64)
    revision: Optional[int] = Field(default=None, gt=0)
    config: Optional[DeploymentEdits] = None

    @model_validator(mode="before")
    @classmethod
    def move_backend_parameters(cls, data):
        if (
            isinstance(data, dict)
            and {"backend_parameters", "parameters"} & data.keys()
        ):
            config = data.get("config")
            if config is None or isinstance(config, dict):
                data = data.copy()
                legacy = data.pop("backend_parameters", None)
                parameters = data.pop("parameters", legacy)
                data["config"] = {"backend_parameters": parameters, **(config or {})}
        return data


class _AskUserQuestions(_Arguments):
    questions: List[AssistantQuestion] = Field(
        min_length=1,
        max_length=3,
        description="1 to 3 concise clarifying questions for genuine decision forks.",
    )

    @field_validator("questions")
    @classmethod
    def fill_question_ids(cls, questions: List[AssistantQuestion]):
        used_ids = {question.id for question in questions}
        available_ids = (f"q{i}" for i in range(1, 4) if f"q{i}" not in used_ids)
        for question in questions:
            if not question.id.strip():
                question.id = next(available_ids)
        return questions


class _LogRoundQuery(_Arguments):
    log_round: assistant_diagnosis.LogRound = Field(
        default="auto",
        description=(
            "Auto reads current logs and checks for the previous attempt. "
            "Select current or previous to read only that attempt."
        ),
    )


class _InstanceInspect(_LogRoundQuery):
    instance_id: int = Field(gt=0)


class _ModelDiagnosticsQuery(_LogRoundQuery):
    model_id: Optional[int] = Field(default=None, gt=0)
    instance_id: Optional[int] = Field(default=None, gt=0)
    include_logs: bool = True
    include_metrics: bool = True

    @model_validator(mode="after")
    def require_target(self):
        if self.model_id is None and self.instance_id is None:
            raise ValueError("Specify model_id or instance_id.")
        return self


class _RuntimeConfigLookup(_Arguments):
    query: str = Field(min_length=1, max_length=200)
    kind: Optional[Literal["all", "config", "env", "cli"]] = "all"
    limit: int = Field(default=8, ge=1, le=20)


class _SourceInspectQuery(_Arguments):
    mode: Literal["location", "error_text", "keyword"] = "error_text"
    location: Optional[str] = Field(default=None, max_length=260)
    error_text: Optional[str] = Field(default=None, max_length=500)
    keyword: Optional[str] = Field(default=None, max_length=200)
    limit: int = Field(default=3, ge=1, le=5)

    @model_validator(mode="after")
    def require_query(self):
        if not (getattr(self, self.mode) or "").strip():
            raise ValueError(f"Specify {self.mode} for mode={self.mode}.")
        return self


class _EnableCapabilities(_Arguments):
    domains: List[Literal["troubleshoot", "deploy", "optimize", "admin_ops"]] = Field(
        min_length=1, max_length=4
    )


class _InstanceLogs(_InstanceInspect):
    tail: Optional[int] = Field(default=None, ge=1, le=2000)
    container: Optional[str] = None
    keyword: Optional[str] = Field(default=None, max_length=120)


class _ResourceMetricsQuery(_Arguments):
    worker_id: Optional[int] = Field(default=None, gt=0)
    gpu_device_id: Optional[str] = None
    window: str = "1h"


class _RequestTraceInspect(_Arguments):
    model_id: Optional[int] = Field(default=None, gt=0)
    trace_id: Optional[str] = Field(default=None, max_length=64)
    entry_span_id: Optional[str] = Field(default=None, max_length=32)
    scope: Optional[ObservationSource] = None
    request_id: Optional[str] = Field(default=None, max_length=255)
    trace_url: Optional[str] = Field(
        default=None, max_length=512, validation_alias=AliasChoices("trace_url", "url")
    )


class _RequestTraceLookup(_Arguments):
    model_id: int = Field(gt=0)
    query: Optional[str] = Field(
        default=None, max_length=255, validation_alias=AliasChoices("query", "q")
    )
    scope: Optional[ObservationSource] = None
    http_status: Optional[HttpStatusFilter] = None
    instance_id: Optional[int] = Field(default=None, gt=0)
    window: str = "24h"
    start: Optional[int] = Field(default=None, ge=0)
    end: Optional[int] = Field(default=None, ge=0)
    limit: int = Field(default=10, ge=1, le=10)


class _ModelMetricsQuery(_Arguments):
    model_id: int = Field(gt=0)
    window: str = "1h"
    instance_ids: Optional[list[int]] = Field(default=None, max_length=50)
    role: Literal["all", "prefill", "decode", "router"] = "all"
    start: Optional[float] = Field(default=None, ge=0)
    end: Optional[float] = Field(default=None, ge=0)


class _SystemLogsQuery(_Arguments):
    service: Literal[
        "all", "gpustack.server", "gpustack.worker", "higress", "gpustack.engine"
    ] = "all"
    severity: Optional[Literal["ERROR", "WARNING", "INFO"]] = None
    request_id: Optional[str] = Field(default=None, max_length=128)
    trace_id: Optional[str] = Field(default=None, max_length=32)
    worker_id: Optional[int] = Field(default=None, gt=0)
    model_id: Optional[int] = Field(default=None, gt=0)
    model_instance_id: Optional[int] = Field(default=None, gt=0)
    keyword: Optional[str] = Field(default=None, max_length=120)
    window: str = "15m"
    start: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)
    end: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)
    limit: int = Field(default=80, ge=1, le=100)


class _BenchmarkQuery(_Arguments):
    model_id: Optional[int] = Field(default=None, gt=0)
    benchmark_id: Optional[int] = Field(default=None, gt=0)
    compare_with_benchmark_id: Optional[int] = Field(default=None, gt=0)
    limit: int = Field(default=10, ge=1, le=20)


class _BenchmarkOptions(_Arguments):
    dataset_name: Optional[Literal["Random", "ShareGPT"]] = None
    dataset_input_tokens: Optional[int] = Field(default=None, gt=0, le=131072)
    dataset_output_tokens: Optional[int] = Field(default=None, gt=0, le=65536)
    load_type: Optional[Literal["fixed_rate", "concurrency"]] = None
    request_rate: Optional[int] = Field(
        default=None,
        ge=1,
        le=1000,
        description="Requests/s or in-flight requests, depending on load_type.",
    )
    total_requests: Optional[int] = Field(default=None, ge=1, le=10000)
    target_mode: Literal["model_instance", "route"] = "model_instance"
    name: Optional[str] = Field(default=None, max_length=120)
    description: Optional[str] = Field(default=None, max_length=400)


_PresetName = Literal["Max Throughput", "Meet Latency SLO"]


class _BenchmarkPlan(_BenchmarkOptions):
    profile: Optional[_PresetName] = None
    model_id: Optional[int] = Field(
        default=None,
        gt=0,
        description="Omit unless the user selected a model.",
    )
    goal: Literal["auto", "latency", "throughput", "custom"] = Field(
        default="auto",
        description="Quick Custom runs. Set profile only for explicit auto-tune presets.",
    )


class _BenchmarkProposal(_BenchmarkOptions):
    plan_id: Optional[str] = Field(
        default=None,
        min_length=1,
        description="ID returned by plan_benchmark in this turn.",
    )
    model_id: Optional[int] = Field(default=None, gt=0)
    profile: Optional[Literal["Latency", "Throughput", "Custom", _PresetName]] = None

    @model_validator(mode="after")
    def require_target(self):
        if self.plan_id is not None and self.model_fields_set != {"plan_id"}:
            raise ValueError(
                "Use plan_id alone. To change settings, call plan_benchmark again."
            )
        if self.plan_id is None and self.model_id is None:
            raise ValueError("Provide a plan_id or model_id.")
        return self

    def to_plan(self) -> _BenchmarkPlan:
        fields = self.model_dump(exclude={"plan_id"}, exclude_unset=True)
        if self.profile in ("Latency", "Throughput", "Custom"):
            fields["goal"] = fields.pop("profile").lower()
        return _BenchmarkPlan(**fields)


OWNER_ONLY_TOOLS = frozenset(
    {
        "get_deployments",
        "inspect_model_diagnostics",
        "inspect_model_instance",
        "get_model_instance_logs",
        "get_cache_services",
        "get_model_files",
        "get_benchmarks",
        "plan_deployment",
        "evaluate_deployment",
        "propose_deployment",
        "get_model_config",
        "propose_model_change",
        "plan_benchmark",
        "propose_benchmark",
        "inspect_request_trace",
        "lookup_request_traces",
        "get_model_metrics",
    }
)
ADMIN_ONLY_TOOLS = frozenset(
    {"inspect_system_health", "query_system_logs", "inspect_gpustack_source"}
)
UI_ONLY_TOOLS = frozenset(
    {
        "ask_user_questions",
        "propose_deployment",
        "propose_benchmark",
        "enable_capabilities",
    }
)
DOC_TOOLS = ("search_docs", "read_doc")
SOURCE_TOOLS = ("inspect_gpustack_source",)
OPEN_WORLD_TOOLS = frozenset(
    {
        # Evaluation can fetch Hugging Face or ModelScope metadata.
        "plan_deployment",
        "evaluate_deployment",
        "propose_model_change",
        # Observability queries can use external Loki, Prometheus, or Tempo.
        "query_system_logs",
        "get_model_metrics",
        "get_resource_metrics",
        "get_benchmarks",
        "inspect_model_diagnostics",
        "inspect_request_trace",
        "lookup_request_traces",
    }
)

_TOOLS = {
    "search_docs": (
        "Offline EN/ZH docs. Always use concise English technical terms.",
        _DocsSearch,
    ),
    "read_doc": ("Read a section by location or /help/ URL.", _DocRead),
    "lookup_runtime_config": (
        "Look up static runtime config, environment variables, and CLI definitions.",
        _RuntimeConfigLookup,
    ),
    "inspect_gpustack_source": (
        "Inspect allowlisted GPUStack source by location, error or keyword. "
        "Platform admin only.",
        _SourceInspectQuery,
    ),
    "inspect_model_diagnostics": (
        "Inspect model failures with instance, placement, log and available metrics evidence.",
        _ModelDiagnosticsQuery,
    ),
    "enable_capabilities": (
        "Load extra tool domains only when the request needs tools not currently available.",
        _EnableCapabilities,
    ),
    "inspect_cluster_context": (
        "Read deployable clusters, GPUs, backend versions, and optional model or PD context.",
        _ClusterContext,
    ),
    "plan_deployment": (
        "Plan and evaluate a standalone or PD deployment.",
        _DeploymentPlan,
    ),
    "propose_deployment": (
        "Prepare a confirmation card using plan_id, or supply a full deployment.",
        _DeploymentProposal,
    ),
    "ask_user_questions": (
        "Ask questions with allow_other outside options.",
        _AskUserQuestions,
    ),
    "inspect_model_instance": (
        "Inspect an instance, its placement, related model, and recent logs.",
        _InstanceInspect,
    ),
    "get_model_instance_logs": (
        "Read a bounded log excerpt, optionally filtered by keyword.",
        _InstanceLogs,
    ),
    "get_resource_metrics": (
        "Summarize historical metrics for a worker or GPU device.",
        _ResourceMetricsQuery,
    ),
    "inspect_request_trace": (
        "Inspect one request trace by trace_id, request_id, or Request Tracing URL "
        "to break down gateway, proxy, router, queue, prefill, and decode latency. "
        "For a lookup result, pass its trace_id and entry_span_id, and set scope "
        "to its observation_source.",
        _RequestTraceInspect,
    ),
    "lookup_request_traces": (
        "Look up a model's request traces by exact request_id/trace_id or inspect "
        "one recent page (max 10) filtered by instance_id or http_status (platform "
        "and router only). Defaults to platform, trying router then engine on ID "
        "misses without a scope or status filter. Inspect details for final outcome.",
        _RequestTraceLookup,
    ),
    "get_model_metrics": (
        "Summarize historical inference runtime metrics (TTFT, TPOT, latency "
        "percentiles, queue depth, KV cache, preemptions, prefix cache) for a model.",
        _ModelMetricsQuery,
    ),
    "inspect_system_health": (
        "Inspect GPUStack control-plane health (database, event bus saturation, "
        "unhealthy workers/instances, and observability capabilities). Platform admin only.",
        _Arguments,
    ),
    "query_system_logs": (
        "Query exported GPUStack platform logs (server, worker, higress, engine) "
        "via structured filters when GPUSTACK_LOG_QUERY_URL is configured. "
        "Platform admin only.",
        _SystemLogsQuery,
    ),
    "get_benchmarks": (
        "List benchmarks, inspect a run, or compare it with a baseline run.",
        _BenchmarkQuery,
    ),
    "plan_benchmark": (
        "Clarify preferences or validate a benchmark plan for a ready LLM.",
        _BenchmarkPlan,
    ),
    "propose_benchmark": (
        "Prepare a benchmark confirmation card using plan_id.",
        _BenchmarkProposal,
    ),
    "get_resources": (
        "List clusters, workers and GPUs.",
        _Resources,
    ),
    "get_model_config": (
        "Read editable model configuration.",
        _ModelConfig,
    ),
    "get_deployments": ("Read deployed models and instance states.", _DeploymentStatus),
    "search_catalog": (
        "Search or browse the model catalog by model name, task or capability keyword "
        "(for example 'ocr', 'vision', 'coder', 'embedding', 'whisper'), or category "
        "(llm, embedding, reranker, image, speech_to_text, text_to_speech, video).",
        _CatalogSearch,
    ),
    "get_catalog_specs": ("Read specs of a catalog entry by ID.", _CatalogSpecs),
    "resolve_pd_modes": (
        "Resolve PD modes and routers.",
        _PDResolution,
    ),
    "get_inference_backends": ("List available backends and versions.", _BackendLookup),
    "get_cluster_topology": (
        "Read active topology layers and domains for gather.",
        _ClusterTarget,
    ),
    "get_cache_services": ("List shared KV cache services.", _ClusterFilter),
    "get_model_files": ("List cached model files.", _ModelFiles),
    "get_deployment_guide": ("Read a deployment playbook by topic.", _DeploymentGuide),
    "evaluate_deployment": (
        "Evaluate a deployment on a specific cluster.",
        Deployment,
    ),
    "propose_model_change": (
        "Propose a model change. Update uses config, scale uses replicas, "
        "and rollback uses revision.",
        _ModelChange,
    ),
}


def _chat_mode(chat: AssistantChatRequest) -> str:
    if chat.mode and chat.mode != "auto":
        return chat.mode
    kinds = {mention.kind for mention in chat.mentions}
    if "catalog" in kinds and "deployment" not in kinds:
        return "deploy"
    if "deployment" in kinds and "catalog" not in kinds:
        return "deployment_ops"
    return "auto"


def _catalog_match_rank(row: dict, query: str) -> Optional[int]:
    name = row.get("name", "").casefold()
    compact_name = "".join(char for char in name if char.isalnum())
    metadata = " ".join(
        [*(row.get("capabilities") or []), *(row.get("categories") or [])]
    ).casefold()
    description = (row.get("description") or "").casefold()
    token_ranks = []
    for token in query.casefold().split():
        compact_token = "".join(char for char in token if char.isalnum())
        if token in name or (compact_token and compact_token in compact_name):
            token_ranks.append(0)
        elif token in metadata:
            token_ranks.append(1)
        elif token in description:
            token_ranks.append(2)
        else:
            return None
    return max(token_ranks)


def _catalog_summary(row: dict) -> dict:
    item = _project(
        row, "id name size activated_size size_unit categories capabilities"
    )
    description = " ".join((row.get("description") or "").split())
    if description:
        item["description"] = description[:160]
    return item


def _deployment_mention_rank(row: dict) -> int:
    if row.get("state") in (ModelStateEnum.ERROR, ModelStateEnum.PARTIAL) or row.get(
        "degradations"
    ):
        return 0
    return 1 if row.get("state") == ModelStateEnum.RUNNING else 2


def _catalog_mentions(
    rows, query, max_worker_free_gib
) -> list[AssistantMentionCatalog]:
    ranked = []
    for row in rows:
        rank = _catalog_match_rank(row, query) if query else 0
        if rank is None or not row.get("id"):
            continue
        item = AssistantMentionCatalog.model_validate(_catalog_summary(row))
        # Inactive experts still occupy memory when MoE weights are resident.
        if (
            max_worker_free_gib is not None
            and (item.size or 0) > 0
            and item.size_unit in (None, "B")
        ):
            item.fits_cluster = item.size * 2.0 <= max_worker_free_gib
        suitable_llm = item.fits_cluster is True and (
            not item.categories or "llm" in item.categories
        )
        ranked.append(((rank, not suitable_llm if not query else False), item))
    return [item for _, item in sorted(ranked, key=lambda pair: pair[0])[:8]]


def _exact_user_spelling(value: str, chat: AssistantChatRequest) -> str:
    # A sentence-final period is also a valid character inside a repository ID.
    pattern = rf"(?<![\w./-]){re.escape(value)}(?![\w/-]|\.[\w./-])"
    for message in reversed(chat.message_window):
        if message.role == "user":
            match = re.search(pattern, message.content, re.IGNORECASE)
            if match:
                return match[0]
    return value


_DUPLICATE_TOOL = {
    "error": "Duplicate tool call already executed with the same arguments.",
    "hint": "Use the earlier result, change the parameters, call ask_user_questions "
    "if user input is needed, call plan_deployment/propose_deployment, "
    "or summarize what is verified for the user.",
}


def _can_use_provider(ctx: TenantContext) -> bool:
    return ctx.user.kind == PrincipalType.USER and (
        ctx.is_platform_admin or ctx.org_role == OrgRole.OWNER
    )


def _is_platform_admin(ctx: TenantContext) -> bool:
    return ctx.user.kind == PrincipalType.USER and ctx.is_platform_admin


def _tool_permission_error(ctx: TenantContext, name: str) -> Optional[str]:
    if name in OWNER_ONLY_TOOLS and not _can_use_provider(ctx):
        return "This tool requires organization owner permissions."
    if name in ADMIN_ONLY_TOOLS and not _is_platform_admin(ctx):
        return "This tool requires platform administrator permissions."
    return None


def _schema_references(node, counts):
    if isinstance(node, dict):
        if "$ref" in node:
            counts[node["$ref"].rsplit("/", 1)[-1]] += 1
        for item in node.values():
            _schema_references(item, counts)
    elif isinstance(node, list):
        for item in node:
            _schema_references(item, counts)


def _tool_schema(arguments: type[BaseModel]) -> dict:
    # Tool prompts carry the editable shape. The argument model and the model
    # write schema validate the complete request, including omitted defaults.
    schema = arguments.model_json_schema()
    references = Counter()
    _schema_references(schema, references)
    definitions = schema.pop("$defs", {})
    shared = {
        name: str(index)
        for index, name in enumerate(
            name for name, count in references.items() if count > 1
        )
    }

    def compact(node, field=None):
        if isinstance(node, list):
            return [compact(item) for item in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            name = node["$ref"].rsplit("/", 1)[-1]
            return (
                {"$ref": f"#/$defs/{shared[name]}"}
                if name in shared
                else compact(definitions[name])
            )
        choices = node.get("anyOf", [])
        if len(choices) == 2 and choices[1] == {"type": "null"}:
            option = compact(choices[0])
            if field in (
                "backend_version",
                "model_description",
                "additionalProperties",
            ):
                # These fields distinguish an explicit null from omission.
                if "type" in option:
                    option["type"] = [option["type"], "null"]
                else:
                    option = {"anyOf": [option, choices[1]]}
            return {**option, **_project(node, "description")}
        return {
            key: (
                {name: compact(value, name) for name, value in item.items()}
                if key == "properties"
                else compact(item, key)
            )
            for key, item in node.items()
            if key not in {"title", "default"}
        }

    result = compact(schema)
    if shared:
        result["$defs"] = {
            alias: compact(definitions[name]) for name, alias in shared.items()
        }
    return result


def _model_change_schema() -> dict:
    # Keep repair and tuning fields in the prompt while executing with _ModelChange.
    schema = _tool_schema(_ModelChange)
    config = schema["properties"]["config"]
    config["properties"] = _project(
        config["properties"],
        "backend backend_version gpu_selector placement_strategy "
        "distributed_inference_across_workers cpu_offloading restart_on_error "
        "parameters env roles",
    )
    role = config["properties"]["roles"]["additionalProperties"]
    role["properties"] = _project(
        role["properties"],
        "replicas backend backend_version gpu_selector parameters env",
    )
    definitions = schema.pop("$defs", {})
    references = Counter()
    _schema_references(schema, references)
    if references:
        schema["$defs"] = {name: definitions[name] for name in references}
    return schema


def _worker_summary(row: dict) -> dict:
    worker = _project(row, "id name cluster_id state labels")
    status = row.get("status") or {}
    cpu_total = (status.get("cpu") or {}).get("total")
    if cpu_total is not None:
        worker["cpu_total"] = cpu_total
    return {**worker, **_memory_gib(status.get("memory") or {}, "ram_")}


def _group_gpus(rows: list[dict]) -> list[dict]:
    groups = {}
    keys = "name vendor arch_family compute_capability"
    for row in rows:
        gpu = _gpu_summary(row)
        identity = tuple(gpu.get(key) for key in keys.split())
        group = groups.setdefault(identity, {**_project(gpu, keys), "gpus": []})
        group["gpus"].append(_project(gpu, "gpu_id used_gib free_gib total_gib labels"))
    for group in groups.values():
        gpus = group["gpus"]
        group["count"] = len(gpus)
        group["gpu_ids"] = [gpu["gpu_id"] for gpu in gpus]
        for field in ("total_gib", "used_gib", "free_gib"):
            values = [gpu.get(field) for gpu in gpus]
            if all(value is not None for value in values):
                group[field] = round(sum(values), 1)
        for gpu in gpus:
            gpu.pop("total_gib", None)
    return list(groups.values())


def _mention_gpu_summary(rows: list[dict]) -> Optional[str]:
    parts = []
    for group in _group_gpus(rows)[:3]:
        label = f'{group["count"]}x {group.get("name") or "GPU"}'
        if "free_gib" in group:
            label += f' · {group["free_gib"]:.1f} GiB free'
        parts.append(label)
    return ", ".join(parts) or None


def _max_worker_free_gib(workers, gpus_by_worker) -> Optional[float]:
    totals = []
    for worker in workers:
        if worker.get("state") not in ("ready", "online"):
            continue
        free = [_free_vram(gpu) for gpu in gpus_by_worker.get(worker["id"], [])]
        if free and None not in free:
            totals.append(sum(free) / _GIB)
    return max(totals, default=None)


def _use_local_qwen_template(model: str, config: Optional[BaseProviderConfig]) -> bool:
    if "qwen3" not in model.lower():
        return False
    if config is None:
        return True
    return (
        isinstance(config, OpenAIConfig)
        and bool(config.openaiCustomUrl)
        and urlsplit(config.openaiCustomUrl).hostname
        in ("127.0.0.1", "::1", "localhost")
    )


class AssistantTools:
    """Request-local state and authorized platform operations for the assistant."""

    def __init__(self, request: Request, ctx: TenantContext):
        self.app = request.app
        self.headers = {
            name: request.headers[name]
            for name in ("cookie", "authorization", "x-api-key", "x-organization-id")
            if name in request.headers
        }
        self._auth_cookies = [
            request.cookies[name]
            for name in (
                SESSION_COOKIE_NAME,
                OIDC_ID_TOKEN_COOKIE_NAME,
                OIDC_STATE_COOKIE_NAME,
                SSO_LOGIN_COOKIE_NAME,
            )
            if name in request.cookies
        ]
        self.ctx = ctx
        self.actions: List[
            Union[AssistantAction, AssistantModelAction, AssistantBenchmarkAction]
        ] = []
        self.sources: dict[str, AssistantSource] = {}
        self.questions: List[AssistantQuestion] = []
        self._planned_deployments: dict[str, tuple[ModelCreate, dict, dict]] = {}
        self._planned_benchmarks: dict[str, tuple[dict, dict, Optional[str]]] = {}

    @staticmethod
    def _needs_choice(instruction: str, *, stateless: bool, **candidates) -> dict:
        # Stateless clients cannot call UI-only tools.
        ask = "Ask the user" if stateless else "Call ask_user_questions"
        return {
            "status": "needs_choice",
            **candidates,
            "next_action": f"{ask} in the user's language to {instruction}",
        }

    def _platform_api(
        self, deployment: Optional[AssistantDeployment] = None, *, stream=False
    ):
        async def app(scope, receive, send):
            # Scope state is assigned by the server, never read from a client header.
            scope["state"] = {"assistant_deployment_id": deployment.model_id}
            await self.app(scope, receive, send)

        platform_app = app if deployment is not None else self.app
        return httpx.AsyncClient(
            base_url="http://assistant.internal",
            transport=(
                StreamingASGITransport(app=platform_app)
                if stream
                else httpx.ASGITransport(app=platform_app)
            ),
            headers=self.headers,
        )

    def _static_prompt(self, chat, domains, model, config):
        locale = (chat.locale or "").strip().replace("_", "-")
        # Only interpolate locale tags into system instructions.
        if not re.fullmatch(r"[a-zA-Z]{2,8}(?:-[a-zA-Z0-9]{1,8})*", locale):
            locale = "en-US"
        return assistant_router.compose_system_prompt(
            domains,
            can_propose=_can_use_provider(self.ctx),
            is_org_member=self.ctx.org_role == OrgRole.MEMBER,
            is_local_qwen=_use_local_qwen_template(model, config),
            locale=locale,
        )

    async def _build_chat_context(self, api, chat):
        context = await self._page_context(api, chat.context) if chat.context else {}
        if chat.mentions:
            mentions = await self._hydrate_mentions(api, chat, context)
            if mentions:
                context["mentions"] = mentions
        if _chat_mode(chat) == "deploy":
            await self._add_deployable_cluster_hint(api, context)
        return context

    async def _add_deployable_cluster_hint(self, api, context):
        if _can_use_provider(self.ctx):
            try:
                clusters = await self._deployable_clusters(api)
                if len(clusters) == 1:
                    context["deployable_cluster"] = clusters[0]
            except httpx.HTTPError:
                pass

    async def list_mentions(self, query: Optional[str] = None) -> AssistantMentions:
        q = (query or "").strip()
        filters = {"search": q} if q else {}
        async with self._platform_api() as api:
            read = partial(self._mention_rows, api)
            requests = [
                read("/models", perPage=50, **filters),
                read("/workers", perPage=50, **filters),
                read("/gpu-devices", perPage=200, maintenance="false"),
                read("/model-sets", perPage=-1),
            ]
            if q:
                requests.append(read("/workers", perPage=50))
            deployments, workers, gpus, catalog, *inventory = await asyncio.gather(
                *requests
            )
        gpus_by_worker = defaultdict(list)
        for gpu in gpus:
            gpus_by_worker[gpu.get("worker_id")].append(gpu)
        max_free = _max_worker_free_gib(
            inventory[0] if inventory else workers, gpus_by_worker
        )
        deployments = sorted(deployments, key=_deployment_mention_rank)
        return AssistantMentions(
            deployments=[
                AssistantMentionDeployment.model_validate(row)
                for row in self._matching_mention_rows(deployments, q)
            ],
            workers=[
                AssistantMentionWorker(
                    **_project(row, "id name state cluster_id"),
                    gpu_summary=_mention_gpu_summary(gpus_by_worker.get(row["id"], [])),
                )
                for row in self._matching_mention_rows(workers, q)
            ],
            catalog=_catalog_mentions(catalog, q, max_free),
        )

    @staticmethod
    def _matching_mention_rows(rows, query) -> list[dict]:
        return [row for row in rows if query.casefold() in row["name"].casefold()][:6]

    async def _mention_rows(self, api, path, **params) -> list[dict]:
        try:
            return (await self._read(api, path, params=params))["items"]
        except Exception as error:
            # Each source is optional, including when an internal route fails.
            logger.warning(
                "Assistant mention source %s failed: %s", path, type(error).__name__
            )
            return []

    async def _hydrate_mentions(self, api, chat, context) -> list[dict]:
        seen = set()
        page = context.get("verified")
        if page and (resource_id := page.get("id")):
            resource = chat.context.resource
            if resource == "worker":
                seen.add(("worker", resource_id))
            elif resource in ("model", "playground") or (
                resource is None and chat.context.model_id
            ):
                seen.add(("deployment", resource_id))
        if context.get("last_deployment"):
            seen.add(("deployment", chat.context.deployment_id))

        hydrated = []
        catalog = None
        for mention in chat.mentions:
            key = (mention.kind, mention.id)
            if key in seen:
                continue
            seen.add(key)
            if mention.kind == "catalog":
                if catalog is None:
                    catalog = {
                        row.get("id"): row
                        for row in await self._mention_rows(
                            api, "/model-sets", perPage=-1
                        )
                    }
                row = catalog.get(mention.id)
                item = (
                    self._stateless_preview(_catalog_summary(row), row) if row else None
                )
            else:
                item = await self._hydrate_resource_mention(api, mention)
            if item:
                hydrated.append({"kind": mention.kind, **item})
        return hydrated

    async def _hydrate_resource_mention(
        self, api, mention: AssistantMention
    ) -> Optional[dict]:
        path = "models" if mention.kind == "deployment" else "workers"
        try:
            row = await self._read(api, f"/{path}/{mention.id}")
        except Exception:
            return None
        if mention.kind == "deployment":
            item = _project(
                row,
                "id name state backend backend_version replicas ready_replicas "
                "cluster_id state_message",
            )
        else:
            item = _worker_summary(row)
            item.pop("labels", None)
            gpus = (row.get("status") or {}).get("gpu_devices") or []
            if summary := _mention_gpu_summary(gpus):
                item["gpu_summary"] = summary
        item = self._stateless_preview(item, row)
        if item.get("state_message"):
            item["state_message"] = item["state_message"][:500]
        return item

    async def _page_context(
        self, api: httpx.AsyncClient, context: AssistantContext
    ) -> dict:
        if context.resource == "playground":
            return await self._playground_page_context(api, context)
        supplied = context.model_dump(exclude_none=True, exclude={"excerpt"})
        routes = {
            "model": "models",
            "instance": "model-instances",
            "worker": "workers",
            "benchmark": "benchmarks",
        }
        resource, resource_id = context.resource, context.resource_id
        if resource in (None, "model") and not resource_id and context.model_id:
            resource, resource_id = "model", context.model_id
        if resource in routes and resource_id:
            try:
                row = await self._read(api, f"/{routes[resource]}/{resource_id}")
                if resource == "model":
                    supplied["verified"] = self._model_status(row)
                    supplied["verified_instances"] = await self._deployment_instances(
                        api, resource_id, models=[row]
                    )
                elif resource == "instance":
                    secrets = await self._instance_secrets(api, row)
                    if context.excerpt:
                        supplied["excerpt"] = redact_text(context.excerpt, secrets)
                        supplied["excerpt_source"] = "User-attached historical log"
                    supplied["verified"] = assistant_diagnosis.summarize_page_instance(
                        row,
                        secrets=secrets,
                    )
                elif resource == "benchmark":
                    supplied["verified"] = self._benchmark_page_status(row)
                else:
                    supplied["verified"] = _project(
                        row,
                        "id name state model_id worker_id replicas ready_replicas backend "
                        "role state_message",
                    )
                    assistant_diagnosis.redact_status(
                        supplied["verified"], self._secrets(row)
                    )
            except httpx.HTTPStatusError as exc:
                supplied["verification_error"] = f"HTTP {exc.response.status_code}"
        if context.deployment_id and (resource, resource_id) != (
            "model",
            context.deployment_id,
        ):
            try:
                supplied["last_deployment"] = await self._deployments(
                    api, context.deployment_id
                )
            except httpx.HTTPStatusError as exc:
                supplied["last_deployment_error"] = f"HTTP {exc.response.status_code}"
        return supplied

    def _benchmark_page_status(self, row: dict) -> dict:
        status = _project(
            row,
            "id name state state_message model_id model_name cluster_id dataset_name "
            "profile progress requests_per_second_mean request_latency_mean "
            "time_to_first_token_mean inter_token_latency_mean output_tokens_per_second_mean "
            "request_total request_successful request_errored",
        )
        assistant_diagnosis.redact_status(status, self._secrets(row))
        return {
            field: (
                value[:160]
                if isinstance(value, str) and field != "state_message"
                else value
            )
            for field, value in status.items()
        }

    async def _playground_page_context(
        self, api: httpx.AsyncClient, context: AssistantContext
    ) -> dict:
        supplied = context.model_dump(
            exclude_none=True,
            include={"path", "title", "resource", "tab", "name", "selected"},
        )
        if not context.name or context.selected or "," in context.name:
            return supplied
        try:
            data = await self._read(
                api, "/models", params={"search": context.name, "perPage": 50}
            )
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code not in (403, 404):
                supplied["verification_error"] = f"HTTP {exc.response.status_code}"
        else:
            match = next(
                (row for row in data["items"] if row["name"] == context.name), None
            )
            if match is not None:
                supplied["verified"] = _project(
                    self._model_status(match),
                    "id name state state_message cluster_id replicas ready_replicas backend",
                )
        return supplied

    async def call_stateless_tool(
        self,
        api: httpx.AsyncClient,
        name: str,
        arguments: dict,
        *,
        doc_max_bytes: int = 6144,
    ) -> dict:
        """Run an authorized tool without preparing UI cards or caching plans."""
        try:
            return await self._execute_tool(
                api, name, arguments, chat=None, doc_max_bytes=doc_max_bytes
            )
        except ValidationError as exc:
            return _tool_error(exc, self._secrets(arguments))

    async def _execute_tool(
        self,
        api: httpx.AsyncClient,
        name: str,
        arguments: dict,
        chat: Optional[AssistantChatRequest],
        *,
        doc_max_bytes: int = 3072,
    ) -> dict:
        if chat is not None and self.questions:
            return {
                "error": "Preference questions are ready. Wait for the user's answers."
            }
        if name not in _TOOLS:
            return {"error": "Unknown tool."}
        if chat is None and name in UI_ONLY_TOOLS:
            return {"error": "This tool is only available in the Web UI assistant."}
        if error := _tool_permission_error(self.ctx, name):
            return {"error": error}

        # Only argument validation can trigger the chat runtime's structured retry.
        args = _TOOLS[name][1].model_validate(arguments)
        try:
            return await self._dispatch_tool(api, name, args, chat, doc_max_bytes)
        except (httpx.RequestError, TimeoutError):
            return {"error": "Unable to reach the GPUStack API. Retry later."}
        except (httpx.HTTPStatusError, ValueError) as exc:
            result = _tool_error(exc, self._secrets(arguments))
            if chat is not None:
                if name == "plan_deployment":
                    result.update(status="incompatible", plans=[])
                result["next_action"] = (
                    "Correct the invalid fields or use a visible resource ID, then retry."
                )
            return result

    async def _dispatch_tool(self, api, name, args, chat, doc_max_bytes):
        stateless = chat is None
        if name in DOC_TOOLS:
            return await self._doc_tool(name, args, max_bytes=doc_max_bytes)
        if name == "plan_deployment":
            if chat is not None:
                args.model_query = _exact_user_spelling(args.model_query, chat)
                if args.local_path:
                    args.local_path = _exact_user_spelling(args.local_path, chat)
            return await DeploymentPlanner(self, api).plan_deployment(
                args, stateless=stateless
            )
        if name == "inspect_cluster_context":
            return await self._inspect_cluster_context(api, args)
        if name == "plan_benchmark":
            return await assistant_optimization.plan_benchmark(
                self, api, args, stateless=stateless
            )
        if name == "propose_benchmark":
            return await assistant_optimization.propose_benchmark(self, api, args)
        if name == "propose_model_change":
            return await assistant_config.model_change(
                DeploymentPlanner(self, api), args, stateless=stateless
            )
        if name in ("evaluate_deployment", "propose_deployment"):
            if chat is not None and args.repo_id:
                args.repo_id = _exact_user_spelling(args.repo_id, chat)
            return await DeploymentPlanner(self, api).deployment(name, args)
        return await self._read_tool(api, name, args)

    @staticmethod
    async def _doc_tool(name, args, *, max_bytes=3072):
        if name == "search_docs":
            return await assistant_docs.search_docs_async(**args.model_dump())
        return await assistant_docs.read_doc_async(
            max_bytes=max_bytes, **args.model_dump()
        )

    async def _read_tool(self, api, name, args):
        if name == "ask_user_questions":
            if self.actions:
                return {
                    "error": "A confirmation card is already prepared. "
                    "Present the proposal instead of asking more questions."
                }
            self.questions = args.questions
            return {
                "status": "questions_prepared",
                "next_action": "Introduce the questions with a short plain-language message.",
            }
        if name in (
            "lookup_runtime_config",
            "inspect_gpustack_source",
            "inspect_model_diagnostics",
            "inspect_model_instance",
            "get_model_instance_logs",
            "get_resource_metrics",
            "inspect_request_trace",
            "lookup_request_traces",
            "get_model_metrics",
            "inspect_system_health",
            "query_system_logs",
            "get_benchmarks",
        ):
            return await self._read_evidence(api, name, args)
        if name == "get_resources":
            return await self._resources(api, args)
        if name == "get_model_config":
            return await self._model_config(api, args.model_id)
        if name == "get_deployments":
            return await self._deployments(api, args.model_id, args.search)
        if name == "search_catalog":
            return await self._search_catalog(api, args)
        if name == "get_catalog_specs":
            return await self._catalog_specs(api, args)
        if name == "resolve_pd_modes":
            return await self._pd_modes(api, args)
        if name == "get_inference_backends":
            return await self._inference_backends(api, args)
        if name == "get_cluster_topology":
            return await self._cluster_topology(api, args.cluster_id)
        if name == "get_cache_services":
            return await self._cache_service_summaries(api, args)
        if name == "get_model_files":
            return await self._list(
                api,
                "/model-files",
                "id source huggingface_repo_id huggingface_filename model_scope_model_id "
                "model_scope_file_path local_path worker_id state size",
                {"perPage": 20, **args.model_dump(exclude_none=True)},
            )
        return {
            "topic": args.topic,
            "guide": assistant_docs.DEPLOYMENT_GUIDES[args.topic],
        }

    def _record_source(self, path, summary):
        self.sources[path] = AssistantSource(name=f"/v2{path}", summary=summary)

    async def _model_diagnostics(self, api, args):
        async def metrics_fetcher(model_id):
            return await assistant_optimization.fetch_model_metrics(
                model_id=model_id,
                window="1h",
                role="all",
                read_json=partial(self._read_v2, api),
            )

        async with self._platform_api(stream=True) as log_api:
            return await assistant_diagnosis.inspect_model_diagnostics(
                api,
                **args.model_dump(),
                read_json=self._read,
                secrets_fn=self._secrets,
                gpu_summary=_gpu_summary,
                worker_summary=_worker_summary,
                record_source=self._record_source,
                log_api=log_api,
                metrics_fetcher=(
                    metrics_fetcher if _can_use_provider(self.ctx) else None
                ),
            )

    async def _model_config(self, api: httpx.AsyncClient, model_id: int) -> dict:
        if not _can_use_provider(self.ctx):
            return {
                "error": "Model configuration requires organization owner permissions."
            }
        row = await self._read(api, f"/models/{model_id}")
        result = ModelUpdate.model_validate(row).model_dump(
            mode="json", exclude={"owner_principal_id", "run_command", "meta"}
        )
        for role in result.get("roles") or []:
            role.pop("run_command", None)
        return redact_config(result, self._secrets(row), diagnostic=True)

    async def _read_v2(self, api, path, *, params=None):
        return await self._read(api, path.removeprefix("/v2"), params=params)

    async def _read_evidence(self, api, name, args):
        if name == "lookup_runtime_config":
            return await assistant_source.lookup_runtime_config(**args.model_dump())
        if name == "inspect_gpustack_source":
            return await assistant_source.inspect_gpustack_source(**args.model_dump())
        if name == "inspect_model_diagnostics":
            return await self._model_diagnostics(api, args)
        read_json = partial(self._read_v2, api)
        if name == "get_resource_metrics":
            return await assistant_optimization.fetch_resource_metrics(
                **args.model_dump(), read_json=read_json
            )
        if name == "get_benchmarks":
            return await assistant_optimization.fetch_benchmarks(
                **args.model_dump(),
                read_json=read_json,
                secrets_fn=self._secrets,
            )
        if name == "inspect_request_trace":
            return await assistant_tracing.fetch_request_trace(
                **args.model_dump(), read_json=read_json
            )
        if name == "lookup_request_traces":
            return await assistant_tracing.lookup_request_traces(
                **args.model_dump(), read_json=read_json
            )
        if name == "get_model_metrics":
            return await assistant_optimization.fetch_model_metrics(
                **args.model_dump(), read_json=read_json
            )
        if name == "inspect_system_health":
            return await assistant_system_diagnosis.fetch_system_health(
                read_json=read_json
            )

        if name == "query_system_logs":
            return await assistant_system_diagnosis.fetch_system_logs(
                **args.model_dump(), read_json=read_json, secrets=self._secrets({})
            )

        async with self._platform_api(stream=True) as log_api:
            if name == "get_model_instance_logs":
                instance = await self._read(api, f"/model-instances/{args.instance_id}")
                secrets = await self._instance_secrets(api, instance)
                return await assistant_diagnosis.fetch_model_instance_logs(
                    log_api,
                    **args.model_dump(),
                    redact=partial(redact_text, secrets=secrets),
                    record_source=self._record_source,
                )
            return await assistant_diagnosis.inspect_model_instance(
                api,
                **args.model_dump(),
                log_api=log_api,
                read_json=self._read_v2,
                secrets_fn=self._secrets,
                gpu_summary=_gpu_summary,
                worker_summary=_worker_summary,
                record_source=self._record_source,
            )

    def _secrets(self, payload) -> tuple[str, ...]:
        credentials = [
            *self._auth_cookies,
            self.headers.get("authorization", "").split(" ", 1)[-1],
            self.headers.get("x-api-key", ""),
        ]
        return collect_secrets(payload, credentials)

    async def _instance_secrets(self, api, instance: dict) -> tuple[str, ...]:
        model_id = instance.get("model_id")
        model = await self._read(api, f"/models/{model_id}") if model_id else None
        return self._secrets([instance, model])

    def _stateless_preview(self, payload: dict, source: Optional[dict] = None) -> dict:
        return redact_config(payload, self._secrets([payload, source]))

    async def _read(
        self,
        api: httpx.AsyncClient,
        path: str,
        *,
        params: Optional[dict] = None,
        evaluation: Optional[dict] = None,
    ) -> dict:
        if evaluation is None:
            response = await api.get(f"/v2{path}", params=params)
        else:
            response = await api.post("/v2/model-evaluations", json=evaluation)
        response.raise_for_status()
        data = response.json()
        summary = (
            f'{data["pagination"]["total"]} total'
            if "pagination" in data
            else "Query succeeded"
        )
        self.sources[path] = AssistantSource(name=f"/v2{path}", summary=summary)
        return data

    async def _search_catalog(self, api, args: _CatalogSearch) -> dict:
        data = await self._read(api, "/model-sets", params={"perPage": -1})
        rows = data["items"]
        query = args.search or ""
        if args.categories in _CATALOG_CATEGORIES:
            rows = [
                row for row in rows if args.categories in (row.get("categories") or [])
            ]
        elif args.categories:
            query = f"{query} {args.categories}".strip()

        if query:
            ranked = []
            for row in rows:
                rank = _catalog_match_rank(row, query)
                if rank is not None:
                    ranked.append((rank, row))
            rows = [row for _, row in sorted(ranked, key=lambda match: match[0])]

        total = len(rows)
        start = (args.page - 1) * _CATALOG_PAGE_SIZE
        items = [
            _catalog_summary(row) for row in rows[start : start + _CATALOG_PAGE_SIZE]
        ]

        total_pages = (total + _CATALOG_PAGE_SIZE - 1) // _CATALOG_PAGE_SIZE
        result = {
            "items": items,
            "total": total,
            "page": args.page,
            "total_pages": total_pages,
            "truncated": len(items) < total,
        }
        if result["truncated"] and not query:
            result["next_action"] = _CATALOG_BROWSE_NEXT_ACTION
        elif total > 1:
            result["next_action"] = _CATALOG_NEXT_ACTION
        return result

    async def _list(
        self,
        api: httpx.AsyncClient,
        path: str,
        fields: str,
        filters: Optional[dict] = None,
    ) -> dict:
        data = await self._read(api, path, params={"perPage": 5, **(filters or {})})
        return {
            "total": data["pagination"]["total"],
            "items": [_project(row, fields) for row in data["items"]],
        }

    async def _pages(
        self, api, path, page_size, filters=None, *, all_pages=False
    ) -> dict:
        params = {"perPage": page_size, **(filters or {})}
        data = await self._read(api, path, params=params)
        items = data["items"]
        total = data["pagination"]["total"]
        if all_pages and len(items) < total:
            for page in range(2, data["pagination"]["totalPage"] + 1):
                next_page = await self._read(api, path, params={**params, "page": page})
                items.extend(next_page["items"])
        return {"items": items, "total": total}

    async def _deployable_clusters(self, api) -> list[dict]:
        data = await self._pages(
            api,
            "/clusters",
            50,
            {"mine": "true", "gpu_instance_enabled": "false"},
            all_pages=True,
        )
        return [
            _project(row, "id name state provider workers ready_workers gpus")
            for row in data["items"]
        ]

    async def _deployable_cluster_ids(self, api) -> set[int]:
        return {row["id"] for row in await self._deployable_clusters(api)}

    async def _resources(self, api: httpx.AsyncClient, args: _Resources) -> dict:
        if args.cluster_id is not None:
            cluster = await self._read(api, f"/clusters/{args.cluster_id}")
            clusters = {"items": [{**cluster, "id": args.cluster_id}], "total": 1}
        else:
            filters = (
                {"mine": "true", "gpu_instance_enabled": "false"}
                if args.deployable_only
                else {}
            )
            clusters = await self._pages(api, "/clusters", 50, filters)
        if args.deployable_only and args.cluster_id is None:
            deployable = {item["id"] for item in clusters["items"]}
        else:
            deployable = await self._deployable_cluster_ids(api)
        clusters["items"] = [
            {
                **_project(row, "id name state provider workers ready_workers gpus"),
                "deployable": row["id"] in deployable,
            }
            for row in clusters["items"]
            if not args.deployable_only or row["id"] in deployable
        ]
        scoped = args.cluster_id is not None
        filters = {"cluster_id": args.cluster_id} if scoped else {}
        if args.deployable_only and not clusters["items"]:
            empty = {"total": 0, "items": []}
            return {"clusters": empty, "workers": empty, "gpus": empty}
        if args.deployable_only and clusters["total"] == 1:
            filters = {"cluster_id": clusters["items"][0]["id"]}
        workers = await self._pages(
            api, "/workers", 100 if scoped else 50, filters, all_pages=scoped
        )
        if args.deployable_only:
            filters = {**filters, "maintenance": "false"}
        gpus = await self._pages(
            api, "/gpu-devices", 200 if scoped else 100, filters, all_pages=scoped
        )
        truncated = any(
            len(page["items"]) < page["total"] for page in (clusters, workers, gpus)
        )
        if args.deployable_only and "cluster_id" not in filters:
            all_clusters = len(clusters["items"]) == clusters["total"]
            for page in (workers, gpus):
                complete = all_clusters and len(page["items"]) == page["total"]
                page["items"] = [
                    row for row in page["items"] if row.get("cluster_id") in deployable
                ]
                page["total"] = len(page["items"]) if complete else None
        workers["items"] = [_worker_summary(row) for row in workers["items"]]
        gpus["items"] = [_gpu_summary(row) for row in gpus["items"]]
        result = {"clusters": clusters, "workers": workers, "gpus": gpus}
        if truncated:
            result.update(
                truncated=True,
                hint="Specify cluster_id to read the full worker and GPU inventory.",
            )
        return result

    async def _catalog_rows(self, api, model_set_id, cluster_id):
        return await self._pages(
            api,
            f"/model-sets/{model_set_id}/specs",
            50,
            {"cluster_id": cluster_id} if cluster_id is not None else {},
            all_pages=True,
        )

    async def _find_model_sources(self, api, query, model_set_id=None):
        if model_set_id is not None:
            catalog = {"items": [{"id": model_set_id}], "total": 1}
        elif query.startswith("/"):
            catalog = {"items": [], "total": 0}
        else:
            search = query.rstrip("/").rsplit("/", 1)[-1][:80]
            catalog = await self._pages(api, "/model-sets", 5, {"search": search})
            catalog["items"] = [
                _project(row, "id name") for row in catalog["items"] if row.get("id")
            ]
        if _tool_permission_error(self.ctx, "get_model_files"):
            return catalog, None
        files = await self._read_tool(api, "get_model_files", _ModelFiles(search=query))
        return catalog, files

    async def _inspect_cluster_context(self, api, args: _ClusterContext) -> dict:
        # mine=true lists manageable clusters, not every visible cluster.
        can_deploy = _can_use_provider(self.ctx)
        clusters = await self._deployable_clusters(api) if can_deploy else []
        target = args.cluster_id
        if target is None and len(clusters) == 1:
            target = clusters[0]["id"]
        if target is not None:
            await self._read(api, f"/clusters/{target}")
            clusters = [cluster for cluster in clusters if cluster["id"] == target]
        for cluster in clusters:
            rows = await self._pages(
                api,
                "/gpu-devices",
                200,
                {"cluster_id": cluster["id"], "maintenance": "false"},
                all_pages=True,
            )
            cluster["gpu_inventory"] = _group_gpus(rows["items"])
        result = {"clusters": clusters, "target_cluster_id": target}
        if not can_deploy:
            result["hint"] = "Use get_resources to list visible clusters and GPUs."
        if target is not None:
            result["backends"] = (
                await self._inference_backends(
                    api, _BackendLookup(cluster_id=target), recent=5
                )
            )["items"]
        if args.model_query:
            catalog, files = await self._find_model_sources(api, args.model_query)
            if target is not None:
                for entry in catalog["items"]:
                    specs = await self._catalog_specs(
                        api, _CatalogSpecs(cluster_id=target, model_set_id=entry["id"])
                    )
                    entry["specs"] = specs["items"][:5]
                    entry["specs_total"] = specs["total"]
            result["catalog"] = catalog["items"]
            if files is not None:
                result["model_files"] = files
            if catalog["total"] > 1:
                result["next_action"] = _CATALOG_NEXT_ACTION
        if args.include_pd and target is not None:
            result["pd"] = await self._inspect_pd_context(
                api, target, result["backends"]
            )
        return result

    async def _inspect_pd_context(self, api, cluster_id, backends):
        resolutions = {}
        by_engine = {}
        for backend in backends:
            name = canonical_builtin_backend_name(backend["backend_name"])
            engine = backend.get("backend_family") or name
            if engine not in (BackendEnum.VLLM, BackendEnum.SGLANG, BackendEnum.CUSTOM):
                continue
            if engine not in by_engine:
                resolved = await self._resolve_pd(api, cluster_id, engine)
                by_engine[engine] = {
                    **_project(
                        resolved, "mode vendor candidate_vendors unresolved_reason"
                    ),
                    "compatible_modes": [
                        option["name"]
                        for option in resolved["options"]
                        if option["eligible"]
                    ],
                }
            resolutions[name] = by_engine[engine]
        topology = await self._cluster_topology(api, cluster_id)
        return {
            "resolutions": resolutions,
            "gather_layers": topology["layers"],
            "node_layer": NODE_LAYER,
        }

    async def _catalog_specs(self, api, args):
        data = await self._catalog_rows(api, args.model_set_id, args.cluster_id)
        if args.cluster_id is None:
            data["hint"] = (
                "Query again with the target cluster_id before using spec_index."
            )
        data["items"] = [
            {
                **_project(
                    row,
                    "name mode backend backend_version source huggingface_repo_id "
                    "model_scope_model_id huggingface_filename model_scope_file_path "
                    "quantization gpu_filters categories",
                ),
                "spec_index": index,
                "name": row.get("name"),
                "backend_parameters": redact_parameters(
                    row.get("backend_parameters") or [], self._secrets(row)
                ),
                "env_keys": sorted(row.get("env") or {}),
            }
            for index, row in enumerate(data["items"])
        ]
        return data

    async def _pd_modes(self, api, args):
        engine = canonical_builtin_backend_name(args.backend)
        resolution = await self._resolve_pd(api, args.cluster_id, engine, args.vendor)
        catalog = await self._read(api, "/pd-modes", params={"perPage": -1})
        resolved_mode = resolution.get("mode")
        related = {
            option["name"]
            for option in resolution.get("options") or []
            if (
                option.get("ineligible_code") != "backend_mismatch"
                if args.backend
                else option["eligible"]
            )
        }
        modes = []
        for row in catalog["items"]:
            backends = {name.casefold() for name in row.get("backends") or []}
            if (
                (args.backend or resolved_mode)
                and row["name"] not in related
                and row["name"] != resolved_mode
                and row["name"] != PDModeEnum.CUSTOM
                and (not engine or engine.casefold() not in backends)
            ):
                continue
            mode = _project(row, "name backends")
            router = (
                PDRouter.model_validate(row["router"]) if row.get("router") else None
            )
            mode["has_managed_router"] = (
                router is not None
                and router.protocol != PDRouterProtocolEnum.USER_PROVIDED
            )
            if router is not None:
                mode.update(
                    router_protocol=router.protocol.value,
                    membership_update=router.membership_update.value,
                    tunable_args=[
                        _project(
                            arg.model_dump(), "flag default options value_type min max"
                        )
                        for arg in router.tunable_args
                    ],
                    platform_owned_flags=router.platform_owned_flags,
                )
            modes.append(mode)
        if (args.backend or resolved_mode) and "options" in resolution:
            names = {mode["name"] for mode in modes}
            resolution["options"] = [
                option for option in resolution["options"] if option["name"] in names
            ]
        return {**resolution, "modes": modes}

    async def _resolve_pd(self, api, cluster_id, backend, vendor=None):
        args = _PDResolution(cluster_id=cluster_id, backend=backend, vendor=vendor)
        return await self._read(
            api, "/pd-modes/resolve", params=args.model_dump(exclude_none=True)
        )

    async def _backend_families(self, api, cluster_id, names):
        """Read independent declarations from the caller's visible catalog."""
        independent = {name for name in names if name and not is_built_in_backend(name)}
        if not independent:
            return {}
        catalog = await self._inference_backends(
            api, _BackendLookup(cluster_id=cluster_id)
        )
        return {
            row["backend_name"]: row["backend_family"]
            for row in catalog["items"]
            if row["backend_name"] in independent and row.get("backend_family")
        }

    async def _inference_backends(self, api, args, *, recent=None):
        data = await self._read(
            api,
            "/inference-backends/list",
            params=args.model_dump(include={"cluster_id"}, exclude_none=True),
        )
        items = []
        for row in data["items"]:
            if (
                args.backend_name
                and row["backend_name"].casefold() != args.backend_name.casefold()
            ):
                continue
            backend = _project(
                row,
                "backend_name backend_family is_built_in backend_source default_version enabled",
            )
            versions = [
                v["version"]
                for v in row.get("versions") or []
                if not v.get("is_deprecated")
            ]
            default = backend.get("default_version")
            limit = (15 if args.backend_name else 8) if recent is None else recent
            backend["versions"] = (
                [
                    default,
                    *[version for version in versions if version != default][
                        : limit - (recent is None)
                    ],
                ]
                if default
                else versions[:limit]
            )
            items.append(backend)
        return {"items": items}

    async def _cluster_topology(self, api, cluster_id):
        data = await self._read(api, f"/clusters/{cluster_id}/topology")
        layers = [
            _project(layer, "id name active domains classified unclassified")
            for layer in data["layers"]
            if layer["active"] and not layer.get("disabled")
        ]
        domains = []
        pending = list((data.get("tree") or {}).get("children", []))
        while pending and len(domains) < 100:
            domain = pending.pop()
            domains.append(
                _project(domain, "layer name workers gpus free_gpus unclassified")
            )
            pending.extend(domain.get("children", []))
        return {
            "layers": layers,
            "domains": domains,
            "truncated": bool(pending),
            "hint": "The built-in node layer is always available.",
        }

    async def _cache_service_summaries(self, api, args):
        services = await self._list(
            api,
            "/cache-services",
            "id name cluster_id provider_name state ready_instances",
            {"perPage": 20, **args.model_dump(exclude_none=True)},
        )
        for service in services["items"]:
            if "ready_instances" in service:
                continue
            instances = await self._read(
                api, f'/cache-services/{service["id"]}/instances'
            )
            service["ready_instances"] = sum(
                row["state"] == CacheServiceStateEnum.RUNNING
                for row in instances["items"]
            )
        return services

    async def _deployments(
        self,
        api: httpx.AsyncClient,
        model_id: Optional[int],
        search: Optional[str] = None,
    ) -> dict:
        model_ids = None
        if model_id is None:
            models = await self._pages(
                api, "/models", 50, {"search": search} if search else None
            )
            if len(models["items"]) < models["total"]:
                models["truncated"] = True
            if search:
                model_ids = [row["id"] for row in models["items"]]
            rows = models["items"]
            models["items"] = [self._model_status(row) for row in rows]
        else:
            rows = [await self._read(api, f"/models/{model_id}")]
            models = self._model_status(rows[0])
        return {
            "models": models,
            "instances": await self._deployment_instances(
                api, model_id, models=rows, model_ids=model_ids
            ),
        }

    def _model_status(self, row: dict) -> dict:
        result = _project(
            row,
            "id name cluster_id state state_message replicas ready_replicas backend "
            "huggingface_repo_id role_status degradations roles disaggregation",
        )
        if result.get("roles"):
            result["roles"] = [
                _project(role, "name replicas backend backend_version")
                for role in result["roles"]
            ]
        assistant_diagnosis.redact_status(result, self._secrets(row))
        return result

    async def _deployment_instances(
        self,
        api: httpx.AsyncClient,
        model_id: Optional[int],
        *,
        models: list[dict],
        model_ids: Optional[list[int]] = None,
    ) -> dict:
        page_size = 100
        instances = {"items": [], "total": 0}
        for target in [model_id] if model_ids is None else model_ids:
            params = {"perPage": page_size}
            if target is not None:
                params["model_id"] = target
            data = await self._list(
                api,
                "/model-instances",
                "id name model_id role state worker_id state_message download_progress",
                params,
            )
            remaining = page_size - len(instances["items"])
            instances["items"].extend(data["items"][:remaining])
            instances["total"] += data["total"]
        if len(instances["items"]) < instances["total"]:
            instances["truncated"] = True
        secrets = {model["id"]: self._secrets(model) for model in models}
        status = []
        for item in instances["items"]:
            parent = item.get("model_id")
            if parent not in secrets:
                # The unfiltered instance page may include models outside this page.
                item.pop("state_message", None)
            assistant_diagnosis.redact_status(item, secrets.get(parent, ()))
            if not item.get("state"):
                continue
            role = f', {item["role"]}' if item.get("role") else ""
            detail = f'{item["name"]} (#{item["id"]}{role}): {item["state"]}'
            if item.get("state_message"):
                detail += f' · {item["state_message"]}'
            status.append(detail)
        if status:
            self.sources["/model-instances"].summary = "\n".join(status)[:1200]
        return instances

"""Deployment recipes: per-model launch configurations.

A recipe is one model; each of its variants is one configuration for one
checkpoint. Variants come from two places:

- the model catalog, whose specs each become a variant that declares its
  hardware as GPU filters (vendor, compute capability);
- vLLM recipes and the SGLang cookbook, imported by ``hack/import_recipes.py``
  into ``gpustack/assets/model-recipes.yaml``, whose variants were each rendered
  upstream for one card, card count and parallelism strategy, kept with the
  numbers upstream chose.

A catalog model's recipe carries both kinds; a model only upstream has a recipe
of its own.
"""

import re
from datetime import date
from enum import Enum
from typing import Annotated, Any, ClassVar, Dict, List, Literal, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    create_model,
    field_validator,
    model_validator,
)

from gpustack.schemas.common import ListParams
from gpustack.schemas.gpu_filters import GPUFilters
from gpustack.schemas.model_sets import ModelSpec, SizeUnit
from gpustack.schemas.models import (
    BackendEnum,
    ModelSource,
    RoleDefaultSuppressions,
    RoleNameEnum,
    RoleResources,
    SourceEnum,
)
from gpustack.schemas.source import validate_icon


class RecipeVerificationEnum(str, Enum):
    """Who has run a variant on its hardware.

    ``gpustack-verified`` marks the official catalog's specs; a catalog from a
    custom source is ``custom-provided``, since GPUStack has not run it.
    """

    UPSTREAM_VERIFIED = "upstream-verified"
    UPSTREAM_SUPPORTED = "upstream-supported"
    UPSTREAM_PROVIDED = "upstream-provided"
    GPUSTACK_VERIFIED = "gpustack-verified"
    CUSTOM_PROVIDED = "custom-provided"


class RecipeFitEnum(str, Enum):
    """How a variant fits a cluster, judged on its hardware alone.

    - ``matched``: deployable, and the cluster meets the hardware the variant
      declares: a worker with the card and the card count it was written for,
      or a card passing its GPU filters. A variant declaring none meets it.
    - ``compatible``: deployable, on hardware the variant does not declare.
    - ``incompatible``: not deployable on this cluster.
    """

    MATCHED = "matched"
    COMPATIBLE = "compatible"
    INCOMPATIBLE = "incompatible"


class RecipeMatchedByEnum(str, Enum):
    REPO_ID = "repo_id"
    FINGERPRINT = "fingerprint"


class RecipeHardware(BaseModel):
    """The card a variant was written for, how many of them one replica takes
    on one worker, and over how many workers."""

    # The upstream id, e.g. ``h200``.
    id: str
    label: str
    # A GPU vendor as workers report it: nvidia, amd, ascend, thead.
    vendor: str
    # The Ascend CANN variant (``910b``, ``a3``, ``950``) the card is.
    vendor_variant: Optional[str] = None
    # Globs over the device name, any one matching; none matches every card
    # of the vendor.
    gpu_names: List[str] = Field(default_factory=list)
    gpu_count: int = Field(default=1, ge=1)
    # Workers one replica spans, each with ``gpu_count`` of the cards; more
    # than one deploys it distributed across workers.
    worker_count: int = Field(default=1, ge=1)
    # One card's memory, for display.
    memory_gb: Optional[int] = None


_SECRET = re.compile(
    r"(?:^|[_-])(?:token|api[_-]?key|secret|password|passwd|private[_-]?key|credentials?|authorization|access[_-]?key)(?:$|[_-])",
    re.I,
)


def public_env(env: Dict[str, str]) -> Dict[str, str]:
    """Filter credentials before a catalog spec becomes a shared recipe."""
    return {key: value for key, value in env.items() if not _SECRET.search(key)}


class RecipeEnvironment(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)
    env: Dict[str, str] = Field(default_factory=dict)

    @field_validator("env")
    @classmethod
    def _public_env(cls, env: Dict[str, str]) -> Dict[str, str]:
        if public_env(env) != env:
            raise ValueError("Set credentials on the deployment, outside the recipe.")
        return env


class RecipeFeatureMode(RecipeEnvironment):
    """One way a feature can be on, e.g. the draft method of speculative
    decoding; enabling the feature in it adds its own arguments and env."""

    name: str
    label: str = ""
    description: str = ""
    args: List[str] = Field(default_factory=list)


class RecipeFeature(RecipeEnvironment):
    """An optional part of a configuration, toggled at deploy time."""

    # Unique per backend; what a variant's ``features`` names.
    name: str
    backend: str
    description: str = ""
    # Whether it starts on where a variant names no defaults of its own.
    default: bool = True
    # Added to the variant's parameters and env while the feature is on.
    args: List[str] = Field(default_factory=list)
    # Further ways it can be on; one is picked while it is.
    modes: List[RecipeFeatureMode] = Field(default_factory=list)
    # The mode it starts in where a variant names none.
    default_mode: Optional[str] = None
    # Its arguments name another repository, which the backend downloads
    # itself rather than through GPUStack.
    requires_hf_access: bool = False


RecipeContributor = Annotated[
    str,
    Field(
        max_length=39,
        pattern=r"^[a-zA-Z0-9]+(-[a-zA-Z0-9]+)*$",
        description="GitHub login of the community contributor, without the @ prefix.",
    ),
]


class RecipeOrigin(BaseModel):
    """Where a variant was taken from, for attribution and a link back."""

    # vllm-recipes, sgl-cookbook, or a catalog's own.
    source: str
    url: Optional[str] = None
    # Community submissions can be published without a name or identifying link.
    community: bool = False
    contributor: Optional[RecipeContributor] = None
    # Only set when materializing an owned custom row.
    custom_recipe_id: Optional[int] = None
    revision: Optional[int] = None
    owner_principal_id: Optional[int] = None
    # The upstream commit it was synced at.
    ref: Optional[str] = None
    # The upstream's own names of what it was written for.
    hardware: Optional[str] = None
    strategy: Optional[str] = None
    variant: Optional[str] = None


ENCODER_ROLE = RoleNameEnum.ENCODER.value
ROUTER_ROLE = RoleNameEnum.ROUTER.value
CONDUCTOR_ROLE = RoleNameEnum.KV_CONDUCTOR.value
CPU_ROLES = (ROUTER_ROLE, CONDUCTOR_ROLE)


class RecipeLocalCache(BaseModel):
    """Per-engine cache sizing. A shared service ID belongs to one cluster."""

    model_config = ConfigDict(extra="forbid")
    enabled: bool = False
    mode: Literal["local"] = "local"
    ram_ratio: Optional[float] = Field(default=None, gt=0, allow_inf_nan=False)
    ram_size: Optional[int] = Field(default=None, gt=0)
    chunk_size: Optional[int] = Field(default=None, gt=0)


class RecipeRole(RecipeEnvironment):
    """Portable settings for one engine or a managed CPU service."""

    name: str
    # Counts describe hardware fit, never a placement on a particular cluster.
    gpu_count: int = Field(default=1, ge=1)
    worker_count: int = Field(default=1, ge=1)
    replicas: int = Field(default=1, ge=1)
    backend: Optional[str] = None
    backend_version: Optional[str] = None
    image_name: Optional[str] = None
    run_command: Optional[str] = None
    backend_parameters: List[str] = Field(default_factory=list)
    default_suppressions: Optional[RoleDefaultSuppressions] = None
    resources: Optional[RoleResources] = None
    extended_kv_cache: Optional[RecipeLocalCache] = None


class RecipeDisaggregation(BaseModel):
    """Portable deployment intent. The target cluster resolves the launch plan."""

    mode: str
    topology: Literal["pd", "epd"] = "pd"
    features: List[str] = Field(default_factory=list)
    vendor: Optional[str] = None
    readiness: Literal["any_per_role", "all"] = "any_per_role"
    kv_load_failure_policy: Literal["fail", "recompute"] = "fail"
    roles: List[RecipeRole] = Field(default_factory=list)

    @property
    def members(self) -> List[RecipeRole]:
        """Only engine roles contribute to accelerator and worker demand."""
        return [r for r in self.roles if r.name not in CPU_ROLES]

    @property
    def router(self) -> Optional[RecipeRole]:
        return next((r for r in self.roles if r.name == ROUTER_ROLE), None)


# Only deployment options may be applied to an existing form. Model identity,
# ownership, routing and cluster placement remain the caller's.
_DEPLOYMENT_FIELDS = (
    "categories",
    "meta",
    "description",
    "replicas",
    "placement_strategy",
    "cpu_offloading",
    "distributed_inference_across_workers",
    "worker_selector",
    "gpu_selector",
    "gpu_type_selector",
    "image_name",
    "run_command",
    "native_anthropic_api",
    "restart_on_error",
    "distributable",
    "extended_kv_cache",
    "speculative_config",
    "scaling_schedule",
    "generic_proxy",
    "lora_list",
    "huggingface_filename",
    "model_scope_file_path",
    "gather",
)
RecipeDeployment = create_model(
    "RecipeDeployment",
    __config__=ConfigDict(extra="forbid"),
    **{
        name: (ModelSpec.model_fields[name].rebuild_annotation(), None)
        for name in _DEPLOYMENT_FIELDS
    },
)


class RecipeVariant(RecipeEnvironment):
    """One deployable configuration: a checkpoint, on a backend, laid out one
    way on the hardware it was written for."""

    # Unique within the recipe.
    name: str = Field(pattern=r"\S")
    backend: str
    # A pip-style specifier, e.g. ">=0.31.0"; None accepts any version.
    backend_version: Optional[str] = None
    # The checkpoint, on the hub ``source`` names; for one known by a local
    # copy alone, the directory holding it on the server or a worker.
    repo_id: str
    source: SourceEnum = SourceEnum.HUGGING_FACE
    # The precision shown, e.g. ``fp8``.
    quantization: Optional[str] = None
    # How the checkpoint's weights are stored, read off its ``config.json``;
    # narrows the variants offered for a model identified by fingerprint.
    quantization_key: Optional[str] = None
    # The checkpoint's name where it is more than its precision.
    label: str = ""
    description: str = ""
    # The memory the checkpoint needs, upstream's estimate.
    vram_gb: Optional[int] = None
    # What it is tuned for: latency, throughput, balanced, or a catalog
    # spec's mode (standard, ...).
    mode: Optional[str] = None
    # How it lays the model out, e.g. ``single_node_tp``; described once in
    # the recipe's ``strategies``.
    strategy: Optional[str] = None
    strategy_label: Optional[str] = None
    # The strategy as a name shows it, e.g. ``DEP``; None for one, like
    # SGLang's tuning presets, its mode already names.
    strategy_short: Optional[str] = None
    # The name it is shown by, in English: its checkpoint, hardware, backend,
    # mode and strategy, e.g. "DeepSeek-R1 · H200×8 · vLLM ·
    # Throughput-oriented · DEP"; for a configuration of one's own, its
    # checkpoint, hardware and backend, then its ``name``. Set when the
    # recipes are indexed; the UI writes the same parts in the viewer's
    # language.
    title: str = ""
    # The checkpoint's publisher, shown after its name, e.g. "Kimi-K2.6-NVFP4
    # (RedHatAI)", when another of the recipe's configurations is otherwise
    # named alike and published by someone else.
    title_publisher: Optional[str] = None
    # What else tells it apart from another of its recipe's configurations
    # the parts alone would name alike, e.g. the upstream's name for it; the
    # title's last part.
    title_qualifier: Optional[str] = None
    # What the variant was written for: one card and count (upstream), or GPU
    # filters (catalog). Neither means any hardware. A disaggregated variant's
    # hardware covers all engine roles.
    hardware: Optional[RecipeHardware] = None
    gpu_filters: Optional[GPUFilters] = None
    backend_parameters: List[str] = Field(default_factory=list)
    # Engine roles add their own parameters to the shared launch settings.
    disaggregation: Optional[RecipeDisaggregation] = None
    # Further deployment fields a catalog spec sets, e.g. ``image_name`` or
    # ``speculative_config``, applied as they are.
    deployment: Dict[str, Any] = Field(default_factory=dict)
    # The recipe's features (of this backend) the variant can turn on, and
    # the ones on in the command it was written with. None names none of its
    # own: the recipe fills in its features that are on by default, so a
    # stored variant keeps an empty list it was given.
    features: List[str] = Field(default_factory=list)
    default_features: Optional[List[str]] = None
    # Feature -> the mode it was on in, in that command; ahead of the
    # feature's own ``default_mode``.
    default_modes: Dict[str, str] = Field(default_factory=dict)
    requires_hf_access: bool = False
    # Who has run it as written: GPUStack, the upstream, or nobody yet.
    verification: RecipeVerificationEnum = RecipeVerificationEnum.UPSTREAM_PROVIDED
    origin: RecipeOrigin

    @field_validator(
        "deployment", mode="before", json_schema_input_type=RecipeDeployment
    )
    @classmethod
    def _deployment(cls, value: Dict[str, Any]) -> Dict[str, Any]:
        return RecipeDeployment.model_validate(value).model_dump(
            mode="json", exclude_unset=True
        )

    @model_validator(mode="after")
    def _validate_custom_backend(self) -> "RecipeVariant":
        if self.backend == BackendEnum.CUSTOM.value:
            image_name = (self.deployment.get("image_name") or "").strip()
            run_command = (self.deployment.get("run_command") or "").strip()
            if not image_name:
                raise ValueError("Custom backend requires image_name in deployment.")
            if not run_command:
                raise ValueError("Custom backend requires run_command in deployment.")
        return self

    def model_source(self) -> ModelSource:
        if self.source == SourceEnum.MODEL_SCOPE:
            return ModelSource(source=self.source, model_scope_model_id=self.repo_id)
        if self.source == SourceEnum.LOCAL_PATH:
            return ModelSource(source=self.source, local_path=self.repo_id)
        return ModelSource(source=self.source, huggingface_repo_id=self.repo_id)


class RecipeNote(BaseModel):
    title: str = ""
    body: str = ""
    # Hardware ids the note applies to; empty applies to all.
    hardware: List[str] = Field(default_factory=list)
    backend: Optional[str] = None


class RecipeUpstream(BaseModel):
    source: str
    url: str


class RecipeModel(BaseModel):
    """A checkpoint a recipe was written for."""

    repo_id: str
    # Original weights of this quantization, never a fine-tuning ancestor.
    base_repo_id: Optional[str] = None
    # A directory on the server or a worker holding it, read for its
    # ``config.json`` in place of the hub, which an offline cluster cannot
    # reach. Set on a custom recipe's checkpoint by an admin, and on one known
    # by its local copy alone, whose ``repo_id`` it is.
    local_path: Optional[str] = None
    # ``model_fingerprint`` of its ``config.json``: what identifies a local
    # copy, a fine-tune or another's quantization of it as this model.
    fingerprint: Optional[str] = None
    quantization_key: Optional[str] = None

    model_config = ConfigDict(protected_namespaces=())


class Recipe(BaseModel):
    """How to deploy one model: its checkpoints and the configurations
    written for them."""

    model_config = ConfigDict(hide_input_in_errors=True)

    # Local checkpoints have no hub of their own. Only the serving catalog
    # determines where their draft models come from, never imported YAML.
    _catalog_on_modelscope: bool = PrivateAttr(default=False)

    # The model's repository, e.g. ``Qwen/Qwen3-8B``; unique in a document.
    name: str
    title: str
    # Configurations for any model: none names a checkpoint, and what one
    # deploys is the model the deployment names.
    generic: bool = False
    provider: str = ""
    description: str = ""
    categories: List[str] = Field(default_factory=list)
    # When the sync first imported it, and when its repository was created.
    first_synced_at: Optional[date] = None
    model_created_at: Optional[date] = None
    # The pages it was taken from, for attribution.
    upstream: List[RecipeUpstream] = Field(default_factory=list)
    # What a catalog card shows for a model only upstream recipes cover.
    icon: Optional[str] = None
    home: Optional[str] = None
    licenses: List[str] = Field(default_factory=list)
    size: Optional[float] = None
    activated_size: Optional[float] = None
    size_unit: Optional[SizeUnit] = None
    capabilities: List[str] = Field(default_factory=list)
    # Every checkpoint its variants deploy, matched against the model a
    # deployment names.
    models: List[RecipeModel] = Field(default_factory=list)
    # Hugging Face repository -> its id on ModelScope, for each repository the
    # recipe deploys or downloads that ModelScope has.
    modelscope_ids: Dict[str, str] = Field(default_factory=dict)
    # Optional parts of its variants, toggled at deploy time.
    features: List[RecipeFeature] = Field(default_factory=list)
    notes: List[RecipeNote] = Field(default_factory=list)
    # Strategy id -> what it does, for the variants' strategies.
    strategies: Dict[str, str] = Field(default_factory=dict)
    variants: List[RecipeVariant] = Field(default_factory=list)

    @field_validator("icon")
    @classmethod
    def _safe_icon(cls, icon: Optional[str]) -> Optional[str]:
        """An icon is shown as an image; one that can carry script is refused."""
        return validate_icon(icon)

    @model_validator(mode="after")
    def _feature_defaults(self) -> "Recipe":
        """A variant naming no default features of its own starts with those
        of its features that are on by default. One naming them, even as
        none, keeps its own."""
        on = {(f.backend, f.name) for f in self.features if f.default}
        for variant in self.variants:
            if variant.default_features is None:
                variant.default_features = [
                    name for name in variant.features if (variant.backend, name) in on
                ]
        return self


class RecipeDocument(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)
    schema_version: Literal[1] = 1
    synced_at: Optional[date] = None
    recipes: List[Recipe]

    @model_validator(mode="after")
    def _validate_entries(self) -> "RecipeDocument":
        names = set()
        for recipe in self.recipes:
            if not recipe.name.strip() or recipe.name in names:
                raise ValueError("Recipe names must be nonempty and unique.")
            names.add(recipe.name)
            if len({v.name for v in recipe.variants}) != len(recipe.variants):
                raise ValueError(f"{recipe.name}: duplicate configuration name.")
            if any(v.origin.custom_recipe_id is not None for v in recipe.variants):
                raise ValueError("A recipe source cannot name a custom row.")
        return self


# --- API ----------------------------------------------------------------------


class RecipeSummary(BaseModel):
    id: str
    name: str
    title: str
    icon: Optional[str] = None
    provider: str = ""
    description: str = ""
    categories: List[str] = Field(default_factory=list)
    backends: List[str] = Field(default_factory=list)
    vendors: List[str] = Field(default_factory=list)
    quantizations: List[str] = Field(default_factory=list)
    upstream: List[RecipeUpstream] = Field(default_factory=list)
    # Where its configurations come from, as their ``origin.source``: the
    # catalog, an upstream, or the UI.
    sources: List[str] = Field(default_factory=list)
    variant_count: int = 0
    model_created_at: Optional[date] = None


class RecipeSummaries(BaseModel):
    items: List[RecipeSummary] = Field(default_factory=list)


class RecipeVariantListParams(ListParams):
    sortable_fields: ClassVar[List[str]] = [
        "title",
        "model",
        "backend_version",
        "source",
    ]


class RecipeVariantRow(BaseModel):
    """One configuration, with the recipe it belongs to, for listing every
    configuration flat."""

    recipe_id: str
    recipe_name: str
    recipe_title: str
    icon: Optional[str] = None
    # A configuration for any model.
    generic: bool = False
    variant: RecipeVariant


class RecipeHardwareOption(BaseModel):
    """One GPU model declared by recipes visible to the caller."""

    label: str
    vendor: str
    count: int = 0


class RecipeHardwareOptions(BaseModel):
    items: List[RecipeHardwareOption] = Field(default_factory=list)


class RecipePublic(Recipe):
    id: str
    revision: str


class RecipeIdentifyRequest(ModelSource):
    cluster_id: Optional[int] = None


class RecipeMatch(BaseModel):
    recipe: RecipeSummary
    matched_by: RecipeMatchedByEnum
    # The variants written for this checkpoint: the same repository, or the
    # same quantization when matched by fingerprint.
    variants: List[str] = Field(default_factory=list)


class RecipeIdentifyResponse(BaseModel):
    matches: List[RecipeMatch] = Field(default_factory=list)
    quantization_key: Optional[str] = None


class RecipeSourceRequest(BaseModel):
    """The model a deployment form already names, if any.

    Without one (deploying from the catalog), each variant is judged and
    rendered with its own checkpoint.
    """

    source: Optional[SourceEnum] = None
    huggingface_repo_id: Optional[str] = None
    huggingface_filename: Optional[str] = None
    model_scope_model_id: Optional[str] = None
    model_scope_file_path: Optional[str] = None
    local_path: Optional[str] = None
    cluster_id: Optional[int] = None

    @model_validator(mode="after")
    def _validate_source(self) -> "RecipeSourceRequest":
        self.model_source()
        return self

    def model_source(self) -> Optional[ModelSource]:
        if self.source is None:
            return None
        return ModelSource(
            **self.model_dump(include=set(ModelSource.model_fields), exclude_none=True)
        )


class RecipeEvaluateRequest(RecipeSourceRequest):
    # Evaluate this backend's variants; without it, only rank the backends,
    # unless ``quick``: then every backend's variants are judged.
    backend: Optional[str] = None
    variants: Optional[List[str]] = None
    # Judge the variants by hardware, version and size alone, unscheduled.
    quick: bool = False


class RecipeVariantFit(BaseModel):
    name: str
    fit: RecipeFitEnum
    backend_version: Optional[str] = None
    # The vendors the variant is limited to, when the cluster has none of
    # their cards: why it does not fit.
    missing_vendors: List[str] = Field(default_factory=list)
    # The version specifier ("" for any) no backend version on the cluster
    # satisfies, when that is why the variant does not fit.
    missing_version: Optional[str] = None
    # The GPU memory upstream sizes the variant at, and the most the workers
    # it spans have (one, unless it spans several), in GB, when that is why it
    # does not fit.
    required_vram_gb: Optional[int] = None
    available_vram_gb: Optional[int] = None
    # The workers the variant spans, and how many have cards of its vendor,
    # when the cluster has too few: why it does not fit.
    required_workers: Optional[int] = None
    available_workers: Optional[int] = None
    # The cards of its vendors it takes on each of those workers.
    gpus_per_worker: Optional[int] = None
    # The repositories it makes the backend download that ModelScope has no
    # copy of, when it deploys from ModelScope.
    missing_modelscope: List[str] = Field(default_factory=list)
    messages: List[str] = Field(default_factory=list)


class RecipeBackendFit(BaseModel):
    backend: str
    fit: RecipeFitEnum
    variant_count: int = 0


class RecipeEvaluateResponse(BaseModel):
    backends: List[RecipeBackendFit] = Field(default_factory=list)
    variants: List[RecipeVariantFit] = Field(default_factory=list)


class RecipeFeatureChoice(BaseModel):
    enabled: bool
    mode: Optional[str] = None


class RecipeRenderRequest(RecipeSourceRequest):
    revision: Optional[str] = None
    variant: str
    # Feature name -> choice; a feature left out takes the variant's default.
    features: Dict[str, RecipeFeatureChoice] = Field(default_factory=dict)


class RecipeRenderResponse(BaseModel):
    # The requested checkpoint, or the variant's own for a catalog deployment.
    model_source: ModelSource
    quantization: Optional[str] = None
    backend: str
    backend_version: Optional[str] = None
    backend_parameters: List[str] = Field(default_factory=list)
    env: Dict[str, str] = Field(default_factory=dict)
    categories: List[str] = Field(default_factory=list)
    # None leaves it to the backend's default.
    distributed_inference_across_workers: Optional[bool] = None
    # Further deployment fields the variant sets, see RecipeVariant.deployment.
    fields: Dict[str, Any] = Field(default_factory=dict)
    # The vendors the variant is limited to, when the cluster has none of
    # their cards.
    missing_vendors: List[str] = Field(default_factory=list)
    # The version specifier ("" for any) no backend version on the cards of
    # the variant's vendors satisfies; the backend version is then left unset.
    missing_version: Optional[str] = None
    # The workers the variant spans, and how many have cards of its vendor,
    # when the cluster has too few.
    required_workers: Optional[int] = None
    available_workers: Optional[int] = None
    # The cards of its vendors it takes on each of those workers.
    gpus_per_worker: Optional[int] = None
    # A chosen feature makes the backend download another model from Hugging
    # Face at startup, which the workers need access to.
    requires_hf_access: bool = False

    model_config = ConfigDict(protected_namespaces=())

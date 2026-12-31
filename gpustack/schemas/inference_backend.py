import logging
import shlex
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional, Tuple

from gpustack_runtime.deployer.__utils__ import compare_versions
from pydantic import (
    BaseModel,
    Field,
    RootModel,
    ValidationInfo,
    field_validator,
)
from sqlalchemy import (
    JSON,
    Column,
    Enum as SAEnum,
    ForeignKey,
    Integer,
    Text,
    UniqueConstraint,
)
from sqlmodel import SQLModel, Field as SQLField
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.server.cache import delete_cache_by_key, evaluation_defaults_revision
from gpustack.mixins import BaseModelMixin
from gpustack.schemas.source import SourceTypeEnum
from gpustack.utils.template import command_variables, deployment_variables, render
from .common import pydantic_column_type, PaginatedList
from .models import (
    BackendEnum,
    BackendSourceEnum,
    Model,
)

logger = logging.getLogger(__name__)

KV_CONDUCTOR_TUNING = {
    '--maintenance-interval-secs': '30',
    '--pending-ttl-secs': '60',
    '--content-ttl-secs': '300',
    '--offload-ttl-secs': '600',
}

SGLANG_ROUTER_FAMILY = 'SGLang Router'
SGLANG_ROUTER_PROGRAMS = ('sgl-router', 'SGLang Model Gateway')

_BUILT_IN_PD_ROUTERS = {
    'vLLM Router': 'Official standalone vLLM Router for compatible P/D and E/P/D recipes.',
    'sgl-router': 'Native SGLang Router from a compatible SGLang Runner.',
    'SGLang Model Gateway': 'SGLang Model Gateway from a compatible SGLang Runner.',
    'MindIE-Motor': 'Managed ARM64 CPU Coordinator for Ascend Mooncake P/D deployments.',
}
_BUILT_IN_PD_ROUTER_NAMES = frozenset(name.casefold() for name in _BUILT_IN_PD_ROUTERS)


def is_built_in_pd_router(backend_name: Optional[str]) -> bool:
    return is_sglang_router_family(backend_name) or bool(
        backend_name and backend_name.casefold() in _BUILT_IN_PD_ROUTER_NAMES
    )


def is_sglang_router_family(backend_name: Optional[str]) -> bool:
    return bool(
        backend_name and backend_name.casefold() == SGLANG_ROUTER_FAMILY.casefold()
    )


class ParameterFormatEnum(str, Enum):
    """Parameter format for backend parameters."""

    SPACE = "space"  # --key value format
    EQUAL = "equal"  # --key=value format


class ContainerEnvConfig(BaseModel):
    """Container environment configuration."""

    user: Optional[int] = None
    group: Optional[int] = None
    shm_size_gib: float = 10.0
    shm_size_explicit: bool = False


class VersionConfig(BaseModel):
    """
    Configuration for a specific version of an inference backend.

    Attributes:
        image_name: Docker image name for this version
        run_command: Command to run the inference server (Optional, uses default if not specified)
        entrypoint: Container entrypoint command that overrides the default image entrypoint. (Optional)
        built_in_frameworks: Only built-in backend will return this field, sourced from gpustack-runner configuration. (Optional)
        custom_framework: User-provided value (upon backend creation) used for deployment and compatibility checks. (Optional)
        env: Environment variables for this version (Optional, merges with default_env)
    """

    image_name: Optional[str] = Field(None)
    run_command: Optional[str] = Field(None)
    entrypoint: Optional[str] = Field(None)
    built_in_frameworks: Optional[List[str]] = Field(None)
    custom_framework: Optional[str] = Field(None)
    env: Optional[Dict[str, str]] = Field(None)
    # Per-version source origin: which managed source produced this version
    # (FILE-yaml / URL / BUILTIN). None for user-added versions and packaged
    # runner-catalog versions the UI renders without a badge.
    source_name: Optional[str] = Field(None)
    source_type: Optional[SourceTypeEnum] = Field(None)


class VersionConfigDict(RootModel[Dict[str, VersionConfig]]):
    """
    Wrapper model for version configs dictionary to enable proper JSON serialization.
    """

    root: Dict[str, VersionConfig] = Field(default_factory=dict)


# Database Models
class InferenceBackendBase(SQLModel):
    """
    Base model for inference backends.

    Attributes:
        backend_name: Name of the backend (e.g., 'SGLang')
        backend_family: Optional engine compatibility declaration for an independent backend
        version_configs: Dictionary mapping version strings to their configurations
        default_version: Default version to use if not specified
        default_backend_param: Default parameters to pass to the backend
        default_run_command: Default command to run the inference server
        default_entrypoint: Default entrypoint to replace for the inference server
        description: Backend description
        health_check_path: Path for health check endpoint
        parameter_format: Parameter format for backend parameters (Optional)
        common_parameters: List of commonly used parameters for UI hints (Optional)

    """

    # Backend name is unique within an Org scope: one Platform-NULL row
    # plus optional one row per Org with the same backend_name (Hybrid
    # model). Composite unique is declared on the table class below.
    backend_name: str = SQLField(index=True)
    backend_family: Optional[BackendEnum] = SQLField(
        default=None,
        sa_column=Column(
            SAEnum(
                BackendEnum,
                native_enum=False,
                values_callable=lambda members: [member.value for member in members],
                length=255,
                validate_strings=True,
            ),
            nullable=True,
        ),
    )
    # Tenant scope. NULL = global (admin-managed). Non-NULL = an Org's
    # extension/override of a built-in or its own custom backend.
    owner_principal_id: Optional[int] = SQLField(
        default=None,
        sa_column=Column(
            Integer, ForeignKey("principals.id", ondelete="CASCADE"), nullable=True
        ),
    )
    # Legacy YAML imports can leave a JSON null in this nullable column.
    version_configs: VersionConfigDict = SQLField(
        sa_column=Column(
            pydantic_column_type(VersionConfigDict, null_factory=VersionConfigDict)()
        ),
        default_factory=lambda: VersionConfigDict(root={}),
    )
    default_version: Optional[str] = SQLField(default=None)
    default_backend_param: Optional[List[str]] = SQLField(
        sa_column=Column(JSON), default=[]
    )
    default_run_command: Optional[str] = SQLField(
        sa_column=Column(Text, nullable=True), default=""
    )
    default_entrypoint: Optional[str] = SQLField(
        sa_column=Column(Text, nullable=True), default=""
    )
    is_built_in: bool = SQLField(default=False)
    description: Optional[str] = SQLField(
        default=None, sa_column=Column(Text, nullable=True)
    )
    health_check_path: Optional[str] = SQLField(default=None)
    backend_source: Optional[BackendSourceEnum] = SQLField(default=None)
    enabled: Optional[bool] = SQLField(default=None)
    icon: Optional[str] = SQLField(default=None)
    # Card-level source origin: which managed source last produced this
    # community backend (BUILTIN packaged / FILE-yaml / URL). NULL on built-in
    # engine rows and user-created custom backends.
    source_name: Optional[str] = SQLField(default=None)
    source_type: Optional[SourceTypeEnum] = SQLField(default=None)
    default_env: Optional[Dict[str, str]] = SQLField(
        sa_column=Column(JSON), default=None
    )
    parameter_format: Optional[ParameterFormatEnum] = SQLField(default=None)
    common_parameters: Optional[List[str]] = SQLField(
        sa_column=Column(JSON), default=None
    )

    @field_validator("backend_family")
    @classmethod
    def validate_backend_family(
        cls, family: Optional[BackendEnum], info: ValidationInfo
    ) -> Optional[BackendEnum]:
        if family is None:
            return None
        if family not in (BackendEnum.VLLM, BackendEnum.SGLANG):
            raise ValueError("backend_family must be vLLM, SGLang or null")
        if is_built_in_backend(info.data.get("backend_name")):
            raise ValueError("backend_family cannot be set on a built-in backend")
        return family

    def resolve_target_version(self, version: Optional[str] = None) -> Optional[str]:
        """
        Resolve the target version to use based on the requested version, default version,
        and available version configs.

        Logic:
        - If a version is requested, return it only when it exists.
        - If the default version exists in version_configs, return it.
        - If using a non-built-in backend and version_configs exist, return the latest version
          (by compare_versions, falling back to lexicographical sort).
        - Otherwise, return None.
        """
        version_configs_dict = self.version_configs.root
        if version is not None:
            return version if version in version_configs_dict else None
        target_version = self.default_version

        # 1) Requested/default version exists
        if target_version in version_configs_dict:
            return target_version

        # 2) For non-built-in backends, auto-select the latest available version
        if version_configs_dict and not self.is_built_in:
            return self._latest_configured_version()

        # 3) No suitable version found
        return None

    def _latest_configured_version(self) -> str:
        versions = iter(self.version_configs.root)
        latest = next(versions)
        try:
            for version in versions:
                if compare_versions(version, latest) > 0:
                    latest = version
        except Exception:
            return max(self.version_configs.root)
        return latest

    def get_version_config(
        self, version: Optional[str] = None
    ) -> Tuple[VersionConfig, str]:
        """
        Get configuration for a specific version.

        Args:
            version: Version string, uses default_version if None

        Returns:
            VersionConfig for the resolved version, and the resolved version string

        Raises:
            KeyError: If the version cannot be resolved from version_configs
        """
        target_version = self.resolve_target_version(version)
        if target_version is None:
            raise KeyError(
                f"Version '{version or self.default_version}' not found in backend '{self.backend_name}'"
            )
        return self.version_configs.root[target_version], target_version

    def _get_runtime_version_config(
        self, version: Optional[str]
    ) -> Tuple[VersionConfig, str]:
        """Resolve live engine configuration for deployments without a bound plan."""
        try:
            return self.get_version_config(version or None)
        except KeyError:
            configs = self.version_configs.root
            # Legacy custom and community engines keep launching when a catalog
            # refresh removes a version. PD role artifacts keep explicit pins.
            if (
                not version
                or not configs
                or self.is_built_in
                or is_built_in_pd_router(self.backend_name)
            ):
                raise
            resolved = self._latest_configured_version()
            logger.warning(
                "Backend '%s' version '%s' not found; falling back to latest configured version '%s'",
                self.backend_name,
                version,
                resolved,
            )
            return configs[resolved], resolved

    def get_run_command(self, version: Optional[str] = None) -> str:
        version_config, _ = self._get_runtime_version_config(version)
        return version_config.run_command or self.default_run_command

    def get_backend_env(self, version: Optional[str] = None):
        """
        backend.version.env > backend.default_env
        """
        env_dict = {}
        if self.default_env:
            for k, v in self.default_env.items():
                env_dict[k] = v
        if version:
            try:
                version_config, _ = self._get_runtime_version_config(version)
                if version_config.env:
                    for k, v in version_config.env.items():
                        env_dict[k] = v
            except Exception:
                # built-in version may not include version config
                pass
        return env_dict

    def replace_command_param(
        self,
        version: Optional[str],
        model_path: Optional[str],
        port: Optional[int],
        worker_ip: Optional[str] = None,
        model_name: Optional[str] = None,
        gpu_count: Optional[int] = None,
        gpu_ids: Optional[List[int]] = None,
        command: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
    ) -> str:
        if not command:
            command = self.get_run_command(version)
            if not command:
                return ""

        deployment = deployment_variables(
            model_path=model_path,
            port=port,
            worker_ip=worker_ip,
            model_name=model_name,
            gpu_count=gpu_count,
            gpu_ids=gpu_ids,
        )
        variables = command_variables(command, env, deployment)
        return render(command, variables, context="run command")

    def get_container_entrypoint(
        self, version: Optional[str] = None
    ) -> Optional[List[str]]:
        """
        Get container entrypoint for the specified version.

        Args:
            version: Desired backend version; falls back to `default_version` when None.

        Returns:
            The container entrypoint string, or None if not configured.
        """
        if self.backend_name == BackendEnum.CUSTOM.value:
            return None
        try:
            # Resolve concrete version and fetch its configuration
            version_config, _ = self._get_runtime_version_config(version)
        except KeyError:
            # Version not found or cannot be resolved
            return None
        entrypoint = version_config.entrypoint or self.default_entrypoint
        if entrypoint:
            return shlex.split(entrypoint)
        else:
            return None

    def get_image_name(self, version: Optional[str] = None) -> (str, str):
        """
        Resolve a user-configured container image for the specified backend version.

        Args:
            version: Desired backend version; falls back to `default_version` when None.

        Returns:
            A tuple of (image_name, version). Empty strings indicate no user-configured image.
        """
        # CUSTOM backend does not resolve here; image/command come from the model configuration
        if self.backend_name == BackendEnum.CUSTOM.value:
            return "", ""
        try:
            # Resolve concrete version and fetch its configuration
            version_config, version = self._get_runtime_version_config(version)
        except KeyError:
            # Version not found or cannot be resolved
            return "", ""

        if not version_config or not version_config.image_name:
            return "", ""

        # Only return image for custom version configs (no built-in frameworks) with explicit image
        if (
            self.backend_source == BackendSourceEnum.BUILT_IN
            and version_config.built_in_frameworks
        ):
            return "", ""

        return version_config.image_name, version


class InferenceBackend(InferenceBackendBase, BaseModelMixin, table=True):
    __tablename__ = 'inference_backends'
    __table_args__ = (
        UniqueConstraint(
            "backend_name",
            "owner_principal_id",
            name="uix_inference_backends_name_org",
        ),
    )
    id: Optional[int] = SQLField(default=None, primary_key=True)

    @classmethod
    async def _invalidate_cached_all(cls):
        await super()._invalidate_cached_all()
        await delete_cache_by_key(evaluation_defaults_revision)


class VersionListItem(VersionConfig):
    version: str = Field(...)
    is_deprecated: bool = Field(default=False)


class InferenceBackendListItem(BaseModel):
    """Backend configuration item."""

    # Auto command selection follows the backend definition; default_version
    # can instead be the runner recommendation presented in the version picker.
    default_command_version: Optional[str] = Field(None)
    default_run_command: Optional[str] = Field(None)

    backend_name: str = Field(...)
    backend_family: Optional[BackendEnum] = Field(None)
    is_built_in: Optional[bool] = Field(None)
    default_version: Optional[str] = Field(None)
    default_backend_param: Optional[List[str]] = Field(None)
    versions: Optional[List[VersionListItem]] = Field(
        None, description="Available versions for this backend"
    )
    enabled: Optional[bool] = Field(None)
    backend_source: Optional[BackendSourceEnum] = Field(None)
    default_env: Optional[Dict[str, str]] = Field(None)
    parameter_format: Optional[ParameterFormatEnum] = Field(None)
    common_parameters: Optional[List[str]] = Field(None)
    source_name: Optional[str] = Field(None)
    source_type: Optional[SourceTypeEnum] = Field(None)


class InferenceBackendResponse(BaseModel):
    """Response for backend configs list."""

    items: List[InferenceBackendListItem] = Field(...)


# CRUD API Models
class InferenceBackendCreate(InferenceBackendBase):
    @field_validator("owner_principal_id", mode="before")
    @classmethod
    def validate_owner_principal_id(cls, value):
        # bool is a subclass of int, and Pydantic lax mode coerces "1"/true to 1.
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int)
        ):
            raise ValueError("owner_principal_id must be an integer or null")
        return value


class InferenceBackendUpdate(InferenceBackendCreate):
    pass


class InferenceBackendPublic(InferenceBackendBase):
    id: Optional[int]
    created_at: Optional[datetime]
    updated_at: Optional[datetime]
    built_in_version_configs: Optional[Dict[str, VersionConfig]] = {}
    framework_index_map: Optional[Dict[str, List[str]]] = {}


InferenceBackendsPublic = PaginatedList[InferenceBackendPublic]


# built-in backend configurations
def get_built_in_backend() -> List[InferenceBackend]:
    return [
        InferenceBackend(backend_name=BackendEnum.VLLM.value, is_built_in=True),
        InferenceBackend(backend_name=BackendEnum.SGLANG.value, is_built_in=True),
        InferenceBackend(
            backend_name=BackendEnum.ASCEND_MINDIE.value, is_built_in=True
        ),
        InferenceBackend(backend_name=BackendEnum.VOX_BOX.value, is_built_in=True),
        InferenceBackend(backend_name=BackendEnum.CUSTOM.value, is_built_in=True),
        InferenceBackend(
            backend_name=BackendEnum.DYNAMO.value,
            is_built_in=True,
            default_version="1.3.0",
            version_configs=VersionConfigDict(
                root={
                    "1.3.0": VersionConfig(
                        image_name="nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.3.0",
                        custom_framework="cuda",
                    )
                }
            ),
            default_entrypoint="bash",
            default_run_command=(
                "-c 'set -euo pipefail; "
                'model_path="$1"; model_name="$2"; host="$3"; port="$4"; shift 4; '
                'kv_dir="$(mktemp -d)"; export DYN_FILE_KV="$kv_dir"; '
                'python3 -m dynamo.vllm --model "$model_path" '
                '--served-model-name "$model_name" --discovery-backend file "$@" & '
                "vllm_pid=$!; "
                'python3 -m dynamo.frontend --http-host "$host" --http-port "$port" '
                "--discovery-backend file & "
                "frontend_pid=$!; "
                'cleanup() { kill "$vllm_pid" "$frontend_pid" 2>/dev/null || true; '
                'wait "$vllm_pid" "$frontend_pid" 2>/dev/null || true; '
                'rm -rf "$kv_dir"; }; '
                "trap cleanup EXIT INT TERM; "
                'wait -n "$vllm_pid" "$frontend_pid"\' '
                'dynamo-launch "{{model_path}}" "{{model_name}}" '
                '"{{worker_ip}}" "{{port}}"'
            ),
            health_check_path="/health",
            description=(
                "NVIDIA AI Dynamo datacenter-scale LLM inference framework "
                "with disaggregated serving"
            ),
        ),
    ]


def built_in_backend_names_by_service() -> Dict[str, str]:
    """Built-in backend names keyed by their runner ``service``: a model row says
    ``vLLM`` where the runner catalog says ``vllm``, the same bridge
    ``get_runner_versions_and_configs`` crosses."""
    return {
        backend.backend_name.lower(): backend.backend_name
        for backend in get_built_in_backend()
        if backend.backend_name != BackendEnum.CUSTOM.value
    }


async def deployed_backend_versions(
    session: AsyncSession,
) -> Dict[Tuple[str, str], List[str]]:
    """Every ``(backend_name, version)`` a live deployment pins, to the models
    pinning it.

    Read in one query rather than one per pair: a first custom runner document
    takes the whole packaged catalog away at once — dozens of coordinates — and
    asking about each separately is both slow and only ever answers about the
    first violation.

    Deliberately not ``check_backend_in_use``: that helper answers one
    (backend, version) pair per query, while this read covers every disappearing
    pair — and names every offender — at once. A model pinning no version is left
    out, because Auto resolves at placement rather than against a fixed version.

    Shared by the pre-write checks and the reconciles, so "in use" means one thing
    on every path that can take content away.
    """
    deployed: Dict[Tuple[str, str], List[str]] = {}
    for model in await Model.all(session):
        if model.replicas > 0 and model.backend_version:
            deployed.setdefault((model.backend, model.backend_version), []).append(
                model.name
            )
    return deployed


def is_built_in_backend(backend_name: Optional[str]) -> bool:
    """
    Check if a backend is a built-in model engine or the legacy Custom stub.

    Router families use recipe resolution and are never dispatched as model
    engines by the Worker.

    Args:
        backend_name: The name of the backend to check

    Returns:
        True if the backend is built-in, False otherwise
    """
    if not backend_name:
        return False

    return backend_name.casefold() in {
        backend.value.casefold() for backend in BackendEnum
    }


def is_custom_backend(backend_name: Optional[str]) -> bool:
    """
    Check if a backend is a custom backend, i.e., not built-in or explicitly marked as CUSTOM.

    Args:
        backend_name: The name of the backend to check

    Returns:
        True if the backend is custom, False otherwise
    """
    if not backend_name:
        return False

    return (
        not is_built_in_backend(backend_name)
        or backend_name == BackendEnum.CUSTOM.value
    )


def is_built_in_backend_custom_version(
    backend_name: Optional[str],
    backend_version: Optional[str],
    image_name: Optional[str],
) -> bool:
    """
    True when a built-in backend uses user-defined runner configuration that is
    outside gpustack-runner catalogs: explicit model image, or an inference
    backend version key ending with '-custom' (see validate_custom_suffix).
    """
    if not is_built_in_backend(backend_name):
        return False
    if image_name:
        return True
    if backend_version and backend_version.lower().endswith("-custom"):
        return True
    return False

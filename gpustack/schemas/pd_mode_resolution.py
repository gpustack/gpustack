from enum import Enum
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from gpustack.schemas.inference_backend import CommonParameter
from gpustack.schemas.models import ModelSpecBase, PDCommitContext, RoleResources
from gpustack.schemas.pd_modes import PDMode, PDPortSpec, PDRecipeRevision

PD_EXECUTION_SCHEMA_VERSION = 1
VLLM_KV_EVENT_WRAPPER = "gpustack-vllm-kv-events"


class PDModeUnresolvedCode(str, Enum):
    """Why `mode` came back None, as something a UI can translate.

    The prose in `unresolved_reason` is English and assembled here, so a
    client that renders it verbatim puts an English sentence inside an
    otherwise localized form. The code plus `unresolved_params` is the same
    statement in a shape the client can look up in its own message catalog;
    the prose stays as the fallback for an older client and as the readable
    form in logs.
    """

    VENDOR_NOT_IN_CLUSTER = "vendor_not_in_cluster"
    """The caller asked for an accelerator this cluster does not report."""

    VENDORS_UNKNOWN = "vendors_unknown"
    """No worker has reported devices yet. Wait, do not offer `custom`."""

    NO_BUILT_IN_RECIPE = "no_built_in_recipe"
    """Nothing in the catalog covers this engine on these accelerators."""

    MULTIPLE_VENDORS = "multiple_vendors"
    """More than one vendor partition could host the group. Ask which."""

    NO_PREFERRED_RECIPE = "no_preferred_recipe"
    """Several recipes fit and the catalog marks none of them preferred."""


class PDModeIneligibleCode(str, Enum):
    """Why one catalog entry cannot be picked here, as something a UI can
    translate.

    Same reasoning as `PDModeUnresolvedCode`: `ineligible_reason` is English
    prose assembled on the server, so a client that renders it verbatim puts
    an English sentence inside an otherwise localized form. The code plus
    `ineligible_params` is the same statement in a shape the client looks up
    in its own catalog; the prose stays as the fallback for an older client
    and as the readable form in logs.
    """

    BACKEND_MISMATCH = "backend_mismatch"
    """The recipe targets other engines than the one selected. Mixing engines
    across roles needs pd mode `custom`."""

    VENDOR_MISMATCH = "vendor_mismatch"
    """The recipe targets accelerators this cluster (or the chosen partition)
    does not report."""


class PDModeEligibility(BaseModel):
    """One catalog entry's verdict for one engine × accelerator combination.

    Ineligible entries are returned with a reason rather than omitted: an
    option the user cannot pick still tells them the capability exists and
    what it would take to reach it. Dropping it reads as "this product has no
    Ascend support" instead of "this cluster has no Ascend card".
    """

    name: str
    eligible: bool
    recommended: bool = False
    """The derived answer. At most one entry carries it."""

    ineligible_reason: Optional[str] = None
    """Why this entry cannot be picked here, in English prose. None when
    eligible. Kept for logs and for a client older than the code below."""

    ineligible_code: Optional[PDModeIneligibleCode] = None
    """The same statement as a key the client can translate."""

    ineligible_params: Optional[Dict[str, str]] = None
    """Pre-joined substitutions for that key, so the client never has to know
    how a list of engines or vendors should read."""


class PDModeResolution(BaseModel):
    """The derived recipe for one deployment, plus every option either way."""

    mode: Optional[str] = None
    """The recipe to use. None when the answer is a question rather than a
    value -- see `unresolved_reason`. Never `custom`: that one is an explicit
    user choice, not something the platform derives."""

    vendor: Optional[str] = None
    """The accelerator partition the group resolved onto. Doubles as a
    placement constraint: a PD group cannot span vendors."""

    unresolved_reason: Optional[str] = None
    """Why `mode` is None, in English prose. Three shapes, and they need
    different handling by the caller: the cluster's accelerators are not known
    yet (wait), no built-in recipe covers this pair (offer `custom`), or
    several vendor partitions could host the group (ask which).

    Not for a localized UI to render verbatim -- see `unresolved_code`.
    Kept as the fallback for a client that predates the code, and as the
    readable form in logs."""

    unresolved_code: Optional[PDModeUnresolvedCode] = None
    """The same reason, as a stable key the client translates itself."""

    unresolved_params: Optional[Dict[str, str]] = None
    """Interpolation values for the code's message. Pre-joined into display
    strings rather than sent as lists: the separator (`, ` between vendor
    names, ` / ` between engine names) is part of the sentence, and a client
    that had to reassemble it would be re-deriving a decision made here.

    The values themselves are identifiers -- vendor slugs, engine names --
    so they are the same in every language."""

    candidate_vendors: List[str] = []
    """Vendor partitions that could host the group. More than one means the
    caller must choose -- the platform deliberately does not pick the largest,
    because the user may want the idle partition rather than the big one."""

    cluster_vendors: List[str] = []
    """Everything the cluster's workers report. Empty means unknown."""

    options: List[PDModeEligibility] = []


class PDDeploymentSpec(ModelSpecBase):
    cluster_id: Optional[int] = Field(default=None, ge=1)


class PDDeploymentResolveRequest(BaseModel):
    deployment: PDDeploymentSpec
    model_id: Optional[int] = Field(default=None, ge=1)


class PDBundleArtifact(BaseModel):
    name: str
    version: str
    entrypoint: str
    args: List[str] = Field(default_factory=list)
    launch_mode: str
    cli_flags: Optional[List[str]] = None


class PDDependencyProbe(BaseModel):
    schema_version: int
    status: str
    checked: List[str]
    mapping_digest: str
    image_manifest_digest: str
    platform: str
    source_revision: str


class PDImageArtifact(BaseModel):
    image_name: str
    platform: Optional[str] = None
    manifest_digest: Optional[str] = None
    index_digest: Optional[str] = None
    dependencies: Dict[str, str] = Field(default_factory=dict)
    dependency_probe: Optional[PDDependencyProbe] = None
    bundles: Optional[List[PDBundleArtifact]] = None

    @property
    def pull_reference(self) -> str:
        """Use the platform manifest reference when available."""
        if not self.manifest_digest:
            return self.image_name
        name = self.image_name.partition('@')[0]
        repository, slash, leaf = name.rpartition('/')
        return f"{repository}{slash}{leaf.partition(':')[0]}@{self.manifest_digest}"


class PDResolvedRole(BaseModel):
    backend: Optional[str] = None
    backend_version: Optional[str] = None
    image_name: Optional[str] = None
    run_command: Optional[str] = None
    entrypoint: Optional[List[str]] = None
    backend_parameters: List[str] = Field(default_factory=list)
    env: Dict[str, str] = Field(default_factory=dict)
    command_source: str
    image_source: Optional[str] = None
    parameter_sources: Dict[str, str] = Field(default_factory=dict)
    env_sources: Dict[str, str] = Field(default_factory=dict)
    required_args: List[str] = Field(default_factory=list)
    required_env: Dict[str, str] = Field(default_factory=dict)
    peer_defaults: List[str] = Field(default_factory=list)
    """Editable preview templates for generated Router peer arguments."""
    ports: List[PDPortSpec] = Field(default_factory=list)
    artifact: Optional[PDImageArtifact] = None
    bundle: Optional[PDBundleArtifact] = None
    health_check_path: Optional[str] = None
    resources: Optional[RoleResources] = None
    capabilities: List[str] = Field(default_factory=list)
    common_parameters: List[CommonParameter] = Field(default_factory=list)

    @property
    def pull_reference(self) -> Optional[str]:
        """Use an explicit digest or the manifest verified for the saved role."""
        if self.image_name and '@' in self.image_name:
            return self.image_name
        if self.artifact and self.artifact.manifest_digest:
            return self.artifact.pull_reference
        if self.image_name:
            return self.image_name
        return self.artifact.pull_reference if self.artifact else None


class PDDeploymentPlan(BaseModel):
    schema_version: Literal[1] = PD_EXECUTION_SCHEMA_VERSION
    mode: str
    topology: Literal['pd', 'epd']
    recipe_revision: int
    router: str
    vendor: Optional[str] = None
    features: List[str] = Field(default_factory=list)
    catalog_digest: str
    mode_spec: PDMode
    roles: Dict[str, PDResolvedRole]


PDResolutionStatus = Literal['satisfied', 'mismatch', 'needs_confirmation']


class PDResolutionReason(BaseModel):
    code: str
    message: str
    role: Optional[str] = None
    setting: Optional[str] = None


class PDDeploymentCandidate(BaseModel):
    router: str
    recipe_revision: int
    status: PDResolutionStatus
    reasons: List[PDResolutionReason] = Field(default_factory=list)
    role_versions: Dict[str, Optional[str]] = Field(default_factory=dict)


class PDRelatedVerification(BaseModel):
    """A measured scope for the selected recipe, independent of admissibility."""

    recipe_revision: Optional[int] = None
    platform: str
    model: str
    results: List[str]
    outcome: Literal['passed', 'failed'] = 'passed'


class PDDeploymentResolution(BaseModel):
    status: PDResolutionStatus
    plan: Optional[PDDeploymentPlan] = None
    candidates: List[PDDeploymentCandidate] = Field(default_factory=list)
    reasons: List[PDResolutionReason] = Field(default_factory=list)
    related_verifications: List[PDRelatedVerification] = Field(default_factory=list)
    can_commit: bool = False
    preview_token: Optional[str] = None
    commit_context: Optional[PDCommitContext] = None


class PDRecipeListItem(BaseModel):
    mode: str
    display_name: Optional[str] = None
    hardware: List[str]
    engine: List[str]
    transport: Optional[str] = None
    topology: str
    router: str
    default: bool
    revisions: List[PDRecipeRevision]
    matched_revisions: List[int]


class PDRecipeList(BaseModel):
    items: List[PDRecipeListItem]
    facets: Dict[str, Dict[str, int]]

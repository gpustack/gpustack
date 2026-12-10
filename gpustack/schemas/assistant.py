"""Define the chat API and confirmation card payloads.

Tool argument schemas live in server.assistant_tools.
"""

from typing import Any, Annotated, List, Literal, Optional, Union
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from gpustack.schemas.model_evaluations import PlacementPreview
from gpustack.schemas.models import ModelCreate, PDCommitContext

DEFAULT_CONTEXT_MESSAGES = 10
MAX_CONTEXT_MESSAGES = 100
DEFAULT_TOOL_ROUNDS = 30
MAX_TOOL_ROUNDS = 50
MAX_IMAGE_URL_LENGTH = 2_800_000


class AssistantDeployment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: Literal["deployment"]
    model_id: int = Field(gt=0)
    model: str = Field(min_length=1, max_length=256)


class AssistantProviderModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: Literal["provider"]
    provider_id: int = Field(gt=0)
    model: str = Field(min_length=1, max_length=256)


AssistantModel = Annotated[
    Union[AssistantDeployment, AssistantProviderModel], Field(discriminator="source")
]


class AssistantProviderOption(BaseModel):
    id: int
    name: str
    models: List[str]


class AssistantModels(BaseModel):
    deployments: List[AssistantDeployment]
    providers: List[AssistantProviderOption]


class AssistantMention(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["deployment", "worker", "catalog"]
    id: int = Field(gt=0)
    name: Optional[str] = Field(default=None, max_length=160)


class AssistantMentionDeployment(BaseModel):
    id: int
    name: str
    state: Optional[str] = None
    ready_replicas: Optional[int] = None
    replicas: Optional[int] = None


class AssistantMentionWorker(BaseModel):
    id: int
    name: str
    state: Optional[str] = None
    cluster_id: Optional[int] = None
    gpu_summary: Optional[str] = None


class AssistantMentionCatalog(BaseModel):
    id: int
    name: str
    size: Optional[float] = None
    size_unit: Optional[str] = None
    categories: List[str] = Field(default_factory=list)
    capabilities: List[str] = Field(default_factory=list)
    fits_cluster: Optional[bool] = None


class AssistantMentions(BaseModel):
    deployments: List[AssistantMentionDeployment]
    workers: List[AssistantMentionWorker]
    catalog: List[AssistantMentionCatalog]


class AssistantContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: Optional[str] = Field(default=None, max_length=256)
    title: Optional[str] = Field(default=None, max_length=160)
    model_id: Optional[int] = Field(default=None, gt=0)
    resource: Optional[
        Literal["model", "instance", "worker", "benchmark", "playground"]
    ] = None
    resource_id: Optional[int] = Field(default=None, gt=0)
    name: Optional[str] = Field(default=None, max_length=160)
    tab: Optional[str] = Field(default=None, max_length=80)
    selected: Optional[str] = Field(default=None, max_length=160)
    excerpt: Optional[str] = Field(default=None, max_length=2000)
    deployment_id: Optional[int] = Field(default=None, gt=0)


class AssistantLogEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    instance_id: int = Field(gt=0)
    excerpt: str = Field(min_length=1, max_length=2000)
    captured_at: str = Field(max_length=40)
    container: Optional[str] = Field(default=None, max_length=160)
    restart: Optional[str] = Field(default=None, max_length=160)


class AssistantOperationReceipt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: int = Field(gt=0)
    operation: str = Field(min_length=1, max_length=48)
    state: str = Field(min_length=1, max_length=48)


class AssistantMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(max_length=12000)
    evidence: Optional[AssistantLogEvidence] = None
    receipt: Optional[AssistantOperationReceipt] = None
    images: List[
        Annotated[
            str,
            Field(
                max_length=MAX_IMAGE_URL_LENGTH,
                pattern=r"^data:image/(png|jpeg|webp|gif);base64,[A-Za-z0-9+/]+={0,2}$",
            ),
        ]
    ] = Field(default_factory=list, max_length=4)

    @model_validator(mode="after")
    def validate_content(self):
        if self.role == "assistant" and (self.images or self.evidence):
            raise ValueError("Attachments must be attached to a user message")
        if self.role != "assistant" and self.receipt:
            raise ValueError("Operation receipts belong to assistant messages")
        if not self.content.strip() and not self.images:
            raise ValueError("A message needs text or an image")
        return self


class AssistantChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    conversation_id: Optional[UUID] = None
    messages: List[AssistantMessage] = Field(
        min_length=1, max_length=MAX_CONTEXT_MESSAGES, fail_fast=True
    )
    context: Optional[AssistantContext] = None
    mentions: List[AssistantMention] = Field(default_factory=list, max_length=3)
    selection: AssistantModel
    locale: Optional[str] = Field(default=None, max_length=32)
    mode: Optional[Literal["auto", "deploy", "troubleshoot", "optimize"]] = None
    max_tool_rounds: int = Field(default=DEFAULT_TOOL_ROUNDS, ge=1, le=MAX_TOOL_ROUNDS)

    context_messages: int = Field(
        default=DEFAULT_CONTEXT_MESSAGES, strict=True, ge=1, le=MAX_CONTEXT_MESSAGES
    )

    @property
    def message_window(self) -> List[AssistantMessage]:
        return self.messages[-self.context_messages :]

    @model_validator(mode="after")
    def validate_image_budget(self):
        if sum(len(image) for message in self.messages for image in message.images) > (
            4 * MAX_IMAGE_URL_LENGTH
        ):
            raise ValueError("Images exceed the conversation attachment limit")
        return self


class AssistantDeploymentPayload(ModelCreate):
    """Deployment configuration returned in a confirmation card."""


class AssistantAction(BaseModel):
    type: Literal["deploy_model"]
    title: str
    description: str
    payload: AssistantDeploymentPayload
    placement_preview: Optional[PlacementPreview] = None
    evaluation_error: Optional[str] = None


class AssistantParameterChange(BaseModel):
    role: Optional[str] = None
    flag: str
    before: List[str]
    after: List[str]


class AssistantEnvChange(BaseModel):
    role: Optional[str] = None
    keys: List[str]


class AssistantModelAction(BaseModel):
    type: Literal[
        "update_model", "scale_model", "restart_model", "delete_model", "rollback_model"
    ]
    model_id: int
    model_name: str
    before: dict[str, Any]
    after: dict[str, Any]
    patch: Optional[dict[str, Any]] = None
    placement_preview: Optional[PlacementPreview] = None
    expected_updated_at: Optional[str] = None
    configuration_fingerprint: Optional[str] = None
    execution_changed: Optional[bool] = None
    can_restart: bool = False
    resume_replicas: Optional[int] = None
    parameter_changes: Optional[List[AssistantParameterChange]] = None
    env_changes: Optional[List[AssistantEnvChange]] = None
    revision: Optional[int] = None
    current_revision: Optional[int] = None
    rollback_context: Optional[PDCommitContext] = None
    plan_changed: bool = False
    changed_fields: List[str] = Field(default_factory=list)


class AssistantBenchmarkAction(BaseModel):
    type: Literal["create_benchmark"]
    title: str
    description: str
    model_id: int
    model_name: str
    payload: dict[str, Any]


class AssistantSource(BaseModel):
    name: str
    summary: str


class AssistantChoiceOption(BaseModel):
    label: str
    description: Optional[str] = None
    prompt: str


class AssistantChoice(BaseModel):
    title: str
    options: List[AssistantChoiceOption]


class AssistantQuestionOption(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1, max_length=120)
    description: Optional[str] = Field(default=None, max_length=240)
    recommended: bool = False


class AssistantQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(default="", max_length=64)
    question: str = Field(min_length=1, max_length=300)
    options: List[AssistantQuestionOption] = Field(min_length=2, max_length=4)
    multi_select: bool = False
    allow_other: bool = True

    @model_validator(mode="before")
    @classmethod
    def normalize_options(cls, data):
        if not isinstance(data, dict) or not isinstance(data.get("options"), list):
            return data

        question = {**data, "options": []}
        for option in data["options"][:4]:
            if isinstance(option, dict) and "allow_other" in option:
                option = option.copy()
                if option.pop("allow_other") is True:
                    question.setdefault("allow_other", True)
            question["options"].append(option)
        return question


class AssistantChatResponse(BaseModel):
    message: str
    actions: List[
        Union[AssistantAction, AssistantModelAction, AssistantBenchmarkAction]
    ]
    sources: List[AssistantSource]
    choices: List[AssistantChoice] = Field(default_factory=list)
    questions: List[AssistantQuestion] = Field(default_factory=list)
    notice: Optional[
        Literal["tool_budget", "truncated", "protocol_error", "upstream_error"]
    ] = None

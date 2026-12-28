from typing import Dict, Optional, List, Mapping
from pydantic import BaseModel, Field
from gpustack.schemas.model_provider import ModelProviderTypeEnum


class EnableState(BaseModel):
    enabled: bool = Field(default=False)


class CustomConfig(BaseModel):
    azureServiceUrl: Optional[str] = None
    awsAccessKey: Optional[str] = None
    awsSecretKey: Optional[str] = None
    awsRegion: Optional[str] = None
    bedrockAdditionalFields: Optional[dict] = None
    claudeVersion: Optional[str] = None
    cloudflareAccountId: Optional[str] = None
    targetLang: Optional[str] = None
    difyApiUrl: Optional[str] = None
    botType: Optional[str] = None
    inputVariable: Optional[str] = None
    outputVariable: Optional[str] = None
    doubaoDomain: Optional[str] = None
    geminiSafetySetting: Optional[Mapping[str, str]] = None
    apiVersion: Optional[str] = None
    geminiThinkingBudget: Optional[float] = None
    hunyuanAuthId: Optional[str] = None
    hunyuanAuthKey: Optional[str] = None
    minimaxApiType: Optional[str] = None
    minimaxGroupId: Optional[str] = None
    moonshotFileId: Optional[str] = None
    ollamaServerHost: Optional[str] = None
    ollamaServerPort: Optional[int] = None
    openaiCustomUrl: Optional[str] = None
    responseJsonSchema: Optional[dict] = None
    qwenEnableSearch: Optional[bool] = None
    qwenFileIds: Optional[List[str]] = None
    qwenEnableCompatible: Optional[bool] = None
    qwenDomain: Optional[str] = None
    modelVersion: Optional[str] = None
    tritonDomain: Optional[str] = None
    # Generic in the plugin, not per-provider: providerDomain overrides whatever
    # authority the provider hardcoded, providerBasePath is prepended to the
    # rewritten path, and protocol chooses between exposing OpenAI ("openai",
    # the plugin's default) and passing the provider's own protocol through
    # ("original"). ClaudeConfig.claudeCustomUrl is expressed with the first
    # two; protocol is left to whoever writes the provider config.
    protocol: Optional[str] = None
    providerDomain: Optional[str] = None
    providerBasePath: Optional[str] = None
    # Per-API path overrides, keyed by the plugin's ``ApiName`` strings. Entries
    # merge *over* the provider type's own defaults (the plugin only fills in
    # keys the config left out), so declaring one API keeps all the others.
    #
    # Declaring an API is also what makes ai-proxy treat it as natively served:
    # an inbound ``/v1/messages`` is rewritten to ``/v1/chat/completions``
    # exactly when the active provider has no ``anthropic/v1/messages``
    # capability. Note the plugin filters this map against a whitelist and drops
    # unknown keys *silently*, so a value that never takes effect looks
    # identical to one that was never set.
    capabilities: Optional[Dict[str, str]] = None
    # gpustack-model provider only, rendered by GPUStack for its own model
    # deployments: the protocol families the engine serves natively (openai /
    # anthropic; an inbound request in an unlisted family is translated), and
    # the engine behind it (vllm / sglang) for what follows from the engine
    # itself rather than from a protocol family.
    upstreamProtocols: Optional[List[str]] = None
    engine: Optional[str] = None


class ActiveConfig(BaseModel):
    activeProviderId: Optional[str] = Field(default=None)


class FailoverConfig(EnableState):
    healthCheckModel: Optional[str] = None
    failureThreshold: int = Field(default=1)


class AIProxyDefaultConfig(CustomConfig):
    id: str
    # Optional (rather than an empty-list default) so that ``exclude_none`` is
    # enough to omit it: a provider with no static credential must not emit
    # ``apiTokens: []``, or ai-proxy stops falling back to the inbound
    # ``Authorization`` header.
    apiTokens: Optional[List[str]] = None
    # Which engine the provider fronts, and so how ai-proxy delivers the
    # caller's request priority: ``vllm`` or ``sglang``. Omitted for anything
    # else, which tells ai-proxy to do nothing with it.
    requestPriorityTarget: Optional[str] = None
    # The upstream name each inbound model name is rewritten to, applied by
    # ai-proxy at the body phase -- after the gateway has already picked the
    # cluster the request is delivered to, and on the entry selected by that
    # cluster. The entry is therefore the one the request actually reaches, so
    # the rewrite follows delivery instead of racing it (see
    # gpustack/gpustack#6847). Keys are matched exact first, then ``k*``
    # prefixes and ``~`` regexes, and only then the ``*`` wildcard, so an exact
    # entry always beats the wildcard.
    modelMapping: Optional[Dict[str, str]] = None
    # The mapped name that means "refused": when the plugin's mapping produced
    # exactly this value, it answers a local 404 naming the model the client
    # asked for instead of forwarding the request upstream. Only meaningful
    # together with a ``modelMapping`` whose wildcard maps to it; unset leaves
    # the deny off (self-hosted entries fall back to the deployment's own
    # name instead).
    modelDenySentinel: Optional[str] = None
    failover: FailoverConfig = Field(default_factory=FailoverConfig)
    retryOnFailure: EnableState = Field(default_factory=EnableState)
    type: ModelProviderTypeEnum

import hashlib
import typing
from datetime import datetime, timezone

import pytest
from pydantic import TypeAdapter, ValidationError

from gpustack.gateway.ai_proxy_types import AIProxyDefaultConfig
from gpustack.schemas.model_provider import (
    ANTHROPIC_API_VERSION,
    ClaudeConfig,
    ModelProvider,
    ModelProviderCreate,
    ModelProviderTypeEnum,
    ModelProviderUpdate,
    OpenAIConfig,
    ProviderConfigType,
    ProviderModel,
    QwenConfig,
)


def _config_of(type_value: str):
    return TypeAdapter(ProviderConfigType).validate_python({"type": type_value})


def test_every_endpoint_backed_type_keeps_its_public_endpoint():
    # A provider class whose _public_endpoint is lost stops resolving a
    # base url for providers without an explicit endpoint, silently
    # breaking model discovery for that type.
    for type_value in ModelProviderTypeEnum:
        if type_value == ModelProviderTypeEnum.GENERIC:
            continue  # no config class, the standing exception
        config = _config_of(type_value.value)
        if getattr(config, "endpoint", None) is not None:
            continue
        public = getattr(config, "_public_endpoint", None)
        if public is None:
            continue  # endpoint-less types are configured per provider
        assert config.get_base_url(), f"{type_value} lost its public endpoint"


class TestProviderTypeCoverage:
    """``ModelProviderTypeEnum`` mirrors the provider types ai-proxy accepts, so
    it is edited whenever the plugin gains one -- and adding the member is only
    half of it. A member with no class in ``ProviderConfigType`` fails the same
    way for every provider of that type, and fails silently at the schema
    rather than anywhere near the plugin: the config cannot be validated, so it
    cannot be saved.

    ``generic`` is the standing exception. Its config
    yields no base URL, so ``provider_registry`` returns None and the provider
    is dropped from the ai-proxy config -- it needs an endpoint field before the
    union should accept it. Listed rather than skipped so that wiring it up
    trips this test instead of leaving a stale exemption behind.
    """

    UNCONSTRUCTIBLE = {ModelProviderTypeEnum.GENERIC}

    def _declared_types(self):
        # unwrap the Annotated[...] the discriminator requires before taking
        # the union's members
        union = ProviderConfigType
        if typing.get_origin(union) is typing.Annotated:
            union = typing.get_args(union)[0]
        return {
            typing.get_args(c.model_fields["type"].annotation)[0]
            for c in typing.get_args(union)
        }

    def test_every_type_has_a_config_class(self):
        expected = set(ModelProviderTypeEnum) - self.UNCONSTRUCTIBLE
        assert self._declared_types() == expected

    @pytest.mark.parametrize("provider_type", sorted(UNCONSTRUCTIBLE))
    def test_the_exempt_types_really_are_unconstructible(self, provider_type):
        with pytest.raises(ValueError):
            _config_of(provider_type.value)

    @pytest.mark.parametrize("provider_type", list(ModelProviderTypeEnum))
    def test_the_type_reaches_the_ai_proxy_config(self, provider_type):
        # ai-proxy keys its provider registry off this value; a type the enum
        # carries but AIProxyDefaultConfig rejects would fail at reconcile time.
        spec = AIProxyDefaultConfig(id="provider-1", type=provider_type)
        assert spec.model_dump(exclude_none=True)["type"] == provider_type


class TestGaladriel:
    """Added in ai-proxy 2.0.1-patched. A thin OpenAI-compatible shell: no
    provider-specific config fields, so what it needs from us is the endpoint
    the plugin hardcodes plus the two OpenAI paths it declares as its default
    capabilities."""

    def test_endpoints_match_the_plugin(self):
        config = _config_of("galadriel")

        assert config.get_base_url() == "https://api.galadriel.com"
        assert config.get_chat_url() == (
            "https://api.galadriel.com",
            "/v1/chat/completions",
        )
        # The plugin declares ApiNameModels, so model discovery works and must
        # not fall through the "not supported for fetching models" branch.
        assert config.get_model_url() == ("https://api.galadriel.com", "/v1/models")

    def test_it_carries_no_provider_specific_fields(self):
        assert _config_of("galadriel").model_dump(exclude_unset=True) == {
            "type": ModelProviderTypeEnum.GALADRIEL
        }


class TestNonRootOpenAICompatibleProviderPaths:
    """Providers whose OpenAI-compatible paths do not sit directly at ``/v1``.

    ``get_model_url`` and ``get_chat_url`` drive server-side ``get-models`` and
    ``test-model`` directly against the provider's hosted origin, so any
    provider that mounts its OpenAI surface under a prefix (or at root without
    ``/v1``) must declare those paths rather than inheriting ``BaseProviderConfig``.
    """

    @pytest.mark.parametrize(
        ("provider_type", "expected_base", "expected_model_uri", "expected_chat_uri"),
        [
            (
                "gemini",
                "https://generativelanguage.googleapis.com",
                "/v1beta/openai/models",
                "/v1beta/openai/chat/completions",
            ),
            (
                "github",
                "https://models.inference.ai.azure.com",
                None,
                "/chat/completions",
            ),
            (
                "groq",
                "https://api.groq.com",
                "/openai/v1/models",
                "/openai/v1/chat/completions",
            ),
            (
                "openrouter",
                "https://openrouter.ai",
                "/api/v1/models",
                "/api/v1/chat/completions",
            ),
        ],
    )
    def test_provider_urls(
        self,
        provider_type,
        expected_base,
        expected_model_uri,
        expected_chat_uri,
    ):
        config = _config_of(provider_type)

        assert config.get_base_url() == expected_base
        assert config.get_model_url() == (expected_base, expected_model_uri)
        assert config.get_chat_url() == (expected_base, expected_chat_uri)


def _claude(**kwargs) -> ClaudeConfig:
    return ClaudeConfig(type=ModelProviderTypeEnum.CLAUDE, **kwargs)


class TestClaudeCustomUrl:
    """Pointing a Claude provider at an Anthropic-compatible endpoint.

    ai-proxy's claude provider hardcodes ``api.anthropic.com`` and has no URL
    field of its own, so one URL of ours becomes two of the plugin's. The
    endpoint has to land in two independent places -- the McpBridge registry
    (which decides where Envoy connects) and providerDomain (which decides the
    authority it sends) -- and a value that reaches only one of them is a
    request sent to the right host with the wrong Host header, or the reverse.
    """

    def test_unset_leaves_anthropic_untouched(self):
        config = _claude()

        assert config.get_base_url() == "https://api.anthropic.com"
        assert config.get_chat_url() == ("https://api.anthropic.com", "/v1/messages")
        # Nothing derived at all, so an existing provider's plugin config is
        # byte-for-byte what is already deployed.
        assert config.ai_proxy_derived_fields() == {}

    def test_the_custom_host_becomes_the_base_url(self):
        # This is what provider_registry parses, so it decides the registry's
        # domain, port, protocol, and static-vs-dns type.
        config = _claude(claudeCustomUrl="http://192.168.50.14:8080")

        assert config.get_base_url() == "http://192.168.50.14:8080"

    def test_the_plugin_knobs(self):
        config = _claude(claudeCustomUrl="http://192.168.50.14")

        # Two keys, and only two. No protocol, because a custom endpoint is
        # still exposed as OpenAI unless the operator asks for passthrough, and
        # no providerBasePath, because an endpoint at the root has no prefix to
        # prepend -- ``applyProviderBasePath`` skips a path that already starts
        # with the value, so "/" would be a no-op key in every deployed config.
        assert config.ai_proxy_derived_fields() == {
            "providerDomain": "192.168.50.14",
        }

    def test_a_port_stays_in_the_authority(self):
        # providerDomain becomes :authority verbatim; dropping the port would
        # send Host: 192.168.50.14 to a server listening on 8080.
        config = _claude(claudeCustomUrl="http://192.168.50.14:8080")

        assert config.ai_proxy_derived_fields()["providerDomain"] == (
            "192.168.50.14:8080"
        )

    def test_a_base_path_prefixes_both_the_plugin_and_our_own_calls(self):
        config = _claude(claudeCustomUrl="https://gw.example.com/anthropic/")

        assert config.ai_proxy_derived_fields()["providerBasePath"] == "/anthropic"
        # get_chat_url / get_model_url are what the server itself calls for
        # test-model and get-models, bypassing the gateway -- so the prefix has
        # to be applied here too, by us.
        assert config.get_chat_url() == (
            "https://gw.example.com",
            "/anthropic/v1/messages",
        )
        assert config.get_model_url() == (
            "https://gw.example.com",
            "/anthropic/v1/models",
        )

    def test_the_derived_fields_reach_the_ai_proxy_config(self):
        # AIProxyDefaultConfig ignores fields it does not declare, and dropping
        # these is silent: the config validates, the plugin loads, and traffic
        # goes to api.anthropic.com.
        config = _claude(claudeCustomUrl="http://192.168.50.14:8080/anthropic")

        spec = AIProxyDefaultConfig.model_validate(
            {
                "id": "provider-1",
                "type": config.type,
                **config.model_dump_with_default_override(),
            }
        ).model_dump(exclude_none=True)

        assert spec["providerDomain"] == "192.168.50.14:8080"
        assert spec["providerBasePath"] == "/anthropic"
        assert "protocol" not in spec

    def test_passthrough_is_reached_by_setting_the_plugin_field(self):
        # extra="allow" is the escape hatch for a knob we have not modelled, and
        # protocol is the one an Anthropic-compatible endpoint most often wants:
        # "original" forwards unconverted instead of round-tripping via OpenAI.
        config = _claude(claudeCustomUrl="http://192.168.50.14", protocol="original")

        spec = AIProxyDefaultConfig.model_validate(
            {
                "id": "provider-1",
                "type": config.type,
                **config.model_dump_with_default_override(),
            }
        )

        assert spec.protocol == "original"

    @pytest.mark.parametrize(
        "url",
        [
            "192.168.50.14",  # parses as a path, leaving no host at all
            "192.168.50.14:8080",  # and this one as scheme "192.168.50.14"
            "ftp://192.168.50.14",
            "/anthropic",
        ],
    )
    def test_a_url_with_no_usable_host_is_refused(self, url):
        # Accepting it would build the base URL "https://" and an McpBridge
        # registry with an empty domain, which fails at reconcile time -- far
        # from the field that caused it.
        with pytest.raises(ValueError, match="claudeCustomUrl"):
            _claude(claudeCustomUrl=url)

    @pytest.mark.parametrize(
        "url",
        [
            "http://user:pw@10.0.0.1:8080",
            "http://user@10.0.0.1:8080",
            "https://:pw@gw.example.com",
        ],
    )
    def test_credentials_in_the_url_are_refused(self, url):
        # The netloc travels on as providerDomain, which ai-proxy writes to
        # :authority verbatim -- so accepting this would send the credentials in
        # a header on every proxied request, and log them all the way along.
        with pytest.raises(ValueError, match="must not carry credentials"):
            _claude(claudeCustomUrl=url)

    @pytest.mark.parametrize(
        "url",
        [
            "http://10.0.0.1:8080?key=abc",
            "http://10.0.0.1:8080/anthropic#frag",
        ],
    )
    def test_a_query_or_fragment_is_refused(self, url):
        # Only the origin and the path are read. Accepting the rest would imply
        # it is sent, and an endpoint that needs a query parameter cannot be
        # reached this way at all.
        with pytest.raises(ValueError, match="origin and an optional path"):
            _claude(claudeCustomUrl=url)

    def test_credentials_never_reach_the_derived_fields(self):
        # The assertion the validator exists for, stated where the value is
        # consumed: nothing that could carry a secret gets this far.
        with pytest.raises(ValueError):
            _claude(claudeCustomUrl="http://user:pw@10.0.0.1:8080")

        clean = _claude(claudeCustomUrl="http://10.0.0.1:8080")

        assert clean.ai_proxy_derived_fields()["providerDomain"] == "10.0.0.1:8080"
        assert clean.get_base_url() == "http://10.0.0.1:8080"


class TestQwenDomain:
    """Pointing a Qwen provider at another DashScope-family domain.

    ``qwenDomain`` is ai-proxy's own field -- the qwen provider reads it
    directly and overwrites the Host header with it -- so unlike a custom URL
    there is nothing to derive. The domain still has to land in two
    independent places: the McpBridge registry (where Envoy connects, from
    ``get_base_url``) and the plugin config (the Host header it sends). A
    value that reaches only one of them is a request sent to the right host
    with the wrong Host header, or the reverse.
    """

    def _qwen(self, **kwargs) -> QwenConfig:
        return QwenConfig(type=ModelProviderTypeEnum.QWEN, **kwargs)

    def _spec(self, **kwargs) -> dict:
        config = self._qwen(**kwargs)
        return AIProxyDefaultConfig.model_validate(
            {
                "id": "provider-1",
                "type": config.type,
                **config.model_dump_with_default_override(),
            }
        ).model_dump(exclude_none=True)

    def test_unset_leaves_dashscope_untouched(self):
        config = self._qwen()

        assert config.get_base_url() == "https://dashscope.aliyuncs.com"
        assert config.get_chat_url() == (
            "https://dashscope.aliyuncs.com",
            "/compatible-mode/v1/chat/completions",
        )
        # No key at all, so an existing provider's plugin config is
        # byte-for-byte what is already deployed.
        assert "qwenDomain" not in self._spec()

    def test_the_domain_becomes_the_base_url(self):
        # This is what provider_registry parses, so it decides the registry's
        # domain, port, protocol, and static-vs-dns type -- the plugin only
        # rewrites the Host header, the cluster comes from the registry.
        config = self._qwen(qwenDomain="dashscope-gw.example.com")

        assert config.get_base_url() == "https://dashscope-gw.example.com"
        assert config.get_chat_url() == (
            "https://dashscope-gw.example.com",
            "/compatible-mode/v1/chat/completions",
        )
        assert config.get_model_url() == (
            "https://dashscope-gw.example.com",
            "/compatible-mode/v1/models",
        )

    def test_a_pasted_url_is_reduced_to_its_authority(self):
        # The field stores a bare host and the provider always speaks https,
        # so a URL reaching get_base_url as-is would dial https://https://…
        config = self._qwen(qwenDomain="https://maas.aliyuncs.com")

        assert config.qwenDomain == "maas.aliyuncs.com"

        with_port = self._qwen(qwenDomain="https://gw.example.com:8443/dashscope")

        assert with_port.qwenDomain == "gw.example.com:8443"
        assert with_port.get_base_url() == "https://gw.example.com:8443"

        schemeless_with_path = self._qwen(qwenDomain="maas.aliyuncs.com/v1")

        assert schemeless_with_path.qwenDomain == "maas.aliyuncs.com"

    def test_the_field_reaches_the_ai_proxy_config(self):
        # AIProxyDefaultConfig ignores fields it does not declare, and dropping
        # this one is silent: the config validates, the plugin loads, and the
        # Host header still says dashscope.aliyuncs.com.
        assert (
            self._spec(qwenDomain="dashscope-gw.example.com")["qwenDomain"]
            == "dashscope-gw.example.com"
        )

    def test_the_compatible_default_survives_the_domain(self):
        # qwenEnableCompatible rides the same dump; the domain must not shadow
        # it, or the plugin would route the native-API paths instead.
        assert (
            self._spec(qwenDomain="dashscope-gw.example.com")["qwenEnableCompatible"]
            is True
        )


class TestOpenAICustomUrlBasePath:
    """A path-prefixed ``openaiCustomUrl`` must prefix every forwarded request.

    ai-proxy's openai provider joins the custom path into its capability map
    only; anything outside it -- ``/v1/messages/count_tokens``, or
    ``/v1/messages`` under ``protocol: original`` -- is forwarded on the bare
    client path and 404s against an endpoint mounted under a prefix. The
    derived ``providerBasePath`` closes that gap, and never doubles on the
    mapped paths because the plugin prepends it only when the path does not
    already start with it.
    """

    def _openai(self, url: typing.Optional[str] = None) -> OpenAIConfig:
        return OpenAIConfig(type=ModelProviderTypeEnum.OPENAI, openaiCustomUrl=url)

    def test_unset_or_rooted_urls_derive_nothing(self):
        # No prefix to prepend: emitting the key anyway would be a no-op in
        # the plugin and noise in every deployed config's diff.
        assert self._openai().ai_proxy_derived_fields() == {}
        assert self._openai("http://10.97.14.52/v1").ai_proxy_derived_fields() == {}
        assert self._openai("http://10.97.14.52").ai_proxy_derived_fields() == {}
        # A schemeless URL parses as one long path; the host must not come
        # back out as the prefix.
        assert self._openai("10.97.14.52/v1").ai_proxy_derived_fields() == {}

    def test_a_prefix_stripping_the_v1_base_is_derived(self):
        # The URL is the full API base ending in /v1; the prefix is what
        # precedes it.
        config = self._openai("http://10.97.14.52/glm-53/v1")

        assert config.ai_proxy_derived_fields() == {"providerBasePath": "/glm-53"}

    def test_a_trailing_slash_or_deeper_prefix_survives(self):
        assert self._openai(
            "http://10.97.14.52/glm-53/v1/"
        ).ai_proxy_derived_fields() == {"providerBasePath": "/glm-53"}
        assert self._openai(
            "http://10.97.14.52/internal/glm-53/v1"
        ).ai_proxy_derived_fields() == {"providerBasePath": "/internal/glm-53"}

    def test_the_derived_field_reaches_the_ai_proxy_config(self):
        config = self._openai("http://10.97.14.52/glm-53/v1")

        spec = AIProxyDefaultConfig.model_validate(
            {
                "id": "provider-1",
                "type": config.type,
                **config.model_dump_with_default_override(),
            }
        ).model_dump(exclude_none=True)

        assert spec["providerBasePath"] == "/glm-53"
        # The plugin reads this field itself; it stays in the config.
        assert spec["openaiCustomUrl"] == "http://10.97.14.52/glm-53/v1"

    def test_an_explicit_provider_base_path_wins(self):
        # extra="allow" is the escape hatch for a knob we have not modelled;
        # a value the operator wrote must not be shadowed by the derived one.
        config = OpenAIConfig.model_validate(
            {
                "type": ModelProviderTypeEnum.OPENAI,
                "openaiCustomUrl": "http://10.97.14.52/glm-53/v1",
                "providerBasePath": "/other",
            }
        )

        assert config.model_dump_with_default_override()["providerBasePath"] == "/other"


class TestProviderConfigDiscrimination:
    """``config`` is discriminated on ``type``, so a validation failure
    surfaces as the single error of the selected provider type. The UI shows
    ``detail[0].msg`` in its toast, which is only readable if this holds --
    a bare union reports one ``literal_error`` per non-matching provider
    instead (34 of them).
    """

    @pytest.mark.parametrize(
        ("config", "message_fragment"),
        [
            (
                {"type": "claude", "claudeCustomUrl": "http://user:pw@10.0.0.1:8080"},
                "must not carry credentials",
            ),
            (
                {"type": "claude", "claudeCustomUrl": "http://10.0.0.1:8080?key=abc"},
                "origin and an optional path",
            ),
            (
                {"type": "claude", "claudeCustomUrl": "not-a-url"},
                "absolute http(s) URL",
            ),
        ],
    )
    def test_a_single_relevant_error_is_reported(self, config, message_fragment):
        with pytest.raises(ValidationError) as exc_info:
            ModelProviderCreate(
                name="p",
                config=config,
                api_tokens=[{"input": "token"}],
            )
        errors = exc_info.value.errors()
        assert len(errors) == 1
        assert message_fragment in errors[0]["msg"]

    def test_an_unknown_type_is_rejected_with_one_error(self):
        with pytest.raises(ValidationError) as exc_info:
            ModelProviderCreate(
                name="p",
                config={"type": "not-a-provider"},
                api_tokens=[{"input": "token"}],
            )
        errors = exc_info.value.errors()
        assert len(errors) == 1
        assert errors[0]["loc"] == ("config",)


class TestClaudeVersion:
    """``anthropic-version`` is sent explicitly rather than left to ai-proxy.

    The plugin defaults it to the same value today, but that default is the
    plugin's: a re-sync can move it, and the two paths into a Claude provider
    would then disagree -- the gateway on the plugin's version, get-models and
    test-model on ours. The failure that produces is a provider that tests fine
    from the UI and fails in inference, or the reverse.
    """

    def test_the_field_defaults_to_the_shared_constant(self):
        assert _claude().claudeVersion == ANTHROPIC_API_VERSION

    def test_the_route_layer_uses_the_same_constant(self):
        # The route layer must hold the same object, not its own copy of the
        # string: two definitions is what lets the two paths drift apart.
        from gpustack.routes import model_provider as route_module

        assert route_module.ANTHROPIC_API_VERSION is ANTHROPIC_API_VERSION

    def test_the_version_reaches_the_plugin_even_when_never_set(self):
        # exclude_unset drops the field default, so a provider stored before
        # this default existed dumps no version at all -- the override is what
        # keeps those on our value instead of the plugin's.
        stored_before_the_default = ClaudeConfig.model_validate(
            {"type": ModelProviderTypeEnum.CLAUDE}
        )

        values = stored_before_the_default.model_dump_with_default_override()

        assert values["claudeVersion"] == ANTHROPIC_API_VERSION

    def test_an_explicit_version_wins(self):
        config = _claude(claudeVersion="2025-01-01")

        assert config.model_dump_with_default_override()["claudeVersion"] == (
            "2025-01-01"
        )

    def test_it_survives_the_ai_proxy_config(self):
        config = _claude()

        spec = AIProxyDefaultConfig.model_validate(
            {
                "id": "provider-1",
                "type": config.type,
                **config.model_dump_with_default_override(),
            }
        )

        assert spec.claudeVersion == ANTHROPIC_API_VERSION


class TestTokenlessProvider:
    """A provider without any API token is legitimate: a self-hosted service
    may not require auth, and ping omits the Authorization header for it. So
    an empty ``api_tokens`` must survive every model the row passes through --
    in particular the public view used by list / get, where rejecting it takes
    the whole listing down for as long as that row exists."""

    def _row(self, api_tokens):
        now = datetime.now(timezone.utc)
        return ModelProvider(
            id=1,
            owner_principal_id=1,
            name="p",
            created_at=now,
            updated_at=now,
            config=OpenAIConfig(
                type=ModelProviderTypeEnum.OPENAI,
                openaiCustomUrl="http://10.0.0.1:8101/v1",
            ),
            models=[ProviderModel(name="bge-m3", category="embedding")],
            api_tokens=api_tokens,
        )

    def test_public_view_of_a_tokenless_row(self):
        public = ModelProvider._convert_to_public_class(self._row([]))

        assert public.api_tokens == []

    def test_public_view_of_a_token_bearing_row(self):
        public = ModelProvider._convert_to_public_class(self._row(["secret"]))

        assert [token.hash for token in public.api_tokens] == [
            hashlib.sha256(b"secret").hexdigest()
        ]
        assert all(token.input is None for token in public.api_tokens)

    @pytest.mark.parametrize(
        "payload,expected",
        [
            pytest.param({}, None, id="omitted-keeps-stored"),
            pytest.param({"api_tokens": None}, None, id="null-keeps-stored"),
            pytest.param({"api_tokens": []}, [], id="empty-clears"),
        ],
    )
    def test_request_side_token_semantics(self, payload, expected):
        update = ModelProviderUpdate.model_validate(
            {"name": "p", "config": {"type": "openai"}, **payload}
        )

        assert update.api_tokens == expected

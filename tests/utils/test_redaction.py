import json
from urllib.parse import quote_plus

import pytest

from gpustack.utils.command import (
    TRUST_REMOTE_CODE_PARAMS,
    find_bool_parameter,
    flatten_to_argv,
)
from gpustack.utils.redaction import (
    collect_secrets,
    credential_env_values,
    deny_legacy_trust_remote_code,
    mask_env_values,
    redact_parameters,
    redact_text,
)

_MASK = "••••••"


@pytest.mark.parametrize(
    "key,value,expected",
    [
        ("VLLM_NIXL_SIDE_CHANNEL_HOST", "10.0.0.5", "10.0.0.5"),
        ("UCX_NET_DEVICES", "mlx5_0:1", "mlx5_0:1"),
        ("NVIDIA_DISABLE_REQUIRE", "1", "1"),
        ("TOKENIZERS_PARALLELISM", "false", "false"),
        # Credential-named variables, whatever the value looks like.
        ("LMCACHE_RESP_PASSWORD", "hunter2", _MASK),
        ("AWS_ACCESS_KEY_ID", "opaque-access-key-id", _MASK),
        ("AWS_SECRET_ACCESS_KEY", "abc", _MASK),
        ("DATABASE_PASSWORD_B64", "opaque-encoded-password", _MASK),
        ("HF_TOKEN", "hf_x", _MASK),
        ("BEARER", "opaque-bearer", _MASK),
        ("HTTP_AUTH_HEADER", "opaque-auth-header", _MASK),
        ("PASS", "opaque", _MASK),
        # Suffixes the export sanitizer already treats as credentials.
        ("REDIS_PASS", "opaque", _MASK),
        ("db_pass", "opaque", _MASK),
        ("Redis_Pass", "opaque", _MASK),
        ("SERVICE_KEY", "opaque", _MASK),
        # Neutral names known to carry the Worker's credentials.
        ("OTEL_EXPORTER_OTLP_HEADERS", "authorization=Bearer abc", _MASK),
        ("OTEL_EXPORTER_OTLP_TRACES_HEADERS", "x=y", _MASK),
        ("GPUSTACK_INTERNAL", "value", _MASK),
        # Credentials embedded in an otherwise visible value.
        (
            "LMCACHE_REMOTE_URL",
            "redis://user:pw@cache:6379",
            "[redacted]",
        ),
        ("UPSTREAM", "https://user:pw@host/path", "https://***@host/path"),
        # A bare `auth` or `key` field inside an otherwise neutral value.
        ("VLLM_EXTRA_CONFIG", '{"auth": "opaque-secret"}', _MASK),
        ("SERVICE_URL", "https://host/?key=opaque-secret", _MASK),
        ("SERVICE_URL", "https://host/?api%5Fkey=opaque-secret", _MASK),
        (
            "SERVICE_URL",
            "https://host/?cache-key=index",
            "https://host/?cache-key=index",
        ),
        ("SERVICE_CONFIG", "api_key=first-canary,second-canary", _MASK),
        ("SERVICE_CONFIG", 'api_key="first-canary""second-canary"', _MASK),
        ("SERVICE_CONFIG", '{"auth":{"nested":"example-canary"}}', _MASK),
        ("SERVICE_CONFIG", r'{"api\u005fkey":"example-canary"}', _MASK),
        ("SERVICE_CONFIG", r'{"note":"api\u005fkey=example-canary"}', _MASK),
        (
            "SERVICE_CONFIG",
            r'{"endpoints":["https:\/\/user:example-canary@host/path"]}',
            _MASK,
        ),
        ("SERVICE_CONFIG", r'{"db\u002epassword":"example-canary"', _MASK),
        (
            "SERVICE_CONFIG",
            r'{"connection":{"db\u002epassword":"example-canary"},"connection":{}}',
            _MASK,
        ),
        (
            "SERVICE_CONFIG",
            '{"connection":{"mode":"fast"}}',
            '{"connection":{"mode":"fast"}}',
        ),
        # A word merely containing "key" is not a field.
        ("KV_CONNECTOR", "monkey-patch", "monkey-patch"),
        ("PROGRESS", "pass: 3", "pass: 3"),
    ],
)
def test_mask_env_values_keeps_names_and_hides_credentials(key, value, expected):
    assert mask_env_values({key: value}) == {key: expected}


def test_mask_env_values_is_idempotent():
    env = {"AWS_SECRET_ACCESS_KEY": "abc", "UCX_NET_DEVICES": "eth0"}
    assert mask_env_values(mask_env_values(env)) == mask_env_values(env)


@pytest.mark.parametrize(
    "field",
    [
        "clientSecret",
        "accessToken",
        "secretAccessKey",
        "dbPassword",
        "refreshToken",
        "someService.accessToken",
        "private_key",
        "privateKey",
        "db_pass",
        "DB_PASS",
        "OTEL_EXPORTER_OTLP_HEADERS",
        "SERVICE_KEY",
        "MANAGEMENT_KEY",
        "GPUSTACK_INTERNAL",
    ],
)
def test_structured_credential_fields_are_masked_in_both_sources(field):
    config = json.dumps({field: "structured-canary", "mode": "fast"})

    assert mask_env_values({"SERVICE_CONFIG": config}) == {"SERVICE_CONFIG": _MASK}
    parameter = flatten_to_argv(redact_parameters([f"--config={config}"]))[0]
    assert json.loads(parameter.partition("=")[2]) == {field: _MASK, "mode": "fast"}


@pytest.mark.parametrize(
    "config",
    [
        '--config={"mode": "safe", "key": "argument-canary"}',
        '--config {"mode": "safe", "auth": "argument-canary"}',
        r'--config "{\"key\":\"argument-canary\"}"',
        '--config "auth=argument-canary"',
        "--key=argument-canary",
        "--auth argument-canary",
        "--url=https://host/?key=argument-canary&mode=fast#anchor",
    ],
)
def test_redact_parameters_masks_embedded_credentials_and_preserves_argv(config):
    redacted = redact_parameters([config, "--max-tokens=4096", "--trust-remote-code"])

    assert "argument-canary" not in redacted[0]
    assert redacted[1] == "--max-tokens=4096"
    assert find_bool_parameter(redacted, ["trust-remote-code"])


@pytest.mark.parametrize("secret", ["98473129", "12.34", "true", "null"])
def test_redact_parameters_masks_known_json_scalars(secret):
    config = f'{{"values": [{secret}, 42], "mode": "fast"}}'
    redacted = redact_parameters([f"--config={config}"], (secret,))

    assert json.loads(flatten_to_argv(redacted)[0].partition("=")[2]) == {
        "values": [_MASK, 42],
        "mode": "fast",
    }


def test_redact_parameters_quotes_a_masked_json_scalar():
    parameters = ['--config {"key": 123}', "--trust-remote-code"]

    redacted = redact_parameters(parameters)

    assert flatten_to_argv(redacted) == [
        "--config",
        json.dumps({"key": _MASK}, ensure_ascii=False),
        "--trust-remote-code",
    ]
    assert find_bool_parameter(redacted, ["trust-remote-code"])


@pytest.mark.parametrize("flag", ["--auth", "--key", "--pass", "-password"])
def test_redact_parameters_masks_separate_short_credential_flags(flag):
    assert redact_parameters([flag, "argument-canary"]) == [flag, _MASK]


def test_redact_parameters_masks_single_dash_credentials_in_shell_rows():
    row = "-api-key=first-canary -password second-canary -port 8000"
    assert redact_parameters([row]) == [
        f"-api-key={_MASK} -password {_MASK} -port 8000"
    ]


@pytest.mark.parametrize(
    "row",
    [
        "--api-key=first-canary,second-canary",
        r"--api-key=first\ canary",
        '--api-key="first-canary""second-canary"',
    ],
)
def test_redact_parameters_masks_the_complete_inline_credential(row):
    assert redact_parameters([row, "--dtype float16"]) == [
        f"--api-key={_MASK}",
        "--dtype float16",
    ]


@pytest.mark.parametrize(
    "parameters",
    [
        ["--api-key=argument-canary", "/models/qwen3", "--port", "8000"],
        ["--api-key=argument-canary /models/qwen3 --port 8000"],
    ],
)
def test_inline_credential_options_preserve_following_positionals(parameters):
    assert flatten_to_argv(redact_parameters(parameters)) == [
        f"--api-key={_MASK}",
        "/models/qwen3",
        "--port",
        "8000",
    ]


def test_redact_parameters_tracks_multiple_values_across_compound_rows():
    redacted = redact_parameters(
        [
            "--dtype float16 --api-key",
            "first-canary",
            "second-canary",
            "--token third-canary fourth-canary --max-tokens=4096",
            "--trust-remote-code",
        ]
    )

    assert redacted == [
        "--dtype float16 --api-key",
        _MASK,
        _MASK,
        f"--token {_MASK} {_MASK} --max-tokens=4096",
        "--trust-remote-code",
    ]
    assert redact_parameters(redacted) == redacted


@pytest.mark.parametrize(
    "parameters",
    [
        ["--api-key '--opaque value' --port 8000 --trust-remote-code"],
        ["--api-key", "--opaque --port 8000 --trust-remote-code"],
    ],
)
def test_redact_parameters_masks_option_like_first_credential_operands(parameters):
    redacted = redact_parameters(parameters)

    assert flatten_to_argv(redacted) == [
        "--api-key",
        _MASK,
        "--port",
        "8000",
        "--trust-remote-code",
    ]
    assert find_bool_parameter(redacted, ["trust-remote-code"])


def test_redact_parameters_keeps_pending_values_after_an_option_like_known_secret():
    parameters = [
        "--api-key",
        "first-canary",
        "--known-canary",
        "third-canary",
        "--port=8000",
        "--known-canary-option=true",
    ]

    assert redact_parameters(parameters, ("--known-canary",)) == [
        "--api-key",
        _MASK,
        _MASK,
        _MASK,
        "--port=8000",
        f"{_MASK}-option=true",
    ]


def test_redact_parameters_classifies_an_option_before_masking_its_name():
    assert redact_parameters(
        ["--api-key", "argument-canary", "--port=8000"], ("--api-key",)
    ) == [_MASK, _MASK, "--port=8000"]


@pytest.mark.parametrize("separator", ["=", " "])
def test_redact_parameters_masks_nested_json_values_and_preserves_neighbors(separator):
    config = (
        '{"auth":{"value":"first-canary"},"api_key":["second-canary"],'
        '"db.password":{"nested":"third-canary"},"mode":"fast","note":"x=[\'foo\']"}'
    )
    redacted = redact_parameters(
        [f"--config{separator}{config}", "--trust-remote-code"]
    )
    operands = flatten_to_argv(redacted)
    value = operands[0].partition("=")[2] if separator == "=" else operands[1]

    assert json.loads(value) == {
        "auth": _MASK,
        "api_key": _MASK,
        "db.password": _MASK,
        "mode": "fast",
        "note": "x=['foo']",
    }
    assert find_bool_parameter(redacted, ["trust-remote-code"])
    assert redact_parameters(redacted) == redacted


def test_redact_parameters_discards_duplicate_fields_with_masked_final_values():
    config = f'{{"auth":"hidden-canary","auth":"{_MASK}","mode":"fast"}}'

    redacted = redact_parameters([f"--config={config}"])

    assert "hidden-canary" not in redacted[0]
    assert json.loads(flatten_to_argv(redacted)[0].partition("=")[2]) == {
        "auth": _MASK,
        "mode": "fast",
    }


@pytest.mark.parametrize("delimiter", [",", "]", "}"])
def test_redact_parameters_preserves_other_url_query_values(delimiter):
    parameters = [f"--url=https://host/?api_key=first{delimiter}second&mode=fast#end"]

    redacted = flatten_to_argv(redact_parameters(parameters))

    assert redacted == [f"--url=https://host/?api_key={_MASK}&mode=fast#end"]


def test_redact_parameters_masks_apostrophes_in_url_query_credentials():
    parameters = [
        "--url",
        "https://host/?api_key=first-canary'second-canary&mode=fast",
    ]

    assert redact_parameters(parameters) == [
        "--url",
        f"https://host/?api_key={_MASK}&mode=fast",
    ]


def test_redact_parameters_screens_child_command_after_separator():
    parameters = ["--", "vllm", "serve", "--api-key", "argument-canary", "--dtype=auto"]

    assert redact_parameters(parameters) == [
        "--",
        "vllm",
        "serve",
        "--api-key",
        _MASK,
        "--dtype=auto",
    ]


def test_mask_env_values_masks_aliases_of_explicit_credentials():
    env = {
        "API_TOKEN": "opaque-test-canary",
        "ALIAS": "opaque-test-canary",
        "TEST": "123",
    }

    assert mask_env_values(env) == {"API_TOKEN": _MASK, "ALIAS": _MASK, "TEST": "123"}


@pytest.mark.parametrize(
    "name", ["api%5Fkey", "db.password", "refreshToken", "X-Amz-Signature", "sig"]
)
def test_redact_parameters_masks_complete_query_values_and_retains_neighbors(name):
    url = f"https://host/?cache-key=index&{name}=example%26canary&mode=fast#section"

    assert flatten_to_argv(redact_parameters([f"--url={url}"])) == [
        f"--url=https://host/?cache-key=index&{name}={_MASK}&mode=fast#section"
    ]


def test_redact_parameters_masks_userinfo_before_parsing_query_delimiters():
    url = "https://user:part&sub=credential-canary@host/path?api%5Fkey=query-canary&mode=fast"

    assert flatten_to_argv(redact_parameters([f"--url={url}"])) == [
        f"--url=https://***@host/path?api%5Fkey={_MASK}&mode=fast"
    ]


def test_redact_parameters_classifies_query_before_masking_known_names():
    value = "https://host/?api_key=example-canary&mode=fast"

    redacted = redact_parameters([f"--url={value}"], ("api_key",))

    assert flatten_to_argv(redacted) == [
        f"--url=https://host/?{_MASK}={_MASK}&mode=fast"
    ]


def test_known_url_encoded_values_are_masked_in_arguments_and_environment():
    url = "https://host/?alias=example%2Bcanary&mode=fast"
    secrets = ("example+canary",)

    assert flatten_to_argv(redact_parameters([f"--url={url}"], secrets)) == [
        f"--url=https://host/?alias={_MASK}&mode=fast"
    ]
    assert mask_env_values({"URL": url}, secrets) == {"URL": _MASK}


def test_encoded_url_userinfo_is_masked_in_arguments_and_environment():
    public = "https%3A%2F%2Fpublic.example"
    upstream = "https%3A%2F%2Falice%3Aopaque-example%40upstream.example"
    url = f"https://host/?fallback={public}&upstream={upstream}&mode=fast"

    assert flatten_to_argv(redact_parameters([f"--url={url}"])) == [
        f"--url=https://host/?fallback={public}&upstream={_MASK}&mode=fast"
    ]
    assert mask_env_values({"URL": url}) == {"URL": _MASK}


def test_decoded_json_strings_and_duplicates_are_screened_in_both_sources():
    nested = r'{"refresh\u0054oken":"structured-canary","maxTokens":100}'
    value = json.dumps({"nested": nested, "cacheKey": "index"})
    parameter = flatten_to_argv(redact_parameters([f"--config={value}"]))[0]
    sanitized = json.loads(parameter.partition("=")[2])

    assert sanitized["cacheKey"] == "index"
    assert json.loads(sanitized["nested"]) == {"refreshToken": _MASK, "maxTokens": 100}
    assert mask_env_values({"SETTINGS": value}) == {"SETTINGS": _MASK}
    duplicate = f'{{"value":{json.dumps(nested)},"value":"public"}}'
    assert mask_env_values({"SETTINGS": duplicate}) == {"SETTINGS": _MASK}


def test_known_credentials_are_masked_in_json_keys_and_numeric_literals():
    value = '{"opaque-key":{"count":1.23e4,"limit":40},"mode":"fast"}'
    redacted = redact_parameters([f"--config={value}"], ("opaque-key", "1.23e4"))

    payload = json.loads(flatten_to_argv(redacted)[0].partition("=")[2])
    assert payload == {_MASK: {"count": _MASK, "limit": 40}, "mode": "fast"}


def test_urls_in_json_keys_are_sanitized():
    config = json.dumps({"https://user:credential-canary@host/path": "fast"})
    (parameter,) = flatten_to_argv(redact_parameters([f"--config={config}"]))

    assert json.loads(parameter.partition("=")[2]) == {"https://***@host/path": "fast"}


def test_templated_json_with_ordinary_settings_is_preserved():
    row = '--config {"prefill": {{roles.prefill.tensor_parallel_size}}, "mode": "fast"}'

    assert redact_parameters([row, "--trust-remote-code"]) == [
        row,
        "--trust-remote-code",
    ]


def test_redact_parameters_preserves_flags_following_a_custom_toggle():
    parameters = ["--auth --trust-remote-code", "--port", "8000"]

    assert redact_parameters(parameters) == parameters


def test_rebuilt_shell_row_preserves_benign_embedded_json_argument():
    row = "--password synthetic-canary --option=VAR={\"note\": \"Ada's model\"} --trust-remote-code"
    original = flatten_to_argv([row])
    expected = [original[0], _MASK, *original[2:]]

    assert flatten_to_argv(redact_parameters([row])) == expected


def test_generic_redaction_preserves_cache_keys_and_progress_counts():
    text = "pass: 3, key: cache-index, --cache-key cache-index"
    parameters = ["--cache-key=cache-index", "--auth-cache-key=cache-index"]

    assert redact_text(text) == text
    assert redact_parameters(parameters) == parameters


def test_operational_environment_values_do_not_mask_other_launch_settings():
    env = {
        "GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_TIMEOUT": "1",
        "GPUSTACK_PORT": "8000",
        "GPUSTACK_DEBUG": "false",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "false",
        "GPUSTACK_OPAQUE_RUNTIME_SETTING": "/var/cache/models",
        "VLLM_SKIP_TOKENIZER_INIT": "1",
        "TOKENIZER_MODE": "auto",
        "NCCL_IB_PKEY": "0",
        "CACHE_KEY": "local-model-index",
        "GUIDELLM__MAX_TOKENS": "128",
        "AUTH_ENABLED": "false",
        "OMP_NUM_THREADS": "1",
        "UCX_NET_DEVICES": "mlx5_0:1",
        "VLLM_NIXL_SIDE_CHANNEL_HOST": "10.0.0.1",
    }
    args = [
        "--tensor-parallel-size 1",
        "--gpu-memory-utilization 0.1",
        "--dtype auto",
        "--enable-auto-tool-choice",
        "--host=0.0.0.0",
        "--model=/var/cache/models",
    ]

    assert credential_env_values(env) == ()
    assert redact_parameters(args, credential_env_values(env)) == args
    assert mask_env_values(env) == {
        key: (
            _MASK
            if key.startswith("GPUSTACK_")
            or key in {"HF_HUB_DISABLE_IMPLICIT_TOKEN", "CACHE_KEY"}
            else value
        )
        for key, value in env.items()
    }


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("DATABASE_KEY", "credential-canary"),
        ("APP_KEY", "app-credential-canary"),
        ("API_KEY", "123456789"),
        ("REDIS_PASSWORD", "739281"),
        ("REDIS_PASSWORD", "q"),
        ("API_KEY", "xy"),
        ("HF_TOKEN", "abc"),
    ],
)
def test_explicit_credentials_are_masked_under_other_names(name, value):
    env = {name: value, "ALIAS": value, "GPUSTACK_DEBUG": "true"}

    assert credential_env_values(env) == (value,)
    assert mask_env_values(env) == {
        name: _MASK,
        "ALIAS": _MASK,
        "GPUSTACK_DEBUG": _MASK,
    }
    assert redact_parameters([f"--label={value}"], credential_env_values(env)) == [
        f"--label={_MASK}"
    ]


def test_collect_secrets_keeps_numeric_credentials_and_ignores_common_settings():
    env = {
        "REDIS_PASSWORD": "739281",
        "GPUSTACK_PORT": "8000",
        "GPUSTACK_DEBUG": "false",
        "TOKENIZER_MODE": "auto",
        "ACCESS_TOKEN": _MASK,
    }
    secrets = collect_secrets({"env": env})

    assert secrets == ("739281",)
    assert redact_text("cache listener 8000, credential 739281", secrets) == (
        f"cache listener 8000, credential {_MASK}"
    )


@pytest.mark.parametrize(
    "name",
    [
        "cache_key",
        "cache-key",
        "cacheKey",
        "lookup_key",
        "eos_token",
        "bosToken",
        "pad-token",
        "fusion_pass",
    ],
)
def test_public_structured_fields_are_preserved_across_naming_conventions(name):
    payload = json.dumps({name: "public-value", "api_key": "argument-canary"})
    parameters = [f"--config={payload}", f"--settings.{name}=public-value"]

    redacted = flatten_to_argv(redact_parameters(parameters))

    assert json.loads(redacted[0].partition("=")[2]) == {
        name: "public-value",
        "api_key": _MASK,
    }
    assert redacted[1] == f"--settings.{name}=public-value"


@pytest.mark.parametrize("flag", ["-password", "-api-key", "-auth", "--key"])
def test_embedded_credential_flags_are_masked(flag):
    command = f"serve {flag} argument-canary --port 8000"

    assert redact_text(command) == f"serve {flag} {_MASK} --port 8000"
    assert mask_env_values({"OPTIONS": command}) == {"OPTIONS": _MASK}
    assert redact_parameters(["--options", command]) == ["--options", _MASK]


@pytest.mark.parametrize("flag", ["--settings.api_key", "--ServerApp.token"])
def test_redact_parameters_masks_dotted_credentials(flag):
    assert redact_parameters([f"{flag}=opaque-value", flag, "opaque-value"]) == [
        f"{flag}={_MASK}",
        flag,
        _MASK,
    ]
    public = ["--settings.cache-key=index", "--ServerApp.port", "8000"]
    assert redact_parameters(public) == public


@pytest.mark.parametrize(
    "option", ["--pass=opaque-value", "--settings.api_key opaque-value"]
)
def test_embedded_credential_options_are_masked(option):
    command = f"client {option}"
    assert mask_env_values({"EXTRA_ARGS": command}) == {"EXTRA_ARGS": _MASK}
    assert redact_parameters(["--options", command]) == ["--options", _MASK]


@pytest.mark.parametrize(
    "option",
    ["--ctx.auth=opaque", '--ctx.pass="two words"', "-ctx.key=opaque", "--auth=opaque"],
)
def test_redact_text_masks_inline_credential_flags(option):
    command = f"client {option} --port 8000"
    flag = option.split("=", 1)[0]
    assert redact_text(command) == f"client {flag}={_MASK} --port 8000"
    assert redact_text(command, keep_keys=False) == "client [redacted] --port 8000"


@pytest.mark.parametrize(
    "config", ['{"proxyPassword":"opaque"}', r'[{"proxy\u0050assword":"opaque"}]']
)
def test_encoded_query_json_is_screened_in_arguments_and_environment(config):
    public = quote_plus('{"mode":"fast"}')
    url = f"https://host/?config={quote_plus(config)}&public={public}"

    assert flatten_to_argv(redact_parameters([f"--url={url}"])) == [
        f"--url=https://host/?config={_MASK}&public={public}"
    ]
    assert mask_env_values({"URL": url}) == {"URL": _MASK}
    safe = f"https://host/?public={public}"
    assert mask_env_values({"URL": safe}) == {"URL": safe}


def test_runtime_settings_do_not_mask_unrelated_launch_values():
    env = {
        "GPUSTACK_MODEL_RUNTIME_UID": "0",
        "GPUSTACK_MODEL_RUNTIME_SHM_SIZE_GIB": "1",
        "GPUSTACK_API_TOKEN": "token-canary",
    }
    args = ["--host=0.0.0.0", "--tensor-parallel-size=1"]
    assert redact_parameters(args, credential_env_values(env)) == args
    assert mask_env_values({**env, "COPY": "token-canary", "PORT": "1000"}) == {
        **dict.fromkeys(env, _MASK),
        "GPUSTACK_MODEL_RUNTIME_SHM_SIZE_GIB": "1",
        "COPY": _MASK,
        "PORT": "1000",
    }


_REPORTED_SETTINGS = [
    "GPUSTACK_DISABLE_METRICS",
    "GPUSTACK_HOST_IPC",
    "GPUSTACK_MANUAL_DP",
    "GPUSTACK_MODEL_RAM_CLAIM",
    "GPUSTACK_MODEL_RUNTIME_SHM_SIZE_GIB",
    "GPUSTACK_MODEL_VRAM_CLAIM",
]


@pytest.mark.parametrize("name", _REPORTED_SETTINGS)
def test_settings_that_change_how_an_engine_performs_are_reported(name):
    for value in ("1", "0.5", "68719476736", "true", "False", " on "):
        assert mask_env_values({name: value}) == {name: value}
    for value in (
        "",
        "secret-canary",
        "sk-canary",
        "true canary",
        "64GiB",
        "1\ncanary",
        "1234567890123456789012",
        "https://user:canary@host",
    ):
        assert mask_env_values({name: value}) == {name: _MASK}
    # A number that is known to be a secret stays one.
    env = {name: "739281", "REDIS_PASSWORD": "739281"}
    assert mask_env_values(env) == dict.fromkeys(env, _MASK)


@pytest.mark.parametrize(
    "name",
    [
        "GPUSTACK_BACKEND_DEPS",
        "GPUSTACK_PORT",
        "GPUSTACK_TOKEN",
        "GPUSTACK_HOST_IPC_TOKEN",
        "gpustack_host_ipc_key",
    ],
)
def test_other_internal_settings_stay_masked(name):
    assert mask_env_values({name: "1"}) == {name: _MASK}


@pytest.mark.parametrize("option", ["--auth-headers", "--http-auth-header", "--bearer"])
def test_named_header_operands_are_fully_masked(option):
    value = "X-Custom=opaque-value"
    assert redact_parameters([option, value, f"{option}={value}", "--port=80"]) == [
        option,
        _MASK,
        f"{option}={_MASK}",
        "--port=80",
    ]


@pytest.mark.parametrize(
    "name,source",
    [
        ("VLLM_EXTRA_CONFIG", '{"nested":[{"api_key":"opaque-value","mode":"fast"}]}'),
        ("CONFIG", '{"auth":{"custom":"opaque-value"},"auth":{}}'),
        ("OTEL_EXPORTER_OTLP_HEADERS", "Authorization=Bearer%20opaque-value,x=test"),
        ("HTTP_AUTH_HEADERS", "X-Custom=Basic%20opaque-value"),
        ("VLLM_CONFIG", '{"auth_headers":"X-API-Key=opaque-value"}'),
        ("HTTP_AUTH_HEADERS", '{"X-API-Key":"opaque-value"}'),
        ("OPTIONS", "Authorization: Bearer opaque-value"),
        ("URL", "https://host/?proxy=https%3A%2F%2Falice%3Aopaque-value%40host"),
        ("URL", "https://host/?sig=opaque%2Dvalue&mode=fast"),
        ("URL", "https://host/?config=" + quote_plus('{"password":"opaque-value"}')),
    ],
)
def test_embedded_credentials_are_masked_across_fields(name, source):
    env = {name: source, "ALIAS": "opaque-value", "MODE": "fast"}
    assert mask_env_values(env) == {name: _MASK, "ALIAS": _MASK, "MODE": "fast"}
    args = ["--config", '{"alias":"opaque-value","mode":"fast"}']
    result = redact_parameters(args, credential_env_values(env))
    assert json.loads(result[1]) == {"alias": _MASK, "mode": "fast"}


def test_common_env_values_and_header_metadata_do_not_mask_runtime_settings():
    env = {
        "VLLM_EXTRA_CONFIG": '{"auth":{"enabled":false,"retries":1,"token":null}}',
        "OTEL_EXPORTER_OTLP_HEADERS": (
            "Authorization=Bearer%20opaque-canary,X-Scope-OrgID=default,x-env=test,x-ver=1"
        ),
        "HTTP_AUTH_HEADERS": '{"X-API-Key":"header-canary","X-Env":"staging"}',
        "DISABLE_AUTH": "true",
        "SKIP_AUTH": "1",
        "SHM_KEY": "0",
        "HF_TOKEN": "false",
        "ACCESS_TOKEN": "0",
        "SERVICE_API_KEY": "1",
        "API_KEY": "***",
    }
    runtime_env = {
        "VLLM_USE_V1": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "VLLM_MODE": "staging",
    }
    args = [
        "--host=0.0.0.0",
        "--gpu-memory-utilization=0.1",
        "--tensor-parallel-size=1",
        "--model-tag=latest",
        "--model=/models/qwen-test",
        "--served-model-name=default",
        '--kv-transfer-config={"enabled":false,"attempts":1,"connector":null}',
    ]

    launch_env = {**env, **runtime_env}
    for secrets in (
        credential_env_values(launch_env),
        collect_secrets({"env": launch_env}),
    ):
        assert redact_parameters(args, secrets) == args
        assert redact_text("staging latest 0 1 false null", secrets) == (
            "staging latest 0 1 false null"
        )
        assert redact_text("opaque-canary header-canary", secrets) == f"{_MASK} {_MASK}"
    assert mask_env_values(launch_env) == {**dict.fromkeys(env, _MASK), **runtime_env}


@pytest.mark.parametrize("username", ["default", "root", "user", "token", "%74oken"])
def test_generic_url_accounts_do_not_mask_option_names_or_operational_values(username):
    url = f"https://{username}:opaque-canary@host/path"
    env = {"UPSTREAM_URL": url, "LABEL": "opaque-canary"}
    args = [
        "--tokenizer=/root/models/qwen",
        "--max-num-batched-tokens=8192",
        "--served-model-name=default",
        "--label=opaque-canary",
    ]

    assert mask_env_values(env) == {
        "UPSTREAM_URL": "https://***@host/path",
        "LABEL": _MASK,
    }
    assert redact_parameters(args, credential_env_values(env)) == [
        *args[:-1],
        f"--label={_MASK}",
    ]


@pytest.mark.parametrize(
    "row",
    [
        "--trust-remote-code false --trust-remote-code",
        "--no-trust-remote-code --trust_remote_code=true",
        "--trust_remote_code true --trust-remote-code=false",
    ],
)
def test_denied_trust_applies_to_both_reading_orders(row):
    reported = deny_legacy_trust_remote_code([row])
    for last in (False, True):
        assert not find_bool_parameter(
            reported, TRUST_REMOTE_CODE_PARAMS, last_wins=last
        )


@pytest.mark.parametrize(
    "alias", ["al%69ce", "alice", "opaque%3Apass+word", "opaque:pass+word"]
)
def test_url_credentials_are_masked_across_fields(alias):
    env = {
        "UPSTREAM_URL": "https://al%69ce:opaque%3Apass+word@host/path",
        "LABEL": alias,
        "MODE": "fast",
    }
    assert mask_env_values(env) == {
        "UPSTREAM_URL": "https://***@host/path",
        "LABEL": _MASK,
        "MODE": "fast",
    }
    assert redact_parameters([f"--label={alias}"], credential_env_values(env)) == [
        f"--label={_MASK}"
    ]


def test_option_names_mask_embedded_credentials_without_matching_short_substrings():
    env = {"API_KEY": "opaque-canary", "DB_PASSWORD": "ort"}
    for secrets in (credential_env_values(env), collect_secrets({"env": env})):
        assert redact_parameters(
            ["--my-api-opaque-canary=fast", "--port=8000", "--label=ort"],
            secrets,
            tokenized=True,
        ) == [f"--my-api-{_MASK}=fast", "--port=8000", f"--label={_MASK}"]


@pytest.mark.parametrize("username", ["admin", "%74oken", "git"])
def test_generic_username_without_password_is_only_masked_in_url(username):
    env = {"URL": f"https://{username}@host", "LABEL": "admin token git"}
    assert credential_env_values(env) == ()
    assert mask_env_values(env) == {"URL": "https://***@host", "LABEL": env["LABEL"]}

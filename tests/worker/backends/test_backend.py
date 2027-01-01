import argparse
import json
import logging
import types
import os
import pickle
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from gpustack.config.config import Config
from gpustack.schemas.inference_backend import (
    InferenceBackend,
    ParameterFormatEnum,
    VersionConfig,
    VersionConfigDict,
)
from gpustack.schemas.cache_services import CacheConfigSnapshot
from gpustack.schemas.models import (
    BackendEnum,
    CategoryEnum,
    ComputedResourceClaim,
    DisaggregationSpec,
    ExtendedKVCacheConfig,
    KVCacheModeEnum,
    PDModeEnum,
    RoleSpec,
    SpeculativeConfig,
)
from gpustack.utils.config import apply_registry_override_to_image
from gpustack.envs import ENABLE_CUDA_MINOR_VERSION_COMPATIBILITY_ENV as _KNOB
from gpustack.worker.backends.base import (
    InferenceServer,
    is_ascend,
    is_ascend_310p,
    is_ascend_a5,
    read_lora_max_rank,
    _parse_image_cuda_version,
)
from gpustack.worker.backends.custom import CustomServer
from gpustack.worker.backends.sglang import (
    SGLangServer,
    extend_sglang_mounted_lora_arguments,
    get_access_log_arguments as get_sglang_access_log_arguments,
    get_auto_parallelism_arguments as get_sglang_auto_parallelism_arguments,
    get_cache_report_arguments as get_sglang_cache_report_arguments,
)
from gpustack.worker.backends.vllm import (
    VLLMServer,
    extend_vllm_mounted_lora_arguments,
    _round_up_vllm_lora_rank,
    get_access_log_arguments as get_vllm_access_log_arguments,
    get_cache_report_arguments as get_vllm_cache_report_arguments,
)
from gpustack.worker.backends.vox_box import VoxBoxServer
from gpustack.utils.vllm_topology import vllm_lb_mode, external_lb_parallelism
from gpustack_runtime.deployer import (
    Container,
    ContainerEnv,
    ContainerExecution,
    WorkloadPlan,
)
from gpustack.schemas.models import (
    DistributedServers,
    PortBand,
    ModelInstanceSubordinateWorker,
)
from tests.utils.model import new_model, new_model_instance

_TRACE_COLLECTOR = "collector.internal:4317"
_LOCAL_TRACE_PROXY = "127.0.0.1:45123"
_ENGINE_SETUP = {
    "vllm": (VLLMServer, BackendEnum.VLLM, "0.32.0", PDModeEnum.VLLM_NIXL),
    "sglang": (
        SGLangServer,
        BackendEnum.SGLANG,
        "0.5.22",
        PDModeEnum.SGLANG_MOONCAKE,
    ),
}
_NATIVE_LOG_FLAGS = {
    "vllm": ["--enable-log-requests", "--max-log-len", "0"],
    "sglang": [
        "--log-requests",
        "--log-requests-level",
        "0",
        "--log-requests-format",
        "json",
    ],
}


def _capture_observable_engine_launch(
    tmp_path,
    engine,
    *,
    logs=True,
    log_endpoint="http://collector.internal:4318/v1/logs",
    traces=True,
    role=None,
    parameters=None,
    model_env=None,
    image_override=None,
    version_override=None,
    version_configs=None,
    backend_version_image=None,
    independent_backend=None,
    run_command=None,
    mounted_loras=None,
    entrypoint=None,
    device_info=None,
    local_trace_proxy=False,
    trace_tls=False,
    disable_tracing=False,
    resource_claim=None,
):
    cls, backend, version, recipe = _ENGINE_SETUP[engine]
    server = cls.__new__(cls)
    server._backend_family = backend
    server._config = Config(
        data_dir=str(tmp_path),
        log_otlp_endpoint=log_endpoint if logs else None,
        trace_otlp_endpoint=_TRACE_COLLECTOR if traces else None,
        trace_otlp_tls_dir=str(tmp_path / "tls") if trace_tls else None,
        disable_tracing=disable_tracing,
    )
    if local_trace_proxy:
        server._config._local_trace_proxy_endpoint = _LOCAL_TRACE_PROXY
        server._clientset = types.SimpleNamespace(
            headers={"Authorization": "Bearer worker-key"}
        )
    effective_version = version_override or version
    version_configs = dict(version_configs or {})
    if entrypoint or backend_version_image:
        version_configs[effective_version] = VersionConfig(
            image_name=backend_version_image,
            entrypoint=shlex.join(entrypoint) if entrypoint else None,
        )
    server.inference_backend = (
        InferenceBackend(
            backend_name=independent_backend or backend,
            backend_family=backend if independent_backend else None,
            default_version=effective_version,
            version_configs=VersionConfigDict(root=version_configs),
        )
        if run_command or version_configs
        else None
    )
    server._model_path = "/models/llm"
    server._worker = types.SimpleNamespace(id=1, ip="192.168.50.10")
    instance = new_model_instance(
        1,
        "llm-1",
        1,
        worker_id=1,
        gpu_indexes=[0],
        computed_resource_claim=resource_claim,
    )
    instance.port = 40000
    instance.ports = [40000]
    instance.mounted_loras = mounted_loras
    server._model_instance = instance
    server._model = new_model(
        1,
        "llm",
        huggingface_repo_id="org/llm",
        backend=independent_backend or backend,
        backend_parameters=parameters or [],
        backend_version=version_override or version,
        image_name=image_override,
        run_command=run_command,
        env=model_env or {},
    )
    if role:
        instance.role = role
        instance.group_id = "group-1"
        instance.named_ports = {
            "kv_side_channel": PortBand(base=45000, count=1),
            "bootstrap": PortBand(base=45001, count=1),
        }
        server._model.roles = [
            RoleSpec(name=name) for name in ("prefill", "decode", "router")
        ]
        server._model.disaggregation = DisaggregationSpec(mode=recipe)
        server._pd_template_variables = lambda: {"net_device": "eth0"}
    server._get_serving_port = lambda: instance.port
    server._get_device_info = lambda: device_info or ("cuda", "13.0", None)
    server._get_selected_gpu_devices = lambda: [
        types.SimpleNamespace(
            index=0,
            vendor=("Huawei" if device_info and device_info[0] == "cann" else "NVIDIA"),
            arch_family=device_info[2] if device_info else None,
        )
    ]
    server._fetch_runner_overrides = lambda: []
    server._fallback_registry = "docker.io"
    server._get_serving_command_script = lambda _: None
    server._update_model_backend_service_version = lambda _: None
    server._get_configured_env = lambda **_: dict(model_env or {})
    server._derive_max_model_len = lambda: None
    server._get_model_architecture = lambda: []
    server._get_speculative_arguments = lambda: []
    server._get_hicache_arguments = lambda: []
    launch, instance_update = {}, {}
    server._update_model_instance = lambda _, **kwargs: instance_update.update(kwargs)
    server._create_workload = lambda **kwargs: launch.update(kwargs)
    from unittest.mock import patch

    with patch(
        "gpustack.worker.backends.base.platform.system_arch", return_value="linux/amd64"
    ):
        server._start()
    return launch, instance_update.get("injected_backend_parameters") or []


@pytest.mark.parametrize(
    "explicit", [None, "--mem-fraction-static", "--mem_fraction_static"]
)
def test_sglang_launch_uses_persisted_fraction_unless_explicit(tmp_path, explicit):
    claim = ComputedResourceClaim(
        vram={0: 18 * 1024**3},
        vram_utilization=0.75,
        vram_utilization_reason="shared GPU",
    )
    restored = ComputedResourceClaim.model_validate_json(claim.model_dump_json())
    assert restored == claim
    launch, _ = _capture_observable_engine_launch(
        tmp_path,
        "sglang",
        parameters=[explicit, "0.6"] if explicit else [],
        resource_claim=restored,
    )
    args = launch["command_args"]
    flag = explicit or "--mem-fraction-static"
    assert (
        args.count("--mem-fraction-static") + args.count("--mem_fraction_static") == 1
    )
    assert args[args.index(flag) + 1] == ("0.6" if explicit else "0.75")


@pytest.mark.parametrize("engine", _ENGINE_SETUP)
@pytest.mark.parametrize(
    "logs,traces", [(False, False), (True, False), (False, True), (True, True)]
)
@pytest.mark.parametrize("disabled", [None, "0", "1", "true"])
def test_engine_observability_switches(tmp_path, engine, logs, traces, disabled):
    launch, injected = _capture_observable_engine_launch(
        tmp_path,
        engine,
        logs=logs,
        traces=traces,
        model_env={"GPUSTACK_DISABLE_ENGINE_TRACING": disabled} if disabled else {},
    )
    traces = traces and disabled not in ("1", "true")
    arguments = launch["command_args"]
    assert (_NATIVE_LOG_FLAGS[engine][0] in arguments) is logs
    assert ("--otlp-traces-endpoint" in arguments) is traces
    if logs:
        assert all(argument in arguments for argument in _NATIVE_LOG_FLAGS[engine])
        assert any(_NATIVE_LOG_FLAGS[engine][0] in item for item in injected)
    if traces:
        assert (
            arguments[arguments.index("--otlp-traces-endpoint") + 1] == _TRACE_COLLECTOR
        )
        assert any("--otlp-traces-endpoint" in item for item in injected)
        assert launch["env"]["OTEL_RESOURCE_ATTRIBUTES"] == (
            "gpustack.engine_instance_id=1,gpustack.engine_instance_name=llm-1"
            ",gpustack.model_id=1,gpustack.engine_role=engine"
        )
    assert launch["env"].get("OTEL_SERVICE_NAME") == (engine if traces else None)
    if engine == "sglang":
        assert ("--enable-trace" in arguments) is traces
        assert launch["env"].get("SGLANG_LOG_REQUEST_HEADERS") == (
            "x-request-id" if logs else None
        )
        assert launch["env"].get("SGLANG_TRACE_LEVEL") == ("1" if traces else None)


@pytest.mark.parametrize("engine", _ENGINE_SETUP)
def test_independent_engine_version_key_does_not_enable_observability(tmp_path, engine):
    launch, _ = _capture_observable_engine_launch(
        tmp_path,
        engine,
        independent_backend="vendor",
        version_override="26.0.0",
        backend_version_image="vendor/engine:26.0.0",
    )
    assert _NATIVE_LOG_FLAGS[engine][0] not in launch["command_args"]
    assert "--otlp-traces-endpoint" not in launch["command_args"]


@pytest.mark.parametrize("engine", _ENGINE_SETUP)
def test_invalid_log_endpoint_skips_engine_logging_but_preserves_tracing(
    tmp_path, engine
):
    launch, _ = _capture_observable_engine_launch(
        tmp_path, engine, log_endpoint="http://collector:4318"
    )
    assert _NATIVE_LOG_FLAGS[engine][0] not in launch["command_args"]
    assert "SGLANG_LOG_REQUEST_HEADERS" not in launch["env"]
    assert "--otlp-traces-endpoint" in launch["command_args"]


@pytest.mark.parametrize("engine", _ENGINE_SETUP)
@pytest.mark.parametrize(
    "receiver,options,expected_endpoint",
    [
        ("builtin", {}, None),
        ("builtin", {"local_trace_proxy": True}, _LOCAL_TRACE_PROXY),
        ("tls", {}, None),
        ("tls", {"local_trace_proxy": True}, _LOCAL_TRACE_PROXY),
        ("plaintext", {}, _TRACE_COLLECTOR),
        ("plaintext", {"local_trace_proxy": True}, _LOCAL_TRACE_PROXY),
        ("tls", {"disable_tracing": True}, None),
        ("tls", {"model_env": {"GPUSTACK_DISABLE_ENGINE_TRACING": "true"}}, None),
    ],
)
def test_engine_tracing_requires_local_proxy_for_tls_collector(
    tmp_path, monkeypatch, caplog, engine, receiver, options, expected_endpoint
):
    monkeypatch.delenv("GPUSTACK_RUN_DIR", raising=False)
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    if receiver == "builtin":
        monkeypatch.setenv("GPUSTACK_RUN_DIR", str(tmp_path / "run"))
    launch, injected = _capture_observable_engine_launch(
        tmp_path,
        engine,
        traces=receiver != "builtin",
        trace_tls=receiver == "tls",
        **options,
    )
    arguments = launch["command_args"]
    assert _NATIVE_LOG_FLAGS[engine][0] in arguments
    if expected_endpoint is None:
        assert "--otlp-traces-endpoint" not in arguments
        assert "OTEL_SERVICE_NAME" not in launch["env"]
        assert "--enable-trace" not in arguments
    else:
        assert (
            arguments[arguments.index("--otlp-traces-endpoint") + 1]
            == expected_endpoint
        )
    assert any("--otlp-traces-endpoint" in item for item in injected) is bool(
        expected_endpoint
    )
    warnings = [m for m in caplog.messages if "Skipping automatic engine tracing" in m]
    assert bool(warnings) is (expected_endpoint is None and not options)
    if warnings:
        assert "Restart the instance after the proxy recovers" in warnings[0]


@pytest.mark.parametrize("engine", _ENGINE_SETUP)
@pytest.mark.parametrize("role", ["prefill", "decode"])
@pytest.mark.parametrize("logs", [False, True])
def test_engine_observability_with_pd_recipe(tmp_path, engine, role, logs):
    launch, _ = _capture_observable_engine_launch(
        tmp_path, engine, role=role, logs=logs
    )
    arguments = launch["command_args"]
    assert arguments.count(_NATIVE_LOG_FLAGS[engine][0]) == int(logs)
    assert arguments.count("--otlp-traces-endpoint") == 1
    assert arguments[arguments.index("--otlp-traces-endpoint") + 1] == _TRACE_COLLECTOR
    assert launch["env"]["OTEL_SERVICE_NAME"] == f"{engine}.{role}"
    assert f"gpustack.engine_role={role}" in launch["env"]["OTEL_RESOURCE_ATTRIBUTES"]
    if engine == "vllm":
        value = arguments[arguments.index("--kv-transfer-config") + 1]
        assert json.loads(value)["kv_role"] == (
            "kv_producer" if role == "prefill" else "kv_consumer"
        )
    else:
        assert arguments[arguments.index("--disaggregation-mode") + 1] == role
        assert arguments.count("--enable-trace") == 1
        assert launch["env"]["SGLANG_TRACE_LEVEL"] == "1"


@pytest.mark.parametrize(
    "engine,parameters,model_env,logs,traces",
    [
        ("vllm", ["--no_enable_log_requests"], {}, False, True),
        ("vllm", ["--disable-log-requests"], {}, False, True),
        ("vllm", ["--enable-log-outputs"], {}, False, True),
        (
            "vllm",
            [],
            {"VLLM_LOGGING_CONFIG_PATH": "/etc/vllm/logging.json"},
            False,
            True,
        ),
        ("vllm", ["--otlp_traces_endpoint=other:4317"], {}, True, False),
        ("vllm", [], {"OTEL_EXPORTER_OTLP_ENDPOINT": "http://other:4318"}, True, False),
        ("vllm", [], {"OTEL_EXPORTER_OTLP_PROTOCOL": "http/protobuf"}, True, False),
        (
            "vllm",
            [],
            {
                "OTEL_EXPORTER_OTLP_PROTOCOL": "http/protobuf",
                "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL": "grpc",
            },
            True,
            True,
        ),
        ("sglang", ["--log-requests-format=text"], {}, False, True),
        ("sglang", [], {"SGLANG_LOG_REQUEST_HEADERS": "authorization"}, False, True),
        ("sglang", [], {"SGLANG_TRACE_LEVEL": "3"}, True, True),
        (
            "sglang",
            ["--enable-trace", "--otlp-traces-endpoint=other:4317"],
            {},
            True,
            False,
        ),
        ("sglang", ["--enable-trace"], {}, True, False),
        (
            "sglang",
            [],
            {"OTEL_EXPORTER_OTLP_ENDPOINT": "http://other:4318"},
            True,
            False,
        ),
        ("sglang", [], {"OTEL_EXPORTER_OTLP_PROTOCOL": "http/protobuf"}, True, False),
        (
            "sglang",
            [],
            {"OTEL_EXPORTER_OTLP_TRACES_PROTOCOL": "http/protobuf"},
            True,
            False,
        ),
        (
            "sglang",
            [],
            {
                "OTEL_EXPORTER_OTLP_PROTOCOL": "http/protobuf",
                "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL": "grpc",
            },
            True,
            True,
        ),
        ("vllm", ["--config /etc/engine.yaml"], {}, False, False),
        ("sglang", ["--config=/etc/engine.yaml"], {}, False, False),
    ],
)
def test_engine_observability_respects_explicit_settings(
    tmp_path, engine, parameters, model_env, logs, traces
):
    launch, injected = _capture_observable_engine_launch(
        tmp_path, engine, parameters=parameters, model_env=model_env
    )
    assert any(_NATIVE_LOG_FLAGS[engine][0] in item for item in injected) is logs
    assert any("--otlp-traces-endpoint" in item for item in injected) is traces
    assert (_TRACE_COLLECTOR in launch["command_args"]) is traces
    assert all(launch["env"].get(key) == value for key, value in model_env.items())


@pytest.mark.parametrize("engine", _ENGINE_SETUP)
def test_tls_collector_guard_preserves_explicit_engine_trace_settings(tmp_path, engine):
    parameters = ["--otlp-traces-endpoint=custom:4317"]
    if engine == "sglang":
        parameters.append("--enable-trace")
    model_env = {
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "https://custom:4317",
        "OTEL_EXPORTER_OTLP_TRACES_INSECURE": "false",
    }
    launch, injected = _capture_observable_engine_launch(
        tmp_path, engine, trace_tls=True, parameters=parameters, model_env=model_env
    )
    assert all(parameter in launch["command_args"] for parameter in parameters)
    assert all(launch["env"].get(key) == value for key, value in model_env.items())
    assert not any("--otlp-traces-endpoint" in item for item in injected)


@pytest.mark.parametrize(
    ("rust_frontend", "expect_injected"),
    [
        ("1", False),
        (" 1 ", False),
        ("0", True),
        ("true", True),
        ("false", True),
        ("auto", True),
        (None, True),
    ],
)
def test_vllm_rust_frontend_skips_auto_engine_tracing(
    tmp_path, caplog, rust_frontend, expect_injected
):
    model_env = (
        {"VLLM_USE_RUST_FRONTEND": rust_frontend} if rust_frontend is not None else {}
    )
    with caplog.at_level(logging.INFO, logger="gpustack.worker.backends.vllm"):
        launch, injected = _capture_observable_engine_launch(
            tmp_path, "vllm", logs=True, traces=True, model_env=model_env
        )
    arguments = launch["command_args"]
    assert _NATIVE_LOG_FLAGS["vllm"][0] in arguments
    assert ("--otlp-traces-endpoint" in arguments) is expect_injected
    assert any("--otlp-traces-endpoint" in item for item in injected) is expect_injected
    if expect_injected:
        assert (
            arguments[arguments.index("--otlp-traces-endpoint") + 1] == _TRACE_COLLECTOR
        )
        assert not any(
            "Skipping automatic engine tracing" in msg for msg in caplog.messages
        )
    else:
        assert "OTEL_SERVICE_NAME" not in launch["env"]
        assert "OTEL_RESOURCE_ATTRIBUTES" not in launch["env"]
        assert "OTEL_EXPORTER_OTLP_TRACES_HEADERS" not in launch["env"]
        assert any(
            "Skipping automatic engine tracing" in msg
            and "VLLM_USE_RUST_FRONTEND" in msg
            for msg in caplog.messages
        )


@pytest.mark.parametrize(
    "version,rust,auto",
    [
        ("1.0.0", "1", False),
        ("1.0.0", "true", False),
        ("1.0.0", "YES", False),
        ("1.0.0", "y", False),
        ("1.0.0", "on", False),
        ("1.0.0", "0", True),
        ("0.5.23", "1", True),
    ],
)
def test_sglang_rust_frontend_skips_auto_engine_tracing(tmp_path, version, rust, auto):
    launch, _ = _capture_observable_engine_launch(
        tmp_path,
        "sglang",
        version_override=version,
        model_env={"SGLANG_RUST_SERVER": rust},
        local_trace_proxy=True,
    )
    args = launch["command_args"]
    assert "--log-requests" in args
    assert launch["env"]["SGLANG_LOG_REQUEST_HEADERS"] == "x-request-id"
    assert ("--enable-trace" in args) is auto
    assert ("--otlp-traces-endpoint" in args) is auto
    for key in (
        "SGLANG_TRACE_LEVEL",
        "OTEL_SERVICE_NAME",
        "OTEL_RESOURCE_ATTRIBUTES",
        "OTEL_EXPORTER_OTLP_TRACES_HEADERS",
    ):
        assert (key in launch["env"]) is auto


def test_sglang_rust_frontend_preserves_explicit_tracing(tmp_path):
    parameters = ["--enable-trace", "--otlp-traces-endpoint=custom:4317"]
    launch, injected = _capture_observable_engine_launch(
        tmp_path,
        "sglang",
        version_override="1.0.0",
        model_env={"SGLANG_RUST_SERVER": "1"},
        parameters=parameters,
    )
    assert all(launch["command_args"].count(arg) == 1 for arg in parameters)
    assert not any("--otlp-traces-endpoint" in item for item in injected)


def test_vllm_rust_frontend_preserves_explicit_otlp_traces_endpoint(tmp_path, caplog):
    parameters = ["--otlp-traces-endpoint=custom:4317"]
    with caplog.at_level(logging.INFO, logger="gpustack.worker.backends.vllm"):
        launch, injected = _capture_observable_engine_launch(
            tmp_path,
            "vllm",
            logs=True,
            traces=True,
            parameters=parameters,
            model_env={"VLLM_USE_RUST_FRONTEND": "1"},
        )
    assert "--otlp-traces-endpoint=custom:4317" in launch["command_args"]
    assert not any("--otlp-traces-endpoint" in item for item in injected)
    assert not any(
        "Skipping automatic engine tracing" in msg for msg in caplog.messages
    )


def test_vllm_rust_frontend_injects_tracing_when_version_supports_it(
    tmp_path, monkeypatch
):
    seen_versions = []

    def _supports(engine_version):
        seen_versions.append(engine_version)
        return True

    monkeypatch.setattr(
        "gpustack.worker.backends.vllm._rust_frontend_supports_tracing",
        _supports,
    )
    launch, injected = _capture_observable_engine_launch(
        tmp_path,
        "vllm",
        logs=True,
        traces=True,
        model_env={"VLLM_USE_RUST_FRONTEND": "1"},
    )
    assert len(seen_versions) == 1
    assert "--otlp-traces-endpoint" in launch["command_args"]
    assert any("--otlp-traces-endpoint" in item for item in injected)
    assert "OTEL_SERVICE_NAME" in launch["env"]


@pytest.mark.parametrize("engine", _ENGINE_SETUP)
@pytest.mark.parametrize(
    ("model_env", "expected"),
    [
        (
            {
                "OTEL_SERVICE_NAME": "custom-engine",
                "OTEL_RESOURCE_ATTRIBUTES": "service.name=other-engine",
            },
            "custom-engine",
        ),
        (
            {
                "OTEL_RESOURCE_ATTRIBUTES": "team=inference, service.name=custom%20engine,gpustack.model_id=99"
            },
            "custom engine",
        ),
    ],
)
def test_engine_managed_tracing_preserves_configured_service_name(
    tmp_path, engine, model_env, expected
):
    launch, _ = _capture_observable_engine_launch(
        tmp_path, engine, role="decode", logs=False, model_env=model_env
    )
    assert launch["env"].get("OTEL_SERVICE_NAME") == expected
    attributes = set(launch["env"]["OTEL_RESOURCE_ATTRIBUTES"].split(","))
    custom_attributes = set(model_env["OTEL_RESOURCE_ATTRIBUTES"].split(","))
    assert (custom_attributes - {"gpustack.model_id=99"}) <= attributes
    assert "gpustack.model_id=1" in attributes
    assert "gpustack.model_id=99" not in attributes


def test_sglang_managed_tracing_preserves_cli_service_name(tmp_path):
    launch, _ = _capture_observable_engine_launch(
        tmp_path,
        "sglang",
        role="prefill",
        logs=False,
        parameters=["--otlp-service-name=custom-prefill"],
    )
    assert "--otlp-service-name=custom-prefill" in launch["command_args"]
    assert "--enable-trace" in launch["command_args"]
    assert "OTEL_SERVICE_NAME" not in launch["env"]


@pytest.mark.parametrize(
    "engine,overrides",
    [
        ("vllm", {"run_command": "custom-serve /models/llm"}),
        ("sglang", {"entrypoint": ["custom-serve"]}),
    ],
)
def test_engine_observability_preserves_custom_launches(tmp_path, engine, overrides):
    launch, _ = _capture_observable_engine_launch(tmp_path, engine, **overrides)
    assert _NATIVE_LOG_FLAGS[engine][0] not in launch["command_args"]
    assert "--otlp-traces-endpoint" not in launch["command_args"]


@pytest.mark.parametrize(
    "engine,overrides,logs,traces",
    [
        # vLLM logging requires >= 0.10.1; tracing requires managed runner >= 0.17.0.
        (
            "vllm",
            {"version_override": "0.9.1", "device_info": ("cann", "8.2", "910b")},
            False,
            False,
        ),
        (
            "vllm",
            {"version_override": "0.10.0", "device_info": ("cann", "8.2", "310p")},
            False,
            False,
        ),
        ("vllm", {"version_override": "0.10.2"}, True, False),
        ("vllm", {"version_override": "0.16.0"}, True, False),
        ("vllm", {"version_override": "0.17.1"}, True, True),
        ("vllm", {"version_override": "0.31.0"}, True, True),
        # SGLang logging requires >= 0.5.9; tracing requires managed runner >= 0.5.12.
        ("sglang", {"version_override": "0.5.5.post3"}, False, False),
        ("sglang", {"version_override": "0.5.6.post2"}, False, False),
        ("sglang", {"version_override": "0.5.7"}, False, False),
        ("sglang", {"version_override": "0.5.8.post1"}, False, False),
        ("sglang", {"version_override": "0.5.9"}, True, False),
        (
            "sglang",
            {
                "version_override": "0.5.12.post1",
                "device_info": ("cann", "8.5", "910b"),
            },
            True,
            True,
        ),
        ("sglang", {"version_override": "0.5.21"}, True, True),
        # Custom images keep version-compatible request logging when version is known,
        # but never auto-inject OTel tracing because OTel packages are unverified.
        (
            "vllm",
            {"image_override": "third-party/runner:cuda13.0-vllm0.32.0"},
            True,
            False,
        ),
        (
            "sglang",
            {"image_override": "third-party/runner:cuda13.0-sglang0.5.22"},
            True,
            False,
        ),
        (
            "vllm",
            {"backend_version_image": "custom-registry/vllm:0.32.0"},
            True,
            False,
        ),
        (
            "sglang",
            {"backend_version_image": "custom-registry/sglang:0.5.22"},
            True,
            False,
        ),
        (
            "vllm",
            {"image_override": "third-party/vllm:custom", "version_override": "custom"},
            False,
            False,
        ),
        (
            "sglang",
            {
                "image_override": "third-party/sglang:custom",
                "version_override": "0.5.9rc0",
            },
            False,
            False,
        ),
    ],
)
def test_engine_observability_version_and_runner_gates(
    tmp_path, engine, overrides, logs, traces
):
    launch, injected = _capture_observable_engine_launch(tmp_path, engine, **overrides)
    arguments = launch["command_args"]
    assert all(flag in arguments for flag in _NATIVE_LOG_FLAGS[engine]) is logs
    assert ("--otlp-traces-endpoint" in arguments) is traces
    assert (_TRACE_COLLECTOR in arguments) is traces
    assert any("--otlp-traces-endpoint" in item for item in injected) is traces


def test_engine_trace_endpoint_comes_from_worker_config(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUSTACK_TRACE_OTLP_ENDPOINT", " [2001:db8::1]:4317 ")
    assert Config(data_dir=str(tmp_path)).trace_otlp_endpoint == "[2001:db8::1]:4317"
    monkeypatch.setenv("GPUSTACK_TRACE_OTLP_ENDPOINT", " ")
    assert Config(data_dir=str(tmp_path)).trace_otlp_endpoint is None
    with pytest.raises(ValueError, match="OTLP/gRPC host:port"):
        Config(
            data_dir=str(tmp_path),
            trace_otlp_endpoint="http://collector:4318/v1/traces",
        )


@pytest.mark.parametrize(
    "parameters,mode",
    [
        ([], "internal"),
        (["--data-parallel-size 4"], "internal"),
        (["--data-parallel-external-lb"], "external"),
        (["--data-parallel-multi-port-external-lb"], "multi_port_external"),
        (["--data-parallel-hybrid-lb"], "hybrid"),
    ],
)
def test_vllm_load_balancing_modes(parameters, mode):
    assert vllm_lb_mode(parameters) == mode


@pytest.mark.parametrize('separator', ['-', '_'])
@pytest.mark.parametrize('tokenized', [False, True])
@pytest.mark.parametrize(
    'flags',
    [
        ['--data-parallel-external-lb', '--no-data-parallel-external-lb'],
        ['--no-data-parallel-external-lb', '-dpe'],
        ['--data-parallel-hybrid-lb', '--no-data-parallel-hybrid-lb'],
        ['--no-data-parallel-hybrid-lb', '-dph'],
        ['-dpe', '-dph', '--no-data-parallel-external-lb'],
        ['-dph', '-dpe', '--no-data-parallel-hybrid-lb'],
        ['-dpe', '--no-data-parallel-external-lb', '-dph'],
        ['-dph', '--no-data-parallel-hybrid-lb', '-dpe'],
        ['-dpm', '-dpe', '--no-data-parallel-external-lb'],
        ['--no-data-parallel-external-lb', '--no-data-parallel-hybrid-lb'],
    ],
)
def test_vllm_lb_modes_match_native_negative_flag_order(flags, tokenized, separator):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--data-parallel-external-lb', '-dpe', action=argparse.BooleanOptionalAction
    )
    parser.add_argument(
        '--data-parallel-hybrid-lb', '-dph', action=argparse.BooleanOptionalAction
    )
    parser.add_argument(
        '--data-parallel-multi-port-external-lb', '-dpm', action='store_true'
    )
    native = parser.parse_args(flags)
    expected = next(
        (
            mode
            for mode, enabled in (
                ('external', native.data_parallel_external_lb),
                ('hybrid', native.data_parallel_hybrid_lb),
                ('multi_port_external', native.data_parallel_multi_port_external_lb),
            )
            if enabled
        ),
        'internal',
    )
    argv = [flag[:2] + flag[2:].replace('-', separator) for flag in flags]
    value = "You're helpful. --no-data-parallel-external-lb --data-parallel-hybrid-lb"
    argv += ['--chat-template', value]
    parameters = argv if tokenized else [shlex.join(argv)]
    assert vllm_lb_mode(parameters, tokenized=tokenized) == expected


def test_vllm_negative_hybrid_flag_keeps_native_start_rank_inference():
    assert (
        vllm_lb_mode(['--no-data-parallel-hybrid-lb', '--data-parallel-start-rank=0'])
        == 'hybrid'
    )


@pytest.mark.parametrize(
    "other",
    [
        "--data-parallel-multi-port-external-lb",
        "--data-parallel-hybrid-lb",
        "--data-parallel-start-rank=0",
    ],
)
def test_external_load_balancing_modes_cannot_be_combined(other):
    with pytest.raises(ValueError, match="load balancing"):
        vllm_lb_mode(["--data-parallel-external-lb", other])


def _external_backend(dp=2, vendor="NVIDIA"):
    backend = VLLMServer.__new__(VLLMServer)
    backend._model = types.SimpleNamespace(
        backend_parameters=[
            "--data-parallel-external-lb",
            f"--data-parallel-size={dp}",
            "--tensor-parallel-size=2",
        ],
        backend_version="0.32.0",
        image_name=None,
    )
    backend._model_instance = new_model_instance(1, "moe", model_id=1, worker_id=7)
    backend._model_instance.restart_count = 3
    backend._model_instance.distributed_servers = DistributedServers(workloads=[])
    backend._model_instance.ports = [*range(40000, 40000 + dp), 40010, 40020]
    backend._model_instance.named_ports = {
        "_vllm_external_rpc": PortBand(base=40010, count=1),
        "_vllm_mp_connecting": PortBand(base=40020, count=10),
    }
    backend._worker = types.SimpleNamespace(id=7, ip="10.0.0.7")
    backend._get_selected_gpu_devices = lambda: [
        types.SimpleNamespace(
            index=2 * i + 1,
            vendor=vendor,
            type="cuda" if vendor == "NVIDIA" else "cann",
        )
        for i in range(dp * 2)
    ]
    backend._get_pretrained_config = lambda: types.SimpleNamespace(num_experts=8)
    plan = WorkloadPlan(
        name="moe",
        containers=[
            Container(
                image="test/vllm:0.32",
                name="default",
                execution=ContainerExecution(),
                files=[],
                envs=[],
            )
        ],
    )
    return backend, plan


def _run_device_task_environment(task, env):
    result = subprocess.run(
        [
            sys.executable,
            *task['argv'][1:6],
            sys.executable,
            '-c',
            'import json, os; print(json.dumps({key: os.environ.get(key) for key in '
            '["CUDA_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES", '
            '"NPU_VISIBLE_DEVICES", "VLLM_CACHE_ROOT"]}))',
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )
    return json.loads(result.stdout)


@pytest.mark.parametrize('mode', ['external', 'hybrid', 'multi_port_external'])
@pytest.mark.parametrize(
    'hybrid,dp,tp',
    [
        ('--data-parallel-hybrid-lb', '-dp=2', '-tp=2'),
        ('--dph', '--dp=2', '--tp=2'),
    ],
)
def test_managed_launch_removes_overridden_negative_lb_flags(mode, hybrid, dp, tp):
    backend, plan = _external_backend()
    parameters = [
        '--data-parallel-external-lb',
        hybrid,
        '--no-data-parallel-external-lb',
        '--no-data-parallel-hybrid-lb',
        f'--data-parallel-{mode.replace("_", "-")}-lb',
        dp,
        tp,
    ]
    backend._model.backend_parameters = parameters
    backend._model_instance.gpu_indexes = [1, 3, 5, 7]
    backend._model_instance.named_ports['_vllm_external_api'] = PortBand(
        base=40000, count=1 if mode == 'hybrid' else 2
    )
    backend._model_instance.named_ports['_vllm_multi_port_external_supervisor'] = (
        PortBand(base=40030)
    )
    backend._override_entrypoint = lambda command, args, script: (command, args)
    configure = {
        'external': backend._configure_external_workload,
        'hybrid': backend._configure_hybrid_workload,
        'multi_port_external': backend._configure_multi_port_external_workload,
    }[mode]
    template = 'User says "--dph --tp=8"'
    configure(
        plan,
        ['vllm', 'serve'],
        ['/models/moe', *parameters, '--chat-template', template],
    )
    if mode == 'external':
        tasks = json.loads(
            next(
                f.content
                for f in plan.containers[0].files
                if f.path.endswith('tasks.json')
            )
        )['tasks']
        commands = [task['argv'] for task in tasks]
    else:
        execution = plan.containers[0].execution
        commands = [(execution.command or []) + (execution.args or [])]
    ranks = []
    for argv in commands:
        assert dp not in argv
        assert tp not in argv
        assert '--dph' not in argv
        assert '--no-data-parallel-external-lb' not in argv
        assert '--no-data-parallel-hybrid-lb' not in argv
        assert vllm_lb_mode(argv, tokenized=True) == mode
        ranks.append(_assert_managed_serve_args(argv, mode, template))
    assert ranks == ([0, 1] if mode == 'external' else [0])


def _assert_managed_serve_args(argv, mode, template):
    # Parse just this fixture's CLI independently of GPUStack's permissive aliases.
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('model')
    parser.add_argument('--chat-template', action='append')
    parser.add_argument(
        f'--data-parallel-{mode.replace("_", "-")}-lb', dest='lb', action='count'
    )
    rank_option = (
        '--data-parallel-rank' if mode == 'external' else '--data-parallel-start-rank'
    )
    parser.add_argument(rank_option, dest='rank', type=int, action='append')
    for option in (
        '--data-parallel-size',
        '--data-parallel-size-local',
        '--tensor-parallel-size',
        '--pipeline-parallel-size',
    ):
        parser.add_argument(option, type=int, action='append')
    required_options = [
        '--data-parallel-address',
        '--data-parallel-rpc-port',
        '--host',
        '--port',
    ]
    if mode != 'hybrid':
        required_options.append('--api-server-count')
    if mode == 'multi_port_external':
        required_options.append('--data-parallel-supervisor-port')
    for option in required_options:
        parser.add_argument(option, action='append', required=True)

    args = parser.parse_args(argv[argv.index('serve') + 1 :])
    assert args.model == '/models/moe'
    assert args.chat_template == [template]
    assert args.lb == 1
    assert args.rank is not None and len(args.rank) == 1
    assert args.data_parallel_size == [2]
    assert args.data_parallel_size_local == ([1] if mode == 'external' else [2])
    assert args.tensor_parallel_size == [2]
    assert args.pipeline_parallel_size == [1]
    assert args.data_parallel_address == ['10.0.0.7']
    assert args.data_parallel_rpc_port == ['40010']
    assert args.host == ['10.0.0.7']
    assert args.port == [str(40000 + args.rank[0])]
    if mode != 'hybrid':
        assert args.api_server_count == ['1']
    if mode == 'multi_port_external':
        assert args.data_parallel_supervisor_port == ['40030']
    return args.rank[0]


@pytest.mark.parametrize("dp", [1, 2, 4])
@pytest.mark.parametrize('separator', ['-', '_'])
def test_external_plan_has_all_ranks_and_injected_supervisor(dp, separator):
    backend, plan = _external_backend(dp)
    backend._model.backend_parameters = [
        parameter.replace('-', separator).replace(separator * 2, '--', 1)
        for parameter in backend._model.backend_parameters
    ]
    manifest = backend._configure_external_workload(
        plan,
        ["vllm", "serve"],
        [
            "/models/moe",
            *backend._model.backend_parameters,
            "--dtype",
            "float16",
            "--port=1234",
        ],
    )
    assert manifest.worker_id == 7
    assert manifest.name == "moe"
    assert [p.dp_rank for p in manifest.dp_rank_placements] == list(range(dp))
    assert [p.gpu_indexes for p in manifest.dp_rank_placements] == [
        [4 * i + 1, 4 * i + 3] for i in range(dp)
    ]
    assert [p.api_port for p in manifest.dp_rank_placements] == list(
        range(40000, 40000 + dp)
    )
    assert all(p.ready is False for p in manifest.dp_rank_placements)
    files = {f.path: f for f in plan.containers[0].files}
    assert (
        files["/gpustack/supervisor.py"].content
        == Path("gpustack/worker/backends/supervisor.py").read_text()
    )
    tasks = json.loads(files["/gpustack/tasks.json"].content)["tasks"]
    assert len(tasks) == dp
    for rank, task in enumerate(tasks):
        argv = task["argv"][6:]
        assert argv[:3] == ["vllm", "serve", "/models/moe"]
        assert argv[argv.index("--data-parallel-rank") + 1] == str(rank)
        assert argv[argv.index("--port") + 1] == str(40000 + rank)
        assert "float16" in argv
        assert "--port=1234" not in argv
    assert (
        plan.termination_grace_period_seconds
        > json.loads(files["/gpustack/tasks.json"].content)["shutdown_timeout"]
    )


@pytest.mark.parametrize("config", [None, types.SimpleNamespace(num_experts=0)])
def test_external_plan_refuses_unverified_or_dense_models(config):
    backend, plan = _external_backend()
    backend._get_pretrained_config = lambda: config
    with pytest.raises(ValueError, match="MoE"):
        backend._configure_external_workload(plan, ["vllm", "serve"], ["/models/moe"])


def test_external_device_count_cannot_discard_selected_devices():
    with pytest.raises(ValueError):
        external_lb_parallelism(
            ["--data-parallel-size=2", "--tensor-parallel-size=2"], 5
        )


@pytest.mark.parametrize('primary', [False, True])
@pytest.mark.parametrize('deleted', [False, True])
def test_managed_failure_reporting_preserves_original_error_on_generation_race(
    primary, deleted
):
    from unittest.mock import MagicMock
    from gpustack.api.exceptions import NotFoundException

    backend, _ = _external_backend()
    backend._model.backend = 'vLLM'
    backend._model_instance.worker_id = backend._worker.id if primary else 8
    backend._clientset = MagicMock()
    fresh = backend._model_instance.model_copy(deep=True)
    fresh.restart_count += 1
    backend._clientset.model_instances.get.return_value = fresh
    if deleted:
        backend._clientset.model_instances.get.side_effect = NotFoundException(
            'deleted'
        )
    original = RuntimeError('engine startup failed')
    with pytest.raises(RuntimeError) as error:
        InferenceServer._handle_error(backend, original)
    assert error.value is original


@pytest.mark.parametrize('device_types', [[], ['rocm'], ['cuda', 'cann']])
def test_external_plan_rejects_missing_or_incompatible_devices(device_types):
    backend, plan = _external_backend()
    backend._get_selected_gpu_devices = lambda: [
        types.SimpleNamespace(type=device_type) for device_type in device_types
    ]
    with pytest.raises(ValueError, match="homogeneous CUDA or Ascend devices"):
        backend._configure_external_workload(plan, ["vllm", "serve"], ["/models/moe"])


@pytest.mark.parametrize(
    "vendor,key,pool",
    [
        ("NVIDIA", "CUDA_VISIBLE_DEVICES", "GPU-a,GPU-b,GPU-c,GPU-d"),
        ("Huawei", "ASCEND_RT_VISIBLE_DEVICES", "1,3,5,7"),
    ],
)
@pytest.mark.parametrize('local_devices', [1, 2])
@pytest.mark.parametrize('cache_root', [None, '/cache/vllm', '/custom cache/'])
def test_external_task_masks_use_positions_in_the_container_device_pool(
    vendor, key, pool, local_devices, cache_root
):
    backend, plan = _external_backend(vendor=vendor)
    backend._model.backend_parameters[-1] = f'--tensor-parallel-size={local_devices}'
    devices = backend._get_selected_gpu_devices()
    backend._get_selected_gpu_devices = lambda: devices[: 2 * local_devices]
    pool = ','.join(pool.split(',')[: 2 * local_devices])
    backend._configure_external_workload(plan, ["vllm", "serve"], ["/models/moe"])
    config = json.loads(
        next(
            f.content for f in plan.containers[0].files if f.path.endswith("tasks.json")
        )
    )
    env = {**os.environ, key: pool}
    env.pop('VLLM_CACHE_ROOT', None)
    if cache_root is not None:
        env['VLLM_CACHE_ROOT'] = cache_root
    for rank, task in enumerate(config["tasks"]):
        actual = _run_device_task_environment(task, env)
        assert actual[key] == ",".join(
            pool.split(",")[rank * local_devices : (rank + 1) * local_devices]
        )
        if vendor == 'Huawei':
            assert actual['NPU_VISIBLE_DEVICES'] == actual[key]
        assert actual['VLLM_CACHE_ROOT'] == (
            os.path.join(cache_root, 'isolated_devices', str(local_devices))
            if cache_root
            else None
        )


@pytest.mark.parametrize(
    "command",
    [
        ["vllm", "serve", "/models/moe", "--dtype=float16"],
        ["/venv/bin/vllm", "serve", "/models/moe", "--dtype", "float16"],
    ],
)
def test_external_custom_command_preserves_options_and_one_entrypoint(command):
    backend, plan = _external_backend()
    backend._configure_external_workload(plan, ["vllm", "serve"], command)
    tasks = json.loads(
        next(
            f.content for f in plan.containers[0].files if f.path.endswith("tasks.json")
        )
    )["tasks"]
    assert tasks[0]["argv"][6:9] == command[:3]
    assert all("--dtype=float16" in t["argv"] or "float16" in t["argv"] for t in tasks)


@pytest.mark.parametrize(
    "key,pool", [("ASCEND_RT_VISIBLE_DEVICES", None), ("CUDA_VISIBLE_DEVICES", "GPU-a")]
)
def test_external_mask_mismatch_cannot_run_the_engine(key, pool):
    from gpustack.worker.backends.vllm import _DEVICE_TASK_EXEC

    env = dict(os.environ)
    env.pop(key, None)
    if pool is not None:
        env[key] = pool
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _DEVICE_TASK_EXEC,
            key,
            "4",
            "[0,1]",
            sys.executable,
            "-c",
            "print('engine-started')",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode != 0
    assert "engine-started" not in result.stdout


@pytest.mark.parametrize(
    "argv",
    [
        ["bash", "-c", "vllm serve model"],
        ["vllm", "serve", "model", "&&", "echo", "ready"],
    ],
)
def test_external_ambiguous_command_is_rejected(argv):
    backend, plan = _external_backend()
    with pytest.raises(ValueError, match="directly executable"):
        backend._configure_external_workload(plan, argv, [])


@pytest.mark.parametrize(
    'option,expected',
    [
        (['--pcp=2'], ['--prefill-context-parallel-size=2']),
        (['--pcp', '2'], ['--prefill-context-parallel-size', '2']),
        (['-pcp=2'], ['-pcp=2']),
    ],
)
def test_managed_command_preserves_prefill_context_parallelism(option, expected):
    template = '--chat-template=text --pcp=4'
    argv = VLLMServer._external_command(
        ['vllm', 'serve'],
        ['/models/moe', '-dp=2', '-pcp=1', *option, template, '--pcp-extra=3'],
    )
    assert argv == [
        'vllm',
        'serve',
        '/models/moe',
        '-pcp=1',
        *expected,
        template,
        '--pcp-extra=3',
    ]


@pytest.mark.parametrize(
    'flag',
    [
        '--headless',
        '--data-parallel-external-lb',
        '-dpe',
        '--dpe',
        '--data-parallel-multi-port-external-lb',
        '-dpm',
        '--dpm',
        '--data-parallel-hybrid-lb',
        '-dph',
        '--dph',
    ],
)
@pytest.mark.parametrize('value', ['false', 'true', '0', 'YES'])
def test_managed_command_consumes_explicit_boolean_values(flag, value):
    assert VLLMServer._external_command(
        ['vllm', 'serve'], ['/models/moe', flag, value, '--dtype', 'float16']
    ) == ['vllm', 'serve', '/models/moe', '--dtype', 'float16']


@pytest.mark.parametrize(
    'alias', ['dpn', 'dpr', 'dps', 'dp', 'dpl', 'tp', 'pp', 'dprl']
)
@pytest.mark.parametrize('prefix', ['-', '--'])
@pytest.mark.parametrize('equal', [False, True])
def test_managed_command_consumes_short_parallel_options(alias, prefix, equal):
    flag = prefix + alias
    option = [f'{flag}=2'] if equal else [flag, '2']
    template = f'--chat-template=text {flag}=2'
    assert VLLMServer._external_command(
        ['vllm', 'serve'], ['/models/moe', *option, template, '--dp-sync-interval=8']
    ) == ['vllm', 'serve', '/models/moe', template, '--dp-sync-interval=8']


@pytest.mark.parametrize(
    'flag',
    ['-tp', '--tp', '--tensor-parallel-size', '--port', '--data-parallel-address'],
)
@pytest.mark.parametrize(
    'suffix,following',
    [
        ('', []),
        ('=', []),
        ('', ['--max-model-len=4096']),
        ('', ['--dtype', 'float16']),
    ],
)
def test_managed_command_rejects_missing_option_value(flag, suffix, following):
    with pytest.raises(ValueError, match=f'{flag} requires a value'):
        VLLMServer._external_command(
            ['vllm', 'serve'], ['/models/moe', flag + suffix, *following]
        )


@pytest.mark.parametrize(
    'flag',
    ['--headless', '--data-parallel-external-lb', '-dph', '--dph', '--dpe', '--dpm'],
)
def test_managed_command_bare_boolean_preserves_following_model_path(flag):
    assert VLLMServer._external_command(
        ['vllm', 'serve'], [flag, '/models/moe', '--dtype', 'float16']
    ) == ['vllm', 'serve', '/models/moe', '--dtype', 'float16']


def test_external_ports_cannot_treat_control_ports_as_extra_rank_apis():
    backend, plan = _external_backend()
    backend._model.backend_parameters = [
        "--data-parallel-external-lb",
        "--data-parallel-size=4",
        "--tensor-parallel-size=1",
    ]
    with pytest.raises(ValueError, match="ports"):
        backend._configure_external_workload(plan, ["vllm", "serve"], ["/models/moe"])


@pytest.mark.parametrize(
    "parameter",
    [
        "--distributed-executor-backend=ray",
        "--data-parallel-backend=ray",
        "--device-ids=0,1",
    ],
)
def test_external_unsupported_device_or_executor_overrides_are_rejected(parameter):
    backend, plan = _external_backend()
    with pytest.raises(ValueError, match="multiprocessing|Device selection"):
        backend._configure_external_workload(
            plan, ["vllm", "serve"], ["/models/moe", parameter]
        )


@pytest.mark.parametrize(
    "mode",
    [
        "external",
        "internal",
        "multi_port_external",
        "multi_port_external_managed",
        "hybrid",
        "disabled_external",
        "disabled_hybrid",
        "manual_external",
        "manual_hybrid",
        "manual_mixed",
    ],
)
@pytest.mark.parametrize('manual_dp', ['0', '1'])
def test_vllm_workload_creation_uses_the_selected_lifecycle(
    monkeypatch, mode, manual_dp
):
    backend, plan = _external_backend()
    backend._model.env = {'GPUSTACK_MANUAL_DP': manual_dp}
    if mode.startswith('manual_'):
        backend._model_instance.distributed_servers = None
        backend._model.backend_parameters = [
            '--data-parallel-size=2',
            '--data-parallel-size-local=1',
            '--tensor-parallel-size=2',
            '--data-parallel-address=10.0.0.9',
            '--data-parallel-rpc-port=13345',
            '--data-parallel-rank=1',
            '--headless',
            (
                '--data-parallel-hybrid-lb'
                if mode == 'manual_hybrid'
                else '--data-parallel-external-lb'
            ),
        ]
        if mode == 'manual_mixed':
            backend._model.backend_parameters.append('--data-parallel-start-rank=1')
    elif mode == "hybrid":
        backend._model.backend_parameters[0] = '--data-parallel-hybrid-lb'
        backend._model_instance.named_ports['_vllm_external_api'] = PortBand(base=40000)
    elif mode.startswith('disabled_'):
        backend._model_instance.distributed_servers = None
        flag = mode.removeprefix('disabled_')
        backend._model.backend_parameters = [
            f'--data-parallel-{flag}-lb',
            f'--no-data-parallel-{flag}-lb',
            '-tp=2',
            '-dp=2',
        ]
    elif mode == "multi_port_external_managed":
        backend._model.backend_parameters[0] = '-dpm'
        backend._model_instance.named_ports['_vllm_external_api'] = PortBand(
            base=40000, count=2
        )
        backend._model_instance.named_ports['_vllm_multi_port_external_supervisor'] = (
            PortBand(base=40030)
        )
    elif mode != "external":
        backend._model_instance.distributed_servers = None
        backend._model.backend_parameters = (
            ["--data-parallel-multi-port-external-lb"]
            if mode == "multi_port_external"
            else []
        ) + ["--data-parallel-size=2"]
    from unittest.mock import MagicMock

    backend._get_configured_mounts = lambda: []
    backend._get_configured_ports = lambda: []
    backend._get_configured_files = lambda: []
    backend._get_container_env_config = lambda env: types.SimpleNamespace(
        user=0, group=0, shm_size_gib=1
    )
    backend._host_ipc_enabled = lambda: False
    backend._transform_workload_plan = lambda plan: plan
    backend._workload_plan_callback = MagicMock()
    create = MagicMock()
    monkeypatch.setattr("gpustack.worker.backends.vllm.create_workload", create)
    backend._create_workload(
        backend._model_instance.get_deployment_metadata(7),
        ["vllm", "serve"],
        '#!/bin/sh\nexec "$@"',
        (
            ["/models/moe", *backend._model.backend_parameters]
            if mode in ('multi_port_external_managed', 'hybrid')
            or mode.startswith(('manual_', 'disabled_'))
            else ["/models/moe"]
        ),
        {},
        "image",
    )
    if mode not in ("external", "multi_port_external_managed", "hybrid"):
        create.assert_called_once()
        backend._workload_plan_callback.assert_not_called()
        assert create.call_args.args[0].containers[0].files == []
        if mode.startswith(('manual_', 'disabled_')):
            container = create.call_args.args[0].containers[0]
            argv = (container.execution.command or []) + (
                container.execution.args or []
            )
            for parameter in backend._model.backend_parameters:
                assert parameter in argv
            backend._workload_plan_callback.assert_not_called()
        return
    create.assert_not_called()
    manifests, plans = backend._workload_plan_callback.call_args.args
    assert manifests[0].name == plans[0].name
    assert len(plans[0].containers) == 1
    assert "1,3,5,7" in plans[0].containers[0].resources.values()
    cloned = pickle.loads(pickle.dumps((manifests, plans)))
    assert cloned[0][0] == manifests[0]
    if mode == 'hybrid':
        assert manifests[0].component.kind == 'vllm_hybrid'
        assert '--data-parallel-hybrid-lb' in cloned[1][0].containers[0].execution.args
        assert cloned[1][0].containers[0].files == []
        return
    if mode == 'multi_port_external_managed':
        argv = cloned[1][0].containers[0].execution.args
        assert '--data-parallel-multi-port-external-lb' in argv
        assert cloned[1][0].containers[0].files == []
        return
    assert cloned[1][0].containers[0].execution.args == [
        "python3",
        "/gpustack/supervisor.py",
        "/gpustack/tasks.json",
    ]


def test_managed_vllm_records_the_environment_its_workload_runs_with():
    """The record is taken from the finished plan, after the managed layout
    has rewritten the DP coordinator variables."""
    from unittest.mock import MagicMock

    backend, _ = _external_backend()
    backend._model.env = {}
    backend._get_configured_mounts = lambda: []
    backend._get_configured_ports = lambda: []
    backend._get_configured_files = lambda: []
    backend._get_container_env_config = lambda env: types.SimpleNamespace(
        user=0, group=0, shm_size_gib=1
    )
    backend._host_ipc_enabled = lambda: False
    backend._transform_workload_plan = lambda plan: plan
    backend._workload_plan_callback = MagicMock()
    backend._record_injected_env = MagicMock()

    backend._create_workload(
        backend._model_instance.get_deployment_metadata(7),
        ["vllm", "serve"],
        '#!/bin/sh\nexec "$@"',
        ["/models/moe"],
        {"VLLM_PORT": "41000", "VLLM_DP_MASTER_PORT": "41001"},
        "image",
    )

    (recorded,) = backend._record_injected_env.call_args.args
    _, plans = backend._workload_plan_callback.call_args.args
    final = {item.name: item.value for item in plans[0].containers[0].envs}
    assert recorded == final
    assert "VLLM_PORT" not in recorded
    assert recorded["VLLM_DP_MASTER_IP"] == "10.0.0.7"
    assert recorded["VLLM_DP_MASTER_PORT"] != "41001"


@pytest.mark.parametrize("grace", [1, 10, 30, 120])
def test_external_supervisor_shutdown_finishes_before_container_deadline(grace):
    backend, plan = _external_backend()
    plan.termination_grace_period_seconds = grace
    backend._configure_external_workload(plan, ["vllm", "serve"], ["/models/moe"])
    config = json.loads(
        next(
            f.content for f in plan.containers[0].files if f.path.endswith("tasks.json")
        )
    )
    assert config["shutdown_timeout"] == 10
    assert config["cleanup_timeout"] == 5
    assert plan.termination_grace_period_seconds == max(grace, 20)


@pytest.mark.parametrize(
    'parameters,worker_timeout,expected',
    [
        ([], None, 10),
        (['--shutdown-timeout', '0'], '0', 5),
        (['--shutdown-timeout', '60'], None, 65),
        (['--shutdown-timeout=60'], '90', 95),
        (['--shutdown-timeout=90', '--shutdown-timeout', '60'], None, 65),
        (['--shutdown_timeout', '60'], None, 65),
        (['--shutdown_timeout=60'], None, 65),
        (['--shutdown-timeout=60', '--shutdown_timeout', '120'], None, 125),
        (['--shutdown_timeout=120', '--shutdown-timeout', '60'], None, 65),
        (['--shutdown_timeout=60'], '90', 95),
    ],
)
def test_supervisor_budget_uses_final_child_arguments_and_environment(
    parameters, worker_timeout, expected
):
    from gpustack_runtime.deployer import ContainerEnv

    backend, plan = _external_backend()
    if worker_timeout is not None:
        plan.containers[0].envs = [
            ContainerEnv(
                name='VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS', value=worker_timeout
            )
        ]
    backend._configure_external_workload(
        plan, ['vllm', 'serve'], ['/models/moe', *parameters]
    )
    config = json.loads(
        next(
            f.content for f in plan.containers[0].files if f.path.endswith('tasks.json')
        )
    )
    assert config['shutdown_timeout'] == expected
    assert config['cleanup_timeout'] == 5
    assert plan.termination_grace_period_seconds == max(30, expected + 10)


@pytest.mark.parametrize('value', ['-1', 'nan', 'inf', 'abc', '1.5', ''])
@pytest.mark.parametrize('source', ['argument', 'underscore_argument', 'environment'])
def test_supervisor_rejects_invalid_shutdown_budget(value, source):
    from gpustack_runtime.deployer import ContainerEnv

    backend, plan = _external_backend()
    parameters = ['/models/moe']
    if source in ('argument', 'underscore_argument'):
        flag = (
            '--shutdown_timeout'
            if source == 'underscore_argument'
            else '--shutdown-timeout'
        )
        parameters.append(f'{flag}={value}')
    else:
        plan.containers[0].envs = [
            ContainerEnv(name='VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS', value=value)
        ]
    with pytest.raises(ValueError, match='non-negative integer'):
        backend._configure_external_workload(plan, ['vllm', 'serve'], parameters)


def test_supervisor_budget_covers_all_children_and_task_environment_overrides():
    from gpustack_runtime.deployer import ContainerEnv

    backend, plan = _external_backend()
    plan.containers[0].envs = [
        ContainerEnv(name='VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS', value='180')
    ]
    tasks = [
        {
            'name': 'a',
            'argv': ['vllm', 'serve', '/model', '--shutdown-timeout=60'],
            'env': {'VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS': '90'},
        },
        {
            'name': 'b',
            'argv': ['vllm', 'serve', '/model', '--shutdown-timeout=120'],
            'env': {'VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS': '5'},
        },
    ]
    backend._configure_rank_supervisor(plan, tasks)
    config = json.loads(plan.containers[0].files[-1].content)
    assert config['shutdown_timeout'] == 125
    assert plan.termination_grace_period_seconds == 135


@pytest.mark.parametrize(
    'parameters',
    [
        ['--shutdown-timeout'],
        ['--shutdown-timeout=60', '--shutdown-timeout'],
        ['--shutdown_timeout'],
        ['--shutdown-timeout=60', '--shutdown_timeout'],
    ],
)
def test_supervisor_rejects_missing_shutdown_timeout_value(parameters):
    backend, plan = _external_backend()
    with pytest.raises(
        ValueError, match='--shutdown-timeout must be a non-negative integer'
    ):
        backend._configure_external_workload(
            plan, ['vllm', 'serve'], ['/models/moe', *parameters]
        )


@pytest.mark.parametrize("managed", [False, True])
@pytest.mark.parametrize("stale", [False, True])
def test_managed_backend_reads_current_configuration_before_preparation(managed, stale):
    from unittest.mock import MagicMock

    backend, _ = _external_backend()
    if not managed:
        backend._model_instance.distributed_servers = None
    model = new_model(1, "moe", huggingface_repo_id="org/moe")
    model.stale = stale
    backend._clientset = MagicMock()
    backend._clientset.models.get.return_value = model
    backend._config = types.SimpleNamespace(data_dir="/data")
    backend.get_model()
    backend._clientset.models.get.assert_called_once_with(id=1, use_cache=not managed)


@pytest.mark.parametrize(
    "image_name, container_registry, expect_image_name, fallback_registry",
    [
        (
            "ghcr.io/ggml-org/llama.cpp:server",
            "test-registry.io",
            "ghcr.io/ggml-org/llama.cpp:server",
            None,
        ),
        (
            "gpustack/runner:cuda12.8-vllm0.10.2",
            "test-registry.io",
            "test-registry.io/gpustack/runner:cuda12.8-vllm0.10.2",
            None,
        ),
        (
            "foo/bar",
            "test-registry.io",
            "test-registry.io/foo/bar",
            None,
        ),
        ("ubuntu:24.04", "test-registry.io", "test-registry.io/ubuntu:24.04", None),
        (
            "gpustack/runner:cuda12.8-vllm0.10.2",
            None,
            "quay.nju.edu.cn/gpustack/runner:cuda12.8-vllm0.10.2",
            "quay.nju.edu.cn",
        ),
        (
            "quay.io/gpustack/runtime:pause",
            None,
            "quay.io/gpustack/runtime:pause",
            "quay.nju.edu.cn",
        ),
        (
            "gpustack/runner:cuda12.8-vllm0.10.2",
            None,
            "quay.io/gpustack/runner:cuda12.8-vllm0.10.2",
            "quay.io",
        ),
        (
            "lmsysorg/sglang:v0.5.5",
            "",
            "lmsysorg/sglang:v0.5.5",
            "quay.nju.edu.cn",
        ),
    ],
)
@pytest.mark.asyncio
async def test_apply_registry_override(
    image_name,
    container_registry,
    expect_image_name,
    fallback_registry,
    monkeypatch,
):
    backend = CustomServer.__new__(CustomServer)
    # CustomServer inherits _apply_registry_override from InferenceServer,
    # and _apply_registry_override accesses self._config.system_default_container_registry.
    # Since we constructed the instance via __new__ (without __init__),
    # the _config attribute does not exist. We attach a minimal stub config here.
    backend._config = types.SimpleNamespace(
        system_default_container_registry=container_registry,
    )
    backend._fallback_registry = fallback_registry

    assert (
        apply_registry_override_to_image(
            backend._config, image_name, backend._fallback_registry
        )
        == expect_image_name
    )

    if container_registry:
        backend._config = types.SimpleNamespace(system_default_container_registry=None)
        assert (
            apply_registry_override_to_image(
                backend._config, image_name, backend._fallback_registry
            )
            == image_name
        )


@pytest.mark.parametrize(
    "image_name, container_registry, fallback_registry, expect_image_name",
    [
        (
            "gpustack/runner:cuda13.0-vllm0.32.0",
            "registry.example.com",
            None,
            "registry.example.com/gpustack-ai/runner:cuda13.0-vllm0.32.0",
        ),
        (
            "gpustack/runtime:pause",
            "registry.example.com",
            None,
            "registry.example.com/gpustack-ai/runtime:pause",
        ),
        (
            "another-org/runner:cuda13.0-vllm0.32.0",
            "registry.example.com",
            None,
            "registry.example.com/another-org/runner:cuda13.0-vllm0.32.0",
        ),
        (
            "quay.io/gpustack/runner:cuda13.0-vllm0.32.0",
            "registry.example.com",
            None,
            "quay.io/gpustack/runner:cuda13.0-vllm0.32.0",
        ),
        (
            "gpustack-ai/gpustack:dev",
            None,
            "quay.io",
            "gpustack-ai/gpustack:dev",
        ),
        (
            "gpustack/runner:cuda13.0-vllm0.32.0",
            None,
            "quay.io",
            "quay.io/gpustack-ai/runner:cuda13.0-vllm0.32.0",
        ),
    ],
)
def test_apply_container_namespace(
    image_name,
    container_registry,
    fallback_registry,
    expect_image_name,
):
    config = types.SimpleNamespace(
        system_default_container_registry=container_registry,
        container_namespace="gpustack-ai",
    )

    assert (
        apply_registry_override_to_image(config, image_name, fallback_registry)
        == expect_image_name
    )


@pytest.mark.parametrize(
    "backend_parameters, expected",
    [
        (
            ["--ctx-size 1024"],
            ["--ctx-size", "1024"],
        ),
        (
            ["--served-model-name foo"],
            ["--served-model-name", "foo"],
        ),
        (
            ['--served-model-name "foo bar"'],
            ["--served-model-name", "foo bar"],
        ),
        (
            ['--arg1', '--arg2 "val with spaces"'],
            ['--arg1', '--arg2', 'val with spaces'],
        ),
        (
            ['--arg1 "val with spaces"', '--arg2="val with spaces"'],
            ['--arg1', 'val with spaces', '--arg2=val with spaces'],
        ),
        (
            [
                """--hf-overrides '{"architectures": ["NewModel"]}'""",
                """--hf-overrides={"architectures": ["NewModel"]}""",
            ],
            [
                '--hf-overrides',
                '{"architectures": ["NewModel"]}',
                """--hf-overrides={"architectures": ["NewModel"]}""",
            ],
        ),
        # Test cases for whitespace handling
        (
            [" --ctx-size=1024"],
            ["--ctx-size=1024"],
        ),
        (
            ["  --ctx-size 1024"],
            ["--ctx-size", "1024"],
        ),
        (
            [" --max-model-len=8192"],
            ["--max-model-len=8192"],
        ),
        (
            ["--foo bar=baz"],
            ["--foo", "bar=baz"],
        ),
        # Test negative number values
        (
            ["--temperature -0.5"],
            ["--temperature", "-0.5"],
        ),
        # Issue #5209: shell line-continuation backslashes pasted from docs
        (
            ["--tp 2 \\"],
            ["--tp", "2"],
        ),
        (
            ["--tp 2 \\", "--max-model-len 8192 \\"],
            ["--tp", "2", "--max-model-len", "8192"],
        ),
        (
            ["--tp 2 \\\n"],
            ["--tp", "2"],
        ),
        (
            None,
            [],
        ),
    ],
)
def test_flatten_backend_param(backend_parameters, expected):
    backend = CustomServer.__new__(CustomServer)
    backend._model = types.SimpleNamespace(backend_parameters=backend_parameters)
    backend.inference_backend = None
    assert backend._flatten_backend_param() == expected


@pytest.mark.parametrize(
    "backend_parameters, parameter_format, expected",
    [
        # Test space format conversion
        (["--ctx-size=1024"], ParameterFormatEnum.SPACE, ["--ctx-size", "1024"]),
        # llama.cpp short options like -n, -ngl, -m must keep single-dash form;
        # we never auto-coerce dash count even when normalizing format.
        (["-n-gpu-layers=0"], ParameterFormatEnum.SPACE, ["-n-gpu-layers", "0"]),
        (["-ngl 99"], ParameterFormatEnum.EQUAL, ["-ngl=99"]),
        # Test equal format conversion
        (["--ctx-size 1024"], ParameterFormatEnum.EQUAL, ["--ctx-size=1024"]),
        (["-ctx-size 1024"], ParameterFormatEnum.EQUAL, ["-ctx-size=1024"]),
        # Test no conversion (None)
        (["--ctx-size 1024"], None, ["--ctx-size", "1024"]),
        (["--ctx-size=1024"], None, ["--ctx-size=1024"]),
        # Test flag parameters (no value)
        (["--verbose"], ParameterFormatEnum.SPACE, ["--verbose"]),
        (["--verbose"], ParameterFormatEnum.EQUAL, ["--verbose"]),
        (["--verbose"], None, ["--verbose"]),
        # Test parameters with spaces in value
        (['--name "my model"'], ParameterFormatEnum.SPACE, ["--name", "my model"]),
        (['--name "my model"'], ParameterFormatEnum.EQUAL, ["--name=my model"]),
        # Test multiple parameters
        (
            ["--ctx-size=1024", "--n-gpu-layers=0"],
            ParameterFormatEnum.SPACE,
            ["--ctx-size", "1024", "--n-gpu-layers", "0"],
        ),
        (
            ["--ctx-size 1024", "--n-gpu-layers 0"],
            ParameterFormatEnum.EQUAL,
            ["--ctx-size=1024", "--n-gpu-layers=0"],
        ),
        # Test mixed formats with conversion
        (
            ["--ctx-size=1024", "--n-gpu-layers 0"],
            ParameterFormatEnum.SPACE,
            ["--ctx-size", "1024", "--n-gpu-layers", "0"],
        ),
        (
            ["--ctx-size 1024", "--n-gpu-layers=0"],
            ParameterFormatEnum.EQUAL,
            ["--ctx-size=1024", "--n-gpu-layers=0"],
        ),
        # Test parameters with multiple values
        (
            ['--arg "value1 value2 value3"'],
            ParameterFormatEnum.SPACE,
            ["--arg", "value1 value2 value3"],
        ),
        (
            ['--arg "value1 value2 value3"'],
            ParameterFormatEnum.EQUAL,
            ["--arg=value1 value2 value3"],
        ),
        # Test negative number values
        (
            ["--temperature -0.5"],
            ParameterFormatEnum.SPACE,
            ["--temperature", "-0.5"],
        ),
        (
            ["--temperature -0.5"],
            ParameterFormatEnum.EQUAL,
            ["--temperature=-0.5"],
        ),
        (
            ["--temperature=-0.5"],
            ParameterFormatEnum.SPACE,
            ["--temperature", "-0.5"],
        ),
        # ----- issue #5200: multiple --key in a single slot -----
        # Space form, no enforced target format: keep original separators.
        (
            ["--gpu-memory-utilization 0.8 --max-model-len 8192"],
            None,
            ["--gpu-memory-utilization", "0.8", "--max-model-len", "8192"],
        ),
        # Equal form previously folded into the first key's value.
        (
            ["--gpu-memory-utilization=0.8 --max-model-len=8192"],
            None,
            ["--gpu-memory-utilization=0.8", "--max-model-len=8192"],
        ),
        # Mixed forms; parameter_format=SPACE normalizes them all.
        (
            ["--gpu-memory-utilization 0.8 --max-model-len=8192"],
            ParameterFormatEnum.SPACE,
            ["--gpu-memory-utilization", "0.8", "--max-model-len", "8192"],
        ),
        # Mixed forms; parameter_format=EQUAL normalizes them all.
        (
            ["--gpu-memory-utilization 0.8 --max-model-len=8192"],
            ParameterFormatEnum.EQUAL,
            ["--gpu-memory-utilization=0.8", "--max-model-len=8192"],
        ),
        # Flag-only mixed with valued params in one slot.
        (
            ["--enable-prefix-caching --tp 8 --trust-remote-code"],
            ParameterFormatEnum.SPACE,
            ["--enable-prefix-caching", "--tp", "8", "--trust-remote-code"],
        ),
        # Negative value inside a multi-param slot stays bound to its key.
        (
            ["--temperature -0.5 --top-p 0.9"],
            ParameterFormatEnum.EQUAL,
            ["--temperature=-0.5", "--top-p=0.9"],
        ),
        # JSON value (equal form) followed by another --key — JSON masking
        # keeps the JSON intact across the split.
        (
            [
                '--compilation-config={"cudagraph_mode": "FULL_DECODE_ONLY"} '
                '--max-model-len 65536'
            ],
            None,
            [
                '--compilation-config={"cudagraph_mode": "FULL_DECODE_ONLY"}',
                '--max-model-len',
                '65536',
            ],
        ),
        # Quoted JSON value (space form) followed by another --key.
        (
            ['--speculative-config \'{"num_speculative_tokens": 2}\' --tp 8'],
            None,
            [
                '--speculative-config',
                '{"num_speculative_tokens": 2}',
                '--tp',
                '8',
            ],
        ),
        # Shell line-continuation in the middle of a single slot.
        (
            ["--tp 2 \\\n--max-model-len 8192"],
            ParameterFormatEnum.SPACE,
            ["--tp", "2", "--max-model-len", "8192"],
        ),
        # vLLM --lora-modules with multiple JSON values (flat-token form).
        # parameter_format=EQUAL must NOT fold multi-value into --key=v1=v2;
        # the cluster stays in space form because equal form is unsafe here.
        (
            [
                "--lora-modules",
                '{"name": "x1", "path": "/p1"}',
                '{"name": "x2", "path": "/p2"}',
            ],
            ParameterFormatEnum.EQUAL,
            [
                "--lora-modules",
                '{"name": "x1", "path": "/p1"}',
                '{"name": "x2", "path": "/p2"}',
            ],
        ),
        # Same multi-value cluster, SPACE target — passes through.
        (
            [
                "--lora-modules",
                '{"name": "x1"}',
                '{"name": "x2"}',
            ],
            ParameterFormatEnum.SPACE,
            [
                "--lora-modules",
                '{"name": "x1"}',
                '{"name": "x2"}',
            ],
        ),
    ],
)
def test_flatten_backend_param_with_format_conversion(
    backend_parameters, parameter_format, expected
):
    backend = CustomServer.__new__(CustomServer)
    backend._model = types.SimpleNamespace(backend_parameters=backend_parameters)

    # Mock the inference backend with parameter_format configuration
    if parameter_format is not None:
        inference_backend = types.SimpleNamespace(parameter_format=parameter_format)
        backend.inference_backend = inference_backend
    else:
        backend.inference_backend = None

    assert backend._flatten_backend_param() == expected


@pytest.mark.parametrize(
    "backend_parameters, backend_version, expected",
    [
        (None, None, []),
        ([], "0.15.2", []),
        ([], "0.16.0rc1", []),
        ([], "0.16.0rc1-cu128-custom", []),
        ([], "0.17.0-cu128-custom", ["--disable-access-log-for-endpoints", "/metrics"]),
        ([], "0.16.0", ["--disable-access-log-for-endpoints", "/metrics"]),
        ([], "0.16.0-custom", ["--disable-access-log-for-endpoints", "/metrics"]),
        (
            ["--disable-access-log-for-endpoints=/health,/metrics"],
            "0.16.0",
            [],
        ),
        (
            ["--disable-access-log-for-endpoints", "/health,/metrics"],
            "0.16.0",
            [],
        ),
    ],
)
def test_vllm_access_log_arguments(backend_parameters, backend_version, expected):
    assert (
        get_vllm_access_log_arguments(backend_parameters, backend_version) == expected
    )


@pytest.mark.parametrize(
    "backend_parameters, backend_version, expected",
    [
        (None, None, []),
        ([], "nightly", []),
        ([], "0.5.8", []),
        ([], "0.5.8.post1.dev1", []),
        ([], "0.5.8.post1", ["--uvicorn-access-log-exclude-prefixes", "/metrics"]),
        (
            [],
            "0.5.8.post1-CUSTOM",
            ["--uvicorn-access-log-exclude-prefixes", "/metrics"],
        ),
        (
            ["--uvicorn-access-log-exclude-prefixes=/health"],
            "0.5.8.post1",
            [],
        ),
        (
            ["--uvicorn-access-log-exclude-prefixes", "/health"],
            "0.5.8.post1",
            [],
        ),
    ],
)
def test_sglang_access_log_arguments(backend_parameters, backend_version, expected):
    assert (
        get_sglang_access_log_arguments(backend_parameters, backend_version) == expected
    )


@pytest.mark.parametrize(
    "backend_parameters, backend_version, expected",
    [
        # Unknown version: do not inject (we cannot version-gate it).
        (None, None, []),
        # Below the v0.9.0.1 cutoff: skipped (V1 silently dropped the field).
        ([], "0.9.0", []),
        # At/after the cutoff: injected.
        ([], "0.9.0.1", ["--enable-prompt-tokens-details"]),
        ([], "0.9.0.1-custom", ["--enable-prompt-tokens-details"]),
        ([], "0.16.0rc1-cu128-custom", ["--enable-prompt-tokens-details"]),
        ([], "0.10.0", ["--enable-prompt-tokens-details"]),
        # User explicitly opted in: do not duplicate.
        (["--enable-prompt-tokens-details"], "0.10.0", []),
        # User explicitly opted out: respect their choice.
        (["--no-enable-prompt-tokens-details"], "0.10.0", []),
        # Prefix-caching flags are not GPUStack's responsibility — left to the user.
        (["--enable-prefix-caching"], "0.10.0", ["--enable-prompt-tokens-details"]),
    ],
)
def test_vllm_cache_report_arguments(backend_parameters, backend_version, expected):
    assert (
        get_vllm_cache_report_arguments(backend_parameters, backend_version) == expected
    )


@pytest.mark.parametrize(
    "backend_parameters, backend_version, expected",
    [
        # Unknown version: do not inject (we cannot version-gate it).
        (None, None, []),
        # Below the v0.3.4 cutoff: skipped.
        ([], "0.3.3", []),
        ([], "0.3.4rc1", []),
        ([], "0.3.4rc1-custom", []),
        ([], "nightly", []),
        # At/after the cutoff: injected.
        ([], "0.3.4", ["--enable-cache-report"]),
        ([], "0.3.4-custom", ["--enable-cache-report"]),
        ([], "0.3.4-cu126-custom", ["--enable-cache-report"]),
        ([], "0.5.8.post1", ["--enable-cache-report"]),
        # User already passed it: do not duplicate.
        (["--enable-cache-report"], "0.5.8.post1", []),
    ],
)
def test_sglang_cache_report_arguments(backend_parameters, backend_version, expected):
    assert (
        get_sglang_cache_report_arguments(backend_parameters, backend_version)
        == expected
    )


@pytest.mark.parametrize(
    "backend_parameters, present",
    [
        # GPUStack leaves the engine on its own scheduling policy. The flag
        # is the operator's to pass, and is never added for them.
        ([], False),
        (["--scheduling-policy", "priority"], True),
    ],
)
def test_the_launch_command_carries_the_priority_policy_only_if_the_user_passed_it(
    backend_parameters, present
):
    """A priority is carried into a request only where the deployment turned
    the policy on itself; the command line adds nothing it was not given."""
    backend = VLLMServer.__new__(VLLMServer)
    backend.inference_backend = None
    backend._model_path = "/models/llm"
    backend._worker = types.SimpleNamespace(ip="192.168.50.10")
    backend._model_instance = types.SimpleNamespace(
        model_name="llm",
        distributed_servers=None,
        gpu_indexes=[],
        ports=[4000],
        computed_resource_claim=None,
        mounted_loras=None,
    )
    backend._model = types.SimpleNamespace(
        name="llm",
        backend=BackendEnum.VLLM,
        backend_parameters=backend_parameters,
        backend_version="0.11.1",
        image_name=None,
        categories=[],
        extended_kv_cache=None,
        speculative_config=None,
    )
    backend._backend_family = None
    backend._derive_max_model_len = lambda: None
    backend._get_speculative_arguments = lambda: []
    backend._get_selected_gpu_devices = lambda: [
        types.SimpleNamespace(vendor="NVIDIA", arch_family=None)
    ]

    arguments, injected = backend._build_command_args(port=4000, is_distributed=False)

    assert ("--scheduling-policy" in arguments) is present
    assert "--scheduling-policy" not in injected


@pytest.mark.parametrize(
    "backend_name, backend_version, expected_error, expected_message",
    [
        (BackendEnum.SGLANG, None, RuntimeError, "workload setup reached"),
        (BackendEnum.SGLANG, "0.5.4", ValueError, "do not support Diffusion models"),
        (BackendEnum.SGLANG, "0.5.4-custom", RuntimeError, "workload setup reached"),
        (BackendEnum.SGLANG, "0.5.6", RuntimeError, "workload setup reached"),
        ("vendor-sglang", "0.5.4", RuntimeError, "workload setup reached"),
    ],
)
def test_sglang_diffusion_checks_only_known_backend_versions(
    backend_name, backend_version, expected_error, expected_message
):
    backend = SGLangServer.__new__(SGLangServer)
    backend.is_diffusion = True
    backend._model = types.SimpleNamespace(
        backend=backend_name, backend_version=backend_version, image_name=None
    )
    backend.inference_backend = InferenceBackend(
        backend_name=backend_name,
        backend_family=(
            BackendEnum.SGLANG if backend_name != BackendEnum.SGLANG else None
        ),
    )

    def reach_workload_setup(*args):
        raise RuntimeError("workload setup reached")

    backend._override_entrypoint = reach_workload_setup

    with pytest.raises(expected_error, match=expected_message):
        backend._create_workload(None, None, None, [], {}, "sglang/nightly")


@pytest.mark.parametrize(
    "backend_version, supports_bounds",
    [
        ("0.5.9", True),
        ("0.5.10rc0", True),
        ("0.5.10", False),
        ("0.5.21", False),
        pytest.param(None, False, id="unknown"),
        pytest.param("custom", False, id="unparseable"),
    ],
)
@pytest.mark.parametrize(
    "min_length, max_length",
    [(1, 10), (2, 4), (2, None), (None, 4), (None, None), (0, 0)],
    ids=[
        "ui-defaults",
        "both-bounds",
        "min-only",
        "max-only",
        "unbounded",
        "zero-bounds",
    ],
)
@pytest.mark.parametrize("backend_name", [BackendEnum.SGLANG, "vendor-sglang"])
def test_sglang_ngram_match_length_arguments(
    backend_version, supports_bounds, min_length, max_length, caplog, backend_name
):
    supports_bounds = supports_bounds and backend_name == BackendEnum.SGLANG
    backend = SGLangServer.__new__(SGLangServer)
    backend._model = types.SimpleNamespace(
        backend=backend_name,
        backend_version=backend_version,
        backend_parameters=[],
        speculative_config=SpeculativeConfig(
            enabled=True,
            algorithm="ngram",
            num_draft_tokens=8,
            ngram_min_match_length=min_length,
            ngram_max_match_length=max_length,
        ),
    )
    backend._pretrained_config = types.SimpleNamespace(architectures=[])

    expected = [
        "--speculative-algorithm",
        "NGRAM",
        "--speculative-num-draft-tokens",
        "8",
    ]
    if supports_bounds and max_length:
        expected.extend(["--speculative-ngram-max-match-window-size", str(max_length)])
    if supports_bounds and min_length:
        expected.extend(["--speculative-ngram-min-match-window-size", str(min_length)])
    expected.extend(["--speculative-num-steps", "5", "--speculative-eagle-topk", "4"])
    with caplog.at_level(logging.WARNING, logger="gpustack.worker.backends.sglang"):
        assert backend._get_speculative_arguments() == expected

    if (min_length or max_length) and not supports_bounds:
        assert len(caplog.records) == 1
        record = caplog.records[0]
        assert record.levelno == logging.WARNING
        message = record.getMessage()
        assert f"ngram_min_match_length={min_length}" in message
        assert f"ngram_max_match_length={max_length}" in message
        assert "--speculative-ngram-min-match-window-size" in message
        assert "--speculative-ngram-max-match-window-size" in message
        reported_version = (
            backend_version if backend_name == BackendEnum.SGLANG else None
        )
        assert f"backend version: {reported_version or 'unknown'}" in message
        assert "SGLang's own n-gram defaults" in message
    else:
        assert not caplog.records


@pytest.mark.parametrize(
    "config, draft_path, expected",
    [
        pytest.param(
            dict(algorithm="mtp", num_draft_tokens=3),
            None,
            {"method": "mtp", "num_speculative_tokens": 3},
            id="known-algorithm",
        ),
        pytest.param(
            dict(algorithm="dflash", draft_model="org/Draft", num_draft_tokens=7),
            "/cache/org/Draft",
            {
                "method": "dflash",
                "num_speculative_tokens": 7,
                "model": "/cache/org/Draft",
            },
            id="vllm-own-method",
        ),
        pytest.param(
            dict(draft_model="org/Draft.speculator", num_draft_tokens=5),
            "/cache/org/Draft.speculator",
            {"num_speculative_tokens": 5, "model": "/cache/org/Draft.speculator"},
            id="method-from-draft-config",
        ),
        pytest.param(dict(num_draft_tokens=5), None, None, id="nothing-to-run"),
    ],
)
def test_vllm_speculative_arguments(config, draft_path, expected):
    backend = VLLMServer.__new__(VLLMServer)
    backend._model = types.SimpleNamespace(
        speculative_config=SpeculativeConfig(enabled=True, **config)
    )
    backend._draft_model_path = draft_path

    arguments = backend._get_speculative_arguments()

    if expected is None:
        assert arguments == []
    else:
        assert arguments[0] == "--speculative-config"
        assert json.loads(arguments[1]) == expected


@pytest.mark.parametrize(
    "algorithm, parameters, expected",
    [
        pytest.param(
            "eagle3",
            [],
            ["--speculative-algorithm", "EAGLE3", "--speculative-num-steps", "5"],
            id="known-takes-default-steps",
        ),
        pytest.param(
            "eagle3",
            ["--speculative-num-steps=3"],
            ["--speculative-algorithm", "EAGLE3"],
            id="steps-set-in-parameters",
        ),
        pytest.param(
            "dflash",
            [],
            ["--speculative-algorithm", "DFLASH"],
            id="sglang-own-takes-no-default-steps",
        ),
    ],
)
def test_sglang_speculative_algorithm_arguments(algorithm, parameters, expected):
    backend = SGLangServer.__new__(SGLangServer)
    backend._model = types.SimpleNamespace(
        backend="SGLang",
        backend_version="0.5.23",
        backend_parameters=parameters,
        speculative_config=SpeculativeConfig(enabled=True, algorithm=algorithm),
    )
    backend._pretrained_config = types.SimpleNamespace(architectures=[])
    backend._draft_model_path = None

    arguments = backend._get_speculative_arguments()

    assert arguments[: len(expected)] == expected
    if "--speculative-num-steps" not in expected:
        assert "--speculative-num-steps" not in arguments


CACHE_ENV_BACKENDS = [
    (VLLMServer, "VLLM_CACHE_ROOT", "vllm"),
    (SGLangServer, "SGLANG_CACHE_DIR", "sglang"),
]


@pytest.mark.parametrize("backend_class, variable, subdirectory", CACHE_ENV_BACKENDS)
def test_set_cache_env_defaults_to_config_cache_dir(
    tmp_path, backend_class, variable, subdirectory
):
    backend = backend_class.__new__(backend_class)
    backend._config = types.SimpleNamespace(cache_dir=str(tmp_path))

    env = {}
    backend._set_cache_env(env, variable, subdirectory)

    expected = tmp_path / subdirectory
    assert env[variable] == str(expected)
    assert expected.is_dir()

    # Without a config there is nothing to point at.
    backend._config = None
    env = {}
    backend._set_cache_env(env, variable, subdirectory)
    assert env == {}


@pytest.mark.parametrize("backend_class, variable, subdirectory", CACHE_ENV_BACKENDS)
def test_set_cache_env_respects_user_override(
    tmp_path, backend_class, variable, subdirectory
):
    backend = backend_class.__new__(backend_class)
    backend._config = types.SimpleNamespace(cache_dir=str(tmp_path))

    env = {variable: "/custom/cache"}
    backend._set_cache_env(env, variable, subdirectory)

    assert env[variable] == "/custom/cache"
    # Default cache dir should not be created when the user overrode it.
    assert not (tmp_path / subdirectory).exists()


@pytest.mark.parametrize("backend_class, variable, subdirectory", CACHE_ENV_BACKENDS)
def test_set_cache_env_keeps_the_value_set_on_the_worker(
    tmp_path, monkeypatch, backend_class, variable, subdirectory
):
    monkeypatch.setenv(variable, "/fast-disk/cache")
    backend = backend_class.__new__(backend_class)
    backend._config = types.SimpleNamespace(cache_dir=str(tmp_path))

    env = {}
    backend._set_cache_env(env, variable, subdirectory)

    assert env == {variable: "/fast-disk/cache"}
    assert not (tmp_path / subdirectory).exists()


@pytest.mark.parametrize(
    "env, obstacle",
    [
        ({}, "file"),
        ({}, "read-only"),
        ({"GPUSTACK_MODEL_RUNTIME_UID": "999999"}, None),
    ],
)
def test_set_cache_env_leaves_out_an_unusable_directory(
    tmp_path, monkeypatch, caplog, env, obstacle
):
    """The engine must start without a cache rather than not at all."""
    if obstacle == "file":
        (tmp_path / "vllm").write_text("")
    if obstacle == "read-only":
        monkeypatch.setattr("os.access", lambda *_: False)
    backend = VLLMServer.__new__(VLLMServer)
    backend._config = types.SimpleNamespace(cache_dir=str(tmp_path))

    given = dict(env)
    backend._set_cache_env(env, "VLLM_CACHE_ROOT", "vllm")

    assert env == given
    assert "VLLM_CACHE_ROOT will not be set" in caplog.text


@pytest.mark.parametrize(
    "mirrored, in_container, mounted",
    [(False, False, True), (False, True, False), (True, True, False)],
)
def test_compile_cache_is_mounted_for_a_worker_on_the_host(
    tmp_path, monkeypatch, mirrored, in_container, mounted
):
    monkeypatch.setattr(
        "gpustack_runtime.envs.GPUSTACK_RUNTIME_DEPLOY_MIRRORED_DEPLOYMENT", mirrored
    )
    monkeypatch.setattr(
        "gpustack.worker.backends.base._in_container", lambda: in_container
    )
    backend = VLLMServer.__new__(VLLMServer)
    backend._config = types.SimpleNamespace(cache_dir=str(tmp_path))
    backend._model_path = "/models/qwen/model"
    backend._model = types.SimpleNamespace(volume_mounts=None)
    backend._pd_injection = lambda: None

    backend._set_cache_env({}, "VLLM_CACHE_ROOT", "vllm")
    paths = [m.path for m in backend._get_configured_mounts()]

    assert (str(tmp_path / "vllm") in paths) is mounted


def _vllm_backend_with_kv_cache(
    extended_kv_cache,
    cache_config=None,
    device_info=("cuda", None, None),
    backend_version=None,
    vram_claim=0,
    gpu_count=1,
):
    backend = VLLMServer.__new__(VLLMServer)
    backend._model = types.SimpleNamespace(
        backend=BackendEnum.VLLM,
        extended_kv_cache=extended_kv_cache,
        backend_version=backend_version,
        image_name=None,
    )
    backend._model_instance = types.SimpleNamespace(cache_config=cache_config)
    backend._worker = types.SimpleNamespace(ip="10.0.0.7")
    backend._get_device_info = lambda: device_info
    backend._get_total_vram_claim = lambda: vram_claim
    backend._get_selected_gpu_devices = lambda: [
        types.SimpleNamespace(index=i) for i in range(gpu_count)
    ]
    return backend


def _vllm_backend_claiming(worker_id, instance_worker_id, vram, subordinates=()):
    """A backend reading its VRAM claim off the instance record, from the
    perspective of one of the workers the instance is placed on."""
    backend = VLLMServer.__new__(VLLMServer)
    backend._worker = types.SimpleNamespace(id=worker_id)
    backend._model_instance = types.SimpleNamespace(
        worker_id=instance_worker_id,
        computed_resource_claim=types.SimpleNamespace(vram=vram),
        distributed_servers=types.SimpleNamespace(
            workloads=None,
            subordinate_workers=[
                types.SimpleNamespace(
                    worker_id=sub_worker_id,
                    computed_resource_claim=types.SimpleNamespace(vram=sub_vram),
                )
                for sub_worker_id, sub_vram in subordinates
            ],
        ),
    )
    return backend


def _shared_kv_cache_config():
    return ExtendedKVCacheConfig(
        enabled=True,
        mode=KVCacheModeEnum.SHARED,
        cache_service_id=3,
        ram_size=8,
        chunk_size=256,
    )


def test_vllm_shared_kv_cache_injected_applies_snapshot_env_and_args():
    snapshot = CacheConfigSnapshot(
        cache_service_id=3,
        env={"MOONCAKE_CONFIG_PATH": "/etc/mooncake.json"},
        args=["--kv-transfer-config", '{"kv_connector":"MooncakeConnector"}'],
        injected=True,
    )
    backend = _vllm_backend_with_kv_cache(
        _shared_kv_cache_config(), cache_config=snapshot
    )

    env = {}
    backend._set_extended_kv_cache_env(env)
    # Snapshot env is applied verbatim; local CPU cache sizing does not fire.
    assert env == {"MOONCAKE_CONFIG_PATH": "/etc/mooncake.json"}

    # The snapshot is applied verbatim — provider-specific knowledge
    # (e.g. LMCache's --shutdown-timeout) lives in the catalog args.
    assert backend._build_extended_kv_cache_arguments(None) == [
        "--kv-transfer-config",
        '{"kv_connector":"MooncakeConnector"}',
    ]


@pytest.mark.parametrize(
    "cache_config",
    [
        None,
        CacheConfigSnapshot(
            cache_service_id=3, injected=False, reason="Cache service is not running."
        ),
    ],
)
def test_vllm_shared_kv_cache_not_injected_starts_without_cache(cache_config):
    backend = _vllm_backend_with_kv_cache(
        _shared_kv_cache_config(), cache_config=cache_config
    )

    env = {}
    backend._set_extended_kv_cache_env(env)
    assert env == {}

    assert backend._build_extended_kv_cache_arguments(None) == []


def test_vllm_shared_kv_cache_has_no_worker_vendor_gate():
    """Shared mode applies the snapshot on any accelerator: the catalog's
    framework-scoped integrations are the single accelerator gate (an
    unsupported framework never gets an injected snapshot), so the worker
    must not second-guess it and drop half the injection."""
    snapshot = CacheConfigSnapshot(
        cache_service_id=3,
        env={"PYTHONHASHSEED": "0"},
        args=["--kv-transfer-config", '{"kv_connector":"LMCacheMPConnector"}'],
        injected=True,
    )
    backend = _vllm_backend_with_kv_cache(
        _shared_kv_cache_config(), cache_config=snapshot
    )
    backend._get_device_info = lambda: ("cann", None, None)

    env = {}
    backend._set_extended_kv_cache_env(env)
    assert env == {"PYTHONHASHSEED": "0"}
    assert backend._build_extended_kv_cache_arguments(None) == [
        "--kv-transfer-config",
        '{"kv_connector":"LMCacheMPConnector"}',
    ]


@pytest.mark.parametrize(
    "device_info, backend_version",
    [
        (("cuda", None, None), "0.33.0"),
        (("cuda", None, None), "0.34.0"),
        (("rocm", None, None), "0.33.0"),
        (("rocm", None, None), "0.34.0"),
        (("cann", None, "Ascend910B3"), "0.23.0"),
        (("cann", None, "Ascend910B3"), "0.32.0"),
        (("cann", None, "Ascend910B3"), "0.32.0-custom"),
        (("cann", None, "Ascend910B3"), "V0.32.0-custom"),
    ],
)
def test_vllm_local_kv_cache_wires_simple_cpu_offload_connector(
    device_info, backend_version, caplog
):
    """SimpleCPUOffloadConnector takes a per-rank size and no extra env vars.
    A worker budget of 4 GiB over two cards gives each rank 2 GiB."""
    caplog.set_level(logging.WARNING)
    backend = _vllm_backend_with_kv_cache(
        ExtendedKVCacheConfig(enabled=True, ram_size=4, chunk_size=256),
        device_info=device_info,
        backend_version=backend_version,
        gpu_count=2,
    )

    env = {}
    backend._set_extended_kv_cache_env(env)
    assert env == {}

    assert backend._build_extended_kv_cache_arguments(None) == [
        "--kv-transfer-config",
        '{"kv_connector":"SimpleCPUOffloadConnector","kv_role":"kv_both",'
        '"kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":2147483648}}',
    ]
    assert "Cache chunk size does not apply" in caplog.text


@pytest.mark.parametrize(
    "vendor, version, cards, generated, params, engine_gib",
    [
        ("cann", "0.34.0", 1, [], [], 8),
        ("cann", "0.34.0-custom", 1, [], [], 8),
        ("cann", "0.34.0-rc1", 1, [], [], 8),
        ("cann", "0.34.0-rc1-custom", 1, [], [], 8),
        ("cann", "nightly-custom", 1, [], [], 8),
        ("cann", "vllm-ascend-0.34.0-custom", 1, [], [], 8),
        ("ascend", "0.34.0rc1", 2, ["--tensor-parallel-size", "2"], [], 8),
        ("cann", "0.34.0", 4, ["--tp", "4"], ["--tensor_parallel_size=2", "--dp 2"], 4),
        ("cann", "0.35.0", 4, [], ["--tp=2", "--pcp=2"], 8),
        ("cann", "0.34.0", 2, ["--tp", "4"], [], 16),
    ],
)
def test_ascend_offloading_connector_uses_one_engine_budget(
    vendor, version, cards, generated, params, engine_gib
):
    """Each DP engine gets the sum of its TP and PCP ranks' shares."""
    backend = _vllm_backend_with_kv_cache(
        ExtendedKVCacheConfig(enabled=True, ram_size=8),
        device_info=(vendor, None, "Ascend910B3"),
        backend_version=version,
        gpu_count=cards,
    )
    backend._model.backend_parameters = params
    ctx = types.SimpleNamespace(generated_arguments=generated)
    env = {}
    backend._set_extended_kv_cache_env(env)
    assert env == {}
    flag, config = backend._build_extended_kv_cache_arguments(ctx)
    assert flag == "--kv-transfer-config"
    assert json.loads(config) == {
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "cpu_bytes_to_use": engine_gib * 1024**3,
            "offload_prompt_only": False,
        },
    }


@pytest.mark.parametrize(
    "version,parameters,expected_connector",
    [
        ("0.34.0", ["--config config.yaml", "--tensor-parallel-size 1"], None),
        ("0.34.0", ["--config=config.yaml", "--tp=3"], None),
        (
            "0.34.0",
            ["--pipeline-parallel-size=1", "--config config.yaml", "--tp=3"],
            "OffloadingConnector",
        ),
        (
            "nightly-custom",
            [
                "--config config.yaml",
                "--kv-transfer-config",
                '{"kv_connector":"CustomConnector","kv_role":"kv_both"}',
            ],
            "CustomConnector",
        ),
        ("0.34.0", ["--pipeline-parallel-size {{gpu_count}}"], None),
        ("V0.32.0-custom", ["--pipeline-parallel-size {{gpu_count}}"], None),
        ("0.34.0", ["--tensor-parallel-size={{gpu_count}}"], "OffloadingConnector"),
        ("0.34.0", ["--pp={{gpu_count}}", "--pp=1", "--tp=3"], "OffloadingConnector"),
        ("0.35.0-custom", ["--pp={{gpu_count}}"], None),
        (
            "nightly-custom",
            [
                "--pp={{gpu_count}}",
                "--kv-transfer-config",
                '{"kv_connector":"CustomConnector","kv_role":"kv_both"}',
            ],
            "CustomConnector",
        ),
    ],
)
def test_ascend_cache_uses_rendered_command_arguments(
    version, parameters, expected_connector
):
    backend = _vllm_backend_with_kv_cache(
        ExtendedKVCacheConfig(enabled=True, ram_size=3),
        device_info=("cann", None, "Ascend910B3"),
        backend_version=version,
    )
    backend.inference_backend = None
    backend._model_path = "/models/llm"
    backend._model.name = "llm"
    backend._model.backend_parameters = parameters
    backend._model.categories = [CategoryEnum.LLM]
    backend._model.speculative_config = None
    backend._model_instance = types.SimpleNamespace(
        model_name="llm",
        distributed_servers=None,
        gpu_indexes=[0, 1, 2],
        ports=[4000],
        computed_resource_claim=None,
        mounted_loras=None,
    )
    backend._get_speculative_arguments = lambda: []
    backend._get_selected_gpu_devices = lambda: [
        types.SimpleNamespace(index=i, vendor="ascend", arch_family="Ascend910B3")
        for i in range(3)
    ]

    args, _ = backend._build_command_args(port=4000, is_distributed=False)
    if parameters[0] == "--pp={{gpu_count}}":
        assert "--pipeline-parallel-size=3" in args
    else:
        assert parameters[0].replace("{{gpu_count}}", "3") in " ".join(args)
    if expected_connector is None:
        assert "--kv-transfer-config" not in args
        return
    assert args.count("--kv-transfer-config") == 1
    config = json.loads(args[args.index("--kv-transfer-config") + 1])
    assert config["kv_connector"] == expected_connector
    if expected_connector == "OffloadingConnector":
        assert config["kv_connector_extra_config"]["cpu_bytes_to_use"] == 3 * 1024**3


@pytest.mark.parametrize(
    "version,params,generated",
    [
        ("0.32.0", ["--pp=3"], []),
        ("0.32.0", [], ["--config", "/models/serve.yaml"]),
        ("0.34.0", ["--config=serve.yaml", "--pp=2"], []),
        ("0.34.0", ["--pp=3"], []),
        ("0.34.0-rc1-custom", [], ["--pipeline-parallel-size", "2"]),
        (None, ["-pp", "2"], []),
    ],
)
def test_ascend_offloading_skips_pipeline_parallelism(
    version, params, generated, caplog
):
    """Per-stage CPU block counts can differ even with equal memory budgets."""
    backend = _vllm_backend_with_kv_cache(
        ExtendedKVCacheConfig(enabled=True, ram_size=3),
        device_info=("cann", None, "Ascend910B3"),
        backend_version=version,
    )
    backend._model.backend_parameters = params
    ctx = types.SimpleNamespace(generated_arguments=generated)
    assert backend._build_extended_kv_cache_arguments(ctx) == []
    assert "Skipping automatic KV cache offload" in caplog.text
    assert "pipeline parallelism" in caplog.text


@pytest.mark.parametrize(
    "worker_id,executor,parallelism,engine_gib",
    [
        (1, "mp", ["--tp=2"], 64),
        (2, "mp", ["--tp=2"], 64),
        (1, "ray", ["--tp=1", "--dp=2"], 32),
        (1, "mp", ["--tp=1", "--dp=2", "--data-parallel-backend=ray"], 32),
        (1, "mp", ["--tp=1", "--dp=2"], 48),
        (2, "mp", ["--tp=1", "--dp=2"], 32),
    ],
)
def test_ascend_cross_node_cache_budget(worker_id, executor, parallelism, engine_gib):
    """A shared engine or Ray config must fit the smallest worker's claim."""
    gib = 1024**3
    backend = _vllm_backend_claiming(
        worker_id, 1, {0: 24 * gib}, subordinates=[(2, {0: 16 * gib})]
    )
    backend._model = types.SimpleNamespace(
        backend=BackendEnum.VLLM,
        backend_version="0.34.0",
        backend_parameters=[f"--distributed-executor-backend={executor}", *parallelism],
        extended_kv_cache=ExtendedKVCacheConfig(enabled=True, ram_ratio=2),
    )
    backend._model_instance.gpu_indexes = [0]
    backend._model_instance.distributed_servers.subordinate_workers[0].gpu_indexes = [0]
    backend._get_selected_gpu_devices = lambda: [types.SimpleNamespace(index=0)]

    _, config = backend._build_local_kv_cache_arguments("cann", "Ascend910B3")
    extra = json.loads(config)["kv_connector_extra_config"]
    assert extra["cpu_bytes_to_use"] == engine_gib * gib


@pytest.mark.parametrize("mode", ["external", "hybrid"])
@pytest.mark.parametrize("worker_id,engine_gib", [(7, 8), (8, 16)])
def test_ascend_offloading_uses_managed_launch_topology(mode, worker_id, engine_gib):
    """An 8+4 allocation runs two TP4 replicas on the head and one on the follower."""
    from gpustack.schemas.models import ModelInstanceSubordinateWorker

    backend = _vllm_backend_with_kv_cache(
        ExtendedKVCacheConfig(enabled=True, ram_size=16),
        device_info=("cann", None, "Ascend910B3"),
        backend_version="0.34.0",
        gpu_count=8 if worker_id == 7 else 4,
    )
    backend._model.backend_parameters = [f"--data-parallel-{mode}-lb"]
    backend._worker.id = worker_id
    backend._model_instance.worker_id = 7
    backend._model_instance.gpu_indexes = list(range(8))
    backend._model_instance.distributed_servers = DistributedServers(
        workloads=[],
        subordinate_workers=[
            ModelInstanceSubordinateWorker(worker_id=8, gpu_indexes=list(range(4)))
        ],
    )
    ctx = types.SimpleNamespace(generated_arguments=["--tensor-parallel-size", "8"])
    _, config = backend._build_extended_kv_cache_arguments(ctx)
    extra = json.loads(config)["kv_connector_extra_config"]
    assert extra["cpu_bytes_to_use"] == engine_gib * 1024**3


@pytest.mark.parametrize("mode", ["external", "hybrid"])
@pytest.mark.parametrize(
    "provisional", [["--pipeline-parallel-size", "2"], ["--config", "config.yaml"]]
)
def test_ascend_offload_matches_final_managed_command(mode, provisional):
    from gpustack.utils.command import find_parameter

    backend, plan = _external_backend(vendor="Huawei")
    backend._model.backend = BackendEnum.VLLM
    backend._model.backend_version = "0.34.0"
    backend._model.extended_kv_cache = ExtendedKVCacheConfig(enabled=True, ram_size=8)
    backend._model.backend_parameters = [
        f"--data-parallel-{mode}-lb",
        "--data-parallel-size=2",
    ]
    backend._get_device_info = lambda: ("cann", None, "Ascend910B3")
    backend._model_instance.gpu_indexes = [1, 3, 5, 7]
    backend._model_instance.named_ports["_vllm_external_api"] = PortBand(
        base=40000, count=1 if mode == "hybrid" else 2
    )
    command = ["vllm", "serve"]
    args = ["/models/moe", *provisional]
    ctx = types.SimpleNamespace(entrypoint=command, generated_arguments=args)
    args.extend(backend._build_extended_kv_cache_arguments(ctx))
    args.extend(backend._model.backend_parameters)
    container = plan.containers[0]
    if mode == "external":
        backend._configure_external_workload(plan, command, args)
        tasks = next(
            f.content for f in container.files if f.path.endswith("tasks.json")
        )
        commands = [t["argv"] for t in json.loads(tasks)["tasks"]]
    else:
        backend._configure_hybrid_workload(plan, command, args)
        commands = [container.execution.command + (container.execution.args or [])]

    assert len(commands) == (2 if mode == "external" else 1)
    for argv in commands:
        assert find_parameter(argv, ["pipeline-parallel-size"], tokenized=True) == "1"
        assert find_parameter(argv, ["tensor-parallel-size"], tokenized=True) == "2"
        config = json.loads(argv[argv.index("--kv-transfer-config") + 1])
        assert config["kv_connector"] == "OffloadingConnector"
        assert config["kv_connector_extra_config"]["cpu_bytes_to_use"] == 4 * 1024**3


def test_ascend_offloading_connector_requires_positive_capacity(caplog):
    backend = _vllm_backend_with_kv_cache(
        ExtendedKVCacheConfig(enabled=True, ram_ratio=None),
        device_info=("cann", None, "Ascend910B3"),
        backend_version="0.34.0",
    )
    assert backend._build_extended_kv_cache_arguments(None) == []
    assert "OffloadingConnector requires a positive" in caplog.text


def test_vllm_local_kv_cache_divides_ram_by_whole_card_count_when_gpu_indexes_none():
    """Whole-card InstanceType placements leave gpu_indexes=None so
    _get_selected_gpu_devices() is empty; per-rank sizing must divide by the
    scheduled whole-card count rather than falling back to 1 rank."""
    backend = _vllm_backend_with_kv_cache(
        ExtendedKVCacheConfig(enabled=True, ram_size=4),
        device_info=("cuda", None, None),
        backend_version="0.34.0",
        gpu_count=0,
    )
    backend._worker = types.SimpleNamespace(id=1, ip="10.0.0.7")
    backend._model_instance = types.SimpleNamespace(
        worker_id=1,
        cache_config=None,
        gpu_indexes=None,
        distributed_servers=None,
        computed_resource_claim=types.SimpleNamespace(
            vram={0: 10**9, 1: 10**9, 2: 10**9, 3: 10**9}
        ),
    )

    assert backend._build_extended_kv_cache_arguments(None) == [
        "--kv-transfer-config",
        '{"kv_connector":"SimpleCPUOffloadConnector","kv_role":"kv_both",'
        '"kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":1073741824}}',
    ]


def test_vllm_local_kv_cache_whole_card_subordinate_uses_own_claim():
    """On a subordinate worker with gpu_indexes=None, per-rank sizing uses that
    subordinate worker's own whole-card claim count."""
    backend = _vllm_backend_with_kv_cache(
        ExtendedKVCacheConfig(enabled=True, ram_size=4),
        device_info=("cuda", None, None),
        backend_version="0.34.0",
        gpu_count=0,
    )
    backend._worker = types.SimpleNamespace(id=2, ip="10.0.0.8")
    backend._model_instance = types.SimpleNamespace(
        worker_id=1,
        cache_config=None,
        gpu_indexes=None,
        computed_resource_claim=types.SimpleNamespace(
            vram={0: 10**9, 1: 10**9, 2: 10**9, 3: 10**9}
        ),
        distributed_servers=types.SimpleNamespace(
            subordinate_workers=[
                types.SimpleNamespace(
                    worker_id=2,
                    computed_resource_claim=types.SimpleNamespace(
                        vram={0: 10**9, 1: 10**9}
                    ),
                )
            ]
        ),
    )

    assert backend._build_extended_kv_cache_arguments(None) == [
        "--kv-transfer-config",
        '{"kv_connector":"SimpleCPUOffloadConnector","kv_role":"kv_both",'
        '"kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":2147483648}}',
    ]


def test_vllm_local_kv_cache_subordinate_without_claim_defaults_to_one_rank():
    """On a subordinate worker with gpu_indexes=None and no populated VRAM
    claim, per-rank sizing falls back to 1 rank instead of reading the head
    worker's VRAM claim."""
    backend = _vllm_backend_with_kv_cache(
        ExtendedKVCacheConfig(enabled=True, ram_size=4),
        device_info=("cuda", None, None),
        backend_version="0.34.0",
        gpu_count=0,
    )
    backend._worker = types.SimpleNamespace(id=2, ip="10.0.0.8")
    backend._model_instance = types.SimpleNamespace(
        worker_id=1,
        cache_config=None,
        gpu_indexes=None,
        computed_resource_claim=types.SimpleNamespace(
            vram={0: 10**9, 1: 10**9, 2: 10**9, 3: 10**9}
        ),
        distributed_servers=types.SimpleNamespace(
            subordinate_workers=[
                types.SimpleNamespace(
                    worker_id=2,
                    computed_resource_claim=None,
                )
            ]
        ),
    )

    assert backend._build_extended_kv_cache_arguments(None) == [
        "--kv-transfer-config",
        '{"kv_connector":"SimpleCPUOffloadConnector","kv_role":"kv_both",'
        '"kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":4294967296}}',
    ]


@pytest.mark.parametrize("device_info", [("cuda", None, None), ("rocm", None, None)])
def test_vllm_legacy_local_kv_cache_retains_lmcache_below_0_33(device_info):
    """Existing CUDA/ROCm deployments pinned below vLLM 0.33.0 keep
    LMCacheConnectorV1 and its LMCACHE_* sizing environment variables."""
    backend = _vllm_backend_with_kv_cache(
        ExtendedKVCacheConfig(enabled=True, ram_size=4, chunk_size=256),
        device_info=device_info,
        backend_version="0.32.0",
    )

    env = {}
    backend._set_extended_kv_cache_env(env)
    assert env == {
        "LMCACHE_CHUNK_SIZE": "256",
        "LMCACHE_MAX_LOCAL_CPU_SIZE": "4",
    }

    assert backend._build_extended_kv_cache_arguments(None) == [
        "--kv-transfer-config",
        '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}',
    ]


@pytest.mark.parametrize(
    "device_info, backend_version",
    [
        (("cuda", None, None), "0.34.0"),
        (("rocm", None, None), "0.34.0"),
        (("cann", None, "Ascend910B3"), "0.23.0"),
    ],
)
def test_vllm_local_kv_cache_ram_ratio_sizes_from_vram_claim(
    device_info, backend_version
):
    """The ratio scales this worker's claim, and the per-rank share carries
    it independently of the engine's parallelism."""
    backend = _vllm_backend_with_kv_cache(
        ExtendedKVCacheConfig(enabled=True, ram_ratio=2.0),
        device_info=device_info,
        backend_version=backend_version,
        vram_claim=6 * 1024**3,
        gpu_count=4,
    )

    assert backend._build_extended_kv_cache_arguments(None) == [
        "--kv-transfer-config",
        '{"kv_connector":"SimpleCPUOffloadConnector","kv_role":"kv_both",'
        '"kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":3221225472}}',
    ]


@pytest.mark.parametrize(
    "device_info, backend_version",
    [
        (("cuda", None, None), "0.34.0"),
        (("rocm", None, None), "0.34.0"),
        (("cann", None, "Ascend910B3"), "0.23.0"),
    ],
)
def test_vllm_local_kv_cache_without_a_size_leaves_the_capacity_default(
    device_info, backend_version
):
    """Neither size nor ratio: the connector still runs on its own default."""
    backend = _vllm_backend_with_kv_cache(
        ExtendedKVCacheConfig(enabled=True, ram_ratio=None, ram_size=None),
        device_info=device_info,
        backend_version=backend_version,
    )

    assert backend._build_extended_kv_cache_arguments(None) == [
        "--kv-transfer-config",
        '{"kv_connector":"SimpleCPUOffloadConnector","kv_role":"kv_both",'
        '"kv_connector_extra_config":{}}',
    ]


@pytest.mark.parametrize("worker_id", [1, 2])
def test_vllm_total_vram_claim_is_the_claim_of_the_worker_reading_it(worker_id):
    backend = _vllm_backend_claiming(
        worker_id=worker_id,
        instance_worker_id=1,
        vram={0: 4 * 1024**3, 1: 4 * 1024**3},
        subordinates=[(2, {0: 2 * 1024**3})],
    )

    expected = 8 * 1024**3 if worker_id == 1 else 2 * 1024**3
    assert backend._get_total_vram_claim() == expected


def test_vllm_total_vram_claim_tolerates_a_claim_without_vram():
    """computed_resource_claim.vram is optional; a deployment sized by
    ram_size must not trip over an instance that has none."""
    backend = _vllm_backend_claiming(worker_id=1, instance_worker_id=1, vram=None)

    assert backend._get_total_vram_claim() == 0


@pytest.mark.parametrize(
    "device_info, backend_version, backend_parameters, extra_arguments",
    [
        # 310P carries no KV offload component in the runner image.
        (("cann", None, "Ascend310P3"), "0.23.0", None, None),
        # Ascend requires vLLM Ascend >= 0.21.0.
        (("cann", None, "Ascend910B3"), "0.20.0", None, None),
        (("cann", None, "Ascend910B3"), "V0.20.0-custom", None, None),
        # Pipeline parallelism on SimpleCPUOffloadConnector requires vLLM >= 0.33.0.
        (
            ("cann", None, "Ascend910B3"),
            "0.32.0",
            ["--pipeline-parallel-size", "2"],
            None,
        ),
        (
            ("cann", None, "Ascend910B3"),
            "0.32.0",
            None,
            ["--pipeline-parallel-size", "2"],
        ),
        # Prefix caching disabled conflicts with SimpleCPUOffloadConnector.
        (("cuda", None, None), "0.33.0", ["--no-enable-prefix-caching"], None),
        (("rocm", None, None), "0.34.0", ["--no-enable-prefix-caching"], None),
        # Prefix caching disabled in run_command / versioned startup args.
        (("cuda", None, None), "0.34.0", None, ["--no-enable-prefix-caching"]),
        (
            ("cann", None, "Ascend910B3"),
            "0.23.0",
            ["--enable-prefix-caching=false"],
            None,
        ),
    ],
)
def test_vllm_local_kv_cache_unsupported_target_injects_nothing(
    device_info, backend_version, backend_parameters, extra_arguments
):
    backend = _vllm_backend_with_kv_cache(
        ExtendedKVCacheConfig(enabled=True, ram_size=4),
        device_info=device_info,
        backend_version=backend_version,
    )
    backend._model.backend_parameters = backend_parameters

    env = {}
    backend._set_extended_kv_cache_env(env)
    assert env == {}

    ctx = (
        types.SimpleNamespace(generated_arguments=extra_arguments)
        if extra_arguments
        else None
    )
    assert backend._build_extended_kv_cache_arguments(ctx) == []


@pytest.mark.parametrize(
    "device_info, backend_version",
    [
        (("cuda", None, None), "0.33.0"),
        (("cuda", None, None), "0.34.0"),
        (("rocm", None, None), "0.33.0"),
        (("cann", None, "Ascend910B3"), "0.33.0"),
    ],
)
def test_vllm_local_kv_cache_with_pipeline_parallel_injects_on_0_33_plus(
    device_info, backend_version
):
    backend = _vllm_backend_with_kv_cache(
        ExtendedKVCacheConfig(enabled=True, ram_size=4),
        device_info=device_info,
        backend_version=backend_version,
    )
    backend._model.backend_parameters = ["--pipeline-parallel-size", "2"]

    args = backend._build_extended_kv_cache_arguments(None)
    assert args[0] == "--kv-transfer-config"
    assert json.loads(args[1])["kv_connector"] == "SimpleCPUOffloadConnector"


def test_vllm_local_kv_cache_user_prefix_caching_flag_overrides_run_command():
    """User backend_parameters come after run_command in final argv, so
    --enable-prefix-caching overrides an earlier --no-enable-prefix-caching."""
    backend = _vllm_backend_with_kv_cache(
        ExtendedKVCacheConfig(enabled=True, ram_size=4),
        device_info=("cuda", None, None),
        backend_version="0.34.0",
    )
    backend._model.backend_parameters = ["--enable-prefix-caching"]
    ctx = types.SimpleNamespace(
        entrypoint=["vllm", "serve"],
        generated_arguments=["/models/llm", "--no-enable-prefix-caching"],
    )

    args = backend._build_extended_kv_cache_arguments(ctx)
    assert args[0] == "--kv-transfer-config"
    assert json.loads(args[1])["kv_connector"] == "SimpleCPUOffloadConnector"


@pytest.mark.parametrize(
    "backend_parameters",
    [
        ["--tensor_parallel_size=2"],
        ["--data_parallel_size=2"],
    ],
)
def test_vllm_auto_parallelism_respects_underscore_aliases_on_ray(backend_parameters):
    """Underscore parallelism aliases prevent Ray auto-parallelism from
    injecting a duplicate TP/PP pair that disagrees with evaluator checks."""
    from gpustack.worker.backends.vllm import get_auto_parallelism_arguments

    instance = types.SimpleNamespace(
        gpu_indexes=[0],
        distributed_servers=types.SimpleNamespace(
            subordinate_workers=[types.SimpleNamespace(gpu_indexes=[0])]
        ),
    )
    assert (
        get_auto_parallelism_arguments(
            backend_parameters,
            instance,
            is_distributed=True,
            executor_backend="ray",
        )
        == []
    )


@pytest.mark.parametrize(
    "backend_name,version,connector",
    [
        ("community-vllm", "nightly", "OffloadingConnector"),
        ("community-vllm", None, "OffloadingConnector"),
        ("community-vllm", "0.20.0", "OffloadingConnector"),
        ("community-vllm", "0.23.0-custom", "OffloadingConnector"),
        ("community-vllm", "26.0.0", "OffloadingConnector"),
        ("community-vllm", "0.23.0", "OffloadingConnector"),
        (BackendEnum.VLLM, None, "OffloadingConnector"),
        (BackendEnum.VLLM, "0.23.0", "SimpleCPUOffloadConnector"),
    ],
)
@pytest.mark.parametrize("arch", ["Ascend910B3", "Ascend310P3"])
def test_vllm_ascend_cache_uses_the_configured_image_and_engine_version(
    backend_name, version, connector, caplog, arch
):
    """Independent backend version keys do not identify the engine release."""
    caplog.set_level(logging.INFO)
    server = _vllm_backend_with_kv_cache(
        ExtendedKVCacheConfig(enabled=True, ram_size=4),
        device_info=("cann", None, arch),
        backend_version=version,
    )
    server._model.backend = backend_name
    server._model.image_name = "community/ascend:custom"
    server.inference_backend = (
        InferenceBackend(backend_name=backend_name, backend_family=BackendEnum.VLLM)
        if backend_name != BackendEnum.VLLM
        else None
    )

    assert server._resolve_image() == ("community/ascend:custom", None)
    assert server._resolved_image_dependencies is None
    args = server._build_extended_kv_cache_arguments(None)
    if arch != "Ascend310P3":
        assert args[0] == "--kv-transfer-config"
        assert json.loads(args[1])["kv_connector"] == connector
        if backend_name == "community-vllm":
            assert "engine version is unknown" in caplog.text
    else:
        assert not args
        assert "310P" in caplog.text


def test_vllm_local_kv_cache_on_other_vendor_injects_nothing():
    backend = _vllm_backend_with_kv_cache(
        ExtendedKVCacheConfig(enabled=True, ram_size=4),
        device_info=("musa", None, None),
    )

    assert backend._build_extended_kv_cache_arguments(None) == []


def test_sglang_shared_kv_cache_disables_hicache_arguments():
    backend = SGLangServer.__new__(SGLangServer)
    backend._model = types.SimpleNamespace(extended_kv_cache=_shared_kv_cache_config())

    assert backend._get_hicache_arguments() == []


def test_sglang_local_kv_cache_hicache_arguments_unchanged():
    backend = SGLangServer.__new__(SGLangServer)
    backend._model = types.SimpleNamespace(
        extended_kv_cache=ExtendedKVCacheConfig(
            enabled=True, ram_size=8, chunk_size=64, ram_ratio=None
        )
    )

    assert backend._get_hicache_arguments() == [
        "--enable-hierarchical-cache",
        "--page-size",
        "64",
        "--hicache-size",
        "8",
    ]


def test_sglang_local_kv_cache_has_no_accelerator_gate():
    """SGLang's hierarchical cache is engine-native on every framework it
    ships for — on CANN it picks the Ascend IO backend and memory layout
    itself — so the flags carry no accelerator condition, unlike the vLLM
    connectors."""
    backend = SGLangServer.__new__(SGLangServer)
    backend._model = types.SimpleNamespace(
        extended_kv_cache=ExtendedKVCacheConfig(enabled=True, ram_ratio=3.0)
    )
    backend._get_device_info = lambda: ("cann", None, "Ascend910B3")

    assert backend._get_hicache_arguments() == [
        "--enable-hierarchical-cache",
        "--hicache-ratio",
        "3.0",
    ]


@pytest.mark.parametrize(
    "backend_name,family",
    [(BackendEnum.VLLM, None), ("vendor-vllm", BackendEnum.VLLM), (None, None)],
)
@pytest.mark.parametrize(
    "parameters,category,model_flags",
    [
        ([], CategoryEnum.LLM, []),
        (["--omni"], CategoryEnum.LLM, []),
        (["--omni=0"], CategoryEnum.LLM, []),
        ([], CategoryEnum.IMAGE, ["--omni"]),
        ([], CategoryEnum.TEXT_TO_SPEECH, ["--omni"]),
        ([], CategoryEnum.SPEECH_TO_TEXT, []),
    ],
)
def test_vllm_command_args_inject_omni_and_late_flags_without_implicit_max_model_len(
    backend_name, family, parameters, category, model_flags
):
    backend = VLLMServer.__new__(VLLMServer)
    backend.inference_backend = None
    backend._model_path = "/models/llm"
    backend._worker = types.SimpleNamespace(ip="192.168.50.10")
    backend._model_instance = types.SimpleNamespace(
        model_name="llm",
        distributed_servers=None,
        gpu_indexes=[],
        ports=[4000],
        computed_resource_claim=None,
        mounted_loras=None,
    )
    backend._model = new_model(
        1,
        "llm",
        backend=backend_name,
        backend_parameters=parameters,
        categories=[category],
        huggingface_repo_id="test/model",
    )
    if family is not None:
        backend._backend_family = family
    backend._derive_max_model_len = lambda: 16_384
    backend._get_speculative_arguments = lambda: []
    backend._get_selected_gpu_devices = lambda: [
        types.SimpleNamespace(vendor="NVIDIA", arch_family=None)
    ]

    arguments, injected = backend._build_command_args(port=4000, is_distributed=False)

    late_flags = [
        "--host",
        "192.168.50.10",
        "--port",
        "4000",
        "--served-model-name",
        "llm",
    ]
    assert arguments == ["/models/llm", *model_flags, *parameters, *late_flags]
    assert injected == [*model_flags, *late_flags]


def test_vllm_command_args_join_the_users_speculative_options_to_the_deployments():
    backend = VLLMServer.__new__(VLLMServer)
    backend.inference_backend = None
    backend._model_path = "/models/llm"
    backend._draft_model_path = "/models/draft"
    backend._worker = types.SimpleNamespace(ip="192.168.50.10")
    backend._model_instance = types.SimpleNamespace(
        model_name="llm",
        distributed_servers=None,
        gpu_indexes=[],
        ports=[4000],
        computed_resource_claim=None,
        mounted_loras=None,
    )
    backend._model = types.SimpleNamespace(
        name="llm",
        backend=BackendEnum.VLLM,
        backend_parameters=[
            "--max-num-seqs=64",
            "--speculative-config.draft_sample_method=probabilistic",
        ],
        backend_version=None,
        image_name=None,
        categories=[],
        extended_kv_cache=None,
        speculative_config=SpeculativeConfig(
            enabled=True, algorithm="dflash", draft_model="org/Draft"
        ),
    )
    backend._derive_max_model_len = lambda: None
    backend._get_selected_gpu_devices = lambda: [
        types.SimpleNamespace(vendor="NVIDIA", arch_family=None)
    ]

    arguments, injected = backend._build_command_args(port=4000, is_distributed=False)

    flags = [a for a in arguments if a.startswith("--speculative-config")]
    assert flags == ["--speculative-config"]
    index = arguments.index("--speculative-config")
    assert json.loads(arguments[index + 1]) == {
        "method": "dflash",
        "model": "/models/draft",
        "draft_sample_method": "probabilistic",
    }
    # The user's other parameters are still told apart from GPUStack's.
    assert "--max-num-seqs=64" not in injected
    assert "--speculative-config" in injected


def test_vllm_command_args_exclude_user_backend_parameters_from_injected():
    backend = VLLMServer.__new__(VLLMServer)
    backend.inference_backend = None
    backend._model_path = "/models/llm"
    backend._worker = types.SimpleNamespace(ip="192.168.50.10")
    backend._model_instance = types.SimpleNamespace(
        model_name="llm",
        distributed_servers=None,
        gpu_indexes=[],
        ports=[4000],
        computed_resource_claim=None,
        mounted_loras=None,
    )
    backend._model = types.SimpleNamespace(
        name="llm",
        backend=BackendEnum.VLLM,
        backend_parameters=["--host", "0.0.0.0", "--temperature", "0.2"],
        backend_version=None,
        image_name=None,
        categories=[],
        extended_kv_cache=None,
        speculative_config=None,
    )
    backend._derive_max_model_len = lambda: None
    backend._get_speculative_arguments = lambda: []
    backend._get_selected_gpu_devices = lambda: [
        types.SimpleNamespace(vendor="NVIDIA", arch_family=None)
    ]

    arguments, injected = backend._build_command_args(port=4000, is_distributed=False)

    assert "--temperature" in arguments
    assert "--temperature" not in injected
    assert "--host" not in injected
    assert injected == ["--port", "4000", "--served-model-name", "llm"]


@pytest.mark.parametrize(
    "run_command, served_model_args",
    [
        (None, []),
        ("--model-path {{model_path}}", []),
        (
            "--model-path {{model_path}} --served-model-name custom-name",
            ["--served-model-name", "custom-name"],
        ),
        (
            "--model-path {{model_path}} --served-model-name=custom-name",
            ["--served-model-name=custom-name"],
        ),
    ],
)
def test_sglang_command_args_include_model_and_late_system_flags_as_injected(
    run_command, served_model_args
):
    backend = SGLangServer.__new__(SGLangServer)
    backend.inference_backend = InferenceBackend(
        backend_name=BackendEnum.SGLANG,
        default_version="0.5.21",
        version_configs={},
    )
    backend._model_path = "/models/llm"
    backend._worker = types.SimpleNamespace(ip="192.168.50.10")
    backend._model_instance = new_model_instance(1, "llm-instance", 1, gpu_indexes=[])
    backend._model_instance.model_name = "llm-deployment"
    backend._model_instance.port = 4000
    backend._model_instance.ports = [4000]
    backend._model = new_model(
        1,
        "llm-deployment",
        huggingface_repo_id="org/llm",
        backend=BackendEnum.SGLANG,
        run_command=run_command,
        env={"GPUSTACK_DISABLE_METRICS": "1"},
    )
    backend._derive_max_model_len = lambda: None
    backend._get_model_architecture = lambda: []
    backend._get_speculative_arguments = lambda: []
    backend._get_hicache_arguments = lambda: []
    backend._get_selected_gpu_devices = lambda: [
        types.SimpleNamespace(index=0, vendor="NVIDIA", arch_family=None)
    ]

    arguments, injected = backend._build_command_args(
        port=4000,
        is_distributed=False,
        is_distributed_leader=False,
    )

    expected = [
        "--model-path",
        "/models/llm",
        *served_model_args,
        "--host",
        "192.168.50.10",
        "--port",
        "4000",
    ]
    if not served_model_args:
        expected.extend(["--served-model-name", "llm-deployment"])

    assert arguments == expected
    assert injected == expected


def test_sglang_command_args_do_not_implicitly_inject_context_length():
    backend = SGLangServer.__new__(SGLangServer)
    backend.inference_backend = InferenceBackend(
        backend_name=BackendEnum.SGLANG,
        default_version="0.5.21",
        version_configs={},
    )
    backend._model_path = "/models/llm"
    backend._worker = types.SimpleNamespace(ip="192.168.50.10")
    backend._model_instance = new_model_instance(1, "llm-instance", 1, gpu_indexes=[])
    backend._model_instance.model_name = "llm-deployment"
    backend._model_instance.port = 4000
    backend._model_instance.ports = [4000]
    backend._model = new_model(
        1,
        "llm-deployment",
        huggingface_repo_id="org/llm",
        backend=BackendEnum.SGLANG,
        categories=[CategoryEnum.LLM],
        env={"GPUSTACK_DISABLE_METRICS": "1"},
    )
    backend._derive_max_model_len = lambda: 131_072
    backend._get_model_architecture = lambda: []
    backend._get_speculative_arguments = lambda: []
    backend._get_hicache_arguments = lambda: []
    backend._get_selected_gpu_devices = lambda: [
        types.SimpleNamespace(index=0, vendor="NVIDIA", arch_family=None)
    ]

    arguments, injected = backend._build_command_args(
        port=4000,
        is_distributed=False,
        is_distributed_leader=False,
    )

    assert "--context-length" not in arguments
    assert "--context-length" not in injected


@pytest.mark.parametrize("alias", ["tp", "dp"])
def test_sglang_short_alias_prevents_conflicting_auto_parallelism_arguments(alias):
    model_instance = types.SimpleNamespace(gpu_indexes=[0, 1])

    assert (
        get_sglang_auto_parallelism_arguments(
            [f"--{alias}", "2"], model_instance, is_distributed=False
        )
        == []
    )


@pytest.mark.parametrize(
    "launch_args,backend_parameters,expected",
    [
        (["sglang", "serve", "--num-gpus=2", "--ulysses-degree=2"], [], []),
        (["--num-gpus=2"], [], []),
        (["--ulysses-degree=2"], [], []),
        (["--ring-degree=2"], [], []),
        (["--tp-size=2"], [], []),
        (["--enable-cfg-parallel"], [], []),
        ([], ["--num-gpus=2", "--ulysses-degree=2"], []),
        ([], ["--tp-size=2"], []),
        ([], [], ["--num-gpus", "2"]),
        (
            ["sglang", "serve", "--model-path", "/models/flux"],
            [],
            ["--num-gpus", "2"],
        ),
    ],
)
def test_sglang_diffusion_auto_parallelism_respects_declared_layout(
    launch_args, backend_parameters, expected
):
    model_instance = types.SimpleNamespace(gpu_indexes=[0, 1])
    assert (
        get_sglang_auto_parallelism_arguments(
            backend_parameters,
            model_instance,
            is_distributed=False,
            launch_args=launch_args,
            is_diffusion=True,
        )
        == expected
    )


@pytest.mark.parametrize(
    "entrypoint,run_command,backend_parameters,expect_num_gpus",
    [
        (["sglang", "serve", "--num-gpus=2", "--ulysses-degree=2"], None, [], False),
        (
            ["sglang", "serve"],
            "--model-path {{model_path}} --num-gpus=2 --ulysses-degree=2",
            [],
            True,
        ),
        (["sglang", "serve"], None, ["--num-gpus=2", "--ulysses-degree=2"], True),
        # Nothing declared: the device count is injected and the parallel width
        # is left alone, so the engine starts (#7803).
        (["sglang", "serve"], None, [], True),
    ],
)
def test_sglang_build_command_args_for_diffusion_respects_declared_layout(
    entrypoint, run_command, backend_parameters, expect_num_gpus
):
    backend = SGLangServer.__new__(SGLangServer)
    backend.inference_backend = types.SimpleNamespace(
        replace_command_param=lambda **kw: kw["command"].replace(
            "{{model_path}}", kw["model_path"]
        )
    )
    backend._uses_backend_family = lambda: False
    backend._family_backend_env = lambda: {}
    backend._get_selected_gpu_devices = lambda: [
        types.SimpleNamespace(index=0),
        types.SimpleNamespace(index=1),
    ]
    backend._model_path = "/models/flux"
    backend._worker = types.SimpleNamespace(ip="192.168.50.10")
    backend._model_instance = types.SimpleNamespace(
        gpu_indexes=[0, 1], model_name="flux", role=None, port=40000
    )
    backend._model = types.SimpleNamespace(
        backend_parameters=backend_parameters,
        backend_version=None,
        run_command=run_command,
        env={},
    )
    backend._get_attention_backend_for_diffusion = lambda: []
    backend._get_injected_backend_parameters = lambda *_: []

    arguments, _ = backend._build_command_args_for_diffusion(
        port=40000, entrypoint=entrypoint
    )
    if run_command is not None:
        assert "--num-gpus=2" in arguments
        assert "--ulysses-degree=2" in arguments
    assert any(argument.startswith("--num-gpus") for argument in arguments) is (
        expect_num_gpus
    )
    assert not any(argument.startswith("--tp-size") for argument in arguments)


def test_vox_box_command_args_return_injected_parameters():
    backend = VoxBoxServer.__new__(VoxBoxServer)
    backend.inference_backend = None
    backend._model_path = "/models/audio"
    backend._config = types.SimpleNamespace(data_dir="/var/lib/gpustack")
    backend._worker = types.SimpleNamespace(ip="192.168.50.10")
    backend._model_instance = types.SimpleNamespace(gpu_indexes=[1])
    backend._model = types.SimpleNamespace(backend_parameters=[], backend_version=None)

    _, injected = backend._build_command_args(port=4000)

    assert injected == [
        "--model",
        "/models/audio",
        "--data-dir",
        "/var/lib/gpustack",
        "--host",
        "192.168.50.10",
        "--port",
        "4000",
        "--device",
        "cuda:1",
    ]


@pytest.mark.parametrize("parameters", [["--temperature", "0.2"], ["--omni"]])
def test_custom_command_args_return_injected_parameters_after_entrypoint(parameters):
    backend = CustomServer.__new__(CustomServer)
    backend._model_path = "/models/custom"
    backend._worker = types.SimpleNamespace(ip="192.168.50.10")
    backend._model_instance = types.SimpleNamespace(
        ports=[4000], gpu_indexes=None, gpu_type=None, distributed_servers=None
    )
    backend._model = types.SimpleNamespace(
        backend="vendor-custom",
        backend_parameters=parameters,
        backend_version=None,
        env={},
        name="custom-model",
        run_command="python -m custom.launch --model-path {{model_path}} --port {{port}}",
    )
    backend.inference_backend = types.SimpleNamespace(
        replace_command_param=lambda **_: (
            "python -m custom.launch --model-path /models/custom --port 4000"
        )
    )

    arguments, injected = backend._build_command_args()

    assert arguments[-len(parameters) :] == parameters
    assert injected == ["--model-path", "/models/custom", "--port", "4000"]


def test_custom_command_args_include_short_flags_as_injected():
    backend = CustomServer.__new__(CustomServer)
    backend._model_path = "/models/custom"
    backend._worker = types.SimpleNamespace(ip="192.168.50.10")
    backend._model_instance = types.SimpleNamespace(
        ports=[4000], gpu_indexes=None, gpu_type=None, distributed_servers=None
    )
    backend._model = types.SimpleNamespace(
        backend_parameters=["-u", "1"],
        backend_version=None,
        env={},
        name="custom-model",
        run_command="custom-server -s 0.0.0.0 -t 4",
    )
    backend.inference_backend = types.SimpleNamespace(
        replace_command_param=lambda **_: "custom-server -s 0.0.0.0 -t 4"
    )

    _, injected = backend._build_command_args()

    assert injected == ["-s", "0.0.0.0", "-t", "4"]


def test_injected_parameters_start_at_zero_with_explicit_container_entrypoint():
    backend = CustomServer.__new__(CustomServer)
    backend._model_path = "/models/custom"
    backend._worker = types.SimpleNamespace(ip="192.168.50.10")
    backend._model_instance = types.SimpleNamespace(
        ports=[4000], gpu_indexes=None, gpu_type=None, distributed_servers=None
    )
    backend._model = types.SimpleNamespace(
        backend_parameters=["-u", "1"],
        backend_version=None,
        env={},
        name="custom-model",
        run_command="-m /models/custom -t 4",
    )
    backend.inference_backend = types.SimpleNamespace(
        replace_command_param=lambda **_: "-m /models/custom -t 4"
    )

    _, injected = backend._build_command_args(entrypoint=["llama-server"])

    assert injected == ["-m", "/models/custom", "-t", "4"]


@pytest.mark.parametrize(
    "default_entrypoint, version_entrypoint, default_run_command, expected_entrypoint, expected_injected",
    [
        (
            "llama-server",
            None,
            "-m {{model_path}} -p {{port}}",
            ["llama-server"],
            ["-m", "/models/custom", "-p", "4000"],
        ),
        (
            "unused-entrypoint",
            "python -m custom.launch",
            "--model-path {{model_path}} --port {{port}}",
            ["python", "-m", "custom.launch"],
            ["--model-path", "/models/custom", "--port", "4000"],
        ),
    ],
)
def test_custom_backend_configured_entrypoint_injected_parameters(
    default_entrypoint,
    version_entrypoint,
    default_run_command,
    expected_entrypoint,
    expected_injected,
):
    backend = CustomServer.__new__(CustomServer)
    backend._model_path = "/models/custom"
    backend._worker = types.SimpleNamespace(ip="192.168.50.10")
    backend._model_instance = types.SimpleNamespace(
        ports=[4000], gpu_indexes=None, gpu_type=None, distributed_servers=None
    )
    backend._model = types.SimpleNamespace(
        backend_parameters=["--user-param", "1"],
        backend_version="cpu",
        env={},
        name="custom-model",
        run_command=None,
    )
    backend.inference_backend = InferenceBackend(
        backend_name="custom-entrypoint-backend",
        default_version="cpu",
        default_entrypoint=default_entrypoint,
        default_run_command=default_run_command,
        version_configs=VersionConfigDict(
            root={
                "cpu": VersionConfig(
                    image_name="custom/backend:cpu",
                    entrypoint=version_entrypoint,
                    custom_framework="cpu",
                )
            }
        ),
    )

    entrypoint = backend.inference_backend.get_container_entrypoint("cpu")
    arguments, injected = backend._build_command_args(entrypoint=entrypoint)

    assert entrypoint == expected_entrypoint
    assert arguments[-2:] == ["--user-param", "1"]
    assert injected == expected_injected


def _gpu_placeholder_backend() -> InferenceBackend:
    return InferenceBackend(
        backend_name="gpu-placeholder-backend",
        default_version="v1",
        default_run_command="serve {{model_path}} --gpus {{gpu_count}} --gpu-ids {{gpu_ids}} --port {{port}}",
        version_configs=VersionConfigDict(
            root={
                "v1": VersionConfig(
                    image_name="custom/backend:v1",
                    custom_framework="cuda",
                )
            }
        ),
    )


@pytest.mark.parametrize(
    "gpu_count, gpu_ids, expected_gpus, expected_gpu_ids",
    [
        (None, None, "", ""),
        (0, [], "0", ""),
        (1, [2], "1", "2"),
        (3, [0, 1, 2], "3", "0,1,2"),
    ],
)
def test_replace_command_param_substitutes_gpu_placeholders(
    gpu_count, gpu_ids, expected_gpus, expected_gpu_ids
):
    backend = _gpu_placeholder_backend()

    command = backend.replace_command_param(
        version="v1",
        model_path="/models/custom",
        port=4000,
        gpu_count=gpu_count,
        gpu_ids=gpu_ids,
    )

    assert command == (
        f"serve /models/custom --gpus {expected_gpus} "
        f"--gpu-ids {expected_gpu_ids} --port 4000"
    )


def test_replace_command_param_substitutes_all_placeholders_together():
    backend = InferenceBackend(
        backend_name="all-placeholder-backend",
        default_version="v1",
        default_run_command=(
            "serve {{model_path}} --port {{port}} --served-model-name {{model_name}} "
            "--host {{worker_ip}} --gpus {{gpu_count}} --gpu-ids {{gpu_ids}}"
        ),
        version_configs=VersionConfigDict(
            root={
                "v1": VersionConfig(
                    image_name="custom/backend:v1",
                    custom_framework="cuda",
                )
            }
        ),
    )

    command = backend.replace_command_param(
        version="v1",
        model_path="/models/custom",
        port=4000,
        worker_ip="192.168.50.10",
        model_name="custom-model",
        gpu_count=2,
        gpu_ids=[0, 1],
    )

    assert command == (
        "serve /models/custom --port 4000 --served-model-name custom-model "
        "--host 192.168.50.10 --gpus 2 --gpu-ids 0,1"
    )


def test_run_command_env_resolves_only_deployment_placeholders():
    backend = InferenceBackend(backend_name="example")
    env = {
        "TARGET": "{{model_path}}:{{port}}:{{gpu_ids}}",
        "port": "9999",
        "OTHER": "{{SECRET}}",
        "SECRET": "private",
        "CYCLE": "{{CYCLE}}",
        "EMPTY": "",
    }
    command = backend.replace_command_param(
        version=None,
        model_path="/models/{{port}}",
        port=4000,
        gpu_ids=[0, 2],
        command="{{TARGET}} {{port}} {{OTHER}} {{CYCLE}} {{UNKNOWN}} [{{EMPTY}}]",
        env=env,
    )
    assert command == (
        "/models/{{port}}:4000:0,2 4000 {{SECRET}} {{CYCLE}} {{UNKNOWN}} []"
    )
    assert env["TARGET"] == "{{model_path}}:{{port}}:{{gpu_ids}}"


@pytest.mark.parametrize("version_template", [False, True])
def test_sglang_run_command_uses_local_gpu_count_from_env(version_template):
    backend = _sglang_command_contract_backend(
        "--tp-size {{TP_SIZE}}", version_template=version_template
    )
    backend._model.disaggregation = None
    backend._model.backend_parameters = []
    backend._model.env = {"TP_SIZE": "{{gpu_count}}", "gpu_count": "9"}
    mi = backend._model_instance
    mi.role, mi.distributed_servers, mi.gpu_indexes = None, None, [0, 1]
    mi.named_ports, mi.ports = None, [40000]
    backend._get_selected_gpu_devices = lambda: [
        types.SimpleNamespace(index=i, vendor="NVIDIA") for i in mi.gpu_indexes
    ]

    argv, _ = backend._build_command_args(40000, False, True)

    assert argv[argv.index("--tp-size") + 1] == "2"
    assert backend._model.env["TP_SIZE"] == "{{gpu_count}}"


@pytest.mark.parametrize(
    "command, command_args, command_script, expected_command, expected_args",
    [
        # No script + non-empty command (vLLM/SGLang main path): merge into
        # command so the image ENTRYPOINT is fully overridden.
        (
            ["vllm", "serve"],
            ["/models/llm", "--port", "8000"],
            None,
            ["vllm", "serve", "/models/llm", "--port", "8000"],
            None,
        ),
        # No script + command is None (vox_box/ascend with no entrypoint):
        # keep args as-is, must not raise TypeError on None + list.
        (
            None,
            ["vox-box", "start", "--model", "/models/audio"],
            None,
            None,
            ["vox-box", "start", "--model", "/models/audio"],
        ),
        # No script + empty command: same as None.
        ([], ["mindieservice_daemon"], None, None, ["mindieservice_daemon"]),
        # Script + non-empty command: script becomes entrypoint, command is
        # prepended to its args.
        (
            ["vllm", "serve"],
            ["/models/llm"],
            "setup.sh",
            None,
            ["vllm", "serve", "/models/llm"],
        ),
        # Script + command is None: just pass the args through under the script.
        (None, ["vox-box", "start"], "setup.sh", None, ["vox-box", "start"]),
    ],
)
def test_override_entrypoint(
    command, command_args, command_script, expected_command, expected_args
):
    result_command, result_args = InferenceServer._override_entrypoint(
        command, command_args, command_script
    )

    assert result_command == expected_command
    assert result_args == expected_args


@pytest.mark.parametrize(
    "arguments, entrypoint, expected_start_index",
    [
        # Empty arguments.
        ([], None, 0),
        # vLLM/SGLang style: executable carried in command (not args here),
        # first option marks the start.
        (["vllm", "serve", "/models/llm", "--port", "8000"], None, 3),
        # python -m module ...: skip the launcher and module, start at 3.
        (["python", "-m", "vllm", "--host", "x"], None, 3),
        # With an explicit container entrypoint, the python -m heuristic is
        # skipped; the first dash-prefixed token wins ("-m" at index 1).
        (["python", "-m", "vllm", "--host", "x"], ["llama-server"], 1),
        # Entrypoint set, model path then first option.
        (["/models/llm", "--port", "8000"], ["vllm", "serve"], 1),
        # First token already an option.
        (["--port", "8000"], None, 0),
    ],
)
def test_get_backend_parameter_start_index(arguments, entrypoint, expected_start_index):
    assert (
        InferenceServer._get_backend_parameter_start_index(arguments, entrypoint)
        == expected_start_index
    )


def _write_adapter_config(path, data) -> str:
    path.mkdir(parents=True, exist_ok=True)
    (path / "adapter_config.json").write_text(json.dumps(data), encoding="utf-8")
    return str(path)


def _lora(lora_name, path):
    return types.SimpleNamespace(lora_name=lora_name, path=path)


def _arg_value(arguments, key):
    """Return the value following ``key`` in a flat argument list."""
    for i, token in enumerate(arguments):
        if token == key:
            return arguments[i + 1]
        if token.startswith(f"{key}="):
            return token.split("=", 1)[1]
    return None


def test_read_lora_max_rank_basic(tmp_path):
    adapter = _write_adapter_config(tmp_path / "a", {"r": 64})
    assert read_lora_max_rank([adapter]) == 64


def test_read_lora_max_rank_prefers_rank_pattern(tmp_path):
    adapter = _write_adapter_config(
        tmp_path / "a", {"r": 16, "rank_pattern": {"layers.0.attn": 128}}
    )
    assert read_lora_max_rank([adapter]) == 128


def test_read_lora_max_rank_across_multiple_adapters(tmp_path):
    a = _write_adapter_config(tmp_path / "a", {"r": 16})
    b = _write_adapter_config(tmp_path / "b", {"r": 64})
    assert read_lora_max_rank([a, b]) == 64


def test_read_lora_max_rank_missing_or_broken_returns_none(tmp_path):
    missing = str(tmp_path / "missing")
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "adapter_config.json").write_text("{not json", encoding="utf-8")
    no_rank = _write_adapter_config(tmp_path / "no_rank", {"base_model_name": "x"})
    assert read_lora_max_rank([missing, str(broken), no_rank]) is None
    assert read_lora_max_rank([None, ""]) is None


@pytest.mark.parametrize(
    "parameters,expected",
    [
        (["--lora-modules=custom=/custom"], ["--lora-modules=custom=/custom"]),
        (
            ["--lora_modules first=/first second=/second"],
            ["--lora_modules", "first=/first", "second=/second"],
        ),
        (
            ["--lora-modules", '{"name": "custom", "path": "/a --disable-lora"}'],
            ["--lora-modules", '{"name": "custom", "path": "/a --disable-lora"}'],
        ),
        (
            ["--lora-modules a=/a --max-lora-rank=64 --max-loras 2"],
            ["--lora-modules", "a=/a", "--max-lora-rank=64", "--max-loras", "2"],
        ),
        (
            ["--lora-modules a=/a --enable-lora-bias"],
            ["--lora-modules", "a=/a", "--enable-lora-bias"],
        ),
    ],
)
def test_vllm_lora_modules_override(tmp_path, monkeypatch, parameters, expected):
    monkeypatch.setattr(
        "gpustack.worker.backends.vllm.read_lora_max_rank",
        lambda paths: pytest.fail("An override must not read managed adapter ranks"),
    )
    launch, _ = _capture_observable_engine_launch(
        tmp_path,
        "vllm",
        mounted_loras=[_lora("llm:managed", "/managed")],
        parameters=parameters,
    )
    arguments = launch["command_args"]
    assert arguments.count("--enable-lora") == 1
    start = arguments.index(expected[0])
    assert arguments[start : start + len(expected)] == expected
    other_args = arguments[:start] + arguments[start + len(expected) :]
    assert [arg for arg in other_args if "lora" in arg] == ["--enable-lora"]
    assert not any("/managed" in arg for arg in arguments)


@pytest.mark.parametrize("in_command", [False, True])
@pytest.mark.parametrize(
    "flag",
    [
        "--enable-lora",
        "--disable-lora",
        "--no-enable-lora",
        "--enable_lora=false",
        "--disable_lora",
        "--no_enable_lora",
    ],
)
def test_vllm_lora_override_respects_explicit_flag(tmp_path, in_command, flag):
    modules = "--lora-modules=custom=/custom"
    launch, _ = _capture_observable_engine_launch(
        tmp_path,
        "vllm",
        mounted_loras=[_lora("llm:managed", "/managed")],
        run_command=f"/models/llm {flag}" if in_command else None,
        parameters=[modules] if in_command else [flag, modules],
    )
    assert [arg for arg in launch["command_args"] if "lora" in arg] == [flag, modules]


@pytest.mark.parametrize(
    "entrypoint,expected_flags",
    [
        ("vllm serve --no-enable-lora", ["--no-enable-lora"]),
        ("vllm serve --no_enable_lora", ["--no_enable_lora"]),
        ("vllm serve --enable-lora", ["--enable-lora"]),
        ("vllm serve --enable-lora-bias", ["--enable-lora-bias", "--enable-lora"]),
        ("vllm serve", ["--enable-lora"]),
    ],
)
def test_vllm_lora_override_version_entrypoint(tmp_path, entrypoint, expected_flags):
    modules = ["--lora-modules", '{"name": "custom", "path": "/custom"}']
    launch, _ = _capture_observable_engine_launch(
        tmp_path,
        "vllm",
        mounted_loras=[_lora("llm:managed", "/managed")],
        parameters=modules,
        version_override="0.32.0",
        version_configs={
            "0.32.0": VersionConfig(entrypoint=entrypoint),
            "0.31.0": VersionConfig(entrypoint="vllm serve --disable-lora"),
        },
    )
    argv, args = InferenceServer._override_entrypoint(
        launch["command"], launch["command_args"], launch["command_script"]
    )
    assert args is None
    assert argv[: len(launch["command"])] == shlex.split(entrypoint)
    assert [arg for arg in argv if "lora" in arg] == [*expected_flags, modules[0]]
    assert _arg_value(argv, modules[0]) == modules[1]
    assert not any("/managed" in arg for arg in argv)


@pytest.mark.parametrize(
    "mode,headless",
    [
        ("external", False),
        ("hybrid", False),
        ("hybrid", True),
        ("multi_port_external", False),
    ],
)
@pytest.mark.parametrize(
    "flag,run_command,extra,expected",
    [
        ("--enable-lora", "vllm serve /models/llm", [], "--enable-lora"),
        ("--no_enable_lora", "vllm serve /models/llm", [], "--enable-lora"),
        ("--no_enable_lora", "/models/llm", [], "--no-enable-lora"),
        ("--enable-lora", "/models/llm", [], "--enable-lora"),
        (
            "--enable-lora",
            "vllm serve /models/llm --no-enable-lora",
            [],
            "--no-enable-lora",
        ),
        (
            "--enable-lora",
            "vllm serve /models/llm",
            ["--disable-lora", "--max-loras=2", "--max-lora-rank=64"],
            "--disable-lora",
        ),
    ],
)
def test_managed_vllm_lora_override_entrypoint(
    monkeypatch, mode, headless, flag, run_command, extra, expected
):
    monkeypatch.setattr(
        "gpustack.worker.backends.vllm.read_lora_max_rank",
        lambda paths: pytest.fail("An override must not read managed adapter ranks"),
    )
    backend, plan = _external_backend()
    mi = backend._model_instance
    mi.gpu_indexes = [1, 3, 5, 7]
    mi.mounted_loras = [_lora("llm:managed", "/managed")]
    mi.named_ports["_vllm_external_api"] = PortBand(
        base=40000, count=1 if mode == "hybrid" else 2
    )
    mi.named_ports["_vllm_multi_port_external_supervisor"] = PortBand(base=40030)
    if headless:
        mi.worker_ip = backend._worker.ip
        backend._worker = types.SimpleNamespace(id=8, ip="10.0.0.8")
        mi.distributed_servers.subordinate_workers = [
            ModelInstanceSubordinateWorker(
                worker_id=8, worker_ip="10.0.0.8", gpu_indexes=mi.gpu_indexes
            )
        ]
        mi.named_ports["_vllm_external_store"] = PortBand(base=40100)
    modules = [
        "--lora-modules",
        '{"name": "custom", "path": "/custom"}',
        '{"name": "second", "path": "/second"}',
    ]
    backend._model_path = "/models/llm"
    backend._model = new_model(
        1,
        "llm",
        huggingface_repo_id="org/llm",
        backend=BackendEnum.VLLM,
        backend_version="0.32.0",
        run_command=run_command,
        backend_parameters=[
            f'--data-parallel-{mode.replace("_", "-")}-lb',
            *(["--dp=1", "--tp=8"] if headless else ["--dp=2", "--tp=2"]),
            *modules,
            *extra,
        ],
    )
    backend.inference_backend = InferenceBackend(
        backend_name=BackendEnum.VLLM,
        version_configs=VersionConfigDict(
            root={"0.32.0": VersionConfig(entrypoint=f"vllm serve {flag}")}
        ),
    )
    command = backend._get_configured_entrypoint()
    assert command == ["vllm", "serve", flag]
    arguments, _ = backend._build_command_args(40000, False, entrypoint=command)
    configure = getattr(backend, f"_configure_{mode}_workload")
    configure(plan, command, arguments)
    container = plan.containers[0]
    if mode == "external" or headless:
        tasks = next(
            f.content for f in container.files if f.path.endswith("tasks.json")
        )
        commands = [task["argv"] for task in json.loads(tasks)["tasks"]]
    else:
        commands = [container.execution.command + (container.execution.args or [])]
    assert len(commands) == (2 if mode == "external" else 1)
    counts = [argv.count("--enable-lora") for argv in commands]
    assert counts == [int(expected == "--enable-lora")] * len(commands)
    for argv in commands:
        assert argv.count("serve") == 1
        start = argv.index("--lora-modules")
        assert argv[start : start + len(modules)] == modules
        assert not any("/managed" in arg for arg in argv)
        limits = [arg for arg in extra if arg.startswith("--max-lora")]
        options = [arg for arg in argv if arg.startswith("--") and "lora" in arg]
        assert sorted(options) == sorted([expected, "--lora-modules", *limits])


def test_vllm_lora_modules_without_mounts(tmp_path):
    modules = "--lora-modules=custom=/custom"
    launch, _ = _capture_observable_engine_launch(
        tmp_path, "vllm", parameters=[modules]
    )
    assert [arg for arg in launch["command_args"] if "lora" in arg] == [modules]


@pytest.mark.parametrize(
    "run_command", [None, "/models/llm --lora-modules custom=/custom"]
)
def test_vllm_mounted_lora_defaults(tmp_path, run_command):
    adapter = _write_adapter_config(tmp_path / "managed", {"r": 64})
    launch, _ = _capture_observable_engine_launch(
        tmp_path,
        "vllm",
        mounted_loras=[_lora("llm:managed", adapter)],
        run_command=run_command,
    )
    arguments = launch["command_args"]
    assert arguments.count("--enable-lora") == 1
    assert arguments.count("--lora-modules") == 1
    assert _arg_value(arguments, "--max-loras") == "1"
    assert _arg_value(arguments, "--max-lora-rank") == "64"
    module = _arg_value(arguments, "--lora-modules")
    if run_command:
        assert module == "custom=/custom"
    else:
        assert json.loads(module)["path"] == adapter


def test_vllm_injects_max_lora_rank(tmp_path):
    adapter = _write_adapter_config(tmp_path / "a", {"r": 64})
    arguments = []
    extend_vllm_mounted_lora_arguments(
        arguments,
        [_lora("base:a", adapter)],
        "base",
        backend_parameters=None,
    )
    assert _arg_value(arguments, "--max-lora-rank") == "64"


def test_vllm_rounds_up_to_allowed_choice(tmp_path):
    adapter = _write_adapter_config(tmp_path / "a", {"r": 24})
    arguments = []
    extend_vllm_mounted_lora_arguments(
        arguments,
        [_lora("base:a", adapter)],
        "base",
        backend_parameters=None,
    )
    assert _arg_value(arguments, "--max-lora-rank") == "32"


def test_vllm_respects_user_max_lora_rank(tmp_path):
    adapter = _write_adapter_config(tmp_path / "a", {"r": 64})
    arguments = []
    extend_vllm_mounted_lora_arguments(
        arguments,
        [_lora("base:a", adapter)],
        "base",
        backend_parameters=["--max-lora-rank", "128"],
    )
    # User value lives in backend_parameters and is appended later; we must not
    # inject our own into arguments.
    assert "--max-lora-rank" not in arguments


def test_vllm_skips_when_rank_unreadable(tmp_path):
    adapter = _write_adapter_config(tmp_path / "a", {"base_model_name": "base"})
    arguments = []
    extend_vllm_mounted_lora_arguments(
        arguments,
        [_lora("base:a", adapter)],
        "base",
        backend_parameters=None,
    )
    assert "--max-lora-rank" not in arguments


def test_sglang_injects_raw_max_lora_rank(tmp_path):
    # SGLang has no fixed choice set: the raw max rank is used as-is.
    adapter = _write_adapter_config(tmp_path / "a", {"r": 24})
    arguments = []
    extend_sglang_mounted_lora_arguments(
        arguments,
        [_lora("base:a", adapter)],
        backend_parameters=None,
    )
    assert _arg_value(arguments, "--max-lora-rank") == "24"


@pytest.mark.parametrize(
    'value', ["/models/worker's tokenizer", '/models/tokenizer --lora-paths=decoy']
)
def test_sglang_lora_probe_preserves_existing_argv(tmp_path, value):
    adapter = _write_adapter_config(tmp_path / 'a', {'r': 24})
    arguments = [f'--tokenizer-path={value}']
    extend_sglang_mounted_lora_arguments(
        arguments, [_lora('base:a', adapter)], backend_parameters=None
    )
    assert arguments[0] == f'--tokenizer-path={value}'
    assert _arg_value(arguments, '--lora-paths') == f'a={adapter}'


def test_sglang_respects_user_max_lora_rank(tmp_path):
    adapter = _write_adapter_config(tmp_path / "a", {"r": 64})
    arguments = []
    extend_sglang_mounted_lora_arguments(
        arguments,
        [_lora("base:a", adapter)],
        backend_parameters=["--max-lora-rank", "128"],
    )
    assert "--max-lora-rank" not in arguments


def test_round_up_vllm_lora_rank():
    assert _round_up_vllm_lora_rank(8) == 8
    assert _round_up_vllm_lora_rank(24) == 32
    assert _round_up_vllm_lora_rank(64) == 64
    assert _round_up_vllm_lora_rank(200) == 256
    assert _round_up_vllm_lora_rank(1024) == 1024  # beyond known set: pass through


def _make_versioned_runner(backend_version, docker_image):
    """Build a minimal BackendVersionedRunner-shaped stub for _resolve_image."""
    platform_entry = types.SimpleNamespace(docker_image=docker_image)
    service_version = types.SimpleNamespace(
        version="0.10.2", platforms=[platform_entry]
    )
    service = types.SimpleNamespace(versions=[service_version])
    variant = types.SimpleNamespace(services=[service])
    return types.SimpleNamespace(version=backend_version, variants=[variant])


@pytest.mark.parametrize(
    "backend,filename,expected_service",
    [(None, None, "vllm"), ("", None, "vllm"), (None, "model.gguf", "custom")],
)
def test_resolve_image_uses_inferred_backend(
    backend, filename, expected_service, monkeypatch
):
    import gpustack.worker.backends.base as base_module

    image = "gpustack/runner:cuda13.0-vllm0.10.2"
    runner = types.SimpleNamespace(versions=[_make_versioned_runner("13.0", image)])
    services = []

    def catalog(_overrides, *, service, **kwargs):
        services.append(service)
        return [runner] if service == "vllm" else []

    monkeypatch.setattr(base_module, "merged_backend_runners", catalog)
    server = _StubServer.__new__(_StubServer)
    server._model = new_model(
        1,
        "test",
        huggingface_repo_id="test/model",
        huggingface_filename=filename,
        backend=backend,
    )
    server.inference_backend = None
    server._get_device_info = lambda: ("cuda", "13.0", None)
    server._fetch_runner_overrides = lambda: []

    result = server._resolve_image()

    assert services == [expected_service]
    assert result == ((image, "0.10.2") if expected_service == "vllm" else (None, None))
    assert server._model.backend == backend


@pytest.mark.parametrize(
    "runtime_version, expected_image",
    [
        # Host runtime matches a runner exactly: pick it.
        ("12.8", "gpustack/runner:cuda12.8-vllm0.10.2"),
        # Host runtime lower than every runner: never cross major, fall back to
        # the newest runner sharing the host major (12.9, not the oldest 12.8).
        ("12.6", "gpustack/runner:cuda12.9-vllm0.10.2"),
        # No runner shares the host major: fall back to the oldest available.
        ("11.5", "gpustack/runner:cuda12.8-vllm0.10.2"),
        # Host runtime is higher than all: pick the newest that is <= it.
        ("13.5", "gpustack/runner:cuda13.0-vllm0.10.2"),
        # Runtime version undetectable: fall back to the latest.
        (None, "gpustack/runner:cuda13.0-vllm0.10.2"),
    ],
)
def test_resolve_image_fallback_matches_host_major(
    runtime_version, expected_image, monkeypatch
):
    import gpustack.worker.backends.base as base_module

    # gpustack-runner returns backend versions newest-first.
    runner = types.SimpleNamespace(
        versions=[
            _make_versioned_runner("13.0", "gpustack/runner:cuda13.0-vllm0.10.2"),
            _make_versioned_runner("12.9", "gpustack/runner:cuda12.9-vllm0.10.2"),
            _make_versioned_runner("12.8", "gpustack/runner:cuda12.8-vllm0.10.2"),
        ]
    )
    # merged_backend_runners takes the override rows positionally, then the filters.
    monkeypatch.setattr(
        base_module, "merged_backend_runners", lambda *_, **__: [runner]
    )

    server = VLLMServer.__new__(VLLMServer)
    server._model = types.SimpleNamespace(
        image_name=None, backend="vllm", backend_version=None
    )
    server.inference_backend = None
    server._get_device_info = lambda: ("cuda", runtime_version, None)
    # The real fetch needs a clientset, and its failure is fatal by design.
    server._fetch_runner_overrides = lambda: []

    image_name, _ = server._resolve_image()
    assert image_name == expected_image


@pytest.mark.parametrize(
    "backend_version, expected_service_version, expected_with_deprecated",
    [
        # Auto: no version filter, deprecated runners stay hidden.
        (None, None, False),
        # Blank version is stored by legacy/migrated data and API clients. It is
        # shown as "Auto" in the UI and has to resolve like None, not like an
        # exact version filter that matches no runner.
        ("", None, False),
        # An explicit version is still passed through verbatim.
        ("0.10.2", "0.10.2", True),
    ],
)
def test_resolve_image_treats_blank_backend_version_as_auto(
    backend_version, expected_service_version, expected_with_deprecated, monkeypatch
):
    import gpustack.worker.backends.base as base_module

    captured = {}

    # merged_backend_runners takes the override rows positionally, then the filters.
    def fake_merged_backend_runners(_overrides, **kwargs):
        captured.update(kwargs)
        return [
            types.SimpleNamespace(
                versions=[
                    _make_versioned_runner(
                        "13.0", "gpustack/runner:cuda13.0-vllm0.10.2"
                    )
                ]
            )
        ]

    monkeypatch.setattr(
        base_module, "merged_backend_runners", fake_merged_backend_runners
    )

    server = VLLMServer.__new__(VLLMServer)
    server._model = types.SimpleNamespace(
        image_name=None, backend="vllm", backend_version=backend_version
    )
    server.inference_backend = None
    server._get_device_info = lambda: ("cuda", "13.0", None)
    # The real fetch needs a clientset, and its failure is fatal by design.
    server._fetch_runner_overrides = lambda: []

    image_name, _ = server._resolve_image()

    assert image_name == "gpustack/runner:cuda13.0-vllm0.10.2"
    assert captured["service_version"] == expected_service_version
    assert captured["with_deprecated"] is expected_with_deprecated


class _StubServer(InferenceServer):
    """Concrete InferenceServer so base methods can be exercised in isolation."""

    def start(self):  # pragma: no cover - not used by these tests
        raise NotImplementedError


@pytest.mark.parametrize("text_length,expected", [(None, 65536), (8192, 32768)])
def test_worker_context_length_uses_root_only_when_text_length_is_missing(
    text_length, expected
):
    config = types.SimpleNamespace(
        max_position_embeddings=32768,
        rope_scaling={"type": "linear", "factor": 2},
        text_config=types.SimpleNamespace(
            num_attention_heads=16,
            max_position_embeddings=text_length,
            rope_scaling={"type": "linear", "factor": 4},
        ),
    )
    server = _StubServer.__new__(_StubServer)
    server._get_pretrained_config = lambda: config
    assert server._derive_max_model_len() == expected


@pytest.mark.parametrize(
    "image,expected",
    [
        ("gpustack/runner:cuda12.9-vllm0.10.2", "12.9"),
        (
            "registry.example.com/gpustack/runner:cuda12.8-vllm0.10.2-linux-amd64",
            "12.8",
        ),
        (
            "registry.example.com/cuda11.8/gpustack/runner:cuda12.8-vllm0.10.2-linux-amd64",
            "12.8",
        ),
        ("gpustack/runner:cuda13.0-sglang0.4", "13.0"),
        ("gpustack/runner:rocm6.2-vllm0.10.2", None),
        ("myregistry/custom-vllm:latest", None),
        ("", None),
    ],
)
def test_parse_image_cuda_version(image, expected):
    assert _parse_image_cuda_version(image) == expected


def _make_cuda_compat_server(host_cuda, image, backend="cuda", model_env=None):
    server = _StubServer.__new__(_StubServer)
    server._model = types.SimpleNamespace(env=model_env)
    server._get_device_info = lambda: (backend, host_cuda, None)
    server._resolve_image = lambda: (image, None)
    return server


@pytest.mark.parametrize(
    "host_cuda,image,backend,expected",
    [
        # Image minor higher than host driver, same major -> route through MVC.
        ("12.8", "gpustack/runner:cuda12.9-vllm0.10.2", "cuda", True),
        # Equal minor: cuda-compat is never activated, nothing to do.
        ("12.8", "gpustack/runner:cuda12.8-vllm0.10.2", "cuda", False),
        # Host newer than image: plain backward compatibility, nothing to do.
        ("12.8", "gpustack/runner:cuda12.6-vllm0.10.2", "cuda", False),
        # Cross major is not MVC-safe; must not trigger.
        ("12.8", "gpustack/runner:cuda13.0-vllm0.10.2", "cuda", False),
        # Non-CUDA vendor.
        ("6.2", "gpustack/runner:rocm6.3-vllm0.10.2", "rocm", False),
        # Host CUDA version undetected.
        (None, "gpustack/runner:cuda12.9-vllm0.10.2", "cuda", False),
        # Custom image whose tag does not encode a CUDA version.
        ("12.8", "myregistry/custom:latest", "cuda", False),
    ],
)
def test_should_disable_cuda_compat(monkeypatch, host_cuda, image, backend, expected):
    # This case matrix exercises the version condition; force the opt-in switch on.
    monkeypatch.setattr("gpustack.envs.ENABLE_CUDA_MINOR_VERSION_COMPATIBILITY", True)
    server = _make_cuda_compat_server(host_cuda, image, backend)
    assert server._should_disable_cuda_compat() is expected


@pytest.mark.parametrize(
    "global_enabled,model_env,expected",
    [
        # Enabled globally, no model override -> triggers.
        (True, None, True),
        # Disabled globally (the default), no model override -> off.
        (False, None, False),
        # Model-level override wins over the global default (opt in this model).
        (False, {_KNOB: "true"}, True),
        # Model-level override wins over the global default (opt out this model).
        (True, {_KNOB: "false"}, False),
    ],
)
def test_cuda_compat_switch_is_multi_level(
    monkeypatch, global_enabled, model_env, expected
):
    # Host/image are fixed to a triggering pair so only the switch varies.
    monkeypatch.setattr(
        "gpustack.envs.ENABLE_CUDA_MINOR_VERSION_COMPATIBILITY", global_enabled
    )
    server = _make_cuda_compat_server(
        "12.8",
        "gpustack/runner:cuda12.9-vllm0.10.2",
        model_env=model_env,
    )
    assert server._should_disable_cuda_compat() is expected


def _make_host_ipc_server(cache_config=None, model_env=None):
    server = _StubServer.__new__(_StubServer)
    server._model = types.SimpleNamespace(env=model_env)
    server._model_instance = types.SimpleNamespace(cache_config=cache_config)
    return server


@pytest.mark.parametrize(
    "cache_config,model_env,global_env,expected",
    [
        # No shared cache attached -> private /dev/shm (shm_size applies).
        (None, None, None, False),
        # Attached and injected -> host IPC for the CUDA-IPC transfer path.
        (types.SimpleNamespace(injected=True), None, None, True),
        # Attached but degraded (not injected) -> nothing to transfer.
        (types.SimpleNamespace(injected=False), None, None, False),
        # Model env overrides the derivation either way.
        (
            types.SimpleNamespace(injected=True),
            {"GPUSTACK_HOST_IPC": "false"},
            None,
            False,
        ),
        (None, {"GPUSTACK_HOST_IPC": "true"}, None, True),
        # Global env overrides the derivation (e.g. PodSecurity clusters)
        # but yields to the model env.
        (types.SimpleNamespace(injected=True), None, "false", False),
        (None, {"GPUSTACK_HOST_IPC": "true"}, "false", True),
    ],
)
def test_host_ipc_follows_cache_attachment(
    monkeypatch, cache_config, model_env, global_env, expected
):
    monkeypatch.setattr("gpustack.envs.HOST_IPC", global_env)
    server = _make_host_ipc_server(cache_config=cache_config, model_env=model_env)
    assert server._host_ipc_enabled() is expected


def _script_server(should_disable_compat, cache_files=None):
    server = _StubServer.__new__(_StubServer)
    server._should_disable_cuda_compat = lambda: should_disable_compat
    server._model_instance = types.SimpleNamespace(
        cache_config=(
            CacheConfigSnapshot(cache_service_id=5, injected=True, files=cache_files)
            if cache_files
            else None
        )
    )
    return server


def test_serving_command_script_bakes_in_compat_removal():
    script = _script_server(True)._get_serving_command_script({})
    assert script is not None
    assert "rm -rf /usr/local/cuda/compat" in script
    assert "ldconfig" in script
    # Non-root containers can't remove compat; the script warns instead of failing silently.
    assert "Warning: failed to remove /usr/local/cuda/compat" in script
    assert script.rstrip().endswith('exec "$@"')


def test_serving_command_script_writes_cache_injection_files():
    """A shared cache connector that reads a config file (e.g. Mooncake's
    MOONCAKE_CONFIG_PATH JSON) gets it written by the serving script
    before the engine starts, verbatim via a quoted heredoc."""
    files = {"/tmp/gpustack-mooncake.json": '{"mode": "standalone-store"}'}
    script = _script_server(False, cache_files=files)._get_serving_command_script({})
    assert script is not None
    assert "cat > '/tmp/gpustack-mooncake.json' <<'GPUSTACK_CACHE_FILE_EOF'" in script
    assert '{"mode": "standalone-store"}' in script
    assert script.rstrip().endswith('exec "$@"')


def test_serving_command_script_none_without_triggers():
    assert _script_server(False)._get_serving_command_script({}) is None
    # Explicit opt-out wins even when compat removal was requested.
    assert (
        _script_server(True)._get_serving_command_script(
            {"GPUSTACK_MODEL_SERVING_COMMAND_SCRIPT_DISABLED": "1"}
        )
        is None
    )


def test_serving_command_script_pypi_has_no_compat_block():
    script = _script_server(False)._get_serving_command_script(
        {"PYPI_PACKAGES_INSTALL": "some-package"}
    )
    assert script is not None
    assert "PYPI_PACKAGES_INSTALL" in script
    assert "/usr/local/cuda/compat" not in script


def test_configured_env_injects_disable_require_only(monkeypatch):
    monkeypatch.setattr(
        "gpustack.worker.backends.base.filter_env_vars", lambda _env: {}
    )
    server = _StubServer.__new__(_StubServer)
    server._model = types.SimpleNamespace(env=None)
    server._should_disable_cuda_compat = lambda: True

    env = server._get_configured_env()

    assert env["NVIDIA_DISABLE_REQUIRE"] == "1"
    assert "GPUSTACK_DISABLE_CUDA_COMPAT" not in env


def test_configured_env_respects_user_override(monkeypatch):
    monkeypatch.setattr(
        "gpustack.worker.backends.base.filter_env_vars", lambda _env: {}
    )
    server = _StubServer.__new__(_StubServer)
    # User explicitly pins NVIDIA_DISABLE_REQUIRE; we must not clobber it.
    server._model = types.SimpleNamespace(env={"NVIDIA_DISABLE_REQUIRE": "0"})
    server._should_disable_cuda_compat = lambda: True

    env = server._get_configured_env()

    assert env["NVIDIA_DISABLE_REQUIRE"] == "0"


def test_configured_env_no_injection_when_not_triggered(monkeypatch):
    monkeypatch.setattr(
        "gpustack.worker.backends.base.filter_env_vars", lambda _env: {}
    )
    server = _StubServer.__new__(_StubServer)
    server._model = types.SimpleNamespace(env=None)
    server._should_disable_cuda_compat = lambda: False

    env = server._get_configured_env()

    assert "NVIDIA_DISABLE_REQUIRE" not in env


def _gpu(vendor: str, arch_family=None):
    return types.SimpleNamespace(vendor=vendor, arch_family=arch_family)


@pytest.mark.parametrize(
    "name, devices, expected",
    [
        # The regression this guards: `all()` is vacuously true over nothing,
        # so a model instance that named no device -- one scheduled by GPU
        # type rather than by device index -- used to be served as Ascend
        # 310P, and got `--enforce-eager --dtype float16` injected on top of
        # whatever accelerator it actually landed on.
        ("no device selected", [], False),
        ("single 310P", [_gpu("ascend", "Ascend310P1")], True),
        (
            "several 310P",
            [_gpu("ascend", "Ascend310P1"), _gpu("ascend", "Ascend310P3")],
            True,
        ),
        ("Ascend but not 310P", [_gpu("ascend", "Ascend910B4")], False),
        ("NVIDIA", [_gpu("nvidia")], False),
        (
            "310P mixed with another Ascend generation",
            [_gpu("ascend", "Ascend310P1"), _gpu("ascend", "Ascend910B4")],
            False,
        ),
    ],
)
def test_is_ascend_310p(name, devices, expected):
    actual = is_ascend_310p(devices)
    assert actual == expected, f"case {name} expected {expected}, but got {actual}"


@pytest.mark.parametrize(
    "name, devices, expected",
    [
        ("no device selected", [], False),
        ("single Ascend950PR", [_gpu("ascend", "Ascend950PR")], True),
        (
            "several A5",
            [_gpu("ascend", "Ascend950PR"), _gpu("ascend", "Ascend950DT")],
            True,
        ),
        ("Ascend but not A5", [_gpu("ascend", "Ascend910B4")], False),
        ("Ascend 310P", [_gpu("ascend", "Ascend310P1")], False),
        ("NVIDIA", [_gpu("nvidia")], False),
        (
            "A5 mixed with another Ascend generation",
            [_gpu("ascend", "Ascend950PR"), _gpu("ascend", "Ascend910B4")],
            False,
        ),
        (
            "Ascend with missing arch_family",
            [_gpu("ascend", None)],
            False,
        ),
    ],
)
def test_is_ascend_a5(name, devices, expected):
    actual = is_ascend_a5(devices)
    assert actual == expected, f"case {name} expected {expected}, but got {actual}"


@pytest.mark.parametrize(
    "name, devices, expected",
    [
        ("no device selected", [], False),
        ("single Ascend", [_gpu("ascend", "Ascend910B4")], True),
        (
            "several Ascend",
            [_gpu("ascend", "Ascend910B4"), _gpu("ascend", "Ascend310P1")],
            True,
        ),
        ("NVIDIA", [_gpu("nvidia")], False),
        (
            "Ascend mixed with NVIDIA",
            [_gpu("ascend", "Ascend910B4"), _gpu("nvidia")],
            False,
        ),
    ],
)
def test_is_ascend(name, devices, expected):
    actual = is_ascend(devices)
    assert actual == expected, f"case {name} expected {expected}, but got {actual}"


def _make_versioned_args_server(run_command=None, backend_version=None):
    server = _StubServer.__new__(_StubServer)
    server._model = types.SimpleNamespace(
        run_command=run_command,
        backend_version=backend_version,
        env=None,
    )
    server._model_path = "/models/qwen"
    server._model_instance = types.SimpleNamespace(port=8000, model_name="qwen")
    server._worker = types.SimpleNamespace(ip="10.0.0.1")
    server._get_selected_gpu_devices = lambda: [
        types.SimpleNamespace(index=1),
        types.SimpleNamespace(index=0),
    ]
    backend = InferenceBackend(
        backend_name=BackendEnum.VLLM,
        default_version="0.11.0",
        version_configs={},
    )
    backend.version_configs = VersionConfigDict(
        root={
            "0.11.0": VersionConfig(
                image_name="runner:0.11.0", built_in_frameworks=["cuda"]
            ),
            "0.11.0-custom": VersionConfig(
                image_name="own:0.11.0",
                run_command="--from-version {{model_path}} --port {{port}}",
            ),
        }
    )
    server.inference_backend = backend
    return server


def test_family_command_uses_defaults_for_legacy_version_map(
    read_backend_version_configs,
):
    server = _make_versioned_args_server(backend_version="nightly")
    server._model.backend = "vendor-vllm"
    server.inference_backend = InferenceBackend(
        backend_name="vendor-vllm",
        backend_family=BackendEnum.VLLM,
        default_run_command="serve {{model_path}} --tp={{TP}}",
        default_env={"TP": "2"},
    )
    server.inference_backend.version_configs = read_backend_version_configs("null")

    args, uses_default = server.build_versioned_command_args(
        ["--model", "/models/qwen"]
    )
    assert not uses_default
    assert args == ["serve", "/models/qwen", "--tp=2"]


def test_a_run_command_on_the_model_replaces_the_initial_arguments():
    """The model's own run_command wins over both the backend's default
    arguments and a version config's command, and its placeholders resolve.

    vLLM and SGLang supply the executable through the container entrypoint, so
    a run_command for them carries arguments only.
    """
    default_args = ["--model", "/models/qwen", "--port", "8000"]

    # No custom command anywhere: the backend keeps its own arguments.
    server = _make_versioned_args_server()
    assert server.build_versioned_command_args(default_args) == (default_args, True)

    # A model command applies without a backend_version to hang it on.
    server = _make_versioned_args_server(
        run_command="--model {{model_path}} --port {{port}} --host {{worker_ip}} --gpus {{gpu_ids}}"
    )
    arguments, uses_default_command = server.build_versioned_command_args(default_args)
    assert not uses_default_command
    assert arguments == [
        "--model",
        "/models/qwen",
        "--port",
        "8000",
        "--host",
        "10.0.0.1",
        "--gpus",
        "0,1",
    ]

    # A version config command is shared by every deployment on that version,
    # so the model's own command outranks it.
    server = _make_versioned_args_server(
        run_command="--from-model {{model_path}}",
        backend_version="0.11.0-custom",
    )
    arguments, uses_default_command = server.build_versioned_command_args(default_args)
    assert not uses_default_command
    assert arguments == [
        "--from-model",
        "/models/qwen",
    ]

    # Without a model command that version config still applies.
    server = _make_versioned_args_server(backend_version="0.11.0-custom")
    arguments, uses_default_command = server.build_versioned_command_args(default_args)
    assert not uses_default_command
    assert arguments == [
        "--from-version",
        "/models/qwen",
        "--port",
        "8000",
    ]


@pytest.mark.parametrize("backend_version", [None, "0.11.0"])
def test_default_command_source_is_explicit(backend_version):
    server = _make_versioned_args_server(backend_version=backend_version)
    defaults = ["--model", "/models/qwen"]
    assert server.build_versioned_command_args(defaults) == (defaults, True)


def test_custom_command_equal_to_default_arguments_keeps_its_source():
    server = _make_versioned_args_server(run_command="--model {{model_path}}")
    defaults = ["--model", "/models/qwen"]
    assert server.build_versioned_command_args(defaults) == (defaults, False)


def test_build_versioned_command_args_preserves_json_and_continuations():
    """Unquoted JSON values and shell line continuations survive tokenization."""
    server = _make_versioned_args_server(
        run_command=(
            "--model {{model_path}} \\\n"
            '  --override-generation-config={"stop": ["</s>", "end turn"]} '
            "--port {{port}} \\"
        )
    )
    args, uses_default = server.build_versioned_command_args(["--default"])
    assert not uses_default
    assert args == [
        "--model",
        "/models/qwen",
        '--override-generation-config={"stop": ["</s>", "end turn"]}',
        "--port",
        "8000",
    ]


def test_build_versioned_command_args_frozen_preserves_json_and_continuations():
    """Frozen PD role run commands use the same JSON- and continuation-safe split."""
    from types import SimpleNamespace

    server = _make_versioned_args_server(run_command="--model /models/qwen")
    server._model_spec = SimpleNamespace(_frozen_pd_mode=object())
    server._render_frozen_run_command = lambda model_path=None, port=None: (
        "--model /models/qwen \\\n"
        '  --extra={"note": "don\'t fail"} '
        "--port 8000 \\"
    )
    args, uses_default = server.build_versioned_command_args(["--default"])
    assert not uses_default
    assert args == [
        "--model",
        "/models/qwen",
        '--extra={"note": "don\'t fail"}',
        "--port",
        "8000",
    ]


def test_build_versioned_command_args_rejects_unbalanced_quotes():
    """Malformed quotes continue to fail tokenization loudly."""
    server = _make_versioned_args_server(run_command='--model "/unbalanced')
    with pytest.raises(ValueError):
        server.build_versioned_command_args(["--default"])


@pytest.mark.parametrize(
    "run_command,expected",
    [
        (
            r'--model /models/qwen --c={\"a\":\"b\"}',
            ["--model", "/models/qwen", '--c={"a":"b"}'],
        ),
        (
            r'--model /models/qwen "--c={\"a\": \"b c\"}"',
            ["--model", "/models/qwen", '--c={"a": "b c"}'],
        ),
    ],
)
def test_build_versioned_command_args_preserves_shell_escaped_json(
    run_command, expected
):
    """Shell-escaped JSON after '=' continues to unescape as shlex.split does."""
    server = _make_versioned_args_server(run_command=run_command)
    args, uses_default = server.build_versioned_command_args(["--default"])
    assert not uses_default
    assert args == expected


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_observability_does_not_depend_on_default_argument_identity(
    tmp_path, monkeypatch, engine
):
    original = InferenceServer.build_versioned_command_args

    def copy_arguments(self, *args, **kwargs):
        arguments, uses_default_command = original(self, *args, **kwargs)
        return list(arguments), uses_default_command

    monkeypatch.setattr(InferenceServer, "build_versioned_command_args", copy_arguments)
    launch, _ = _capture_observable_engine_launch(
        tmp_path, engine, logs=True, traces=True
    )
    assert "--otlp-traces-endpoint" in launch["command_args"]
    assert _NATIVE_LOG_FLAGS[engine][0] in launch["command_args"]


# --- the two writers of --kv-transfer-config meet in the built command ------ #


def _vllm_backend_for_composition(role, cache_args, pd_args):
    """A vLLM server whose two connector producers both contribute.

    Built around `_build_command_args` rather than the composer, because the
    bug this guards was in neither of them: the composition ran at a point
    where only one producer had contributed, so it was a no-op and both flags
    reached the container. Testing the composer alone cannot see that.
    """
    backend = VLLMServer.__new__(VLLMServer)
    backend.inference_backend = None
    backend._model_path = "/models/llm"
    backend._worker = types.SimpleNamespace(ip="192.168.50.10")
    backend._model_instance = types.SimpleNamespace(
        model_name="llm",
        distributed_servers=None,
        gpu_indexes=[],
        ports=[4000],
        computed_resource_claim=None,
        mounted_loras=None,
        cache_config=None,
        role=role,
    )
    backend._model = types.SimpleNamespace(
        name="llm",
        backend=BackendEnum.VLLM,
        backend_parameters=[],
        backend_version=None,
        image_name=None,
        categories=[],
        extended_kv_cache=None,
        speculative_config=None,
    )
    backend._derive_max_model_len = lambda: None
    backend._get_speculative_arguments = lambda: []
    backend._get_selected_gpu_devices = lambda: [
        types.SimpleNamespace(vendor="NVIDIA", arch_family=None)
    ]
    # The cache contributes with the engine arguments; the PD connector
    # arrives much later, with the user's parameters. That gap is the point.
    backend._build_extended_kv_cache_arguments = lambda ctx: list(cache_args)
    backend._flatten_backend_param = lambda: list(pd_args)
    return backend


_CACHE_JSON = '{"kv_connector":"LMCacheMPConnector","kv_role":"kv_both"}'
_PD_JSON = '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}'


def _composed(arguments):
    assert arguments.count("--kv-transfer-config") == 1, "one flag, one value"
    value = json.loads(arguments[arguments.index("--kv-transfer-config") + 1])
    assert value["kv_connector"] == "MultiConnector"
    return [c["kv_connector"] for c in value["kv_connector_extra_config"]["connectors"]]


@pytest.mark.parametrize("backend_name", [BackendEnum.VLLM, "community-vllm"])
def test_a_prefill_command_asks_the_pd_connector_before_cache(
    monkeypatch, backend_name
):
    from gpustack.server.pd import mode_catalog as pd_mode_catalog

    catalog_lookup = pd_mode_catalog.get_composed_cache
    selected_families = []

    def get_composed_cache(family):
        selected_families.append(family)
        return catalog_lookup(family)

    monkeypatch.setattr(pd_mode_catalog, "get_composed_cache", get_composed_cache)
    backend = _vllm_backend_for_composition(
        "prefill",
        ["--kv-transfer-config", _CACHE_JSON],
        ["--kv-transfer-config", _PD_JSON],
    )
    backend._model.backend = backend_name
    backend._backend_family = BackendEnum.VLLM

    arguments, _ = backend._build_command_args(port=4000, is_distributed=False)

    assert _composed(arguments) == ["NixlConnector", "LMCacheMPConnector"]
    assert selected_families == [BackendEnum.VLLM]


def test_a_decode_command_asks_its_own_connector_first():
    backend = _vllm_backend_for_composition(
        "decode",
        ["--kv-transfer-config", _CACHE_JSON],
        ["--kv-transfer-config", _PD_JSON],
    )

    arguments, _ = backend._build_command_args(port=4000, is_distributed=False)

    assert _composed(arguments) == ["NixlConnector", "LMCacheMPConnector"]


@pytest.mark.parametrize(
    "cache_args,pd_args",
    [
        (["--kv-transfer-config", _CACHE_JSON], []),
        ([], ["--kv-transfer-config", _PD_JSON]),
        ([], []),
    ],
)
def test_a_single_writer_leaves_the_command_alone(cache_args, pd_args):
    """This runs on every vLLM launch, so the un-composed cases must not move."""
    backend = _vllm_backend_for_composition("prefill", cache_args, pd_args)

    arguments, _ = backend._build_command_args(port=4000, is_distributed=False)

    assert (
        arguments.count("--kv-transfer-config")
        == len(cache_args) // 2 + len(pd_args) // 2
    )
    assert "MultiConnector" not in " ".join(arguments)


def _router_server(monkeypatch, engine_backend, captured=None):
    """A server as it exists mid-launch for a managed router.

    `_model` is already projected to the custom backend — that is what makes it
    launch a command instead of an engine — while `_model_spec` still holds the
    group's engine and version. The backend row it was handed is None, because
    `custom` has no row.
    """
    import gpustack.worker.backends.base as base_module

    def fake_merged(*_, **kwargs):
        if captured is not None:
            captured.update(kwargs)
        return []

    monkeypatch.setattr(base_module, "merged_backend_runners", fake_merged)

    server = VLLMServer.__new__(VLLMServer)
    server._model = types.SimpleNamespace(
        image_name=None, backend="custom", backend_version=None
    )
    server._model_spec = types.SimpleNamespace(
        image_name=None,
        backend="vLLM",
        backend_version="0.20.2-ascend-pd-custom",
        owner_principal_id=None,
    )
    server.inference_backend = None
    server._get_device_info = lambda: ("cann", "9.0", "910b")
    server._fetch_runner_overrides = lambda: []
    server._engine_inference_backend = lambda spec: engine_backend
    return server


def test_resolve_image_for_a_router_reads_the_engine_spec_not_its_own_model(
    monkeypatch,
):
    """The custom version's image lives only on the engine's backend row.

    Resolving against the router's own projected model asks for a `custom`
    service at no version, which matches neither the row nor the runner
    catalog: the unresolved `{{runner_image}}` reaches docker as an invalid
    reference.
    """
    asked = []

    engine_backend = types.SimpleNamespace(
        backend_name="vLLM",
        get_image_name=lambda version: (
            asked.append(version),
            ("gpustack/runner:cann9.0-910b-vllm0.20.2-router", version),
        )[1],
    )
    server = _router_server(monkeypatch, engine_backend)

    image_name, version = server._resolve_image(
        backend="cann",
        spec=server._model_spec,
        inference_backend=engine_backend,
    )

    assert image_name == "gpustack/runner:cann9.0-910b-vllm0.20.2-router"
    assert version == "0.20.2-ascend-pd-custom"
    assert asked == ["0.20.2-ascend-pd-custom"]


def test_resolve_image_queries_the_runner_catalog_for_the_engine_service(
    monkeypatch,
):
    """The spec has to reach the catalog query too, not just the backend row.

    A group whose engine version *is* in the catalog never touches the row, so
    the fallback path has to be looking up `vllm` — `custom` is not a runner
    service and matches nothing.
    """
    captured = {}
    server = _router_server(monkeypatch, None, captured=captured)

    server._resolve_image(
        backend="cann",
        spec=server._model_spec,
        inference_backend=None,
    )

    assert captured["service"] == "vllm"
    assert captured["service_version"] == "0.20.2-ascend-pd-custom"


def test_resolve_image_without_a_spec_still_reads_this_server(monkeypatch):
    """The override is opt-in: every other backend's call must be unchanged."""
    captured = {}
    server = _router_server(monkeypatch, None, captured=captured)

    server._resolve_image()

    assert captured["service"] == "custom"


def test_resolve_image_honours_an_explicit_none_backend_row(monkeypatch):
    """`None` means "this model has no row", not "use mine".

    Told to use the server's own row instead, a router would resolve the
    image of whatever backend it was handed — which for the fallback custom
    row is the router's own command, not the engine's image.
    """
    own_row = types.SimpleNamespace(
        backend_name="custom",
        get_image_name=lambda version: ("wrong/image:from-the-routers-own-row", "x"),
    )
    server = _router_server(monkeypatch, None)
    server.inference_backend = own_row

    image_name, _ = server._resolve_image(
        spec=server._model_spec, inference_backend=None
    )

    assert image_name is None


def _rendered_router(**overrides):
    fields = {
        "image_name": "gpustack/runner:x",
        "run_command": "vllm-router",
        "env": {},
    }
    fields.update(overrides)
    return types.SimpleNamespace(**fields)


@pytest.mark.parametrize(
    "overrides, expected_fragment",
    [
        ({"image_name": "{{runner_image}}"}, "image_name={{runner_image}}"),
        ({"run_command": "vllm-router --prefill {{peers}}"}, "{{peers}}"),
        (
            {"env": {"UCX_NET_DEVICES": "{{net_device}}"}},
            "UCX_NET_DEVICES={{net_device}}",
        ),
    ],
)
def test_refuse_unrendered_router_names_the_value(overrides, expected_fragment):
    from gpustack.worker.backends.base import _refuse_unrendered_router
    from gpustack.worker.pd_injection import PDInjectionError

    instance = types.SimpleNamespace(name="qwen3-pd-router-abc12")

    with pytest.raises(PDInjectionError) as excinfo:
        _refuse_unrendered_router(_rendered_router(**overrides), instance)

    assert expected_fragment in str(excinfo.value)
    assert "qwen3-pd-router-abc12" in str(excinfo.value)


def test_refuse_unrendered_router_passes_a_fully_rendered_router():
    from gpustack.worker.backends.base import _refuse_unrendered_router

    _refuse_unrendered_router(
        _rendered_router(
            image_name="quay.io/gpustack/runner:cann9.0-910b-vllm0.20.2-router",
            run_command="vllm-router --prefill http://192.168.13.3:40056",
            env={"UCX_NET_DEVICES": "bond1"},
        ),
        types.SimpleNamespace(name="qwen3-pd-router-abc12"),
    )


_PD_CONNECTOR = '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}'


def _backend_reporting_injected_parameters(parameter_format):
    """An `InferenceServer` with just enough on it to answer the report call."""
    backend = VLLMServer.__new__(VLLMServer)
    backend.inference_backend = (
        types.SimpleNamespace(parameter_format=parameter_format)
        if parameter_format is not None
        else None
    )
    backend._pd_arguments = lambda: ["--kv-transfer-config", _PD_CONNECTOR]
    return backend


@pytest.mark.parametrize(
    "parameter_format, user_parameters",
    [
        (
            ParameterFormatEnum.EQUAL,
            [f"--kv-transfer-config={_PD_CONNECTOR}", "--max-model-len=8192"],
        ),
        (
            None,
            ["--kv-transfer-config", _PD_CONNECTOR, "--max-model-len", "8192"],
        ),
    ],
)
def test_the_pd_connector_is_reported_as_injected_in_either_parameter_format(
    parameter_format, user_parameters
):
    """The connector GPUStack added is never attributed to the user.

    The role's arguments ride in front of the user's through
    `_flatten_backend_param`, which also reshapes the whole stream to the
    backend's `parameter_format` — so what comes back here is the prefix in
    that shape, and the report has to recognise it in either one.
    """
    backend = _backend_reporting_injected_parameters(parameter_format)
    arguments = ["vllm", "serve", "/models/llm"] + user_parameters + ["--port", "4000"]

    injected = backend._get_injected_backend_parameters(arguments, user_parameters)

    assert "--kv-transfer-config" in " ".join(injected)
    assert "--max-model-len" not in " ".join(injected)


@pytest.mark.parametrize("legacy_snapshot", [False, True])
@pytest.mark.parametrize(
    "should_disable_compat,env,expect_script",
    [
        (False, {}, False),
        (True, {}, True),
        (True, {"GPUSTACK_MODEL_SERVING_COMMAND_SCRIPT_DISABLED": "1"}, False),
    ],
)
def test_cache_package_metadata_cannot_guard_engine_start(
    legacy_snapshot, should_disable_compat, env, expect_script
):
    snapshot_data = {
        "cache_service_id": 5,
        "injected": True,
        "files": {},
        "required_packages": {"lmcache": ">=99999"},
    }
    server = _script_server(should_disable_compat)
    server._model_instance.cache_config = (
        types.SimpleNamespace(**snapshot_data)
        if legacy_snapshot
        else CacheConfigSnapshot.model_validate(snapshot_data)
    )

    script = server._get_serving_command_script(env)

    if expect_script:
        assert "rm -rf /usr/local/cuda/compat" in script
        assert "GPUSTACK_CACHE_PACKAGES_EOF" not in script
        assert "PD cache requires" not in script
    else:
        assert script is None


@pytest.mark.parametrize(
    "version, expected_connector",
    [
        ("0.20.2", "LMCacheConnectorV1"),
        ("0.25.3", "LMCacheConnectorV1"),
        ("0.32.0", "LMCacheConnectorV1"),
        ("0.33.0", "SimpleCPUOffloadConnector"),
        ("0.34.0", "SimpleCPUOffloadConnector"),
        ("0.25.3-custom", "LMCacheConnectorV1"),
        (None, "SimpleCPUOffloadConnector"),
    ],
)
def test_local_nixl_explicit_engine_versions_can_start(version, expected_connector):
    from gpustack.schemas.models import DisaggregationSpec

    backend = _vllm_backend_with_kv_cache(ExtendedKVCacheConfig(enabled=True))
    backend._model.disaggregation = DisaggregationSpec(mode="vllm-nixl")
    backend._model.backend_version = version
    args = backend._build_extended_kv_cache_arguments(None)
    assert args and expected_connector in args[1]


@pytest.mark.parametrize("version", ["0.20.2", "0.23.0", "0.20.2-custom"])
def test_local_ascend_pd_keeps_requested_cache_outside_engine_range(version):
    from gpustack.schemas.models import DisaggregationSpec

    backend = _vllm_backend_with_kv_cache(ExtendedKVCacheConfig(enabled=True))
    backend._model.disaggregation = DisaggregationSpec(mode="vllm-ascend-mooncake")
    backend._model.backend_version = version
    args = backend._build_local_kv_cache_arguments("cann", "Ascend910B3")
    assert "SimpleCPUOffloadConnector" in args[1]


def test_local_ascend_pd_skips_unsafe_automatic_pipeline_offload():
    """PD advisory mode must not bypass the vLLM < 0.33.0 PP safety limit."""
    from gpustack.schemas.models import DisaggregationSpec

    backend = _vllm_backend_with_kv_cache(ExtendedKVCacheConfig(enabled=True))
    backend._model.disaggregation = DisaggregationSpec(mode="vllm-ascend-mooncake")
    backend._model.backend_version = "0.32.0"
    backend._model.backend_parameters = ["--pipeline-parallel-size", "2"]
    assert backend._build_local_kv_cache_arguments("cann", "Ascend910B3") == []

    backend._model.backend_version = "0.33.0"
    args = backend._build_local_kv_cache_arguments("cann", "Ascend910B3")
    assert "SimpleCPUOffloadConnector" in args[1]


@pytest.mark.parametrize(
    "version,image,warning,informational",
    [
        ("0.20.2", None, True, False),
        ("0.20.2-custom", None, False, True),
        ("0.20.2+custom", None, False, True),
        ("0.20.2rc1", None, False, True),
        ("0.20.2", "custom/ascend:latest", False, True),
        ("0.23.0", None, False, False),
    ],
)
def test_ascend_pd_old_builtin_cache_version_is_advisory(
    version, image, warning, informational, caplog
):
    from gpustack.schemas.models import DisaggregationSpec

    backend = _vllm_backend_with_kv_cache(ExtendedKVCacheConfig(enabled=True))
    backend._model.disaggregation = DisaggregationSpec(mode="vllm-ascend-mooncake")
    backend._model.backend_version = version
    backend._model.image_name = image
    caplog.set_level(logging.INFO)
    assert backend._build_local_kv_cache_arguments("cann", "Ascend910B3")
    assert ("PD engine-version ranges are advisory" in caplog.text) is warning
    assert (
        "PD KV cache offload compatibility is unverified" in caplog.text
    ) is informational
    if informational:
        assert all(record.levelno == logging.INFO for record in caplog.records)


def test_ascend_pd_unsupported_device_still_disables_cache(caplog):
    from gpustack.schemas.models import DisaggregationSpec

    backend = _vllm_backend_with_kv_cache(ExtendedKVCacheConfig(enabled=True))
    backend._model.disaggregation = DisaggregationSpec(mode="vllm-ascend-mooncake")
    backend._model.backend_version = "0.20.2"
    assert backend._build_local_kv_cache_arguments("cann", "Ascend310P3") == []
    assert "310P" in caplog.text


@pytest.mark.parametrize(
    "command,includes_encoder",
    [
        (None, False),
        ("router {% for p in prefill %}--peer {{p.url}} {% endfor %}", False),
        ("router --peers {{prefill_urls | join(',')}}", False),
        ("router --encoders {{encoder_urls | join(',')}}", True),
    ],
)
@pytest.mark.parametrize('catalog_mode', ['vllm-mooncake', 'sglang-nixl'])
def test_managed_router_records_the_same_peers_it_renders(
    monkeypatch, command, includes_encoder, catalog_mode
):
    from unittest.mock import MagicMock
    from gpustack.schemas.models import (
        DisaggregationSpec,
        Model,
        ModelInstance,
        PortBand,
        RoleSpec,
        SourceEnum,
    )
    from gpustack.utils.pd_router_membership import router_peer_snapshot
    import gpustack.worker.pd_router as renderer

    model = Model(
        name="m",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/repo",
        disaggregation=DisaggregationSpec(mode=catalog_mode),
        run_command="engine --model /model",
        roles=[
            RoleSpec(
                name="router",
                run_command=command,
            )
        ],
    )
    peer = types.SimpleNamespace(
        id=1,
        model_id=1,
        role="prefill",
        group_id="g",
        worker_id=7,
        port=8000,
        ports=[8000],
        distributed_servers=None,
        state="running",
        named_ports={"bootstrap": PortBand(base=9000)},
        draining_since=None,
        restart_count=2,
        last_restart_time=None,
    )
    draining = types.SimpleNamespace(**{**vars(peer), "id": 2, "draining_since": "now"})
    encoder = types.SimpleNamespace(
        **{**vars(peer), 'id': 4, 'role': 'encoder', 'port': 8004, 'named_ports': {}}
    )
    server = _StubServer.__new__(_StubServer)
    server._model_instance = ModelInstance(
        name="router",
        model_id=1,
        model_name="m",
        source=SourceEnum.HUGGING_FACE,
        role="router",
        group_id="g",
        id=3,
    )
    server._clientset = MagicMock()
    server._clientset.model_instances.list.return_value.items = [
        peer,
        draining,
        encoder,
    ]
    server._clientset.workers.get.return_value = types.SimpleNamespace(ip="10.0.0.1")
    server._template_variables = MagicMock(return_value={})
    server._pd_template_variables = MagicMock(return_value={})
    server._update_model_instance = MagicMock()
    apply = MagicMock(
        return_value=types.SimpleNamespace(run_command="router", image_name="image")
    )
    monkeypatch.setattr(renderer, "apply_managed_router", apply)
    server._apply_managed_router(model)
    assert apply.call_args.kwargs["peers"] == {
        "prefill": [renderer.PeerAddress("10.0.0.1", 8000, {"bootstrap": 9000})],
        'encoder': [renderer.PeerAddress('10.0.0.1', 8004, {})],
    }
    assert "intra_node_data_parallel_size" not in apply.call_args.kwargs["variables"]
    startup_peers = [peer, encoder] if includes_encoder else [peer]
    server._update_model_instance.assert_called_once_with(
        3,
        router_peer_snapshot=router_peer_snapshot(startup_peers, "g", {7: "10.0.0.1"}),
    )


@pytest.mark.parametrize('worker_index', [0, 1])
@pytest.mark.parametrize('vendor', ['NVIDIA', 'Huawei'])
def test_external_cross_worker_rank_commands_and_device_slices(worker_index, vendor):
    from gpustack.schemas.models import ModelInstanceSubordinateWorker

    backend, plan = _external_backend(vendor=vendor)
    mi = backend._model_instance
    mi.worker_ip = '10.0.0.7'
    mi.gpu_indexes = [1, 3, 5, 7]
    mi.distributed_servers.subordinate_workers = [
        ModelInstanceSubordinateWorker(
            worker_id=8, worker_ip='10.0.0.8', gpu_indexes=[1, 3, 5, 7]
        )
    ]
    mi.named_ports['_vllm_external_store'] = PortBand(base=40100, count=2)
    backend._model.backend_parameters = [
        '--data-parallel-external-lb',
        '--dp=2',
        '--tp=4',
        '--dpl=2',
    ]
    backend._worker.id = 7 + worker_index
    backend._worker.ip = f'10.0.0.{7 + worker_index}'
    manifest = backend._configure_external_workload(
        plan, ['vllm', 'serve'], ['/models/moe']
    )
    config = json.loads(
        next(
            f.content for f in plan.containers[0].files if f.path.endswith('tasks.json')
        )
    )
    for rank, task in enumerate(config['tasks']):
        argv = task['argv'][6:]

        def value(key, argv=argv):
            return argv[argv.index(key) + 1]

        assert value('--nnodes') == '4'
        assert value('--node-rank') == str(rank * 2 + worker_index)
        assert value('--master-port') == '40100'
        assert value('--master-addr') == '10.0.0.7'
        assert value('--data-parallel-address') == '10.0.0.7'
        assert value('--data-parallel-rpc-port') == '40010'
        assert value('--data-parallel-size-local') == '1'
        assert ('--headless' in argv) == bool(worker_index)
        assert value('--api-server-count') == ('0' if worker_index else '1')
        assert json.loads(task['argv'][5]) == [rank * 2, rank * 2 + 1]
        placement = manifest.dp_rank_placements[rank]
        assert placement.gpu_indexes == ([1, 3] if rank == 0 else [5, 7])
        assert placement.node_rank == worker_index
        assert placement.api_port == (None if worker_index else 40000 + rank)
    assert {e.name: e.value for e in plan.containers[0].envs}[
        'VLLM_DP_MASTER_IP'
    ] == '10.0.0.7'


@pytest.mark.parametrize('worker_index', range(4))
def test_external_disjoint_dp_groups_share_global_store(worker_index):
    from gpustack.schemas.models import ModelInstanceSubordinateWorker

    backend, plan = _external_backend()
    mi = backend._model_instance
    mi.worker_ip, mi.gpu_indexes = '10.0.0.7', [1, 3, 5, 7]
    mi.distributed_servers.subordinate_workers = [
        ModelInstanceSubordinateWorker(
            worker_id=7 + index,
            worker_ip=f'10.0.0.{7 + index}',
            gpu_indexes=[1, 3, 5, 7],
        )
        for index in range(1, 4)
    ]
    mi.named_ports['_vllm_external_store'] = PortBand(base=40100, count=2)
    backend._model.backend_parameters = [
        '--data-parallel-external-lb',
        '--dp=2',
        '--tp=8',
        '--dpl=1',
    ]
    backend._worker.id = 7 + worker_index
    backend._worker.ip = f'10.0.0.{7 + worker_index}'

    backend._configure_external_workload(plan, ['vllm', 'serve'], ['/models/moe'])

    config = json.loads(
        next(
            f.content for f in plan.containers[0].files if f.path.endswith('tasks.json')
        )
    )
    assert len(config['tasks']) == 1
    argv = config['tasks'][0]['argv']
    assert argv[argv.index('--node-rank') + 1] == str(worker_index)
    assert argv[argv.index('--master-addr') + 1] == '10.0.0.7'
    assert argv[argv.index('--master-port') + 1] == '40100'


def test_managed_backend_version_conflict_stops_preparation_before_model_write():
    from unittest.mock import MagicMock

    backend, _ = _external_backend()
    backend._model.backend_version = None
    backend._model_spec = new_model(1, 'moe', huggingface_repo_id='org/moe')
    backend._clientset = MagicMock()
    backend._update_model_instance = MagicMock(
        side_effect=RuntimeError('version conflict')
    )
    with pytest.raises(RuntimeError, match='version conflict'):
        backend._update_model_backend_service_version('0.32.0')
    backend._clientset.models.update.assert_not_called()


def test_independent_auto_version_only_updates_the_role_instance():
    from unittest.mock import MagicMock

    from gpustack.schemas.models import RoleSpec, role_effective_model

    backend, _ = _external_backend()
    backend._model_spec = new_model(
        1,
        'moe',
        huggingface_repo_id='org/moe',
        backend_version='0.29.0',
        roles=[RoleSpec(name='decode', backend='vLLM')],
    )
    backend._model = role_effective_model(backend._model_spec, 'decode')
    backend._model_instance.role = 'decode'
    backend._clientset = MagicMock()
    backend._update_model_instance = MagicMock()

    backend._update_model_backend_service_version('0.32.0')

    assert backend._model_spec.backend_version == '0.29.0'
    assert backend._model_spec.roles[0].backend_version is None
    assert backend._model.backend_version == '0.32.0'
    backend._clientset.models.update.assert_not_called()
    backend._update_model_instance.assert_called_with(
        backend._model_instance.id, backend_version='0.32.0'
    )


@pytest.mark.parametrize(
    'parameters, mode',
    [
        (['-dpm', '-dpr', '2'], 'multi_port_external'),
        (
            ['--data-parallel-multi-port-external-lb', '--data-parallel-start-rank=0'],
            'multi_port_external',
        ),
        (['-dpe'], 'external'),
    ],
)
def test_multi_port_external_mode_preserves_start_rank_alias(parameters, mode):
    assert vllm_lb_mode(parameters) == mode


@pytest.mark.parametrize('vendor', ['NVIDIA', 'Huawei'])
@pytest.mark.parametrize('shutdown_flag', ['--shutdown-timeout', '--shutdown_timeout'])
def test_multi_port_external_plan_uses_vllm_launcher_and_contiguous_apis(
    vendor, shutdown_flag
):
    backend, plan = _external_backend(vendor=vendor)
    backend._model.backend_parameters = ['-dpm', '--dp=2', '--tp=2']
    backend._model_instance.gpu_indexes = [1, 3, 5, 7]
    backend._model_instance.named_ports['_vllm_external_api'] = PortBand(
        base=40000, count=2
    )
    backend._model_instance.named_ports['_vllm_multi_port_external_supervisor'] = (
        PortBand(base=40030)
    )
    backend._override_entrypoint = lambda command, args, script: (command, args)
    manifest = backend._configure_multi_port_external_workload(
        plan,
        ['vllm', 'serve'],
        ['/models/moe', *backend._model.backend_parameters, f'{shutdown_flag}=60'],
    )
    argv = plan.containers[0].execution.command + plan.containers[0].execution.args
    assert '--data-parallel-multi-port-external-lb' in argv
    assert '--data-parallel-external-lb' not in argv
    assert plan.containers[0].files == []
    assert plan.termination_grace_period_seconds == 75
    assert [p.dp_rank for p in manifest.dp_rank_placements] == [0, 1]
    assert [p.api_port for p in manifest.dp_rank_placements] == [40000, 40001]
    assert [p.gpu_indexes for p in manifest.dp_rank_placements] == [[1, 3], [5, 7]]
    assert argv[argv.index('--data-parallel-supervisor-port') + 1] == '40030'
    assert argv[argv.index('--data-parallel-size-local') + 1] == '2'


@pytest.mark.parametrize('worker_index', [0, 1])
def test_multi_port_external_cross_worker_apis_have_real_global_ranks(worker_index):
    from gpustack.schemas.models import ModelInstanceSubordinateWorker

    backend, plan = _external_backend()
    backend._model.backend_parameters = ['-dpm', '--dp=4', '--tp=2']
    mi = backend._model_instance
    mi.gpu_indexes = [1, 3, 5, 7]
    mi.worker_ip = '10.0.0.7'
    mi.distributed_servers.subordinate_workers = [
        ModelInstanceSubordinateWorker(
            worker_id=8, worker_ip='10.0.0.8', gpu_indexes=[1, 3, 5, 7]
        )
    ]
    mi.named_ports['_vllm_external_api'] = PortBand(base=40000, count=4)
    mi.named_ports['_vllm_multi_port_external_supervisor'] = PortBand(base=40030)
    backend._worker.id = 7 + worker_index
    backend._worker.ip = f'10.0.0.{7 + worker_index}'
    manifest = backend._configure_multi_port_external_workload(
        plan, ['vllm', 'serve'], ['/models/moe', *backend._model.backend_parameters]
    )
    argv = plan.containers[0].execution.command
    assert argv[argv.index('--port') + 1] == str(40000 + 2 * worker_index)
    assert argv[argv.index('--data-parallel-address') + 1] == '10.0.0.7'
    assert argv[argv.index('--data-parallel-start-rank') + 1] == str(2 * worker_index)
    assert '--headless' not in argv
    assert [p.dp_rank for p in manifest.dp_rank_placements] == [
        2 * worker_index,
        2 * worker_index + 1,
    ]
    env = {e.name: e.value for e in plan.containers[0].envs}
    assert env['VLLM_DP_MASTER_PORT'] == '40020'
    assert env['VLLM_DP_MASTER_IP'] == '10.0.0.7'


@pytest.mark.parametrize('mode', ['external', 'hybrid', 'multi_port_external'])
@pytest.mark.parametrize(
    'parameters',
    [
        ['--ssl-keyfile=key.pem'],
        ['--ssl-certfile=cert.pem'],
        ['--uds', '/tmp/model-api.sock'],
        ['--uds=/tmp/model-api.sock'],
    ],
)
def test_managed_rank_http_contract_rejects_incompatible_listeners(mode, parameters):
    backend, plan = _external_backend()
    backend._model.backend_parameters[0] = {
        'external': '--data-parallel-external-lb',
        'hybrid': '--data-parallel-hybrid-lb',
        'multi_port_external': '--data-parallel-multi-port-external-lb',
    }[mode]
    configure = {
        'external': backend._configure_external_workload,
        'hybrid': backend._configure_hybrid_workload,
        'multi_port_external': backend._configure_multi_port_external_workload,
    }[mode]
    with pytest.raises(ValueError, match='routes and health checks.*HTTP'):
        configure(
            plan,
            ['vllm', 'serve'],
            ['/models/moe', *backend._model.backend_parameters, *parameters],
        )


@pytest.mark.parametrize('mode', ['external', 'hybrid', 'multi_port_external'])
@pytest.mark.parametrize('form', ['equal', 'space'])
@pytest.mark.parametrize(
    'value',
    [
        "You're helpful. {{ messages[0].content }}",
        'text --data-parallel-hybrid-lb --tp=8 --uds=/tmp/model.sock',
    ],
)
def test_managed_launch_preserves_template_argv(mode, form, value):
    backend, plan = _external_backend()
    parameters = [f'--data-parallel-{mode.replace("_", "-")}-lb', '--dp=2', '--tp=2']
    backend._model.backend_parameters = [
        *parameters,
        f'--chat-template={shlex.quote(value)}',
    ]
    backend._model_instance.gpu_indexes = [1, 3, 5, 7]
    backend._model_instance.named_ports['_vllm_external_api'] = PortBand(
        base=40000, count=1 if mode == 'hybrid' else 2
    )
    backend._model_instance.named_ports['_vllm_multi_port_external_supervisor'] = (
        PortBand(base=40030)
    )
    template = (
        [f'--chat-template={value}'] if form == 'equal' else ['--chat-template', value]
    )
    configure = {
        'external': backend._configure_external_workload,
        'hybrid': backend._configure_hybrid_workload,
        'multi_port_external': backend._configure_multi_port_external_workload,
    }[mode]
    configure(plan, ['vllm', 'serve'], ['/models/moe', *parameters, *template])
    container = plan.containers[0]
    if mode == 'external':
        tasks = json.loads(
            next(
                file.content
                for file in container.files
                if file.path.endswith('tasks.json')
            )
        )['tasks']
        commands = [task['argv'] for task in tasks]
    else:
        commands = [container.execution.command + (container.execution.args or [])]
    ranks = []
    for argv in commands:
        assert template[0] in argv
        if form == 'space':
            assert argv[argv.index('--chat-template') + 1] == value
        ranks.append(_assert_managed_serve_args(argv, mode, value))
    assert ranks == ([0, 1] if mode == 'external' else [0])


@pytest.mark.parametrize('parameter', ['-dpm', '--data-parallel-start-rank=0'])
def test_external_command_cannot_switch_to_another_load_balancing_mode(parameter):
    backend, plan = _external_backend()
    with pytest.raises(ValueError, match='selected External-LB mode'):
        backend._configure_external_workload(
            plan, ['vllm', 'serve'], ['/models/moe', parameter]
        )


def test_multi_port_external_custom_command_retains_supervisor_parameters():
    backend, plan = _external_backend()
    backend._model.backend_parameters[0] = '-dpm'
    mi = backend._model_instance
    mi.named_ports['_vllm_external_api'] = PortBand(base=40000, count=2)
    mi.named_ports['_vllm_multi_port_external_supervisor'] = PortBand(base=40030)
    manifest = backend._configure_multi_port_external_workload(
        plan,
        [
            'vllm',
            'serve',
            '/models/moe',
            *backend._model.backend_parameters,
            '--dp-supervisor-probe-interval-s=7',
        ],
        [],
    )
    assert len(manifest.dp_rank_placements) == 2
    assert '--dp-supervisor-probe-interval-s=7' in plan.containers[0].execution.command


@pytest.mark.asyncio
@pytest.mark.parametrize('role', ['prefill', 'decode'])
async def test_new_pd_external_member_builds_distinct_rank_plans(monkeypatch, role):
    from unittest.mock import AsyncMock, MagicMock
    from gpustack.schemas.models import (
        Model,
        ModelInstance,
        RoleSpec,
        DisaggregationSpec,
        role_effective_model,
    )
    from gpustack.server import controllers

    backend, plan = _external_backend()
    parameters = list(backend._model.backend_parameters)
    model = Model(
        id=1,
        name='pd',
        source='huggingface',
        huggingface_repo_id='org/moe',
        owner_principal_id=1,
        backend=BackendEnum.VLLM,
        backend_version='0.32.0',
        backend_parameters=['--tp=16'],
        disaggregation=DisaggregationSpec(mode='vllm-nixl'),
        roles=[
            RoleSpec(name=name, replicas=1, backend_parameters=parameters)
            for name in ['prefill', 'decode']
        ]
        + [RoleSpec(name='router', replicas=1)],
    )
    monkeypatch.setattr(
        controllers, 'get_draft_model_source', AsyncMock(return_value=None)
    )
    row = await controllers._build_instance_create(
        MagicMock(),
        model,
        next(r for r in model.roles if r.name == role),
        'g1',
        'digest',
    )
    assert row.distributed_servers.workloads == []
    mi = ModelInstance.model_validate(row.model_dump())
    mi.id, mi.worker_id, mi.worker_ip = 1, 7, '10.0.0.7'
    mi.restart_count = 3
    mi.gpu_indexes = [1, 3, 5, 7]
    mi.port, mi.ports = 40000, backend._model_instance.ports
    mi.named_ports = {
        **backend._model_instance.named_ports,
        'kv_side_channel': PortBand(base=40100, count=2),
    }
    backend._model_instance = mi
    backend._model_spec = model
    backend._model = role_effective_model(model, role)
    backend._model_path = '/models/moe'
    backend._pd_injection_resolved = False
    backend._pd_injection_cache = None
    backend._pd_template_variables = lambda: {'net_device': 'eth0'}
    manifest = backend._configure_external_workload(
        plan, ['vllm', 'serve'], ['/models/moe', *parameters]
    )
    tasks = json.loads(
        next(
            f.content
            for f in plan.containers[0].files
            if f.path == '/gpustack/tasks.json'
        )
    )['tasks']
    assert [p.api_port for p in manifest.dp_rank_placements] == [40000, 40001]
    for rank, task in enumerate(tasks):
        argv = task['argv']
        descriptor = json.loads(argv[argv.index('--kv-transfer-config') + 1])
        assert descriptor['engine_id'] == f'gpustack-1-r3-dp{rank}'
        assert descriptor['kv_role'] == (
            'kv_producer' if role == 'prefill' else 'kv_consumer'
        )
        assert task['env']['VLLM_NIXL_SIDE_CHANNEL_PORT'] == '40100'
    assert model.backend_parameters == ['--tp=16']
    assert backend._model.backend_parameters == parameters


@pytest.mark.parametrize(
    'flag', ['--kv-transfer-config', '--kv-transfer-config=', '--kv_transfer_config=']
)
def test_pd_rank_final_user_kv_json_and_generated_files_are_isolated(flag):
    from gpustack.worker.pd_injection import PDInjection

    backend, plan = _external_backend()
    backend._model_instance.role = 'prefill'
    backend._model.env = {}
    backend._template_variables = lambda **kwargs: kwargs
    backend._pd_injection = lambda **kwargs: PDInjection(
        env={'PD_CONFIG': '/etc/pd.json'},
        files={'/etc/pd.json': json.dumps({'rank': kwargs['dp_rank']})},
    )
    descriptor = {
        'kv_connector': 'MultiConnector',
        'engine_id': 'user-engine',
        'kv_connector_extra_config': {
            'connectors': [
                {'kv_connector': 'NixlConnector', 'engine_id': 'user-child'},
                {'kv_connector': 'LMCacheConnectorV1'},
            ]
        },
    }
    encoded = json.dumps(descriptor)
    user_args = [flag + encoded] if flag.endswith('=') else [flag, encoded]
    backend._configure_external_workload(
        plan, ['vllm', 'serve'], ['/models/moe', *user_args]
    )
    files = {f.path: f.content for f in plan.containers[0].files}
    tasks = json.loads(files['/gpustack/tasks.json'])['tasks']
    for rank, task in enumerate(tasks):
        index = next(
            i
            for i, token in enumerate(task['argv'])
            if token.split('=', 1)[0].replace('_', '-') == '--kv-transfer-config'
        )
        token = task['argv'][index]
        raw = token.split('=', 1)[1] if '=' in token else task['argv'][index + 1]
        actual = json.loads(raw)
        assert actual['engine_id'] == f'gpustack-1-r3-dp{rank}'
        assert all(
            'engine_id' not in child
            for child in actual['kv_connector_extra_config']['connectors']
        )
        config_path = task['env']['PD_CONFIG']
        assert config_path == f'/gpustack/pd/dp{rank}/etc/pd.json'
        assert json.loads(files[config_path]) == {'rank': rank}
    assert json.loads(encoded) == descriptor


@pytest.mark.parametrize('pd_role', [None, 'prefill', 'decode'])
def test_external_dp1_dense_stays_one_complete_engine(pd_role):
    backend, plan = _external_backend(dp=1)
    backend._get_pretrained_config = lambda: types.SimpleNamespace(hidden_size=4096)
    if pd_role:
        from gpustack.worker.pd_injection import PDInjection

        backend._model_instance.role = pd_role
        backend._model.env = {}
        backend._template_variables = lambda **kwargs: kwargs
        backend._pd_injection = lambda **kwargs: PDInjection(
            args=['--kv-transfer-config', json.dumps({'kv_connector': 'NixlConnector'})]
        )
    manifest = backend._configure_external_workload(
        plan, ['vllm', 'serve'], ['/models/dense']
    )
    assert len(manifest.dp_rank_placements) == 1
    assert manifest.dp_rank_placements[0].gpu_indexes == [1, 3]


def test_managed_pd_dense_tp_across_workers_keeps_one_engine_identity():
    from gpustack.schemas.models import ModelInstanceSubordinateWorker
    from gpustack.worker.pd_injection import PDInjection

    identities = []
    for worker_index in (0, 1):
        backend, plan = _external_backend(dp=1)
        backend._model.backend_parameters = [
            '--data-parallel-external-lb',
            '--dp=1',
            '--tp=4',
        ]
        backend._get_pretrained_config = lambda: types.SimpleNamespace(hidden_size=4096)
        backend._model.env = {}
        backend._template_variables = lambda **kwargs: kwargs
        backend._pd_injection = lambda **kwargs: PDInjection(
            args=['--kv-transfer-config', '{"kv_connector":"NixlConnector"}']
        )
        mi = backend._model_instance
        mi.role, mi.worker_ip, mi.gpu_indexes = 'prefill', '10.0.0.7', [1, 3]
        mi.distributed_servers.subordinate_workers = [
            ModelInstanceSubordinateWorker(
                worker_id=8, worker_ip='10.0.0.8', gpu_indexes=[1, 3]
            )
        ]
        mi.named_ports['_vllm_external_store'] = PortBand(base=40100, count=1)
        backend._worker.id = 7 + worker_index
        backend._worker.ip = f'10.0.0.{7 + worker_index}'
        manifest = backend._configure_external_workload(
            plan, ['vllm', 'serve'], ['/models/dense']
        )
        tasks = json.loads(
            next(
                f.content
                for f in plan.containers[0].files
                if f.path == '/gpustack/tasks.json'
            )
        )['tasks']
        assert len(tasks) == 1
        argv = tasks[0]['argv']
        identities.append(
            json.loads(argv[argv.index('--kv-transfer-config') + 1])['engine_id']
        )
        placement = manifest.dp_rank_placements[0]
        assert placement.node_rank == worker_index
        assert placement.api_port == (None if worker_index else 40000)
        assert ('--headless' in argv) is bool(worker_index)
    assert identities == ['gpustack-1-r3-dp0'] * 2


def _managed_pd_backend_case(mode, env=None, *, hybrid=False):
    from gpustack.schemas.models import (
        Model,
        RoleSpec,
        DisaggregationSpec,
        role_effective_model,
    )

    backend, plan = _external_backend(
        vendor='Huawei' if mode == 'vllm-ascend-mooncake' else 'NVIDIA'
    )
    parameters = list(backend._model.backend_parameters)
    if hybrid:
        parameters[0] = '--data-parallel-hybrid-lb'
        backend._model_instance.named_ports['_vllm_external_api'] = PortBand(base=40000)
    model = Model(
        id=1,
        name='pd',
        source='huggingface',
        huggingface_repo_id='org/moe',
        owner_principal_id=1,
        backend=BackendEnum.VLLM,
        env=env or {},
        disaggregation=DisaggregationSpec(mode=mode),
        roles=[
            RoleSpec(name=name, backend_parameters=parameters)
            for name in ['prefill', 'decode']
        ],
    )
    backend._model_spec = model
    backend._model = role_effective_model(model, 'prefill')
    backend._model_instance.role, backend._model_instance.gpu_indexes = 'prefill', [
        1,
        3,
        5,
        7,
    ]
    backend._model_instance.named_ports.update(
        {
            'kv_side_channel': PortBand(base=40100, count=2),
            'kv_port': PortBand(base=40200, count=4),
        }
    )
    backend._model_path = '/models/moe'
    backend._pd_injection_resolved, backend._pd_injection_cache = False, None
    backend._pd_template_variables = lambda: {'net_device': 'eth0'}
    return backend, plan


@pytest.mark.parametrize('hybrid', [False, True])
@pytest.mark.parametrize(
    'mode,key,configured,rendered,expect_warning',
    [
        ('vllm-nixl', 'VLLM_NIXL_SIDE_CHANNEL_PORT', '49999', '49999', True),
        ('vllm-nixl', 'VLLM_NIXL_SIDE_CHANNEL_HOST', '10.99.0.1', '10.99.0.1', True),
        ('vllm-ascend-mooncake', 'HCCL_IF_IP', '10.99.0.1', '10.99.0.1', True),
        (
            'vllm-nixl',
            'VLLM_NIXL_SIDE_CHANNEL_PORT',
            '{{ports.kv_side_channel}}',
            '40100',
            False,
        ),
        ('vllm-ascend-mooncake', 'HCCL_IF_IP', '{{worker_ip}}', '10.0.0.7', False),
    ],
)
def test_managed_pd_uses_explicit_endpoint_env_values(
    mode, key, configured, rendered, expect_warning, hybrid, caplog
):
    backend, plan = _managed_pd_backend_case(mode, {key: configured}, hybrid=hybrid)
    configure = (
        backend._configure_hybrid_workload
        if hybrid
        else backend._configure_external_workload
    )
    configure(plan, ['vllm', 'serve'], ['/models/moe'])
    assert (key in caplog.text) == expect_warning
    if hybrid:
        assert {env.name: env.value for env in plan.containers[0].envs}[key] == rendered
        return
    tasks = json.loads(
        next(
            f.content for f in plan.containers[0].files if f.path.endswith('tasks.json')
        )
    )['tasks']
    assert tasks
    assert all(task['env'][key] == rendered for task in tasks)


@pytest.mark.parametrize('port', [None, 40200, 49999])
def test_managed_ascend_final_kv_json_uses_reserved_port(port):
    backend, plan = _managed_pd_backend_case(
        'vllm-ascend-mooncake', {'HCCL_SOCKET_IFNAME': 'bond0'}
    )
    descriptor = {'kv_connector': 'MooncakeHybridConnector', 'kv_role': 'kv_producer'}
    if port is not None:
        descriptor['kv_port'] = port
    args = ['/models/moe', '--kv-transfer-config', json.dumps(descriptor)]
    if port == 49999:
        with pytest.raises(ValueError, match='reserved connector'):
            backend._configure_external_workload(plan, ['vllm', 'serve'], args)
        return
    backend._configure_external_workload(plan, ['vllm', 'serve'], args)
    tasks = json.loads(
        next(
            f.content for f in plan.containers[0].files if f.path.endswith('tasks.json')
        )
    )['tasks']
    for task in tasks:
        argv = task['argv']
        assert (
            json.loads(argv[argv.index('--kv-transfer-config') + 1])['kv_port'] == 40200
        )
        assert task['env']['HCCL_SOCKET_IFNAME'] == 'bond0'


@pytest.mark.parametrize(
    'parameters,expected',
    [
        (['--dp-size=4'], True),
        (['--enable-dp-attention', '--dp', '2'], True),
        (['--ep-size', '8'], False),
        (['--ep-size', '8', '--dp-size', '2'], True),
        (['--enable-dp-attention', '--dp-size', '1'], False),
        (['--tp', '8'], False),
        (['--dp-size=1'], False),
        (['--policy=random'], False),
        (['--dp=4', '--data-parallel-size=1'], False),
    ],
)
def test_sglang_smg_mode_uses_effective_parallelism(parameters, expected):
    from gpustack.utils.model_instance_workers import sglang_smg_mode

    model = new_model(
        1,
        'sg',
        huggingface_repo_id='org/sg',
        backend='SGLang',
        backend_parameters=parameters,
    )
    assert sglang_smg_mode(model) is expected
    model.disaggregation = True
    assert not sglang_smg_mode(model)


@pytest.mark.parametrize(
    'parameters,expected,policy',
    [
        (['--dp=4'], ['--dp=4'], 'cache_aware'),
        (
            ['--policy=random', '--policy round_robin', '--dp=4'],
            ['--dp=4'],
            'round_robin',
        ),
        (
            [
                '--schedule-policy=lpm',
                '--load-balance-method=auto',
                '--policy',
                'manual',
            ],
            ['--schedule-policy=lpm', '--load-balance-method=auto'],
            'manual',
        ),
    ],
)
@pytest.mark.parametrize('router_version', [None, '0.3.2', '0.3.2+v0.1.0.ppu2.2.0'])
def test_sglang_smg_policy_is_native_and_nonmutating(
    parameters, expected, policy, router_version
):
    from gpustack.worker.backends.sglang import split_sglang_smg_parameters

    original = list(parameters)
    engine, routing = split_sglang_smg_parameters(parameters, router_version)
    assert engine == expected
    assert routing.policy == policy
    assert routing.rank_policy is None
    assert parameters == original


@pytest.mark.parametrize('tokenized', [False, True])
@pytest.mark.parametrize(
    'value',
    [
        '/models/chat templates/template.jinja',
        "/models/worker's templates/template.jinja",
        'text --policy=random --host=wrong',
    ],
)
def test_sglang_policy_preserves_opaque_values(value, tokenized):
    from gpustack.worker.backends.sglang import split_sglang_smg_parameters

    native = f'--chat-template={value}'
    parameters = [
        '--dp=4',
        '--policy=manual',
        native if tokenized else f'--chat-template={shlex.quote(value)}',
    ]
    original = list(parameters)
    kwargs = {'tokenized': True} if tokenized else {}
    engine, routing = split_sglang_smg_parameters(parameters, '0.3.2', **kwargs)
    assert engine == ['--dp=4', native]
    assert routing.policy == 'manual'
    assert parameters == original


@pytest.mark.parametrize(
    'parameters,router_version',
    [
        (['--policy'], '0.3.2'),
        (['--policy='], '0.3.2'),
        (['--policy', '--dp=4'], '0.3.2'),
        (['--policy=consistent_hashing'], '0.3.2'),
        (['--policy=consistent_hashing'], None),
        ([], '0.5.0'),
        ([], '0.3.2rc1'),
        ([], '0.3.2.post1'),
        ([], 'unknown'),
        ([], ''),
    ],
)
def test_sglang_smg_policy_rejects_invalid_policy_or_router_version(
    parameters, router_version
):
    from gpustack.worker.backends.sglang import split_sglang_smg_parameters

    with pytest.raises(ValueError):
        split_sglang_smg_parameters(parameters, router_version)


@pytest.mark.parametrize(
    'dependencies,expected,error',
    [
        (None, None, None),
        ({'sglang-router': '0.3.2'}, '0.3.2', None),
        ({'sglang-router': '0.3.2+v0.1.0.ppu2.2.0'}, '0.3.2', None),
        ({}, None, 'does not include sglang-router'),
        ({'sglang': '0.5.23'}, None, 'does not include sglang-router'),
        ({'sglang': '1.0.0', 'torch': '2.14.1+cu130'}, '0.1.0', None),
        ({'sglang': '1.0.0+cu130', 'sglang-router': '0.3.2'}, '0.1.0', None),
        ({'sglang': '1.0.0', 'sgl-router': '0.1.0'}, '0.1.0', None),
        (
            {'sglang': '1.0.0', 'sgl-router': '0.2.0'},
            None,
            "declares '0.2.0'",
        ),
        ({'sglang-router': None}, None, 'does not include sglang-router'),
        ({'sglang-router': '0.1.0'}, None, "declares '0.1.0'"),
        ({'sglang-router': '0.5.0'}, None, "declares '0.5.0'"),
        ({'sglang-router': '0.3.2rc1'}, None, "declares '0.3.2rc1'"),
    ],
)
def test_resolve_sglang_smg_router_version_handles_probed_and_unprobed_metadata(
    dependencies, expected, error
):
    from gpustack.worker.backends.sglang import resolve_sglang_smg_router_version

    if error is not None:
        with pytest.raises(ValueError, match=error):
            resolve_sglang_smg_router_version(dependencies)
    else:
        assert resolve_sglang_smg_router_version(dependencies) == expected


def test_resolved_image_capabilities_follow_selected_runner_and_reset(monkeypatch):
    import gpustack.worker.backends.base as base_module

    runner = _make_versioned_runner('13.0', 'selected-image')
    runner.variants[0].services[0].versions[0].platforms[0].dependencies = {
        'sglang-router': '0.3.2'
    }
    monkeypatch.setattr(
        base_module,
        'merged_backend_runners',
        lambda *_, **__: [types.SimpleNamespace(versions=[runner])],
    )
    server = SGLangServer.__new__(SGLangServer)
    server._model = types.SimpleNamespace(
        image_name=None, backend='sglang', backend_version=None
    )
    server.inference_backend = None
    server._get_device_info = lambda: ('cuda', '13.0', None)
    server._fetch_runner_overrides = lambda: []
    assert server._resolve_image()[0] == 'selected-image'
    assert server._resolved_image_dependencies == {'sglang-router': '0.3.2'}
    server._model.image_name = 'custom-image'
    assert server._resolve_image()[0] == 'custom-image'
    assert server._resolved_image_dependencies is None


@pytest.mark.parametrize(
    'version,parameters',
    [
        (None, ['--dp=4', '--policy=random']),
        ('1.0.0', ['--dp-rank-policy=round_robin']),
        (None, ['--dp-rank-policy=least_in_flight']),
    ],
)
def test_ordinary_sglang_legacy_launcher_does_not_forward_smg_policy(
    version, parameters
):
    server = SGLangServer.__new__(SGLangServer)
    server._model = new_model(
        1,
        'sg',
        huggingface_repo_id='org/sg',
        backend='SGLang',
        backend_version=version,
        backend_parameters=parameters,
    )
    server._model_instance = new_model_instance(1, 'sg', model_id=1, worker_id=1)
    with pytest.raises(ValueError, match='paired SMG'):
        server._start()


def _managed_sglang_backend(worker_id=1):
    from unittest.mock import MagicMock

    backend = SGLangServer.__new__(SGLangServer)
    backend._model = new_model(
        1,
        'sg',
        huggingface_repo_id='org/sg',
        backend='SGLang',
        backend_parameters=['--dp=4', '--policy=manual'],
    )
    backend._model_instance = new_model_instance(1, 'sg', model_id=1, worker_id=1)
    backend._model_instance.worker_ip = '10.0.0.1'
    backend._model_instance.restart_count = 3
    backend._model_instance.port = 40000
    backend._model_instance.ports = [40000, 40001, 40002, 40003]
    backend._model_instance.named_ports = {
        '_sglang_engine_api': PortBand(base=40000),
        '_sglang_connecting': PortBand(base=40001),
        '_sglang_smg_api': PortBand(base=40002),
        '_sglang_smg_metrics': PortBand(base=40003),
    }
    backend._model_instance.distributed_servers = DistributedServers(workloads=[])
    if worker_id != 1:
        backend._model_instance.distributed_servers.subordinate_workers = [
            ModelInstanceSubordinateWorker(
                worker_id=worker_id, worker_ip='10.0.0.2', gpu_indexes=[0]
            )
        ]
    backend._worker = types.SimpleNamespace(id=worker_id, ip=f'10.0.0.{worker_id}')
    backend._smg_router_version = '0.3.2'
    backend._get_configured_resources = lambda: {'nvidia.com/gpu': '0'}
    backend._get_configured_mounts = lambda: []
    backend._get_configured_ports = lambda: []
    backend._get_container_env_config = lambda env: types.SimpleNamespace(
        user=0, group=0, shm_size_gib=1
    )
    backend._host_ipc_enabled = lambda: False
    backend._transform_workload_plan = lambda plan, **kwargs: plan
    backend._workload_plan_callback = MagicMock()
    return backend


@pytest.mark.parametrize('worker_id,count', [(1, 2), (2, 1)])
@pytest.mark.parametrize('independent', [False, True])
def test_managed_sglang_prepares_engine_and_primary_cpu_smg(
    monkeypatch, worker_id, count, independent
):
    from gpustack.schemas.models import ROUTER_DEFAULT_CPU, ROUTER_DEFAULT_MEMORY

    backend = _managed_sglang_backend(worker_id)
    if independent:
        backend._model.backend = 'vendor-sglang'
        backend._backend_family = BackendEnum.SGLANG
    monkeypatch.setattr(
        'gpustack.worker.backends.sglang.create_workload',
        lambda *args: pytest.fail('preparer created runtime'),
    )
    backend._create_workload(
        backend._model_instance.get_deployment_metadata(worker_id),
        ['sglang', 'serve'],
        None,
        ['--dp=4', '--port=40000'],
        {'CUDA_VISIBLE_DEVICES': '0', 'NCCL_DEBUG': 'INFO'},
        'same-engine-image',
    )
    manifests, plans = backend._workload_plan_callback.call_args.args
    assert len(plans) == len(manifests) == count
    assert manifests[0].component.kind == 'sglang_engine'
    assert manifests[0].component.api_port == (40000 if worker_id == 1 else None)
    assert manifests[0].component.dp_size == (4 if worker_id == 1 else None)
    assert not manifests[0].dp_rank_placements
    assert plans[0].containers[0].resources == {'nvidia.com/gpu': '0'}
    assert manifests[0].component.image == 'same-engine-image'
    assert manifests[0].component.router_version == '0.3.2'

    assert '--policy' not in ' '.join(
        [
            *(plans[0].containers[0].execution.command or []),
            *(plans[0].containers[0].execution.args or []),
        ]
    )
    if worker_id == 1:
        smg = plans[1].containers[0]
        assert smg.image == 'same-engine-image'
        assert smg.resources == {
            'cpu': ROUTER_DEFAULT_CPU,
            'memory': ROUTER_DEFAULT_MEMORY,
        }
        assert [(env.name, env.value) for env in smg.envs] == [
            ('TORCH_DEVICE_BACKEND_AUTOLOAD', '0'),
            ('ASCEND_VISIBLE_DEVICES', 'void'),
            ('NVIDIA_VISIBLE_DEVICES', 'void'),
        ]
        assert not smg.mounts
        assert not plans[1].instance_type and not plans[1].host_ipc
        argv = [*(smg.execution.command or []), *smg.execution.args]
        assert argv[:3] == ['python3', '-m', 'sglang_router.launch_router']
        assert argv[argv.index('--worker-urls') + 1] == 'http://10.0.0.1:40000'
        assert argv[argv.index('--policy') + 1] == 'manual'
        assert '--dp-aware' in argv
        assert {port.internal for port in smg.ports} == {40002, 40003}
        assert not {40002, 40003} & {
            port.internal for port in plans[0].containers[0].ports
        }
    assert pickle.loads(pickle.dumps((manifests, plans)))[0] == manifests


@pytest.mark.parametrize('router_version', ['unknown', '0.5.0'])
def test_managed_sglang_preparation_rejects_unsupported_router_version(
    monkeypatch, router_version
):
    backend = _managed_sglang_backend()
    backend._model.backend = 'vendor-sglang'
    backend._backend_family = BackendEnum.SGLANG
    backend._smg_router_version = router_version
    monkeypatch.setattr(
        'gpustack.worker.backends.sglang.create_workload',
        lambda *args: pytest.fail('preparer created runtime'),
    )
    with pytest.raises(ValueError, match='SGLang SMG requires sglang-router 0.3.2'):
        backend._create_workload(
            backend._model_instance.get_deployment_metadata(1),
            ['sglang', 'serve'],
            None,
            [],
            {},
            'unknown-image',
        )
    backend._workload_plan_callback.assert_not_called()


def test_managed_sglang_starts_dpa_with_custom_image_without_metadata(
    config, monkeypatch
):
    backend = _managed_sglang_backend()
    backend._model.image_name = 'vendor/sglang:ppu'
    backend._model.backend_parameters = ['--enable-dp-attention', '--dp-size=8']
    backend._model_spec = backend._model
    backend._model_path = '/models/sg'
    backend._config = config
    backend._fallback_registry = None
    backend.inference_backend = None
    mi = backend._model_instance
    mi.named_ports.update(
        _sglang_connecting=PortBand(base=40001, count=14),
        _sglang_smg_api=PortBand(base=40015),
        _sglang_smg_metrics=PortBand(base=40016),
    )
    mi.ports = list(range(40000, 40017))
    backend._get_configured_env = lambda **kwargs: {}
    backend._get_serving_command_script = lambda env: None
    backend._derive_max_model_len = lambda: None
    backend._get_model_architecture = lambda: []
    backend._get_selected_gpu_devices = lambda: []
    backend._update_model_instance = lambda *args, **kwargs: None
    monkeypatch.setattr(
        'gpustack.worker.backends.sglang.create_workload',
        lambda *args: pytest.fail('preparer created runtime'),
    )

    backend._start()

    (engine, _), (engine_plan, router_plan) = (
        backend._workload_plan_callback.call_args.args
    )
    assert engine.component.dp_size == 8
    assert engine.component.image == 'vendor/sglang:ppu'
    assert engine.component.router_version is None
    argv = engine_plan.containers[0].execution.command
    assert '--enable-dp-attention' in argv
    assert '--dp-size=8' in argv
    assert router_plan.containers[0].image == engine.component.image
    assert '--dp-aware' in router_plan.containers[0].execution.args


def _sglang_launch_backend(config, monkeypatch):
    backend = _managed_sglang_backend()
    backend._model.image_name = None
    backend._model_spec = backend._model
    backend._model_path = '/models/sg'
    backend._config = config
    backend._fallback_registry = None
    backend.inference_backend = None
    backend._get_configured_env = lambda **kwargs: {}
    backend._get_serving_command_script = lambda env: None
    backend._derive_max_model_len = lambda: None
    backend._get_model_architecture = lambda: []
    backend._get_selected_gpu_devices = lambda: []
    backend._update_model_instance = lambda *args, **kwargs: None

    monkeypatch.setattr(
        'gpustack.worker.backends.sglang.create_workload',
        lambda *args: pytest.fail('preparer created runtime'),
    )
    return backend


@pytest.mark.parametrize(
    'version,router_version,command,policy',
    [
        ('1.0.0', '0.1.0', ['sgl-router'], 'least_in_flight'),
        (
            '0.5.23',
            '0.3.2',
            ['python3', '-m', 'sglang_router.launch_router'],
            'cache_aware',
        ),
    ],
)
def test_explicit_sglang_runner_uses_catalog_router(
    config, monkeypatch, version, router_version, command, policy
):
    from gpustack.utils.model_ports import model_port_requests

    backend = _sglang_launch_backend(config, monkeypatch)
    image = f'gpustack/runner:cuda13.0-sglang{version}'
    model = backend._model
    model.image_name = image
    model.backend_version = None
    model.backend_parameters = ['--dp-size=2', f'--policy={policy}']
    mi = backend._model_instance
    requests = model_port_requests(model, None, [2])
    mi.named_ports = {name: mi.named_ports[name] for name, _, _ in requests}
    mi.ports = [band.base for band in mi.named_ports.values()]
    assert ('_sglang_smg_metrics' in mi.named_ports) == (version == '0.5.23')

    backend._start()

    (engine, smg), (_, plan) = backend._workload_plan_callback.call_args.args
    assert engine.component.router_version == router_version
    assert smg.component.metrics_port == (40003 if version == '0.5.23' else None)
    assert (
        plan.containers[0].image == engine.component.image == model.image_name == image
    )
    assert plan.containers[0].execution.command == command
    assert policy in plan.containers[0].execution.args
    assert model.backend_version is None
    assert model.backend_parameters == ['--dp-size=2', f'--policy={policy}']


@pytest.mark.asyncio
@pytest.mark.parametrize('explicit_image', [True, False])
@pytest.mark.parametrize('command_ranks', [True, False])
async def test_independent_sglang_uses_selected_runner_for_routing(
    config, monkeypatch, explicit_image, command_ranks
):
    from unittest.mock import AsyncMock
    from gpustack.routes.models import _validate_sglang_smg_policy
    from gpustack.scheduler import evaluator
    from gpustack.utils import network
    from gpustack.worker.serve_manager import ServeManager
    from tests.server.test_sync_replicas_roles import _run as sync_replicas

    backend = _sglang_launch_backend(config, monkeypatch)
    model, mi = backend._model, backend._model_instance
    model.backend, model.backend_version = 'vendor-sglang', 'release'
    image = 'gpustack/runner:cuda13.0-sglang1.0.0'
    model.image_name = image if explicit_image else None
    model.backend_parameters = ['--dp-rank-policy=round_robin']
    if not command_ranks:
        model.backend_parameters.append('--dp-size=2')
    definition = InferenceBackend(
        backend_name=model.backend,
        backend_family=BackendEnum.SGLANG,
        version_configs=VersionConfigDict(
            root={
                'release': VersionConfig(
                    image_name='private/other' if explicit_image else image,
                    run_command='--model-path {{model_path}}'
                    + (' --dp-size=2' if command_ranks else ''),
                )
            }
        ),
    )
    monkeypatch.setattr(
        evaluator, 'load_backend_definition', AsyncMock(return_value=definition)
    )
    monkeypatch.setattr(network, 'is_port_available', lambda *args, **kwargs: True)
    backend.inference_backend = definition
    backend._backend_family = BackendEnum.SGLANG
    session = AsyncMock()
    template = await evaluator._load_launch_template(session, model)
    _validate_sglang_smg_policy(
        model, backend_family=BackendEnum.SGLANG, launch_template=template
    )
    [replica] = (await sync_replicas(model, [])).created
    mi.distributed_servers = replica.distributed_servers
    assert mi.distributed_servers.sglang_routing_plan.router == 'native'
    mi.gpu_indexes = [0, 1]
    ServeManager._select_sglang_ports(mi, model, set(), '40000-40063')
    assert '_sglang_smg_metrics' not in mi.named_ports
    backend._start()
    (engine, _), (_, router) = backend._workload_plan_callback.call_args.args
    assert engine.component.dp_size == 2 and engine.component.router_version == '0.1.0'
    assert router.containers[0].execution.command == ['sgl-router']
    assert router.containers[0].image == image
    assert model.backend == 'vendor-sglang' and model.backend_version == 'release'
    assert model.image_name == (image if explicit_image else None)


def test_explicit_sglang_runner_requires_consistent_platform_metadata(monkeypatch):
    from gpustack.utils import model_instance_workers as workers

    model = _managed_sglang_backend()._model
    model.image_name = 'vendor/sglang:latest'
    rows = [
        types.SimpleNamespace(
            docker_image=model.image_name, service_version='1.0.0', dependencies=deps
        )
        for deps in (None, {})
    ]
    monkeypatch.setattr(workers, 'list_runners', lambda **kw: rows)
    assert workers.explicit_sglang_runner(model) is None


def _probed_sglang_backend(config, monkeypatch, image, dependencies):
    backend = _sglang_launch_backend(config, monkeypatch)

    def _resolve_image(*_args, **_kwargs):
        backend._resolved_image_dependencies = dict(dependencies)
        return image, None

    backend._resolve_image = _resolve_image
    return backend


def _sglang_tokenizer_directory(tmp_path):
    model = tmp_path / 'model'
    model.mkdir()
    for name in ('tokenizer.json', 'tokenizer_config.json'):
        (model / name).write_text('{}')
        (model / name).chmod(0o600)
    return model


@pytest.mark.parametrize(
    'fault,reason',
    [
        ('missing', 'requires tokenizer.json'),
        ('auto_map', 'custom tokenizer code'),
        ('oversize', 'file limits'),
        ('link', 'regular tokenizer files'),
        ('asset_link', 'could not open tokenizer.json'),
    ],
)
def test_sglang_cache_checks_tokenizer_before_engine_handoff(
    config, monkeypatch, tmp_path, fault, reason
):
    from gpustack.utils.model_tokenizer import MAX_TOKENIZER_BYTES, TokenizerAssetError

    backend = _sglang_launch_backend(config, monkeypatch)
    backend._model.image_name = 'gpustack/runner:cuda13.0-sglang1.0.0'
    backend._model.backend_version = None
    backend._model.backend_parameters = ['--dp-size=2', '--policy=cache_aware']
    mi = backend._model_instance
    mi.named_ports['_sglang_kv_events'] = PortBand(base=40004, count=2)
    mi.ports.append(40004)
    directory = _sglang_tokenizer_directory(tmp_path)
    asset = directory / 'tokenizer.json'
    if fault == 'missing':
        asset.unlink()
    elif fault == 'auto_map':
        (directory / 'config.json').write_text('{"auto_map":{"AutoModel":"custom"}}')
    elif fault == 'oversize':
        with asset.open('wb') as stream:
            stream.truncate(MAX_TOKENIZER_BYTES + 1)
    elif fault == 'link':
        link = tmp_path / 'alias'
        link.symlink_to(directory, target_is_directory=True)
        directory = link
    else:
        asset.rename(tmp_path / 'blob')
        asset.symlink_to(tmp_path / 'blob')
    mi.resolved_path = backend._model_path = str(directory)
    with pytest.raises(TokenizerAssetError, match=reason):
        backend._start()
    backend._workload_plan_callback.assert_not_called()


@pytest.mark.parametrize('attention', [False, True])
@pytest.mark.parametrize(
    'policy,rank_policy,header',
    [
        ('cache_aware', None, None),
        ('cache_aware', 'least_tokens', None),
        ('session_aware', 'round_robin', 'session-id'),
        ('session_aware', 'least_tokens', None),
        (None, 'least_tokens', None),
    ],
)
def test_native_sglang_routing_launch(
    config, monkeypatch, tmp_path, attention, policy, rank_policy, header
):
    from gpustack.utils.model_ports import model_port_requests
    from gpustack.worker.tokenizer_assets import SGLANG_TOKENIZER_DIR

    backend = _sglang_launch_backend(config, monkeypatch)
    model, mi = backend._model, backend._model_instance
    if policy == 'cache_aware':
        backend._model_path = str(_sglang_tokenizer_directory(tmp_path))
    monkeypatch.setattr(backend._config, 'cache_dir', str(tmp_path / 'cache'))
    model.image_name = 'gpustack/runner:cuda13.0-sglang1.0.0'
    model.backend_version = None
    params = ['--tp=2', '--attn-dp-size=2'] if attention else ['--dp-size=2']
    if rank_policy:
        params.append(f'--dp-rank-policy={rank_policy}')
    if policy:
        params.append(f'--policy {policy}')
    if header:
        params.append(f'--session-id-header={header}')
    model.backend_parameters = list(params)
    mi.gpu_indexes = [0, 1]
    mi.named_ports = {}
    port = mi.port
    for name, count, _ in model_port_requests(model, None, [2]):
        mi.named_ports[name] = PortBand(base=port, count=count)
        port += count
    mi.ports = [band.base for band in mi.named_ports.values()]
    backend._start()
    assert not (tmp_path / 'cache' / '_tokenizers').exists()

    (engine, smg), (engine_plan, router_plan) = (
        backend._workload_plan_callback.call_args.args
    )
    assert model.backend_parameters == params
    assert engine.component.dp_size == 2 and smg.component.metrics_port is None
    container = engine_plan.containers[0]
    engine_argv = container.execution.command
    assert not any(
        arg.partition('=')[0]
        in {'--policy', '--dp-rank-policy', '--session-id-header', '--chat-routing'}
        for arg in engine_argv
    )
    router = router_plan.containers[0].execution.args
    assert router.count('--dp-aware') == router.count('--chat-routing') == 1
    assert router[router.index('--chat-routing') + 1] == 'reorg'
    assert router[router.index('--dp-rank-policy') + 1] == (
        rank_policy or 'least_in_flight'
    )
    if policy:
        assert router[router.index('--policy') + 1] == policy
    else:
        assert '--policy' not in router
    if header:
        assert router[router.index('--session-id-header') + 1] == header
    cache = policy == 'cache_aware'
    load = rank_policy == 'least_tokens'
    assert ('--no-tokenizer' in router) is not cache
    assert ('--disable-input-ids-forwarding' in router) is cache
    if cache:
        assert router[router.index('--tokenizer-path') + 1] == (
            f'{SGLANG_TOKENIZER_DIR}/tokenizer.json'
        )
    assert ('--kv-events-config' in engine_argv) is (cache or load)
    assert ('--load-publish-endpoint' in engine_argv) is load
    declared = {p.internal for p in container.ports}
    if cache or load:
        events = json.loads(engine_argv[engine_argv.index('--kv-events-config') + 1])
        base = mi.named_ports['_sglang_kv_events'].base
        assert events == {
            'publisher': 'zmq',
            'endpoint': f'tcp://127.0.0.1:{base}',
            'bind': True,
            'topic': '',
        }
        assert {base, base + 1} <= declared
    if load:
        base = mi.named_ports['_sglang_load'].base
        assert {base, base + 1} <= declared
        assert engine_argv[engine_argv.index('--load-publish-endpoint') + 1] == (
            f'tcp://*:{base}'
        )
    assert smg.component.api_port not in declared


@pytest.mark.parametrize('native', [True, False])
def test_sglang_auto_cache_uses_resolved_port_subset(
    config, monkeypatch, tmp_path, native
):
    version = '1.0.1' if native else '0.5.23'
    image = 'gpustack/runner:cuda13.4-sglang1.0.1' if native else 'legacy-image'
    deps = {'sglang': version} if native else {'sglang-router': '0.3.2'}
    backend = _probed_sglang_backend(config, monkeypatch, image, deps)
    if native:
        backend._model_path = str(_sglang_tokenizer_directory(tmp_path))
    monkeypatch.setattr(config, 'system_default_container_registry', 'mirror.example')
    backend._model.backend_version = None
    backend._model.backend_parameters = ['--dp-size=2', '--policy=cache_aware']
    mi = backend._model_instance
    mi.named_ports['_sglang_kv_events'] = PortBand(base=40004, count=2)
    mi.ports.append(40004)
    backend._start()

    (_, smg), (engine_plan, router_plan) = (
        backend._workload_plan_callback.call_args.args
    )
    engine = engine_plan.containers[0]
    assert engine.image == router_plan.containers[0].image == f'mirror.example/{image}'
    assert smg.component.metrics_port == (None if native else 40003)
    assert {p.internal for p in engine.ports} == (
        {40000, 40001, 40004, 40005} if native else {40000, 40001}
    )
    assert ('--kv-events-config' in engine.execution.command) is native
    assert ('--tokenizer-path' in router_plan.containers[0].execution.args) is native
    assert len(mi.named_ports) == 5


@pytest.mark.parametrize('override', ['--model=/other', '--model-path /other'])
def test_sglang_cache_routing_rejects_different_engine_model(
    config, monkeypatch, override
):
    backend = _sglang_launch_backend(config, monkeypatch)
    backend._model.image_name = 'gpustack/runner:cuda13.0-sglang1.0.0'
    backend._model.backend_version = None
    backend._model.backend_parameters = [
        '--dp-size=2',
        '--policy=cache_aware',
        override,
    ]
    mi = backend._model_instance
    mi.named_ports['_sglang_kv_events'] = PortBand(base=40004, count=2)
    mi.ports.append(40004)
    with pytest.raises(ValueError, match='deployment model path'):
        backend._start()
    backend._workload_plan_callback.assert_not_called()


@pytest.mark.parametrize(
    'image,version',
    [
        ('vendor/runner:cuda13.0-sglang1.0.0', '1.0.0'),
        ('gpustack/runner:cuda13.0-sglang1.0.0', '1.0.1'),
    ],
)
def test_sglang_load_routing_requires_matching_runner_evidence(
    config, monkeypatch, image, version
):
    backend = _probed_sglang_backend(
        config, monkeypatch, image, {'sglang': version, 'sgl-router': '0.1.0'}
    )
    backend._model.backend_parameters = ['--dp-size=2', '--dp-rank-policy=least_tokens']
    with pytest.raises(ValueError, match='least_tokens requires a known'):
        backend._start()
    backend._workload_plan_callback.assert_not_called()


@pytest.mark.parametrize('source', ['override', 'backend', 'auto'])
def test_unprobed_sglang_runner_uses_resolved_version_for_router(
    config, monkeypatch, caplog, source
):
    from unittest.mock import MagicMock
    from gpustack.schemas.runner_source import RunnerOverrideEntryPublic
    from gpustack.utils.model_ports import model_port_requests
    from gpustack.utils import platform

    image = 'registry.example/sglang:release'
    backend = _sglang_launch_backend(config, monkeypatch)
    backend._model.backend_version = None if source == 'auto' else '1.0.0'
    policy = (
        '--dp-rank-policy=round_robin' if source == 'auto' else '--policy=round_robin'
    )
    backend._model.backend_parameters = ['--dp-size=2', policy]
    backend._clientset = MagicMock()
    if source == 'backend':
        backend.inference_backend = InferenceBackend(
            backend_name='SGLang',
            version_configs=VersionConfigDict(
                root={'1.0.0': VersionConfig(image_name=image)}
            ),
        )
    else:
        row = RunnerOverrideEntryPublic(
            id=1,
            created_at=None,
            updated_at=None,
            backend='cuda',
            backend_version='13.0',
            service='sglang',
            service_version='1.0.0',
            docker_image=image,
            platform=platform.system_arch(),
        )
        backend._get_device_info = lambda: ('cuda', '13.0', None)
        backend._fetch_runner_overrides = lambda: [row]

    mi = backend._model_instance
    requests = model_port_requests(backend._model, None, [2])
    mi.named_ports = {name: mi.named_ports[name] for name, _, _ in requests}
    mi.ports = [band.base for band in mi.named_ports.values()]
    assert ('_sglang_smg_metrics' in mi.named_ports) == (source == 'auto')
    backend._start()
    assert backend._resolved_image_dependencies is None
    (engine, smg), (_, router) = backend._workload_plan_callback.call_args.args
    assert engine.component.router_version == '0.1.0'
    assert smg.component.metrics_port is None
    assert router.containers[0].image == image
    assert router.containers[0].execution.command == ['sgl-router']
    assert 'sgl-router' in caplog.text


@pytest.mark.parametrize(
    'image,dependencies,expected_router_version,error',
    [
        (
            'gpustack/runner:hggc13.0-sglang0.5.23',
            {
                'sglang': '0.5.23+v0.1.0.ppu2.2.1',
                'sglang-router': '0.3.2+v0.1.0.ppu2.2.0',
            },
            '0.3.2',
            None,
        ),
        (
            'gpustack/runner:cuda13.0-sglang0.5.23',
            {'sglang': '0.5.23'},
            None,
            'does not include sglang-router',
        ),
    ],
)
def test_managed_sglang_start_validates_probed_runner_router_metadata(
    config, monkeypatch, image, dependencies, expected_router_version, error
):
    backend = _probed_sglang_backend(config, monkeypatch, image, dependencies)
    backend._model.backend_parameters = ['--enable-dp-attention', '--dp-size=8']
    mi = backend._model_instance
    mi.named_ports.update(
        _sglang_connecting=PortBand(base=40001, count=14),
        _sglang_smg_api=PortBand(base=40015),
        _sglang_smg_metrics=PortBand(base=40016),
    )
    mi.ports = list(range(40000, 40017))

    if error is not None:
        with pytest.raises(ValueError, match=error):
            backend._start()
        backend._workload_plan_callback.assert_not_called()
        return

    backend._start()
    (engine, _), (_, router_plan) = backend._workload_plan_callback.call_args.args
    assert engine.component.image == image
    assert engine.component.router_version == expected_router_version
    assert router_plan.containers[0].image == image


@pytest.mark.parametrize(
    'version,parameters,policy',
    [
        ('1.0.0', ['--dp-size=2', '--policy=round_robin'], 'round_robin'),
        ('1.0.0', ['--dp-size=2', '--dp-rank-policy round_robin'], 'round_robin'),
        (None, ['--tp-size=2', '--attn-dp-size=2'], 'least_in_flight'),
    ],
)
@pytest.mark.parametrize('model_name', ['sg', '--host'])
def test_managed_sglang_starts_native_router_for_probed_runner(
    config, monkeypatch, version, parameters, policy, model_name
):
    image = 'gpustack/runner:cuda13.0-sglang1.0.0'
    backend = _probed_sglang_backend(config, monkeypatch, image, {'sglang': '1.0.0'})
    backend._model.backend_version = version
    backend._model.backend_parameters = parameters
    mi = backend._model_instance
    mi.model_name = backend._model.name = model_name
    if version is None:
        # An unpinned deployment may have reserved a separate metrics port.
        mi.named_ports.update(
            _sglang_connecting=PortBand(base=40001, count=14),
            _sglang_smg_api=PortBand(base=40015),
            _sglang_smg_metrics=PortBand(base=40016),
        )
        mi.ports = [40000, 40001, 40015, 40016]
    else:
        del mi.named_ports['_sglang_smg_metrics']
        mi.ports.remove(40003)
    backend._start()
    (engine, smg), (engine_plan, router_plan) = (
        backend._workload_plan_callback.call_args.args
    )
    assert engine.component.dp_size == 2
    assert engine.component.router_version == '0.1.0'
    assert smg.component.metrics_port is None
    engine_args = engine_plan.containers[0].execution.command
    assert not any(
        arg.partition('=')[0] in ('--policy', '--dp-rank-policy') for arg in engine_args
    )
    router = router_plan.containers[0]
    assert router.image == engine.component.image == image
    assert not router.mounts and set(router.resources) == {'cpu', 'memory'}
    assert [port.internal for port in router.ports] == [smg.component.api_port]
    assert router.execution.command == ['sgl-router']
    argv = router.execution.args
    assert f'--model-id={model_name}' in argv
    assert argv.count('--host') == 1
    if model_name.startswith('-'):
        assert f'--served-model-name={model_name}' in engine_args
        assert engine_args.count('--host') == 1
    assert argv[argv.index('--worker-urls') + 1] == 'http://10.0.0.1:40000'
    assert argv[argv.index('--port') + 1] == str(smg.component.api_port)
    assert argv[argv.index('--dp-rank-policy') + 1] == policy
    assert '--dp-aware' in argv and '--no-tokenizer' in argv
    assert not {'--prometheus-port', '--prometheus-host', '--policy'} & set(argv)


@pytest.mark.parametrize(
    'dependencies,policy,error',
    [
        ({'sglang': '1.0.0'}, '--policy=cache_aware', 'cache_aware'),
        ({'sglang-router': '0.3.2'}, '--dp-rank-policy=round_robin', 'dp-rank-policy'),
        ({'sglang-router': '0.3.2'}, '--policy=least_in_flight', 'least_in_flight'),
    ],
)
def test_managed_sglang_auto_rechecks_selected_router_policy(
    config, monkeypatch, dependencies, policy, error
):
    backend = _probed_sglang_backend(config, monkeypatch, 'runner:sglang', dependencies)
    backend._model.backend_parameters = ['--dp-size=2', policy]
    with pytest.raises(ValueError, match=error):
        backend._start()
    backend._workload_plan_callback.assert_not_called()


@pytest.mark.parametrize("mode", ["strict", "warn"])
@pytest.mark.parametrize(
    "gpus,entrypoint,extra,invalid",
    [
        ([0], [], [], True),
        ([0, 1], ["--attn-cp-size=2"], [], True),
        (
            [0, 1],
            ["--enable-prefill-cp", "--cp-strategy=interleave"],
            ["--tp=2", "--attn-cp-size=4"],
            False,
        ),
    ],
)
def test_sglang_auto_checks_attention_after_tp_injection(
    config, monkeypatch, mode, caplog, gpus, entrypoint, extra, invalid
):
    from gpustack.validation.scheduler import EngineValidation

    backend = _sglang_launch_backend(config, monkeypatch)
    backend._model.backend_version = None
    backend._model.backend_parameters = ["--attn-dp-size=2", *extra]
    backend._get_configured_entrypoint = lambda args: [*args, *entrypoint]
    mi = backend._model_instance
    mi.gpu_indexes = gpus
    mi.scheduler_validation_result = EngineValidation(mode=mode)
    mi.named_ports.update(
        _sglang_connecting=PortBand(base=40001, count=14),
        _sglang_smg_api=PortBand(base=40015),
        _sglang_smg_metrics=PortBand(base=40016),
    )
    mi.ports = [40000, 40001, 40015, 40016]

    def resolve_image():
        backend._model.backend_version = "1.0.0"
        backend._resolved_image_dependencies = {"sglang": "1.0.0"}
        return "runner:sglang"

    backend._get_configured_image = resolve_image
    if invalid and mode == "strict":
        with pytest.raises(ValueError, match="must be divisible"):
            backend._start()
        backend._workload_plan_callback.assert_not_called()
    else:
        backend._start()
        assert ("must be divisible" in caplog.text) == invalid
        backend._workload_plan_callback.assert_called_once()


@pytest.mark.parametrize(
    "source",
    ["parameters", "command", "version_command", "version_entry", "default_entry"],
)
@pytest.mark.parametrize("mode", ["strict", "warn"])
def test_sglang_auto_checks_removed_flag_before_launch(
    config, monkeypatch, caplog, source, mode
):
    from unittest.mock import MagicMock
    from gpustack.validation.scheduler import EngineValidation

    flag = "--enable-dp-attention"
    backend = _sglang_launch_backend(config, monkeypatch)
    model = backend._model
    model.backend_version = None
    model.backend_parameters = [flag] if source == "parameters" else []
    model.run_command = flag if source == "command" else None
    entrypoint = f"sglang serve {flag}"
    version = VersionConfig(
        run_command=flag if source == "version_command" else None,
        entrypoint=entrypoint if source == "version_entry" else None,
    )
    backend.inference_backend = InferenceBackend(
        backend_name=BackendEnum.SGLANG,
        is_built_in=True,
        default_entrypoint=entrypoint if source == "default_entry" else None,
        version_configs=VersionConfigDict(root={"1.0.0": version}),
    )
    mi = backend._model_instance
    mi.distributed_servers = None
    mi.gpu_indexes = [0]
    mi.named_ports = None
    mi.ports = [mi.port]
    mi.scheduler_validation_result = EngineValidation(mode=mode)
    backend._resolve_image = lambda *args: ("runner:sglang", "1.0.0")
    backend._clientset = MagicMock()
    backend._create_workload = MagicMock()
    if mode == "strict":
        with pytest.raises(ValueError, match=flag):
            backend._start()
        backend._create_workload.assert_not_called()
    else:
        backend._start()
        assert flag in caplog.text
        launch = backend._create_workload.call_args.kwargs
        assert flag in [*launch["command"], *launch["command_args"]]
    assert model.backend_version == "1.0.0"


@pytest.mark.parametrize("version", ["0.5.15", "0.5.23", "1.0.0"])
def test_managed_sglang_rechecks_auto_dp_after_resolving_runner(
    config, monkeypatch, version
):
    from unittest.mock import MagicMock

    image = f'gpustack/runner:cuda13.0-sglang{version}'
    backend = _sglang_launch_backend(config, monkeypatch)
    backend._model.backend_parameters = ['--tp-size=2', '--dp-size=2']
    backend._model_instance.distributed_servers.subordinate_workers = [
        ModelInstanceSubordinateWorker(
            worker_id=2, worker_ip='10.0.0.2', gpu_indexes=[0, 1]
        )
    ]
    backend._resolve_image = lambda *args, **kwargs: (image, version)
    backend._resolved_image_dependencies = {'sglang': version}
    if version.startswith('0.5.'):
        backend._resolved_image_dependencies['sglang-router'] = '0.3.2'
    backend._clientset = MagicMock()
    with pytest.raises(ValueError, match='multi-node data parallel'):
        backend._start()
    backend._workload_plan_callback.assert_not_called()


@pytest.mark.parametrize(
    'parameters,error',
    [
        (
            [
                '--dp=4',
                '--policy=manual',
                '--schedule-policy=lpm',
                '--load-balance-method=auto',
            ],
            False,
        ),
        (['--dp=4', '--host=wrong'], True),
        (['--dp=4', '--port=9999'], True),
    ],
)
def test_managed_sglang_engine_argv_splits_policy_and_fences_addresses(
    parameters, error
):
    backend = _managed_sglang_backend()
    backend._model.backend_parameters = list(parameters)
    backend._model_path = '/models/sg'
    backend.inference_backend = None
    backend._derive_max_model_len = lambda: None
    backend._get_model_architecture = lambda: []
    backend._get_speculative_arguments = lambda: []
    backend._get_hicache_arguments = lambda: []
    backend._get_selected_gpu_devices = lambda: []
    backend._flatten_backend_param = lambda: list(parameters)
    if error:
        with pytest.raises(ValueError, match='conflicts'):
            backend._build_command_args(40000, False, False)
    else:
        argv, injected = backend._build_command_args(40000, False, False)
        assert '--policy=manual' not in argv
        assert '--schedule-policy=lpm' in argv and '--load-balance-method=auto' in argv
    assert backend._model.backend_parameters == parameters


@pytest.mark.parametrize(
    'parameter_format', [None, ParameterFormatEnum.SPACE, ParameterFormatEnum.EQUAL]
)
@pytest.mark.parametrize('equal', [False, True])
@pytest.mark.parametrize(
    'value',
    [
        '/models/chat templates/template.jinja',
        "/models/worker's templates/template.jinja",
        'text --policy=random --host=wrong',
    ],
)
def test_sglang_build_command_keeps_real_flattened_values(
    parameter_format, equal, value
):
    import argparse

    backend = _managed_sglang_backend()
    option = (
        f'--chat-template={shlex.quote(value)}'
        if equal
        else f'--chat-template {shlex.quote(value)}'
    )
    parameters = ['--dp=4', '--policy=manual', option]
    backend._model.backend_parameters = list(parameters)
    backend._model_path = '/models/sg'
    backend._model_spec = backend._model
    backend._pd_injection_resolved, backend._pd_injection_cache = True, None
    backend.inference_backend = None
    backend._parameter_format = lambda: parameter_format
    backend._derive_max_model_len = lambda: None
    backend._get_model_architecture = lambda: []
    backend._get_speculative_arguments = lambda: []
    backend._get_hicache_arguments = lambda: []
    backend._get_selected_gpu_devices = lambda: []

    argv, _ = backend._build_command_args(40000, False, False)
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--chat-template')
    parsed, _ = parser.parse_known_args(argv)
    assert parsed.chat_template == value
    assert not any(token.partition('=')[0] == '--policy' for token in argv)
    assert argv[argv.index('--host') + 1] == '10.0.0.1'
    assert backend._model.backend_parameters == parameters


@pytest.mark.parametrize(
    'value', ["worker's template", 'text --host=wrong --port=9999']
)
def test_sglang_address_validation_reads_existing_argv(value):
    backend = _managed_sglang_backend()
    backend._port_bindings(False, 40000).validate_parameters(
        [f'--chat-template={value}']
    )


def _sglang_command_contract_backend(
    command, parameters=None, *, version_template=False
):
    from gpustack.schemas.models import DisaggregationSpec
    from gpustack.utils.command import flatten_to_argv

    backend = _managed_sglang_backend()
    backend._model.disaggregation = DisaggregationSpec(mode='sglang-mooncake')
    backend._model.backend_parameters = ['--tp=2'] + (parameters or [])
    backend._model.backend_version = '0.5.22-custom'
    backend._model.run_command = None if version_template else command
    backend._model_instance.role = 'prefill'
    backend._model_instance.distributed_servers = DistributedServers(
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=2, worker_ip='10.0.0.2', gpu_indexes=[0]
            )
        ]
    )
    backend._model_instance.named_ports = {
        '_sglang_connecting': PortBand(base=40001, count=14)
    }
    backend._model_path = '/models/a path with --host=wrong inside'
    backend.inference_backend = InferenceBackend(
        backend_name=BackendEnum.SGLANG,
        version_configs=VersionConfigDict(
            root=(
                {'0.5.22-custom': VersionConfig(run_command=command)}
                if version_template
                else {}
            )
        ),
    )
    backend._derive_max_model_len = lambda: None
    backend._get_model_architecture = lambda: []
    backend._get_speculative_arguments = lambda: []
    backend._get_hicache_arguments = lambda: []
    backend._get_selected_gpu_devices = lambda: []
    backend._flatten_backend_param = lambda: flatten_to_argv(
        backend._model.backend_parameters
    )
    backend._get_pretrained_config = lambda: types.SimpleNamespace(
        architectures=['DeepseekV3ForCausalLM'], kv_lora_rank=512
    )
    backend._get_injected_backend_parameters = lambda *args: []
    return backend


@pytest.mark.parametrize('worker_id', [1, 2])
@pytest.mark.parametrize('managed', [False, True])
def test_independent_sglang_multinode_argv_uses_published_rendezvous(
    worker_id, managed
):
    from gpustack.utils.command import find_last_parameter

    backend = _sglang_command_contract_backend(None)
    model, mi = backend._model, backend._model_instance
    model.backend = mi.backend = 'vendor-sglang'
    backend._backend_family = BackendEnum.SGLANG
    model.disaggregation = None
    model.backend_version = 'nightly'
    mi.role = None
    mi.gpu_indexes = [0]
    mi.distributed_servers = DistributedServers(
        workloads=[] if managed else None,
        subordinate_workers=mi.distributed_servers.subordinate_workers,
    )
    if managed:
        model.backend_parameters += ['--attn-dp-size=2', '--policy=manual']
    else:
        mi.ports = [40000, 40001]
        mi.named_ports = {'_sglang_connecting': PortBand(base=40001)}
    backend.inference_backend = None
    backend._worker = types.SimpleNamespace(id=worker_id, ip=f'10.0.0.{worker_id}')
    argv, _ = backend._build_command_args(mi.port, True, worker_id == 1)

    assert find_last_parameter(argv, ['tp'], tokenized=True) == '2'
    assert find_last_parameter(argv, ['nnodes'], tokenized=True) == '2'
    assert find_last_parameter(argv, ['node-rank'], tokenized=True) == str(
        worker_id - 1
    )
    assert (
        find_last_parameter(argv, ['dist-init-addr'], tokenized=True)
        == '10.0.0.1:40001'
    )
    assert find_last_parameter(argv, ['host'], tokenized=True) == backend._worker.ip
    assert find_last_parameter(argv, ['nccl-port'], tokenized=True) == (
        '40008' if managed else None
    )
    assert find_last_parameter(argv, ['policy'], tokenized=True) is None


@pytest.mark.parametrize('version_template', [False, True])
@pytest.mark.parametrize('option', ['--host=wrong', '--port=49999'])
def test_sglang_final_argv_validates_run_command_addresses(version_template, option):
    backend = _sglang_command_contract_backend(
        '--model-path "{{model_path}}" ' + option,
        version_template=version_template,
    )
    with pytest.raises(ValueError, match='conflicts with its reserved allocation'):
        backend._build_command_args(40000, True, True)


@pytest.mark.parametrize('version_template', [False, True])
def test_sglang_final_argv_accepts_wildcard_and_last_user_override(version_template):
    backend = _sglang_command_contract_backend(
        '--model-path "{{model_path}}" --host=wrong --port=49999',
        ['--host=0.0.0.0', '--port=40000'],
        version_template=version_template,
    )
    argv, _ = backend._build_command_args(40000, True, True)
    from gpustack.utils.command import find_last_parameter

    assert find_last_parameter(argv, ['host'], tokenized=True) == '0.0.0.0'
    assert find_last_parameter(argv, ['port'], tokenized=True) == '40000'
    assert backend._model_path in argv


@pytest.mark.parametrize('version_template', [False, True])
@pytest.mark.parametrize(
    'options',
    [
        '--dp=2 --enable-dp-attention',
        '--attn-dp-size=2',
        '--attention-data-parallel-size=2',
        '--dp-size=2 --enable-dsa-prefill-context-parallel --dsa-prefill-cp-mode=in-seq-split',
        '--dp-size=2 --enable-prefill-context-parallel',
        '--dp-size=2 --enable-prefill-cp --cp-strategy=zigzag',
    ],
)
def test_sglang_rendered_dpa_rejects_insufficient_port_band(version_template, options):
    backend = _sglang_command_contract_backend(
        '--model-path "{{model_path}}" ' + options,
        version_template=version_template,
    )
    backend._model_instance.named_ports['_sglang_connecting'].count = 1
    with pytest.raises(ValueError, match='14 ports.*backend_parameters.*restart'):
        backend._build_command_args(40000, True, True)


@pytest.mark.parametrize(
    'cp_options',
    [
        '--enable-dsa-prefill-context-parallel --dsa-prefill-cp-mode=in-seq-split',
        '--enable-prefill-context-parallel',
        '--enable-prefill-cp --cp-strategy=zigzag',
    ],
)
def test_sglang_pd_prefill_cp_command_uses_reserved_internal_addresses(cp_options):
    from gpustack.utils.command import find_last_parameter

    backend = _sglang_command_contract_backend('--model-path "{{model_path}}"')
    backend._model.backend_parameters = ['--tp-size=4', '--dp-size=2', cp_options]
    backend._model_instance.gpu_indexes = [0, 1]
    backend._model_instance.distributed_servers.subordinate_workers[0].gpu_indexes = [
        0,
        1,
    ]
    parameters = list(backend._model.backend_parameters)
    argv, _ = backend._build_command_args(40000, True, True)
    assert find_last_parameter(argv, ['nccl-port'], tokenized=True) == '40008'
    assert (
        find_last_parameter(argv, ['dist-init-addr'], tokenized=True)
        == f'{backend._model_instance.worker_ip}:40001'
    )
    assert '--enable-dp-attention' not in argv
    assert find_last_parameter(argv, ['dp-size'], tokenized=True) == '2'
    assert backend._model.backend_parameters == parameters


@pytest.mark.parametrize(
    'flag', ['--enable-prefill-context-parallel', '--enable-prefill-cp']
)
@pytest.mark.parametrize('nested', [False, True])
@pytest.mark.parametrize('dp,mla', [(1, True), (2, False), (2, True)])
def test_sglang_cp_launch_does_not_require_dpa_ports_for_non_dpa_models(
    flag, nested, dp, mla
):
    backend = _sglang_command_contract_backend('--model-path "{{model_path}}"')
    backend._model.backend_parameters = [f'--dp-size={dp}', '--tp-size=4', flag]
    backend._model_instance.named_ports['_sglang_connecting'].count = 1
    text_config = types.SimpleNamespace(kv_lora_rank=512 if mla else None)
    config = types.SimpleNamespace(
        architectures=['DeepseekV3ForCausalLM'] if mla else ['Qwen3ForCausalLM'],
        **({'text_config': text_config} if nested else vars(text_config)),
    )
    backend._get_pretrained_config = lambda: config
    if dp > 1 and mla:
        with pytest.raises(
            ValueError, match='complete reserved internal port band.*restart'
        ):
            backend._build_command_args(40000, True, True)
    else:
        argv, _ = backend._build_command_args(40000, True, True)
        assert '--enable-dp-attention' not in argv


def test_sglang_cp_config_override_keeps_unknown_model_port_guard():
    backend = _sglang_command_contract_backend('--model-path "{{model_path}}"')
    backend._model.backend_parameters = [
        '--dp-size=2',
        '--enable-prefill-context-parallel',
        '--json-model-override-args={"kv_lora_rank":512}',
    ]
    backend._model_instance.named_ports['_sglang_connecting'].count = 1
    backend._get_pretrained_config = lambda: types.SimpleNamespace(
        architectures=['Qwen3ForCausalLM']
    )
    with pytest.raises(
        ValueError, match='complete reserved internal port band.*restart'
    ):
        backend._build_command_args(40000, True, True)


@pytest.mark.parametrize('mla', [False, True])
def test_sglang_complete_cp_allocation_binds_only_actual_dpa(mla):
    from gpustack.utils.command import find_last_parameter
    from gpustack.utils.sglang_port_layout import sglang_port_layout_for_instance

    backend = _sglang_command_contract_backend(
        '--model-path "{{model_path}}"',
    )
    backend._model.backend_version = '0.5.22'
    backend._model.disaggregation = None
    backend._model.backend_parameters = [
        '--tp-size=4',
        '--dp-size=2',
        '--attn-cp-size=2',
        '--enable-prefill-cp',
        '--cp-strategy=zigzag',
    ]
    mi = backend._model_instance
    mi.role = None
    mi.gpu_indexes = list(range(4 if mla else 8))
    mi.distributed_servers = DistributedServers(workloads=[])
    mi.named_ports.update(
        {
            '_sglang_engine_api': PortBand(base=40000),
            '_sglang_smg_api': PortBand(base=40020),
            '_sglang_smg_metrics': PortBand(base=40021),
        }
    )
    mi.ports = [band.base for band in mi.named_ports.values()]
    backend._get_pretrained_config = lambda: types.SimpleNamespace(
        architectures=['DeepseekV3ForCausalLM'] if mla else ['Qwen3MoeForCausalLM'],
        kv_lora_rank=512 if mla else None,
    )
    assert sglang_port_layout_for_instance(backend._model, mi).internal_count == 14
    before = mi.model_dump()
    argv, _ = backend._build_command_args(40000, False, True)
    assert find_last_parameter(argv, ['nccl-port'], tokenized=True) == (
        '40008' if mla else None
    )
    assert find_last_parameter(argv, ['dist-init-addr'], tokenized=True) == (
        '127.0.0.1:40001' if mla else None
    )
    assert mi.model_dump() == before
    internal = mi.named_ports['_sglang_connecting']
    declared = {port.internal for port in SGLangServer._get_configured_ports(backend)}
    assert set(range(internal.base, internal.base + internal.count)) <= declared


def test_sglang_nsa_cp_command_uses_reserved_internal_addresses():
    from gpustack.utils.command import find_last_parameter

    backend = _sglang_command_contract_backend('--model-path "{{model_path}}"')
    parameters = [
        '--tp-size=4',
        '--attn-cp-size=4',
        '--enable-nsa-prefill-context-parallel',
    ]
    backend._model.backend_parameters = list(parameters)
    backend._model.disaggregation = None
    mi = backend._model_instance
    mi.role, mi.distributed_servers, mi.gpu_indexes = None, None, [0, 1, 2, 3]
    mi.ports = [40000, 40001]
    argv, _ = backend._build_command_args(40000, False, True)
    assert (
        find_last_parameter(argv, ['dist-init-addr'], tokenized=True)
        == '127.0.0.1:40001'
    )
    assert find_last_parameter(argv, ['nccl-port'], tokenized=True) == '40008'
    assert find_last_parameter(argv, ['tp-size'], tokenized=True) == '4'
    assert find_last_parameter(argv, ['dp', 'dp-size'], tokenized=True) is None
    assert backend._model.backend_parameters == parameters


@pytest.mark.parametrize('version_template', [False, True])
def test_sglang_single_node_template_cp_requires_reserved_ports(version_template):
    backend = _sglang_command_contract_backend(
        '--model-path "{{model_path}}" --attn-cp-size=4 --enable-nsa-prefill-context-parallel',
        version_template=version_template,
    )
    backend._model.backend_parameters = ['--tp-size=4']
    backend._model.disaggregation = None
    mi = backend._model_instance
    mi.role, mi.distributed_servers, mi.gpu_indexes = None, None, [0, 1, 2, 3]
    mi.named_ports, mi.ports = None, [40000]
    with pytest.raises(ValueError, match='14 ports.*backend_parameters.*restart'):
        backend._build_command_args(40000, False, True)


@pytest.mark.parametrize(
    'entrypoint,command,parameters,expected',
    [
        ([], '--tp=2', [], '0.638'),
        ([], "--chat-template 'text --mem-fraction-static=0.5'", [], '0.638'),
        (['--mem-fraction-static=0.75'], '--tp=2', [], '0.75'),
        ([], '--mem-fraction-static 0.75', [], '0.75'),
        ([], '--tp=2', ['--mem-fraction-static=0.75'], '0.75'),
    ],
)
def test_sglang_injects_only_implicit_memory_fraction(
    entrypoint, command, parameters, expected
):
    from gpustack.schemas.models import ComputedResourceClaim
    from gpustack.utils.command import find_last_parameter

    backend = _sglang_command_contract_backend(command, parameters)
    backend._model_instance.computed_resource_claim = ComputedResourceClaim(
        vram_utilization=0.638
    )
    argv, _ = backend._build_command_args(40000, True, True, entrypoint=entrypoint)
    argv = [*entrypoint, *argv]
    assert sum(arg.partition('=')[0] == '--mem-fraction-static' for arg in argv) == 1
    assert (
        find_last_parameter(argv, ['mem-fraction-static'], tokenized=True) == expected
    )


@pytest.mark.parametrize('fraction', [None, 0.0, -0.521])
def test_sglang_skips_unusable_claim_fraction(fraction):
    from gpustack.schemas.models import ComputedResourceClaim

    backend = _sglang_command_contract_backend('--tp=2')
    backend._model_instance.computed_resource_claim = ComputedResourceClaim(
        vram_utilization=fraction
    )
    argv, _ = backend._build_command_args(40000, True, True)
    assert not any(arg.partition('=')[0] == '--mem-fraction-static' for arg in argv)


def test_sglang_run_command_accepts_rendered_tp_template():
    from gpustack.utils.command import find_last_parameter

    backend = _sglang_command_contract_backend(
        '--model-path "{{model_path}}" --tp-size {{TP_SIZE}}'
    )
    backend._model.backend_parameters = []
    backend._model.env = {'TP_SIZE': '2'}
    backend._model_instance.gpu_indexes = [0, 1]
    backend._model_instance.distributed_servers.subordinate_workers[0].gpu_indexes = [
        0,
        1,
    ]
    argv, _ = backend._build_command_args(40000, True, True)
    assert find_last_parameter(argv, ['tp-size'], tokenized=True) == '2'
    assert '{{TP_SIZE}}' not in argv


@pytest.mark.parametrize("version_template", [False, True])
@pytest.mark.parametrize(
    "command,expected",
    [
        ("--tp={{WIDTH}}", ["--tp=2"]),
        ("--pp-size=2", ["--pp-size=2"]),
        ("--dp=2", []),
        ("--dp-size=1", ["--tp-size"]),
        ("--data-parallel-size 2 --enable-dp-attention", ["--tp-size"]),
        ("--dp=2 --enable-dp-attention --attn-dp-size=1", ["--tp-size"]),
        ("--attn-dp-size=2", ["--tp-size"]),
        ("--dp=2 --attn-dp-size=2", []),
        ("--chat-template 'text --tp=1'", ["--tp-size"]),
    ],
)
def test_sglang_parallelism_in_command_prevents_auto_tp(
    version_template, command, expected
):
    backend = _sglang_command_contract_backend(
        command, version_template=version_template
    )
    backend._model.backend_parameters = []
    backend._model.env = {"WIDTH": "2"}
    backend._model.disaggregation = None
    backend._model_instance.role = None
    backend._model_instance.gpu_indexes = [0, 1]
    backend._model_instance.distributed_servers = None
    backend._model_instance.named_ports = None
    argv, _ = backend._build_command_args(40000, False, True)
    assert [arg for arg in argv if arg.startswith(("--tp", "--pp"))] == expected


def test_sglang_entrypoint_parallelism_prevents_auto_tp():
    backend = _sglang_command_contract_backend("--model-path {{model_path}}")
    backend._model.backend_parameters = []
    backend._model.disaggregation = None
    backend._model_instance.role = None
    backend._model_instance.gpu_indexes = [0, 1]
    backend._model_instance.distributed_servers = None
    backend._model_instance.named_ports = None
    argv, _ = backend._build_command_args(
        40000, False, True, entrypoint=["sglang", "serve", "--tp=2"]
    )
    assert "--tp-size" not in argv


@pytest.mark.parametrize("tp,expected_pp", [("{{gpu_count}}", 2), ("4", 1)])
def test_sglang_version_command_multinode_tp(tp, expected_pp):
    from gpustack.utils.command import find_last_int_parameter

    backend = _sglang_command_contract_backend("--tp=" + tp, version_template=True)
    backend._model.backend_parameters = []
    backend._model.disaggregation = None
    instance = backend._model_instance
    instance.role = None
    instance.gpu_indexes = [0, 1]
    instance.distributed_servers.subordinate_workers[0].gpu_indexes = [0, 1]
    backend._get_selected_gpu_devices = lambda: [
        types.SimpleNamespace(index=i, vendor="NVIDIA") for i in instance.gpu_indexes
    ]
    argv, _ = backend._build_command_args(40000, True, True)
    assert "--tp-size" not in argv
    assert find_last_int_parameter(argv, ["tp"], tokenized=True) == 4 // expected_pp
    pp = find_last_int_parameter(argv, ["pp-size"], tokenized=True)
    assert (pp or 1) == expected_pp


def _set_sglang_pipeline_workers(backend, local_width, nodes):
    backend._model.disaggregation = None
    instance = backend._model_instance
    instance.role = None
    instance.gpu_indexes = list(range(local_width))
    instance.distributed_servers.subordinate_workers = [
        ModelInstanceSubordinateWorker(
            worker_id=i, worker_ip=f"10.0.0.{i}", gpu_indexes=instance.gpu_indexes
        )
        for i in range(2, nodes + 1)
    ]
    backend._get_selected_gpu_devices = lambda: [
        types.SimpleNamespace(index=i, vendor="NVIDIA") for i in instance.gpu_indexes
    ]


@pytest.mark.parametrize('count', [1, 14])
def test_unmanaged_sglang_checks_dpa_in_entrypoint(count):
    backend = _sglang_command_contract_backend('--model-path "{{model_path}}"')
    _set_sglang_pipeline_workers(backend, 1, 2)
    backend._model.image_name = 'vendor/sglang:latest'
    backend._model_instance.named_ports['_sglang_connecting'].count = count
    entrypoint = ['sglang', 'serve', '--attn-dp-size=2']
    if count == 1:
        with pytest.raises(ValueError, match='14 ports'):
            backend._build_command_args(40000, True, True, entrypoint=entrypoint)
    else:
        backend._build_command_args(40000, True, True, entrypoint=entrypoint)


@pytest.mark.parametrize("command_source", ["model", "version", "family-default"])
@pytest.mark.parametrize(
    "command,parameters,local_width,nodes,expected_tp,expected_pp",
    [
        ("--tp={{gpu_count}} --pp-size=1", [], 1, 2, 1, 2),
        (
            "--tensor-parallel-size {{gpu_count}} --pipeline-parallel-size 1",
            [],
            2,
            2,
            2,
            2,
        ),
        ("--tp={{gpu_count}} --pp-size=1", [], 1, 3, 1, 3),
        ("--tp={{gpu_count}} --pp-size=2", [], 1, 2, 1, 2),
        ("--tp=2 --pp-size=1", [], 1, 2, 2, 1),
        ("--tp=2 --pp-size=1", [], 2, 2, 2, 1),
        ("--tp={{gpu_count}} --pp-size=1 {{EXTRA}}", [], 2, 2, 2, 1),
        ("--{{TP_ARG}}={{gpu_count}} --pp-size=1", [], 2, 2, 2, 2),
        ("--tp={{gpu_count}} --pp-size=1", ["--tp-size=2"], 1, 2, 2, 1),
        ("--tp={{gpu_count}} --pp-size=1", ["--pp-size=1"], 1, 2, 1, 1),
    ],
)
def test_sglang_multinode_pipeline_default(
    command_source, command, parameters, local_width, nodes, expected_tp, expected_pp
):
    from gpustack.utils.command import find_last_int_parameter

    backend = _sglang_command_contract_backend(
        command, version_template=command_source != "model"
    )
    if command_source == "family-default":
        definition = backend.inference_backend
        definition.backend_name = backend._model.backend = "vendor-sglang"
        definition.backend_family = BackendEnum.SGLANG
        definition.default_run_command = command
        version = definition.version_configs.root[backend._model.backend_version]
        version.run_command = None
    backend._model.backend_parameters = parameters
    backend._model.env = {"EXTRA": "--tp=2", "TP_ARG": "tp", "gpu_count": "9"}
    _set_sglang_pipeline_workers(backend, local_width, nodes)
    argv, _ = backend._build_command_args(40000, True, True)
    tp = find_last_int_parameter(
        argv, ["tp", "tp-size", "tensor-parallel-size"], tokenized=True
    )
    pp = find_last_int_parameter(
        argv, ["pp-size", "pipeline-parallel-size"], tokenized=True
    )
    assert (tp, pp) == (expected_tp, expected_pp)
    assert find_last_int_parameter(argv, ["nnodes"], tokenized=True) == nodes


@pytest.mark.parametrize("version_template", [False, True])
@pytest.mark.parametrize(
    "tp,local_width,nodes,expected_pp",
    [
        ("{{gpu_count}}", 1, 2, 2),
        ("{{gpu_count}}", 2, 2, 2),
        ("{{gpu_count}}", 1, 3, 3),
        ("2", 2, 2, 1),
    ],
)
def test_sglang_multinode_rendered_env_tp(
    version_template, tp, local_width, nodes, expected_pp
):
    from gpustack.utils.command import find_last_int_parameter

    backend = _sglang_command_contract_backend(
        "--tp={{TP_SIZE}} --pp-size=1", version_template=version_template
    )
    backend._model.env = {"TP_SIZE": tp, "gpu_count": "9"}
    backend._model.backend_parameters = []
    _set_sglang_pipeline_workers(backend, local_width, nodes)
    # Once rendered, a literal TP and a worker-local TP can be identical.
    backend.build_versioned_command_args = lambda _: (
        [f"--tp={local_width}", "--pp-size=1"],
        False,
    )
    argv, _ = backend._build_command_args(40000, True, True)
    assert find_last_int_parameter(argv, ["pp-size"], tokenized=True) == expected_pp
    assert "--tp-size" not in argv


def test_sglang_run_command_dpa_keeps_automatic_tp_for_two_gpus():
    from gpustack.utils.command import find_last_parameter

    backend = _sglang_command_contract_backend(
        '--model-path "{{model_path}}" --dp=2 --enable-dp-attention'
    )
    backend._model.backend_parameters = []
    backend._model.disaggregation = None
    backend._model_instance.role = None
    backend._model_instance.gpu_indexes = [0, 1]
    backend._model_instance.distributed_servers = None
    backend._model_instance.named_ports = None
    argv, _ = backend._build_command_args(40000, False, True)
    assert find_last_parameter(argv, ['tp', 'tp-size'], tokenized=True) == '2'
    assert find_last_parameter(argv, ['dp'], tokenized=True) == '2'


@pytest.mark.parametrize('version_template', [False, True])
def test_sglang_rendered_dpa_accepts_sufficient_reserved_band(version_template):
    backend = _sglang_command_contract_backend(
        '--model-path "{{model_path}}" --dp={{DPA_SIZE}} --enable-dp-attention',
        version_template=version_template,
    )
    backend._model.env = {'DPA_SIZE': '2'}
    argv, _ = backend._build_command_args(40000, True, True)
    assert '--dp=2' in argv


@pytest.mark.parametrize('count', [None, 1, 2])
def test_sglang_kv_events_rechecks_entrypoint_against_published_ports(count):
    backend = _sglang_command_contract_backend(None)
    model, mi = backend._model, backend._model_instance
    mi.distributed_servers = None
    mi.gpu_indexes = [0, 1]
    entrypoint = ['sglang', 'serve', '--attention-data-parallel-size=2']
    model._frozen_pd_entrypoints = {'prefill': entrypoint}
    model._frozen_pd_mode = types.SimpleNamespace(
        router=types.SimpleNamespace(sglang_kv_events=True)
    )
    if count:
        mi.named_ports['kv_events'] = PortBand(base=40016, count=count)
    if count == 2:
        argv, _ = backend._build_command_args(40000, False, True, entrypoint)
        assert '--dist-init-addr' in argv
    else:
        with pytest.raises(ValueError, match='KV Events.*2 consecutive'):
            backend._build_command_args(40000, False, True, entrypoint)


def test_sglang_version_template_parallelism_can_be_overridden_by_explicit_parameters():
    backend = _sglang_command_contract_backend(
        '--model-path "{{model_path}}" --dp=4',
        ['--dp=1'],
        version_template=True,
    )
    argv, _ = backend._build_command_args(40000, True, True)
    from gpustack.utils.command import find_last_parameter

    assert find_last_parameter(argv, ['dp', 'dp-size'], tokenized=True) == '1'


@pytest.mark.parametrize('equal', [False, True])
def test_sglang_run_command_keeps_quoted_flag_text_opaque(equal):
    value = 'text --host=wrong --port=49999 --dp=16 --enable-dp-attention'
    option = '--chat-template=' if equal else '--chat-template '
    backend = _sglang_command_contract_backend(
        '--model-path "{{model_path}}" ' + option + shlex.quote(value),
    )
    argv, _ = backend._build_command_args(40000, True, True)
    assert value in argv or '--chat-template=' + value in argv


def test_accelerator_free_plan_conversion_skips_model_instance_type(monkeypatch):
    import gpustack.worker.backends.base as base_module

    backend = _StubServer.__new__(_StubServer)
    backend._model_instance = new_model_instance(1, 'engine', 1)
    backend._worker = types.SimpleNamespace(id=1)
    backend._model = types.SimpleNamespace(
        gpu_type_selector=types.SimpleNamespace(type='gpu-instance-type')
    )
    backend._config, backend._fallback_registry = None, None
    monkeypatch.setattr(
        base_module, 'transform_workload_plan', lambda config, plan, registry: plan
    )
    asked = []
    monkeypatch.setattr(
        _StubServer, '_leave_unless_wanted', lambda self: asked.append(1)
    )
    cpu = WorkloadPlan(name='smg', containers=[])
    engine = WorkloadPlan(name='engine', containers=[])
    assert (
        backend._transform_workload_plan(cpu, accelerator_free=True).instance_type
        is None
    )
    assert asked == [], 'only what takes a GPU has to be wanted still'
    assert backend._transform_workload_plan(engine).instance_type == 'gpu-instance-type'
    assert asked == [1]


@pytest.mark.parametrize(
    'repository,expected_repository',
    [
        ('vllm/vllm-router', 'mirror.example.org/vllm/vllm-router'),
        ('docker.io/vllm/vllm-router', 'docker.io/vllm/vllm-router'),
    ],
)
def test_bound_image_uses_registry_override_without_replacing_its_digest(
    repository, expected_repository
):
    server = _StubServer.__new__(_StubServer)
    server._model_instance = types.SimpleNamespace(pd_revision_id=1)
    server._config = types.SimpleNamespace(
        system_default_container_registry='mirror.example.org', container_namespace=None
    )
    server._fallback_registry = None
    digest = 'sha256:' + 'a' * 64
    server._resolve_image = lambda _backend: (f'{repository}@{digest}', None)

    assert server._get_configured_image() == f'{expected_repository}@{digest}'


def test_smg_recovery_plan_is_pure_cpu_and_preserves_resolved_image():
    from gpustack.schemas.models import ModelInstanceComponent
    from gpustack.utils.model_instance_workers import SGLangRouting
    from gpustack.worker.backends.sglang import build_sglang_smg_workload

    component = ModelInstanceComponent(
        kind='sglang_smg', api_port=41002, metrics_port=41003, attempt=2
    )
    plan = build_sglang_smg_workload(
        'instance-r3-smg-a2',
        'mirror/engine:chosen',
        SGLangRouting(policy='cache_aware'),
        component,
        '10.0.0.1',
        'http://10.0.0.1:41000',
    )
    assert plan.name == 'instance-r3-smg-a2'
    assert plan.instance_type is None
    container = plan.containers[0]
    assert container.image == 'mirror/engine:chosen'
    assert [(env.name, env.value) for env in container.envs] == [
        ('TORCH_DEVICE_BACKEND_AUTOLOAD', '0'),
        ('ASCEND_VISIBLE_DEVICES', 'void'),
        ('NVIDIA_VISIBLE_DEVICES', 'void'),
    ]
    assert not container.mounts
    assert set(container.resources) == {'cpu', 'memory'}
    assert container.execution.command == [
        'python3',
        '-m',
        'sglang_router.launch_router',
    ]
    assert (
        container.execution.args[container.execution.args.index('--worker-urls') + 1]
        == 'http://10.0.0.1:41000'
    )


@pytest.mark.parametrize('handed_off', [True, False])
def test_sglang_child_preparer_failure_respects_engine_handoff(handed_off):
    from unittest.mock import MagicMock, patch
    from gpustack.schemas.models import DistributedServers, ModelInstanceWorkload
    from gpustack.worker.backends.sglang import SGLangServer
    from tests.utils.model import new_model_instance

    server = object.__new__(SGLangServer)
    mi = new_model_instance(1, 'sg', 1, worker_id=1)
    mi.distributed_servers = DistributedServers(workloads=[])
    server._model_instance = mi
    server._worker = types.SimpleNamespace(id=1)
    server._clientset = MagicMock()
    current = mi.model_copy(deep=True)
    if handed_off:
        current.distributed_servers.workloads = [
            ModelInstanceWorkload(
                name='engine',
                worker_id=1,
                state='running',
                component=dict(
                    kind='sglang_engine', api_port=41000, dp_size=2, ready=True
                ),
            )
        ]
        current.distributed_servers.orchestration_mode = "managed"
    server._clientset.model_instances.get.return_value = current
    error = BrokenPipeError('preparation pipe closed')
    with patch.object(InferenceServer, '_handle_error', side_effect=error) as parent:
        with pytest.raises(BrokenPipeError):
            server._handle_error(error)
    assert parent.call_count == int(not handed_off)


@pytest.mark.parametrize('conflict', [None, 'dist-init-addr', 'nccl-port'])
def test_managed_single_node_sglang_dpa_uses_reserved_internal_ports(conflict):
    from gpustack.utils.command import find_parameter

    backend = _managed_sglang_backend()
    backend._model.backend_parameters.append('--enable-dp-attention')
    band = backend._model_instance.named_ports['_sglang_connecting']
    band.count = 14
    args = backend._port_bindings(True).arguments
    assert find_parameter(args, ['dist-init-addr']) == '127.0.0.1:40001'
    assert find_parameter(args, ['nccl-port']) == '40008'
    parameters = [f'--{conflict}=49999'] if conflict else []
    if conflict:
        with pytest.raises(ValueError, match='reserved allocation'):
            backend._port_bindings(True, 40000).validate_parameters(parameters)
    else:
        backend._port_bindings(True, 40000).validate_parameters([])


def test_managed_sglang_dpa_refuses_to_expand_a_published_old_layout():
    backend = _managed_sglang_backend()
    backend._model.backend_parameters.append('--enable-dp-attention')
    with pytest.raises(ValueError, match='restart the model deployment'):
        backend._port_bindings(True).arguments


def test_legacy_single_node_sglang_dpa_keeps_native_port_selection():
    backend = _managed_sglang_backend()
    backend._model_instance.distributed_servers.workloads = None
    backend._model_instance.distributed_servers.orchestration_mode = "legacy"
    backend._model.backend_parameters.append('--enable-dp-attention')
    assert backend._port_bindings(True).arguments == ()


@pytest.mark.parametrize('width', [None, 1, 13])
def test_sglang_pd_dpa_rejects_incomplete_published_internal_reservation(width):
    from gpustack.schemas.models import DisaggregationSpec

    backend = _managed_sglang_backend()
    backend._model.disaggregation = DisaggregationSpec(mode='sglang-mooncake')
    backend._model.backend_parameters = ['--tp=8', '--dp=8', '--enable-dp-attention']
    backend._model_instance.role = 'prefill'
    backend._model_instance.distributed_servers.workloads = None
    if width is None:
        backend._model_instance.named_ports.pop('_sglang_connecting')
    else:
        backend._model_instance.named_ports['_sglang_connecting'].count = width
    with pytest.raises(ValueError, match='restart the model deployment'):
        backend._port_bindings(True).arguments


@pytest.mark.parametrize(
    'conflict', ['dist-init-addr', 'nccl-init-addr', 'nccl-port', 'nnodes', 'node-rank']
)
def test_sglang_pd_command_rejects_user_redirecting_reserved_internal_ports(conflict):
    from gpustack.schemas.models import DisaggregationSpec

    backend = _managed_sglang_backend()
    backend._model.disaggregation = DisaggregationSpec(mode='sglang-mooncake')
    backend._model.backend_parameters = [
        '--tp=8',
        '--dp=8',
        '--enable-dp-attention',
        f'--{conflict}=49999',
    ]
    backend._model_instance.role = 'prefill'
    backend._model_instance.distributed_servers.workloads = None
    backend._model_instance.named_ports['_sglang_connecting'].count = 14
    backend._model_path = '/model'
    backend.build_versioned_command_args = lambda args: (args, True)
    backend._derive_max_model_len = lambda: None
    backend._get_model_architecture = lambda: None
    backend._get_selected_gpu_devices = lambda: []
    backend._flatten_backend_param = lambda: backend._model.backend_parameters
    backend._get_injected_backend_parameters = lambda *args: []
    with pytest.raises(ValueError, match='reserved allocation'):
        backend._build_command_args(40000, False, True)


def test_sglang_legacy_distributed_prefill_uses_the_connecting_tail():
    from gpustack.schemas.models import DisaggregationSpec
    from gpustack.utils.command import find_parameter

    backend = _managed_sglang_backend()
    backend._model.disaggregation = DisaggregationSpec(mode='sglang-mooncake')
    backend._model.backend_parameters = ['--tp=2']
    mi = backend._model_instance
    mi.role = 'prefill'
    mi.ports = [40002, 40000, 40001]
    mi.named_ports = {'bootstrap': PortBand(base=40000)}
    mi.distributed_servers = DistributedServers(
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=2, worker_ip='10.0.0.2', gpu_indexes=[0]
            )
        ]
    )
    args = backend._port_bindings(True).arguments
    assert find_parameter(args, ['dist-init-addr']) == '10.0.0.1:40001'


@pytest.mark.parametrize('leader', [True, False])
def test_managed_distributed_sglang_dpa_keeps_primary_address_and_node_rank(leader):
    from gpustack.utils.command import find_parameter

    backend = _managed_sglang_backend()
    backend._model.backend_parameters = ['--tp=8', '--dp=8', '--enable-dp-attention']
    mi = backend._model_instance
    mi.named_ports['_sglang_connecting'].count = 14
    mi.distributed_servers.subordinate_workers = [
        ModelInstanceSubordinateWorker(
            worker_id=2, worker_ip='10.0.0.2', gpu_indexes=list(range(4))
        )
    ]
    if not leader:
        backend._worker = types.SimpleNamespace(id=2, ip='10.0.0.2')
    args = backend._port_bindings(leader).arguments
    assert find_parameter(args, ['dist-init-addr']) == '10.0.0.1:40001'
    assert find_parameter(args, ['nccl-port']) == '40008'
    assert find_parameter(args, ['nnodes']) == '2'
    assert find_parameter(args, ['node-rank']) == ('0' if leader else '1')


@pytest.mark.parametrize("leader", [True, False])
@pytest.mark.parametrize("explicit", [True, False])
def test_sglang_candidate_topology_reaches_worker_argv(config, leader, explicit):
    from gpustack.policies.base import ModelInstanceScheduleCandidate
    from gpustack.policies.candidate_selectors import SGLangResourceFitSelector
    from gpustack.policies.resource_view import ResourceView
    from gpustack.schemas.models import ComputedResourceClaim
    from gpustack.utils.command import find_last_int_parameter

    backend = _managed_sglang_backend(worker_id=1 if leader else 2)
    backend._model.backend_parameters = ["--tp=4", "--nnodes=2"] if explicit else []
    backend._model.scheduler_validation = "warn"
    instance = backend._model_instance
    instance.gpu_indexes = [0, 1]
    subordinate = ModelInstanceSubordinateWorker(
        worker_id=2, worker_ip="10.0.0.2", gpu_indexes=[0, 1]
    )
    instance.distributed_servers.subordinate_workers = [subordinate]
    selector = SGLangResourceFitSelector(
        config, backend._model, [], resource_view=ResourceView([])
    )
    selector._validate_and_set_arguments()
    candidate = ModelInstanceScheduleCandidate(
        None,
        instance.gpu_indexes,
        ComputedResourceClaim(),
        subordinate_workers=[subordinate],
    )
    assert selector._fits_parallelism(candidate)
    assert candidate.parallelism == {
        "tp": 4 if explicit else 2,
        "pp": 1 if explicit else 2,
        "dp": 1,
    }
    assert not candidate.validation_warnings

    backend._model_path = "/model"
    backend.build_versioned_command_args = lambda args: (args, True)
    backend._get_model_architecture = lambda: []
    backend._get_selected_gpu_devices = lambda: []
    backend._flatten_backend_param = lambda: backend._model.backend_parameters
    backend._get_injected_backend_parameters = lambda *args: []
    argv, _ = backend._build_command_args(instance.port, True, leader)
    assert (
        find_last_int_parameter(argv, ["tp", "tp-size"], tokenized=True)
        == candidate.parallelism["tp"]
    )
    assert (
        find_last_int_parameter(argv, ["pp-size"], tokenized=True) or 1
    ) == candidate.parallelism["pp"]
    assert find_last_int_parameter(argv, ["nnodes"], tokenized=True) == 2
    assert find_last_int_parameter(argv, ["node-rank"], tokenized=True) == (
        0 if leader else 1
    )


@pytest.mark.parametrize('worker_index', [0, 1])
@pytest.mark.parametrize('vendor', ['NVIDIA', 'Huawei'])
@pytest.mark.parametrize('shutdown_flag', ['--shutdown-timeout', '--shutdown_timeout'])
def test_hybrid_native_launcher_keeps_one_shared_api_and_local_engine_pool(
    worker_index, vendor, shutdown_flag
):
    from gpustack.schemas.models import ModelInstanceSubordinateWorker

    backend, plan = _external_backend(vendor=vendor)
    plan.containers[0].envs = [
        ContainerEnv(name='VLLM_CACHE_ROOT', value='/cache/vllm')
    ]
    mi = backend._model_instance
    mi.worker_ip = '10.0.0.7'
    mi.gpu_indexes = [1, 3, 5, 7]
    mi.distributed_servers.subordinate_workers = [
        ModelInstanceSubordinateWorker(
            worker_id=8, worker_ip='10.0.0.8', gpu_indexes=[1, 3, 5, 7]
        )
    ]
    mi.ports = [40000, 40010]
    mi.named_ports = {
        '_vllm_external_api': PortBand(base=40000),
        '_vllm_external_rpc': PortBand(base=40010),
    }
    backend._model.backend_parameters = [
        '--data-parallel-hybrid-lb',
        '--dp=4',
        '--tp=2',
        '--api-server-count=3',
    ]
    backend._worker.id = 7 + worker_index
    backend._worker.ip = f'10.0.0.{7 + worker_index}'
    manifest = backend._configure_hybrid_workload(
        plan,
        ['vllm', 'serve'],
        [
            '/models/moe',
            *backend._model.backend_parameters,
            '--port=1234',
            f'{shutdown_flag}=60',
        ],
    )
    argv = plan.containers[0].execution.command + (
        plan.containers[0].execution.args or []
    )
    assert argv[:3] == ['vllm', 'serve', '/models/moe']
    assert '--data-parallel-hybrid-lb' in argv
    assert '--data-parallel-external-lb' not in argv
    assert '--api-server-count=3' in argv
    assert argv[argv.index('--data-parallel-size-local') + 1] == '2'
    assert argv[argv.index('--data-parallel-start-rank') + 1] == str(worker_index * 2)
    assert argv[argv.index('--port') + 1] == '40000'
    assert argv[argv.index('--host') + 1] == backend._worker.ip
    assert '--headless' not in argv
    assert manifest.component.kind == 'vllm_hybrid'
    assert manifest.component.api_port == 40000
    assert manifest.component.dp_size == 2
    assert manifest.dp_rank_placements == []
    assert not plan.containers[0].files
    assert {item.name: item.value for item in plan.containers[0].envs}[
        'VLLM_CACHE_ROOT'
    ] == '/cache/vllm'
    assert plan.termination_grace_period_seconds == 75


@pytest.mark.parametrize('worker_index', [0, 1, 2, 3])
@pytest.mark.parametrize('vendor', ['NVIDIA', 'Huawei'])
def test_hybrid_cross_worker_single_fragment_has_true_api_owner(worker_index, vendor):
    from gpustack.schemas.models import ModelInstanceSubordinateWorker

    backend, plan = _external_backend(dp=1, vendor=vendor)
    cache_root = '/cache/vllm'
    plan.containers[0].envs = [ContainerEnv(name='VLLM_CACHE_ROOT', value=cache_root)]
    mi = backend._model_instance
    mi.worker_ip = '10.0.0.7'
    mi.gpu_indexes = [1, 3]
    mi.distributed_servers.subordinate_workers = [
        ModelInstanceSubordinateWorker(
            worker_id=7 + i, worker_ip=f'10.0.0.{7 + i}', gpu_indexes=[1, 3]
        )
        for i in (1, 2, 3)
    ]
    mi.ports = [40000, 40010, 40020, 40100]
    mi.named_ports = {
        '_vllm_external_api': PortBand(base=40000),
        '_vllm_external_rpc': PortBand(base=40010),
        '_vllm_mp_connecting': PortBand(base=40020, count=10),
        '_vllm_external_store': PortBand(base=40100, count=2),
    }
    backend._model.backend_parameters = [
        '--data-parallel-hybrid-lb',
        '--dp=2',
        '--tp=4',
        '--api-server-count=2',
    ]
    backend._worker.id = 7 + worker_index
    backend._worker.ip = f'10.0.0.{7 + worker_index}'
    manifest = backend._configure_hybrid_workload(
        plan,
        ['vllm', 'serve'],
        ['/models/moe', *backend._model.backend_parameters, '--shutdown-timeout=60'],
    )
    assert plan.termination_grace_period_seconds == 75
    if worker_index % 2:
        config = json.loads(
            next(
                f.content
                for f in plan.containers[0].files
                if f.path.endswith('tasks.json')
            )
        )
        assert len(config['tasks']) == 1
        key, pool = (
            ('CUDA_VISIBLE_DEVICES', 'GPU-a,GPU-b')
            if vendor == 'NVIDIA'
            else ('ASCEND_RT_VISIBLE_DEVICES', '1,3')
        )
        actual = _run_device_task_environment(
            config['tasks'][0], {**os.environ, key: pool, 'VLLM_CACHE_ROOT': cache_root}
        )
        assert actual[key] == pool
        assert actual['VLLM_CACHE_ROOT'] == os.path.join(
            cache_root, 'isolated_devices', '2'
        )
        argv = config['tasks'][0]['argv'][6:]
        assert '--headless' in argv
        assert '--data-parallel-hybrid-lb' not in argv
        assert manifest.component.api_port is None
        assert manifest.component.dp_size is None
    else:
        argv = plan.containers[0].execution.command + (
            plan.containers[0].execution.args or []
        )
        assert '--headless' not in argv
        assert '--data-parallel-hybrid-lb' in argv
        assert manifest.component.api_port == 40000
        assert manifest.component.dp_size == 1
    assert {item.name: item.value for item in plan.containers[0].envs}[
        'VLLM_CACHE_ROOT'
    ] == cache_root
    assert argv[argv.index('--nnodes') + 1] == '4'
    assert argv[argv.index('--node-rank') + 1] == str(worker_index)
    assert argv[argv.index('--master-addr') + 1] == '10.0.0.7'
    assert argv[argv.index('--data-parallel-address') + 1] == '10.0.0.7'
    assert argv[argv.index('--master-port') + 1] == '40100'
    assert argv[argv.index('--data-parallel-start-rank') + 1] == str(worker_index // 2)


@pytest.mark.parametrize('equal', [False, True])
@pytest.mark.parametrize('composed', [False, True])
@pytest.mark.parametrize('port', [None, 40200, 49999])
def test_hybrid_pd_validates_final_connector_json_without_fixing_engine_identity(
    equal, composed, port
):
    backend, plan = _managed_pd_backend_case('vllm-ascend-mooncake', hybrid=True)
    connector = {
        'kv_connector': 'MooncakeHybridConnector',
        'kv_role': 'kv_producer',
    }
    if port is not None:
        connector['kv_port'] = port
    descriptor = (
        {
            'kv_connector': 'MultiConnector',
            'kv_connector_extra_config': {
                'connectors': [
                    connector,
                    {'kv_connector': 'SimpleCPUOffloadConnector'},
                ],
            },
        }
        if composed
        else connector
    )
    raw = json.dumps(descriptor)
    arguments = ['/models/moe'] + (
        ['--kv-transfer-config=' + raw] if equal else ['--kv-transfer-config', raw]
    )
    backend._pd_engine_identity = lambda *args: pytest.fail(
        'shared API pinned engine identity'
    )
    if port == 49999:
        with pytest.raises(ValueError, match='reserved connector'):
            backend._configure_hybrid_workload(plan, ['vllm', 'serve'], arguments)
        return
    manifest = backend._configure_hybrid_workload(plan, ['vllm', 'serve'], arguments)
    argv = plan.containers[0].execution.command + (
        plan.containers[0].execution.args or []
    )
    actual_raw = next(
        (
            arg.split('=', 1)[1]
            for arg in argv
            if arg.startswith('--kv-transfer-config=')
        ),
        None,
    )
    if actual_raw is None:
        actual_raw = argv[argv.index('--kv-transfer-config') + 1]
    actual = json.loads(actual_raw)
    connector['kv_port'] = 40200
    assert actual == descriptor
    assert manifest.component.dp_size == 2
    assert {env.name: env.value for env in plan.containers[0].envs}[
        'HCCL_IF_IP'
    ] == '10.0.0.7'


@pytest.mark.parametrize('mode', ['vllm-nixl', 'vllm-ascend-mooncake'])
@pytest.mark.parametrize('worker_index', [0, 1])
def test_hybrid_pd_cross_worker_api_and_compute_tasks_keep_local_connector_address(
    mode, worker_index
):
    from gpustack.schemas.models import (
        ModelInstanceSubordinateWorker,
        role_effective_model,
    )

    backend, plan = _managed_pd_backend_case(mode, hybrid=True)
    for role in backend._model_spec.roles:
        role.backend_parameters = ['--data-parallel-hybrid-lb', '--dp=2', '--tp=4']
    backend._model = role_effective_model(backend._model_spec, 'prefill')
    instance = backend._model_instance
    instance.worker_ip = '10.0.0.7'
    instance.gpu_indexes = [1, 3]
    instance.distributed_servers.subordinate_workers = [
        ModelInstanceSubordinateWorker(
            worker_id=7 + index, worker_ip=f'10.0.0.{7 + index}', gpu_indexes=[1, 3]
        )
        for index in (1, 2, 3)
    ]
    instance.named_ports['_vllm_external_store'] = PortBand(base=40300, count=2)
    instance.named_ports['kv_port'] = PortBand(base=40200, count=8)
    devices = backend._get_selected_gpu_devices()
    backend._get_selected_gpu_devices = lambda: devices[:2]
    backend._worker.id = 7 + worker_index
    backend._worker.ip = f'10.0.0.{7 + worker_index}'
    manifest = backend._configure_hybrid_workload(
        plan, ['vllm', 'serve'], ['/models/moe']
    )
    container = plan.containers[0]
    if worker_index:
        tasks = json.loads(
            next(
                file.content
                for file in container.files
                if file.path.endswith('tasks.json')
            )
        )['tasks']
        assert len(tasks) == 1
        argv = tasks[0]['argv']
    else:
        argv = container.execution.command + (container.execution.args or [])
    descriptor = json.loads(argv[argv.index('--kv-transfer-config') + 1])
    assert 'engine_id' not in descriptor
    assert argv[argv.index('--data-parallel-size') + 1] == '2'
    assert argv[argv.index('--data-parallel-size-local') + 1] == '1'
    env = {item.name: item.value for item in container.envs}
    key = (
        'HCCL_IF_IP'
        if mode == 'vllm-ascend-mooncake'
        else 'VLLM_NIXL_SIDE_CHANNEL_HOST'
    )
    assert env[key] == backend._worker.ip
    assert manifest.component.api_port == (40000 if worker_index == 0 else None)


@pytest.mark.parametrize(
    'flag,alias,mode',
    [
        ('--data-parallel-external-lb', '-dpe', 'external'),
        ('--data-parallel-multi-port-external-lb', '-dpm', 'multi_port_external'),
        ('--data-parallel-hybrid-lb', '-dph', 'hybrid'),
    ],
)
@pytest.mark.parametrize('enabled', [False, True])
def test_managed_lb_modes_use_the_last_boolean_value(flag, alias, mode, enabled):
    parameters = [
        f'{flag}={str(not enabled).lower()}',
        f'{alias}={str(enabled).lower()}',
    ]
    assert vllm_lb_mode(parameters) == (mode if enabled else 'internal')
    parameters = [f'{flag}=false', alias]
    assert vllm_lb_mode(parameters) == mode


@pytest.mark.parametrize("backend_class", [SGLangServer, VLLMServer])
@pytest.mark.parametrize("injected", [True, False])
def test_shared_cache_env_resolves_runtime_variables_without_mutating_snapshot(
    backend_class, injected, monkeypatch
):
    from gpustack.schemas.cache_providers import (
        CACHE_ENV_RUNTIME_VARIABLES,
        CacheProvider,
        render_injection,
        validate_injection_templates,
    )

    # One registry entry must support validation and both rendering phases.
    monkeypatch.setitem(CACHE_ENV_RUNTIME_VARIABLES, "worker_name", "name")
    provider = CacheProvider(
        name="runtime-env",
        custom_version=True,
        inference_backend_integrations=[
            {
                "backend": "SGLang" if backend_class is SGLangServer else "vLLM",
                "injection": {
                    "env": {
                        "CACHE_CLIENT_ADDRESS": "{{worker_ip}}:{{port}}",
                        "CACHE_CLIENT_NAME": "{{worker_name}}",
                        "CACHE_MODE": "remote",
                    },
                },
            }
        ],
    )
    assert validate_injection_templates(provider) == []
    env, _, _ = render_injection(
        provider.inference_backend_integrations[0],
        {"worker_ip": "leader-ip", "worker_name": "leader-name", "port": 50051},
    )
    assert env["CACHE_CLIENT_NAME"] == "{{worker_name}}"
    snapshot = CacheConfigSnapshot(cache_service_id=3, injected=injected, env=env)
    before = snapshot.model_dump()
    monkeypatch.setattr(InferenceServer, "_get_configured_env", lambda self: {})
    for ip in ("10.0.0.7", "10.0.0.8"):
        backend = backend_class.__new__(backend_class)
        backend._worker = types.SimpleNamespace(ip=ip, name=f"worker-{ip}")
        backend._model = types.SimpleNamespace(
            extended_kv_cache=_shared_kv_cache_config()
        )
        backend._model_instance = types.SimpleNamespace(cache_config=snapshot)
        if backend_class is SGLangServer:
            backend._set_cache_env = lambda *args: None
            backend._get_selected_gpu_devices = lambda: []
            env = backend._get_configured_env(is_distributed=False)
        else:
            env = {}
            backend._set_extended_kv_cache_env(env)
        if injected:
            assert env["CACHE_CLIENT_ADDRESS"] == f"{ip}:50051"
            assert env["CACHE_CLIENT_NAME"] == f"worker-{ip}"
            assert env["CACHE_MODE"] == "remote"
        else:
            assert "CACHE_CLIENT_ADDRESS" not in env
            assert "CACHE_CLIENT_NAME" not in env
            assert "CACHE_MODE" not in env
    assert snapshot.model_dump() == before


@pytest.mark.parametrize('alias', ['--attn-dp-size', '--attention-data-parallel-size'])
@pytest.mark.parametrize('ep', [False, True])
@pytest.mark.parametrize('equal', [False, True])
def test_sglang_dpa_syntax_has_consistent_ranks_and_reserved_ports(alias, ep, equal):
    from gpustack.utils.model_instance_workers import (
        sglang_parallelism,
        sglang_smg_mode,
    )
    from gpustack.utils.sglang_port_layout import sglang_port_layout_for_instance
    from gpustack.policies.candidate_selectors.sglang_resource_fit_selector import (
        SGLangResourceFitSelector,
    )

    backend = _managed_sglang_backend()
    parameters = ['--tp=8', f'{alias}=8'] if equal else ['--tp', '8', alias, '8']
    if ep:
        parameters += ['--ep=8']
    backend._model.backend_parameters = parameters
    assert sglang_parallelism(parameters) == (8, 8 if ep else 1, True)
    assert sglang_smg_mode(backend._model)
    assert (
        sglang_port_layout_for_instance(
            backend._model, backend._model_instance
        ).internal_count
        == 14
    )
    assert SGLangResourceFitSelector.get_world_size_from_backend_parameters(
        backend._model
    ) == (8, ['tp'])
    backend._model_instance.named_ports['_sglang_connecting'].count = 14
    captured = []
    backend._workload_plan_callback = lambda manifests, plans: captured.extend(
        manifests
    )
    plan = WorkloadPlan(
        name='engine',
        containers=[
            Container(
                name='engine', image='test/sglang', execution=ContainerExecution()
            )
        ],
    )
    backend._prepare_component_workloads(plan, 'test/sglang')
    assert captured[0].component.dp_size == 8


@pytest.mark.parametrize('role', ['prefill', 'decode'])
@pytest.mark.parametrize('worker_index', [0, 1])
def test_multi_port_nixl_pd_inherits_connector_and_reports_global_rank_apis(
    role, worker_index
):
    from gpustack.schemas.models import (
        ModelInstanceSubordinateWorker,
        role_effective_model,
    )

    backend, plan = _managed_pd_backend_case(
        'vllm-nixl', env={'MODEL_API_PORT': '{{port}}'}
    )
    for spec in backend._model_spec.roles:
        spec.backend_parameters = [
            '--data-parallel-multi-port-external-lb',
            '--dp=4',
            '--tp=2',
            '--dpl=2',
        ]
    backend._model = role_effective_model(backend._model_spec, role)
    mi = backend._model_instance
    mi.role, mi.worker_ip = role, '10.0.0.7'
    mi.distributed_servers.subordinate_workers = [
        ModelInstanceSubordinateWorker(
            worker_id=8, worker_ip='10.0.0.8', gpu_indexes=[1, 3, 5, 7]
        )
    ]
    mi.named_ports['_vllm_external_api'] = PortBand(base=40000, count=4)
    mi.named_ports['_vllm_multi_port_external_supervisor'] = PortBand(base=40030)
    mi.named_ports['kv_side_channel'].count = 4
    backend._worker.id, backend._worker.ip = (
        7 + worker_index,
        f'10.0.0.{7 + worker_index}',
    )
    backend._override_entrypoint = lambda command, args, script: (command, args)
    manifest = backend._configure_multi_port_external_workload(
        plan, ['vllm', 'serve'], ['/models/moe', *backend._model.backend_parameters]
    )
    container = plan.containers[0]
    argv = container.execution.command + (container.execution.args or [])
    descriptor = json.loads(argv[argv.index('--kv-transfer-config') + 1])
    assert descriptor['kv_connector'] == 'NixlConnector'
    assert descriptor['kv_role'] == (
        'kv_producer' if role == 'prefill' else 'kv_consumer'
    )
    assert 'engine_id' not in descriptor
    env = {item.name: item.value for item in container.envs}
    assert env['VLLM_NIXL_SIDE_CHANNEL_HOST'] == backend._worker.ip
    assert env['VLLM_NIXL_SIDE_CHANNEL_PORT'] == '40100'
    assert env['MODEL_API_PORT'] == str(40000 + worker_index * 2)
    assert [(p.dp_rank, p.api_port) for p in manifest.dp_rank_placements] == [
        (rank, 40000 + rank) for rank in range(worker_index * 2, worker_index * 2 + 2)
    ]


@pytest.mark.parametrize(
    'configured,router_command',
    [
        ('{{ports.bootstrap}}', None),
        ('49999', None),
        ('4{{dp_rank}}999', 'external-router'),
    ],
)
def test_external_mooncake_launch_keeps_managed_router_bootstrap_in_sync(
    configured, router_command, caplog
):
    from gpustack.schemas.models import RoleSpec

    key = 'VLLM_MOONCAKE_BOOTSTRAP_PORT'
    backend, plan = _managed_pd_backend_case('vllm-mooncake', env={key: configured})
    backend._model_spec.roles.append(
        RoleSpec(name='router', run_command=router_command)
    )
    backend._model_instance.named_ports['bootstrap'] = PortBand(base=40300, count=2)
    argv = ['/models/moe', *backend._model.backend_parameters]
    if configured == '49999' and router_command is None:
        with pytest.raises(ValueError, match=key):
            backend._configure_external_workload(plan, ['vllm', 'serve'], argv)
        return
    backend._configure_external_workload(plan, ['vllm', 'serve'], argv)
    tasks = json.loads(
        next(
            file.content
            for file in plan.containers[0].files
            if file.path.endswith('tasks.json')
        )
    )['tasks']
    expected = ['40999', '41999'] if router_command else ['40300', '40301']
    assert [task['env'][key] for task in tasks] == expected
    assert (key in caplog.text) == bool(router_command)


@pytest.mark.parametrize('alias', ['--attn-dp-size', '--attention-data-parallel-size'])
def test_sglang_resolved_old_runner_refuses_new_dpa_before_container_creation(
    config, monkeypatch, alias
):
    backend = _sglang_launch_backend(config, monkeypatch)
    backend._model.backend_parameters = ['--tp=8', f'{alias}=8']
    backend._model_instance.named_ports.update(
        _sglang_connecting=PortBand(base=40001, count=14),
        _sglang_smg_api=PortBand(base=40015),
        _sglang_smg_metrics=PortBand(base=40016),
    )

    def resolve_image():
        backend._model.backend_version = '0.5.21'
        backend._resolved_image_dependencies = {'sglang-router': '0.3.2'}
        return 'gpustack/runner:sglang0.5.21'

    backend._get_configured_image = resolve_image
    with pytest.raises(ValueError, match='0.5.22'):
        backend._start()
    backend._workload_plan_callback.assert_not_called()


@pytest.mark.parametrize('alias', ['--attn-dp-size', '--attention-data-parallel-size'])
@pytest.mark.parametrize('value', ['0', '-1', 'wrong'])
def test_sglang_dpa_requires_a_positive_rank_count(alias, value):
    from gpustack.utils.model_instance_workers import sglang_parallelism

    with pytest.raises(ValueError, match='positive integer'):
        sglang_parallelism([alias, value])


@pytest.mark.parametrize('worker_index', [0, 1])
def test_external_mooncake_cross_worker_bootstrap_ports_follow_global_ranks(
    worker_index,
):
    from gpustack.schemas.models import (
        ModelInstanceSubordinateWorker,
        role_effective_model,
    )

    backend, plan = _managed_pd_backend_case('vllm-mooncake')
    for role in backend._model_spec.roles:
        role.backend_parameters = ['--data-parallel-external-lb', '--dp=4', '--tp=2']
    backend._model = role_effective_model(backend._model_spec, 'prefill')
    mi = backend._model_instance
    mi.worker_ip = '10.0.0.7'
    mi.distributed_servers.subordinate_workers = [
        ModelInstanceSubordinateWorker(
            worker_id=8, worker_ip='10.0.0.8', gpu_indexes=[1, 3, 5, 7]
        )
    ]
    mi.named_ports['bootstrap'] = PortBand(base=40300, count=4)
    mi.ports = [40000, 40001, 40002, 40003, 40010, 40020]
    backend._worker.id, backend._worker.ip = (
        7 + worker_index,
        f'10.0.0.{7 + worker_index}',
    )
    backend._configure_external_workload(
        plan, ['vllm', 'serve'], ['/models/moe', *backend._model.backend_parameters]
    )
    tasks = json.loads(
        next(
            f.content for f in plan.containers[0].files if f.path.endswith('tasks.json')
        )
    )['tasks']
    assert [t['env']['VLLM_MOONCAKE_BOOTSTRAP_PORT'] for t in tasks] == [
        str(40300 + rank) for rank in range(worker_index * 2, worker_index * 2 + 2)
    ]


def test_multi_port_pd_refuses_ascend_even_with_a_nixl_mode():
    backend, plan = _managed_pd_backend_case('vllm-nixl')
    for role in backend._model_spec.roles:
        role.backend_parameters = [
            '--data-parallel-multi-port-external-lb',
            '--dp=2',
            '--tp=2',
        ]
    from gpustack.schemas.models import role_effective_model

    backend._model = role_effective_model(backend._model_spec, 'prefill')
    devices = backend._get_selected_gpu_devices()
    for device in devices:
        device.type = 'cann'
    backend._get_selected_gpu_devices = lambda: devices
    with pytest.raises(ValueError, match='only CUDA NIXL'):
        backend._configure_multi_port_external_workload(
            plan, ['vllm', 'serve'], ['/models/moe', *backend._model.backend_parameters]
        )


@pytest.mark.asyncio
@pytest.mark.parametrize('role', ['prefill', 'decode'])
async def test_new_pd_multi_port_members_start_with_managed_workloads(
    monkeypatch, role
):
    from unittest.mock import AsyncMock, MagicMock
    from gpustack.schemas.models import Model, RoleSpec, DisaggregationSpec
    from gpustack.server import controllers

    model = Model(
        id=1,
        name='pd',
        source='huggingface',
        huggingface_repo_id='org/moe',
        backend='vLLM',
        disaggregation=DisaggregationSpec(mode='vllm-nixl'),
        roles=[
            RoleSpec(
                name=n,
                backend_parameters=[
                    '--data-parallel-multi-port-external-lb',
                    '--dp=2',
                    '--tp=1',
                ],
            )
            for n in ['prefill', 'decode']
        ],
    )
    monkeypatch.setattr(
        controllers, 'get_draft_model_source', AsyncMock(return_value=None)
    )
    row = await controllers._build_instance_create(
        MagicMock(),
        model,
        next(r for r in model.roles if r.name == role),
        'g1',
        'digest',
    )
    assert row.distributed_servers is not None
    assert row.distributed_servers.workloads == []


@pytest.mark.parametrize('manual_dp', ['0', '1'])
@pytest.mark.parametrize(
    'parameters',
    [
        ['--data-parallel-external-lb', '--data-parallel-rank=1'],
        ['--data-parallel-hybrid-lb', '--data-parallel-start-rank=1'],
        ['--data-parallel-external-lb', '--data-parallel-start-rank=1'],
    ],
)
def test_legacy_vllm_arguments_preserve_user_dp_group(manual_dp, parameters):
    backend = _vllm_backend_for_composition(None, [], [])
    backend._model.env = {'GPUSTACK_MANUAL_DP': manual_dp}
    endpoints = [
        '--data-parallel-address=10.0.0.9',
        '--data-parallel-rpc-port=13345',
        '--master-addr=10.0.0.9',
        '--master-port=29500',
    ]
    aliases = ['--tp=8', '--dp=2', '--dpl=1']
    backend._model.backend_parameters = [*parameters, *aliases, *endpoints]
    backend._flatten_backend_param = lambda: list(backend._model.backend_parameters)
    arguments, injected = backend._build_command_args(port=4000, is_distributed=False)
    assert not set(aliases).intersection(arguments)
    for parameter in [
        *parameters,
        '--tensor-parallel-size=8',
        '--data-parallel-size=2',
        '--data-parallel-size-local=1',
        *endpoints,
    ]:
        assert arguments.count(parameter) == 1
        assert parameter not in injected
    assert '--data-parallel-rank' not in injected
    assert '--nnodes' not in injected


@pytest.mark.parametrize(
    'option,value',
    [
        ('--chat-template', 'hello world'),
        ('--tokenizer', '/models/my tokenizer'),
    ],
)
@pytest.mark.parametrize('equal', [False, True])
def test_managed_command_preserves_tokenized_option_values(option, value, equal):
    from gpustack.utils.command import flatten_to_argv

    raw = [f"{option}='{value}'"] if equal else [option, value]
    arguments = ['/models/moe', *flatten_to_argv(raw)]
    assert VLLMServer._external_command(['vllm', 'serve'], arguments) == [
        'vllm',
        'serve',
        *arguments,
    ]


@pytest.mark.parametrize(
    "version", ["nightly", "0.23.0", "0.23.0-custom", "0.17.0-cu128-custom", "26.0.0"]
)
@pytest.mark.parametrize("explicit", [False, True])
def test_community_vllm_uses_its_image_and_command_with_managed_arguments(
    config, version, explicit
):
    from unittest.mock import patch

    from gpustack.schemas.models import BackendSourceEnum

    server = VLLMServer.__new__(VLLMServer)
    server._model = types.SimpleNamespace(
        name="llm",
        backend="vendor-vllm",
        backend_version=version,
        backend_parameters=["--dtype=float16"],
        image_name=None,
        run_command=None,
        env={"MODE": "model"},
        extended_kv_cache=None,
        speculative_config=None,
        categories=[],
    )
    server._worker = types.SimpleNamespace(ip="192.168.50.10")
    server._config = config
    server._model_path = "/models/llm"
    server._model_instance = types.SimpleNamespace(
        model_name="llm",
        gpu_indexes=[],
        port=4000,
        ports=[4000],
        distributed_servers=None,
        computed_resource_claim=None,
        mounted_loras=None,
    )
    server.inference_backend = InferenceBackend.model_validate(
        dict(
            backend_name="vendor-vllm",
            backend_family=BackendEnum.VLLM,
            backend_source=BackendSourceEnum.COMMUNITY,
            default_env={"MODE": "backend", "ENV_ARG": "from-backend"},
            version_configs={
                version: {
                    "built_in_frameworks": ["cuda"],
                    "image_name": "vendor/vllm:nightly",
                    "run_command": "serve {{model_path}} --config {{ENV_ARG}}",
                    "entrypoint": "vendor-wrapper",
                    "env": {"MODE": "version", "ENDPOINT": "{{worker_ip}}"},
                }
            },
        )
    )
    server._backend_family = BackendEnum.VLLM
    server._derive_max_model_len = lambda: None
    server._get_speculative_arguments = lambda: []
    server._get_selected_gpu_devices = lambda: []

    assert server._resolve_image() == ("vendor/vllm:nightly", version)
    env = server._get_configured_env(is_distributed=False)
    assert env["MODE"] == "model"
    assert env["ENV_ARG"] == "from-backend"
    assert env["ENDPOINT"] == "192.168.50.10"
    with patch.object(
        InferenceBackend,
        'get_image_name',
        autospec=True,
        return_value=('vendor/vllm:nightly', version),
    ) as lookup:
        assert (
            server._make_args_context(4000, False, None, None).executor_backend == "mp"
        )
    lookup.assert_not_called()
    entrypoint = server.inference_backend.get_container_entrypoint(version)
    if explicit:
        server._model.backend_parameters.extend(
            [
                "--enable-prompt-tokens-details",
                "--disable-access-log-for-endpoints=/metrics",
            ]
        )
    arguments, _ = server._build_command_args(4000, False, entrypoint=entrypoint)
    assert entrypoint == ["vendor-wrapper"]
    assert arguments[:4] == ["serve", "/models/llm", "--config", "from-backend"]
    assert arguments[-6:] == [
        "--host",
        "192.168.50.10",
        "--port",
        "4000",
        "--served-model-name",
        "llm",
    ]
    assert ("--enable-prompt-tokens-details" in arguments) is explicit
    assert (
        any(arg.startswith("--disable-access-log-for-endpoints") for arg in arguments)
        is explicit
    )
    assert server._model.backend == "vendor-vllm"
    assert server._model.backend_version == version
    server._model.backend_parameters.append("--distributed-executor-backend=ray")
    assert server._make_args_context(4000, False, None, None).executor_backend == "ray"


@pytest.mark.parametrize(
    "version", ["nightly", "0.3.4rc1", "0.5.22", "0.5.22-custom", "26.0.0"]
)
@pytest.mark.parametrize("managed", [False, True])
def test_community_sglang_start_preserves_version_image_and_command(
    version, managed, config, monkeypatch
):
    from unittest.mock import Mock

    from gpustack.schemas.models import BackendSourceEnum

    server = SGLangServer.__new__(SGLangServer)
    server._model = new_model(
        1,
        "llm",
        backend="vendor-sglang",
        backend_version=version,
        huggingface_repo_id="org/llm",
        env={"MODE": "model", "SGLANG_CACHE_DIR": "/cache/sglang"},
        backend_parameters=["--dtype=float16"],
    )
    server._model_spec = server._model
    server._model_path = "/models/llm"
    server._worker = types.SimpleNamespace(ip="192.168.50.10")
    server._config = config
    server._fallback_registry = None
    server._model_instance = new_model_instance(1, "llm", 1, gpu_indexes=[])
    server._model_instance.model_name = "llm"
    server._model_instance.port = 4000
    server.inference_backend = InferenceBackend.model_validate(
        {
            "backend_name": "vendor-sglang",
            "backend_family": BackendEnum.SGLANG,
            "backend_source": BackendSourceEnum.COMMUNITY,
            "default_env": {"MODE": "backend", "CONFIG": "vendor config"},
            "version_configs": {
                version: {
                    "image_name": f"vendor/sglang:{version}",
                    "built_in_frameworks": ["cuda"],
                    "run_command": '--model-path "{{model_path}}" --config "{{CONFIG}}"',
                    "entrypoint": "vendor-wrapper serve",
                    "env": {"MODE": "version", "ENDPOINT": "{{worker_ip}}"},
                }
            },
        }
    )
    server._get_deployment_metadata = lambda: types.SimpleNamespace(
        distributed=False, distributed_leader=True
    )
    server._get_serving_command_script = lambda env: None
    server._derive_max_model_len = lambda: None
    server._get_model_architecture = lambda: []
    server._get_selected_gpu_devices = lambda: []
    server._create_workload = Mock()
    server._update_model_instance = Mock()
    monkeypatch.setattr(server, "_should_disable_cuda_compat", lambda: False)

    server._backend_family = BackendEnum.SGLANG
    if managed:
        server._model.backend_parameters.append("--dp=2")
        server._model_instance.distributed_servers = DistributedServers(workloads=[])
        server._model_instance.ports = [4000, 4001, 4002, 4003]
        server._model_instance.named_ports = {
            '_sglang_engine_api': PortBand(base=4000),
            '_sglang_connecting': PortBand(base=4001),
            '_sglang_smg_api': PortBand(base=4002),
            '_sglang_smg_metrics': PortBand(base=4003),
        }

    server._start()

    workload = server._create_workload.call_args.kwargs
    assert workload["image"] == f"vendor/sglang:{version}"
    assert workload["command"] == ["vendor-wrapper", "serve"]
    args = workload["command_args"]
    assert args[:4] == ["--model-path", "/models/llm", "--config", "vendor config"]
    assert args[args.index("--dtype=float16") :] == [
        *server._model.backend_parameters,
        "--host",
        "192.168.50.10",
        "--port",
        "4000",
        "--served-model-name",
        "llm",
    ]
    assert "--uvicorn-access-log-exclude-prefixes" not in args
    assert "--enable-cache-report" not in args
    assert workload["env"]["MODE"] == "model"
    assert workload["env"]["ENDPOINT"] == "192.168.50.10"
    assert server._resolved_image_dependencies is None
    version_update, argv_update = server._update_model_instance.call_args_list
    assert version_update.kwargs == {"backend_version": version}
    assert argv_update.kwargs["injected_backend_parameters"]
    assert server._model.backend == "vendor-sglang"
    assert server._model.backend_version == version


def _configured_video_storage_env(
    monkeypatch,
    tmp_path,
    *,
    model_env=None,
    worker_env=None,
    backend="vLLM",
    categories=("video",),
    mirrored=False,
):
    monkeypatch.setattr(
        "gpustack.worker.backends.base.runtime_envs.GPUSTACK_RUNTIME_DEPLOY_MIRRORED_DEPLOYMENT",
        mirrored,
    )
    monkeypatch.setattr(
        "gpustack.worker.backends.base.filter_env_vars",
        lambda _env: dict(worker_env or {}),
    )
    server = _StubServer.__new__(_StubServer)
    server._model = types.SimpleNamespace(
        categories=list(categories),
        backend=backend,
        env=model_env,
    )
    server._model_instance = types.SimpleNamespace(id=4)
    server._config = types.SimpleNamespace(data_dir=str(tmp_path))
    server._should_disable_cuda_compat = lambda: False
    return server._get_configured_env()


@pytest.mark.parametrize("backend", ["vLLM", "SGLang"])
def test_video_uses_native_storage_defaults(monkeypatch, tmp_path, backend):
    env = _configured_video_storage_env(monkeypatch, tmp_path, backend=backend)
    assert "VLLM_OMNI_SERVER_STORAGE__PATH" not in env
    assert "VLLM_OMNI_SERVER_STORAGE__FILE_TTL" not in env
    assert not (tmp_path / "outputs").exists()


def test_video_respects_explicit_native_storage_config(monkeypatch, tmp_path):
    storage = {
        "VLLM_OMNI_SERVER_STORAGE__PATH": "/custom/videos",
        "VLLM_OMNI_SERVER_STORAGE__FILE_TTL": "60",
    }
    env = _configured_video_storage_env(monkeypatch, tmp_path, model_env=storage)
    assert {key: env[key] for key in storage} == storage


@pytest.mark.parametrize("executor_backend", ["mp", "ray"])
@pytest.mark.parametrize("vendor", ["ascend", "nvidia"])
def test_vllm_set_distributed_env_keeps_vllm_vars_and_delegates_common_env(
    executor_backend, vendor
):
    assert VLLMServer._set_ascend_env is InferenceServer._set_ascend_env

    server = VLLMServer.__new__(VLLMServer)
    server._model = types.SimpleNamespace(
        backend_parameters=["--distributed-executor-backend", executor_backend],
        backend_version=None,
        image_name=None,
    )
    server._model_instance = types.SimpleNamespace(
        ports=[40000, 40001, 40002, 40042, 40063],
        gpu_indexes=[0],
        gpu_type=None,
        distributed_servers=None,
        worker_id=1,
    )
    device = types.SimpleNamespace(
        index=0,
        vendor=vendor,
        type="cann" if vendor == "ascend" else "cuda",
        arch_family="Ascend910B4" if vendor == "ascend" else "Hopper",
    )
    server._worker = types.SimpleNamespace(
        id=1,
        ip="10.0.0.1",
        ifname="eth0",
        status=types.SimpleNamespace(gpu_devices=[device]),
    )
    server._resolve_multinode_shape = lambda _meta: "dp_only"

    env = {}
    server._set_distributed_env(env, types.SimpleNamespace())

    assert env["VLLM_HOST_IP"] == "10.0.0.1"
    if executor_backend == "mp":
        assert env["VLLM_DP_MASTER_PORT"] == "40063"
        assert env["VLLM_PORT"] == "40042"
    else:
        assert env["VLLM_PORT"] == "40063"
        assert env["RAY_LOG_TO_STDERR"] == "0"
        assert env["RAY_BACKEND_LOG_LEVEL"] == "warning"

    if vendor == "ascend":
        assert env["HCCL_IF_IP"] == "10.0.0.1"
        assert env["HCCL_SOCKET_IFNAME"] == "=eth0"
        assert env["GLOO_SOCKET_IFNAME"] == "eth0"
        assert env["TP_SOCKET_IFNAME"] == "eth0"
    else:
        assert env["NCCL_SOCKET_IFNAME"] == "=eth0"
        assert env["GLOO_SOCKET_IFNAME"] == "eth0"


@pytest.mark.parametrize("is_distributed", [False, True])
def test_sglang_inherits_shared_ascend_and_distributed_env(monkeypatch, is_distributed):
    assert SGLangServer._set_distributed_env is InferenceServer._set_distributed_env
    assert SGLangServer._set_ascend_env is InferenceServer._set_ascend_env

    monkeypatch.setattr(
        "gpustack.worker.backends.base.filter_env_vars", lambda _env: {}
    )
    server = SGLangServer.__new__(SGLangServer)
    server._config = None
    server._model = types.SimpleNamespace(
        env=None,
        disaggregation=None,
        extended_kv_cache=None,
    )
    server._model_spec = None
    server._model_path = None
    server._model_instance = types.SimpleNamespace(
        gpu_indexes=[0],
        gpu_type=None,
        distributed_servers=None,
        worker_id=1,
        role=None,
    )
    ascend_device = types.SimpleNamespace(
        index=0,
        vendor="ascend",
        type="cann",
        arch_family="Ascend910B4",
    )
    server._worker = types.SimpleNamespace(
        id=1,
        ip="10.0.0.1",
        ifname="eth0",
        status=types.SimpleNamespace(gpu_devices=[ascend_device]),
    )
    server._should_disable_cuda_compat = lambda: False
    server._pd_injection_resolved = False
    server._pd_injection_cache = None

    env = server._get_configured_env(is_distributed=is_distributed)

    assert env["TASK_QUEUE_ENABLE"] == "1"
    assert env["HCCL_CONNECT_TIMEOUT"] == "7200"
    assert env["HCCL_EXEC_TIMEOUT"] == "0"
    assert env["HCCL_OP_EXPANSION_MODE"] == "AIV"
    if is_distributed:
        assert env["HCCL_IF_IP"] == "10.0.0.1"
        assert env["HCCL_SOCKET_IFNAME"] == "=eth0"
        assert env["GLOO_SOCKET_IFNAME"] == "eth0"
        assert env["TP_SOCKET_IFNAME"] == "eth0"
    else:
        assert "HCCL_IF_IP" not in env
        assert "HCCL_SOCKET_IFNAME" not in env
        assert "GLOO_SOCKET_IFNAME" not in env
        assert "TP_SOCKET_IFNAME" not in env


@pytest.mark.parametrize("arch_family", ["Ascend950PR", "Ascend950DT"])
def test_set_ascend_env_skips_aiv_expansion_on_ascend_a5(arch_family):
    server = _StubServer.__new__(_StubServer)
    server._get_selected_gpu_devices = lambda: [_gpu("ascend", arch_family)]

    env: dict[str, str] = {}
    server._set_ascend_env(env)
    assert env["HCCL_EXEC_TIMEOUT"] == "0"
    assert "HCCL_OP_EXPANSION_MODE" not in env

    explicit_env = {"HCCL_OP_EXPANSION_MODE": "AIV"}
    server._set_ascend_env(explicit_env)
    assert explicit_env["HCCL_OP_EXPANSION_MODE"] == "AIV"


@pytest.mark.parametrize("engine", _ENGINE_SETUP)
@pytest.mark.parametrize("insecure", [None, "false"])
def test_managed_engine_uses_instance_capability_at_local_receiver(
    tmp_path, engine, insecure
):
    from gpustack.observability.trace_proxy import trace_token

    launch, _ = _capture_observable_engine_launch(
        tmp_path,
        engine,
        logs=False,
        traces=True,
        local_trace_proxy=True,
        model_env={"OTEL_EXPORTER_OTLP_TRACES_INSECURE": insecure} if insecure else {},
    )
    args = launch["command_args"]
    assert args[args.index("--otlp-traces-endpoint") + 1] == "127.0.0.1:45123"
    assert launch["env"]["OTEL_EXPORTER_OTLP_TRACES_INSECURE"] == "true"
    assert launch["env"]["OTEL_EXPORTER_OTLP_TRACES_HEADERS"] == (
        "x-gpustack-trace-token="
        + trace_token({"Authorization": "Bearer worker-key"}, 1, 1)
    )


@pytest.mark.parametrize("engine", _ENGINE_SETUP)
@pytest.mark.parametrize("local_proxy", [False, True])
def test_external_engine_trace_settings_keep_tls_choice(tmp_path, engine, local_proxy):
    env = {"OTEL_EXPORTER_OTLP_TRACES_INSECURE": "false"}
    if local_proxy:
        env["OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"] = "https://collector:4317"
    launch, _ = _capture_observable_engine_launch(
        tmp_path, engine, model_env=env, local_trace_proxy=local_proxy
    )
    assert all(launch["env"][key] == value for key, value in env.items())
    assert "OTEL_EXPORTER_OTLP_TRACES_HEADERS" not in launch["env"]


def test_cache_waiver_respects_automatic_offload_guards():
    from gpustack.validation.scheduler import EngineValidation

    backend = _vllm_backend_with_kv_cache(
        ExtendedKVCacheConfig(enabled=True, ram_size=20),
        backend_version="0.20.0",
    )
    backend._model_instance.scheduler_validation_result = EngineValidation(mode="warn")
    args = backend._build_local_kv_cache_arguments("ascend", "Ascend910B3")
    assert "SimpleCPUOffloadConnector" in args[1]
    assert not backend._build_local_kv_cache_arguments("ascend", "Ascend310P3")
    for version in ("0.20.0", "0.34.0"):
        backend._model.backend_version = version
        for flag in ("--no-enable-prefix-caching", "--pp=2"):
            backend._model.backend_parameters = [flag]
            assert not backend._build_local_kv_cache_arguments("ascend", "Ascend910B3")


def test_sglang_worker_rechecks_resolved_version_with_server_mode(config, caplog):
    from gpustack.validation.scheduler import EngineValidation
    from gpustack.routes.models import _validate_sglang_smg_policy

    backend = _managed_sglang_backend()
    backend._model.backend_version = "0.5.21"
    backend._model.backend_parameters = ["--tp=8", "--attn-dp-size=8"]
    backend._model.scheduler_validation = "warn"
    warnings = []
    _validate_sglang_smg_policy(backend._model, validation_warnings=warnings)
    assert len(warnings) == 1 and "0.5.22" in warnings[0]
    backend._model_instance.scheduler_validation_result = EngineValidation(mode="warn")
    backend._model.scheduler_validation = "strict"
    backend._get_deployment_metadata = lambda: types.SimpleNamespace(
        distributed=False, distributed_leader=True
    )
    backend._get_configured_env = lambda **kwargs: {}
    backend._get_configured_image = lambda: "runner:auto"
    backend._resolved_image_dependencies = {"sglang-router": "0.3.2"}
    backend._get_configured_entrypoint = lambda _: ["sglang", "serve"]
    backend._get_serving_command_script = lambda env: None
    backend._get_serving_port = lambda: 40000
    backend._model_path = "/models/sg"
    backend._config = config
    backend._model_spec = backend._model
    backend.inference_backend = None
    backend._get_model_architecture = lambda: []
    backend._get_selected_gpu_devices = lambda: []
    backend._model_instance.named_ports["_sglang_connecting"] = PortBand(
        base=40001, count=14
    )
    backend._update_model_instance = lambda *args, **kwargs: None
    commands = []
    backend._create_workload = lambda **kwargs: commands.append(kwargs["command_args"])
    backend._start()
    assert "--attn-dp-size=8" in commands[0]
    assert "0.5.22" in caplog.text
    backend._model.scheduler_validation = "warn"
    for decision in (EngineValidation(mode="strict"), None):
        backend._model_instance.scheduler_validation_result = decision
        with pytest.raises(ValueError, match="0.5.22"):
            backend._start()


@pytest.mark.parametrize(
    "backend, version, devices, params, distributed, disabled, expected",
    [
        ("vllm", "0.35.0", ["cann"], [], False, False, True),
        (
            "vllm",
            "0.35.0",
            ["cann", "cann"],
            ["--tensor-parallel-size=2"],
            False,
            False,
            True,
        ),
        (
            "vllm",
            "0.35.0",
            ["cann", "cann"],
            ["--pipeline-parallel-size=2"],
            False,
            False,
            True,
        ),
        ("vllm", "0.35.0", ["cann", "cann"], [], True, False, False),
        (
            "vllm",
            "0.35.0",
            ["cann"],
            ["--additional-config.weight_nz_mode=1"],
            False,
            False,
            False,
        ),
        ("vllm", "0.35.0", ["cann"], [], False, True, False),
        ("sglang", "0.5.22", ["cann"], [], False, False, False),
        ("vllm", "0.35.0", ["rocm"], [], False, False, False),
        ("vllm", "0.35.0", ["cuda"], [], False, False, True),
    ],
)
def test_standard_native_sleep_supports_ascend_vllm(
    backend, version, devices, params, distributed, disabled, expected
):
    from gpustack.schemas.autoscaling import AutoscalingPolicy, AutoscalingSleep
    from gpustack.schemas.models import ComputedResourceClaim

    backend_class = VLLMServer if backend == "vllm" else SGLangServer
    engine = object.__new__(backend_class)
    engine._model = new_model(
        1,
        "m",
        huggingface_repo_id="org/m",
        backend=BackendEnum.VLLM if backend == "vllm" else BackendEnum.SGLANG,
        backend_version=version,
        backend_parameters=params,
        autoscaling_policy=AutoscalingPolicy(
            enabled=True, sleep=AutoscalingSleep(enabled=True)
        ),
    )
    engine._model_instance = new_model_instance(
        1,
        "m-1",
        1,
        worker_id=1,
        gpu_indexes=list(range(len(devices))),
        computed_resource_claim=ComputedResourceClaim(native_sleep_disabled=disabled),
    )
    if distributed:
        engine._model_instance.distributed_servers = DistributedServers(
            subordinate_workers=[ModelInstanceSubordinateWorker(worker_id=2)]
        )
    engine._get_selected_gpu_devices = lambda: [
        types.SimpleNamespace(type=kind) for kind in devices
    ]
    assert engine._enable_native_sleep() is expected


@pytest.mark.parametrize(
    "mirrored,container", [(False, False), (True, True), (False, True)]
)
def test_ascend_compile_cache_persists_compatible_paths_and_mounts(
    tmp_path,
    monkeypatch,
    mirrored,
    container,
):
    monkeypatch.setattr(
        "gpustack_runtime.envs.GPUSTACK_RUNTIME_DEPLOY_MIRRORED_DEPLOYMENT", mirrored
    )
    monkeypatch.setattr(
        "gpustack.worker.backends.base._in_container", lambda: container
    )
    backend = object.__new__(VLLMServer)
    backend._config = types.SimpleNamespace(cache_dir=str(tmp_path))
    backend._model_path = None
    backend._model = types.SimpleNamespace(volume_mounts=None)
    backend._pd_injection = lambda: None
    backend._get_selected_gpu_devices = lambda: []
    env = {}
    backend._set_cache_env(env, "VLLM_CACHE_ROOT", "vllm")
    backend._set_ascend_env(env)
    targets = {
        "VLLM_CACHE_ROOT": "vllm",
        "TRITON_CACHE_DIR": "triton",
        "ASCEND_CACHE_PATH": "ascend",
        "TORCHAIR_CACHE_HOME": "torchair",
    }
    paths = {str(tmp_path / name) for name in targets.values()}
    for key, name in targets.items():
        assert env[key] == str(tmp_path / name)
        assert (tmp_path / name).is_dir()
    mounts = {item.path for item in backend._get_configured_mounts()}
    assert mounts == (set() if mirrored or container else paths)


def test_ascend_compile_cache_respects_overrides_and_checks_each_directory(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("TRITON_CACHE_DIR", "/worker/triton")
    backend = object.__new__(VLLMServer)
    backend._config = types.SimpleNamespace(cache_dir=str(tmp_path))
    backend._get_selected_gpu_devices = lambda: []
    checked = []

    def writable(path, uid, gid):
        checked.append((path, uid, gid))
        return not path.endswith("/torchair")

    monkeypatch.setattr("gpustack.worker.backends.base.writable_by", writable)
    env = {
        "ASCEND_CACHE_PATH": "/engine/ascend",
        "GPUSTACK_MODEL_RUNTIME_UID": "101",
        "GPUSTACK_MODEL_RUNTIME_GID": "102",
    }
    backend._set_ascend_env(env)
    assert env["TRITON_CACHE_DIR"] == "/worker/triton"
    assert env["ASCEND_CACHE_PATH"] == "/engine/ascend"
    assert "TORCHAIR_CACHE_HOME" not in env
    assert checked == [(str(tmp_path / "torchair"), 101, 102)]
    assert not (tmp_path / "triton").exists()
    assert not (tmp_path / "ascend").exists()

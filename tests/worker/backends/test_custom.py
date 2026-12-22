import json
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest

from gpustack.schemas.models import DisaggregationSpec, RoleSpec
from gpustack.server.pd.mode_catalog import get_pd_mode, load_pd_modes
from gpustack.utils.model_instance_workers import WORKLOAD_RESTART_COUNT_LABEL
from gpustack.utils.pd_router_launch import resolve_router_launch
from gpustack.worker.backends.custom import CustomServer
from gpustack.worker.pd_router import PeerAddress, render_router


@pytest.fixture
def create_custom_workload(monkeypatch):
    load_pd_modes()

    def create(
        role="router",
        disaggregated=True,
        user_provided=False,
        command=None,
        arguments=None,
        image="gpustack/runner:test",
        router_image=None,
        model_image=None,
        router_command=None,
        router_backend=None,
        mode="vllm-nixl",
        definition=None,
        return_plan=False,
        env=None,
        log_collection=False,
        log_endpoint="http://otel/v1/logs",
        trace_endpoint=None,
        local_trace_proxy=False,
        trace_tls=False,
        deployment_env=None,
        return_container=False,
        frozen_image_source=None,
        command_script=None,
    ):
        backend = CustomServer.__new__(CustomServer)
        backend._model_spec = SimpleNamespace(
            image_name=model_image,
            env=deployment_env,
            disaggregation=(DisaggregationSpec(mode=mode) if disaggregated else None),
            roles=[
                RoleSpec(
                    name="router",
                    backend=router_backend,
                    image_name=router_image
                    or ("custom/router:latest" if user_provided else None),
                    run_command=router_command
                    or ("custom-router" if user_provided else None),
                )
            ],
        )
        if frozen_image_source:
            backend._model_spec._frozen_pd_mode = get_pd_mode(mode)
            backend._model_spec._frozen_pd_router = SimpleNamespace(
                backend=router_backend,
                backend_version="0.1.17",
                image_source=frozen_image_source,
            )
        backend._model = SimpleNamespace(**vars(backend._model_spec))
        backend._model.env = dict(env or {})
        backend._model.image_name = (
            router_image or (model_image if router_backend is None else None) or image
        )
        backend._model.backend_version = None
        backend.inference_backend = definition
        backend._router_launch = resolve_router_launch(backend._model_spec)
        backend._config = SimpleNamespace(
            log_otlp_ca_file=None,
            log_otlp_authorization=None,
            log_pod_release=None,
            log_otlp_endpoint=log_endpoint if log_collection else None,
            effective_trace_otlp_endpoint=trace_endpoint,
            _local_trace_proxy_endpoint=trace_endpoint if local_trace_proxy else None,
            get_trace_tls_dir=lambda: "/run/otel/tls" if trace_tls else None,
        )
        backend._clientset = SimpleNamespace(
            headers={"Authorization": "Bearer worker-key"}
        )
        backend._model_instance = SimpleNamespace(
            id=7, name="test-router", model_id=42, role=role, restart_count=3
        )
        backend._get_configured_image = lambda: backend._model.image_name
        backend._get_configured_resources = lambda: {}
        backend._get_configured_mounts = lambda: []
        backend._get_configured_ports = lambda: []
        backend._host_ipc_enabled = lambda: False
        backend._transform_workload_plan = lambda plan, **_: plan
        workloads = []
        monkeypatch.setattr(
            "gpustack.worker.backends.custom.create_workload", workloads.append
        )
        backend._create_workload(
            deployment_metadata=SimpleNamespace(name="test-router"),
            command=command,
            command_script=command_script,
            command_args=(
                arguments
                if arguments is not None
                else ["vllm-router", "--model", "a model", "--port", "40006"]
            ),
            env=dict(env or {}),
        )
        container = workloads[0].containers[0]
        if return_plan:
            return workloads[0]
        return container if return_container else container.execution

    return create


@pytest.mark.parametrize('role', ['router', 'decode'])
def test_router_workload_carries_its_restart_count(create_custom_workload, role):
    plan = create_custom_workload(role=role, return_plan=True)
    assert (plan.labels or {}).get(WORKLOAD_RESTART_COUNT_LABEL) == (
        '3' if role == 'router' else None
    )


@pytest.mark.parametrize("command", [None, ["tini", "--"]])
def test_managed_router_wraps_the_original_command(create_custom_workload, command):
    execution = create_custom_workload(command=command)

    assert execution.command_script is None
    router_command = execution.command or execution.args[:4]
    assert router_command[:2] == ["/bin/sh", "-c"]
    assert router_command[3] == "gpustack-pd-router"
    actual_args = execution.args if command else execution.args[4:]
    assert actual_args == (command or []) + [
        "vllm-router",
        "--model",
        "a model",
        "--port",
        "40006",
    ]


@pytest.mark.parametrize("source", ["engine", "role_catalog", "backend_version"])
def test_bound_router_wraps_only_the_bundled_engine_image(
    create_custom_workload, source
):
    execution = create_custom_workload(
        frozen_image_source=source,
        router_image="example/runner@sha256:" + "a" * 64,
    )
    if source == "engine":
        assert execution.args[:2] == ["/bin/sh", "-c"]
    else:
        assert execution.command == ["vllm-router"]


@pytest.mark.parametrize(
    "options, json_logs",
    [
        ({"log_collection": False}, False),
        ({"log_endpoint": "http://collector:4318"}, False),
        ({"mode": "vllm-nixl"}, False),
        ({"mode": "sglang-nixl"}, False),
        ({"role": "prefill"}, False),
        ({"image": "gpustack/runner:cuda13.0-sglang0.5.21"}, True),
        ({"image": "mirror.example/team/sglang:custom"}, True),
        (
            {
                "router_image": "gpustack/runner@sha256:" + "a" * 64,
                "frozen_image_source": "engine",
            },
            True,
        ),
        ({"router_image": "custom/runner:cuda13.0-sglang0.5.22"}, False),
        ({"model_image": "custom/runner:cuda13.0-sglang0.5.22"}, False),
        ({"router_command": "custom-router"}, False),
        ({"command": ["tini", "--"]}, False),
        ({"arguments": ["smg", "launch"]}, False),
        ({"env": {"PYPI_PACKAGES_INSTALL": "sglang-router==0.2.0"}}, False),
        ({}, True),
        ({"trace_endpoint": "collector:4317", "log_collection": False}, False),
        ({"trace_endpoint": "collector:4317"}, True),
        ({"env": {"RUST_LOG": "smg=warn"}}, True),
        (
            {
                "arguments": [
                    "python3",
                    "-m",
                    "sglang_router.launch_router",
                    "--log-level=warn",
                ]
            },
            True,
        ),
        (
            {
                "arguments": [
                    "python3",
                    "-m",
                    "sglang_router.launch_router",
                    "--json-log",
                ]
            },
            True,
        ),
    ],
)
def test_managed_sglang_router_request_logging(
    create_custom_workload, options, json_logs
):
    image = "gpustack/runner:cuda13.0-sglang0.5.22"
    plan = render_router(
        get_pd_mode("sglang-mooncake"),
        {
            "worker_ip": "10.0.0.1",
            "port": 40006,
            "ports.prometheus": 40007,
            "runner_image": image,
        },
        {
            "prefill": [PeerAddress("10.0.0.2", 40006, {"bootstrap": 8998})],
            "decode": [PeerAddress("10.0.0.3", 40006)],
        },
    )
    defaults = dict(
        image=image,
        arguments=plan.command,
        mode="sglang-mooncake",
        log_collection=True,
    )
    container = create_custom_workload(**{**defaults, **options}, return_container=True)

    env = {item.name: item.value for item in container.envs}
    args = container.execution.args
    assert args.count("--json-log") == int(json_logs)
    # The bundled router preserves the incoming trace only with its exporter off.
    assert {arg.partition("=")[0] for arg in args}.isdisjoint(
        {"--enable-trace", "--otlp-traces-endpoint"}
    )
    default_filter = (
        "smg=info,smg::observability::events=debug"
        if json_logs and "--log-level=warn" not in args
        else None
    )
    assert env.get("RUST_LOG") == options.get("env", {}).get("RUST_LOG", default_filter)


@pytest.mark.parametrize("log_collection", [False, True])
@pytest.mark.parametrize(
    "image",
    [
        "mirror.example/team/runner:cuda13.0-vllm0.32.0",
        "gpustack/runner:cuda13.0-vllm0.31.0",
        "gpustack/runner:cuda13.0-vllm0.33.0",
        "mirror.example/team/vllm:custom",
    ],
)
@pytest.mark.parametrize("local_proxy", [False, True])
def test_managed_vllm_router_launches_native_tracing(
    create_custom_workload, monkeypatch, log_collection, image, local_proxy
):
    endpoint = "127.0.0.1:45123" if local_proxy else "collector:4317"
    router_args = [
        "--vllm-pd-disaggregation",
        "--enable-igw",
        "--prefill",
        "http://prefill:8000",
        "--decode",
        "http://decode:8000",
    ]
    container = create_custom_workload(
        image=image,
        arguments=["vllm-router", *router_args],
        trace_endpoint=endpoint,
        local_trace_proxy=local_proxy,
        log_collection=log_collection,
        env={
            "OTEL_RESOURCE_ATTRIBUTES": "deployment.environment=qa,gpustack.model_id=1",
            "OTEL_EXPORTER_OTLP_PROTOCOL": "http/protobuf",
            "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL": "grpc",
            "OTEL_EXPORTER_OTLP_TRACES_INSECURE": "false",
        },
        return_container=True,
    )
    env = {item.name: item.value for item in container.envs}
    assert env["OTEL_EXPORTER_OTLP_TRACES_INSECURE"] == (
        "true" if local_proxy else "false"
    )
    assert env["OTEL_RESOURCE_ATTRIBUTES"] == (
        "deployment.environment=qa,gpustack.engine_instance_id=7,"
        "gpustack.engine_instance_name=test-router,"
        "gpustack.model_id=42,gpustack.engine_role=router"
    )
    execution = container.execution
    assert execution.args[:2] == ["/bin/sh", "-c"]
    assert execution.args[4:6] == ["python3", "-c"]
    script = execution.args[6]
    assert execution.args[7:] == [endpoint, *router_args]

    parsed_args = SimpleNamespace()
    launched = []

    def parse_router_args(args):
        assert args == router_args
        return parsed_args

    launcher = ModuleType("vllm_router.launch_router")
    launcher.parse_router_args = parse_router_args
    launcher.launch_router = launched.append
    monkeypatch.setitem(sys.modules, launcher.__name__, launcher)
    monkeypatch.setattr(sys, "argv", ["-c", *execution.args[7:]])
    exec(script, {})
    assert launched == [parsed_args]
    assert vars(parsed_args) == dict(enable_trace=True, otlp_traces_endpoint=endpoint)


def test_managed_vllm_router_skips_direct_tls_collector(create_custom_workload):
    args = ["vllm-router", "--vllm-pd-disaggregation", "--enable-igw"]
    container = create_custom_workload(
        arguments=args,
        trace_endpoint="collector:4317",
        trace_tls=True,
        return_container=True,
    )
    assert container.execution.args[4:] == args
    assert not container.envs


def test_managed_vllm_router_tracing_falls_back_on_missing_python_entrypoint(
    create_custom_workload, monkeypatch
):
    router_args = ["--vllm-pd-disaggregation", "--enable-igw"]
    container = create_custom_workload(
        image="gpustack/runner:cuda13.0-vllm0.32.0",
        arguments=["vllm-router", *router_args],
        trace_endpoint="collector:4317",
        return_container=True,
    )
    script = container.execution.args[6]
    monkeypatch.setattr(sys, "argv", ["-c", *container.execution.args[7:]])

    # Missing Python tracing helper falls back to the plain CLI via execvp.
    empty_launcher = ModuleType("vllm_router.launch_router")
    monkeypatch.setitem(sys.modules, empty_launcher.__name__, empty_launcher)
    exec_calls = []

    class _ExecInvoked(BaseException):
        pass

    def fake_execvp(file, args):
        exec_calls.append((file, args))
        raise _ExecInvoked()

    monkeypatch.setattr("os.execvp", fake_execvp)
    with pytest.raises(_ExecInvoked):
        exec(script, {})
    assert exec_calls == [("vllm-router", ["vllm-router", *router_args])]

    # Unrelated transitive ImportError must propagate rather than silently falling back.
    broken_dep_launcher = ModuleType("vllm_router.launch_router")

    def _raise_dep_error(_name):
        raise ImportError("missing transitive dependency", name="some_missing_dep")

    broken_dep_launcher.__getattr__ = _raise_dep_error
    monkeypatch.setitem(sys.modules, broken_dep_launcher.__name__, broken_dep_launcher)
    with pytest.raises(ImportError, match="missing transitive dependency"):
        exec(script, {})

    # Real startup failures inside launch_router must propagate rather than falling back.
    failing_launcher = ModuleType("vllm_router.launch_router")
    failing_launcher.parse_router_args = lambda args: SimpleNamespace()

    def fail_launch(_args):
        raise RuntimeError("router failed to bind")

    failing_launcher.launch_router = fail_launch
    monkeypatch.setitem(sys.modules, failing_launcher.__name__, failing_launcher)
    with pytest.raises(RuntimeError, match="router failed to bind"):
        exec(script, {})


@pytest.mark.parametrize(
    "overrides",
    [
        {"trace_endpoint": None},
        {"deployment_env": {"GPUSTACK_DISABLE_ENGINE_TRACING": "1"}},
        {"router_command": "vllm-router"},
        {"command": ["tini", "--"]},
        {"arguments": ["custom-launcher", "vllm-router"]},
        {"router_image": "custom/runner:cuda13.0-vllm0.32.0"},
        {"model_image": "custom/runner:cuda13.0-vllm0.32.0"},
        {"env": {"PYPI_PACKAGES_INSTALL": "vllm-router==0.1.17"}},
        {"env": {"OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "custom:4317"}},
        {"env": {"OTEL_EXPORTER_OTLP_ENDPOINT": "custom:4317"}},
        {"env": {"OTEL_EXPORTER_OTLP_TRACES_PROTOCOL": "http/protobuf"}},
        {"env": {"OTEL_EXPORTER_OTLP_PROTOCOL": "http/protobuf"}},
        {"arguments": ["vllm-router", "--otlp-traces-endpoint=custom:4317"]},
        {"arguments": ["vllm-router", "--enable-trace"]},
    ],
)
@pytest.mark.parametrize("local_proxy", [False, True])
def test_router_retains_existing_command_when_tracing_is_not_injected(
    create_custom_workload, overrides, local_proxy
):
    options = {
        "image": "gpustack/runner:cuda13.0-vllm0.32.0",
        "trace_endpoint": "collector:4317",
        "local_trace_proxy": local_proxy,
        "arguments": ["vllm-router", "--enable-igw"],
        **overrides,
    }
    container = create_custom_workload(**options, return_container=True)
    assert {item.name: item.value for item in container.envs} == options.get("env", {})
    execution = container.execution
    actual_args = (execution.command or []) + execution.args
    if actual_args[:2] == ["/bin/sh", "-c"]:
        actual_args = actual_args[4:]
    assert actual_args == options.get("command", []) + options["arguments"]


def test_router_keeps_the_image_entrypoint(create_custom_workload):
    execution = create_custom_workload()

    assert execution.command is None
    assert execution.command_script is None
    assert execution.args[:2] == ["/bin/sh", "-c"]


@pytest.mark.parametrize(
    "image",
    [
        "quay.io/gpustack/runner:cuda12.9-vllm0.27.1",
        "registry.example.com:5000/mirror/gpustack/runner@sha256:abcdef",
    ],
)
def test_runner_mirrors_receive_the_router_wrapper(create_custom_workload, image):
    execution = create_custom_workload(image=image)

    assert execution.args[:2] == ["/bin/sh", "-c"]


@pytest.mark.parametrize(
    "image",
    [
        "custom/router:latest",
        "ghcr.io/gpustack/vllm-router:0.1.15",
        "gpustack/gpustack:v2.3.0",
        "registry.example.com:5000/team/renamed-router:latest",
    ],
)
def test_managed_router_wrapping_does_not_depend_on_image_name(
    create_custom_workload, image
):
    execution = create_custom_workload(image=image)

    assert execution.command is None
    assert execution.command_script is None
    assert execution.args[:2] == ["/bin/sh", "-c"]
    assert execution.args[4:] == [
        "vllm-router",
        "--model",
        "a model",
        "--port",
        "40006",
    ]


def test_managed_router_requires_a_command(create_custom_workload):
    with pytest.raises(ValueError, match="Managed PD router requires.*command"):
        create_custom_workload(arguments=[])


@pytest.mark.parametrize(
    "role, disaggregated, user_provided",
    [
        (None, False, False),
        ("router", False, False),
        ("prefill", True, False),
        ("decode", True, False),
        ("router", True, True),
    ],
)
def test_other_custom_workloads_keep_their_execution(
    create_custom_workload, role, disaggregated, user_provided
):
    execution = create_custom_workload(
        role=role,
        disaggregated=disaggregated,
        user_provided=user_provided,
        command=["tini", "--"],
    )

    assert execution.command_script is None
    assert execution.command == ["tini", "--"]
    assert execution.args == [
        "vllm-router",
        "--model",
        "a model",
        "--port",
        "40006",
    ]


def _run_router(execution, soft, hard):
    import resource

    _, inherited_hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if inherited_hard != resource.RLIM_INFINITY:
        hard = min(hard, inherited_hard)
    soft = min(soft, hard)
    bootstrap = (
        "import os, resource, sys; "
        "resource.setrlimit(resource.RLIMIT_NOFILE, "
        "(int(sys.argv[1]), int(sys.argv[2]))); "
        "os.execv(sys.argv[3], sys.argv[3:])"
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            bootstrap,
            str(soft),
            str(hard),
            *(execution.command or []),
            *execution.args,
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )
    return result, (soft, hard)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX resource limits")
@pytest.mark.parametrize("mode", ["vllm-nixl", "sglang-mooncake", "sglang-nixl"])
@pytest.mark.parametrize("explicit_entrypoint", [False, True])
@pytest.mark.parametrize("image_source", ["role", "deployment", "both"])
@pytest.mark.parametrize(
    "router_image",
    [
        "custom/router:distroless",
        "registry.example.com:5000/mirror/gpustack/runner@sha256:abcdef",
    ],
)
def test_image_override_runs_directly_without_a_shell(
    create_custom_workload, mode, explicit_entrypoint, image_source, router_image
):
    arguments = ["a model", "$(exit 23)", "--port", "40006"]
    probe = (
        "import json, resource, sys; "
        "print(json.dumps({'limits': resource.getrlimit(resource.RLIMIT_NOFILE), "
        "'args': sys.argv[1:]}))"
    )
    command = [sys.executable, "-c", probe]
    execution = create_custom_workload(
        mode=mode,
        router_image=router_image if image_source in ("role", "both") else None,
        model_image=router_image if image_source in ("deployment", "both") else None,
        command=command if explicit_entrypoint else None,
        arguments=arguments if explicit_entrypoint else command + arguments,
    )

    assert execution.command_script is None
    assert execution.command == (command if explicit_entrypoint else command[:1])
    assert execution.args == (
        arguments if explicit_entrypoint else command[1:] + arguments
    )

    result, limits = _run_router(execution, 1024, 524288)

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "limits": list(limits),
        "args": arguments,
    }


@pytest.mark.parametrize(
    ("role", "mode", "privileged"),
    [
        ("router", "vllm-nixl", False),
        ("router", "sglang-mooncake", False),
        ("router", "custom", False),
        ("prefill", "custom", True),
    ],
)
def test_router_workloads_run_without_privilege(
    create_custom_workload, role, mode, privileged
):
    execution = create_custom_workload(role=role, mode=mode)

    assert execution.privileged is privileged


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX resource limits")
@pytest.mark.parametrize("mode", ["vllm-nixl", "sglang-mooncake", "sglang-nixl"])
@pytest.mark.parametrize("explicit_entrypoint", [False, True])
@pytest.mark.parametrize(
    "soft, hard",
    [
        (1024, 524288),
        (65536, 524288),
        (131072, 524288),
    ],
)
def test_router_process_receives_limits_and_literal_arguments(
    create_custom_workload, mode, explicit_entrypoint, soft, hard
):
    arguments = ["a model", "$(exit 23)", "--port", "40006"]
    probe = (
        "import json, resource, sys; "
        "print(json.dumps({'limits': resource.getrlimit(resource.RLIMIT_NOFILE), "
        "'args': sys.argv[1:]}))"
    )
    command = [sys.executable, "-c", probe]
    execution = create_custom_workload(
        mode=mode,
        command=command if explicit_entrypoint else None,
        arguments=arguments if explicit_entrypoint else command + arguments,
    )

    result, (soft, hard) = _run_router(execution, soft, hard)
    expected_soft = max(soft, min(65536, hard))

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "limits": [expected_soft, hard],
        "args": arguments,
    }
    assert f"soft={expected_soft}" in result.stderr
    assert f"hard={hard}" in result.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX resource limits")
@pytest.mark.parametrize("hard", [1024, 4096])
def test_router_uses_the_available_hard_limit(create_custom_workload, hard):
    probe = (
        "import json, resource; "
        "print(json.dumps(resource.getrlimit(resource.RLIMIT_NOFILE)))"
    )
    execution = create_custom_workload(arguments=[sys.executable, "-c", probe])

    result, (_, hard) = _run_router(execution, 1024, hard)

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [hard, hard]
    assert "using the hard limit" in result.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell")
def test_router_refuses_to_start_if_nofile_adjustment_is_denied(
    create_custom_workload,
):
    script = create_custom_workload().args[2]
    denied = (
        'ulimit() { case "$*" in -Sn) echo 1024;; -Hn) echo 65536;; '
        '*) return 1;; esac; }\n'
    )

    result = subprocess.run(
        ["/bin/sh", "-c", denied + script, "router", "printf", "started"],
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert result.returncode != 0
    assert result.stdout == ""
    assert "Failed to raise PD router nofile soft limit" in result.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell")
def test_router_keeps_an_unlimited_soft_limit(create_custom_workload):
    execution = create_custom_workload()
    script = execution.args[2]
    unlimited = 'ulimit() { [ "$#" -eq 1 ] || return 1; printf "%s\\n" unlimited; }\n'

    result = subprocess.run(
        ["/bin/sh", "-c", unlimited + script, "router", "printf", "started"],
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout == "started"
    assert "soft=unlimited, hard=unlimited" in result.stderr


def test_router_template_argv_is_not_rendered_a_second_time():
    import shlex
    from unittest.mock import MagicMock

    load_pd_modes()
    backend = CustomServer.__new__(CustomServer)
    args = [
        'my-router',
        '--label',
        'literal {{port}} with spaces;$(data)',
        '--port',
        '80',
    ]
    backend._model = SimpleNamespace(
        run_command=shlex.join(args),
        disaggregation=DisaggregationSpec(mode='vllm-nixl'),
        roles=[
            RoleSpec(
                name='router',
                image_name='custom:router',
                run_command='my-router --label {{model_name}} --port {{port}}',
            )
        ],
    )
    backend._model_instance = SimpleNamespace(role='router')
    backend.inference_backend = MagicMock()
    backend._get_selected_gpu_devices = lambda: []
    backend._flatten_backend_param = lambda: []
    backend._get_injected_backend_parameters = lambda *args: []
    assert backend._build_command_args()[0] == args
    backend.inference_backend.replace_command_param.assert_not_called()


@pytest.mark.parametrize("mode", ["vllm-nixl", "custom"])
def test_router_template_overrides_the_images_entrypoint(create_custom_workload, mode):
    execution = create_custom_workload(
        mode=mode,
        router_image="upstream/router:latest",
        router_command="my-router --port {{port}}",
        arguments=["my-router", "--port", "40006"],
    )
    # An application ENTRYPOINT in the image must not receive its own binary
    # name as a positional argument. The template is the full command.
    assert execution.command == ["my-router"]
    assert execution.args == ["--port", "40006"]


@pytest.mark.parametrize("entrypoint", [None, ["tini", "--"]])
def test_independent_router_startup_ignores_the_parent_image(
    create_custom_workload, entrypoint
):
    baseline = create_custom_workload(router_backend="vLLM", command=entrypoint)
    changed = create_custom_workload(
        router_backend="vLLM", command=entrypoint, model_image="unused:parent"
    )
    assert changed.command == baseline.command
    assert changed.args == baseline.args
    assert "gpustack-pd-router" in (changed.command or changed.args)


def test_role_router_argv_uses_the_source_template_for_command_ownership():
    import shlex
    from unittest.mock import MagicMock

    load_pd_modes()
    backend = CustomServer.__new__(CustomServer)
    backend._model_spec = SimpleNamespace(
        run_command="router --label {{model_name}} --peers {{decode_urls | join(',')}}",
        disaggregation=DisaggregationSpec(mode='custom'),
        roles=[
            RoleSpec(
                name='router',
                run_command="router --label {{model_name}} --peers {{decode_urls | join(',')}}",
            )
        ],
    )
    argv = ['router', '--label', 'literal {{port}}', '--peers', 'http://10.0.0.1:80']
    backend._model = SimpleNamespace(
        **{**vars(backend._model_spec), 'run_command': shlex.join(argv)}
    )
    backend._model_instance = SimpleNamespace(role='router')
    backend.inference_backend = MagicMock()
    backend._flatten_backend_param = lambda: []
    backend._get_injected_backend_parameters = lambda *args: []
    assert backend._build_command_args()[0] == argv
    backend.inference_backend.replace_command_param.assert_not_called()


@pytest.mark.parametrize('rendered_command', ['', '   ', "''"])
@pytest.mark.parametrize('image', [None, 'upstream:router'])
def test_router_parameters_cannot_supply_a_missing_executable(rendered_command, image):
    from unittest.mock import MagicMock

    backend = CustomServer.__new__(CustomServer)
    backend._model_spec = SimpleNamespace(
        disaggregation=DisaggregationSpec(mode='vllm-nixl'),
        roles=[RoleSpec(name='router', backend='Custom', image_name=image)],
    )
    backend._model = SimpleNamespace(run_command=rendered_command)
    backend._model_instance = SimpleNamespace(role='router')
    backend.inference_backend = None
    backend._flatten_backend_param = MagicMock(return_value=['--host', '10.0.0.3'])
    backend._get_injected_backend_parameters = lambda *args: []
    with pytest.raises(ValueError, match='Managed PD router requires.*command'):
        backend._build_command_args()
    backend._flatten_backend_param.assert_not_called()


def _ascend_device(index=0, arch_family="Ascend910B4"):
    return SimpleNamespace(
        index=index,
        vendor="ascend",
        type="cann",
        arch_family=arch_family,
    )


def _nvidia_device(index=0):
    return SimpleNamespace(
        index=index,
        vendor="nvidia",
        type="cuda",
        arch_family="Hopper",
    )


def _custom_env_server(
    *,
    gpu_devices,
    gpu_indexes,
    worker_ip="10.0.0.1",
    worker_ifname="eth0",
    worker_id=1,
    model_env=None,
    role=None,
):
    backend = CustomServer.__new__(CustomServer)
    backend._model = SimpleNamespace(env=model_env, disaggregation=None, roles=[])
    backend._model_spec = None
    backend._model_path = None
    backend._model_instance = SimpleNamespace(
        role=role,
        gpu_indexes=gpu_indexes,
        gpu_type=None,
        distributed_servers=None,
        worker_id=worker_id,
    )
    backend._worker = SimpleNamespace(
        id=worker_id,
        ip=worker_ip,
        ifname=worker_ifname,
        status=SimpleNamespace(gpu_devices=gpu_devices),
    )
    backend._should_disable_cuda_compat = lambda: False
    backend._pd_injection_resolved = False
    backend._pd_injection_cache = None
    return backend


def test_custom_configured_env_ascend_single_node_sets_defaults(monkeypatch):
    monkeypatch.setattr(
        "gpustack.worker.backends.base.filter_env_vars", lambda _env: {}
    )
    server = _custom_env_server(
        gpu_devices=[_ascend_device()],
        gpu_indexes=[0],
    )

    env = server._get_configured_env()

    assert env == {
        "TASK_QUEUE_ENABLE": "1",
        "CPU_AFFINITY_CONF": "1",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
        "HCCL_CONNECT_TIMEOUT": "7200",
        "HCCL_RDMA_PCIE_DIRECT_POST_NOSTRICT": "TRUE",
        "HCCL_EXEC_TIMEOUT": "0",
        "HCCL_OP_EXPANSION_MODE": "AIV",
    }


def test_custom_configured_env_ascend_310p_omits_910_only_defaults(monkeypatch):
    monkeypatch.setattr(
        "gpustack.worker.backends.base.filter_env_vars", lambda _env: {}
    )
    server = _custom_env_server(
        gpu_devices=[_ascend_device(arch_family="Ascend310P1")],
        gpu_indexes=[0],
    )

    env = server._get_configured_env()

    assert env == {
        "TASK_QUEUE_ENABLE": "1",
        "CPU_AFFINITY_CONF": "1",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
        "HCCL_CONNECT_TIMEOUT": "7200",
        "HCCL_RDMA_PCIE_DIRECT_POST_NOSTRICT": "TRUE",
    }
    assert "HCCL_EXEC_TIMEOUT" not in env
    assert "HCCL_OP_EXPANSION_MODE" not in env


def test_custom_configured_env_preserves_ascend_user_overrides(monkeypatch):
    monkeypatch.setattr(
        "gpustack.worker.backends.base.filter_env_vars", lambda _env: {}
    )
    server = _custom_env_server(
        gpu_devices=[_ascend_device()],
        gpu_indexes=[0],
        model_env={
            "TASK_QUEUE_ENABLE": "0",
            "HCCL_CONNECT_TIMEOUT": "1800",
            "HCCL_OP_EXPANSION_MODE": "",
        },
    )

    env = server._get_configured_env()

    assert env["TASK_QUEUE_ENABLE"] == "0"
    assert env["HCCL_CONNECT_TIMEOUT"] == "1800"
    assert env["HCCL_OP_EXPANSION_MODE"] == ""
    assert env["CPU_AFFINITY_CONF"] == "1"
    assert env["PYTORCH_NPU_ALLOC_CONF"] == "expandable_segments:True"
    assert env["HCCL_RDMA_PCIE_DIRECT_POST_NOSTRICT"] == "TRUE"
    assert env["HCCL_EXEC_TIMEOUT"] == "0"


def test_custom_configured_env_distributed_ascend_derives_per_worker_env(
    monkeypatch,
):
    monkeypatch.setattr(
        "gpustack.worker.backends.base.filter_env_vars", lambda _env: {}
    )
    worker1 = _custom_env_server(
        gpu_devices=[_ascend_device()],
        gpu_indexes=[0],
        worker_ip="10.0.0.1",
        worker_ifname="eth0",
        worker_id=1,
    )
    worker2 = _custom_env_server(
        gpu_devices=[_ascend_device()],
        gpu_indexes=[0],
        worker_ip="10.0.0.2",
        worker_ifname="bond0",
        worker_id=2,
    )

    env1 = worker1._get_configured_env(is_distributed=True)
    env2 = worker2._get_configured_env(is_distributed=True)

    assert env1["HCCL_IF_IP"] == "10.0.0.1"
    assert env1["HCCL_SOCKET_IFNAME"] == "=eth0"
    assert env1["GLOO_SOCKET_IFNAME"] == "eth0"
    assert env1["TP_SOCKET_IFNAME"] == "eth0"
    assert env1["TASK_QUEUE_ENABLE"] == "1"
    assert "NCCL_SOCKET_IFNAME" not in env1

    assert env2["HCCL_IF_IP"] == "10.0.0.2"
    assert env2["HCCL_SOCKET_IFNAME"] == "=bond0"
    assert env2["GLOO_SOCKET_IFNAME"] == "bond0"
    assert env2["TP_SOCKET_IFNAME"] == "bond0"


def test_custom_configured_env_distributed_ascend_respects_user_overrides(
    monkeypatch,
):
    monkeypatch.setattr(
        "gpustack.worker.backends.base.filter_env_vars", lambda _env: {}
    )
    suppressed = _custom_env_server(
        gpu_devices=[_ascend_device()],
        gpu_indexes=[0],
        model_env={"HCCL_SOCKET_IFNAME": "custom0"},
    )
    suppressed_env = suppressed._get_configured_env(is_distributed=True)
    assert suppressed_env["HCCL_SOCKET_IFNAME"] == "custom0"
    assert "HCCL_IF_IP" not in suppressed_env
    assert "GLOO_SOCKET_IFNAME" not in suppressed_env
    assert "TP_SOCKET_IFNAME" not in suppressed_env

    partial = _custom_env_server(
        gpu_devices=[_ascend_device()],
        gpu_indexes=[0],
        model_env={
            "HCCL_IF_IP": "192.168.1.10",
            "GLOO_SOCKET_IFNAME": "ib0",
        },
    )
    partial_env = partial._get_configured_env(is_distributed=True)
    assert partial_env["HCCL_IF_IP"] == "192.168.1.10"
    assert partial_env["GLOO_SOCKET_IFNAME"] == "ib0"
    assert partial_env["HCCL_SOCKET_IFNAME"] == "=eth0"
    assert partial_env["TP_SOCKET_IFNAME"] == "eth0"


def test_custom_configured_env_distributed_non_ascend_sets_nccl_and_gloo(
    monkeypatch,
):
    monkeypatch.setattr(
        "gpustack.worker.backends.base.filter_env_vars", lambda _env: {}
    )
    server = _custom_env_server(
        gpu_devices=[_nvidia_device()],
        gpu_indexes=[0],
        worker_ip="10.0.0.1",
        worker_ifname="eth0",
    )
    env = server._get_configured_env(is_distributed=True)
    assert env == {
        "NCCL_SOCKET_IFNAME": "=eth0",
        "GLOO_SOCKET_IFNAME": "eth0",
    }

    suppressed = _custom_env_server(
        gpu_devices=[_nvidia_device()],
        gpu_indexes=[0],
        model_env={"NCCL_SOCKET_IFNAME": "custom0"},
    )
    suppressed_env = suppressed._get_configured_env(is_distributed=True)
    assert suppressed_env == {"NCCL_SOCKET_IFNAME": "custom0"}

    partial = _custom_env_server(
        gpu_devices=[_nvidia_device()],
        gpu_indexes=[0],
        model_env={"GLOO_SOCKET_IFNAME": "ib0"},
    )
    partial_env = partial._get_configured_env(is_distributed=True)
    assert partial_env == {
        "GLOO_SOCKET_IFNAME": "ib0",
        "NCCL_SOCKET_IFNAME": "=eth0",
    }


@pytest.mark.parametrize(
    "gpu_devices,gpu_indexes",
    [
        ([_nvidia_device()], [0]),
        ([], []),
    ],
)
def test_custom_configured_env_single_node_non_ascend_or_cpu_sets_no_defaults(
    monkeypatch, gpu_devices, gpu_indexes
):
    monkeypatch.setattr(
        "gpustack.worker.backends.base.filter_env_vars", lambda _env: {}
    )
    server = _custom_env_server(
        gpu_devices=gpu_devices,
        gpu_indexes=gpu_indexes,
        role="router" if not gpu_devices else None,
    )

    assert server._get_configured_env() == {}


@pytest.mark.parametrize("missing_ifname", [None, ""])
def test_custom_configured_env_distributed_skips_missing_ifname(
    monkeypatch, missing_ifname
):
    monkeypatch.setattr(
        "gpustack.worker.backends.base.filter_env_vars", lambda _env: {}
    )
    ascend_server = _custom_env_server(
        gpu_devices=[_ascend_device()],
        gpu_indexes=[0],
        worker_ip="10.0.0.1",
        worker_ifname=missing_ifname,
    )
    ascend_env = ascend_server._get_configured_env(is_distributed=True)
    assert ascend_env["HCCL_IF_IP"] == "10.0.0.1"
    assert "HCCL_SOCKET_IFNAME" not in ascend_env
    assert "GLOO_SOCKET_IFNAME" not in ascend_env
    assert "TP_SOCKET_IFNAME" not in ascend_env

    nvidia_server = _custom_env_server(
        gpu_devices=[_nvidia_device()],
        gpu_indexes=[0],
        worker_ip="10.0.0.1",
        worker_ifname=missing_ifname,
    )
    nvidia_env = nvidia_server._get_configured_env(is_distributed=True)
    assert nvidia_env == {}


@pytest.mark.parametrize("distributed", [False, True])
def test_custom_start_passes_distributed_flag_to_configured_env(distributed):
    recorded = []
    created = []

    server = CustomServer.__new__(CustomServer)
    server._model = SimpleNamespace(backend_version=None)
    server._model_instance = SimpleNamespace(id=1, name="custom-test")
    server.inference_backend = None
    server._get_deployment_metadata = lambda: SimpleNamespace(distributed=distributed)

    def fake_get_configured_env(is_distributed=False):
        recorded.append(is_distributed)
        return {"TEST_ENV": str(is_distributed)}

    server._get_configured_env = fake_get_configured_env
    server._build_command_args = lambda entrypoint=None: (["serve"], [])
    server._update_model_instance = lambda *args, **kwargs: None
    server._create_workload = lambda **kwargs: created.append(kwargs)

    server._start()

    assert recorded == [distributed]
    assert len(created) == 1
    assert created[0]["env"] == {"TEST_ENV": str(distributed)}


@pytest.mark.parametrize(
    "command,role_name,expected_script",
    [
        # Custom backends with their own entrypoint get the prep wrapper.
        (["vllm", "serve"], None, "#!/bin/sh\nexec \"$@\"\n"),
        # A role without an accelerator (router) must not be wrapped.
        (["vllm", "serve"], "router", None),
        # Images relying on their own ENTRYPOINT keep it untouched.
        (None, None, None),
    ],
)
def test_custom_start_wraps_only_explicit_entrypoints_with_prep_script(
    command, role_name, expected_script
):
    created = []
    served_scripts = []

    server = CustomServer.__new__(CustomServer)
    server._model = SimpleNamespace(
        backend_version=None,
        roles=[RoleSpec(name="router")],
    )
    server._model_spec = server._model
    server._model_instance = SimpleNamespace(id=1, name="custom-test", role=role_name)
    server.inference_backend = None
    server._get_deployment_metadata = lambda: SimpleNamespace(distributed=False)
    server._get_configured_env = lambda **_: {"TEST_ENV": "1"}
    server._get_configured_entrypoint = lambda default=None: command
    server._get_serving_command_script = lambda env: (
        served_scripts.append(env) or "#!/bin/sh\nexec \"$@\"\n"
    )
    server._build_command_args = lambda entrypoint=None: (["serve"], [])
    server._update_model_instance = lambda *args, **kwargs: None
    server._create_workload = lambda **kwargs: created.append(kwargs)

    server._start()

    assert len(created) == 1
    assert created[0]["command_script"] == expected_script
    assert bool(served_scripts) is (expected_script is not None)


def test_custom_workload_wraps_explicit_entrypoint_with_command_script(
    create_custom_workload,
):
    execution = create_custom_workload(
        role=None,
        disaggregated=False,
        command=["vllm", "serve"],
        arguments=["--model", "a model"],
        command_script="#!/bin/sh\nexec \"$@\"\n",
    )

    assert execution.command_script == "#!/bin/sh\nexec \"$@\"\n"
    assert execution.command is None
    assert execution.args == ["vllm", "serve", "--model", "a model"]

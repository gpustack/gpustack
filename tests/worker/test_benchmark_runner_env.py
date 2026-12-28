"""BenchmarkRunner env merging, PYPI_PACKAGES_INSTALL script, and trust_remote_code."""

import json
import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gpustack.config.config import Config
from gpustack.schemas.benchmark import (
    BenchmarkDeploymentMetadata,
    BenchmarkLoadTypeEnum,
    BenchmarkSnapshot,
    BenchmarkTargetModeEnum,
    ModelInstanceSnapshot,
)
from gpustack.utils.command import TRUST_REMOTE_CODE_PARAMS, find_bool_parameter
from gpustack.worker.benchmark import runner as runner_module
from gpustack.worker.benchmark.runner import BenchmarkRunner


def _snapshot(
    name: str,
    *,
    worker_id: int = 10,
    path: str | None = "/cache/model",
    backend_parameters=None,
    injected_backend_parameters=None,
    run_command=None,
    trust_remote_code=None,
) -> ModelInstanceSnapshot:
    return ModelInstanceSnapshot(
        id=abs(hash(name)) % 1000,
        name=name,
        worker_id=worker_id,
        worker_ip="10.0.0.1",
        ports=[40050],
        resolved_path=path,
        computed_resource_claim=None,
        backend_parameters=backend_parameters,
        injected_backend_parameters=injected_backend_parameters,
        run_command=run_command,
        trust_remote_code=trust_remote_code,
    )


def _make_runner(
    *,
    env=None,
    target_mode=BenchmarkTargetModeEnum.INSTANCE,
    route_name=None,
    gateway_url=None,
    api_url="http://10.0.0.9:9091/v2/benchmarks/1/state",
) -> BenchmarkRunner:
    runner = object.__new__(BenchmarkRunner)
    runner._benchmark = SimpleNamespace(
        id=1,
        name="bm-env",
        model_name="qwen3",
        model_instance_name="mi-1",
        target_mode=target_mode,
        env=env,
        snapshot=SimpleNamespace(gateway_url=gateway_url),
        load_type=BenchmarkLoadTypeEnum.CONCURRENCY,
        request_rate=4,
        total_requests=10,
        max_seconds=None,
        stages=None,
        auto_tune=False,
        dataset_name="Random",
        dataset_input_tokens=128,
        dataset_output_tokens=128,
        dataset_seed=42,
        dataset_seed_increment=True,
        turns=None,
        prefix_buckets=None,
        warmup=None,
        cooldown=None,
        max_errors=None,
        max_error_rate=None,
        stop_on_saturation=None,
        get_deployment_metadata=lambda: BenchmarkDeploymentMetadata(
            name="bm-env",
            labels={"benchmark-name": "bm-env", "type": "benchmark"},
        ),
    )
    runner._config = Config.model_construct(
        benchmark_image_repo="gpustack/benchmark-runner:v0.1.0",
        benchmark_dir="/var/lib/gpustack/benchmarks",
    )
    runner._fallback_registry = None
    runner._route_name = route_name
    runner._model_name = "qwen3"
    runner._model_endpoint = "http://10.0.0.1:40050"
    runner._model_path = "/cache/qwen3"
    runner._model_backend_parameters = None
    runner._trust_remote_code = False
    runner._benchmark_dir = "/var/lib/gpustack/benchmarks"
    runner._api_url = api_url
    runner._api_key = "worker-token"
    runner._progress_insecure_skip_tls_verify = False
    return runner


class TestBenchmarkEnvMerging:
    def test_start_merges_benchmark_env_after_filter_env_vars(self, monkeypatch):
        """User-provided PIP_*, UV_*, PYPI_PACKAGES_INSTALL, HF_*, GUIDELLM__* survive."""
        monkeypatch.setattr(
            runner_module.runtime_envs,
            "GPUSTACK_RUNTIME_DEPLOY_MIRRORED_DEPLOYMENT",
            False,
        )
        # Worker env has filtered vars (PIP_INDEX_URL, UV_INDEX_URL) and kept vars (HTTP_PROXY).
        monkeypatch.setenv("PIP_INDEX_URL", "https://worker-filtered.example/simple")
        monkeypatch.setenv("UV_INDEX_URL", "https://worker-filtered.example/simple")
        monkeypatch.setenv("HTTP_PROXY", "http://worker-proxy:8080")
        monkeypatch.setenv("SSL_CERT_FILE", "/worker-only/ca.crt")

        user_env = {
            "PYPI_PACKAGES_INSTALL": "transformers>=4.50.0 sentencepiece",
            "PIP_INDEX_URL": "https://mirror.example/simple",
            "PIP_EXTRA_INDEX_URL": "https://extra.example/simple",
            "UV_HTTP_TIMEOUT": "600",
            "HF_ENDPOINT": "https://hf-mirror.com",
            "GUIDELLM__REQUEST_TIMEOUT": "120",
            "HTTP_PROXY": "http://user-proxy:3128",
        }
        runner = _make_runner(env=user_env)
        runner._create_workload = Mock()

        runner.start()

        passed_env = runner._create_workload.call_args.kwargs["env"]
        for key, value in user_env.items():
            assert passed_env[key] == value
        assert "SSL_CERT_FILE" not in passed_env

    def test_start_preserves_route_https_ssl_cert_file_over_user_env(
        self, tmp_path, monkeypatch
    ):
        """Injected route TLS CA bundle must not be clobbered by benchmark.env."""
        monkeypatch.setattr(
            runner_module.runtime_envs,
            "GPUSTACK_RUNTIME_DEPLOY_MIRRORED_DEPLOYMENT",
            False,
        )
        bundle = tmp_path / "ca.crt"
        bundle.write_text("worker-ca-content")
        monkeypatch.setattr(runner_module, "resolve_ca_bundle", lambda: str(bundle))

        runner = _make_runner(
            env={
                "SSL_CERT_FILE": "/user/override/ca.crt",
                "PYPI_PACKAGES_INSTALL": "transformers==4.51.0",
            },
            target_mode=BenchmarkTargetModeEnum.ROUTE,
            route_name="qwen3",
            gateway_url="https://gateway.example",
        )
        runner._create_workload = Mock()

        runner.start()

        kwargs = runner._create_workload.call_args.kwargs
        assert kwargs["env"]["SSL_CERT_FILE"] == runner_module.PROGRESS_CA_BUNDLE_PATH
        assert kwargs["env"]["PYPI_PACKAGES_INSTALL"] == "transformers==4.51.0"
        assert len(kwargs["files"]) == 1

    def test_start_applies_benchmark_env_in_mirrored_deployment(self, monkeypatch):
        monkeypatch.setattr(
            runner_module.runtime_envs,
            "GPUSTACK_RUNTIME_DEPLOY_MIRRORED_DEPLOYMENT",
            True,
        )
        runner = _make_runner(env={"HF_HUB_OFFLINE": "1"})
        runner._create_workload = Mock()

        runner.start()

        passed_env = runner._create_workload.call_args.kwargs["env"]
        assert passed_env == {"HF_HUB_OFFLINE": "1"}

    @pytest.mark.parametrize("mirrored", [False, True])
    def test_start_strips_gpustack_and_ca_vars_without_mutating_benchmark_env(
        self, monkeypatch, caplog, mirrored
    ):
        monkeypatch.setattr(
            runner_module.runtime_envs,
            "GPUSTACK_RUNTIME_DEPLOY_MIRRORED_DEPLOYMENT",
            mirrored,
        )
        user_env = {
            "GPUSTACK_TOKEN": "injected-secret",
            "GPUSTACK_INSECURE_TLS": "1",
            "SSL_CERT_FILE": "/tmp/evil-ca.crt",
            "REQUESTS_CA_BUNDLE": "/tmp/evil-requests.crt",
            "CURL_CA_BUNDLE": "/tmp/evil-curl.crt",
            "PIP_INDEX_URL": "https://mirror.example/simple",
            "GUIDELLM__REQUEST_TIMEOUT": "120",
        }
        snapshot_before = dict(user_env)
        runner = _make_runner(env=user_env)
        runner._create_workload = Mock()

        with caplog.at_level("WARNING", logger=runner_module.__name__):
            runner.start()

        passed_env = runner._create_workload.call_args.kwargs["env"]
        for forbidden in (
            "GPUSTACK_TOKEN",
            "GPUSTACK_INSECURE_TLS",
            "SSL_CERT_FILE",
            "REQUESTS_CA_BUNDLE",
            "CURL_CA_BUNDLE",
        ):
            assert forbidden not in passed_env
            assert forbidden in caplog.text
        assert passed_env["PIP_INDEX_URL"] == "https://mirror.example/simple"
        assert passed_env["GUIDELLM__REQUEST_TIMEOUT"] == "120"
        assert runner._benchmark.env == snapshot_before


class TestBenchmarkCommandScript:
    def test_get_command_script_none_when_unset_or_blank(self):
        assert BenchmarkRunner._get_command_script(None) is None
        assert BenchmarkRunner._get_command_script({}) is None
        assert (
            BenchmarkRunner._get_command_script({"PYPI_PACKAGES_INSTALL": ""}) is None
        )
        assert (
            BenchmarkRunner._get_command_script({"PYPI_PACKAGES_INSTALL": "   \t\n"})
            is None
        )

    def test_get_command_script_fail_fast_and_execs_args(self):
        script = BenchmarkRunner._get_command_script(
            {"PYPI_PACKAGES_INSTALL": "transformers==4.51.0"}
        )
        assert script is not None
        assert script.startswith("#!/bin/sh\nset -e\n")
        assert 'if [ -n "${PYPI_PACKAGES_INSTALL:-}" ]; then' in script
        assert 'echo "Installing additional PyPI packages..."' in script
        for line in script.splitlines():
            if line.strip().startswith("echo "):
                assert "${PYPI_PACKAGES_INSTALL}" not in line
        assert "uv pip install --system ${PYPI_PACKAGES_INSTALL}" in script
        assert "uv pip tree --system || true" in script
        assert "pip install ${PYPI_PACKAGES_INSTALL}" in script
        assert "pip freeze || true" in script
        assert (
            'echo "Warning: neither uv nor pip found; cannot install PYPI_PACKAGES_INSTALL" >&2'
            in script
        )
        assert "        exit 1\n" in script
        assert "unset PYPI_PACKAGES_INSTALL" in script
        assert script.rstrip().endswith('exec "$@"')

        sh = shutil.which("sh")
        if sh:
            subprocess.run([sh, "-n"], input=script, text=True, check=True)

    def test_create_workload_sets_command_script_and_prefixes_command(
        self, monkeypatch
    ):
        captured = {}
        monkeypatch.setattr(
            runner_module,
            "transform_workload_plan",
            lambda cfg, plan, fallback: plan,
        )
        monkeypatch.setattr(
            runner_module,
            "create_workload",
            lambda plan: captured.setdefault("plan", plan),
        )

        runner = _make_runner()
        runner._create_workload(
            deployment_metadata=runner._benchmark.get_deployment_metadata(),
            command=["benchmark-runner"],
            command_args=["benchmark", "run", "--target", "http://10.0.0.1:40050"],
            env={
                "PYPI_PACKAGES_INSTALL": "transformers>=4.50.0",
                "PIP_INDEX_URL": "https://pypi.tuna.tsinghua.edu.cn/simple",
            },
        )

        container = captured["plan"].containers[0]
        assert container.execution.command_script is not None
        assert container.execution.command_script.startswith("#!/bin/sh\nset -e\n")
        assert container.execution.args == [
            "benchmark-runner",
            "benchmark",
            "run",
            "--target",
            "http://10.0.0.1:40050",
        ]

    @pytest.mark.parametrize(
        "env",
        [
            {"HF_TOKEN": "hf_xxx"},
            {"PYPI_PACKAGES_INSTALL": ""},
            {"PYPI_PACKAGES_INSTALL": "   "},
        ],
    )
    def test_create_workload_keeps_default_entrypoint_without_packages(
        self, monkeypatch, env
    ):
        captured = {}
        monkeypatch.setattr(
            runner_module,
            "transform_workload_plan",
            lambda cfg, plan, fallback: plan,
        )
        monkeypatch.setattr(
            runner_module,
            "create_workload",
            lambda plan: captured.setdefault("plan", plan),
        )

        runner = _make_runner()
        args = ["benchmark", "run", "--target", "http://10.0.0.1:40050"]
        runner._create_workload(
            deployment_metadata=runner._benchmark.get_deployment_metadata(),
            command=["benchmark-runner"],
            command_args=args,
            env=env,
        )

        container = captured["plan"].containers[0]
        assert container.execution.command_script is None
        assert container.execution.args == args


class TestTrustRemoteCodeDetection:
    def _init_runner(self, config, monkeypatch, members, *, target_name, worker_id):
        monkeypatch.setattr(runner_module, "setup_logging", Mock())
        monkeypatch.setattr(runner_module, "setup_runtime_logging", Mock())
        monkeypatch.setattr(runner_module, "read_worker_token", lambda _: "token")
        benchmark = SimpleNamespace(
            id=1,
            name="bm-trc",
            worker_id=worker_id,
            model_name="qwen3",
            model_instance_name=target_name,
            target_mode=BenchmarkTargetModeEnum.INSTANCE,
            env=None,
            load_type=BenchmarkLoadTypeEnum.CONCURRENCY,
            request_rate=4,
            total_requests=10,
            max_seconds=None,
            stages=None,
            auto_tune=False,
            dataset_name="Random",
            dataset_input_tokens=128,
            dataset_output_tokens=128,
            dataset_seed=42,
            dataset_seed_increment=True,
            turns=None,
            prefix_buckets=None,
            warmup=None,
            cooldown=None,
            max_errors=None,
            max_error_rate=None,
            stop_on_saturation=None,
            snapshot=BenchmarkSnapshot(instances={m.name: m for m in members}),
        )
        return BenchmarkRunner(
            clientset=SimpleNamespace(base_url="http://10.0.0.9:9091"),
            benchmark=benchmark,
            cfg=config,
        )

    @pytest.mark.parametrize(
        "params",
        [
            ["--trust-remote-code"],
            ["--trust_remote_code"],
            ["--trust-remote-code=true"],
            ["--trust_remote_code=1"],
        ],
    )
    def test_detects_hyphen_and_underscore_in_backend_parameters(
        self, config, monkeypatch, params
    ):
        snap = _snapshot("mi", worker_id=10, backend_parameters=params)
        runner = self._init_runner(
            config, monkeypatch, [snap], target_name="mi", worker_id=10
        )
        args = runner._build_command_args()
        assert "--processor-args" in args
        assert json.loads(args[args.index("--processor-args") + 1]) == {
            "trust_remote_code": True
        }

    def test_detects_in_injected_backend_parameters(self, config, monkeypatch):
        snap = _snapshot(
            "mi",
            worker_id=10,
            backend_parameters=["--max-model-len=4096"],
            injected_backend_parameters=["--trust-remote-code"],
        )
        runner = self._init_runner(
            config, monkeypatch, [snap], target_name="mi", worker_id=10
        )
        args = runner._build_command_args()
        assert "--processor-args" in args

    def test_detects_on_pd_local_snapshot_when_router_lacks_flag(
        self, config, monkeypatch
    ):
        router = _snapshot("router", worker_id=13, path=None, backend_parameters=[])
        decode = _snapshot(
            "decode",
            worker_id=12,
            path="/cache/qwen3",
            backend_parameters=["--trust-remote-code"],
        )
        runner = self._init_runner(
            config, monkeypatch, [router, decode], target_name="router", worker_id=12
        )
        args = runner._build_command_args()
        assert "--processor-args" in args
        assert json.loads(args[args.index("--processor-args") + 1]) == {
            "trust_remote_code": True
        }

    @pytest.mark.parametrize(
        "run_command",
        [
            "vllm serve {{model_path}} --trust-remote-code --port {{port}}",
            "python -m sglang.launch_server --model-path {{model_path}} --trust_remote_code",
        ],
    )
    def test_detects_in_run_command(self, config, monkeypatch, run_command):
        snap = _snapshot("mi", worker_id=10, run_command=run_command)
        snap = type(snap).model_validate_json(snap.model_dump_json())
        runner = self._init_runner(
            config, monkeypatch, [snap], target_name="mi", worker_id=10
        )
        args = runner._build_command_args()
        assert "--processor-args" in args

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"backend_parameters": ["--max-model-len=4096"]},
            {"backend_parameters": ["--trust-remote-code=false"]},
            {"backend_parameters": ["--trust_remote_code=0"]},
            {"backend_parameters": ["--trust-remote-code", "--trust-remote-code=no"]},
            {"backend_parameters": ["--trust-remote-code", "--no-trust-remote-code"]},
            {"backend_parameters": ["--trust-remote-code=••••••"]},
            {"injected_backend_parameters": ["--trust_remote_code", "[redacted]"]},
            {"run_command": "vllm serve {{model_path}} --trust-remote-code=false"},
            {"run_command": "vllm serve {{model_path}} --trust-remote-code=••••••"},
        ],
    )
    def test_omits_processor_args_when_disabled_or_absent(
        self, config, monkeypatch, kwargs
    ):
        snap = _snapshot("mi", worker_id=10, **kwargs)
        runner = self._init_runner(
            config, monkeypatch, [snap], target_name="mi", worker_id=10
        )
        args = runner._build_command_args()
        assert "--processor-args" not in args

    @pytest.mark.parametrize("trusted", [False, True])
    def test_uses_captured_decision_across_snapshot_serialization(
        self, config, monkeypatch, trusted
    ):
        snapshot = _snapshot(
            "mi",
            backend_parameters=["--trust-remote-code=••••••"],
            injected_backend_parameters=["--trust-remote-code=••••••"],
            trust_remote_code=trusted,
        )
        snapshot = ModelInstanceSnapshot.model_validate_json(snapshot.model_dump_json())
        legacy_trust = find_bool_parameter(
            snapshot.injected_backend_parameters, TRUST_REMOTE_CODE_PARAMS
        )
        assert legacy_trust is trusted
        runner = self._init_runner(
            config, monkeypatch, [snapshot], target_name="mi", worker_id=10
        )

        assert ("--processor-args" in runner._build_command_args()) is trusted

    def test_legacy_serialization_denies_trust_after_masking_an_env_alias(self):
        snapshot = _snapshot(
            "mi",
            backend_parameters=[
                "--dtype float16 --trust-remote-code",
                "opaque-test-canary",
                "--port=8000",
            ],
        )
        snapshot.env = {"API_TOKEN": "opaque-test-canary"}

        serialized = snapshot.model_dump()

        assert serialized["backend_parameters"] == [
            "--dtype float16 --trust-remote-code=false",
            "--port=8000",
        ]
        assert serialized["env"] == {"API_TOKEN": "••••••"}
        assert not find_bool_parameter(
            serialized["backend_parameters"], TRUST_REMOTE_CODE_PARAMS
        )

    @pytest.mark.parametrize("operand", ["Qwen/Qwen3-8B", "{{model_path}}", "--"])
    def test_denied_trust_preserves_following_model_reference_or_separator(
        self, operand
    ):
        snapshot = _snapshot(
            "mi",
            backend_parameters=["--trust-remote-code", operand, "--port=8000"],
            trust_remote_code=False,
        )

        assert snapshot.model_dump()["backend_parameters"] == [
            "--trust-remote-code=false",
            operand,
            "--port=8000",
        ]

    @pytest.mark.parametrize(
        ("parameter", "trusted"),
        [("--trust-remote-code=••••••", False), ("--trust-remote-code=true", True)],
    )
    def test_command_fallback_requires_explicit_opt_in(self, parameter, trusted):
        runner = _make_runner()
        runner._trust_remote_code = None
        runner._model_backend_parameters = [parameter]

        assert ("--processor-args" in runner._build_command_args()) is trusted

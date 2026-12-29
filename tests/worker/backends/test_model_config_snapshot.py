from datetime import datetime, timezone
import logging
import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gpustack_runtime.deployer import (
    Container,
    ContainerEnv,
    ContainerExecution,
    WorkloadPlan,
)

from gpustack.schemas.inference_backend import InferenceBackend
from gpustack.schemas.models import (
    BackendEnum,
    DistributedServerCoordinateModeEnum,
    DistributedServers,
    Model,
    ModelConfigSnapshot,
    ModelInstance,
    ModelInstanceLaunchIdentity,
    ModelInstancePublic,
    ModelInstanceStateEnum,
    ModelInstanceSubordinateWorker,
    ModelPublic,
    RoleSpec,
    SourceEnum,
    role_effective_model,
)
from gpustack.worker.backends import base
from gpustack.worker.backends.base import InferenceServer
from gpustack.worker.backends.vllm import VLLMServer
from gpustack.worker.pd_injection import PDInjection
from gpustack.utils.snapshot import create_model_instance_snapshot


def _model(**kwargs):
    return Model(
        id=1,
        name="m1",
        source=SourceEnum.LOCAL_PATH,
        local_path="/models/m1",
        backend=BackendEnum.VLLM,
        **kwargs,
    )


@pytest.mark.parametrize("role", [None, "prefill"])
def test_capture_is_detached_from_model_and_backend_mutations(role):
    parameters = ["--cache-dir={data_dir}/cache"]
    model = _model(
        backend_parameters=parameters,
        env={"MODE": "A"},
        roles=(
            [
                RoleSpec(
                    name="prefill", backend_parameters=parameters, env={"MODE": "ROLE"}
                )
            ]
            if role
            else None
        ),
    )
    client = MagicMock()
    client.models.get.return_value = model
    server = SimpleNamespace(
        _clientset=client,
        _model_instance=SimpleNamespace(
            model_id=1, group_id=None, role=role, distributed_servers=None
        ),
        _config=SimpleNamespace(data_dir="/worker"),
    )
    InferenceServer.get_model(server)

    captured = getattr(server, "_model_config_snapshot", None)
    assert captured is not None
    assert captured.backend_parameters == ["--cache-dir={data_dir}/cache"]
    assert captured.env == {"MODE": "ROLE" if role else "A"}
    server._model.backend_parameters.append("--later")
    server._model.env["MODE"] = "changed"
    assert captured.backend_parameters == ["--cache-dir={data_dir}/cache"]
    assert captured.env == {"MODE": "ROLE" if role else "A"}
    assert server._model.backend_parameters[0] == "--cache-dir=/worker/cache"
    client.model_instances.update.assert_not_called()


@pytest.mark.parametrize(
    "env,expect_warning",
    [
        ({"GPUSTACK_APPLY_QWEN3_RERANKER_TEMPLATES": "true"}, True),
        ({"GPUSTACK_APPLY_QWEN3_RERANKER_TEMPLATES": "1"}, True),
        ({"GPUSTACK_APPLY_QWEN3_RERANKER_TEMPLATES": "false"}, False),
        ({}, False),
    ],
)
def test_get_model_warns_on_removed_qwen3_reranker_templates_env(
    caplog, env, expect_warning
):
    model = _model(env=env)
    client = MagicMock()
    client.models.get.return_value = model
    server = SimpleNamespace(
        _clientset=client,
        _model_instance=SimpleNamespace(
            model_id=1, group_id=None, role=None, distributed_servers=None
        ),
        _config=SimpleNamespace(data_dir="/worker"),
    )
    with caplog.at_level(logging.WARNING, logger=base.__name__):
        InferenceServer.get_model(server)

    matched = [
        record
        for record in caplog.records
        if "GPUSTACK_APPLY_QWEN3_RERANKER_TEMPLATES" in record.getMessage()
    ]
    assert bool(matched) is expect_warning


@pytest.mark.parametrize('group_id', [None, 'pd-generation'])
def test_managed_launch_reads_latest_config_while_other_replicas_are_stale(group_id):
    model = _model(stale=True, backend_parameters=['--max-model-len=4096'])
    client = MagicMock()
    client.models.get.return_value = model
    server = SimpleNamespace(
        _clientset=client,
        _model_instance=SimpleNamespace(
            model_id=1,
            group_id=group_id,
            role=None,
            distributed_servers=DistributedServers(workloads=[]),
        ),
        _config=SimpleNamespace(data_dir='/worker'),
    )
    if group_id:
        with pytest.raises(RuntimeError, match='Configuration changed'):
            InferenceServer.get_model(server)
    else:
        InferenceServer.get_model(server)
        assert server._model.backend_parameters == ['--max-model-len=4096']
    client.models.get.assert_called_once_with(id=1, use_cache=False)


def _startup(monkeypatch, config, worker_id=1, failure=False):
    now = datetime.now(timezone.utc)
    instance = ModelInstancePublic(
        id=11,
        name="mi-1",
        model_id=1,
        model_name="m1",
        worker_id=1,
        pid=os.getpid(),
        source=SourceEnum.LOCAL_PATH,
        local_path="/models/m1",
        created_at=now,
        updated_at=now,
        state=ModelInstanceStateEnum.STARTING,
    )
    client = MagicMock()
    client.workers.get.return_value = SimpleNamespace(id=worker_id)
    client.models.get.return_value = _model(backend_parameters=["--A"])
    client.model_instances.get.return_value = instance
    events = []

    def ready(self):
        events.append("starting")
        client.models.get.return_value = _model(backend_parameters=["--B"])

    def persist(id, model_update):
        events.append("write")
        if failure and model_update.model_config_snapshot is not None:
            raise RuntimeError("snapshot write failed")
        return instance

    client.model_instances.update.side_effect = persist
    monkeypatch.setattr(VLLMServer, "_until_model_instance_starting", ready)
    monkeypatch.setattr(base, "setup_logging", lambda **kwargs: None)
    monkeypatch.setattr(base, "setup_runtime_logging", lambda: None)
    return instance, client, events


@pytest.mark.parametrize("worker_id", [1, 2])
def test_common_startup_persists_frozen_config_only_from_main_worker(
    monkeypatch, config, worker_id
):
    instance, client, events = _startup(monkeypatch, config, worker_id)
    VLLMServer(
        client, instance, config, worker_id, InferenceBackend(backend_name="vllm")
    )

    if worker_id == 1:
        assert events == ["starting", "write"]
        update = client.model_instances.update.call_args.kwargs["model_update"]
        assert update.model_config_snapshot.backend_parameters == ["--A"]
        assert (
            getattr(update.model_config_snapshot, "launch_identity", None) is not None
        )
        assert update.model_config_snapshot.launch_identity.instance_id == instance.id
        assert update.model_config_snapshot.launch_identity.worker_id == worker_id
        assert update.model_config_snapshot.launch_identity.pid == os.getpid()
        assert update.model_config_snapshot.launch_identity.restart_count == 0
    else:
        assert events == ["starting"]
        client.model_instances.update.assert_not_called()
    client.models.get.assert_called_once()


def test_a_new_launch_of_the_same_instance_replaces_its_snapshot(monkeypatch, config):
    instance, client, _ = _startup(monkeypatch, config)
    backend = InferenceBackend(backend_name="vllm")
    VLLMServer(client, instance, config, 1, backend)
    first = client.model_instances.update.call_args.kwargs["model_update"]
    VLLMServer(client, instance, config, 1, backend)
    second = client.model_instances.update.call_args.kwargs["model_update"]
    assert first.model_config_snapshot.backend_parameters == ["--A"]
    assert second.model_config_snapshot.backend_parameters == ["--B"]


@pytest.mark.parametrize("failure_stage", ["read", "write"])
def test_snapshot_persistence_failure_allows_inference_startup(
    monkeypatch, config, caplog, failure_stage
):
    instance, client, _ = _startup(
        monkeypatch, config, failure=failure_stage == "write"
    )
    if failure_stage == "read":
        client.model_instances.get.side_effect = RuntimeError("private-config-value")

    with caplog.at_level(logging.WARNING, logger=base.__name__):
        server = VLLMServer(
            client, instance, config, 1, InferenceBackend(backend_name="vllm")
        )
    launch = MagicMock()
    monkeypatch.setattr(server, "_start", launch)
    server.start()

    launch.assert_called_once()
    assert instance.state == ModelInstanceStateEnum.STARTING
    assert client.model_instances.update.call_count == int(failure_stage == "write")
    assert "continuing inference startup" in caplog.text
    assert "RuntimeError" in caplog.text
    assert "private-config-value" not in caplog.text


def test_model_read_failure_still_aborts_initialization(monkeypatch, config):
    instance, client, _ = _startup(monkeypatch, config)
    client.models.get.side_effect = RuntimeError("Model unavailable")
    with pytest.raises(SystemExit) as error:
        VLLMServer(client, instance, config, 1, InferenceBackend(backend_name="vllm"))
    assert error.value.code == 1
    update = client.model_instances.update.call_args.kwargs["model_update"]
    assert update.state == ModelInstanceStateEnum.ERROR
    assert "Model unavailable" in update.state_message


def test_follower_initialization_failure_reports_only_its_own_member(
    monkeypatch, config
):
    """One follower's failure must not be written to the shared instance row.

    That row drives the whole group: recording a follower's failure there fails
    every other node and names the wrong owner. The follower has its own entry.
    """
    instance, client, _ = _startup(monkeypatch, config, worker_id=2)
    instance.distributed_servers = DistributedServers(
        mode=DistributedServerCoordinateModeEnum.INITIALIZE_LATER,
        subordinate_workers=[
            ModelInstanceSubordinateWorker(worker_id=2, worker_name="worker-2")
        ],
    )
    client.model_instances.get.return_value = instance
    client.models.get.side_effect = RuntimeError("Model unavailable")

    with pytest.raises(SystemExit) as error:
        VLLMServer(client, instance, config, 2, InferenceBackend(backend_name="vllm"))

    assert error.value.code == 1
    update = client.model_instances.update.call_args.kwargs["model_update"]
    assert update.state == ModelInstanceStateEnum.STARTING
    member = update.distributed_servers.subordinate_workers[0]
    assert member.worker_id == 2
    assert member.state == ModelInstanceStateEnum.ERROR
    assert "Model unavailable" in member.state_message


@pytest.mark.parametrize("failure_stage", ["read", "write"])
def test_failed_snapshot_on_restart_cannot_reuse_previous_launch(
    monkeypatch, config, failure_stage
):
    instance, client, _ = _startup(monkeypatch, config)
    backend = InferenceBackend(backend_name="vllm")
    VLLMServer(client, instance, config, 1, backend)
    recorded = client.model_instances.update.call_args.kwargs[
        "model_update"
    ].model_config_snapshot
    stored = ModelInstance.model_validate(instance.model_dump())
    stored.model_config_snapshot = recorded
    instance.restart_count = 1
    stored.restart_count = 1
    if failure_stage == "read":
        client.model_instances.get.side_effect = RuntimeError("unavailable")
    else:
        client.model_instances.update.side_effect = RuntimeError("unavailable")

    server = VLLMServer(client, instance, config, 1, backend)
    launch = MagicMock()
    monkeypatch.setattr(server, "_start", launch)
    server.start()
    launch.assert_called_once()
    stored.state = ModelInstanceStateEnum.RUNNING
    report = create_model_instance_snapshot(stored, _model(backend_parameters=["--B"]))
    assert stored.model_config_snapshot.backend_parameters == ["--A"]
    assert report.backend_parameters == ["--B"]
    assert report.config_source == "current_model"


def test_capture_uses_actual_process_pid_when_server_record_is_old(monkeypatch, config):
    instance, client, _ = _startup(monkeypatch, config)
    instance.pid = os.getpid() + 1
    VLLMServer(client, instance, config, 1, InferenceBackend(backend_name="vllm"))
    captured = client.model_instances.update.call_args.kwargs[
        "model_update"
    ].model_config_snapshot
    assert getattr(captured, "launch_identity", None) is not None
    assert captured.launch_identity.pid == os.getpid()
    assert captured.launch_identity.pid != instance.pid
    assert captured.injected_trust_remote_code is False


def test_managed_router_snapshot_uses_materialized_configuration(monkeypatch):
    from tests.worker.test_pd_router import PEERS, VARIABLES, _pd_model

    model = _pd_model()
    model.backend_parameters = ["--max-model-len=8192"]
    effective = role_effective_model(model, "router")
    server = SimpleNamespace(
        _model_instance=SimpleNamespace(
            id=11, model_id=model.id, role="router", group_id="group", named_ports={}
        ),
        _clientset=MagicMock(),
        _model_config_snapshot=ModelConfigSnapshot.model_validate(
            effective, from_attributes=True
        ).model_copy(deep=True),
        _template_variables=lambda **kwargs: dict(VARIABLES),
        _pd_template_variables=lambda: {},
        _update_model_instance=MagicMock(),
    )
    server._clientset.model_instances.list.return_value = SimpleNamespace(items=[])
    monkeypatch.setattr(
        "gpustack.worker.pd_router.group_peer_addresses", lambda *args: PEERS
    )
    rendered = InferenceServer._apply_managed_router(server, effective)

    assert server._model_config_snapshot.image_name == rendered.image_name
    assert server._model_config_snapshot.run_command == rendered.run_command
    assert server._model_config_snapshot.run_command.startswith("vllm-router ")
    assert server._model_config_snapshot.backend_parameters == []
    assert server._model_config_snapshot.env == rendered.env
    rendered.backend_parameters.append("--later")
    assert server._model_config_snapshot.backend_parameters == []


def test_child_rebinds_family_before_capturing_launch_inputs(monkeypatch, config):

    instance, client, events = _startup(monkeypatch, config)
    model = client.models.get.return_value
    model.backend = "vendor-vllm"
    model.backend_version = "nightly"
    server = VLLMServer(
        client,
        instance,
        config,
        1,
        InferenceBackend(backend_name=model.backend, backend_family=BackendEnum.VLLM),
    )

    assert server._backend_family == BackendEnum.VLLM
    assert events == ["starting", "write"]
    snapshot = client.model_instances.update.call_args.kwargs[
        "model_update"
    ].model_config_snapshot
    assert server._model.backend == "vendor-vllm"
    assert server._model.backend_version == "nightly"
    assert snapshot.backend_parameters == ["--A"]
    assert "backend_family" not in snapshot.model_dump()


@pytest.mark.parametrize(
    "bound,live_family",
    [(False, "vLLM"), (True, "vLLM"), (True, "SGLang"), (True, None)],
)
def test_child_uses_bound_engine_and_environment(monkeypatch, bound, live_family):
    from gpustack.schemas.pd_modes import PDMode
    from gpustack.schemas.pd_mode_resolution import PDResolvedRole

    now = datetime.now(timezone.utc)
    role = RoleSpec(
        name="prefill",
        backend="vendor",
        backend_version="nightly",
        env={"KEEP": "saved"},
        env_mode="replace",
        default_suppressions={"env": ["NCCL_DEBUG"]} if bound else None,
    )
    model = ModelPublic.model_validate(
        _model(roles=[role], created_at=now, updated_at=now)
    )
    if bound:
        model._frozen_pd_mode = PDMode(name="vllm-nixl")
        model._frozen_pd_engine_roles = {
            "prefill": PDResolvedRole(
                backend="vendor",
                backend_family="vLLM",
                command_source="backend_version",
            )
        }
    monkeypatch.setattr(base, "read_model_for_instance", lambda *a, **kw: model)
    server = object.__new__(VLLMServer)
    server._clientset = MagicMock()
    server._config = SimpleNamespace(data_dir="/worker")
    server._model_instance = SimpleNamespace(
        role="prefill",
        group_id="group",
        distributed_servers=None,
        pd_revision_id=1 if bound else None,
    )
    server.inference_backend = InferenceBackend.model_validate(
        {
            "backend_name": "vendor",
            "backend_family": live_family,
            "default_env": {"NCCL_DEBUG": "INFO"},
            "version_configs": {"nightly": {"env": {"ADDED_LATER": "1"}}},
        }
    )
    server.get_model()

    assert server._backend_family == BackendEnum.VLLM
    assert server._uses_backend_family()
    expected = {"KEEP": "saved"}
    if not bound:
        expected.update(NCCL_DEBUG="INFO", ADDED_LATER="1")
    assert server._model_env_for_launch(None) == expected


@pytest.mark.parametrize(
    "repository,expected",
    [
        ("docker.io/gpustack/runner", "docker.io/gpustack/runner"),
        ("gpustack/runner", "quay.io/gpustack/runner"),
    ],
)
def test_bound_manifest_mirrors_only_an_unqualified_repository(repository, expected):
    digest = "@sha256:" + "a" * 64
    server = SimpleNamespace(
        _resolve_image=lambda backend: (repository + digest, None),
        _model_instance=SimpleNamespace(pd_revision_id=7),
        _config=SimpleNamespace(
            system_default_container_registry="quay.io", container_namespace=None
        ),
        _fallback_registry="quay.io",
    )
    assert InferenceServer._get_configured_image(server) == expected + digest


class _EnvServer(InferenceServer):
    """Concrete InferenceServer so the launch-env seams run in isolation."""

    def start(self):  # pragma: no cover - not used by these tests
        raise NotImplementedError


_IDENTITY = ModelInstanceLaunchIdentity(
    instance_id=11, worker_id=1, pid=4321, restart_count=0
)


def _env_server(monkeypatch, *, user_env, host_env, pd_env, identity=_IDENTITY):
    monkeypatch.setattr(base, "filter_env_vars", lambda _environ: dict(host_env))
    monkeypatch.setattr(
        base.runtime_envs, "GPUSTACK_RUNTIME_DEPLOY_MIRRORED_DEPLOYMENT", False
    )
    server = _EnvServer.__new__(_EnvServer)
    server._model = SimpleNamespace(env=dict(user_env))
    server._model_instance = SimpleNamespace(id=11, name="mi-1")
    server._pd_injection = lambda **_: PDInjection(env=dict(pd_env))
    server._model_env_for_launch = lambda injection: dict(server._model.env)
    server._template_variables = lambda **_: {"worker_ip": "10.0.0.5"}
    server._should_disable_cuda_compat = lambda: True
    server._model_config_snapshot = ModelConfigSnapshot(
        env=dict(user_env), launch_identity=identity
    )
    server._update_model_instance = MagicMock()
    return server


def _recorded_snapshots(server):
    return [
        call.kwargs["model_config_snapshot"]
        for call in server._update_model_instance.call_args_list
        if "model_config_snapshot" in call.kwargs
    ]


def _plan(env):
    return WorkloadPlan(
        name="mi-1",
        containers=[
            Container(
                image="runner",
                name="default",
                execution=ContainerExecution(),
                envs=[ContainerEnv(name=k, value=v) for k, v in env.items()],
            )
        ],
    )


def test_launch_records_the_environment_gpustack_added(monkeypatch):
    server = _env_server(
        monkeypatch,
        user_env={
            "TEST": "123",
            "ADVERTISED": "{{worker_ip}}",
            "UCX_NET_DEVICES": "mlx5_0:1",
        },
        host_env={"HOST_ONLY": "from-host", "TEST": "host-value"},
        pd_env={
            "VLLM_NIXL_SIDE_CHANNEL_HOST": "10.0.0.5",
            "VLLM_NIXL_SIDE_CHANNEL_PORT": "45000",
            "UCX_NET_DEVICES": "eth0",
        },
    )
    env = server._get_configured_env()
    # Added while the workload is built, carrying the Worker's own credentials.
    env["OTEL_EXPORTER_OTLP_HEADERS"] = "authorization=Bearer worker-secret"

    server._record_workload_env(_plan(env))

    (snapshot,) = _recorded_snapshots(server)
    # The user's own variables stay in `env`, a host passthrough is the
    # Worker's, and a user override of a PD variable is the user's value.
    assert snapshot.injected_env == {
        "VLLM_NIXL_SIDE_CHANNEL_HOST": "10.0.0.5",
        "VLLM_NIXL_SIDE_CHANNEL_PORT": "45000",
        "NVIDIA_DISABLE_REQUIRE": "1",
        "OTEL_EXPORTER_OTLP_HEADERS": "••••••",
    }
    assert snapshot.env == server._model.env
    assert snapshot.launch_identity == _IDENTITY
    assert server._model_config_snapshot.injected_env == snapshot.injected_env
    assert "worker-secret" not in str(server._update_model_instance.call_args_list)


@pytest.mark.parametrize(
    "resolved,expected",
    [
        # The connector resolved the user's device unchanged: still the user's.
        ("mlx5_0:1", {}),
        # It resolved to something else: that is what the engine got.
        ("mlx5_1:1", {"UCX_NET_DEVICES": "mlx5_1:1"}),
    ],
)
def test_a_connector_managed_variable_keeps_the_users_value_as_baseline(
    monkeypatch, resolved, expected
):
    server = _env_server(
        monkeypatch,
        user_env={"UCX_NET_DEVICES": "mlx5_0:1"},
        host_env={"UCX_NET_DEVICES": "all"},
        pd_env={"UCX_NET_DEVICES": resolved},
    )
    server._should_disable_cuda_compat = lambda: False
    # A built-in NIXL launch leaves the device to the connector, which resolves
    # the user's value into its own.
    server._model_env_for_launch = lambda injection: {}

    server._record_workload_env(_plan(server._get_configured_env()))

    assert (server._model_config_snapshot.injected_env or {}) == expected


def test_environment_handed_to_the_runtime_separately_is_the_one_recorded(
    monkeypatch,
):
    server = _env_server(monkeypatch, user_env={}, host_env={}, pd_env={})
    server._should_disable_cuda_compat = lambda: False
    server._get_configured_env()

    server._record_workload_env(_plan({}), {"HOME": "/tmp", "TMPDIR": "/tmp"})

    (snapshot,) = _recorded_snapshots(server)
    assert snapshot.injected_env == {"HOME": "/tmp", "TMPDIR": "/tmp"}


def test_worker_masks_backend_default_copied_into_json_argument(monkeypatch):
    server = _env_server(monkeypatch, user_env={}, host_env={}, pd_env={})
    del server._model_env_for_launch
    server._family_backend_env = lambda: {"HF_TOKEN": "backend-canary"}
    server._pd_injection = lambda: None
    env = server._get_configured_env()
    arguments = ["--hf-overrides", '{"label":"%s"}' % env["HF_TOKEN"]]

    server._record_injected_parameters(arguments, env)

    recorded = server._update_model_instance.call_args.kwargs
    assert "backend-canary" not in str(recorded["injected_backend_parameters"])
    assert "••••••" in str(recorded["injected_backend_parameters"])
    assert env["HF_TOKEN"] == "backend-canary"


def test_worker_masks_credentials_before_reporting_launch_configuration(monkeypatch):
    server = _env_server(
        monkeypatch,
        user_env={"API_KEY": "configured-canary"},
        host_env={},
        pd_env={},
    )
    env = server._get_configured_env()
    arguments = [
        "--api-key",
        "credential-canary --flag-shaped-fragment",
        "--port",
        "8000",
        "--label",
        "configured-canary",
    ]

    server._record_injected_parameters(arguments, env)

    recorded = server._update_model_instance.call_args.kwargs
    assert recorded["injected_backend_parameters"] == [
        "--api-key=••••••",
        "--port=8000",
        "--label=••••••",
    ]
    assert arguments[1] == "credential-canary --flag-shaped-fragment"
    server._record_workload_env(
        _plan({}), {"ALIAS": "configured-canary", "OMP_NUM_THREADS": "1"}
    )
    assert _recorded_snapshots(server)[-1].injected_env == {
        "ALIAS": "••••••",
        "OMP_NUM_THREADS": "1",
    }


def test_launch_without_a_bound_snapshot_records_no_environment(monkeypatch):
    server = _env_server(
        monkeypatch,
        user_env={},
        host_env={},
        pd_env={"UCX_NET_DEVICES": "eth0"},
        identity=None,
    )

    server._record_workload_env(_plan(server._get_configured_env()))

    server._update_model_instance.assert_not_called()


@pytest.mark.parametrize("record", ["parameters", "environment"])
def test_failed_launch_record_does_not_block_or_leak(monkeypatch, caplog, record):
    server = _env_server(
        monkeypatch, user_env={}, host_env={}, pd_env={"UCX_NET_DEVICES": "eth0"}
    )
    env = server._get_configured_env()
    server._update_model_instance.side_effect = RuntimeError("private-config-value")

    with caplog.at_level(logging.WARNING, logger=base.__name__):
        if record == "parameters":
            server._record_injected_parameters(["--port", "8000"], env)
        else:
            server._record_workload_env(_plan(env))

    assert server._model_config_snapshot.injected_env is None
    assert "RuntimeError" in caplog.text
    assert "private-config-value" not in caplog.text


def _stored_instance(snapshot):
    now = datetime.now(timezone.utc)
    return ModelInstance(
        id=11,
        name="mi-1",
        model_id=1,
        model_name="m1",
        worker_id=1,
        pid=4321,
        source=SourceEnum.LOCAL_PATH,
        local_path="/models/m1",
        created_at=now,
        updated_at=now,
        state=ModelInstanceStateEnum.RUNNING,
        model_config_snapshot=snapshot,
    )


@pytest.mark.parametrize(("value", "expected"), [("true", True), ("false", False)])
def test_worker_keeps_injected_trust_decision_when_the_report_masks_its_value(
    monkeypatch, value, expected
):
    server = _env_server(monkeypatch, user_env={}, host_env={}, pd_env={})
    raw = [f"--trust-remote-code={value}"]
    masked = ["--trust-remote-code=••••••"]
    monkeypatch.setattr(base, "redact_parameters", lambda *args, **kwargs: masked)

    server._record_injected_parameters(raw, {})
    recorded = server._update_model_instance.call_args.kwargs
    captured = recorded["model_config_snapshot"]
    assert captured.launch_identity == _IDENTITY
    assert captured.injected_trust_remote_code is expected
    assert recorded["injected_backend_parameters"] == masked

    server._record_injected_env({"HOME": "/tmp"})
    persisted = ModelConfigSnapshot.model_validate_json(
        _recorded_snapshots(server)[-1].model_dump_json()
    )
    stored = _stored_instance(persisted)
    stored.injected_backend_parameters = recorded["injected_backend_parameters"]
    member = create_model_instance_snapshot(stored, _model())
    restored = type(member).model_validate_json(member.model_dump_json())
    assert restored.trust_remote_code is expected
    assert restored.injected_backend_parameters == (
        masked if expected else ["--trust-remote-code=false"]
    )


@pytest.mark.parametrize(("value", "expected"), [("true", True), ("false", False)])
def test_member_snapshot_reads_trust_from_raw_configuration_before_report_copy(
    value, expected
):
    masked = ["--trust-remote-code=••••••"]
    stored = _stored_instance(
        ModelConfigSnapshot(
            backend_parameters=[f"--trust-remote-code={value}"],
            report_backend_parameters=masked,
            launch_identity=_IDENTITY,
        )
    )

    member = create_model_instance_snapshot(stored, _model())
    restored = type(member).model_validate_json(member.model_dump_json())
    assert restored.trust_remote_code is expected
    assert restored.backend_parameters == (
        masked if expected else ["--trust-remote-code=false"]
    )


@pytest.mark.parametrize(
    "identity,expected_source,expected_env",
    [
        (
            _IDENTITY,
            "instance_snapshot",
            {"UCX_NET_DEVICES": "eth0", "X_KEY": "••••••"},
        ),
        # A record from another launch does not describe this process.
        (
            _IDENTITY.model_copy(update={"restart_count": 3}),
            "current_model",
            None,
        ),
    ],
)
def test_benchmark_member_snapshot_carries_the_launch_environment(
    identity, expected_source, expected_env
):
    stored = _stored_instance(
        ModelConfigSnapshot(
            env={"TEST": "123"},
            injected_env={"UCX_NET_DEVICES": "eth0", "X_KEY": "unmasked"},
            launch_identity=identity,
        )
    )

    report = create_model_instance_snapshot(stored, _model(env={"TEST": "123"}))

    assert report.config_source == expected_source
    assert report.env == {"TEST": "123"}
    assert report.injected_env == expected_env


def test_inherited_credential_is_masked_in_added_env(monkeypatch):
    server = _env_server(
        monkeypatch,
        user_env={},
        host_env={"SERVICE_API_KEY": "opaque-secret"},
        pd_env={},
    )
    env = server._get_configured_env()
    env["SERVICE_CONFIG"] = '{"value":"opaque-secret"}'
    server._record_workload_env(_plan(env))

    (snapshot,) = _recorded_snapshots(server)
    assert "SERVICE_API_KEY" not in snapshot.injected_env
    assert snapshot.injected_env["SERVICE_CONFIG"] == "••••••"
    assert "opaque-secret" not in snapshot.model_dump_json()


@pytest.mark.parametrize("inherited", [False, True])
def test_launch_credentials_mask_configured_report_fields(monkeypatch, inherited):
    credentials = {"SERVICE_TOKEN": "opaque-value"}
    user_env = {"ALIAS": "opaque-value", "MODE": "fast"}
    parameters = ["--upstream-header=X-Internal:opaque-value", "--port=8000"]
    server = _env_server(
        monkeypatch,
        user_env=user_env,
        host_env=credentials if inherited else {},
        pd_env={},
    )
    server._model_config_snapshot.backend_parameters = parameters.copy()
    env = server._get_configured_env()
    env.pop("NVIDIA_DISABLE_REQUIRE", None)
    env.update(credentials)
    server._record_workload_env(_plan(env))

    (snapshot,) = _recorded_snapshots(server)
    assert snapshot.env == user_env
    assert snapshot.backend_parameters == parameters
    assert env["SERVICE_TOKEN"] == "opaque-value"
    stored = _stored_instance(
        ModelConfigSnapshot.model_validate_json(snapshot.model_dump_json())
    )
    report = create_model_instance_snapshot(stored, _model(env=user_env))
    assert "opaque-value" not in report.model_dump_json()
    assert report.model_dump()["env"] == {"ALIAS": "••••••", "MODE": "fast"}
    assert "--port=8000" in report.model_dump()["backend_parameters"]

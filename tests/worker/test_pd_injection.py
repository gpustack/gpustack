"""The PD-mode catalog rendered into an engine launch.

Two properties are what these pin:

* a recipe reaches the process — `vllm-nixl`'s prefill role comes out as the
  three NIXL env variables plus one `--kv-transfer-config`, and its decode
  role differs from it in exactly one field (`kv_role`), because that is the
  whole of what the two sides disagree on;
* everything that cannot render correctly is visible. An unresolved
  placeholder survives verbatim with a warning, and a launch that cannot
  resolve one at all is refused rather than started wrong.

Never two `--kv-transfer-config` documents, whichever way the second one
arrives: vLLM reads the flag once, so a role that sets it itself takes it over
and the recipe stops contributing its own.
"""

import json
import logging
import types
from unittest.mock import Mock, call

import httpx
import pytest

from gpustack.schemas.models import (
    DisaggregationSpec,
    ExtendedKVCacheConfig,
    KVCacheModeEnum,
    Model,
    ModelInstance,
    PDModeEnum,
    PortBand,
    RoleSpec,
    SourceEnum,
    role_effective_model,
)
from gpustack.utils.template import deployment_variables
from gpustack.worker.pd_injection import (
    KV_TRANSFER_CONFIG_FLAG,
    PDInjection,
    PDInjectionError,
    render_pd_injection,
)


def _model(mode=PDModeEnum.VLLM_NIXL, roles=None, **kwargs) -> Model:
    if roles is None:
        roles = [
            RoleSpec(name="prefill", replicas=1),
            RoleSpec(name="decode", replicas=1),
            RoleSpec(name="router", replicas=1),
        ]
    return Model(
        id=1,
        name="llm",
        replicas=1,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/repo",
        owner_principal_id=1,
        roles=roles,
        disaggregation=(DisaggregationSpec(mode=mode) if mode is not None else None),
        **kwargs,
    )


def _instance(role="prefill", named_ports=None, **kwargs) -> ModelInstance:
    if named_ports is None:
        named_ports = {"kv_side_channel": PortBand(base=5600, count=1)}
    return ModelInstance(
        id=1,
        name="llm-0",
        model_id=1,
        model_name="llm",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/repo",
        worker_id=1,
        port=40000,
        role=role,
        group_id="g1",
        named_ports=named_ports,
        **kwargs,
    )


def _variables(**overrides):
    """What `_template_variables()` hands the injector on the worker."""
    variables = deployment_variables(
        model_path="/models/llm",
        port=40000,
        worker_ip="192.168.50.10",
        model_name="llm",
        gpu_count=1,
        gpu_ids=[0],
        role=overrides.pop("role", "prefill"),
        group_id="g1",
    )
    variables["net_device"] = "eth0"
    variables["runner_image"] = "gpustack/runner:cuda12.8-vllm0.20.0"
    variables.update(overrides)
    return variables


def _connector(injection):
    """The rendered `--kv-transfer-config` document."""
    assert KV_TRANSFER_CONFIG_FLAG in injection.args
    return json.loads(injection.args[injection.args.index(KV_TRANSFER_CONFIG_FLAG) + 1])


@pytest.fixture
def render_worker_pd(monkeypatch):
    from gpustack.worker import net_device
    from gpustack.worker.backends.vllm import VLLMServer

    monkeypatch.setattr(net_device, "candidate_kv_interfaces", lambda: ["eth0", "eth1"])

    def render(
        *,
        worker_value=None,
        local_value=None,
        cluster_value=None,
        model=None,
        role="prefill",
        workers=None,
    ):
        model = model or _model()
        instance = _instance(role)

        def variables(**overrides):
            values = _variables(role=instance.role)
            values.pop("net_device")
            values.update(overrides)
            return values

        worker = types.SimpleNamespace(
            id=2,
            name="worker-b",
            ifname="eth0",
            kv_transfer_ifname=worker_value,
            cluster_kv_transfer_ifname=cluster_value,
        )
        server = VLLMServer.__new__(VLLMServer)
        server._worker = worker
        server._clientset = types.SimpleNamespace(
            workers=(
                workers if workers is not None else Mock(get=Mock(return_value=worker))
            )
        )
        server._config = types.SimpleNamespace(kv_transfer_ifname=local_value)
        server._model_spec = model
        server._model = role_effective_model(model, instance.role)
        server._model_instance = instance
        server._resolve_image = lambda **_kw: (None, None)
        server._engine_inference_backend = lambda _spec: None
        server._template_variables = variables
        return server._pd_injection()

    return render


@pytest.mark.parametrize(
    "node,local,cluster,expected",
    [
        ("eth0,eth1", "local-kv", "cluster-kv", "eth0,eth1"),
        (None, " mlx5_0:1, mlx5_1:1 ", "cluster-kv", "mlx5_0:1,mlx5_1:1"),
        (" ", "\t", "all", "all"),
    ],
)
def test_worker_kv_interface_sources_reach_nixl(
    render_worker_pd, node, local, cluster, expected
):
    launch = render_worker_pd(
        worker_value=node, local_value=local, cluster_value=cluster
    )
    assert launch.env["UCX_NET_DEVICES"] == expected


def test_nixl_reads_the_latest_worker_setting_on_each_launch(render_worker_pd):
    model = _model(env={"UCX_NET_DEVICES": "{{net_device}}"})
    workers = Mock()
    workers.get.side_effect = [
        types.SimpleNamespace(kv_transfer_ifname=name, name="worker-b")
        for name in ("node-kv", "updated-kv")
    ]
    first = render_worker_pd(role="decode", model=model, workers=workers)
    second = render_worker_pd(role="decode", model=model, workers=workers)
    assert first.env["UCX_NET_DEVICES"] == "node-kv"
    assert second.env["UCX_NET_DEVICES"] == "updated-kv"
    assert workers.get.call_args_list == [call(2, use_cache=False)] * 2


@pytest.mark.parametrize("mode", [PDModeEnum.VLLM_NIXL, PDModeEnum.SGLANG_NIXL])
def test_nixl_reports_worker_settings_request_failure(render_worker_pd, mode):
    error = httpx.ReadTimeout("Worker API timed out")
    workers = Mock(get=Mock(side_effect=error))

    with pytest.raises(
        PDInjectionError, match="Cannot read KV transfer settings for worker 2"
    ) as failure:
        render_worker_pd(model=_model(mode=mode), role="decode", workers=workers)

    assert failure.value.__cause__ is error
    workers.get.assert_called_once_with(2, use_cache=False)


def test_nixl_automatic_selection_refuses_multiple_candidate_interfaces(
    render_worker_pd,
):
    with pytest.raises(PDInjectionError, match="KV transfer interface"):
        render_worker_pd()


@pytest.mark.parametrize("mode", [PDModeEnum.VLLM_NIXL, PDModeEnum.SGLANG_NIXL])
def test_nixl_forwards_an_explicit_device_without_worker_inventory(
    render_worker_pd, mode
):
    launch = render_worker_pd(
        model=_model(mode=mode), role="decode", worker_value="not-on-worker"
    )
    assert launch.env["UCX_NET_DEVICES"] == "not-on-worker"


def test_model_env_can_supply_the_nixl_device_on_a_multi_nic_worker(render_worker_pd):
    launch = render_worker_pd(model=_model(env={"UCX_NET_DEVICES": "custom-kv"}))
    assert launch.env["UCX_NET_DEVICES"] == "custom-kv"


def test_role_env_still_owns_the_nixl_device_when_worker_settings_change(
    render_worker_pd,
):
    model = _model(
        roles=[
            RoleSpec(name="prefill", replicas=1, env={"UCX_NET_DEVICES": "role-kv"}),
            RoleSpec(name="decode", replicas=1),
        ],
        env={"UCX_NET_DEVICES": "model-kv"},
    )
    launch = render_worker_pd(model=model, worker_value="missing-kv")
    assert launch.env["UCX_NET_DEVICES"] == "role-kv"


def test_vllm_nixl_prefill_renders_the_whole_launch():
    injection = render_pd_injection(_model(), _instance(), _variables())

    assert injection.env == {
        "VLLM_NIXL_SIDE_CHANNEL_HOST": "192.168.50.10",
        "VLLM_NIXL_SIDE_CHANNEL_PORT": "5600",
        "UCX_NET_DEVICES": "eth0",
    }
    assert injection.args == [
        KV_TRANSFER_CONFIG_FLAG,
        '{"kv_connector":"NixlConnector","kv_role":"kv_producer",'
        '"kv_load_failure_policy":"fail",'
        '"kv_connector_extra_config":{"kv_lease_duration":60}}',
    ]
    assert injection.files == {}
    # The lease window is a number in the document, not the string the
    # template was: the engine parses this as JSON.
    assert _connector(injection)["kv_connector_extra_config"] == {
        "kv_lease_duration": 60
    }


def test_vllm_nixl_decode_differs_only_in_kv_role():
    prefill = render_pd_injection(_model(), _instance("prefill"), _variables())
    decode = render_pd_injection(
        _model(), _instance("decode"), _variables(role="decode")
    )

    assert _connector(decode)["kv_role"] == "kv_consumer"
    assert _connector(prefill)["kv_role"] == "kv_producer"
    # Both sides bind and advertise their own side channel.
    assert decode.env == prefill.env


def test_kv_load_failure_policy_comes_from_the_deployment():
    model = _model()
    model.disaggregation.kv_load_failure_policy = "recompute"

    injection = render_pd_injection(model, _instance(), _variables())

    assert _connector(injection)["kv_load_failure_policy"] == "recompute"


def test_not_a_pd_instance_returns_none():
    # No `disaggregation` at all: plain multi-role orchestration.
    assert render_pd_injection(_model(mode=None), _instance(), _variables()) is None
    # No role: a single-role deployment.
    assert render_pd_injection(_model(), _instance(role=None), _variables()) is None


def test_router_role_is_not_an_engine_injection():
    """The router's command is assembled by the router path, not merged into
    an engine's launch — `mode.roles` has no entry for it."""
    assert (
        render_pd_injection(
            _model(),
            _instance("router", named_ports={"prometheus": PortBand(base=29000)}),
            _variables(role="router"),
            peers={"prefill": [("192.168.50.10", 40000)]},
        )
        is None
    )


def test_custom_mode_injects_nothing():
    assert (
        render_pd_injection(_model(mode=PDModeEnum.CUSTOM), _instance(), _variables())
        is None
    )


@pytest.mark.parametrize('running_role', ['prefill', 'decode'])
@pytest.mark.parametrize('independent', [False, True])
@pytest.mark.parametrize('frozen', [False, True])
def test_mixed_pd_connector_uses_each_roles_engine_family(
    monkeypatch, running_role, independent, frozen
):
    from gpustack.schemas.inference_backend import InferenceBackend
    from gpustack.schemas.pd_mode_resolution import PDResolvedRole
    from gpustack.schemas.pd_modes import PDMode, PDModeRole

    version = '0.31.0-mixed'
    vllm_backend = 'tenant-vllm' if independent else 'vLLM'
    sglang_backend = 'tenant-sglang' if independent else 'SGLang'
    command = '{{model_path}} --tensor_parallel_size=3'
    entrypoint = ['vllm', 'serve', '--dp=2']
    definitions = {
        'prefill': InferenceBackend.model_validate(
            {
                'backend_name': vllm_backend,
                'backend_family': 'vLLM' if independent else None,
                'version_configs': {
                    version: {
                        'entrypoint': ' '.join(entrypoint),
                        'run_command': command,
                    }
                },
            }
        ),
        'decode': InferenceBackend(
            backend_name=sglang_backend,
            backend_family='SGLang' if independent else None,
        ),
    }
    model = _model(
        mode=PDModeEnum.CUSTOM,
        roles=[
            RoleSpec(name='prefill', backend=vllm_backend, backend_version=version),
            RoleSpec(
                name='decode',
                backend=sglang_backend,
                backend_parameters=['--tp-size=5', '--dp-size=3'],
            ),
        ],
    )
    mode = PDMode(
        name='custom',
        roles={
            role: PDModeRole(
                env={
                    'PREFILL_LAYOUT': (
                        '{{roles.prefill.tensor_parallel_size}}:'
                        '{{roles.prefill.data_parallel_size}}'
                    ),
                    'DECODE_LAYOUT': (
                        '{{roles.decode.tensor_parallel_size}}:'
                        '{{roles.decode.data_parallel_size}}'
                    ),
                }
            )
            for role in ('prefill', 'decode')
        },
    )
    monkeypatch.setattr('gpustack.worker.pd_injection.get_pd_mode', lambda _: mode)

    if frozen:
        model.roles[0].run_command = command
        model._frozen_pd_entrypoints = {'prefill': entrypoint, 'decode': []}
        if independent:
            model._frozen_pd_engine_roles = {
                role: PDResolvedRole(
                    backend=definition.backend_name,
                    backend_family=definition.backend_family,
                    command_source='backend_version',
                )
                for role, definition in definitions.items()
            }
        definitions['prefill'].version_configs.root.clear()

    server = _backend(model, _instance(running_role, gpu_indexes=[0, 1]))
    server._pd_template_variables = lambda: {}
    server.inference_backend = definitions[running_role]
    peer = definitions['decode' if running_role == 'prefill' else 'prefill']
    server._engine_inference_backend = Mock(return_value=peer)

    assert server._pd_injection().env == {
        'PREFILL_LAYOUT': '3:2',
        'DECODE_LAYOUT': '5:3',
    }
    if frozen:
        server._engine_inference_backend.assert_not_called()
    elif independent or running_role == 'decode':
        assert (
            server._engine_inference_backend.call_args.args[0].backend
            == peer.backend_name
        )


def test_an_unallocated_port_band_stops_the_launch(caplog):
    """The renderer still leaves the placeholder rather than blanking it — a
    blank port is a plausible-looking wrong value — but the launch no longer
    proceeds with it. An argument carrying one is at least visible in the
    engine's echoed argv; an env var is not, and the port band lands in a
    variable."""
    with caplog.at_level(logging.WARNING):
        with pytest.raises(PDInjectionError, match="ports.kv_side_channel"):
            render_pd_injection(_model(), _instance(named_ports={}), _variables())

    assert "ports.kv_side_channel" in caplog.text


def test_an_underivable_net_device_stops_the_launch(caplog):
    """An unresolved `{{net_device}}` must not be rendered. A host with several
    candidate NICs makes `derive_net_device` refuse to guess, and a rendered
    literal `{{net_device}}` reaches HCCL as the name of an interface that does
    not exist: nothing fails loudly, the transport simply never connects.

    An Ascend recipe whose `{{net_device}}` is a control-plane socket takes
    `Worker.ifname` instead (`net_device_plane: control`) and so never reaches
    the refusal; the refusal governs the NIXL recipes, where an unresolvable NIC
    stops the launch rather than being rendered as `all`.

    The message has to name the escape hatch, because the operator's next
    question is where to put the answer."""
    variables = _variables()
    variables.pop("net_device")

    with caplog.at_level(logging.WARNING):
        with pytest.raises(PDInjectionError, match="kv_transfer_ifname") as e:
            render_pd_injection(_model(), _instance(), variables)

    assert "net_device" in str(e.value)


def test_spaced_placeholder_is_not_one():
    """`{{ worker_ip }}` is not a placeholder — the catalog loader rejects the
    spelling, and the renderer would leave it alone anyway."""
    model = _model()
    injection = render_pd_injection(model, _instance(), _variables())
    rendered = render_pd_injection(
        model, _instance(), {**_variables(), " worker_ip ": "10.0.0.1"}
    )
    assert rendered.env == injection.env


@pytest.mark.parametrize(
    "extended",
    [
        ExtendedKVCacheConfig(enabled=True, mode=KVCacheModeEnum.LOCAL),
        ExtendedKVCacheConfig(
            enabled=True, mode=KVCacheModeEnum.SHARED, cache_service_id=7
        ),
    ],
)
def test_pd_renders_its_own_connector_beside_an_extended_cache(extended):
    """The injector's job is this role's connector, whole. A cache that also
    contributes one is folded in later by `kv_transfer`, once the whole argv
    exists — which is where the per-role ordering can be applied. Refusing
    here would make the two mutually exclusive."""
    model = _model(extended_kv_cache=extended)

    injection = render_pd_injection(model, _instance(), _variables())

    assert KV_TRANSFER_CONFIG_FLAG in injection.args
    # Its own descriptor, not a composite: composing is not this seam's call.
    index = injection.args.index(KV_TRANSFER_CONFIG_FLAG)
    assert "NixlConnector" in injection.args[index + 1]


def test_a_per_role_cache_leaves_every_role_renderable():
    """Which sides take a cache is per role, and none of them is a reason to
    refuse the PD connector — the prefill side is exactly where a shared cache
    pays."""
    model = _model(
        roles=[
            RoleSpec(
                name="prefill",
                extended_kv_cache=ExtendedKVCacheConfig(
                    enabled=True, mode=KVCacheModeEnum.SHARED, cache_service_id=7
                ),
            ),
            RoleSpec(name="decode"),
        ]
    )

    assert render_pd_injection(model, _instance("prefill"), _variables()).args
    assert render_pd_injection(
        model, _instance("decode"), _variables(role="decode")
    ).args


def test_a_user_written_kv_transfer_config_takes_the_flag_over():
    """This asserted a refusal until the form started seeding the recipe's
    descriptor into the role's parameter list as an editable row.

    Setting the flag is the documented way to change it now, so it can no
    longer be read as going around us. What still must not happen is two
    descriptors — vLLM reads the flag once — so the injection drops its own
    and the user's is what reaches the engine."""
    model = _model(
        backend_parameters=[KV_TRANSFER_CONFIG_FLAG, '{"kv_connector":"Mine"}']
    )

    injection = render_pd_injection(model, _instance(), _variables())

    assert KV_TRANSFER_CONFIG_FLAG not in injection.args
    # The rest of the recipe still applies: only the one flag changed hands.
    assert injection.env


def test_sglang_pd_does_not_collide_with_a_shared_cache():
    """SGLang's disaggregation is configured through its own flags, so the
    exclusion is on the flag, not on "PD plus cache"."""
    model = _model(
        mode=PDModeEnum.SGLANG_MOONCAKE,
        extended_kv_cache=ExtendedKVCacheConfig(
            enabled=True, mode=KVCacheModeEnum.SHARED, cache_service_id=7
        ),
    )

    injection = render_pd_injection(
        model,
        _instance(named_ports={"bootstrap": PortBand(base=8998, count=1)}),
        _variables(),
    )

    assert injection.args == [
        "--disaggregation-mode",
        "prefill",
        "--disaggregation-bootstrap-port",
        "8998",
        "--disaggregation-transfer-backend",
        "mooncake",
    ]
    assert KV_TRANSFER_CONFIG_FLAG not in injection.args


def test_ascend_mooncake_carries_both_sides_parallelism_and_a_lease_env():
    model = _model(
        mode=PDModeEnum.VLLM_ASCEND_MOONCAKE,
        roles=[
            RoleSpec(
                name="prefill",
                backend_parameters=["--tensor-parallel-size", "8"],
            ),
            RoleSpec(
                name="decode",
                backend_parameters=["--tensor-parallel-size", "4", "--dp", "2"],
            ),
        ],
    )
    instance = _instance(named_ports={"kv_port": PortBand(base=41100, count=8)})

    injection = render_pd_injection(model, instance, _variables())
    descriptor = _connector(injection)

    # Cross-role: prefill's own config names decode's parallelism.
    assert descriptor["kv_connector_extra_config"]["prefill"]["tp_size"] == 8
    assert descriptor["kv_connector_extra_config"]["decode"]["tp_size"] == 4
    assert descriptor["kv_connector_extra_config"]["decode"]["dp_size"] == 2
    # The port lives inside the descriptor for this connector, as a number.
    assert descriptor["kv_port"] == 41100
    # A data parallelism nobody wrote resolves to 1 for a single-worker member,
    # because that is what the engine will run at — not a default chosen here.
    # Leaving it unresolved would force the user to write out a parameter that
    # only restates what the engine would do.
    assert descriptor["kv_connector_extra_config"]["prefill"]["dp_size"] == 1
    # Mooncake's abort window is an env var, and its engine default is 8
    # minutes with no Prometheus counter to notice an expiry.
    assert injection.env["VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT"] == "60"
    assert injection.env["HCCL_SOCKET_IFNAME"] == "eth0"


@pytest.mark.parametrize('frozen', [False, True])
@pytest.mark.parametrize(
    'prefill_flags,dp',
    [('--pipeline_parallel_size=2', 1), ('--data_parallel_size=2', 2), ('--pcp=2', 1)],
)
def test_ascend_connector_uses_each_roles_effective_launch(frozen, prefill_flags, dp):
    from gpustack.schemas.inference_backend import InferenceBackend
    from gpustack.server.pd.mode_catalog import get_pd_mode
    from gpustack.worker.backends.vllm import VLLMServer

    prefill_command = f'{{{{model_path}}}} {prefill_flags}'
    decode_entrypoint = ['vllm', 'serve', '--data_parallel_size=4', '--tp=8']
    decode_command = '{{model_path}} -dp 2 --tensor_parallel_size=4'
    definition = InferenceBackend.model_validate(
        {
            'backend_name': 'vLLM',
            'version_configs': {
                '0.31.0-prefill': {'run_command': prefill_command},
                '0.31.0-decode': {
                    'entrypoint': ' '.join(decode_entrypoint),
                    'run_command': decode_command,
                },
            },
        }
    )
    model = _model(
        mode=PDModeEnum.VLLM_ASCEND_MOONCAKE,
        backend='vLLM',
        roles=[
            RoleSpec(name='prefill', backend_version='0.31.0-prefill'),
            RoleSpec(
                name='decode',
                backend_version='0.31.0-decode',
                backend_parameters=['--tp=3'],
            ),
        ],
    )
    if frozen:
        model._frozen_pd_mode = get_pd_mode('vllm-ascend-mooncake')
        model._frozen_pd_entrypoints = {'decode': decode_entrypoint}
        model.roles[0].run_command = prefill_command
        model.roles[1].run_command = decode_command
        definition.version_configs.root.clear()

    instance = _instance(
        named_ports={'kv_port': PortBand(base=41100, count=2)}, gpu_indexes=[0, 1]
    )
    server = _backend(model, instance, server_class=VLLMServer)
    server.inference_backend = definition
    server._engine_inference_backend = Mock(return_value=definition)
    server._pd_template_variables = lambda: {'net_device': 'eth0'}

    extras = _connector(server._pd_injection())['kv_connector_extra_config']
    assert extras['prefill'] == {'tp_size': 1, 'dp_size': dp}
    assert extras['decode'] == {'tp_size': 3, 'dp_size': 2}
    assert server._engine_inference_backend.call_count == (0 if frozen else 1)


@pytest.mark.parametrize('source', ['entrypoint', 'command'])
@pytest.mark.parametrize(
    'flag,dp',
    [('--data_parallel_size', 2), ('--tp', 1), ('--pp', 1), ('--pcp', 1)],
)
def test_nixl_dp_ports_cover_every_publisher_and_side_channel(source, flag, dp):
    from gpustack.scheduler.port_budget import member_port_demand
    from gpustack.schemas.pd_modes import PDPortSpec
    from gpustack.server.pd.mode_catalog import get_pd_mode
    from gpustack.utils.model_ports import model_port_requests

    model = _model()
    mode = get_pd_mode('vllm-nixl').model_copy(deep=True)
    prefill = mode.role('prefill')
    prefill.ports.extend(
        PDPortSpec(name=name, count='{{data_parallel_size}}', inject_to='args')
        for name in ('kv_events', 'kv_events_replay')
    )
    prefill.args.extend(
        [
            '--kv-events-config',
            '{"endpoint":"tcp://*:{{ports.kv_events}}",'
            '"replay_endpoint":"tcp://*:{{ports.kv_events_replay}}",'
            '"topic":"{{kv_event_topic}}"}',
        ]
    )
    model._frozen_pd_mode = mode
    if source == 'entrypoint':
        model._frozen_pd_entrypoints = {'prefill': ['vllm', 'serve', f'{flag}=2']}
    else:
        model.roles[0].run_command = f'{{{{model_path}}}} {flag} 2'
    projected = role_effective_model(model, 'prefill')

    requests = model_port_requests(projected, 'prefill', [2])
    assert requests == [
        ('kv_side_channel', dp, None),
        ('kv_events', dp, None),
        ('kv_events_replay', dp, None),
        ('_api', 1, None),
    ]
    assert member_port_demand(projected, 'prefill', 2) == dp * 3 + 1

    ports = {
        name: PortBand(base=41000 + 2 * index, count=count)
        for index, (name, count, _) in enumerate(requests)
        if name != '_api'
    }
    instance = _instance(named_ports=ports, gpu_indexes=[0, 1])
    injection = render_pd_injection(model, instance, _variables())
    assert injection.env['VLLM_NIXL_SIDE_CHANNEL_PORT'] == '41000'
    assert injection.variables['ports.kv_side_channel.count'] == dp
    event_config = json.loads(
        injection.args[injection.args.index('--kv-events-config') + 1]
    )
    assert event_config == {
        'endpoint': 'tcp://*:41002',
        'replay_endpoint': 'tcp://*:41004',
        'topic': 'gpustack-1-r0-dp0',
    }


def test_nixl_lease_is_not_injected_as_an_env_var():
    """NIXL's window is a connector-config field; injecting it as an env var
    as well would be a second spelling of one fact."""
    injection = render_pd_injection(_model(), _instance(), _variables())
    assert "kv_lease_duration" not in injection.env


def _backend(model, instance, *, server_class=None):
    """A worker-side server object with only what the injection seams read.

    `_model_spec` is the unprojected model and `_model` the projection, which
    is the split the start path itself has: the injector must be handed the
    former, or a cross-role reference resolves against the running role's
    values.
    """
    from gpustack.schemas.models import role_effective_model
    from gpustack.worker.backends.custom import CustomServer

    server_class = server_class or CustomServer
    backend = server_class.__new__(server_class)
    backend._model_spec = model
    backend._model = role_effective_model(model, instance.role)
    backend._model_instance = instance
    backend._worker = types.SimpleNamespace(id=1, ip="192.168.50.10", ifname="eth0")
    backend._clientset = types.SimpleNamespace(
        workers=Mock(get=Mock(return_value=backend._worker))
    )
    # `kv_transfer_ifname` because this is the escape hatch a real multi-NIC host has
    # to use: the data plane refuses to derive a KV interface when several
    # are plausible, so a stub without it makes the outcome depend on how
    # many interfaces the machine running the tests happens to have.
    backend._config = types.SimpleNamespace(
        data_dir="/var/lib/gpustack", kv_transfer_ifname="eth0"
    )
    backend._model_path = "/models/llm"
    backend.inference_backend = None
    backend._get_selected_gpu_devices = lambda: []
    backend._resolve_image = lambda **kwargs: (
        "gpustack/runner:cuda12.8-vllm0.20.0",
        None,
    )
    return backend


@pytest.mark.parametrize(
    "mode,role_name,rank",
    [
        (PDModeEnum.VLLM_NIXL, "prefill", None),
        (PDModeEnum.VLLM_NIXL, "decode", None),
        (PDModeEnum.VLLM_NIXL, "decode", 1),
        (PDModeEnum.SGLANG_NIXL, "prefill", None),
        (PDModeEnum.SGLANG_NIXL, "decode", None),
    ],
)
@pytest.mark.parametrize("from_role", [False, True], ids=["model", "role"])
@pytest.mark.parametrize(
    "configured,expected,worker_settings",
    [
        (
            "{{net_device}}",
            "mlx5_2:1,ens5f0",
            {
                "kv_transfer_ifname": "mlx5_2:1 , ens5f0 ",
                "cluster_kv_transfer_ifname": "cluster-kv",
            },
        ),
        ("{{net_device}}", "ens6f0", {"cluster_kv_transfer_ifname": "ens6f0"}),
        (
            " \t",
            "mlx5_2:1,ens5f0",
            {"kv_transfer_ifname": "mlx5_2:1 , ens5f0 "},
        ),
        (" mlx5_A:1 , enP2s0 ", "mlx5_A:1,enP2s0", None),
        (" mlx5_{{port}}:1 , enP2s0 ", "mlx5_{port}:1,enP2s0", None),
    ],
)
def test_nixl_uses_the_resolved_device_in_the_launch_env(
    mode, role_name, rank, from_role, configured, expected, worker_settings
):
    from gpustack.schemas.models import DistributedServers
    from gpustack.worker.backends.sglang import SGLangServer
    from gpustack.worker.backends.vllm import VLLMServer

    env = {"UCX_NET_DEVICES": configured, "EXPLICIT_ENV": "{{model_name}}"}
    roles = [
        RoleSpec(
            name=name, replicas=1, env=env if from_role and name == role_name else None
        )
        for name in ("prefill", "decode")
    ]
    model = _model(
        mode,
        roles=roles,
        env={"UCX_NET_DEVICES": "model-device"} if from_role else env,
        backend_parameters=(
            ["--data-parallel-external-lb", "--dp=2"] if rank is not None else []
        ),
    )
    instance = _instance(role_name)
    if mode == PDModeEnum.SGLANG_NIXL and role_name == "prefill":
        instance.named_ports = {"bootstrap": PortBand(base=8998, count=1)}
    server_class = VLLMServer if mode == PDModeEnum.VLLM_NIXL else SGLangServer
    backend = _backend(model, instance, server_class=server_class)
    backend._config.cache_dir = None
    backend._config.kv_transfer_ifname = None
    if worker_settings is not None:
        backend._clientset.workers.get.return_value = types.SimpleNamespace(
            **worker_settings
        )

    if rank is None:
        port = instance.port
        launch_env = backend._get_configured_env(is_distributed=False)
    else:
        port = 42001
        instance.gpu_indexes = [0, 1]
        instance.distributed_servers = DistributedServers(workloads=[])
        instance.named_ports = {"kv_side_channel": PortBand(base=5600, count=2)}
        _, launch_env = backend._external_pd_rank(
            [], rank, port, types.SimpleNamespace(files=None)
        )

    assert launch_env["UCX_NET_DEVICES"] == expected.format(port=port)
    assert launch_env["EXPLICIT_ENV"] == instance.model_name
    assert backend._model.env["UCX_NET_DEVICES"] == configured
    assert backend._clientset.workers.get.call_args_list == (
        [call(backend._worker.id, use_cache=False)]
        if worker_settings is not None
        else []
    )


def test_unresolved_model_nixl_device_template_stops_the_launch():
    model = _model(env={"UCX_NET_DEVICES": "mlx5_{{unknown}}:1"})
    backend = _backend(model, _instance())

    with pytest.raises(PDInjectionError, match=r"UCX_NET_DEVICES=\{\{unknown\}\}"):
        backend._get_configured_env()


def test_managed_nixl_endpoint_renders_its_port_after_base_env():
    from gpustack.worker.backends.vllm import VLLMServer

    model = _model(env={"UCX_NET_DEVICES": "mlx5_{{port}}:1"})
    backend = _backend(model, _instance(), server_class=VLLMServer)
    backend._config.cache_dir = None

    env = backend._get_configured_env(is_distributed=False)
    _, managed_env = backend._managed_pd_endpoint(
        [], 42001, types.SimpleNamespace(files=None)
    )

    assert env["UCX_NET_DEVICES"] == "mlx5_40000:1"
    assert managed_env["UCX_NET_DEVICES"] == "mlx5_42001:1"


def test_start_path_carries_env_args_and_attributes_them_to_gpustack():
    model = _model(backend_parameters=["--max-model-len", "8192"])
    backend = _backend(model, _instance())

    env = backend._get_configured_env()
    assert env["VLLM_NIXL_SIDE_CHANNEL_HOST"] == "192.168.50.10"
    assert env["VLLM_NIXL_SIDE_CHANNEL_PORT"] == "5600"
    # The NIC the worker was told to put KV traffic on, never left as "all":
    # UCX picking for itself writes peer-unroutable bridge addresses into the
    # NIXL metadata and the far side fails the handshake.
    assert env["UCX_NET_DEVICES"] == "eth0"

    tokens = backend._flatten_backend_param()
    assert tokens[0] == KV_TRANSFER_CONFIG_FLAG
    assert json.loads(tokens[1])["kv_role"] == "kv_producer"
    assert tokens[2:] == ["--max-model-len", "8192"]

    arguments = ["vllm", "serve", "/models/llm"] + tokens
    injected = backend._get_injected_backend_parameters(arguments, tokens)
    assert injected[0] == KV_TRANSFER_CONFIG_FLAG
    assert "--max-model-len" not in injected


def test_a_users_parameter_is_rendered_like_an_env_value():
    """The two halves of a deployment's configuration follow one rule.

    `env` values have always been rendered; parameters were not, so the same
    `{{worker_ip}}` resolved in one and reached the engine verbatim in the
    other. The PD form is what made the split untenable — it seeds the recipe's
    own rows into the role's parameter list so they can be edited, and those
    rows are written in placeholders."""
    # Non-PD on purpose: the rule under test is the shared parameter path, and
    # a PD model would additionally need a derivable KV interface, which a
    # developer laptop with two candidate NICs does not have.
    model = _model(
        mode=None,
        backend_parameters=[
            "--served-model-name",
            "{{model_name}}",
            "--max-model-len=8192",
        ],
    )
    backend = _backend(model, _instance())

    tokens = backend._flatten_backend_param()

    assert "{{model_name}}" not in tokens
    assert tokens[tokens.index("--served-model-name") + 1] == "llm"
    # Everything without a placeholder is untouched.
    assert "--max-model-len=8192" in tokens


def test_an_unknown_placeholder_in_a_parameter_survives(caplog):
    """Same posture as `render` takes everywhere else: verbatim plus a
    warning. A user parameter may legitimately contain braces that are not
    ours, and blanking one would turn text they chose into a plausible-looking
    wrong value."""
    model = _model(mode=None, backend_parameters=["--chat-template", "{{not_ours}}"])
    backend = _backend(model, _instance())

    with caplog.at_level(logging.WARNING):
        tokens = backend._flatten_backend_param()

    assert "{{not_ours}}" in tokens
    assert "not_ours" in caplog.text


def test_a_json_parameter_keeps_its_quotes_through_rendering():
    """Rendering is per token, after `flatten_to_argv` has decided what a token
    is. Doing it over the joined string would give a value containing a space a
    second chance to be split — which for a JSON document means losing its
    quotes."""
    model = _model(
        mode=None,
        backend_parameters=[
            "--kv-transfer-config",
            '{"kv_connector":"Mine","host":"{{worker_ip}}"}',
        ],
    )
    backend = _backend(model, _instance())

    tokens = backend._flatten_backend_param()
    document = tokens[tokens.index("--kv-transfer-config") + 1]

    assert json.loads(document) == {
        "kv_connector": "Mine",
        "host": "192.168.50.10",
    }


def test_standalone_deployment_keeps_backend_settings():
    model = _model(mode=None, backend_parameters=["--max-model-len", "8192"])
    backend = _backend(model, _instance())

    assert backend._pd_injection() is None
    assert backend._flatten_backend_param() == ["--max-model-len", "8192"]
    assert "VLLM_NIXL_SIDE_CHANNEL_HOST" not in backend._get_configured_env()
    assert backend._cache_injection_files() == {}


def test_a_refused_injection_stays_refused_at_every_seam():
    """The refusal must not be cached as "nothing to inject": the seams run in
    sequence, and a seam that swallowed the first one would then start the
    engine with neither connector.

    A band the scheduler never allocated is the refusal used here: the recipe
    names `{{ports.kv_side_channel}}` and this instance carries no such band,
    so the placeholder would otherwise reach the engine verbatim.
    """
    backend = _backend(_model(), _instance(named_ports={}))

    with pytest.raises(PDInjectionError):
        backend._get_configured_env()
    with pytest.raises(PDInjectionError):
        backend._flatten_backend_param()


def test_a_role_that_writes_its_own_connector_keeps_it(caplog):
    """Same rule as an env override: what the role wrote explicitly wins.

    Injecting a second `--kv-transfer-config` beside it would leave the engine
    with two descriptors for one flag, so the recipe's own is withheld — and
    said out loud, because a connector silently not injected is a group that
    comes up looking configured and transfers nothing.
    """
    model = _model(
        backend_parameters=[KV_TRANSFER_CONFIG_FLAG, '{"kv_connector":"Mine"}']
    )
    backend = _backend(model, _instance())

    with caplog.at_level(logging.WARNING):
        tokens = backend._flatten_backend_param()

    assert tokens == [KV_TRANSFER_CONFIG_FLAG, '{"kv_connector":"Mine"}']
    assert KV_TRANSFER_CONFIG_FLAG in caplog.text


@pytest.fixture(params=["vLLM", "vendor-custom"])
def vllm_definition(request):
    from gpustack.schemas.inference_backend import InferenceBackend

    return InferenceBackend(
        backend_name=request.param,
        backend_family="vLLM" if request.param != "vLLM" else None,
    )


def test_bound_nixl_connector_edits_render_once_with_the_recipe_context(
    vllm_definition,
):
    from gpustack.server.pd.mode_catalog import get_pd_mode

    model = _model(
        backend=vllm_definition.backend_name,
        backend_parameters=[
            KV_TRANSFER_CONFIG_FLAG,
            '{"kv_connector":"NixlConnector","kv_role":"kv_producer",'
            '"kv_load_failure_policy":"{{kv_load_failure_policy}}",'
            '"kv_connector_extra_config":{"kv_lease_duration":"{{kv_lease_duration}}","engine_ttl":12}}',
        ],
        env={"VLLM_NIXL_SIDE_CHANNEL_PORT": "{{ports.kv_side_channel}}"},
    )
    model._frozen_pd_mode = get_pd_mode("vllm-nixl")
    backend = _backend(model, _instance())
    backend.inference_backend = vllm_definition
    backend._backend_family = vllm_definition.backend_family

    argv = backend._flatten_backend_param()
    assert argv.count(KV_TRANSFER_CONFIG_FLAG) == 1
    assert json.loads(argv[1]) == {
        "kv_connector": "NixlConnector",
        "kv_role": "kv_producer",
        "kv_load_failure_policy": "fail",
        "kv_connector_extra_config": {"kv_lease_duration": 60, "engine_ttl": 12},
    }
    assert backend._get_configured_env()["VLLM_NIXL_SIDE_CHANNEL_PORT"] == "5600"


@pytest.mark.parametrize(
    ("role", "kv_role"), [("prefill", "kv_producer"), ("decode", "kv_consumer")]
)
def test_bound_ascend_connector_edits_keep_json_types(vllm_definition, role, kv_role):
    from gpustack.server.pd.mode_catalog import get_pd_mode
    from gpustack.worker.backends.vllm import VLLMServer

    extras = {
        "prefill": {
            "tp_size": "{{roles.prefill.tensor_parallel_size}}",
            "dp_size": "{{roles.prefill.data_parallel_size}}",
        },
        "decode": {
            "tp_size": "{{roles.decode.tensor_parallel_size}}",
            "dp_size": "{{roles.decode.data_parallel_size}}",
        },
        "edited_string": "001",
        "string_template": "{{model_name}}",
        "endpoint": "tcp://{{worker_ip}}:{{ports.kv_port}}",
    }
    descriptor = {
        "kv_connector": "MooncakeConnectorV1",
        "kv_role": kv_role,
        "kv_port": "{{ports.kv_port}}",
        "kv_connector_extra_config": extras,
    }
    model = _model(
        mode=PDModeEnum.VLLM_ASCEND_MOONCAKE,
        backend=vllm_definition.backend_name,
        backend_parameters=["--tp=1", KV_TRANSFER_CONFIG_FLAG, json.dumps(descriptor)],
    )
    model.name = "001"
    model._frozen_pd_mode = get_pd_mode(PDModeEnum.VLLM_ASCEND_MOONCAKE)
    instance = _instance(
        role, named_ports={"kv_port": PortBand(base=5600, count=1)}, gpu_indexes=[0]
    )
    instance.model_name = model.name
    backend = _backend(model, instance, server_class=VLLMServer)
    backend.inference_backend = vllm_definition
    backend._backend_family = vllm_definition.backend_family
    argv = backend._flatten_backend_param()
    assert argv.count(KV_TRANSFER_CONFIG_FLAG) == 1
    assert json.loads(argv[argv.index(KV_TRANSFER_CONFIG_FLAG) + 1]) == {
        **descriptor,
        "kv_port": 5600,
        "kv_connector_extra_config": {
            "prefill": {"tp_size": 1, "dp_size": 1},
            "decode": {"tp_size": 1, "dp_size": 1},
            "edited_string": "001",
            "string_template": "001",
            "endpoint": "tcp://192.168.50.10:5600",
        },
    }


def test_bound_nixl_endpoint_edit_overrides_the_default_port():
    from gpustack.server.pd.mode_catalog import get_pd_mode

    model = _model(backend="vLLM", env={"VLLM_NIXL_SIDE_CHANNEL_PORT": "4400"})
    model._frozen_pd_mode = get_pd_mode("vllm-nixl")
    backend = _backend(model, _instance())

    assert backend._get_configured_env()["VLLM_NIXL_SIDE_CHANNEL_PORT"] == "4400"


def test_bound_nixl_removed_device_default_is_not_rendered(monkeypatch):
    from gpustack.schemas.model_revisions import PDExecutionConfig
    from gpustack.schemas.models import ModelPublic, RoleDefaultSuppressions
    from gpustack.server.pd.mode_resolver import resolve_pd_deployment
    from gpustack.worker.pd_execution import project_pd_execution_model

    monkeypatch.delenv("UCX_NET_DEVICES", raising=False)
    model = _model(backend="vLLM", image_name="example/vllm:0.33.0")
    model.roles[0].default_suppressions = RoleDefaultSuppressions(
        env=["UCX_NET_DEVICES"]
    )
    result = resolve_pd_deployment(
        model, {"nvidia"}, {}, {}, router_platforms={"linux/amd64"}
    )
    assert result.plan is not None, result.reasons
    spec = model.model_dump(mode="json")
    spec.update(created_at="2026-11-01T00:00:00Z", updated_at="2026-11-01T00:00:00Z")
    frozen = project_pd_execution_model(
        ModelPublic.model_validate(spec),
        PDExecutionConfig(revision=1, spec=spec, plan=result.plan),
    )
    backend = _backend(frozen, _instance())
    backend._resolve_nixl_device = Mock(side_effect=AssertionError("unused NIC"))

    env = backend._get_configured_env()
    assert "UCX_NET_DEVICES" not in env
    assert env["VLLM_NIXL_SIDE_CHANNEL_PORT"] == "5600"
    assert (
        result.plan.mode_spec.role("prefill").env["UCX_NET_DEVICES"] == "{{net_device}}"
    )


def test_model_env_overrides_the_injection_but_says_so(caplog):
    model = _model(env={"VLLM_NIXL_SIDE_CHANNEL_HOST": "192.168.50.20"})
    backend = _backend(model, _instance())

    with caplog.at_level(logging.WARNING):
        env = backend._get_configured_env()

    assert env["UCX_NET_DEVICES"] == "eth0"
    assert env["VLLM_NIXL_SIDE_CHANNEL_HOST"] == "192.168.50.20"
    assert "VLLM_NIXL_SIDE_CHANNEL_HOST" in caplog.text


@pytest.mark.parametrize(
    "draft,rendered",
    [
        (["--kv-transfer-config", "draft"], ["--kv-transfer-config", "rendered"]),
        (["--kv_transfer_config=draft"], ["--kv_transfer_config=rendered"]),
    ],
)
def test_kv_transfer_override_replaces_last_flag(draft, rendered):
    defaults = ["--kv-transfer-config", "default", "--port", "8000"]
    injection = PDInjection(kv_transfer_override="rendered")
    assert injection.apply_kv_transfer_override(defaults + draft) == defaults + rendered


def test_injection_files_join_the_shared_cache_files(caplog):
    from gpustack.schemas.cache_services import CacheConfigSnapshot
    from gpustack.worker.pd_injection import PDInjection

    instance = _instance()
    instance.cache_config = CacheConfigSnapshot(
        cache_service_id=1,
        injected=True,
        files={"/tmp/cache.json": "cache", "/tmp/both.json": "cache"},
    )
    backend = _backend(_model(mode=None), instance)
    backend._pd_injection_resolved = True
    backend._pd_injection_cache = PDInjection(
        files={"/tmp/pd.json": "pd", "/tmp/both.json": "pd"}
    )

    with caplog.at_level(logging.WARNING):
        files = backend._cache_injection_files()

    assert files == {
        "/tmp/cache.json": "cache",
        "/tmp/pd.json": "pd",
        "/tmp/both.json": "pd",
    }
    assert "/tmp/both.json" in caplog.text
    # And the serving script writes every one of them before the engine runs.
    script = backend._get_serving_command_script({})
    assert "/tmp/pd.json" in script and "/tmp/cache.json" in script


def test_unknown_mode_returns_none_and_warns(caplog):
    model = _model()
    model.disaggregation = types.SimpleNamespace(
        mode="not-a-mode", kv_load_failure_policy="fail"
    )

    with caplog.at_level(logging.WARNING):
        assert render_pd_injection(model, _instance(), _variables()) is None

    assert "not-a-mode" in caplog.text


# --- the host IPC trade-off ------------------------------------------------ #


def test_a_disaggregated_member_with_a_cache_is_told_what_it_traded(caplog):
    """A shared cache wants the host IPC namespace, for the CUDA-IPC path that
    passes KV buffers instead of copying them. A KV connector wants a private
    /dev/shm, and joining the host namespace replaces it with the host's,
    dropping the shm_size the workload was given.

    Both configurations run, so this does not refuse. What it must not do is
    decide silently: the person who cares cannot otherwise see the question
    was asked, and both directions are one env away."""
    from gpustack.schemas.cache_services import CacheConfigSnapshot

    instance = _instance()
    instance.cache_config = CacheConfigSnapshot(cache_service_id=7, injected=True)
    backend = _backend(_model(), instance)

    with caplog.at_level(logging.WARNING):
        assert backend._host_ipc_enabled() is True

    assert "/dev/shm" in caplog.text
    assert "GPUSTACK_HOST_IPC" in caplog.text


def test_a_role_less_deployment_with_a_cache_is_not_warned(caplog):
    """No connector, no tension — the derivation is just the cache's own
    requirement and there is nothing being traded away."""
    from gpustack.schemas.cache_services import CacheConfigSnapshot

    instance = _instance()
    instance.role = None
    instance.cache_config = CacheConfigSnapshot(cache_service_id=7, injected=True)
    model = _model()
    model.disaggregation = None
    backend = _backend(model, instance)

    with caplog.at_level(logging.WARNING):
        assert backend._host_ipc_enabled() is True

    assert "/dev/shm" not in caplog.text


def test_the_warning_is_said_once(caplog):
    """It is derived on every workload build; repeating it per build would
    bury the things that happen once."""
    from gpustack.schemas.cache_services import CacheConfigSnapshot

    instance = _instance()
    instance.cache_config = CacheConfigSnapshot(cache_service_id=7, injected=True)
    backend = _backend(_model(), instance)

    with caplog.at_level(logging.WARNING):
        backend._host_ipc_enabled()
        backend._host_ipc_enabled()

    assert caplog.text.count("GPUSTACK_HOST_IPC") == 1


def test_the_escape_hatch_wins_and_says_nothing(caplog):
    """An explicit answer is not a trade-off being made for anyone."""
    from gpustack.schemas.cache_services import CacheConfigSnapshot

    instance = _instance()
    instance.cache_config = CacheConfigSnapshot(cache_service_id=7, injected=True)
    backend = _backend(_model(env={"GPUSTACK_HOST_IPC": "false"}), instance)

    with caplog.at_level(logging.WARNING):
        assert backend._host_ipc_enabled() is False

    assert "/dev/shm" not in caplog.text


# --- a placeholder must not reach the engine ------------------------------- #


def test_an_unrendered_env_var_stops_the_launch():
    """An argument that keeps its placeholder survives visibly — vLLM echoes
    its argv into the log and the scanner recognises the shape. An environment
    variable does not: `HCCL_SOCKET_IFNAME={{net_device}}` reaches HCCL as the
    literal name of an interface that does not exist, and what comes back is a
    transport that quietly never connects.

    A placeholder reaches this point when a host has several candidate NICs and
    `derive_net_device` refuses to guess between them. The refusal is
    defensible; its consequence would be invisible — hence the hard stop."""
    from gpustack.worker.pd_injection import PDInjection, _refuse_unrendered

    injection = PDInjection(
        env={"HCCL_SOCKET_IFNAME": "{{net_device}}", "HCCL_IF_IP": "10.0.0.1"},
        args=["--host", "10.0.0.1"],
    )

    with pytest.raises(
        PDInjectionError, match="HCCL_SOCKET_IFNAME=\\{\\{net_device\\}\\}"
    ):
        _refuse_unrendered(injection, "mode 'm' role 'prefill'")


def test_an_unrendered_argument_stops_the_launch_too():
    from gpustack.worker.pd_injection import PDInjection, _refuse_unrendered

    injection = PDInjection(args=["--port", "{{ports.kv_port}}"])

    with pytest.raises(PDInjectionError, match="ports.kv_port"):
        _refuse_unrendered(injection, "where")


def test_every_unrendered_placeholder_is_named_not_counted():
    """`{{net_device}}` and `{{ports.kv_port}}` are fixed in entirely different
    places, so a count tells the operator nothing about where to go."""
    from gpustack.worker.pd_injection import PDInjection, _refuse_unrendered

    injection = PDInjection(env={"A": "{{net_device}}"}, args=["{{ports.kv_port}}"])

    with pytest.raises(PDInjectionError) as e:
        _refuse_unrendered(injection, "where")
    assert "net_device" in str(e.value) and "ports.kv_port" in str(e.value)


def test_a_fully_rendered_injection_passes():
    from gpustack.worker.pd_injection import PDInjection, _refuse_unrendered

    _refuse_unrendered(
        PDInjection(env={"A": "eno1"}, args=["--port", "40001"]), "where"
    )


def test_a_multi_worker_member_leaves_its_parallelism_to_the_engine():
    """The other half of the implicit rule, and the reason it is not a plain
    default. For a member spanning workers the shape decides dp and dpl, that
    decision is made further down the vLLM path, and a number guessed here
    would go into a Mooncake descriptor the engine then contradicts — a pairing
    that fails at handshake, which is worse than the launch refusing."""
    from types import SimpleNamespace

    from gpustack.worker.pd_injection import _implicit_parallelism

    single = SimpleNamespace(gpu_indexes=[0, 1], distributed_servers=None)
    spanning = SimpleNamespace(
        gpu_indexes=[0, 1],
        distributed_servers=SimpleNamespace(subordinate_workers=[object()]),
    )

    assert _implicit_parallelism({}, single, "prefill") == {
        "tensor_parallel_size": 2,
        "data_parallel_size": 1,
    }
    assert _implicit_parallelism({}, spanning, "prefill") == {}


def test_a_declared_parallelism_is_never_overwritten():
    """The implicit rule fills gaps; it does not have opinions."""
    from types import SimpleNamespace

    from gpustack.worker.pd_injection import _implicit_parallelism

    instance = SimpleNamespace(gpu_indexes=[0, 1, 2, 3], distributed_servers=None)

    assert (
        _implicit_parallelism(
            {"tensor_parallel_size": 2, "data_parallel_size": 4}, instance, "prefill"
        )
        == {}
    )


# --- host mounts ----------------------------------------------------------- #


def test_the_ascend_recipe_asks_for_the_hccn_map_on_both_sides():
    """The mount is what makes cross-host transfers work at all.

    AscendDirectTransport resolves a peer's host address to per-card RoCE
    addresses through `/etc/hccn.conf`, and the Ascend container runtime
    injects the devices and the driver but not that file. Without it every
    rank's `batch_transfer_sync_read` returns -1 cross-host while same-host
    transfers succeed, and the connector logs the exception, sends its done
    signal and lets decode answer 200 with garbage.
    """
    # The recipe's connector names both roles' parallelism, so both roles
    # have to declare it or the render refuses before reaching the mounts.
    roles = [
        RoleSpec(
            name="prefill", replicas=1, backend_parameters=["--tensor-parallel-size=4"]
        ),
        RoleSpec(
            name="decode", replicas=1, backend_parameters=["--tensor-parallel-size=2"]
        ),
        RoleSpec(name="router", replicas=1),
    ]
    for role in ("prefill", "decode"):
        injection = render_pd_injection(
            _model(mode=PDModeEnum.VLLM_ASCEND_MOONCAKE, roles=roles),
            _instance(
                role=role, named_ports={"kv_port": PortBand(base=41100, count=8)}
            ),
            _variables(role=role),
        )
        assert injection.host_files == ["/etc/hccn.conf"], role
        assert injection.host_mounts == [], role


def test_a_recipe_that_needs_no_host_file_asks_for_none():
    """NIXL reaches its peers over the host stack, so there is nothing to
    mount — and a mount every recipe carried would be a host path bound into
    containers that have no use for it."""
    injection = render_pd_injection(_model(), _instance(), _variables())
    assert injection.host_mounts == []
    assert injection.host_files == []


@pytest.mark.parametrize("channel", ["host_mounts", "host_files"])
def test_an_unrendered_mount_path_stops_the_launch(channel):
    """Same class as an unrendered env: the bind either fails or creates an
    empty directory where the transport expects a file, and neither says
    why."""
    from gpustack.schemas.pd_modes import PDMode, PDModeRole
    from gpustack.worker import pd_injection as module

    mode = PDMode(
        name=PDModeEnum.VLLM_NIXL.value,
        backends=["vLLM"],
        roles={"prefill": PDModeRole(**{channel: ["/etc/{{nowhere}}.conf"]})},
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(module, "get_pd_mode", lambda name: mode)
        with pytest.raises(PDInjectionError) as excinfo:
            render_pd_injection(_model(), _instance(), _variables())
    assert "{{nowhere}}" in str(excinfo.value)


def test_the_mount_reaches_the_container_read_only():
    """The channel only pays off if the container actually gets it, so the
    assertion is on the runtime's mount list rather than on the injection."""
    from gpustack_runtime.deployer import ContainerMountModeEnum

    from gpustack.worker.backends.base import InferenceServer
    from gpustack.worker.pd_injection import PDInjection

    class _Stub:
        _model = _model()
        _model_path = None
        _compile_cache_dirs = ()

        def _pd_injection(self):
            return PDInjection(host_mounts=["/host/config"])

    mounts = InferenceServer._get_configured_mounts(_Stub())
    assert [(m.path, m.mode) for m in mounts] == [
        ("/host/config", ContainerMountModeEnum.ROX)
    ]


@pytest.mark.parametrize("mirrored", [True, False])
def test_host_files_generate_read_only_kubernetes_file_volumes(monkeypatch, mirrored):
    from kubernetes import client as k8s
    from gpustack_runtime import envs as runtime_envs
    from gpustack_runtime.deployer import Container, WorkloadPlan
    from gpustack_runtime.deployer.kubernetes import KubernetesDeployer
    from gpustack.worker.backends.base import InferenceServer
    from gpustack.worker.pd_injection import PDInjection

    monkeypatch.setattr(
        runtime_envs, "GPUSTACK_RUNTIME_DEPLOY_MIRRORED_DEPLOYMENT", mirrored
    )

    class _Stub:
        _model = _model()
        _model_path = "/models/model/config.json"
        _compile_cache_dirs = ()

        def _pd_injection(self):
            return PDInjection(host_files=["/etc/hccn.conf"])

    backend = _Stub()
    container = Container(
        name="engine",
        image="test",
        files=InferenceServer._get_configured_files(backend),
        mounts=InferenceServer._get_configured_mounts(backend),
    )
    pod_container = k8s.V1Container(name="engine")
    pod = k8s.V1Pod(spec=k8s.V1PodSpec(containers=[pod_container]))
    plan = WorkloadPlan(name="test", containers=[container])
    volume_name_mappings = KubernetesDeployer._append_pod_volumes(pod, plan, {})
    KubernetesDeployer._append_container_volume_mounts(
        pod_container, container, 0, {}, *volume_name_mappings
    )

    volume = next(v for v in pod.spec.volumes if v.host_path.path == "/etc/hccn.conf")
    mount = next(m for m in pod_container.volume_mounts if m.name == volume.name)
    assert volume.host_path.type == "File"
    assert mount.mount_path == "/etc/hccn.conf"
    assert mount.read_only is True
    assert container.files[0].content is None
    assert [m.path for m in container.mounts] == ([] if mirrored else ["/models/model"])


def test_host_file_paths_are_rendered_and_deduplicated(monkeypatch):
    from gpustack.schemas.pd_modes import PDMode, PDModeRole
    from gpustack.worker import pd_injection as module

    mode = PDMode(
        name=PDModeEnum.VLLM_NIXL.value,
        backends=["vLLM"],
        roles={
            "prefill": PDModeRole(
                host_files=["{{model_path}}/config", "/models/llm/config"]
            )
        },
    )
    monkeypatch.setattr(module, "get_pd_mode", lambda name: mode)
    injection = render_pd_injection(_model(), _instance(), _variables())
    assert injection.host_files == ["/models/llm/config"]


@pytest.mark.parametrize("leader", [True, False])
def test_vllm_workload_passes_host_files_to_engine_and_ray(monkeypatch, leader):
    from gpustack.schemas.inference_backend import ContainerEnvConfig
    from gpustack.worker.backends import vllm
    from gpustack.worker.pd_injection import PDInjection

    backend = vllm.VLLMServer.__new__(vllm.VLLMServer)
    backend._model = _model()
    backend._model_instance = _instance()
    backend._model_path = None
    backend._pd_injection = lambda: PDInjection(host_files=["/etc/hccn.conf"])
    backend._override_entrypoint = lambda command, args, script: (command, args)
    backend._get_configured_resources = lambda: {}
    backend._get_configured_ports = lambda: []
    backend._get_container_env_config = lambda env: ContainerEnvConfig()
    backend._host_ipc_enabled = lambda: False
    backend._build_ray_configuration = lambda **kwargs: (["ray"], [], [])
    backend._transform_workload_plan = lambda plan: plan
    monkeypatch.setattr(vllm, "resolve_executor_backend", lambda *args: "ray")
    plans = []
    monkeypatch.setattr(vllm, "create_workload", plans.append)

    backend._create_workload(
        types.SimpleNamespace(
            name="pd-engine", distributed_follower=not leader, distributed_leader=leader
        ),
        ["vllm"],
        None,
        [],
        {},
        "test",
    )

    assert len(plans) == 1
    assert len(plans[0].containers) == (2 if leader else 1)
    for container in plans[0].containers:
        assert [(f.path, f.content, f.mode) for f in container.files] == [
            ("/etc/hccn.conf", None, 0o444)
        ]
        assert all(m.path != "/etc/hccn.conf" for m in container.mounts)


# --- whose cards are whose ------------------------------------------------- #


def test_a_peer_that_pins_its_own_cards_is_not_read_off_the_running_member():
    """`{{roles.decode.tensor_parallel_size}}` must not resolve off the running
    member: rendering the prefill's own card count there writes 4 into
    Mooncake's descriptor for a decode pinned to one card — a number decode's
    engine contradicts the moment it derives its own, which is the handshake
    failure the implicit rule exists to avoid.

    A peer that pinned its own cards can be answered from the spec, and is."""
    from gpustack.schemas.models import GPUSelector

    model = _model(
        mode=PDModeEnum.VLLM_ASCEND_MOONCAKE,
        roles=[
            RoleSpec(name="prefill", replicas=1),
            RoleSpec(
                name="decode",
                replicas=1,
                gpu_selector=GPUSelector(gpu_ids=["w1:npu:4"]),
            ),
        ],
    )
    instance = _instance(
        named_ports={"kv_port": PortBand(base=41100, count=4)},
        gpu_indexes=[0, 1, 2, 3],
    )

    descriptor = _connector(render_pd_injection(model, instance, _variables()))
    extra = descriptor["kv_connector_extra_config"]

    assert extra["prefill"]["tp_size"] == 4
    assert extra["decode"]["tp_size"] == 1


def test_two_silent_roles_still_render_from_the_member_that_is_starting():
    """The deliberate limit of the fix above. The peer's own member cannot be
    consulted here — prefill routinely starts before decode has been placed, so
    its `gpu_indexes` may not exist yet — and refusing to render would break
    the silent 1P1D the implicit rule was written for. With no per-role pin
    both roles are sized by the same auto-selection of the same model, so the
    running member's count is the honest answer rather than a guess."""
    model = _model(mode=PDModeEnum.VLLM_ASCEND_MOONCAKE)
    instance = _instance(
        named_ports={"kv_port": PortBand(base=41100, count=2)},
        gpu_indexes=[0, 1],
    )

    extra = _connector(render_pd_injection(model, instance, _variables()))[
        "kv_connector_extra_config"
    ]
    assert extra["prefill"]["tp_size"] == 2
    assert extra["decode"]["tp_size"] == 2


def test_a_peers_declared_parallelism_still_wins_over_its_pin():
    """The pin only answers for a role that wrote nothing. A decode that
    declares TP2 on four pinned cards is a decode at TP2, and the descriptor
    has to carry what the engine will run."""
    from gpustack.schemas.models import GPUSelector

    model = _model(
        mode=PDModeEnum.VLLM_ASCEND_MOONCAKE,
        roles=[
            RoleSpec(name="prefill", replicas=1),
            RoleSpec(
                name="decode",
                replicas=1,
                backend_parameters=["--tensor-parallel-size", "2"],
                gpu_selector=GPUSelector(
                    gpu_ids=["w1:npu:4", "w1:npu:5", "w1:npu:6", "w1:npu:7"]
                ),
            ),
        ],
    )
    instance = _instance(
        named_ports={"kv_port": PortBand(base=41100, count=4)},
        gpu_indexes=[0, 1, 2, 3],
    )

    extra = _connector(render_pd_injection(model, instance, _variables()))[
        "kv_connector_extra_config"
    ]
    assert extra["decode"]["tp_size"] == 2


def test_a_placeholder_inside_a_rendered_file_is_refused_too():
    """The least visible of the four places one can survive.

    A file's contents reach no argv echo and no environment — they are written
    into a config the engine reads, and an interface name or port band left as
    `{{...}}` there fails inside the transfer engine, far from anything that
    names the cause.
    """
    from gpustack.worker.pd_injection import PDInjection, _refuse_unrendered

    injection = PDInjection(
        files={"/etc/mooncake.json": '{"device_name": "{{net_device}}"}'}
    )

    with pytest.raises(PDInjectionError) as excinfo:
        _refuse_unrendered(injection, "PD mode 'x' role 'prefill'")

    assert "/etc/mooncake.json" in str(excinfo.value)
    assert "{{net_device}}" in str(excinfo.value)


def test_a_peer_pinned_across_machines_refuses_rather_than_borrows():
    """The third case, between the two above: a peer that DID pin, across
    machines.

    Its own pin cannot answer — the world size of a distributed member is
    split into tp and pp much further down the vLLM path — so the pin reads as
    silent, exactly as no pin does. Borrowing the running member's count there
    writes a number into Mooncake's descriptor that decode's engine then
    contradicts, and a handshake failure is a worse way to learn this than a
    launch that refuses. The placeholder survives to the refusal instead.
    """
    from gpustack.schemas.models import GPUSelector

    model = _model(
        mode=PDModeEnum.VLLM_ASCEND_MOONCAKE,
        roles=[
            RoleSpec(name="prefill", replicas=1),
            RoleSpec(
                name="decode",
                replicas=1,
                gpu_selector=GPUSelector(gpu_ids=["w1:npu:0", "w2:npu:0"]),
            ),
        ],
    )
    instance = _instance(
        named_ports={"kv_port": PortBand(base=41100, count=4)},
        gpu_indexes=[0, 1, 2, 3],
    )

    with pytest.raises(PDInjectionError) as refused:
        render_pd_injection(model, instance, _variables())

    assert "tensor_parallel_size" in str(refused.value)


@pytest.mark.parametrize(
    "variant,connector",
    [
        ("standard", "MooncakeConnectorV1"),
        ("hybrid", "MooncakeHybridConnector"),
    ],
)
def test_ascend_pair_uses_the_same_model_layout_variant(variant, connector):
    model = _model(
        mode=PDModeEnum.VLLM_ASCEND_MOONCAKE,
        backend_parameters=["--tensor-parallel-size=1"],
        meta={"pd_connector_variant": variant},
    )
    for role in ("prefill", "decode"):
        injection = render_pd_injection(
            model,
            _instance(role, named_ports={"kv_port": PortBand(base=5600, count=1)}),
            _variables(),
        )
        assert json.loads(injection.args[1])["kv_connector"] == connector


@pytest.mark.parametrize("variant", [None, "", "unknown", [], {}])
def test_ascend_invalid_layout_metadata_uses_the_conservative_default(variant):
    model = _model(
        mode=PDModeEnum.VLLM_ASCEND_MOONCAKE,
        backend_parameters=["--tensor-parallel-size=1"],
        meta={"pd_connector_variant": variant},
    )
    for role in ("prefill", "decode"):
        injection = render_pd_injection(
            model,
            _instance(role, named_ports={"kv_port": PortBand(base=5600, count=1)}),
            _variables(),
        )
        assert _connector(injection)["kv_connector"] == "MooncakeHybridConnector"


@pytest.mark.parametrize("default", [None, "", "unknown"])
@pytest.mark.parametrize("variant", [None, "unknown"])
def test_connector_fallback_without_a_usable_default_fails_clearly(
    monkeypatch, default, variant
):
    from gpustack.server.pd.mode_catalog import get_pd_mode

    mode = get_pd_mode(PDModeEnum.VLLM_ASCEND_MOONCAKE).model_copy(
        update={"default_connector_variant": default}
    )
    monkeypatch.setattr("gpustack.worker.pd_injection.get_pd_mode", lambda name: mode)
    model = _model(
        mode=PDModeEnum.VLLM_ASCEND_MOONCAKE,
        backend_parameters=["--tensor-parallel-size=1"],
        meta={"pd_connector_variant": variant},
    )
    with pytest.raises(
        PDInjectionError,
        match="PD mode 'vllm-ascend-mooncake'.*default_connector_variant",
    ):
        render_pd_injection(
            model,
            _instance(named_ports={"kv_port": PortBand(base=5600, count=1)}),
            _variables(),
        )


def test_nvidia_mooncake_renders_bootstrap_and_pd_roles():
    model = _model(mode=PDModeEnum.VLLM_MOONCAKE)
    for role, kv_role in (("prefill", "kv_producer"), ("decode", "kv_consumer")):
        injection = render_pd_injection(
            model,
            _instance(role, named_ports={"bootstrap": PortBand(base=5600, count=1)}),
            _variables(),
        )
        assert json.loads(injection.args[1])["kv_connector"] == "MooncakeConnector"
        assert json.loads(injection.args[1])["kv_role"] == kv_role
        assert injection.env["VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT"] == "60"
        if role == "prefill":
            assert injection.env["VLLM_MOONCAKE_BOOTSTRAP_PORT"] == "5600"


def test_managed_pd_injection_identifies_each_logical_engine():
    from gpustack.schemas.models import DistributedServers
    from gpustack.server.pd.mode_catalog import get_pd_mode

    model = _model(
        backend_parameters=["--data-parallel-external-lb", "--dp=2", "--tp=2"]
    )
    model._frozen_pd_mode = get_pd_mode("vllm-nixl").model_copy(deep=True)
    model._frozen_pd_mode.role("prefill").args += [
        "--kv-events-config",
        '{"topic":"{{kv_event_topic}}","replay_endpoint":"tcp://*:{{ports.kv_events_replay}}"}',
    ]
    instance = _instance(
        gpu_indexes=[0, 1, 2, 3],
        restart_count=3,
        distributed_servers=DistributedServers(workloads=[]),
    )
    instance.named_ports["kv_events_replay"] = PortBand(base=42000, count=2)
    rank0 = render_pd_injection(model, instance, _variables(), dp_rank=0)
    rank1 = render_pd_injection(model, instance, _variables(), dp_rank=1)
    assert _connector(rank0)["engine_id"] == "gpustack-1-r3-dp0"
    assert _connector(rank1)["engine_id"] == "gpustack-1-r3-dp1"
    for launcher in (rank0, rank1):
        config = json.loads(
            launcher.args[launcher.args.index("--kv-events-config") + 1]
        )
        assert config == {
            "topic": _connector(launcher)["engine_id"],
            "replay_endpoint": "tcp://*:42000",
        }
    other_node = render_pd_injection(
        model, instance, _variables(worker_ip="192.168.50.11"), dp_rank=1
    )
    assert _connector(other_node)["engine_id"] == _connector(rank1)["engine_id"]
    assert other_node.variables["kv_event_topic"] == rank1.variables["kv_event_topic"]
    instance.id = 2
    assert (
        _connector(render_pd_injection(model, instance, _variables(), dp_rank=1))[
            "engine_id"
        ]
        == "gpustack-2-r3-dp1"
    )
    instance.id = 1
    instance.restart_count += 1
    replacement = render_pd_injection(model, instance, _variables(), dp_rank=0)
    assert _connector(replacement)["engine_id"] == "gpustack-1-r4-dp0"
    assert replacement.variables["kv_event_topic"] == "gpustack-1-r4-dp0"


@pytest.mark.parametrize('rank', [None, 1])
def test_managed_pd_render_resolves_one_topology_for_all_role_references(
    monkeypatch, rank
):
    from unittest.mock import Mock
    from gpustack.schemas.models import DistributedServers
    from gpustack.worker import pd_injection

    model = _model(
        PDModeEnum.VLLM_ASCEND_MOONCAKE,
        backend_parameters=['--data-parallel-external-lb', '--dp=2', '--tp=2'],
    )
    instance = _instance(
        gpu_indexes=[0, 1, 2, 3],
        distributed_servers=DistributedServers(workloads=[]),
        named_ports={'kv_port': PortBand(base=5600, count=4)},
    )
    resolve = Mock(wraps=pd_injection._managed_parallelism)
    monkeypatch.setattr(pd_injection, '_managed_parallelism', resolve)
    injection = render_pd_injection(model, instance, _variables(), dp_rank=rank)
    descriptor = _connector(injection)
    assert descriptor['kv_connector_extra_config'] == {
        'prefill': {'tp_size': 2, 'dp_size': 2},
        'decode': {'tp_size': 2, 'dp_size': 2},
    }
    resolve.assert_called_once()


@pytest.mark.parametrize('managed', [False, True])
def test_pd_rank_diagnostics_distinguish_protocol_from_bounds(managed):
    from gpustack.schemas.models import DistributedServers

    model = _model(backend_parameters=['--dp=2', '--tp=2'])
    instance = _instance(
        gpu_indexes=[0, 1, 2, 3],
        distributed_servers=DistributedServers(workloads=[]) if managed else None,
    )
    message = r'rank 2.*size 2' if managed else r'requires a managed vLLM'
    with pytest.raises(PDInjectionError, match=message):
        render_pd_injection(model, instance, _variables(), dp_rank=2)


@pytest.mark.parametrize("rank", [-1, 2])
def test_managed_pd_injection_refuses_invalid_engine_ranks(rank):
    from gpustack.schemas.models import DistributedServers

    model = _model(
        backend_parameters=["--data-parallel-external-lb", "--dp=2", "--tp=2"]
    )
    instance = _instance(
        gpu_indexes=[0, 1, 2, 3],
        distributed_servers=DistributedServers(workloads=[]),
    )
    with pytest.raises(PDInjectionError, match="rank"):
        render_pd_injection(model, instance, _variables(), dp_rank=rank)


def test_managed_pd_uses_each_roles_effective_parallelism():
    from gpustack.schemas.models import DistributedServers

    model = _model(
        PDModeEnum.VLLM_ASCEND_MOONCAKE,
        backend_parameters=["--tp=16"],
        roles=[
            RoleSpec(
                name="prefill",
                replicas=1,
                backend_parameters=[
                    "--data-parallel-external-lb",
                    "--dp=2",
                    "--pp=2",
                ],
            ),
            RoleSpec(
                name="decode", replicas=1, backend_parameters=["--dp=1", "--tp=1"]
            ),
            RoleSpec(name="router", replicas=1),
        ],
    )
    instance = _instance(
        gpu_indexes=list(range(8)),
        distributed_servers=DistributedServers(workloads=[]),
        named_ports={"kv_port": PortBand(base=5600, count=8)},
    )
    descriptor = _connector(
        render_pd_injection(model, instance, _variables(), dp_rank=1)
    )
    assert descriptor["kv_connector_extra_config"] == {
        "prefill": {"tp_size": 2, "dp_size": 2},
        "decode": {"tp_size": 1, "dp_size": 1},
    }
    assert descriptor["kv_port"] == 5600
    assert model.backend_parameters == ["--tp=16"]


def test_managed_ascend_decode_pp_warns_without_refusing(caplog):
    from gpustack.schemas.models import DistributedServers

    model = _model(
        PDModeEnum.VLLM_ASCEND_MOONCAKE,
        roles=[
            RoleSpec(
                name="prefill", replicas=1, backend_parameters=["--tp=2", "--dp=1"]
            ),
            RoleSpec(
                name="decode",
                replicas=1,
                backend_parameters=[
                    "--data-parallel-external-lb",
                    "--tp=1",
                    "--dp=2",
                    "--pp=2",
                ],
            ),
            RoleSpec(name="router", replicas=1),
        ],
    )
    instance = _instance(
        role="decode",
        gpu_indexes=list(range(4)),
        distributed_servers=DistributedServers(workloads=[]),
        named_ports={"kv_port": PortBand(base=5600, count=4)},
    )
    with caplog.at_level(logging.WARNING):
        injection = render_pd_injection(
            model, instance, _variables(role="decode"), dp_rank=0
        )
    assert _connector(injection)["engine_id"] == "gpustack-1-r0-dp0"
    assert "pipeline parallelism" in caplog.text


@pytest.mark.parametrize('role', ['prefill', 'decode'])
def test_hybrid_pd_uses_the_same_topology_constraints_as_its_launcher(role):
    from gpustack.schemas.models import DistributedServers

    model = _model(
        backend_parameters=['--data-parallel-hybrid-lb', '--tp=4', '--dp=2', '--dpl=2']
    )
    instance = _instance(
        role=role,
        gpu_indexes=[0, 1, 2, 3],
        distributed_servers=DistributedServers(
            workloads=[],
            subordinate_workers=[{'worker_id': 2, 'gpu_indexes': [0, 1, 2, 3]}],
        ),
    )
    with pytest.raises(PDInjectionError, match='data-parallel-size-local'):
        render_pd_injection(model, instance, _variables(role=role))


@pytest.mark.parametrize('role,cards', [('prefill', 4), ('decode', 1)])
@pytest.mark.parametrize('worker_ip', ['192.168.50.10', '192.168.50.11'])
def test_hybrid_ascend_pd_keeps_each_roles_global_parallelism_and_local_address(
    role, cards, worker_ip
):
    from gpustack.schemas.models import DistributedServers

    model = _model(
        PDModeEnum.VLLM_ASCEND_MOONCAKE,
        backend_parameters=['--tp=16'],
        roles=[
            RoleSpec(
                name='prefill',
                replicas=1,
                backend_parameters=[
                    '--data-parallel-hybrid-lb',
                    '--tp=2',
                    '--dp=4',
                    '--dpl=2',
                ],
            ),
            RoleSpec(
                name='decode',
                replicas=1,
                backend_parameters=[
                    '--data-parallel-hybrid-lb',
                    '--tp=1',
                    '--dp=2',
                    '--dpl=1',
                ],
            ),
            RoleSpec(name='router', replicas=1),
        ],
    )
    instance = _instance(
        role=role,
        gpu_indexes=list(range(cards)),
        distributed_servers=DistributedServers(
            workloads=[],
            subordinate_workers=[{'worker_id': 2, 'gpu_indexes': list(range(cards))}],
        ),
        named_ports={'kv_port': PortBand(base=5600, count=cards * 2)},
    )
    injection = render_pd_injection(
        model, instance, _variables(role=role, worker_ip=worker_ip)
    )
    descriptor = _connector(injection)
    assert descriptor['kv_connector_extra_config'] == {
        'prefill': {'tp_size': 2, 'dp_size': 4},
        'decode': {'tp_size': 1, 'dp_size': 2},
    }
    assert 'engine_id' not in descriptor
    assert descriptor['kv_port'] == 5600
    assert injection.env['HCCL_IF_IP'] == worker_ip
    assert injection.env['HCCL_SOCKET_IFNAME'] == 'eth0'
    assert model.backend_parameters == ['--tp=16']


@pytest.mark.parametrize('role', ['prefill', 'decode'])
@pytest.mark.parametrize('worker_ip', ['192.168.50.10', '192.168.50.11'])
def test_hybrid_nixl_pd_keeps_shared_engine_identity_and_global_port_band(
    role, worker_ip
):
    from gpustack.schemas.models import DistributedServers

    model = _model(
        backend_parameters=['--data-parallel-hybrid-lb', '--tp=2', '--dp=4', '--dpl=2']
    )
    instance = _instance(
        role=role,
        gpu_indexes=[0, 1, 2, 3],
        distributed_servers=DistributedServers(
            workloads=[],
            subordinate_workers=[{'worker_id': 2, 'gpu_indexes': [0, 1, 2, 3]}],
        ),
        named_ports={'kv_side_channel': PortBand(base=5600, count=4)},
    )
    injection = render_pd_injection(
        model, instance, _variables(role=role, worker_ip=worker_ip)
    )
    descriptor = _connector(injection)
    assert 'engine_id' not in descriptor
    assert injection.env['VLLM_NIXL_SIDE_CHANNEL_HOST'] == worker_ip
    assert injection.env['VLLM_NIXL_SIDE_CHANNEL_PORT'] == '5600'


@pytest.mark.parametrize(
    ('parameters', 'executor'),
    [
        ([], 'mp'),
        (
            ['--distributed-executor-backend=mp', '--tp=8', '--tensor_parallel_size=4'],
            'mp',
        ),
        (
            ['--distributed-executor-backend=ray', '--dp=1', '--data_parallel_size=2'],
            'ray',
        ),
    ],
    ids=['independent-default', 'repeated-tp', 'repeated-dp'],
)
def test_nixl_band_covers_the_dp_world_in_worker_argv(
    monkeypatch, parameters, executor
):
    from gpustack.scheduler.port_budget import member_port_demand
    from gpustack.schemas.inference_backend import InferenceBackend
    from gpustack.schemas.models import BackendEnum, DistributedServers
    from gpustack.utils.command import find_last_int_parameter, find_last_parameter
    from gpustack.utils.model_ports import model_port_requests
    from gpustack.utils.vllm_topology import normalize_vllm_parameters
    from gpustack.worker.backends.vllm import VLLMServer
    from gpustack.worker.serve_manager import ServeManager

    model = _model(
        backend='vendor-vllm',
        backend_version='0.17.0-custom',
        backend_parameters=parameters,
    )
    instance = _instance(
        named_ports={},
        gpu_indexes=list(range(4)),
        worker_ip='192.168.50.10',
        distributed_servers=DistributedServers(
            subordinate_workers=[dict(worker_id=2, gpu_indexes=list(range(4)))],
        ),
    )
    backend = _backend(model, instance, server_class=VLLMServer)
    backend._backend_family = BackendEnum.VLLM
    backend._derive_max_model_len = lambda: None
    backend._get_speculative_arguments = lambda: []
    backend._engine_inference_backend = lambda _: None
    backend._resolve_image = lambda **_: ('vendor/vllm:0.17.0', model.backend_version)
    monkeypatch.setattr('gpustack.utils.network.is_port_available', lambda *_: True)
    manager = ServeManager.__new__(ServeManager)
    manager._get_engine_backend = Mock(
        return_value=InferenceBackend(backend_name='vendor-vllm', backend_family='vLLM')
    )
    taken = set()
    manager._select_ports(
        instance, backend._model, BackendEnum.VLLM, taken, '40000-40031'
    )

    argv, _ = backend._build_command_args(
        instance.port, True, deployment_metadata=instance.get_deployment_metadata(1)
    )
    argv = normalize_vllm_parameters(argv, tokenized=True)
    assert (
        find_last_parameter(argv, ['distributed-executor-backend'], tokenized=True)
        == executor
    )
    dp = find_last_int_parameter(argv, ['data-parallel-size', 'dp'], tokenized=True)
    assert dp == 2

    band = instance.named_ports['kv_side_channel']
    injection = render_pd_injection(
        model, instance, _variables(), backend_family=BackendEnum.VLLM
    )
    assert injection.env['VLLM_NIXL_SIDE_CHANNEL_PORT'] == str(band.base)
    requests = model_port_requests(
        backend._model, instance.role, [4, 4], backend_family=BackendEnum.VLLM
    )
    assert ('kv_side_channel', dp, None) in requests
    assert member_port_demand(
        backend._model, instance.role, 4, [4, 4], backend_family=BackendEnum.VLLM
    ) == len(taken)
    assert band.count == dp
    assert set(range(band.base, band.base + dp)) <= taken


@pytest.mark.parametrize('counts', [[4], [2, 2]])
@pytest.mark.parametrize('explicit', [False, True])
def test_external_cuda_mooncake_bootstrap_budget_matches_global_rank_injection(
    counts, explicit
):
    from gpustack.schemas.models import DistributedServers
    from gpustack.worker.pd_injection import band_specs_for, member_band_width

    parameters = ['--data-parallel-external-lb', '--tp=1']
    if explicit:
        parameters.append('--dp=4')
    model = _model(mode='vllm-mooncake', backend='vLLM', backend_parameters=parameters)
    instance = _instance(
        gpu_indexes=list(range(counts[0])),
        named_ports={'bootstrap': PortBand(base=5600, count=4)},
        distributed_servers=DistributedServers(
            workloads=[],
            subordinate_workers=[
                dict(worker_id=i + 2, gpu_indexes=list(range(n)))
                for i, n in enumerate(counts[1:])
            ],
        ),
    )
    spec = band_specs_for(model, 'prefill')[0]
    assert member_band_width(spec, model, counts) == 4
    for rank in range(4):
        injection = render_pd_injection(model, instance, _variables(), dp_rank=rank)
        assert injection.env['VLLM_MOONCAKE_BOOTSTRAP_PORT'] == str(5600 + rank)
        assert _connector(injection)['engine_id'].endswith(f'-dp{rank}')


def test_external_mooncake_refuses_an_undersized_bootstrap_band():
    from gpustack.schemas.models import DistributedServers

    model = _model(
        mode='vllm-mooncake',
        backend='vLLM',
        backend_parameters=['--data-parallel-external-lb', '--dp=2', '--tp=1'],
    )
    instance = _instance(
        gpu_indexes=[0, 1],
        named_ports={'bootstrap': PortBand(base=5600)},
        distributed_servers=DistributedServers(workloads=[]),
    )
    with pytest.raises(PDInjectionError, match='bootstrap'):
        render_pd_injection(model, instance, _variables(), dp_rank=1)


def test_cuda_mooncake_external_rejects_remote_fragments_of_one_rank():
    from gpustack.schemas.models import DistributedServers

    model = _model(
        mode='vllm-mooncake',
        backend='vLLM',
        backend_parameters=['--data-parallel-external-lb', '--dp=1', '--tp=2'],
    )
    instance = _instance(
        gpu_indexes=[0],
        named_ports={'bootstrap': PortBand(base=5600)},
        distributed_servers=DistributedServers(
            workloads=[], subordinate_workers=[dict(worker_id=2, gpu_indexes=[0])]
        ),
    )
    with pytest.raises(PDInjectionError, match='each DP rank to fit on one Worker'):
        render_pd_injection(model, instance, _variables(), dp_rank=0)


def test_frozen_mode_controls_ports_and_connector_after_role_projection(monkeypatch):
    from gpustack.server.pd.mode_catalog import get_pd_mode
    from gpustack.utils.model_ports import connector_port_requests

    model = _model()
    mode = get_pd_mode("vllm-nixl").model_copy(deep=True)
    prefill = mode.role("prefill")
    prefill.env["FROZEN_PD_TEMPLATE"] = "{{ports.kv_side_channel}}"
    model._frozen_pd_mode = mode

    def live_mode_is_unavailable(_):
        pytest.fail("A bound deployment must use its frozen recipe")

    monkeypatch.setattr(
        "gpustack.worker.pd_injection.get_pd_mode", live_mode_is_unavailable
    )
    projected = role_effective_model(model, "prefill")
    assert connector_port_requests(projected, "prefill", [0]) == [
        ("kv_side_channel", 1)
    ]
    injection = render_pd_injection(model, _instance(), _variables())
    assert injection.env["FROZEN_PD_TEMPLATE"] == "5600"


@pytest.mark.parametrize("role", ["prefill", "decode"])
@pytest.mark.parametrize("saved_connector", [None, "MooncakeConnectorV1"])
def test_ascend_edit_with_connector_placeholder_uses_the_saved_layout(
    role, saved_connector
):
    from gpustack.server.pd.mode_catalog import get_pd_mode
    from gpustack.worker.backends.vllm import VLLMServer

    mode = get_pd_mode(PDModeEnum.VLLM_ASCEND_MOONCAKE).model_copy(deep=True)
    edited = dict(mode.role(role).connector)
    edited["kv_connector_extra_config"] = {
        **edited["kv_connector_extra_config"],
        "custom_timeout": 45,
    }
    if saved_connector:
        for member in ("prefill", "decode"):
            mode.role(member).connector["kv_connector"] = saved_connector
    model = _model(
        mode=PDModeEnum.VLLM_ASCEND_MOONCAKE,
        backend="vLLM",
        backend_parameters=["--tp=1", KV_TRANSFER_CONFIG_FLAG, json.dumps(edited)],
        meta={"pd_connector_variant": "hybrid"},
    )
    model._frozen_pd_mode = type(mode).model_validate_json(mode.model_dump_json())
    instance = _instance(
        role, named_ports={"kv_port": PortBand(base=5600, count=1)}, gpu_indexes=[0]
    )

    argv = _backend(model, instance, server_class=VLLMServer)._flatten_backend_param()
    assert argv.count(KV_TRANSFER_CONFIG_FLAG) == 1
    connector = json.loads(argv[argv.index(KV_TRANSFER_CONFIG_FLAG) + 1])
    assert connector["kv_connector"] == (saved_connector or "MooncakeHybridConnector")
    assert connector["kv_port"] == 5600
    assert connector["kv_connector_extra_config"]["custom_timeout"] == 45


@pytest.fixture
def epd_execution_model():
    from pathlib import Path

    import yaml

    from gpustack.schemas.pd_modes import PDRecipe

    recipe = PDRecipe.model_validate(
        yaml.safe_load(
            (
                Path(__file__).parents[1] / "fixtures/vllm_nixl_epd_recipe.yaml"
            ).read_text()
        )
    )
    model = _model(
        roles=[RoleSpec(name=role) for role in ("encoder", "prefill", "decode")]
    )
    model.disaggregation.topology = "epd"
    model._frozen_pd_mode = recipe.mode_spec
    return model


@pytest.mark.parametrize(
    "role,topology,version,connector,hybrid,override,suppress,expected",
    [
        ("prefill", "epd", "0.33.0", "NixlConnector", True, None, False, "DS"),
        ("decode", "epd", "0.32.0", "NixlConnector", True, None, False, "DS"),
        ("encoder", "epd", "0.33.0", "NixlConnector", True, None, False, None),
        ("prefill", "pd", "0.33.0", "NixlConnector", True, None, False, None),
        ("prefill", "epd", "0.31.0", "NixlConnector", True, None, False, None),
        ("prefill", "epd", "0.33.0", "CustomConnector", True, None, False, None),
        ("prefill", "epd", "0.33.0", "NixlConnector", False, None, False, None),
        ("prefill", "epd", "0.33.0", "NixlConnector", True, "SD", False, "SD"),
        ("prefill", "epd", "0.33.0", "NixlConnector", True, None, True, None),
    ],
)
def test_epd_prefills_hybrid_nixl_state_layout(
    epd_execution_model,
    role,
    topology,
    version,
    connector,
    hybrid,
    override,
    suppress,
    expected,
):
    from gpustack.schemas.models import RoleDefaultSuppressions, find_role
    from gpustack.worker.backends.vllm import VLLMServer

    key = "VLLM_SSM_CONV_STATE_LAYOUT"
    epd_execution_model.backend_version = version
    epd_execution_model.disaggregation.topology = topology
    if suppress:
        find_role(epd_execution_model, role).default_suppressions = (
            RoleDefaultSuppressions(env=[key])
        )
    worker = _backend(epd_execution_model, _instance(role), server_class=VLLMServer)
    model_config = (
        {"text_config": {"layer_types": ["full_attention", "linear_attention"]}}
        if hybrid
        else {"layer_types": ["full_attention"]}
    )
    worker._get_pretrained_config = Mock(return_value=model_config)
    env = {} if override is None else {key: override}

    worker._set_epd_nixl_conv_state_layout(
        env, [KV_TRANSFER_CONFIG_FLAG, json.dumps({"kv_connector": connector})]
    )

    assert env.get(key) == expected


@pytest.mark.parametrize("version", ["nightly", "1.0.0"])
def test_epd_nixl_layout_ignores_vendor_version_keys(epd_execution_model, version):
    from gpustack.schemas.models import find_role
    from gpustack.worker.backends.vllm import VLLMServer

    epd_execution_model.backend_version = "0.33.0"
    role = find_role(epd_execution_model, "prefill")
    role.backend = "vendor-custom"
    role.backend_version = version
    worker = _backend(
        epd_execution_model, _instance("prefill"), server_class=VLLMServer
    )
    worker._get_pretrained_config = Mock(
        return_value={"layer_types": ["full_attention", "linear_attention"]}
    )
    env = {}
    worker._set_epd_nixl_conv_state_layout(
        env, [KV_TRANSFER_CONFIG_FLAG, '{"kv_connector":"NixlConnector"}']
    )

    assert "VLLM_SSM_CONV_STATE_LAYOUT" not in env


def test_mooncake_epd_preserves_the_per_rank_bootstrap_band():
    from gpustack.server.pd.mode_catalog import load_pd_mode_catalog
    from gpustack.worker.pd_injection import band_specs_for

    model = _model(
        mode="vllm-mooncake",
        roles=[RoleSpec(name=name) for name in ("encoder", "prefill", "decode")],
        backend="vLLM",
        backend_parameters=["--data-parallel-external-lb", "--dp=2"],
    )
    model.disaggregation.topology = "epd"
    recipes = load_pd_mode_catalog().recipes["vllm-mooncake"]
    model._frozen_pd_mode = next(
        recipe for recipe in recipes if recipe.topology == "epd"
    ).mode_spec

    specs = {port.name: port.count for port in band_specs_for(model, "prefill")}
    assert specs == {
        "bootstrap": "{{data_parallel_size}}",
        "ec_control": "{{accelerator_count}}",
    }


def test_epd_worker_fails_closed_when_execution_has_only_pd_recipe():
    model = _model()
    model.disaggregation.topology = "epd"
    with pytest.raises(PDInjectionError, match="E/P/D recipe"):
        render_pd_injection(model, _instance("prefill"), _variables(role="prefill"))


@pytest.mark.parametrize("name", ["encoder", "prefill", "decode"])
def test_epd_worker_ec_and_kv_args_follow_the_role(epd_execution_model, name):
    ports = {"kv_side_channel": PortBand(base=5600)}
    if name == "prefill":
        ports["ec_control"] = PortBand(base=9311)
    instance = _instance(name, named_ports=ports, gpu_indexes=[0])
    variables = _variables(role=name, worker_ip="2001:db8::25")
    args = render_pd_injection(epd_execution_model, instance, variables).args
    ec = "--ec-transfer-config"
    if name == "decode":
        assert ec not in args
    else:
        assert args.count(ec) == 1
        value = json.loads(args[args.index(ec) + 1])
        assert value["ec_connector"] == "ECMooncakeConnector"
        assert value["ec_role"] == (
            "ec_producer" if name == "encoder" else "ec_consumer"
        )
        if name == "prefill":
            assert value["ec_ip"] == "2001:db8::25"
            assert value["ec_port"] == 9311
    assert ("--enable-mm-embeds" in args) == (name != "encoder")
    assert (KV_TRANSFER_CONFIG_FLAG in args) == (name != "encoder")


def test_epd_engine_edit_and_suppression_reach_the_launch_arguments(
    epd_execution_model,
):
    from gpustack.schemas.models import RoleDefaultSuppressions

    prefill = next(role for role in epd_execution_model.roles if role.name == "prefill")
    prefill.backend_parameters = [
        '--ec-transfer-config {"ec_connector":"CustomConnector","ec_port":{{ports.ec_control}}}'
    ]
    prefill.default_suppressions = RoleDefaultSuppressions(
        backend_parameters=["--enable-mm-embeds"], env=["VLLM_NIXL_SIDE_CHANNEL_HOST"]
    )
    instance = _instance(
        "prefill",
        named_ports={
            "kv_side_channel": PortBand(base=5600),
            "ec_control": PortBand(base=9311),
        },
    )
    backend = _backend(epd_execution_model, instance)
    args = backend._flatten_backend_param()

    assert args.count("--ec-transfer-config") == 1
    assert json.loads(args[args.index("--ec-transfer-config") + 1]) == {
        "ec_connector": "CustomConnector",
        "ec_port": 9311,
    }
    assert "--enable-mm-embeds" not in args
    assert "VLLM_NIXL_SIDE_CHANNEL_HOST" not in backend._get_configured_env()
    assert KV_TRANSFER_CONFIG_FLAG in args


def test_epd_prefill_requires_the_allocated_ec_control_port(epd_execution_model):
    prefill = _instance("prefill", named_ports={"kv_side_channel": PortBand(base=5600)})
    with pytest.raises(PDInjectionError, match="ec_control"):
        render_pd_injection(epd_execution_model, prefill, _variables(role="prefill"))


@pytest.mark.parametrize(
    "role,parameters,expected",
    [
        (
            "encoder",
            ["--tp=2", "--pipeline-parallel-size", "2"],
            ["--tensor-parallel-size=2", "--pipeline-parallel-size", "2"],
        ),
        (
            "prefill",
            ["--tp=2", "--dp", "2"],
            ["--tensor-parallel-size=2", "--data-parallel-size", "2"],
        ),
        ("prefill", ["--data_parallel_size=2"], ["--data_parallel_size=2"]),
        (
            "decode",
            ["--tp=2", "--dp", "2"],
            ["--tensor-parallel-size=2", "--data-parallel-size", "2"],
        ),
    ],
)
def test_epd_engine_command_keeps_user_parallelism(
    epd_execution_model, role, parameters, expected
):
    from gpustack.worker.backends.vllm import VLLMServer

    next(
        spec for spec in epd_execution_model.roles if spec.name == role
    ).backend_parameters = parameters
    instance = _instance(
        role,
        named_ports={
            "kv_side_channel": PortBand(base=5600, count=2),
            "ec_control": PortBand(base=9311, count=4),
        },
        gpu_indexes=[0, 1, 2, 3],
    )
    backend = _backend(epd_execution_model, instance, server_class=VLLMServer)
    backend._derive_max_model_len = lambda: None
    args, injected = backend._build_command_args(port=40000, is_distributed=False)
    start = args.index(expected[0])
    assert args[start : start + len(expected)] == expected
    assert not any(
        arg.startswith(
            (
                "--tp",
                "--dp",
                "--tensor-parallel-size",
                "--data-parallel-size",
                "--pipeline-parallel-size",
            )
        )
        for arg in injected
    )


@pytest.mark.parametrize(
    "response_role,command_flags,parameters,expected_tp",
    [
        ("user's assistant", "", [], 2),
        ("assistant --tp=1", "", [], 2),
        ("assistant", " --tp=1", [], 1),
        ("assistant", "", ["--tp 1"], 1),
    ],
)
def test_epd_parallelism_respects_rendered_command_tokens(
    epd_execution_model, response_role, command_flags, parameters, expected_tp
):
    from gpustack.utils.command import find_int_parameter
    from gpustack.worker.backends.vllm import VLLMServer

    encoder = next(role for role in epd_execution_model.roles if role.name == "encoder")
    encoder.run_command = (
        "{{model_path}} " + f'--response-role="{response_role}"{command_flags}'
    )
    encoder.backend_parameters = parameters
    instance = _instance("encoder", gpu_indexes=[0, 1])
    backend = _backend(epd_execution_model, instance, server_class=VLLMServer)
    backend._derive_max_model_len = lambda: None
    backend._engine_inference_backend = lambda _: None

    args, _ = backend._build_command_args(
        port=40000, is_distributed=False, entrypoint=["vllm", "serve"]
    )

    assert f"--response-role={response_role}" in args
    tp_flags = {"--tp", "--tensor-parallel-size"}
    assert sum(arg.partition("=")[0] in tp_flags for arg in args) == 1
    tp = find_int_parameter(args, ["tp", "tensor-parallel-size"], tokenized=True)
    assert tp == expected_tp


@pytest.mark.parametrize(
    "role,expected",
    [
        ("prefill", [("kv_side_channel", 2), ("ec_control", 4)]),
        ("decode", [("kv_side_channel", 2)]),
    ],
)
def test_epd_reserves_all_connector_listeners(epd_execution_model, role, expected):
    from gpustack.utils.model_ports import connector_port_requests

    spec = next(spec for spec in epd_execution_model.roles if spec.name == role)
    spec.backend_parameters = ["--tp=2", "--data_parallel_size=2"]
    projected = role_effective_model(epd_execution_model, role)
    assert connector_port_requests(projected, role, [4]) == expected

"""
Unit tests for vLLM multi-node topology inference.

Covers:
- world_size formula regression (Issue #5089).
- ``cal_multinode_topology`` resolver across the three deployment shapes
  (``dp_only`` / ``mp_only`` / ``nested``).
- Heterogeneous worker groups (vLLM allows per-node DP-Local).
- Failure paths: TP/PP that cannot fit, mismatched user-supplied DP, etc.
- ``VLLM_PORT`` / ``VLLM_DP_MASTER_PORT`` injection per shape (Issues #5657,
  #6019).
"""

from gpustack.schemas.models import BackendEnum

from unittest.mock import MagicMock
import shlex

import pytest

from gpustack.policies.candidate_selectors.vllm_resource_fit_selector import (
    VLLMResourceFitSelector,
)
from gpustack.utils.vllm_topology import (
    MultinodeUserParallelism,
    ValidatedTopology,
    validate_multinode_topology,
    vllm_lb_mode,
)
from gpustack.worker.backends.base import cal_distributed_parallelism_arguments
from gpustack.worker.backends.vllm import (
    MultinodeTopology,
    VLLMServer,
    _VLLMArgsContext,
    cal_multinode_topology,
)


def _model(params):
    m = MagicMock()
    m.backend_parameters = params
    m.run_command = None
    return m


def _instance(g_main, *subordinate_gs):
    mi = MagicMock()
    mi.gpu_indexes = list(range(g_main))
    sub = []
    for g in subordinate_gs:
        s = MagicMock()
        s.gpu_indexes = list(range(g))
        sub.append(s)
    mi.distributed_servers.subordinate_workers = sub
    return mi


@pytest.mark.parametrize("subordinate_count, expected", [(4, (4, 2)), (2, (1, 6))])
def test_distributed_parallelism_warns_on_uneven_gpu_counts(
    caplog, subordinate_count, expected
):
    assert (
        cal_distributed_parallelism_arguments(_instance(4, subordinate_count))
        == expected
    )
    assert ("Falling back to pipeline parallelism" in caplog.text) == (
        subordinate_count != 4
    )


def _argument_value(arguments, key):
    """Value following ``key`` in a CLI argument list, or None if absent."""
    return arguments[arguments.index(key) + 1] if key in arguments else None


def _meta(role, follower_index=None):
    """role: 'leader' or 'follower'. follower_index is 0-based."""
    m = MagicMock()
    m.distributed_leader = role == "leader"
    m.distributed_follower = role == "follower"
    m.distributed_follower_index = follower_index
    return m


# ---------------------------------------------------------------------------
# Issue #5089 regression
# ---------------------------------------------------------------------------


def test_world_size_5089_multi_line():
    """Regression: TP=8 DP=2 DP-Local=1 split across tokens yields world_size=16."""
    params = [
        "--tensor-parallel-size",
        "8",
        "--data-parallel-size",
        "2",
        "--data-parallel-size-local",
        "1",
    ]
    world_size, strategies = (
        VLLMResourceFitSelector.get_world_size_from_backend_parameters(_model(params))
    )
    assert world_size == 16
    assert strategies == ["tp", "dp", "dpl"]


def test_world_size_dpl_does_not_multiply():
    """world_size = TP * PP * DP; DP-Local appears only in strategies."""
    params = ["--tp", "4", "--dp", "2", "--dpl", "2"]
    world_size, _ = VLLMResourceFitSelector.get_world_size_from_backend_parameters(
        _model(params)
    )
    assert world_size == 8


def test_world_size_only_tp():
    world_size, strategies = (
        VLLMResourceFitSelector.get_world_size_from_backend_parameters(
            _model(["--tensor-parallel-size", "4"])
        )
    )
    assert world_size == 4
    assert strategies == ["tp"]


def test_world_size_tp_pp_dp():
    world_size, strategies = (
        VLLMResourceFitSelector.get_world_size_from_backend_parameters(
            _model(["--tp", "4", "--pp", "2", "--dp", "3"])
        )
    )
    assert world_size == 24
    assert strategies == ["tp", "pp", "dp"]


def test_world_size_no_parallelism():
    world_size, strategies = (
        VLLMResourceFitSelector.get_world_size_from_backend_parameters(
            _model(["--max-model-len", "8192"])
        )
    )
    assert world_size is None
    assert strategies is None


def test_world_size_5612_prefill_cp_multiplies_decode_cp_does_not():
    """Regression #5612: MiniMax on 16 GPUs with TP=8 DP=1 DCP=1 PCP=2.
    Prefill CP spins up extra ranks (world_size *= pcp); decode CP reuses the
    TP group and must NOT size, so world_size = 8 * 2 * 1 = 16 matches the 16
    selected GPUs instead of the old 8."""
    params = [
        "--tensor-parallel-size",
        "8",
        "--data-parallel-size",
        "1",
        "--decode-context-parallel-size",
        "1",
        "--prefill-context-parallel-size",
        "2",
    ]
    world_size, strategies = (
        VLLMResourceFitSelector.get_world_size_from_backend_parameters(_model(params))
    )
    assert world_size == 16
    assert strategies == ["tp", "pcp", "dp"]


def test_world_size_prefill_cp_short_alias():
    """-pcp is the vLLM short alias for --prefill-context-parallel-size."""
    world_size, strategies = (
        VLLMResourceFitSelector.get_world_size_from_backend_parameters(
            _model(["-tp", "4", "-pcp", "2"])
        )
    )
    assert world_size == 8
    assert strategies == ["tp", "pcp"]


def test_world_size_decode_cp_alone_does_not_size():
    """Decode CP alone reuses TP GPUs and never triggers world sizing."""
    world_size, strategies = (
        VLLMResourceFitSelector.get_world_size_from_backend_parameters(
            _model(["-dcp", "2"])
        )
    )
    assert world_size is None
    assert strategies is None


def test_world_size_hybrid_lb_sizes_by_global_dp():
    """Hybrid-LB reserves the complete global DP group."""
    params = [
        "--data-parallel-hybrid-lb",
        "--data-parallel-size",
        "16",
        "--data-parallel-size-local",
        "8",
    ]
    world_size, strategies = (
        VLLMResourceFitSelector.get_world_size_from_backend_parameters(_model(params))
    )
    assert world_size == 16
    assert strategies == ["dp", "dpl"]


def test_world_size_hybrid_lb_with_tp():
    """Hybrid-LB world size includes global DP and TP."""
    params = ["--data-parallel-hybrid-lb", "--tp", "2", "--dp", "16", "--dpl", "4"]
    world_size, _ = VLLMResourceFitSelector.get_world_size_from_backend_parameters(
        _model(params)
    )
    assert world_size == 32


def test_world_size_hybrid_lb_without_dpl():
    """Hybrid-LB can size the global group before deriving local DP."""
    params = ["--data-parallel-hybrid-lb", "--data-parallel-size", "16"]
    world_size, strategies = (
        VLLMResourceFitSelector.get_world_size_from_backend_parameters(_model(params))
    )
    assert world_size == 16
    assert strategies == ["dp"]


# ---------------------------------------------------------------------------
# dp_only argument injection (--headless / --data-parallel-start-rank), both
# gated by --data-parallel-hybrid-lb
# ---------------------------------------------------------------------------


def _dp_only_mp_arguments(backend_parameters, is_follower=True):
    """Drive _build_mp_multinode_arguments for one node of a dp_only cluster."""
    server = object.__new__(VLLMServer)
    server._model = MagicMock(backend_parameters=backend_parameters)
    server._model_instance = MagicMock(worker_ip="10.0.0.1", ports=[8000, 8001, 8002])
    topology = MultinodeTopology(
        shape="dp_only",
        tp=1,
        pp=1,
        dp=16,
        dpl=8,
        nnodes=2,
        node_rank=1 if is_follower else 0,
        start_rank=8 if is_follower else 0,
        is_follower=is_follower,
    )
    ctx = _VLLMArgsContext(
        port=8000,
        is_distributed=True,
        executor_backend="mp",
        topology=topology,
        is_omni=False,
        entrypoint=None,
        deployment_metadata=None,
    )
    return server._build_mp_multinode_arguments(ctx)


def _vllm_server(executor, worker_id, backend=BackendEnum.VLLM):
    from gpustack.schemas.inference_backend import InferenceBackend
    from gpustack.schemas.models import (
        BackendEnum,
        DistributedServerCoordinateModeEnum,
        DistributedServers,
        ModelInstanceSubordinateWorker,
    )
    from tests.utils.model import new_model, new_model_instance

    parameters = [f'--distributed_executor_backend={executor}'] if executor else []
    if executor == 'ray':
        parameters.append('--data_parallel_size=2')
    server = object.__new__(VLLMServer)
    server._model = new_model(
        1,
        'vendor',
        huggingface_repo_id='org/vendor',
        backend=backend,
        backend_version='nightly',
        backend_parameters=parameters,
    )
    server.inference_backend = InferenceBackend.model_validate(
        {
            'backend_name': backend,
            'backend_family': None if backend == BackendEnum.VLLM else BackendEnum.VLLM,
            'version_configs': {
                'nightly': {
                    'entrypoint': (
                        'vllm' if backend == BackendEnum.VLLM else 'vendor-vllm'
                    ),
                    'image_name': 'vendor/vllm:nightly',
                    'run_command': 'serve {{model_path}}',
                },
            },
        }
    )
    server._backend_family = BackendEnum.VLLM
    mi = new_model_instance(1, 'vendor', 1, worker_id=1, gpu_indexes=[0])
    mi.backend = backend
    mi.worker_ip = '10.0.0.1'
    mi.port = 40000
    mi.ports = list(range(40000, 40005)) if executor != 'ray' else [40000, 40001, 40004]
    mi.distributed_servers = DistributedServers(
        mode=DistributedServerCoordinateModeEnum.INITIALIZE_LATER,
        subordinate_workers=[
            ModelInstanceSubordinateWorker(worker_id=2, gpu_indexes=[0])
        ],
    )
    server._model_instance = mi
    server._worker = MagicMock(ip=f'10.0.0.{worker_id}', ifname='eth0')
    server._model_path = '/weights'
    server._get_selected_gpu_devices = MagicMock(return_value=[])
    server._derive_max_model_len = MagicMock(return_value=None)
    server._get_speculative_arguments = MagicMock(return_value=[])
    server._build_ascend_310p_arguments = MagicMock(return_value=[])
    return server


@pytest.mark.parametrize('executor', [None, 'mp', 'ray'])
@pytest.mark.parametrize('worker_id', [1, 2])
def test_independent_vllm_family_builds_recoverable_argv(executor, worker_id):
    from gpustack.utils.command import find_last_parameter

    server = _vllm_server(executor, worker_id, backend='vendor-vllm')
    mi = server._model_instance
    metadata = mi.get_deployment_metadata(worker_id)
    entrypoint = server.inference_backend.get_container_entrypoint('nightly')
    arguments, _ = server._build_command_args(
        mi.port,
        is_distributed=True,
        deployment_metadata=metadata,
        entrypoint=entrypoint,
    )
    from gpustack.utils.vllm_topology import normalize_vllm_parameters

    argv, _ = server._override_entrypoint(entrypoint, arguments, None)
    argv = normalize_vllm_parameters(argv, tokenized=True)
    assert argv[:3] == ['vendor-vllm', 'serve', '/weights']
    assert find_last_parameter(
        argv, ['distributed-executor-backend'], tokenized=True
    ) == (executor or 'mp')
    assert (
        sum(arg.split('=')[0] == '--distributed-executor-backend' for arg in argv) == 1
    )
    assert ('--headless' in argv) is (worker_id == 2 and executor != 'ray')
    assert _argument_value(argv, '--data-parallel-rpc-port') == '40001'
    if executor != 'ray':
        assert _argument_value(argv, '--data-parallel-start-rank') == (
            '1' if worker_id == 2 else None
        )
    env = {}
    server._set_distributed_env(env, metadata)
    assert env['VLLM_PORT'] == ('40004' if executor == 'ray' else '40003')
    assert env.get('VLLM_DP_MASTER_PORT') == (None if executor == 'ray' else '40004')


@pytest.mark.parametrize("worker_id", [1, 2])
@pytest.mark.parametrize("entrypoint_only", [False, True])
def test_command_tp_drives_mp_rendezvous_and_env(
    worker_id, monkeypatch, entrypoint_only
):
    from gpustack.worker.backends.base import InferenceServer

    server = _vllm_server("mp", worker_id)
    if entrypoint_only:
        version = server.inference_backend.version_configs.root["nightly"]
        version.entrypoint = "vllm serve --tensor-parallel-size=2"
        version.run_command = None
    else:
        server._model.run_command = (
            "{{model_path}} --tensor-parallel-size={{TP}} --pp 1"
        )
        server._model.env = {"TP": "2"}
    server._worker.id = worker_id
    server._get_configured_image = MagicMock(return_value="test/vllm")
    server._get_serving_port = MagicMock(return_value=40000)
    server._get_serving_command_script = MagicMock(return_value=None)
    server._update_model_instance = MagicMock()
    server._create_workload = MagicMock()
    server._set_cache_env = MagicMock()
    monkeypatch.setattr(InferenceServer, "_get_configured_env", lambda self: {})

    master_port = str(server._model_instance.ports[2])
    server._start()
    launch = server._create_workload.call_args.kwargs
    argv = launch["command"] + launch["command_args"]
    assert "--tensor-parallel-size=2" in argv
    assert "--tensor-parallel-size" not in argv
    assert "--data-parallel-size" not in argv
    assert "--data-parallel-rpc-port" not in argv
    assert _argument_value(argv, "--nnodes") == "2"
    assert _argument_value(argv, "--node-rank") == str(worker_id - 1)
    assert _argument_value(argv, "--master-port") == master_port
    assert ("--headless" in argv) is (worker_id == 2)
    assert "VLLM_DP_MASTER_PORT" not in launch["env"]
    assert "VLLM_PORT" not in launch["env"]


@pytest.mark.parametrize(
    "command,parameters,expected",
    [
        ("--tensor-parallel-size=2 --pipeline-parallel-size=2", [], (2, 2)),
        ("--pp 4", [], (None, 4)),
        ("--tensor_parallel_size 2", ["--pp=2"], (2, 2)),
        ("--tp 2", ["--tensor-parallel-size=4"], (4, None)),
        ("-pcp=4", [], (None, None)),
        ("-pcp=4", ["--prefill-context-parallel-size=1"], (4, None)),
        ("--served-model-name='model --tp 2'", [], (4, None)),
    ],
)
def test_single_node_auto_tp_respects_command(command, parameters, expected):
    from gpustack.utils.vllm_topology import parse_user_parallelism

    server = _vllm_server(None, 1)
    server._model_instance.distributed_servers = None
    server._model_instance.gpu_indexes = list(range(4))
    server._model.run_command = "{{model_path}} " + command
    server._model.backend_parameters = parameters
    argv, _ = server._build_command_args(40000, False)
    parallelism = parse_user_parallelism(argv, last_wins=True, tokenized=True)
    assert (parallelism.tp, parallelism.pp) == expected


@pytest.mark.parametrize("mode", ["external", "hybrid", "multi-port-external"])
def test_managed_vllm_keeps_parallel_aliases_for_workload_builder(mode):
    from gpustack.schemas.models import DistributedServers

    server = _vllm_server(None, 1)
    server._model_instance.distributed_servers = DistributedServers(workloads=[])
    server._model_instance.gpu_indexes = [0, 1, 2, 3]
    server._model.run_command = "serve {{model_path}} --tp=1"
    user = [f"--data-parallel-{mode}-lb", "--dp=2", "--tp", "2"]
    server._model.backend_parameters = user

    argv, injected = server._build_command_args(40000, False, entrypoint=["vllm"])

    expected = ["serve", "/weights", "--tp=1", *user]
    assert argv[: len(expected)] == expected
    assert injected == ["--tp=1", *argv[len(expected) :]]


@pytest.mark.parametrize(
    "short,long",
    [
        ("--tp", "--tensor-parallel-size"),
        ("--pp", "--pipeline-parallel-size"),
        ("--dp", "--data-parallel-size"),
        ("--dpl", "--data-parallel-size-local"),
        ("--pcp", "--prefill-context-parallel-size"),
    ],
)
@pytest.mark.parametrize("inline", [False, True])
@pytest.mark.parametrize("options", [[], ["--omni"]])
def test_legacy_vllm_parallel_options_keep_command_and_user_order(
    short, long, inline, options
):
    server = _vllm_server(None, 1)
    server._model_instance.gpu_indexes = [0, 1]
    command = f"{short}=1" if inline else f"{short} 1"
    override = f"{short} 2" if inline else f"{short}=2"
    prefix = {"--pcp": ["-tp=1"], "--dpl": ["-dp=2"]}.get(short, [])
    server._model.run_command = " ".join(["serve", "{{model_path}}", *prefix, command])
    server._model.backend_parameters = [*options, override]

    argv, injected = server._build_command_args(40000, False, entrypoint=["vllm"])

    default = [f"{long}=1"] if inline else [long, "1"]
    user = [long, "2"] if inline else [f"{long}=2"]
    expected = ["serve", "/weights", *prefix, *default, *options, *user]
    assert argv[: len(expected)] == expected
    assert injected == [*prefix, *default, *argv[len(expected) :]]
    assert server._model.backend_parameters == [*options, override]


@pytest.mark.parametrize("executable", ["/usr/bin/vllm", "gpustack-vllm-kv-events"])
def test_legacy_vllm_only_expands_exact_double_dash_parallel_options(executable):
    server = _vllm_server(None, 1)
    server._model.run_command = (
        "serve {{model_path}} -tp=1 --pp=1 --chat-template='text --dp=3'"
    )
    server._model.backend_parameters = [
        "--dp-extra=1",
        "--tensor_parallel_size=2",
        "--",
        "--tp=3",
    ]

    argv, _ = server._build_command_args(40000, False, entrypoint=[executable])
    assert argv[2:9] == [
        "-tp=1",
        "--pipeline-parallel-size=1",
        "--chat-template=text --dp=3",
        "--dp-extra=1",
        "--tensor_parallel_size=2",
        "--",
        "--tp=3",
    ]


@pytest.mark.parametrize(
    "layout,defaults",
    [
        (["--tensor-parallel-size=1", "--pipeline-parallel-size", "2"], []),
        (["--tp", "1"], []),
        (["--pp=2"], []),
        (["--dp=2"], []),
        (["--pcp=2"], []),
        ([], ["--tensor-parallel-size", "2"]),
    ],
)
def test_omni_custom_executable_respects_command_parallelism(layout, defaults):
    from gpustack.schemas.models import CategoryEnum

    server = _vllm_server(None, 1, backend="vendor-vllm")
    server._model_instance.gpu_indexes = [0, 1]
    server._model.categories = [CategoryEnum.IMAGE]
    server._model.run_command = "serve {{model_path}} " + " ".join(layout)
    entrypoint = server.inference_backend.get_container_entrypoint("nightly")

    argv, injected = server._build_command_args(40000, False, entrypoint=entrypoint)

    expected = ["serve", "/weights", *layout, "--omni", *defaults]
    assert argv[: argv.index("--host")] == expected
    assert injected == argv[2:]


@pytest.mark.parametrize("pcp", ["--pcp=2", "--prefill-context-parallel-size 2"])
def test_omni_custom_executable_user_pcp_skips_auto_tp(pcp):
    from gpustack.schemas.models import CategoryEnum

    server = _vllm_server(None, 1, backend="vendor-vllm")
    server._model_instance.gpu_indexes = [0, 1]
    server._model.categories = [CategoryEnum.IMAGE]
    server._model.backend_parameters = [pcp]
    entrypoint = server.inference_backend.get_container_entrypoint("nightly")

    argv, injected = server._build_command_args(40000, False, entrypoint=entrypoint)

    host = argv.index("--host")
    assert argv[:host] == ["serve", "/weights", "--omni", *shlex.split(pcp)]
    assert injected == ["--omni", *argv[host:]]


@pytest.mark.parametrize("options", [[], ["--omni"]])
def test_legacy_vllm_preserves_custom_executable_options(options):
    server = _vllm_server(None, 1)
    server._model.backend_parameters = [*options, "--tp=1"]
    argv, _ = server._build_command_args(40000, False, entrypoint=["vendor-vllm"])
    assert "--tp=1" in argv


@pytest.mark.parametrize(
    "command,expected",
    [
        (
            "--tp=1 --pp 2",
            ["--tensor-parallel-size=1", "--pipeline-parallel-size", "2"],
        ),
        ("--tensor-parallel-size=1 -pp 2", ["--tensor-parallel-size=1", "-pp", "2"]),
        ("--pp=2", ["--pipeline-parallel-size=2"]),
        ("--dp=2", ["--data-parallel-size=2"]),
        ("--pcp=2", ["--prefill-context-parallel-size=2"]),
    ],
)
def test_omni_command_parallelism_prevents_extra_auto_tp(command, expected):
    from gpustack.schemas.models import CategoryEnum

    server = _vllm_server(None, 1)
    server._model_instance.gpu_indexes = [0, 1]
    server._model.categories = [CategoryEnum.IMAGE]
    server._model.run_command = "serve {{model_path}} " + command

    argv, _ = server._build_command_args(40000, False, entrypoint=["vllm"])

    assert argv[: argv.index("--host")] == ["serve", "/weights", *expected, "--omni"]


def test_omni_command_local_dp_alone_preserves_auto_tp():
    server = _vllm_server(None, 1)
    server._model_instance.gpu_indexes = [0, 1]
    server._model.run_command = "serve {{model_path}} --dpl=1"
    server._model.backend_parameters = ["--omni"]

    argv, _ = server._build_command_args(40000, False, entrypoint=["vllm"])

    assert "--data-parallel-size-local=1" in argv
    assert _argument_value(argv, "--tensor-parallel-size") == "2"


def test_omni_template_and_local_replica_option_preserve_auto_tp():
    server = _vllm_server(None, 1)
    server._model_instance.gpu_indexes = [0, 1]
    server._model.run_command = "serve {{model_path}} --chat-template='text --tp=1'"
    server._model.backend_parameters = ["--omni", "--omni-dp-size-local=1"]

    argv, _ = server._build_command_args(40000, False, entrypoint=["vllm"])

    assert "--chat-template=text --tp=1" in argv
    assert "--omni-dp-size-local=1" in argv
    assert _argument_value(argv, "--tensor-parallel-size") == "2"


@pytest.mark.parametrize("topology", ["pd", "epd"])
@pytest.mark.parametrize("source", ["entrypoint", "command"])
@pytest.mark.parametrize(
    "flag,dimension",
    [
        ("--tp", "tp"),
        ("--pp", "pp"),
        ("--data_parallel_size", "dp"),
        ("--pcp", "pcp"),
    ],
)
def test_pd_command_uses_the_allocated_parallelism(topology, source, flag, dimension):
    from gpustack.schemas.models import DisaggregationSpec
    from gpustack.utils.vllm_topology import parse_user_parallelism

    server = _vllm_server(None, 1)
    server._model.disaggregation = DisaggregationSpec(
        mode="vllm-nixl", topology=topology
    )
    server._model_instance.role = "prefill"
    server._model_instance.distributed_servers = None
    server._model_instance.gpu_indexes = [0, 1]
    server._pd_injection = lambda: None
    entrypoint = ["vllm", "serve"]
    if source == "entrypoint":
        entrypoint.append(f"{flag}=2")
    else:
        server._model.run_command = f"{{{{model_path}}}} {flag}=2"

    args, injected = server._build_command_args(40000, False, entrypoint=entrypoint)

    parallelism = parse_user_parallelism(
        [*entrypoint, *args], last_wins=True, tokenized=True
    )
    assert parallelism == MultinodeUserParallelism(**{dimension: 2})
    assert "--tensor-parallel-size" not in injected


@pytest.mark.parametrize("reserved", [None, (40004, 1), (40005, 10), (40004, 10)])
def test_command_cannot_enable_dp_without_its_reserved_ports(reserved):
    from gpustack.schemas.models import PortBand

    server = _vllm_server("mp", 1)
    mi = server._model_instance
    mi.gpu_indexes = list(range(4))
    mi.distributed_servers.subordinate_workers[0].gpu_indexes = list(range(4))
    if reserved:
        mi.named_ports = {
            "_vllm_mp_connecting": PortBand(base=reserved[0], count=reserved[1])
        }
    server._model.run_command = "{{model_path}} --tp=2"
    server._model.backend_parameters.append("--pp=2")
    metadata = mi.get_deployment_metadata(1)
    if reserved != (40004, 10):
        with pytest.raises(ValueError, match="backend_parameters"):
            server._build_command_args(mi.port, True, deployment_metadata=metadata)
        return
    argv, _ = server._build_command_args(mi.port, True, deployment_metadata=metadata)
    assert _argument_value(argv, "--data-parallel-size") == "2"
    assert "--tensor-parallel-size" not in argv


@pytest.mark.parametrize("command", ["--dp=2", "--data_parallel_size {{DP}}", None])
def test_ray_rejects_command_dp_without_a_reserved_rpc_port(command):
    server = _vllm_server("ray", 1)
    server._model.backend_parameters = ["--distributed-executor-backend=ray"]
    if command:
        server._model.run_command = "{{model_path}} --tp=1 " + command
    else:
        version = server.inference_backend.version_configs.root["nightly"]
        version.entrypoint = "vllm serve -dp=2"
        version.run_command = None
    server._model.env = {"DP": "2"}
    mi = server._model_instance
    mi.ports = [40000, 40004]

    with pytest.raises(
        ValueError, match="RPC port.*literal integer in backend_parameters"
    ):
        server._build_command_args(
            mi.port,
            True,
            entrypoint=server._get_configured_entrypoint(),
            deployment_metadata=mi.get_deployment_metadata(1),
        )


@pytest.mark.parametrize(
    "command,parameter,ports,rpc_port",
    [
        ("--dp=2", "--data_parallel_size=1", [40000, 40004], None),
        ("--dp=1", "--dp=2", [40000, 40001, 40004], "40001"),
        ("--served-model-name='model --dp=2'", "--tp=2", [40000, 40004], None),
    ],
)
def test_ray_dp_uses_effective_parallelism(command, parameter, ports, rpc_port):
    server = _vllm_server("ray", 1)
    server._model.backend_parameters = ["--distributed-executor-backend=ray", parameter]
    server._model.run_command = "{{model_path}} " + command
    mi = server._model_instance
    mi.ports = ports

    argv, _ = server._build_command_args(
        mi.port, True, deployment_metadata=mi.get_deployment_metadata(1)
    )
    assert _argument_value(argv, "--data-parallel-rpc-port") == rpc_port
    assert _argument_value(argv, "--data-parallel-backend") == (
        "ray" if rpc_port else None
    )


@pytest.mark.parametrize("executor", ["mp", "ray"])
def test_entrypoint_prefill_parallelism_uses_both_workers(executor):
    server = _vllm_server(executor, 1)
    server._model.backend_parameters = [f"--distributed-executor-backend={executor}"]
    version = server.inference_backend.version_configs.root["nightly"]
    version.entrypoint = "vllm serve -pcp=2"
    version.run_command = None
    mi = server._model_instance
    argv, _ = server._build_command_args(
        mi.port,
        True,
        entrypoint=server._get_configured_entrypoint(),
        deployment_metadata=mi.get_deployment_metadata(1),
    )
    assert "--pipeline-parallel-size" not in argv
    if executor == "mp":
        assert _argument_value(argv, "--tensor-parallel-size") == "1"
        assert _argument_value(argv, "--nnodes") == "2"
    else:
        assert "--tensor-parallel-size" not in argv


def test_single_node_ray_command_dp_needs_no_cross_worker_port():
    server = _vllm_server("ray", 1)
    server._model.backend_parameters = ["--distributed-executor-backend=ray"]
    server._model.run_command = "{{model_path}} --tp=1 --dp=2"
    mi = server._model_instance
    mi.distributed_servers = None
    mi.gpu_indexes = [0, 1]
    mi.ports = [mi.port]

    argv, _ = server._build_command_args(mi.port, False)
    assert "--data-parallel-size=2" in argv
    assert "--data-parallel-rpc-port" not in argv


def test_mp_port_error_covers_templated_backend_parameters():
    server = _vllm_server("mp", 1, backend="vendor-vllm")
    server._model.backend_parameters.extend(["--dp={{gpu_count}}", "--pp=2"])
    mi = server._model_instance
    mi.gpu_indexes = [0, 1]
    mi.distributed_servers.subordinate_workers[0].gpu_indexes = [0, 1]
    server._get_selected_gpu_devices.return_value = [MagicMock(index=i) for i in (0, 1)]

    with pytest.raises(ValueError, match="literal integers in backend_parameters"):
        server._build_command_args(
            mi.port, True, deployment_metadata=mi.get_deployment_metadata(1)
        )


@pytest.mark.parametrize("flag", ["--data-parallel-backend", "--dpb"])
def test_ray_preserves_command_dp_backend(flag):
    from gpustack.utils.command import find_last_parameter

    server = _vllm_server("ray", 1)
    server._model.run_command = "{{model_path}} " + flag + "=mp"
    mi = server._model_instance
    argv, _ = server._build_command_args(
        mi.port, True, deployment_metadata=mi.get_deployment_metadata(1)
    )
    dp_backend = find_last_parameter(
        argv, ["data-parallel-backend", "dpb"], tokenized=True
    )
    assert dp_backend == "mp"
    assert _argument_value(argv, "--data-parallel-rpc-port") == "40001"


@pytest.mark.parametrize(
    "command,overrides,headless",
    [
        ("--data-parallel-hybrid-lb", [], False),
        ("-dph", [], False),
        ("-dph", ["--no-data-parallel-hybrid-lb"], True),
        ("--served-model-name='model --data-parallel-hybrid-lb'", [], True),
    ],
)
def test_mp_follower_uses_rendered_hybrid_lb(command, overrides, headless):
    server = _vllm_server("mp", 2)
    server._model.run_command = "{{model_path}} " + command
    server._model.backend_parameters.extend(overrides)
    mi = server._model_instance
    argv, _ = server._build_command_args(
        mi.port, True, deployment_metadata=mi.get_deployment_metadata(2)
    )
    assert ("--headless" in argv) is headless


def test_tokenized_executor_lookup_ignores_flags_inside_values():
    from gpustack.worker.backends.vllm import get_auto_parallelism_arguments

    mi = _vllm_server("mp", 1)._model_instance
    args = get_auto_parallelism_arguments(
        [
            "--served-model-name=demo --distributed-executor-backend=ray",
            "--distributed-executor-backend=mp",
        ],
        mi,
        is_distributed=True,
        deployment_metadata=mi.get_deployment_metadata(1),
        tokenized=True,
    )
    assert _argument_value(args, "--data-parallel-size") == "2"


def test_follower_gets_headless_by_default():
    assert "--headless" in _dp_only_mp_arguments([])


@pytest.mark.parametrize(
    'parameters,headless',
    [
        (['--data-parallel-hybrid-lb'], False),
        (['--data-parallel-hybrid-lb', '--no-data-parallel-hybrid-lb'], True),
        (['--no-data-parallel-hybrid-lb', '--data-parallel-hybrid-lb'], False),
        (['-dph', '--no-data-parallel-hybrid-lb'], True),
        (['--no-data-parallel-hybrid-lb', '-dph'], False),
        (['--data_parallel_hybrid_lb', '--no_data_parallel_hybrid_lb'], True),
        (['--no_data_parallel_hybrid_lb', '-dph'], False),
    ],
)
def test_topology_and_follower_follow_explicit_hybrid_flag_order(parameters, headless):
    assert vllm_lb_mode(parameters) == ('internal' if headless else 'hybrid')
    assert ('--headless' in _dp_only_mp_arguments(parameters)) is headless


def test_start_rank_implies_hybrid_topology_but_not_an_explicit_follower_flag():
    parameters = ['--data-parallel-start-rank=8', '--no-data-parallel-hybrid-lb']
    assert vllm_lb_mode(parameters) == 'hybrid'
    assert '--headless' in _dp_only_mp_arguments(parameters)


@pytest.mark.parametrize(
    "backend_parameters,is_follower,expected_start_rank",
    [
        # Only followers carry a start rank. On the leader vLLM reads it as an
        # opt-in to hybrid LB and then refuses the headless followers; its own
        # rank is implicitly 0 either way, so the leader stays silent even when
        # the user asked for hybrid LB explicitly.
        ([], False, None),
        ([], True, "8"),
        (["--data-parallel-hybrid-lb"], False, None),
        (["--data-parallel-hybrid-lb"], True, "8"),
    ],
)
def test_dp_only_start_rank_injection(
    backend_parameters, is_follower, expected_start_rank
):
    arguments = _dp_only_mp_arguments(backend_parameters, is_follower=is_follower)
    start_rank = _argument_value(arguments, "--data-parallel-start-rank")
    assert start_rank == expected_start_rank
    # Every dp_only node still needs to find the DP coordinator.
    assert _argument_value(arguments, "--data-parallel-address") == "10.0.0.1"
    assert _argument_value(arguments, "--data-parallel-rpc-port") == "8001"


# ---------------------------------------------------------------------------
# shape == "dp_only" — homogeneous clusters
# ---------------------------------------------------------------------------


def test_dp_only_homogeneous_defaults_leader():
    """2 nodes x 8 GPU, no user args → TP=8, DP=2, DPL=1, leader start_rank=0."""
    out = cal_multinode_topology(_instance(8, 8), _meta("leader"))
    assert out == MultinodeTopology(
        shape="dp_only",
        tp=8,
        pp=1,
        dp=2,
        dpl=1,
        nnodes=2,
        node_rank=0,
        start_rank=0,
        is_follower=False,
    )


def test_dp_only_homogeneous_defaults_follower():
    """2 nodes x 8 GPU, follower index 0 → start_rank=1 (cumulative DPL)."""
    out = cal_multinode_topology(_instance(8, 8), _meta("follower", 0))
    assert out.shape == "dp_only"
    assert out.start_rank == 1
    assert out.node_rank == 1
    assert out.is_follower is True


def test_dp_only_user_tp_4_dpl_2():
    """User TP=4 on 2x8 → per-node DPL=2, DP=4."""
    out = cal_multinode_topology(
        _instance(8, 8), _meta("leader"), MultinodeUserParallelism(tp=4)
    )
    assert out.shape == "dp_only"
    assert (out.tp, out.dp, out.dpl, out.start_rank) == (4, 4, 2, 0)


def test_dp_only_user_tp_4_follower_start_rank():
    """User TP=4 on 2x8, follower index 0 → start_rank = leader's DPL = 2."""
    out = cal_multinode_topology(
        _instance(8, 8), _meta("follower", 0), MultinodeUserParallelism(tp=4)
    )
    assert out.shape == "dp_only"
    assert (out.tp, out.dp, out.dpl, out.start_rank) == (4, 4, 2, 2)


def test_dp_only_single_node():
    out = cal_multinode_topology(_instance(8), _meta("leader"))
    # Single-node still resolves to dp_only — there is no PP/TP cross-node split.
    assert out.shape == "dp_only"
    assert (out.dp, out.dpl, out.start_rank, out.nnodes) == (1, 1, 0, 1)


def test_dp_only_three_nodes_start_ranks():
    """3 nodes x 8 GPU → start_ranks 0,1,2."""
    inst = _instance(8, 8, 8)
    assert cal_multinode_topology(inst, _meta("leader")).start_rank == 0
    assert cal_multinode_topology(inst, _meta("follower", 0)).start_rank == 1
    assert cal_multinode_topology(inst, _meta("follower", 1)).start_rank == 2


# ---------------------------------------------------------------------------
# shape == "dp_only" — heterogeneous clusters
# ---------------------------------------------------------------------------


def test_dp_only_heterogeneous_default_tp_gcd():
    """8 + 4 GPU mix → default TP = gcd(8,4) = 4, per-node DPL = (2, 1)."""
    inst = _instance(8, 4)
    leader = cal_multinode_topology(inst, _meta("leader"))
    assert leader.shape == "dp_only"
    assert (leader.tp, leader.dp, leader.dpl, leader.start_rank) == (4, 3, 2, 0)

    follower = cal_multinode_topology(inst, _meta("follower", 0))
    assert follower.shape == "dp_only"
    assert (follower.dp, follower.dpl, follower.start_rank) == (3, 1, 2)


def test_dp_only_heterogeneous_user_tp_overrides():
    """User TP=2 on 8 + 4 mix → per-node DPL = (4, 2), DP=6."""
    inst = _instance(8, 4)
    leader = cal_multinode_topology(
        inst, _meta("leader"), MultinodeUserParallelism(tp=2)
    )
    follower = cal_multinode_topology(
        inst, _meta("follower", 0), MultinodeUserParallelism(tp=2)
    )
    assert (leader.tp, leader.dp, leader.dpl, leader.start_rank) == (2, 6, 4, 0)
    assert (follower.dp, follower.dpl, follower.start_rank) == (6, 2, 4)


def test_dp_only_heterogeneous_rejects_uniform_dpl():
    with pytest.raises(ValueError, match="heterogeneous worker group"):
        cal_multinode_topology(
            _instance(8, 4), _meta("leader"), MultinodeUserParallelism(dpl=1)
        )


# ---------------------------------------------------------------------------
# shape == "mp_only" — PP/TP spans multiple nodes, dp == 1
# ---------------------------------------------------------------------------


def test_mp_only_pp_across_two_nodes_leader():
    """TP=8 PP=2 on 2x8 GPU → workers_per_dp=16 > g_per_node=8 → mp_only."""
    inst = _instance(8, 8)
    out = cal_multinode_topology(
        inst, _meta("leader"), MultinodeUserParallelism(tp=8, pp=2)
    )
    assert out == MultinodeTopology(
        shape="mp_only",
        tp=8,
        pp=2,
        dp=1,
        dpl=1,
        nnodes=2,
        node_rank=0,
        start_rank=0,
        is_follower=False,
    )


def test_mp_only_pp_across_two_nodes_follower():
    inst = _instance(8, 8)
    out = cal_multinode_topology(
        inst, _meta("follower", 0), MultinodeUserParallelism(tp=8, pp=2)
    )
    assert out.shape == "mp_only"
    assert out.node_rank == 1
    assert out.is_follower is True


def test_mp_only_prefill_cp_across_two_nodes():
    """#5612: TP=8 PCP=2 on 2x8 GPU → workers_per_dp = 8*1*2 = 16 > 8 → the DP
    group spans both nodes (mp_only, dp=1), just like PP would."""
    inst = _instance(8, 8)
    out = cal_multinode_topology(
        inst, _meta("leader"), MultinodeUserParallelism(tp=8, pcp=2)
    )
    assert out == MultinodeTopology(
        shape="mp_only",
        tp=8,
        pp=1,
        dp=1,
        dpl=1,
        nnodes=2,
        node_rank=0,
        start_rank=0,
        is_follower=False,
    )


def test_mp_only_pp_three_nodes():
    """TP=4 PP=3 on 3x4 GPU."""
    inst = _instance(4, 4, 4)
    out = cal_multinode_topology(
        inst, _meta("follower", 1), MultinodeUserParallelism(tp=4, pp=3)
    )
    assert out.shape == "mp_only"
    assert out.nnodes == 3 and out.node_rank == 2


def test_mp_only_rejects_heterogeneous():
    """mp_only requires every node to contribute the same GPU count.

    Uses TP=4 PP=4 so both nodes pass the TP-divides-GPU check first, then
    the cross-node branch's homogeneity check is what fires.
    """
    inst = _instance(8, 4)
    with pytest.raises(ValueError, match="homogeneous"):
        cal_multinode_topology(
            inst, _meta("leader"), MultinodeUserParallelism(tp=4, pp=4)
        )


def test_mp_only_rejects_dp_gt_1_without_capacity():
    """workers_per_dp=16 > capacity=8 → nnodes_within_dp=2; cluster only has 2 nodes,
    so a single DP rank fills the cluster — dp=2 is impossible to fit."""
    inst = _instance(8, 8)
    with pytest.raises(ValueError, match="does not match"):
        cal_multinode_topology(
            inst,
            _meta("leader"),
            MultinodeUserParallelism(tp=8, pp=2, dp=2),
        )


# ---------------------------------------------------------------------------
# shape == "nested" — DP rank spans multiple nodes, dp > 1
# ---------------------------------------------------------------------------


def test_nested_dp_2_pp_2():
    """TP=4 PP=2 DP=2 on 4x4 GPU → workers_per_dp=8 > 4 → nested."""
    inst = _instance(4, 4, 4, 4)
    leader = cal_multinode_topology(
        inst, _meta("leader"), MultinodeUserParallelism(tp=4, pp=2, dp=2)
    )
    assert leader == MultinodeTopology(
        shape="nested",
        tp=4,
        pp=2,
        dp=2,
        dpl=1,
        nnodes=4,
        node_rank=0,
        start_rank=0,
        is_follower=False,
    )

    follower2 = cal_multinode_topology(
        inst, _meta("follower", 1), MultinodeUserParallelism(tp=4, pp=2, dp=2)
    )
    # node_rank=2, nnodes_within_dp=2 → node_rank_within_dp=0 → DP rank 1 head.
    assert follower2.shape == "nested"
    assert follower2.node_rank == 2
    # vLLM derives DP rank from node_rank // nnodes_within_dp internally;
    # we surface it here for diagnostics but do not emit --data-parallel-start-rank.
    assert follower2.start_rank == 1


@pytest.mark.parametrize("worker_id", [1, 2, 3, 4])
def test_nested_mp_uses_leader_dp_address(worker_id):
    from gpustack.schemas.models import ModelInstanceSubordinateWorker

    server = _vllm_server("mp", worker_id)
    mi = server._model_instance
    mi.distributed_servers.subordinate_workers = [
        ModelInstanceSubordinateWorker(worker_id=i, gpu_indexes=[0]) for i in (2, 3, 4)
    ]
    # Each DP rank spans two single-GPU workers.
    server._model.backend_parameters.extend(["--tp=1", "--pp=2", "--dp=2"])

    argv, _ = server._build_command_args(
        mi.port, True, deployment_metadata=mi.get_deployment_metadata(worker_id)
    )

    assert _argument_value(argv, "--node-rank") == str(worker_id - 1)
    assert _argument_value(argv, "--nnodes") == "4"
    assert _argument_value(argv, "--master-addr") == mi.worker_ip
    assert _argument_value(argv, "--master-port") == str(mi.ports[2])
    assert _argument_value(argv, "--data-parallel-address") == mi.worker_ip
    assert _argument_value(argv, "--data-parallel-rpc-port") == str(mi.ports[1])


def test_nested_rejects_non_divisible_nnodes():
    """3 nodes, workers_per_dp=8, capacity=4 → nnodes_within_dp=2 but 3 % 2 != 0."""
    inst = _instance(4, 4, 4)
    with pytest.raises(ValueError, match="cannot evenly distribute"):
        cal_multinode_topology(
            inst, _meta("leader"), MultinodeUserParallelism(tp=4, pp=2, dp=2)
        )


# ---------------------------------------------------------------------------
# Generic failure paths
# ---------------------------------------------------------------------------


def test_tp_non_divisor_now_allowed():
    """TP that doesn't divide a node's GPU count is no longer blocked: the node
    packs floor(gpu/tp) TP groups and leaves the remainder idle.
    [8,8] + tp=3 → per-node dpl=2 (6 GPUs used, 2 idle), dp=4."""
    out = cal_multinode_topology(
        _instance(8, 8), _meta("leader"), MultinodeUserParallelism(tp=3)
    )
    assert out.shape == "dp_only"
    assert (out.tp, out.dp, out.dpl, out.start_rank) == (3, 4, 2, 0)


def test_dp_only_dp_mismatch():
    # Single-dp without tp now goes through tp inference (16 % 5 != 0),
    # so the failure is "cannot infer" rather than "does not match".
    with pytest.raises(ValueError, match="cannot infer"):
        cal_multinode_topology(
            _instance(8, 8), _meta("leader"), MultinodeUserParallelism(dp=5)
        )


def test_dp_only_explicit_tp_dp_mismatch():
    # When the user pins tp explicitly, dp inference is skipped and we fall
    # back to the original dp_total consistency check.
    with pytest.raises(ValueError, match="does not match"):
        cal_multinode_topology(
            _instance(8, 8),
            _meta("leader"),
            MultinodeUserParallelism(tp=8, dp=5),
        )


def test_dp_only_user_dpl_consistent():
    out = cal_multinode_topology(
        _instance(8, 8), _meta("leader"), MultinodeUserParallelism(tp=8, dpl=1)
    )
    assert out.shape == "dp_only"
    assert (out.tp, out.dp, out.dpl, out.start_rank) == (8, 2, 1, 0)


def test_follower_index_out_of_bounds():
    with pytest.raises(ValueError, match="out of bounds"):
        cal_multinode_topology(_instance(8, 8), _meta("follower", 5))


# ---------------------------------------------------------------------------
# validate_multinode_topology — pure function exposed to selector
# ---------------------------------------------------------------------------


def test_validate_dp_only_homogeneous():
    out = validate_multinode_topology([8, 8])
    assert out == ValidatedTopology(
        shape="dp_only",
        tp=8,
        pp=1,
        dp=2,
        dpl_per_node=[1, 1],
        nnodes_within_dp=1,
    )


def test_validate_dp_only_heterogeneous_dpl_per_node():
    """Heterogeneous cluster: dpl_per_node should differ per node."""
    out = validate_multinode_topology([8, 4], MultinodeUserParallelism(tp=4))
    assert out.shape == "dp_only"
    assert out.dpl_per_node == [2, 1]
    assert out.dp == 3


def test_validate_mp_only():
    out = validate_multinode_topology([8, 8], MultinodeUserParallelism(tp=8, pp=2))
    assert out == ValidatedTopology(
        shape="mp_only",
        tp=8,
        pp=2,
        dp=1,
        dpl_per_node=[1, 1],
        nnodes_within_dp=2,
    )


def test_validate_nested():
    out = validate_multinode_topology(
        [4, 4, 4, 4], MultinodeUserParallelism(tp=4, pp=2, dp=2)
    )
    assert out == ValidatedTopology(
        shape="nested",
        tp=4,
        pp=2,
        dp=2,
        dpl_per_node=[1, 1, 1, 1],
        nnodes_within_dp=2,
    )


@pytest.mark.parametrize(
    "gpu_per_node,user,expected_match",
    [
        # User pins both tp and dp inconsistently.
        ([8, 8], MultinodeUserParallelism(tp=8, dp=5), "does not match"),
        # Heterogeneous cross-node TP/PP.
        ([8, 4], MultinodeUserParallelism(tp=4, pp=4), "homogeneous"),
        # nnodes_within_dp doesn't divide cluster size.
        (
            [4, 4, 4],
            MultinodeUserParallelism(tp=4, pp=2, dp=2),
            "cannot evenly distribute",
        ),
        # User dpl != 1 in cross-node layout.
        (
            [8, 8],
            MultinodeUserParallelism(tp=8, pp=2, dpl=2),
            "must be 1",
        ),
        # Non-positive parallelism must be rejected, not silently coerced by
        # ``... or 1`` (negative would corrupt workers_per_dp; 0 would become 1).
        ([8, 8], MultinodeUserParallelism(pcp=-2), "must be positive"),
        ([8, 8], MultinodeUserParallelism(pp=0), "must be positive"),
    ],
)
def test_validate_rejects(gpu_per_node, user, expected_match):
    with pytest.raises(ValueError, match=expected_match):
        validate_multinode_topology(gpu_per_node, user)


def test_validate_default_tp_uses_gcd():
    """No user TP → default to gcd(gpu_per_node)."""
    out = validate_multinode_topology([8, 4])
    assert out.tp == 4
    assert out.dpl_per_node == [2, 1]


def test_validate_returns_tp_for_inference_by_caller():
    """selector can read out.tp to learn what GPUStack inferred."""
    out = validate_multinode_topology([16, 16], MultinodeUserParallelism())
    assert out.tp == 16
    assert out.shape == "dp_only"


# ---------------------------------------------------------------------------
# tp inference from user-supplied dp (vLLM-aligned semantics)
# ---------------------------------------------------------------------------


def test_validate_infers_tp_from_dp_only():
    """Cluster=[8, 8] + --dp 4 → tp=4 (16 GPUs / 4 DP ranks)."""
    out = validate_multinode_topology([8, 8], MultinodeUserParallelism(dp=4))
    assert out.tp == 4
    assert out.dp == 4
    assert out.shape == "dp_only"
    assert out.dpl_per_node == [2, 2]


def test_validate_infers_tp_from_dp_with_pp():
    """Cluster=[8, 8] + --dp 1 --pp 2 → tp=8, mp_only across both nodes."""
    out = validate_multinode_topology([8, 8], MultinodeUserParallelism(dp=1, pp=2))
    assert out.tp == 8
    assert out.pp == 2
    assert out.dp == 1
    assert out.shape == "mp_only"
    assert out.nnodes_within_dp == 2


def test_validate_infers_tp_yields_nested():
    """Cluster=[4, 4, 4, 4] + --dp 2 --pp 2 → tp=4, nested layout."""
    out = validate_multinode_topology(
        [4, 4, 4, 4], MultinodeUserParallelism(dp=2, pp=2)
    )
    assert out.tp == 4
    assert out.shape == "nested"
    assert out.nnodes_within_dp == 2


def test_validate_rejects_dp_not_dividing_total_gpus():
    """Cluster=[8, 8] + --dp 3 → 16 % 3 != 0 → reject before further checks."""
    with pytest.raises(ValueError, match="cannot infer"):
        validate_multinode_topology([8, 8], MultinodeUserParallelism(dp=3))


def test_validate_explicit_tp_overrides_dp_inference():
    """Explicit tp wins; dp is only consistency-checked, not used to infer tp.

    With tp=8 the inferred dp_total is 2; user.dp=2 must agree.
    """
    out = validate_multinode_topology([8, 8], MultinodeUserParallelism(tp=8, dp=2))
    assert out.tp == 8
    assert out.dp == 2


def test_validate_explicit_tp_with_inconsistent_dp_still_rejects():
    """Regression: tp explicit + dp explicit but inconsistent → reject by
    existing dp-mismatch check (not by the new inference branch)."""
    with pytest.raises(ValueError, match="does not match"):
        validate_multinode_topology([8, 8], MultinodeUserParallelism(tp=8, dp=5))


# ---------------------------------------------------------------------------
# selector ``_create_candidate`` topology gating
# ---------------------------------------------------------------------------


def _mock_worker(name, gpu_count, total_memory=80 * 1024**3):
    """Build a worker mock just rich enough for _create_candidate."""
    worker = MagicMock()
    worker.id = hash(name) & 0xFFFF
    worker.name = name
    worker.ip = "10.0.0.1"
    worker.ifname = "eth0"
    gpus = []
    for i in range(gpu_count):
        gpu = MagicMock()
        gpu.index = i
        gpu.memory.total = total_memory
        gpu.type = "nvidia"
        gpus.append(gpu)
    worker.status.gpu_devices = gpus
    return worker


def _mock_model(backend_parameters=None, backend_version="0.18.0"):
    model = MagicMock()
    model.backend = "vLLM"
    model.run_command = None
    model.backend_parameters = backend_parameters
    model.backend_version = backend_version
    model.name = "test-model"
    model.categories = None
    # _create_candidate → get_computed_ram_claim consults extended_kv_cache;
    # leaving it as a MagicMock would trip ``ram_size > 0``.
    model.extended_kv_cache = None
    return model


def test_create_candidate_returns_none_on_topology_failure():
    """Heterogeneous cluster requested for cross-node TP/PP → selector should
    skip the worker combination by returning None plus an explanatory reason."""
    from gpustack.policies.candidate_selectors.vllm_resource_fit_selector import (
        _create_candidate,
    )

    model = _mock_model(
        ["--distributed-executor-backend", "mp", "--tp", "4", "--pp", "4"]
    )
    workers = [_mock_worker("a", 8), _mock_worker("b", 4)]
    candidate, reason = _create_candidate(model, workers)
    assert candidate is None
    assert reason is not None
    assert "homogeneous" in reason


def test_create_candidate_cross_node_tp_allowed():
    """Cluster=[1,1] + tp=2 → cross-node TP is now allowed; GPUStack builds the
    candidate and leaves the launch-time go/no-go to vLLM.

    Previously GPUStack pre-emptively rejected TP that spans nodes; that guard
    was removed so users can opt into cross-node TP.
    """
    from gpustack.policies.candidate_selectors.vllm_resource_fit_selector import (
        _create_candidate,
    )

    model = _mock_model(["--distributed-executor-backend", "mp", "--tp", "2"])
    workers = [_mock_worker("a", 1), _mock_worker("b", 1)]
    candidate, reason = _create_candidate(model, workers)
    assert candidate is not None
    assert reason is None


def test_create_candidate_returns_a_reason_for_conflicting_lb_parameters():
    from gpustack.policies.candidate_selectors.vllm_resource_fit_selector import (
        _create_candidate,
    )

    candidate, reason = _create_candidate(
        _mock_model(['--data-parallel-external-lb', '--dpm']), [_mock_worker('a', 4)]
    )
    assert candidate is None
    assert reason


def test_create_candidate_returns_candidate_when_topology_fits():
    """Homogeneous cluster with valid cross-node TP/PP → candidate created."""
    from gpustack.policies.candidate_selectors.vllm_resource_fit_selector import (
        _create_candidate,
    )

    model = _mock_model(
        ["--distributed-executor-backend", "mp", "--tp", "8", "--pp", "2"]
    )
    workers = [_mock_worker("a", 8), _mock_worker("b", 8)]
    candidate, reason = _create_candidate(model, workers)
    assert candidate is not None
    assert reason is None
    assert len(candidate.subordinate_workers) == 1


def test_create_candidate_skips_topology_check_for_ray_backend():
    """Ray-path candidates don't go through MP topology validation."""
    from gpustack.policies.candidate_selectors.vllm_resource_fit_selector import (
        _create_candidate,
    )

    # Heterogeneous would fail mp topology, but Ray path bypasses the check.
    model = _mock_model(
        ["--distributed-executor-backend", "ray", "--tp", "4", "--pp", "4"]
    )
    workers = [_mock_worker("a", 8), _mock_worker("b", 4)]
    candidate, reason = _create_candidate(model, workers)
    assert candidate is not None
    assert reason is None


def test_create_candidate_skips_topology_check_for_single_worker():
    """Single-worker schedule is not multi-node — no topology validation."""
    from gpustack.policies.candidate_selectors.vllm_resource_fit_selector import (
        _create_candidate,
    )

    model = _mock_model(["--distributed-executor-backend", "mp"])
    candidate, reason = _create_candidate(model, [_mock_worker("a", 8)])
    assert candidate is not None
    assert reason is None


# ---------------------------------------------------------------------------
# VLLM_PORT / VLLM_DP_MASTER_PORT injection per shape (#5657, #6019)
# ---------------------------------------------------------------------------


def _distributed_env(shape, executor_backend="mp", with_deployment_metadata=True):
    """Drive _set_distributed_env with a stubbed topology shape.

    The ports layout mirrors what _assign_ports hands a distributed mp
    instance: [http, dp_rpc, master, VLLM_PORT, connecting].
    """
    server = object.__new__(VLLMServer)
    server._model = MagicMock(
        backend_parameters=["--distributed-executor-backend", executor_backend],
        backend_version=None,
    )
    server._model_instance = MagicMock(ports=[40000, 40001, 40002, 40042, 40063])
    server._worker = MagicMock(ip="10.0.0.1", ifname="eth0")
    server._resolve_multinode_shape = MagicMock(return_value=shape)
    server._get_selected_gpu_devices = MagicMock(return_value=[])

    env = {}
    if with_deployment_metadata:
        server._set_distributed_env(env, MagicMock())
    else:
        server._set_distributed_env(env)
    return env


@pytest.mark.parametrize(
    "shape, vllm_port, dp_master_port",
    [
        # dp_only leaves --nnodes unset, so vLLM derives its TCPStore port from
        # get_next_dp_init_port() and needs a reserved start port (#5657).
        ("dp_only", "40042", "40063"),
        # nnodes > 1 shapes take --master-port instead, and every cross-node
        # WorkerProc calls get_open_port() once for its XPUB socket — a shared
        # start port makes them collide deterministically (#6019).
        ("mp_only", None, None),
        ("nested", None, "40063"),
        # Topology inference failed: stay out of the way.
        (None, None, None),
    ],
)
def test_mp_port_injection_matrix(shape, vllm_port, dp_master_port):
    env = _distributed_env(shape)
    assert env.get("VLLM_PORT") == vllm_port
    assert env.get("VLLM_DP_MASTER_PORT") == dp_master_port


def test_mp_skips_injection_without_deployment_metadata():
    env = _distributed_env(None, with_deployment_metadata=False)
    assert "VLLM_PORT" not in env
    assert "VLLM_DP_MASTER_PORT" not in env


def test_ray_path_still_pins_vllm_port_to_connecting_port():
    env = _distributed_env("dp_only", executor_backend="ray")
    assert env["VLLM_PORT"] == "40063"
    assert "VLLM_DP_MASTER_PORT" not in env


@pytest.mark.parametrize(
    'gpus,dp,tp,expected',
    [
        ([4, 4], 2, 4, (2, [1, 1], 1)),
        ([2, 2], 2, 2, (2, [1, 1], 1)),
        ([2, 2], 4, 1, (4, [2, 2], 1)),
        ([4, 4, 4, 4], 2, 8, (2, [1, 1, 1, 1], 2)),
        ([4, 8], 3, 4, (3, [1, 2], 1)),
    ],
)
def test_external_topology_uniform_rank_slices(gpus, dp, tp, expected):
    from gpustack.utils.vllm_topology import external_lb_parallelism

    result = external_lb_parallelism(
        [f'--data-parallel-size={dp}', f'--tensor-parallel-size={tp}'], gpus
    )
    assert (result.dp, result.dpl_per_node, result.nnodes_within_dp) == expected


@pytest.mark.parametrize('local', ['1', '2', '0', '-1', 'invalid'])
def test_external_heterogeneous_allocation_rejects_uniform_local_dp_override(local):
    from gpustack.utils.vllm_topology import external_lb_parallelism

    with pytest.raises(ValueError, match='data-parallel-size-local'):
        external_lb_parallelism(
            ['--dp=3', '--tp=4', f'--data-parallel-size-local={local}'], [4, 8]
        )


@pytest.mark.parametrize(
    'counts,accepted', [([4], True), ([8], False), ([4, 4], False)]
)
def test_external_selector_validates_rank_world_for_every_executor(counts, accepted):
    from gpustack.policies.candidate_selectors.vllm_resource_fit_selector import (
        _create_candidate,
    )

    model = _mock_model(
        [
            '--distributed-executor-backend=ray',
            '--data-parallel-external-lb',
            '--dp=2',
            '--tp=2',
        ]
    )
    candidate, reason = _create_candidate(
        model, [_mock_worker(str(i), count) for i, count in enumerate(counts)]
    )
    assert (candidate is not None) == accepted, reason
    assert (reason is None) == accepted


def test_external_selector_accepts_multiple_local_rank_fragments():
    from gpustack.policies.candidate_selectors.vllm_resource_fit_selector import (
        _create_candidate,
    )

    model = _mock_model(
        [
            '--distributed-executor-backend=mp',
            '--data-parallel-external-lb',
            '--dp=2',
            '--tp=4',
            '--dpl=2',
        ]
    )
    candidate, reason = _create_candidate(
        model, [_mock_worker('a', 4), _mock_worker('b', 4)]
    )
    assert candidate is not None, reason
    assert len(candidate.gpu_indexes) == 4
    assert len(candidate.subordinate_workers) == 1
    assert len(candidate.subordinate_workers[0].gpu_indexes) == 4


@pytest.mark.parametrize(
    'counts,params,expected',
    [
        ([4], ['--dp=2', '--tp=2'], (2, 2, 1)),
        ([8], ['--dp=2', '--tp=2', '--pp=2'], (2, 2, 2)),
        ([4, 4], ['--dp=4', '--tp=2'], (4, 2, 1)),
    ],
)
def test_multi_port_external_complete_local_rank_topology(counts, params, expected):
    from gpustack.utils.vllm_topology import multi_port_external_lb_parallelism

    topology = multi_port_external_lb_parallelism(['-dpm', *params], counts)
    assert (topology.dp, topology.tp, topology.pp) == expected
    assert topology.nnodes_within_dp == 1
    assert min(topology.dpl_per_node) >= 2


@pytest.mark.parametrize(
    'counts,params',
    [
        ([2], ['--dp=1']),
        ([2, 2], ['--dp=2', '--tp=2']),
        ([4, 4], ['--dp=2', '--tp=4']),
        ([8], ['--dp=2', '--tp=2', '--pcp=2']),
        ([4], ['--dp=2', '--headless']),
        ([4], ['--dp=2', '--api-server-count=0']),
        ([4], ['--dp=2', '-dpn=0']),
        ([4], ['--dp=2', '--grpc']),
        ([4], ['--dp=2', '--uds=/tmp/vllm']),
        ([4], ['--dp=2', '--uds']),
        ([4], ['--dp=2', '--uds', '--tp=2']),
        ([4], ['--dp=2', '--uds=false']),
        ([4], ['--dp=2', '--distributed-executor-backend=ray']),
        ([4], ['--dp=2', '--nnodes=2']),
        ([4], ['--dp=2', '-dpr=-1']),
    ],
)
def test_multi_port_external_rejects_unrepresentable_rank_layout(counts, params):
    from gpustack.utils.vllm_topology import multi_port_external_lb_parallelism

    with pytest.raises(ValueError):
        multi_port_external_lb_parallelism(['-dpm', *params], counts)


@pytest.mark.parametrize(
    'counts, params, accepted',
    [
        ([4, 4], ['--dp=2', '--tp=4', '--distributed-executor-backend=mp'], False),
        ([4, 4], ['--dp=4', '--tp=2', '--distributed-executor-backend=mp'], True),
        ([2, 2], ['--dp=4', '--tp=1', '--distributed-executor-backend=uni'], True),
        ([4, 4], ['--dp=4', '--tp=2', '--distributed-executor-backend=uni'], False),
        ([4], ['--dp=2', '--tp=2', '--distributed-executor-backend=mp'], True),
        ([4], ['--dp=2', '--tp=2', '--distributed-executor-backend=uni'], False),
    ],
)
def test_multi_port_external_selector_uses_worker_topology_contract(
    counts, params, accepted
):
    from gpustack.policies.candidate_selectors.vllm_resource_fit_selector import (
        _create_candidate,
    )
    from gpustack.utils.vllm_topology import managed_lb_parallelism

    parameters = ['-dpm', *params]
    model = _mock_model(parameters)
    workers = [_mock_worker(str(i), count) for i, count in enumerate(counts)]
    candidate, reason = _create_candidate(model, workers)
    if accepted:
        assert candidate is not None, reason
        assert len(candidate.gpu_indexes) == counts[0]
    else:
        with pytest.raises(ValueError) as error:
            managed_lb_parallelism(parameters, counts)
        assert candidate is None
        assert reason == str(error.value)


@pytest.mark.parametrize(
    'counts,dp,tp,local,nodes',
    [([2, 2], 2, 2, 2, 2), ([4, 4], 2, 4, 2, 2), ([4, 4, 4, 4], 2, 8, 2, 4)],
)
def test_external_explicit_local_slices_preserve_cross_worker_ranks(
    counts, dp, tp, local, nodes
):
    from gpustack.utils.vllm_topology import external_lb_parallelism

    result = external_lb_parallelism(
        [f'--dp={dp}', f'--tp={tp}', f'--dpl={local}'], counts
    )
    assert result.dpl_per_node == [local] * len(counts)
    assert result.nnodes_within_dp == nodes


@pytest.mark.parametrize(
    'counts,params,local,nodes,shape,coordinates',
    [
        (
            [4, 4],
            ['--tp=2', '--dp=4'],
            [2, 2],
            1,
            'dp_only',
            [[(0, 0), (1, 0)], [(2, 0), (3, 0)]],
        ),
        (
            [4, 4],
            ['--tp=2', '--dp=4', '--dpl=2'],
            [2, 2],
            1,
            'dp_only',
            [[(0, 0), (1, 0)], [(2, 0), (3, 0)]],
        ),
        (
            [4, 2],
            ['--tp=2', '--dp=3'],
            [2, 1],
            1,
            'dp_only',
            [[(0, 0), (1, 0)], [(2, 0)]],
        ),
        (
            [2, 4],
            ['--tp=2', '--dp=3'],
            [1, 2],
            1,
            'dp_only',
            [[(0, 0)], [(1, 0), (2, 0)]],
        ),
        (
            [2, 2, 2, 2],
            ['--tp=4', '--dp=2'],
            [1, 1, 1, 1],
            2,
            'nested',
            [[(0, 0)], [(0, 1)], [(1, 0)], [(1, 1)]],
        ),
        (
            [4, 4, 4, 4],
            ['--tp=4', '--pp=2', '--dp=2', '--dpl=1'],
            [1, 1, 1, 1],
            2,
            'nested',
            [[(0, 0)], [(0, 1)], [(1, 0)], [(1, 1)]],
        ),
        ([2, 2], ['--tp=4', '--dp=1'], [1, 1], 2, 'mp_only', [[(0, 0)], [(0, 1)]]),
    ],
)
def test_hybrid_topology_uses_complete_group_and_saved_node_order(
    counts, params, local, nodes, shape, coordinates
):
    from gpustack.utils.vllm_topology import (
        external_lb_fragments,
        hybrid_lb_parallelism,
        managed_lb_parallelism,
        parse_user_parallelism,
    )

    parameters = ['--data-parallel-hybrid-lb', *params]
    result = hybrid_lb_parallelism(parameters, counts)
    assert result == managed_lb_parallelism(parameters, counts)
    assert result == validate_multinode_topology(
        counts, parse_user_parallelism(parameters)
    )
    assert result.dpl_per_node == local
    assert result.nnodes_within_dp == nodes
    assert result.shape == shape
    assert [
        [
            (fragment.dp_rank, fragment.node_rank)
            for fragment in external_lb_fragments(counts, result, index)
        ]
        for index in range(len(counts))
    ] == coordinates


@pytest.mark.parametrize(
    'duplicate',
    ['--tensor-parallel-size=4', '--pp=2', '--pcp=2', '--dp=4', '--dpl=2'],
)
def test_hybrid_topology_uses_last_parallelism_values(duplicate):
    from gpustack.utils.vllm_topology import hybrid_lb_parallelism

    parameters = ['--tp=2', '--pp=1', '--pcp=1', '--dp=8', '--dpl=4']
    expected = hybrid_lb_parallelism(parameters, [8, 8])
    assert hybrid_lb_parallelism([duplicate, *parameters], [8, 8]) == expected


@pytest.mark.parametrize(
    'counts,params',
    [
        ([4], ['--tp=2', '--dp=4']),
        ([4, 4], ['--tp=2', '--dp=4', '--dpl=1']),
        ([4, 2], ['--tp=2', '--dp=3', '--dpl=2']),
        ([4, 4], ['--tp=4', '--dp=2', '--dpl=2']),
    ],
)
def test_hybrid_selector_rejects_incomplete_or_inconsistent_group(counts, params):
    from gpustack.policies.candidate_selectors.vllm_resource_fit_selector import (
        _create_candidate,
    )

    candidate, reason = _create_candidate(
        _mock_model(['--data-parallel-hybrid-lb', *params]),
        [_mock_worker(str(index), count) for index, count in enumerate(counts)],
    )
    assert candidate is None
    assert reason


@pytest.mark.parametrize(
    'counts,params',
    [
        ([2, 2, 2, 2], ['--tp=4', '--dp=2']),
        ([4, 4, 4, 4], ['--tp=4', '--pp=2', '--dp=2', '--dpl=1']),
    ],
)
def test_hybrid_selector_preserves_cross_worker_rank_allocations(counts, params):
    from gpustack.policies.candidate_selectors.vllm_resource_fit_selector import (
        _create_candidate,
    )

    candidate, reason = _create_candidate(
        _mock_model(['--data-parallel-hybrid-lb', *params]),
        [_mock_worker(str(index), count) for index, count in enumerate(counts)],
    )
    assert candidate is not None, reason
    assert [len(candidate.gpu_indexes)] + [
        len(worker.gpu_indexes) for worker in candidate.subordinate_workers
    ] == counts


@pytest.mark.parametrize('flag', ['headless', 'grpc'])
@pytest.mark.parametrize('enabled', [False, True])
def test_multi_port_validation_uses_effective_boolean_value(flag, enabled):
    from gpustack.utils.vllm_topology import multi_port_external_lb_parallelism

    parameters = [
        '-dpm',
        '--dp=2',
        '--tp=2',
        f'--{flag}={str(not enabled).lower()}',
        f'--{flag}={str(enabled).lower()}',
    ]
    if enabled:
        with pytest.raises(ValueError, match=flag):
            multi_port_external_lb_parallelism(parameters, [4])
    else:
        assert multi_port_external_lb_parallelism(parameters, [4]).dp == 2


@pytest.mark.parametrize(
    'flag',
    [
        '--data-parallel-external-lb',
        '--data-parallel-hybrid-lb',
        '--data-parallel-multi-port-external-lb',
    ],
)
@pytest.mark.parametrize(
    'uds', [['--uds', '/tmp/model.sock'], ['--uds=/tmp/model.sock'], ['--uds']]
)
def test_managed_http_modes_reject_unix_socket_parameters(flag, uds):
    from gpustack.utils.vllm_topology import (
        managed_lb_parallelism,
        validate_managed_lb_parameters,
    )

    parameters = [flag, '--dp=2', '--tp=2', *uds]
    with pytest.raises(ValueError, match='--uds'):
        validate_managed_lb_parameters(parameters)
    with pytest.raises(ValueError, match='--uds'):
        managed_lb_parallelism(parameters, [4])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'mode', ['external', 'hybrid', 'implicit_hybrid', 'multi_port_external']
)
@pytest.mark.parametrize('manual', [False, True])
async def test_manual_dp_candidate_preserves_partial_global_world(
    mode, manual, monkeypatch
):
    from unittest.mock import AsyncMock
    from types import SimpleNamespace
    from gpustack.validation.scheduler import EngineValidation
    from tests.utils.model import make_model

    flag = {
        'external': '--data-parallel-external-lb',
        'hybrid': '--data-parallel-hybrid-lb',
        'implicit_hybrid': '--data-parallel-start-rank=1',
        'multi_port_external': '--data-parallel-multi-port-external-lb',
    }[mode]
    model = make_model(
        gpu_ids=[f'w:cuda:{i}' for i in range(8)],
        gpus_per_replica=8,
        backend='vLLM',
        backend_parameters=[flag, '--tp=8', '--dp=2', '--dpl=1'],
        env={'GPUSTACK_MANUAL_DP': '1' if manual else '0'},
    )
    selector = VLLMResourceFitSelector.__new__(VLLMResourceFitSelector)
    selector._model = model
    selector._validation = EngineValidation.for_model(model)
    selector._backend_family = BackendEnum.VLLM
    selector._reserved_vram = 0
    selector._init_model_parameters = AsyncMock()
    selector._pretrained_config = SimpleNamespace()
    selector._gpu_memory_utilization = 0
    selector._config = SimpleNamespace(huggingface_token=None)
    monkeypatch.setattr(
        'gpustack.policies.candidate_selectors.vllm_resource_fit_selector.estimate_model_vram',
        AsyncMock(return_value=0),
    )
    from gpustack.policies.lookup_table import LookupTableEstimate

    monkeypatch.setattr(
        'gpustack.policies.candidate_selectors.vllm_resource_fit_selector.estimate_offloaded_lookup_tables',
        AsyncMock(return_value=LookupTableEstimate()),
    )
    selector.should_skip_candidate_func = lambda fn: False
    candidate = SimpleNamespace(
        gpu_indexes=list(range(8)), subordinate_workers=[], overcommit=False
    )
    selector.find_manual_gpu_selection_candidates = lambda workers: [candidate]
    selector.find_single_worker_single_gpu_full_offloading_candidates = (
        lambda workers: []
    )
    selector.find_single_worker_multi_gpu_full_offloading_candidates = (
        lambda workers: []
    )
    selector.find_multi_worker_multi_gpu_candidates = lambda workers: []
    selector._event_collector = MagicMock()
    selector._finalize_candidate_ram = MagicMock()
    selector._set_messages = MagicMock()
    assert await selector.select_candidates([]) == ([candidate] if manual else [])


@pytest.mark.parametrize(
    'parameters',
    [
        ['--data-parallel-external-lb', '--data-parallel-rank=1'],
        ['--data-parallel-hybrid-lb', '--data-parallel-start-rank=1'],
        ['--data-parallel-external-lb', '--data-parallel-start-rank=1'],
    ],
)
def test_legacy_parallelism_keeps_explicit_rank_parameters(parameters):
    from gpustack.worker.backends.vllm import get_auto_parallelism_arguments
    from tests.utils.model import new_model_instance

    parameters = [*parameters, '--tp=8', '--dp=2', '--dpl=1']
    original = list(parameters)
    assert (
        get_auto_parallelism_arguments(
            parameters, new_model_instance(1, 'manual', 1), False, legacy_launch=True
        )
        == []
    )
    assert parameters == original


@pytest.mark.parametrize(
    'flag',
    [
        '--data-parallel-external-lb',
        '--data-parallel-hybrid-lb',
        '--data-parallel-start-rank=1',
    ],
)
@pytest.mark.parametrize('manual', [False, True])
def test_manual_dp_local_candidate_retains_only_its_selected_gpus(flag, manual):
    from gpustack.policies.candidate_selectors.vllm_resource_fit_selector import (
        _create_candidate,
    )
    from tests.fixtures.workers.fixtures import linux_nvidia_22_H100_80gx8
    from tests.utils.model import make_model

    worker = linux_nvidia_22_H100_80gx8()
    model = make_model(
        gpus_per_replica=8,
        backend='vLLM',
        backend_parameters=[flag, '--tp=8', '--dp=2', '--dpl=1'],
        env={'GPUSTACK_MANUAL_DP': '1' if manual else '0'},
    )
    candidate, reason = _create_candidate(model, [worker])
    if manual:
        assert reason is None
        assert candidate.worker.id == worker.id
        assert candidate.gpu_indexes == list(range(8))
        assert candidate.subordinate_workers == []
        assert len(candidate.computed_resource_claim.vram) == 8
    else:
        assert candidate is None
        assert 'data-parallel-size' in reason


@pytest.mark.parametrize('mode', ['external', 'hybrid', 'multi-port-external'])
@pytest.mark.parametrize('equal', [False, True])
def test_vllm_underscore_options_keep_native_parallelism(mode, equal):
    from gpustack.utils.vllm_topology import managed_lb_parallelism, vllm_lb_mode

    def option(key, value):
        return [f'{key}={value}'] if equal else [key, value]

    parameters = [
        f'--data_parallel_{mode.replace("-", "_")}_lb',
        *option('--tensor_parallel_size', '2'),
        *option('--data_parallel_size', '2'),
        *option('--data_parallel_size_local', '2'),
    ]
    assert vllm_lb_mode(parameters) == mode.replace('-', '_')
    topology = managed_lb_parallelism(parameters, [4])
    assert (topology.tp, topology.dp, topology.dpl_per_node) == (2, 2, [2])


def test_vllm_mixed_parallelism_aliases_use_the_final_value():
    from gpustack.utils.vllm_topology import external_lb_parallelism

    topology = external_lb_parallelism(
        ['--tp=1', '--tensor_parallel_size=2', '--data_parallel_size=2'], [4]
    )
    assert (topology.tp, topology.dp) == (2, 2)
    model = _mock_model(
        ['--tp=1', '--tensor_parallel_size=2', '--data_parallel_size=2']
    )
    world, _ = VLLMResourceFitSelector.get_world_size_from_backend_parameters(model)
    assert world == 4


def test_vllm_option_normalization_preserves_values_and_nested_fields():
    from gpustack.utils.vllm_topology import normalize_vllm_parameters

    parameters = [
        '/models/name_with_underscores',
        '--served_model_name=model_name',
        '--hf_overrides.rope_scaling.rope_type=yarn_type',
        '--tokenizer',
        '/models/tokenizer with spaces',
        '--hf_overrides={"rope_type":"custom_value"}',
    ]
    original = list(parameters)
    assert normalize_vllm_parameters(parameters) == [
        '/models/name_with_underscores',
        '--served-model-name=model_name',
        '--hf-overrides.rope_scaling.rope_type=yarn_type',
        '--tokenizer',
        '/models/tokenizer with spaces',
        '--hf-overrides={"rope_type":"custom_value"}',
    ]
    assert parameters == original


@pytest.mark.parametrize(
    'value',
    [
        "You're helpful. {{ messages[0].content }}",
        'text --data-parallel-hybrid-lb --tp=8 --uds=/tmp/model.sock',
        ' leading and trailing spaces ',
    ],
)
@pytest.mark.parametrize('form', ['equal', 'space', 'pasted'])
@pytest.mark.parametrize(
    'mode', ['internal', 'external', 'hybrid', 'multi_port_external']
)
def test_vllm_topology_preserves_opaque_parameter_values(value, form, mode):
    from gpustack.utils.vllm_topology import (
        managed_lb_parallelism,
        managed_lb_port_requests,
        parse_user_parallelism,
        vllm_lb_mode,
    )

    parameters = ['--tp=2', '--dp=2', '--dpl=2']
    if mode != 'internal':
        parameters.append(f'--data-parallel-{mode.replace("_", "-")}-lb')
    template = (
        f'--chat-template={shlex.quote(value)}'
        if form == 'equal'
        else f'--chat-template {shlex.quote(value)}'
    )
    parameters = [template, *parameters]
    if form == 'pasted':
        parameters = [' '.join(parameters)]
    assert vllm_lb_mode(parameters) == mode
    assert parse_user_parallelism(parameters).tp == 2
    topology = managed_lb_parallelism(parameters, [4])
    assert (topology.tp, topology.dp, topology.dpl_per_node) == (2, 2, [2])
    assert managed_lb_port_requests(parameters, [4])[0][0] in (
        '_vllm_external_api',
        '_vllm_mp_connecting',
    )


@pytest.mark.parametrize('option', ['ssl_keyfile', 'ssl_certfile'])
def test_managed_http_validation_recognizes_native_tls_aliases(option):
    from gpustack.utils.vllm_topology import validate_managed_lb_parameters

    with pytest.raises(ValueError, match='TLS is unsupported'):
        validate_managed_lb_parameters(
            ['--data_parallel_external_lb', f'--{option}=/tmp/model_key']
        )

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from gpustack.policies import lookup_table
from gpustack.policies.resource_view import ResourceView
from gpustack.scheduler import calculator, evaluator, group_schedule
from gpustack.scheduler.group_capacity import GroupCapacity, _RoleProjection
from gpustack.scheduler.group_schedule import schedule_group
from gpustack.schemas.model_sets import ModelSpec
from gpustack.schemas.models import (
    BackendEnum,
    CategoryEnum,
    DisaggregationSpec,
    GPUSelector,
    Model,
    ModelInstance,
    ModelInstanceStateEnum,
    PDModeEnum,
    RoleDefaultSuppressions,
    RoleSpec,
    SourceEnum,
    role_effective_model,
)
from gpustack.schemas.pd_mode_resolution import PDResolvedRole
from gpustack.schemas.port_reservations import WorkerPortAvailability
from gpustack.schemas.workers import CPUInfo, PD_FROZEN_BACKEND_FAMILY
from gpustack.validation.pd.effective import apply_default_vllm_encoder_parallelism
from tests.fixtures.workers.fixtures import linux_nvidia_12_A40_48gx2

GIB = 1024**3
QWEN25_VL_7B_WEIGHT_BYTES = int(15.44 * GIB)


def _qwen25_vl_7b_config():
    return SimpleNamespace(
        architectures=["Qwen2_5_VLForConditionalGeneration"],
        hidden_size=3584,
        num_hidden_layers=28,
        intermediate_size=18944,
        num_attention_heads=28,
        num_key_value_heads=4,
        vocab_size=152064,
        max_position_embeddings=32768,
        torch_dtype="bfloat16",
        vision_config=SimpleNamespace(
            depth=32,
            hidden_size=1280,
            intermediate_size=3420,
            num_heads=16,
            hidden_act="silu",
            in_chans=3,
            patch_size=14,
            temporal_patch_size=2,
            spatial_merge_size=2,
            out_hidden_size=3584,
        ),
    )


def _read_only_session():
    session = MagicMock()
    result = MagicMock()
    result.all = MagicMock(return_value=[])
    result.first = MagicMock(return_value=None)
    session.exec = AsyncMock(return_value=result)
    return session


def _session_cm():
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=_read_only_session())
    cm.__aexit__ = AsyncMock(return_value=False)
    return cm


def _a40_worker():
    worker = linux_nvidia_12_A40_48gx2()
    worker.cluster_id = 1
    worker.status.cpu = CPUInfo(total=32)
    worker.status.pd_execution_features = [PD_FROZEN_BACKEND_FAMILY]
    return worker


def _frozen_role(params):
    return PDResolvedRole(
        backend=BackendEnum.VLLM.value,
        backend_family=BackendEnum.VLLM.value,
        backend_frameworks=["cuda"],
        backend_parameters=list(params),
        command_source="backend_default",
    )


def _epd_model(encoder_util: str = "0.25", *, bound: bool = False):
    encoder_params = [f"--gpu-memory-utilization={encoder_util}"]
    if bound:
        encoder_params.append("--tensor-parallel-size=1")
    roles = [
        RoleSpec(
            name="encoder",
            replicas=1,
            backend_parameters=encoder_params,
        ),
        RoleSpec(
            name="prefill",
            replicas=1,
            backend_parameters=["--gpu-memory-utilization=0.6"],
        ),
        RoleSpec(
            name="decode",
            replicas=1,
            backend_parameters=["--gpu-memory-utilization=0.6"],
        ),
        RoleSpec(name="router", replicas=1),
    ]
    model_cls = Model if bound else ModelSpec
    model = model_cls(
        name="qwen25-vl-epd",
        owner_principal_id=1,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="Qwen/Qwen2.5-VL-7B-Instruct",
        backend=BackendEnum.VLLM.value,
        categories=[CategoryEnum.LLM],
        disaggregation=DisaggregationSpec(mode=PDModeEnum.VLLM_NIXL, topology="epd"),
        roles=roles,
        distributed_inference_across_workers=False,
    )
    if bound:
        model.id = 1
        model.cluster_id = 1
        model._frozen_pd_engine_roles = {
            "encoder": _frozen_role(encoder_params),
            "prefill": _frozen_role(["--gpu-memory-utilization=0.6"]),
            "decode": _frozen_role(["--gpu-memory-utilization=0.6"]),
        }
    return model


def _epd_instances(model: Model):
    return [
        ModelInstance(
            id=idx,
            cluster_id=1,
            name=f"qwen25-vl-epd-{role}-0",
            model_id=model.id,
            model_name=model.name,
            group_id="g1",
            role=role,
            state=ModelInstanceStateEnum.ANALYZING,
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id=model.huggingface_repo_id,
        )
        for idx, role in enumerate(("encoder", "prefill", "decode"), start=1)
    ]


def test_projection_cache_key_separates_encoder_from_prefill_and_decode():
    model = _epd_model()
    for role in model.roles:
        role.backend_parameters = ["--gpu-memory-utilization=0.5"]
    cap = GroupCapacity.__new__(GroupCapacity)
    cap._projection_keys = {}
    cap._projected = {
        role: _RoleProjection(
            role_effective_model(model, role), False, backend_family=BackendEnum.VLLM
        )
        for role in ("encoder", "prefill", "decode")
    }
    assert cap._projection_cache_key("prefill") == cap._projection_cache_key("decode")
    assert cap._projection_cache_key("encoder") != cap._projection_cache_key("prefill")


@pytest.mark.parametrize(
    "kwargs,expected_tp1",
    [
        ({}, True),
        ({"role_params": ["--tp=2"]}, False),
        ({"role_params": ["--gpu-memory-utilization=0.25"]}, True),
        ({"role_gpu_selector": GPUSelector(gpus_per_replica=2)}, False),
        ({"role_gpu_selector": GPUSelector(gpu_ids=["0"])}, False),
        ({"role_run_command": "python -m vllm"}, False),
        (
            {
                "role_suppressions": RoleDefaultSuppressions(
                    backend_parameters=["--tensor-parallel-size"]
                )
            },
            False,
        ),
        ({"mode": PDModeEnum.SGLANG_NIXL, "family": BackendEnum.SGLANG}, False),
        ({"topology": "pd"}, False),
        ({"bound": True}, False),
    ],
)
def test_apply_default_vllm_encoder_parallelism(kwargs, expected_tp1):
    mode = kwargs.get("mode", PDModeEnum.VLLM_NIXL)
    topology = kwargs.get("topology", "epd")
    family = kwargs.get("family", BackendEnum.VLLM)
    bound = kwargs.get("bound", False)
    encoder = RoleSpec(
        name="encoder",
        replicas=1,
        backend_parameters=kwargs.get("role_params"),
        gpu_selector=kwargs.get("role_gpu_selector"),
        run_command=kwargs.get("role_run_command"),
        default_suppressions=kwargs.get("role_suppressions"),
    )
    model = ModelSpec(
        name="epd",
        owner_principal_id=1,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="Qwen/Qwen2.5-VL-7B-Instruct",
        backend=family.value,
        disaggregation=DisaggregationSpec(mode=mode, topology=topology),
        roles=[
            encoder,
            RoleSpec(name="prefill", replicas=1),
            RoleSpec(name="decode", replicas=1),
            RoleSpec(name="router", replicas=1),
        ],
    )
    if bound:
        model._frozen_pd_engine_roles = {"encoder": _frozen_role([])}
    projected = role_effective_model(model, "encoder")
    apply_default_vllm_encoder_parallelism(model, projected, "encoder", family)
    has_tp1 = "--tensor-parallel-size=1" in (projected.backend_parameters or [])
    assert has_tp1 is expected_tp1


@pytest.mark.asyncio
async def test_epd_preview_and_scheduler_agree_on_feasible_and_infeasible(monkeypatch):
    worker = _a40_worker()
    config = SimpleNamespace(huggingface_token=None, scheduler_validation=None)
    monkeypatch.setattr(
        calculator,
        "get_pretrained_config",
        MagicMock(return_value=_qwen25_vl_7b_config()),
    )
    monkeypatch.setattr(
        "gpustack.policies.utils.get_model_weight_size",
        lambda model, token=None: QWEN25_VL_7B_WEIGHT_BYTES,
    )
    monkeypatch.setattr(
        lookup_table,
        "try_read_safetensors_tensors",
        AsyncMock(return_value=(None, FileNotFoundError("no headers"))),
    )
    monkeypatch.setattr(
        group_schedule,
        "worker_port_snapshots",
        AsyncMock(
            return_value={
                worker.id: WorkerPortAvailability(
                    worker_id=worker.id,
                    generation=uuid4(),
                    port_range="40000-40100",
                )
            }
        ),
    )

    with (
        patch(
            "gpustack.policies.worker_filters.backend_framework_filter.async_session",
            side_effect=_session_cm,
        ),
        patch(
            "gpustack.scheduler.scheduler.Cluster.one_by_id",
            AsyncMock(return_value=None),
        ),
    ):
        preview = await evaluator.evaluate_group(
            config,
            _read_only_session(),
            _epd_model("0.25", bound=False),
            [worker],
            [],
            cluster_id=1,
            resource_view=ResourceView([]),
            backend_families={BackendEnum.VLLM.value: BackendEnum.VLLM.value},
        )
        bound = _epd_model("0.25", bound=True)
        instances = _epd_instances(bound)
        placed, msgs = await schedule_group(
            _read_only_session(),
            config,
            bound,
            [worker],
            instances,
            instances,
            backend_families={BackendEnum.VLLM.value: BackendEnum.VLLM.value},
        )

        assert preview.total is not None, preview.messages
        assert placed is not None, msgs
        enc_preview = preview.candidates_by_role["encoder"][0]
        enc_placed = placed[instances[0].id]
        assert len(enc_preview.gpu_indexes) == 1
        assert len(enc_placed.gpu_indexes) == 1
        assert (
            enc_preview.computed_resource_claim.vram
            == enc_placed.computed_resource_claim.vram
        )
        enc_vram = sum(enc_preview.computed_resource_claim.vram.values())
        assert 11.5 * GIB <= enc_vram <= 12.5 * GIB
        assert enc_preview.estimated_vram_claim == enc_placed.estimated_vram_claim
        assert 1.8 * GIB <= enc_preview.estimated_vram_claim <= 2.3 * GIB
        assert 68 * GIB <= preview.total.vram <= 71 * GIB

        infeasible_preview = await evaluator.evaluate_group(
            config,
            _read_only_session(),
            _epd_model("0.01", bound=False),
            [worker],
            [],
            cluster_id=1,
            resource_view=ResourceView([]),
            backend_families={BackendEnum.VLLM.value: BackendEnum.VLLM.value},
        )
        infeasible_bound = _epd_model("0.01", bound=True)
        infeasible_instances = _epd_instances(infeasible_bound)
        infeasible_placed, _ = await schedule_group(
            _read_only_session(),
            config,
            infeasible_bound,
            [worker],
            infeasible_instances,
            infeasible_instances,
            backend_families={BackendEnum.VLLM.value: BackendEnum.VLLM.value},
        )
        assert infeasible_preview.total is None
        assert infeasible_placed is None
        encoder_demands = [d for d in infeasible_preview.demands if d.role == "encoder"]
        assert encoder_demands
        assert encoder_demands[0].placeable == 0


@pytest.mark.asyncio
async def test_collect_role_context_length_entries_skips_encoder(monkeypatch):
    model = _epd_model("0.25", bound=False)
    monkeypatch.setattr(
        evaluator,
        "_load_launch_template",
        AsyncMock(return_value=SimpleNamespace(run_command="vllm serve")),
    )
    monkeypatch.setattr(
        evaluator,
        "_render_launch_args",
        lambda _t, effective, _c: (list(effective.backend_parameters or []), True),
    )
    monkeypatch.setattr(
        evaluator, "is_context_length_applicable", lambda *a, **kw: True
    )
    monkeypatch.setattr(
        evaluator, "has_explicit_context_length", lambda *a, **kw: False
    )

    param_name, entries, any_explicit = (
        await evaluator._collect_role_context_length_entries(
            model,
            candidates_by_role=None,
            backend_families={BackendEnum.VLLM.value: BackendEnum.VLLM.value},
            session=None,
        )
    )
    assert param_name == "max-model-len"
    assert not any_explicit
    assert [entry[0]._role_name for entry in entries] == ["prefill", "decode"]

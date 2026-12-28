import argparse
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from sqlalchemy.dialects import mysql, postgresql

from gpustack.cmd.start import parse_args, setup_start_cmd
from gpustack.config.config import Config
from gpustack.routes.auth import get_auth_config
from gpustack.schemas.models import (
    Model,
    ModelCreate,
    ModelInstance,
    ModelInstancePublic,
    ModelInstanceUpdate,
    ModelUpdate,
    RoleSpec,
    role_effective_model,
)
from gpustack.utils.config import WHITELIST_CONFIG_FIELDS
from gpustack.validation.scheduler import (
    EngineValidation,
    preserve_validation_preferences,
    validation_mode,
)


def _model(**changes):
    changes.setdefault("backend", "vLLM")
    return ModelCreate(
        name="model", source="huggingface", huggingface_repo_id="org/model", **changes
    )


@pytest.mark.parametrize(
    "yaml_value,env,cli,expected",
    [
        (None, None, [], None),
        ("''", None, [], None),
        ("'  '", None, [], None),
        ("strict", "", [], "strict"),
        ("warn", " \t ", [], "warn"),
        ("strict", "warn", [], "warn"),
        ("strict", " warn ", [], "warn"),
        ("' strict '", None, [], "strict"),
        ("warn", "strict", ["--scheduler-validation=warn"], "warn"),
        (None, "off", [], "invalid"),
        ("off", None, [], "invalid"),
    ],
)
@pytest.mark.asyncio
async def test_server_config_and_public_mandate(
    tmp_path, monkeypatch, yaml_value, env, cli, expected
):
    monkeypatch.delenv("GPUSTACK_SCHEDULER_VALIDATION", raising=False)
    if env is not None:
        monkeypatch.setenv("GPUSTACK_SCHEDULER_VALIDATION", env)
    monkeypatch.setattr("gpustack.cmd.start.set_global_config", lambda config: None)
    parser = argparse.ArgumentParser()
    setup_start_cmd(parser.add_subparsers(dest="command"))
    options = ["start", "--data-dir", str(tmp_path / "data"), *cli]
    if yaml_value is not None:
        path = tmp_path / "config.yaml"
        path.write_text(f"scheduler_validation: {yaml_value}\n")
        options.extend(["--config-file", str(path)])
    args = parser.parse_args(options)
    if expected == "invalid":
        with pytest.raises(Exception, match="scheduler_validation"):
            parse_args(args)
        return
    cfg = parse_args(args)
    assert cfg.scheduler_validation == expected
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(server_config=cfg))
    )
    assert (await get_auth_config(request, None))["scheduler_validation"] == expected
    assert "scheduler_validation" not in WHITELIST_CONFIG_FIELDS


def test_invalid_policy_cannot_disable_validation(tmp_path):
    with pytest.raises(ValidationError):
        Config(data_dir=str(tmp_path), scheduler_validation="off")
    with pytest.raises(ValidationError):
        _model(scheduler_validation="default")
    with pytest.raises(ValidationError):
        RoleSpec(name="decode", scheduler_validation=True)


@pytest.mark.parametrize("mandate", ["warn", "strict"])
def test_server_override_preserves_hidden_values_and_restores_role_inheritance(
    config, monkeypatch, mandate
):
    stored = Model.model_validate(
        _model(
            scheduler_validation="warn",
            roles=[
                RoleSpec(name="prefill", scheduler_validation="strict"),
                RoleSpec(name="decode"),
            ],
        )
    )
    monkeypatch.setattr(config, "scheduler_validation", mandate)
    create = _model(
        scheduler_validation="warn",
        roles=[RoleSpec(name="decode", scheduler_validation="strict")],
    )
    preserve_validation_preferences(create)
    assert create.scheduler_validation is create.roles[0].scheduler_validation is None
    update = ModelUpdate.model_validate(
        {
            **stored.model_dump(),
            "scheduler_validation": None,
            "roles": [
                {"name": "decode", "scheduler_validation": "strict"},
                {"name": "prefill"},
            ],
        }
    )
    preserve_validation_preferences(update, stored)
    assert update.scheduler_validation == "warn"
    assert [role.scheduler_validation for role in update.roles] == [None, "strict"]
    assert [
        validation_mode(role_effective_model(update, name))
        for name in ("decode", "prefill")
    ] == [mandate, mandate]
    monkeypatch.setattr(config, "scheduler_validation", None)
    assert validation_mode(role_effective_model(update, "decode")) == "warn"
    assert validation_mode(role_effective_model(update, "prefill")) == "strict"
    assert validation_mode(_model()) == "strict"


def test_role_omission_preserves_preference_and_null_resets_it():
    model = _model(roles=[RoleSpec(name="prefill", scheduler_validation="warn")])
    for submitted, expected in [({}, "warn"), ({"scheduler_validation": None}, None)]:
        update = _model(roles=[RoleSpec(name="prefill", **submitted)])
        preserve_validation_preferences(update, model)
        assert update.roles[0].scheduler_validation == expected
    update = _model(scheduler_validation="warn")
    preserve_validation_preferences(update, model, worker=True)
    assert update.scheduler_validation is None


@pytest.mark.parametrize("dialect", [postgresql.dialect(), mysql.dialect()])
def test_placement_decision_round_trip_and_old_instances(dialect):
    column = ModelInstance.__table__.c.scheduler_validation_result.type
    load = column.result_processor(dialect, None)
    assert load(None) is None
    result = EngineValidation(mode="warn", warnings=["rule"])
    assert load(column.bind_processor(dialect)(result)) == result
    assert "scheduler_validation_result" not in ModelInstanceUpdate.model_fields
    assert (
        ModelInstancePublic.model_fields["scheduler_validation_result"].default is None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("mandate", [None, "strict", "warn"])
async def test_create_persists_only_editable_preferences(config, monkeypatch, mandate):
    from unittest.mock import AsyncMock
    from gpustack.routes import models

    monkeypatch.setattr(config, "scheduler_validation", mandate)
    model = _model(
        scheduler_validation="warn",
        roles=[RoleSpec(name="prefill", scheduler_validation="strict")],
    )
    save = AsyncMock(return_value=Model.model_validate(model))
    monkeypatch.setattr(Model, "create", save)
    monkeypatch.setattr(models, "append_revision", AsyncMock())
    await models._persist_model_create(None, model, 1)
    payload = save.await_args.kwargs["source"]
    assert payload["scheduler_validation"] == ("warn" if mandate is None else None)
    assert payload["roles"][0]["scheduler_validation"] == (
        "strict" if mandate is None else None
    )


def test_role_preference_in_sparse_preview_and_legacy_digest():
    from gpustack.validation.pd.common import effective_model_spec
    from gpustack.server.model_revisions import deployment_spec, execution_spec

    stored = Model.model_validate(
        _model(roles=[RoleSpec(name="decode", scheduler_validation="warn")])
    )
    update = _model(roles=[RoleSpec(name="decode")])
    effective = effective_model_spec(update, stored)
    assert effective.roles[0].scheduler_validation == "warn"
    assert "scheduler_validation" not in update.roles[0].model_fields_set
    current = deployment_spec(stored)
    legacy = {k: v for k, v in current.items() if k != "scheduler_validation"}
    legacy["roles"] = [
        {k: v for k, v in r.items() if k != "scheduler_validation"}
        for r in current["roles"]
    ]
    assert execution_spec(legacy) == execution_spec(current)


@pytest.mark.asyncio
@pytest.mark.parametrize("world_size", [3, 6])
async def test_mindie_fixed_width_placement_and_launch_share_policy(
    config, monkeypatch, world_size
):
    from unittest.mock import AsyncMock
    from gpustack.policies.resource_view import ResourceView
    from gpustack.policies.candidate_selectors import AscendMindIEResourceFitSelector
    from gpustack.scheduler.scheduler import model_gpus_per_replica
    from gpustack.worker.backends.ascend_mindie import AscendMindIEServer
    from tests.fixtures.workers.fixtures import (
        linux_ascend_1_910b_64gx8,
        linux_ascend_2_910b_64gx8,
    )

    model = Model.model_validate(
        _model(
            backend="MindIE",
            backend_parameters=[f"--tensor-parallel-size={world_size}"],
            distributed_inference_across_workers=True,
            scheduler_validation="warn",
            env={"GPUSTACK_MODEL_VRAM_CLAIM": str(1024**3)},
        )
    )
    monkeypatch.setattr(
        "gpustack.policies.candidate_selectors.base_candidate_selector.get_pretrained_config_with_workers",
        AsyncMock(
            return_value=SimpleNamespace(
                architectures=["LlamaForCausalLM"],
                num_attention_heads=16,
                moe_intermediate_size=2048,
                vocab_size=32000,
                head_dim=128,
                num_hidden_layers=2,
            )
        ),
    )
    assert model_gpus_per_replica(model) == world_size
    selector = AscendMindIEResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )
    workers = [linux_ascend_1_910b_64gx8(return_device=3)]
    if world_size == 6:
        workers.append(linux_ascend_2_910b_64gx8(return_device=3))
    candidates = await selector.select_candidates(workers)
    assert candidates, selector.get_messages()
    candidate = candidates[0]
    assert [
        len(member.gpu_indexes)
        for member in [candidate, *(candidate.subordinate_workers or [])]
    ] == [3] * (world_size // 3)
    messages = candidate.validation_warnings
    assert any("power of 2" in message for message in messages)
    assert any("attention heads (16)" in message for message in messages)
    assert any("MoE intermediate size (2048)" in message for message in messages)
    assert any("vocabulary size (32000)" in message for message in messages)
    assert len(messages) == len(set(messages))
    server = AscendMindIEServer.__new__(AscendMindIEServer)
    server._model_instance = SimpleNamespace(
        name="mindie",
        scheduler_validation_result=EngineValidation(mode="warn", warnings=messages),
    )
    server._get_selected_gpu_devices = lambda: []
    params, _, _ = server._prepare_backend_parameters(
        3, world_size, 8192, model.backend_parameters, {}
    )
    assert (
        params.tensor_parallel_size,
        params.local_world_size,
        params.world_size,
    ) == (world_size, 3, world_size)

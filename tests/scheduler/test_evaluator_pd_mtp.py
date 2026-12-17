"""Advisory checks for speculative decoding across prefill and decode."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.scheduler import evaluator
from gpustack.schemas.model_evaluations import ModelSpec
from gpustack.schemas.models import (
    DisaggregationSpec,
    ExtendedKVCacheConfig,
    RoleSpec,
    SpeculativeConfig,
)

QWEN_GDN = {
    "text_config": {
        "model_type": "qwen3_5_text",
        "layer_types": ["linear_attention", "full_attention"],
    }
}


def _model(mode="vllm-nixl", **source):
    if not source:
        source = dict(source="huggingface", huggingface_repo_id="org/model")
    return ModelSpec(
        **source,
        backend="vLLM",
        disaggregation=DisaggregationSpec(mode=mode),
        roles=[RoleSpec(name=name) for name in ("prefill", "decode", "router")],
    )


@pytest.fixture
def fetch(monkeypatch):
    read_config = AsyncMock(return_value=QWEN_GDN)
    monkeypatch.setattr(evaluator, "get_pretrained_config_with_workers", read_config)
    return read_config


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["vllm-nixl", "vllm-mooncake"])
@pytest.mark.parametrize("index", [0, 1])
async def test_one_sided_mtp_warns_during_evaluation(monkeypatch, fetch, mode, index):
    model = _model(mode)
    model.roles[0].worker_selector = {"role": "prefill"}
    role = model.roles[index]
    role.speculative_config = SpeculativeConfig(enabled=True, algorithm="mtp")
    monkeypatch.setattr(evaluator, "is_repo_cached", lambda *_: True)
    monkeypatch.setattr(evaluator.scheduler, "evaluate_pretrained_config", AsyncMock())
    result = await evaluator.evaluate_model(
        None, None, model, [], [], defaults_applied=False, backend_families={}
    )

    assert not result.compatible
    assert not result.error
    assert result.resource_claim_by_cluster_id is None
    (message,) = result.compatibility_messages
    assert mode in message and role.name in message
    assert "MTP" in message and "KV transfer" in message
    assert "both roles" in message
    fetch.assert_awaited_once()
    assert fetch.await_args.args[0].worker_selector == {"role": "prefill"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "parameters",
    [
        ["--speculative-config", '{"method":"mtp"}'],
        ['--speculative-config={"method":"mtp"}'],
        ["--speculative-config.method=mtp"],
        ["--speculative_config.method", "mtp"],
        ['--speculative-config={"method":"deepseek_mtp"}'],
        ["--speculative-config.method=qwen3_5_mtp"],
        ["--speculative-config.method", "qwen3_next_mtp"],
    ],
)
async def test_inherited_cli_mtp_with_cleared_decode_parameters(fetch, parameters):
    model = _model()
    model.backend_parameters = parameters
    model.roles[1].backend_parameters = []
    fetch.return_value = {"layer_types": ["linear_attention"]}
    compatible, messages = await evaluator.evaluate_hybrid_model_kv_cache(
        None, model, []
    )
    assert not compatible
    assert "prefill" in messages[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["vllm-nixl", "vllm-mooncake"])
@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("inherited", [False, True])
async def test_enabled_without_algorithm_emits_no_speculative_object(
    fetch, mode, index, inherited
):
    model = _model(mode)
    model.roles[index].speculative_config = SpeculativeConfig(
        enabled=True, algorithm="mtp"
    )
    if inherited:
        model.speculative_config = SpeculativeConfig(enabled=True)
    else:
        model.roles[1 - index].speculative_config = SpeculativeConfig(
            enabled=True, algorithm=None
        )

    compatible, messages = await evaluator.evaluate_hybrid_model_kv_cache(
        None, model, []
    )
    assert not compatible
    assert model.roles[index].name in messages[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["vllm-nixl", "vllm-mooncake"])
@pytest.mark.parametrize("algorithm", ["eagle3", "ngram"])
@pytest.mark.parametrize("index", [0, 1])
async def test_mtp_with_another_speculative_method(fetch, mode, algorithm, index):
    model = _model(mode)
    model.speculative_config = SpeculativeConfig(enabled=True, algorithm="mtp")
    model.roles[1 - index].speculative_config = SpeculativeConfig(
        enabled=True, algorithm=algorithm
    )
    compatible, messages = await evaluator.evaluate_hybrid_model_kv_cache(
        None, model, []
    )
    if mode == "vllm-nixl":
        assert not compatible
        assert model.roles[index].name in messages[0]
    else:
        assert (compatible, messages) == (True, [])
        fetch.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["role", "inherited", "inline", "separate"])
@pytest.mark.parametrize("flag", ["--speculative-config", "--speculative_config"])
@pytest.mark.parametrize("peer_mtp", [False, True])
async def test_mixed_object_and_dotted_settings_are_ambiguous(
    fetch, source, flag, peer_mtp
):
    model = _model()
    prefill, decode = model.roles[:2]
    decode.speculative_config = SpeculativeConfig(enabled=peer_mtp, algorithm="mtp")
    config = SpeculativeConfig(enabled=True, algorithm="ngram")
    dotted = [f"{flag}.method=mtp"]
    prefill.backend_parameters = dotted
    if source == "role":
        prefill.speculative_config = config
    elif source == "inherited":
        model.speculative_config = config
    elif source == "inline":
        prefill.backend_parameters = [f'{flag}={{"method":"ngram"}}', *dotted]
    else:
        prefill.backend_parameters = [*dotted, flag, '{"method":"ngram"}']
    assert await evaluator.evaluate_hybrid_model_kv_cache(None, model, []) == (True, [])
    fetch.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode,config",
    [
        ("vllm-nixl", None),
        ("vllm-nixl", {"layer_types": ["full_attention"]}),
        ("vllm-mooncake", {"model_type": "lfm2", "layer_types": ["conv"]}),
    ],
)
async def test_mtp_warning_requires_known_model_metadata(fetch, mode, config):
    model = _model(mode)
    model.roles[0].speculative_config = SpeculativeConfig(enabled=True, algorithm="mtp")
    fetch.return_value = config
    assert await evaluator.evaluate_hybrid_model_kv_cache(None, model, []) == (True, [])
    fetch.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["vllm-nixl", "vllm-mooncake"])
@pytest.mark.parametrize(
    "override",
    [
        {"backend_parameters": ['--speculative-config={"model":"draft"}']},
        {"backend_parameters": ['--hf_overrides={"layer_types":["full_attention"]}']},
        {"backend_parameters": ['--hf-overrides.layer_types=["full_attention"]']},
        {"backend_parameters": ["--kv-transfer-config.kv_connector=CustomConnector"]},
        {"backend_parameters": ["--config", "runtime.yaml"]},
        {"backend_version": "0.33.0-custom"},
        {"image_name": "custom/image"},
        {"run_command": "vllm serve"},
    ],
)
async def test_user_managed_launch_is_unverified(fetch, mode, override):
    model = _model(mode)
    model.roles[0].speculative_config = SpeculativeConfig(enabled=True, algorithm="mtp")
    model.roles[1] = RoleSpec(name="decode", **override)
    assert await evaluator.evaluate_hybrid_model_kv_cache(None, model, []) == (True, [])
    fetch.assert_not_awaited()


@pytest.mark.asyncio
async def test_explicitly_disabled_role_does_not_inject_an_object(fetch):
    model = _model()
    model.speculative_config = SpeculativeConfig(enabled=True, algorithm="ngram")
    model.roles[0].speculative_config = SpeculativeConfig(enabled=False)
    model.roles[0].backend_parameters = ["--speculative-config.method=mtp"]
    compatible, messages = await evaluator.evaluate_hybrid_model_kv_cache(
        None, model, []
    )
    assert not compatible
    assert "prefill" in messages[0]


@pytest.mark.asyncio
async def test_mtp_change_invalidates_cached_warning(monkeypatch, fetch):
    model = _model()
    model.speculative_config = SpeculativeConfig(
        enabled=True, algorithm="mtp", num_draft_tokens=4
    )
    model.roles[0].speculative_config = SpeculativeConfig(enabled=False)
    monkeypatch.setattr(evaluator, "evaluate_cache", {})
    monkeypatch.setattr(evaluator, "cache_instances_in", AsyncMock(return_value=[]))
    monkeypatch.setattr(evaluator, "set_default_spec", AsyncMock(return_value=False))
    monkeypatch.setattr(evaluator, "is_repo_cached", lambda *_: True)
    monkeypatch.setattr(evaluator.scheduler, "evaluate_pretrained_config", AsyncMock())

    async def evaluate():
        return await evaluator.evaluate_model_with_cache(None, None, model, [], [])

    first = await evaluate()
    assert "decode" in first.compatibility_messages[0]
    assert await evaluate() == first
    model.roles[0].speculative_config = SpeculativeConfig(
        enabled=True, algorithm="mtp", num_draft_tokens=1
    )
    updated = await evaluate()
    assert updated.compatibility_messages == [
        "Unable to find a schedulable worker for the model."
    ]
    fetch.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["vllm-nixl", "vllm-mooncake", "custom"])
async def test_symmetric_or_unmanaged_pair_skips_metadata_lookup(fetch, mode):
    model = _model(mode)
    assert await evaluator.evaluate_hybrid_model_kv_cache(None, model, []) == (True, [])
    if mode == "custom":
        model.roles[0].speculative_config = SpeculativeConfig(
            enabled=True, algorithm="mtp"
        )
    else:
        model.speculative_config = SpeculativeConfig(enabled=True, algorithm="mtp")
    assert await evaluator.evaluate_hybrid_model_kv_cache(None, model, []) == (True, [])
    fetch.assert_not_awaited()


@pytest.mark.asyncio
async def test_unreadable_or_skipped_metadata_does_not_warn(fetch):
    model = _model()
    model.roles[1].speculative_config = SpeculativeConfig(enabled=True, algorithm="mtp")
    fetch.side_effect = ValueError("offline")
    assert await evaluator.evaluate_hybrid_model_kv_cache(None, model, []) == (True, [])
    model.env = {"GPUSTACK_SKIP_MODEL_EVALUATION": "1"}
    assert await evaluator.evaluate_hybrid_model_kv_cache(None, model, []) == (True, [])
    fetch.assert_awaited_once()


@pytest.mark.asyncio
async def test_cache_and_mtp_warnings_share_metadata(fetch):
    model = _model(source="local_path", local_path="/models/qwen")
    model.backend_version = "0.33.0"
    prefill, decode = model.roles[:2]
    prefill.worker_selector = {"role": "prefill"}
    decode.worker_selector = {"role": "decode"}
    prefill.extended_kv_cache = ExtendedKVCacheConfig(
        enabled=True, mode="shared", cache_service_id=9
    )
    decode.speculative_config = SpeculativeConfig(enabled=True, algorithm="mtp")

    async def read_metadata(spec, **kwargs):
        if spec.worker_selector == prefill.worker_selector:
            raise ValueError("config.json is only available on the decode worker")
        return QWEN_GDN

    fetch.side_effect = read_metadata
    service = SimpleNamespace(id=9, name="cache", provider_name="LMCache", config=None)
    compatible, messages = await evaluator.evaluate_hybrid_model_kv_cache(
        None, model, [], service
    )
    assert not compatible
    assert len(messages) == 2
    assert evaluator.LMCACHE_HYBRID_SERVICE_NOTE in messages[0]
    assert "MTP" in messages[1]
    fetch.assert_awaited_once()

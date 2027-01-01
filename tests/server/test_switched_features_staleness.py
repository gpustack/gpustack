"""A feature that is off starts the engine that one which is not set starts.

``extended_kv_cache`` and ``speculative_config`` have a switch of their own. A
form that shows them writes them as off where nothing was stored, and that must
not read as a change of the deployment. Digests cannot be read back, so those
that running members carry from before both were alike are kept here as they
were recorded.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gpustack.schemas.models import (
    BackendEnum,
    ExtendedKVCacheConfig,
    Model,
    ModelInstance,
    RoleSpec,
    SourceEnum,
    SpeculativeConfig,
    switched_settings,
)
from gpustack.server import controllers
from gpustack.server.replicas import sleep_reconcile
from gpustack.server.controllers import model_members_stale, model_spec_digest
from gpustack.server.model_revisions import deployment_spec, execution_spec

CACHE_OFF = {"enabled": False}
CACHE_OFF_WITH_REST = {"enabled": False, "chunk_size": 512, "ram_size": 8}
CACHE_ON = {"enabled": True, "ram_size": 8}
SPECULATIVE_OFF = {"enabled": False}
SPECULATIVE_FORM = {
    "enabled": False,
    "num_draft_tokens": 4,
    "ngram_min_match_length": 1,
    "ngram_max_match_length": 10,
}
SPECULATIVE_ON = {"enabled": True, "algorithm": "ngram", "num_draft_tokens": 4}

# (extended_kv_cache, speculative_config) by name.
SETTINGS = {
    "unset": (None, None),
    "off": (CACHE_OFF, SPECULATIVE_OFF),
    "form": (CACHE_OFF, SPECULATIVE_FORM),
    "off with rest": (CACHE_OFF_WITH_REST, SPECULATIVE_FORM),
    "cache on": (CACHE_ON, None),
    "both on": (CACHE_ON, SPECULATIVE_ON),
}
ALIKE = ("unset", "off", "form")
# What Servers recorded that told a feature that is off from one that is not set.
RECORDED = {
    ("unset", False): "sha1:aee3f19965533db6b8df36ef51c2bf3b5cacf2f9",
    ("unset", True): "sha1:34249fe58a71c1b9c90ad169027f376f0aa22a53",
    ("off", False): "sha1:d0220c631517ada3cc8f0d1b22c619e9b110dadd",
    ("off", True): "sha1:4825a8ac2c4d214426cd06e1c0ab1ea230297e59",
    ("form", False): "sha1:db6a5a0bffc98208ee585c486032857a30f199a5",
    ("form", True): "sha1:c678f082564bb744e2b85f628d00c99ce0c1bdc3",
    ("off with rest", False): "sha1:6ab2bfefc12fc079a8aaa03d95f5b39c4bf10731",
    ("off with rest", True): "sha1:1faa1f44cc2d56779c4fd4dbb7eb9fe0a9cb0649",
    ("cache on", False): "sha1:2d36e0e016a3f9ac5a0dd934f6b6667da217c43c",
    ("cache on", True): "sha1:2ba489f8b7da3b819ce9d97a8d7bf7e72d0884a5",
    ("both on", False): "sha1:9b80d08f49515ccac68366875f4aa4435681784c",
    ("both on", True): "sha1:b420744c81f296263d3b10fd83f077df46eb04a4",
}
# The same where the prefill role alone has its cache switched off.
RECORDED_ROLE_OFF = {
    "unset": "sha1:228073ce8d8bb664d5d9480ca43cbe43f9dc9700",
    "cache on": "sha1:a48da77d1ce6796b6170c318e3728bb7df0e40ee",
}


def _model(settings="unset", grouped=False, role=None, **fields) -> Model:
    cache, speculative = SETTINGS[settings]
    roles = [
        RoleSpec(name="prefill", replicas=1, extended_kv_cache=role),
        RoleSpec(name="decode", replicas=1),
    ]
    fields = {"extended_kv_cache": cache, "speculative_config": speculative, **fields}
    for name, kind in (
        ("extended_kv_cache", ExtendedKVCacheConfig),
        ("speculative_config", SpeculativeConfig),
    ):
        fields[name] = kind(**fields[name]) if fields[name] is not None else None
    return Model(
        id=1,
        name="m",
        replicas=1,
        ready_replicas=0,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/repo",
        backend=BackendEnum.VLLM,
        roles=roles if grouped else None,
        **fields,
    )


def _instance(digest, **fields) -> ModelInstance:
    return ModelInstance(
        id=1, name="i", model_id=1, model_name="m", spec_digest=digest, **fields
    )


@pytest.fixture(autouse=True)
def no_instance_types():
    with patch.object(
        controllers.GPUInstanceType, "all_by_fields", AsyncMock(return_value=[])
    ):
        yield


def _pass():
    session = MagicMock()
    session.info = {}
    return session


async def _stale(model, digest, **fields):
    return await model_members_stale(_pass(), model, [_instance(digest, **fields)])


@pytest.mark.asyncio
@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("before", [*ALIKE, "off with rest"])
@pytest.mark.parametrize("after", [*ALIKE, "off with rest"])
async def test_switched_off_and_not_set_are_one_configuration(before, after, grouped):
    digest = await model_spec_digest(_pass(), _model(before, grouped))

    assert await model_spec_digest(_pass(), _model(after, grouped)) == digest
    assert await _stale(_model(after, grouped), digest) is False


@pytest.mark.asyncio
@pytest.mark.parametrize("name,grouped", list(RECORDED))
async def test_an_upgrade_makes_no_running_member_stale(name, grouped):
    """Nobody edited anything: the deployment is still written as it was."""
    assert await _stale(_model(name, grouped), RECORDED[name, grouped]) is False


@pytest.mark.asyncio
@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("before", ALIKE)
@pytest.mark.parametrize("after", ALIKE)
async def test_a_member_from_before_the_upgrade_survives_the_form(
    before, after, grouped
):
    assert await _stale(_model(after, grouped), RECORDED[before, grouped]) is False


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["unset", "cache on", "both on"])
@pytest.mark.parametrize("grouped", [False, True])
async def test_digests_of_what_is_unset_or_on_stay_the_same(name, grouped):
    digest = await model_spec_digest(_pass(), _model(name, grouped))

    assert digest == RECORDED[name, grouped]


@pytest.mark.asyncio
@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize(
    "before,after,fields",
    [
        *((name, "cache on", {}) for name in (*ALIKE, "off with rest")),
        *((name, "both on", {}) for name in (*ALIKE, "off with rest", "cache on")),
        *((name, after, {}) for name in ("cache on", "both on") for after in ALIKE),
        ("both on", "cache on", {}),
        ("cache on", "cache on", {"extended_kv_cache": {**CACHE_ON, "ram_size": 9}}),
        *((name, name, {"env": {"A": "1"}}) for name in SETTINGS),
    ],
)
async def test_a_real_change_is_still_seen(before, after, fields, grouped):
    after = _model(after, grouped, **fields)
    current = await model_spec_digest(_pass(), _model(before, grouped))
    for digest in (current, RECORDED[before, grouped]):
        assert await _stale(after, digest) is True


@pytest.mark.asyncio
async def test_the_detected_version_is_excused_for_older_members_as_well():
    """Both exemptions at once: the form was saved, and the version recorded."""
    unpinned = RECORDED["unset", False]

    pinned = _model("form", backend_version="0.10.0")

    assert await _stale(pinned, unpinned, backend_version="0.10.0") is False
    assert await _stale(pinned, unpinned, backend_version="0.9.0") is True


@pytest.mark.asyncio
async def test_a_role_switches_off_what_the_deployment_has_on():
    """None takes over the deployment's setting, so off is a statement there."""
    inherits = await model_spec_digest(_pass(), _model("cache on", True))
    declines = await model_spec_digest(_pass(), _model("cache on", True, CACHE_OFF))
    with_rest = _model("cache on", True, CACHE_OFF_WITH_REST)

    assert inherits != declines
    assert await model_spec_digest(_pass(), with_rest) == declines

    # With nothing to decline, both are the same.
    nothing = await model_spec_digest(_pass(), _model("unset", True))
    assert await _stale(_model("unset", True, CACHE_OFF), nothing) is False


@pytest.mark.asyncio
async def test_a_role_of_an_older_group_stays_current():
    for name, digest in RECORDED_ROLE_OFF.items():
        assert await _stale(_model(name, True, CACHE_OFF), digest) is False


@pytest.mark.asyncio
@pytest.mark.parametrize("recorded", ["unset", "off", "form"])
async def test_a_kept_engine_still_counts_as_the_current_one(recorded):
    """Scaling to zero keeps an engine only if a new one would be the same."""
    launch = await sleep_reconcile._launch_spec(_pass(), _model())
    mark = {**launch, "spec": RECORDED[recorded, False]}
    instance = _instance(None, adapter_state={sleep_reconcile._SLEEP_ADAPTER: mark})

    for name in ALIKE:
        assert await sleep_reconcile._runs_current_spec(_pass(), _model(name), instance)
    assert not await sleep_reconcile._runs_current_spec(
        _pass(), _model("cache on"), instance
    )


def _saved(settings="unset", role=None):
    return execution_spec(deployment_spec(_model(settings, True, role)))


def test_revisions_that_start_the_same_group_are_equal():
    for name in (*ALIKE, "off with rest"):
        assert _saved(name) == _saved()
    assert _saved(role=CACHE_OFF) == _saved()
    # Saved before the cache had modes.
    spec = deployment_spec(_model("cache on", True))
    spec["extended_kv_cache"].pop("mode")
    assert execution_spec(spec) == _saved("cache on")


def test_revisions_that_start_another_group_differ():
    specs = [
        _saved(),
        _saved("cache on"),
        _saved("both on"),
        _saved("cache on", CACHE_OFF),
        _saved(role=CACHE_ON),
    ]
    for i, spec in enumerate(specs):
        assert spec not in specs[:i]


@pytest.mark.asyncio
async def test_a_group_bound_to_a_revision_survives_the_form(monkeypatch):
    from gpustack.server.pd import runtime

    def revision(id, settings):
        return SimpleNamespace(
            id=id, plan={"mode": "x"}, spec=deployment_spec(_model(settings, True))
        )

    members = [_instance("sha1:any", pd_revision_id=1)]
    running = AsyncMock(return_value=revision(1, "unset"))
    monkeypatch.setattr(runtime, "model_revision_by_id", running)
    for name, expected in (("form", False), ("cache on", True)):
        latest = AsyncMock(return_value=revision(2, name))
        monkeypatch.setattr(runtime, "latest_revision", latest)
        model = _model(name, True)
        assert await model_members_stale(_pass(), model, members) is expected


def test_only_what_reaches_the_engine_counts():
    assert switched_settings("speculative_config", None) is None
    assert switched_settings("speculative_config", SPECULATIVE_FORM) is None
    assert switched_settings("extended_kv_cache", {"enabled": True}) == {
        "enabled": True,
        "mode": "local",
    }

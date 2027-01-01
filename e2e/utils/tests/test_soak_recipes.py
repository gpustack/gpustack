"""Unit tests for soak target and recipe resolution."""

import json

import pytest

from e2e.utils.config import load_config
from e2e.utils.soak_recipes import (
    MIX_VERSION,
    SOAK_ENV_VARS,
    SoakTargetSpec,
    apply_global_cli_overrides,
    deployment_fingerprint,
    describe_deployment,
    filter_soak_targets,
    find_colocated_models,
    find_stale_env_overrides,
    lookup_route,
    resolve_soak_targets,
    safe_filename,
    write_resolved,
)


def _clear_soak_env(monkeypatch):
    for name in SOAK_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def _raw_soak(**extra) -> dict:
    """A small two-recipe, two-target section shaped like the plan's example."""
    raw = {
        "deployment": {"mode": "existing"},
        "duration": "5h",
        "concurrency": 8,
        "benchmark": {"enabled": True, "concurrency": 2, "input_tokens": 1024},
        "recipes": [
            {
                "name": "small",
                "settings": {
                    "concurrency": 16,
                    "load": {"profile": "overload_recovery", "overload_multiplier": 3},
                    "benchmark": {"concurrency": 4},
                },
            },
            {
                "name": "large",
                "settings": {
                    "concurrency": 4,
                    "load": {"profile": "step", "step_floor": 0.25},
                },
            },
        ],
        "targets": [
            {"name": "qwen3-0.6b", "recipe": "small", "overrides": {"concurrency": 24}},
            {"name": "qwen3-32b", "recipe": "large"},
        ],
    }
    raw.update(extra)
    return raw


def test_layered_merge_priority_and_deep_merge():
    specs = {spec.name: spec for spec in resolve_soak_targets(_raw_soak())}

    small, large = specs["qwen3-0.6b"], specs["qwen3-32b"]
    # overrides > recipe > common defaults
    assert small.soak.concurrency == 24
    assert large.soak.concurrency == 4
    # a common default survives where no layer names the field
    assert small.soak.duration == "5h"
    # nested sections merge key by key, not wholesale
    assert small.soak.benchmark.concurrency == 4
    assert small.soak.benchmark.input_tokens == 1024
    assert small.soak.load.profile == "overload_recovery"
    # each target carries its own deployment attachment
    assert small.soak.deployment.mode == "existing"
    assert small.soak.deployment.name == "qwen3-0.6b"
    assert large.soak.deployment.name == "qwen3-32b"


def test_lists_replace_rather_than_merge():
    raw = _raw_soak()
    raw["recipes"][0]["settings"]["load"]["steps"] = [
        {"concurrency": 4, "duration": "5m"}
    ]
    raw["targets"][0]["overrides"] = {
        "load": {"steps": [{"concurrency": 8, "duration": "5m"}]}
    }

    spec = resolve_soak_targets(raw)[0]

    assert spec.soak.load.steps == [{"concurrency": 8, "duration": "5m"}]


def test_segment_coverage_targets_resolve_and_default_off():
    raw = _raw_soak()
    raw["recipes"][0]["settings"]["coverage"] = {
        "overload_preemptions": 5,
        "overload_waiting_multiple": 3.0,
    }
    raw["targets"][0]["overrides"] = {
        "coverage": {"burst_queued": False, "prefix_hit_rate": 60.0}
    }

    specs = {spec.name: spec for spec in resolve_soak_targets(raw)}
    small, large = specs["qwen3-0.6b"], specs["qwen3-32b"]

    # the recipe's overload arms merge with the target's own knobs
    assert small.soak.coverage.overload_preemptions == 5
    assert small.soak.coverage.overload_waiting_multiple == 3.0
    assert small.soak.coverage.prefix_hit_rate == 60.0
    assert small.soak.coverage.burst_queued is False
    # a target on another recipe keeps the defaults: every arm off
    assert large.soak.coverage.overload_preemptions == 0
    assert large.soak.coverage.overload_waiting_multiple == 0.0
    assert large.soak.coverage.burst_queued is False
    assert large.soak.coverage.prefix_hit_rate == 0.0


@pytest.mark.parametrize(
    "route_entry, route_name, explicit",
    [
        ({"name": "qwen3-0.6b", "recipe": "small"}, "qwen3-0.6b", False),
        (
            {"name": "qwen3-0.6b", "recipe": "small", "route_name": "team-a"},
            "team-a",
            True,
        ),
    ],
)
def test_route_name_defaults_to_the_model(route_entry, route_name, explicit):
    raw = _raw_soak()
    raw["targets"][0] = route_entry

    spec = resolve_soak_targets(raw)[0]

    assert spec.route_name == route_name
    assert spec.explicit_route is explicit


def test_target_without_recipe_runs_on_the_common_defaults():
    raw = _raw_soak()
    raw["targets"][0] = {"name": "qwen3-0.6b"}

    spec = resolve_soak_targets(raw)[0]

    assert spec.recipe == ""
    assert spec.soak.concurrency == 8
    assert spec.soak.load.profile == "sustained"


def test_custom_profile_requires_steps():
    raw = _raw_soak()
    raw["targets"][0]["overrides"] = {"load": {"profile": "custom"}}

    with pytest.raises(ValueError, match=r"custom.*steps|required when profile"):
        resolve_soak_targets(raw)


@pytest.mark.parametrize(
    "mutate, match",
    [
        # structural mistakes
        (
            lambda raw: raw["targets"][0].update(recipe="huge"),
            r"unknown recipe 'huge'",
        ),
        (
            lambda raw: raw["targets"].append({"name": "qwen3-0.6b"}),
            r"duplicate target 'qwen3-0.6b'",
        ),
        (
            lambda raw: raw["targets"][0].update(override={"concurrency": 2}),
            r"unknown keys \['override'\]",
        ),
        (
            lambda raw: raw["recipes"][0].update(setting={"concurrency": 2}),
            r"unknown keys \['setting'\]",
        ),
        # a typo anywhere in the three layers is refused, not silently dropped
        (
            lambda raw: raw["targets"][0].update(overrides={"concurrencyy": 2}),
            r"overrides\.concurrencyy|unknown field",
        ),
        (
            lambda raw: raw["recipes"][0]["settings"].update(duratio="1h"),
            r"unknown field",
        ),
        (
            lambda raw: raw.update(duratio="1h"),
            r"duratio: unknown field",
        ),
        # value ranges and vocabularies
        (
            lambda raw: raw["targets"][0].update(
                overrides={"load": {"profile": "wave"}}
            ),
            r"load\.profile.*not in",
        ),
        (
            lambda raw: raw["targets"][0].update(overrides={"concurrency": 0}),
            r"concurrency: 0 below 1",
        ),
        (
            lambda raw: raw["targets"][0].update(
                overrides={"anomalies": {"empty_input": 1.5}}
            ),
            r"anomalies\.empty_input: 1.5 outside",
        ),
        (
            lambda raw: raw["targets"][0].update(overrides={"duration": "5x"}),
            r"duration: Invalid duration",
        ),
        (
            lambda raw: raw["targets"][0].update(
                overrides={
                    "load": {
                        "profile": "burst",
                        "burst_every": "1m",
                        "burst_duration": "2m",
                    }
                }
            ),
            r"burst_duration must be shorter than burst_every",
        ),
        # the segment coverage targets are numbers or flags, not guesses
        (
            lambda raw: raw["targets"][0].update(
                overrides={"coverage": {"overload_preemptions": -1}}
            ),
            r"coverage\.overload_preemptions: -1 below 0",
        ),
        (
            lambda raw: raw["targets"][0].update(
                overrides={"coverage": {"overload_waiting_multiple": -0.5}}
            ),
            r"coverage\.overload_waiting_multiple: -0.5 below 0",
        ),
        (
            lambda raw: raw["targets"][0].update(
                overrides={"coverage": {"prefix_hit_rate": 101}}
            ),
            r"coverage\.prefix_hit_rate: 101 outside",
        ),
        (
            lambda raw: raw["targets"][0].update(
                overrides={"coverage": {"burst_queued": "yes"}}
            ),
            r"coverage\.burst_queued: expected true or false",
        ),
    ],
)
def test_invalid_configurations_are_refused(mutate, match):
    raw = _raw_soak()
    mutate(raw)

    with pytest.raises(ValueError, match=match):
        resolve_soak_targets(raw)


def test_empty_targets_list_is_refused():
    with pytest.raises(ValueError, match="non-empty list"):
        resolve_soak_targets({"targets": []})


def test_filter_keeps_requested_order_and_refuses_unknown_names():
    specs = resolve_soak_targets(_raw_soak())

    assert filter_soak_targets(specs, None) == specs
    assert [s.name for s in filter_soak_targets(specs, ["qwen3-32b"])] == ["qwen3-32b"]
    assert [s.name for s in filter_soak_targets(specs, ["qwen3-32b", "qwen3-32b"])] == [
        "qwen3-32b"
    ]

    with pytest.raises(ValueError, match=r"--soak-target \['nope'\]"):
        filter_soak_targets(specs, ["nope"])


def test_single_target_accepts_the_global_cli_options():
    specs = resolve_soak_targets(_raw_soak())
    single = filter_soak_targets(specs, ["qwen3-0.6b"])

    apply_global_cli_overrides(
        single,
        {
            "--soak-duration": "30m",
            "--soak-concurrency": 24,
            "--soak-coverage-preemptions": 0,
            "--soak-coverage-kv-peak": None,
        },
    )

    assert single[0].soak.duration == "30m"
    assert single[0].soak.concurrency == 24
    assert single[0].soak.coverage.preemptions == 0
    assert single[0].soak.coverage.kv_usage_peak == 85.0


def test_multiple_targets_refuse_the_global_cli_options():
    specs = resolve_soak_targets(_raw_soak())

    with pytest.raises(ValueError, match=r"--soak-concurrency would silently"):
        apply_global_cli_overrides(specs, {"--soak-concurrency": 8})

    # not-given options (None / empty duration) leave the targets alone
    apply_global_cli_overrides(
        specs,
        {"--soak-duration": "", "--soak-concurrency": None},
    )
    assert [spec.soak.concurrency for spec in specs] == [24, 4]


def test_stale_env_overrides_are_detected(monkeypatch):
    _clear_soak_env(monkeypatch)
    assert find_stale_env_overrides() == []

    monkeypatch.setenv("E2E_SOAK_CONCURRENCY", "16")
    assert find_stale_env_overrides() == ["E2E_SOAK_CONCURRENCY"]


def _model() -> dict:
    return {
        "id": 7,
        "name": "qwen3-0.6b",
        "backend": "vLLM",
        "backend_version": "0.31.0",
        "huggingface_repo_id": "Qwen/Qwen3-0.6B",
        "backend_parameters": ["--gpu-memory-utilization", "0.45"],
        "env": {"PRIVATE_TOKEN": "do-not-report"},
    }


def _instances() -> list:
    return [
        {
            "name": "qwen3-0.6b-abc",
            "state": "running",
            "restart_count": 0,
            "worker_id": 3,
            "worker_ip": "10.0.0.3",
            "gpu_ids": ["gpu-a:cuda:0"],
        },
        {
            "name": "qwen3-0.6b-def",
            "state": "running",
            "restart_count": 0,
            "worker_id": 3,
            "worker_ip": "10.0.0.3",
            "gpu_ids": ["gpu-a:cuda:1"],
        },
    ]


def test_fingerprint_tracks_identity_not_runtime_state():
    before = describe_deployment(_model(), _instances(), route=None)

    churned = _instances()
    # a restart or a transient state is a healthy run's business
    churned[0]["restart_count"] = 4
    churned[1]["state"] = "initializing"
    after_churn = describe_deployment(_model(), churned, route=None)

    # a replaced replica is a different deployment
    replaced = _instances()
    replaced[0]["name"] = "qwen3-0.6b-xyz"
    after_replace = describe_deployment(_model(), replaced, route=None)

    assert deployment_fingerprint(after_churn) == deployment_fingerprint(before)
    assert deployment_fingerprint(after_replace) != deployment_fingerprint(before)


def test_deployment_description_never_carries_environment_values():
    deployment = describe_deployment(_model(), _instances(), route=None)
    serialized = json.dumps(deployment)

    assert deployment["env_sha256"]
    assert "do-not-report" not in serialized
    assert "PRIVATE_TOKEN" not in serialized


def test_lookup_route_fails_only_when_the_config_named_it():
    client = type(
        "Client",
        (),
        {"get_model_route_by_name": lambda self, name: None},
    )()

    assert lookup_route(client, "whatever", required=False) is None
    with pytest.raises(ValueError, match="Route 'whatever'"):
        lookup_route(client, "whatever", required=True)


class _RouteClient:
    """A route and its target entries, the cap living on the entries."""

    def __init__(self, entries):
        self._entries = entries
        self.route_queries = []

    def get_model_route_by_name(self, name):
        return {"id": 15, "name": name}

    def list_model_route_targets(self, route_id=None, **kwargs):
        self.route_queries.append(route_id)
        return {"items": self._entries}


def test_lookup_route_reads_the_cap_from_the_model_target_entries():
    client = _RouteClient(
        [
            # another model's entry is not this target's ceiling
            {"model_id": 99, "max_running_requests": 2},
            {"model_id": 7, "max_running_requests": 8},
            {"model_id": 7, "max_running_requests": 5},
            # an entry without a cap contributes nothing
            {"model_id": 7, "max_running_requests": None},
        ]
    )

    route = lookup_route(client, "route-cap", required=True, model_id=7)

    assert route == {"name": "route-cap", "max_running_requests": 5}
    assert client.route_queries == [15]


def test_lookup_route_without_a_cap_on_any_entry_records_none():
    client = _RouteClient([{"model_id": 7, "max_running_requests": None}])

    route = lookup_route(client, "route-cap", required=True, model_id=7)

    assert route == {"name": "route-cap", "max_running_requests": None}


class _FakeClient:
    """Read-only client answering from canned model/instance pages."""

    def __init__(self, instances, models):
        self._instances = instances
        self._models = models
        self.instance_pages = []
        self.model_pages = []

    def list_model_instances(self, page=1, perPage=100):
        self.instance_pages.append((page, perPage))
        start = (page - 1) * perPage
        return {"items": self._instances[start : start + perPage]}

    def list_models(self, page=1, perPage=100):
        self.model_pages.append((page, perPage))
        start = (page - 1) * perPage
        return {"items": self._models[start : start + perPage]}


def test_colocated_models_find_only_running_neighbors_on_shared_workers():
    client = _FakeClient(
        instances=[
            {"model_id": 7, "state": "running", "worker_id": 3, "name": "mine"},
            # the target itself is never its own neighbor
            {"model_id": 8, "state": "running", "worker_id": 3, "name": "neighbor"},
            # stopped models hold no load
            {"model_id": 9, "state": "error", "worker_id": 3, "name": "stopped"},
            # other workers are not this target's problem
            {"model_id": 10, "state": "running", "worker_id": 4, "name": "far-away"},
        ],
        models=[
            {"id": 8, "name": "qwen3-32b"},
            {"id": 9, "name": "stopped-model"},
            {"id": 10, "name": "other-node-model"},
        ],
    )

    colocated = find_colocated_models(client, model_id=7, instances=_instances())

    assert len(colocated) == 1
    assert colocated[0]["name"] == "qwen3-32b"
    assert colocated[0]["instances"] == [
        {"name": "neighbor", "worker_id": 3, "worker_ip": None, "gpu_ids": []}
    ]


def test_colocated_models_paginate_their_lists():
    filler = [
        {"model_id": 99, "state": "running", "worker_id": 9, "name": f"x-{i}"}
        for i in range(150)
    ]
    client = _FakeClient(instances=filler, models=[{"id": 99, "name": "filler"}])

    colocated = find_colocated_models(client, model_id=7, instances=_instances())

    assert colocated == []
    # 150 instances need a second page; the single model stops after one
    assert client.instance_pages == [(1, 100), (2, 100)]
    assert client.model_pages == [(1, 100)]


def test_write_resolved_sanitizes_names_and_roundtrips(tmp_path):
    spec = resolve_soak_targets(_raw_soak())[0]
    deployment = describe_deployment(
        _model(), _instances(), route={"name": "r", "max_running_requests": 32}
    )

    path = write_resolved(
        tmp_path, spec, deployment, [{"model_id": 8, "name": "qwen3-32b"}]
    )

    assert path.name == "resolved-qwen3-0.6b.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["target"] == "qwen3-0.6b"
    assert payload["recipe"] == "small"
    assert payload["mix_version"] == MIX_VERSION
    assert payload["deployment_fingerprint"] == deployment_fingerprint(deployment)
    assert payload["deployment"]["route"] == {
        "name": "r",
        "max_running_requests": 32,
    }
    assert payload["colocated_non_targets"] == [{"model_id": 8, "name": "qwen3-32b"}]
    assert payload["config"]["concurrency"] == 24


def test_safe_filename_keeps_report_names_readable():
    assert safe_filename("org/qwen3:0.6b beta") == "org_qwen3_0.6b_beta"


def _write_config(tmp_path, soak_body: str):
    path = tmp_path / "config.yaml"
    path.write_text(f"soak:\n{soak_body}", encoding="utf-8")
    return str(path)


def test_targets_config_does_not_need_a_deployment_name(tmp_path, monkeypatch):
    _clear_soak_env(monkeypatch)
    path = _write_config(
        tmp_path,
        "  deployment:\n    mode: existing\n" "  targets:\n    - name: qwen3-0.6b\n",
    )

    config = load_config(path)

    assert config.soak.deployment.name == ""
    assert config._raw_soak["targets"] == [{"name": "qwen3-0.6b"}]
    specs = resolve_soak_targets(config._raw_soak)
    assert specs[0].soak.deployment.name == "qwen3-0.6b"


def test_targets_config_refuses_an_explicit_managed_mode(tmp_path, monkeypatch):
    _clear_soak_env(monkeypatch)
    path = _write_config(
        tmp_path,
        "  deployment:\n    mode: managed\n" "  targets:\n    - name: qwen3-0.6b\n",
    )

    with pytest.raises(ValueError, match="requires deployment.mode existing"):
        load_config(path)


def test_legacy_config_still_requires_a_deployment_name_in_existing_mode(
    tmp_path, monkeypatch
):
    _clear_soak_env(monkeypatch)
    path = _write_config(tmp_path, "  deployment:\n    mode: existing\n")

    with pytest.raises(ValueError, match="name is required"):
        load_config(path)


def test_legacy_spec_marks_itself_managed_by_the_scenario():
    from e2e.utils.config import E2EConfig

    spec = SoakTargetSpec.legacy_from(E2EConfig())

    assert spec.legacy is True
    assert spec.soak is not None


def test_write_resolved_redacts_deployment_env_values(tmp_path):
    raw = _raw_soak()
    raw["deployment"] = {"env": {"HF_TOKEN": "hf_supersecretvalue", "FOO": "bar"}}
    spec = resolve_soak_targets(raw)[0]
    deployment = describe_deployment(_model(), _instances(), route=None)

    path = write_resolved(tmp_path, spec, deployment, [])

    text = path.read_text(encoding="utf-8")
    payload = json.loads(text)
    assert "hf_supersecretvalue" not in text
    assert '"bar"' not in text
    env = payload["config"]["deployment"]["env"]
    assert env == {"HF_TOKEN": "***redacted***", "FOO": "***redacted***"}

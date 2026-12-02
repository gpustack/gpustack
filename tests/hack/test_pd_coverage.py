"""Release coverage keeps version matches separate from measured deployment scope."""

import json
import sys
from copy import deepcopy

from gpustack.server.pd_mode_catalog import load_pd_mode_catalog, pd_catalog_lock
from hack.pd_coverage import generate_report, main, runner_rows


def _runner(service="vllm", service_version="0.33.0", **facts):
    return {
        "backend": "cuda",
        "backend_version": "13.0",
        "backend_variant": "",
        "service": service,
        "service_version": service_version,
        "platform": "linux/amd64",
        "docker_image": f"gpustack/runner:cuda13.0-{service}{service_version}",
        **facts,
    }


def _coverage(metadata, *, definitions=None, proofs=None):
    return generate_report(
        load_pd_mode_catalog(), metadata, definitions or {}, proofs or {}
    )


def _case(report, **conditions):
    return next(
        row
        for row in report["coverage"]
        if all(row[key] == expected for key, expected in conditions.items())
    )


def test_version_overlap_and_runner_gap_are_diagnostic():
    newer = _runner(dependencies={"vllm-router": "0.1.17"})
    older = _runner(service_version="0.29.0", dependencies={"vllm-router": "0.1.17"})
    missing = _runner("sglang", "0.5.23", bundles=[])
    inputs = [newer, older, missing]
    definitions = {"SGLang Model Gateway": {"0.3.2": {}}}
    report = _coverage(inputs, definitions=definitions)
    overlap = _case(report, mode="vllm-nixl", topology="pd", engine_version="0.33.0")
    assert overlap["status"] == "overlap"
    assert overlap["matching_revisions"] == [1, 2]
    assert overlap["highest_match"] == 2
    assert [revision["source"] for revision in overlap["revisions"]] == [
        "runner",
        "runner",
    ]
    assert all(revision["evidence"] == [] for revision in overlap["revisions"])
    epd = _case(report, mode="vllm-nixl", topology="epd", engine_version="0.33.0")
    assert epd["matching_revisions"] == [1]
    assert epd["revisions"][0]["source"] == "standalone"

    single = _case(report, mode="vllm-nixl", topology="pd", engine_version="0.29.0")
    assert single["matching_revisions"] == [1]
    assert single["revisions"][1]["reason"] == "version_range"

    absent = _case(report, mode="sglang-nixl", router="SGLang Model Gateway")
    assert absent["status"] == "gap"
    assert absent["revisions"][0]["reason"] == "runner_does_not_bundle_version"
    assert json.dumps(report, sort_keys=True) == json.dumps(
        _coverage(list(reversed(inputs)), definitions=definitions), sort_keys=True
    )


def test_dependencies_missing_from_legacy_metadata_remain_unknown():
    runner = _runner("sglang", "0.5.23", dependencies={"sglang": "0.5.23"})
    definitions = {"SGLang Model Gateway": {"0.3.2": {}}}
    row = _case(
        _coverage([runner], definitions=definitions),
        mode="sglang-mooncake",
        router="SGLang Model Gateway",
    )
    assert row["status"] == "unknown"
    assert row["revisions"][0]["reason"] == "bundle_unknown"


def test_ascend_v1_opt_in_does_not_change_the_automatic_highest_match():
    measured = "sha256:10731d1957583e22312f0f18d9d6a6a9192f3d8adc1ccc6be518a510cc2b3811"
    runner = _runner(
        service_version="0.30.0",
        backend="cann",
        platform="linux/arm64",
        image_manifest_digest=measured,
        dependencies={"vllm-router": "0.1.17"},
    )
    identity = {
        "mode": "vllm-ascend-mooncake",
        "topology": "pd",
        "router": "vLLM Router",
    }
    row = _case(_coverage([runner]), **identity)
    assert row["matching_revisions"] == [1, 2, 3]
    assert row["highest_match"] == 2
    assert row["revisions"][-1]["auto_select"] is False

    other = {**runner, "image_manifest_digest": "sha256:" + "0" * 64}
    row = _case(_coverage([other]), **identity)
    assert row["matching_revisions"] == [1, 2]
    assert row["revisions"][-1]["reason"] == "required_image_manifest_mismatch"


def test_related_qa_does_not_convert_a_runner_gap_or_cross_platforms():
    absent = _runner("sglang", "0.5.23", bundles=[])
    other = {**absent, "platform": "linux/arm64"}
    recipe = {"mode": "sglang-nixl", "topology": "pd", "router": "sgl-router"}
    proof = {
        "recipe": {**recipe, "revision": 1},
        "platform": "linux/amd64",
        "versions": {"prefill": "0.5.23", "router": "0.1.0", "extra": "0.1"},
        "scope": {"features": ["kv_event_routing"]},
        "evidence": "QA observation",
    }
    report = _coverage(
        [absent, other],
        definitions={"sgl-router": {"0.1.0": {}}},
        proofs={"records": [proof]},
    )
    for platform in ("linux/amd64", "linux/arm64"):
        entry = _case(report, **recipe, platform=platform)
        assert entry["status"] == "gap"
        assert entry["matching_revisions"] == []
        evidence = entry["revisions"][0]["evidence"]
        assert [item["status"] for item in evidence] == (
            ["related"] if platform == "linux/amd64" else []
        )


def test_only_the_matching_bundled_entrypoint_counts():
    base = {
        "name": "sglang-router",
        "version": "0.3.2",
        "entrypoint": "/opt/sglang/bin/sglang-router",
        "launch_mode": "python_launcher",
        "args": [],
        "cli_flags": ["--help"],
    }
    runner = _runner("sglang", "0.5.23", bundles=[base])
    identity = {"mode": "sglang-mooncake", "router": "SGLang Model Gateway"}
    row = _case(_coverage([runner]), **identity)
    assert row["revisions"][0]["reason"] == "router_entrypoint_mismatch"
    runner["bundles"].append(
        {
            **base,
            "entrypoint": "/opt/sglang/bin/python3",
            "launch_mode": "python_module",
            "args": ["-m", "sglang_router.launch_router"],
            "cli_flags": [],
        }
    )
    assert _case(_coverage([runner]), **identity)["status"] == "match"


def test_verification_records_require_manifest_and_exact_recorded_scope():
    digest = "sha256:" + "a" * 64
    config_digest = "sha256:" + "b" * 64
    identity = {"mode": "vllm-mooncake", "topology": "pd", "router": "vLLM Router"}
    lock = pd_catalog_lock(load_pd_mode_catalog())
    runner = _runner(
        image_manifest_digest=digest,
        dependencies={"vllm-router": "0.1.17"},
    )
    proof = {
        "recipe": {**identity, "revision": 1},
        "revision_digest": "sha256:"
        + lock["revision_digests"]["vllm-mooncake/pd/vLLM Router@1"],
        "verification_scope": {
            "mode_scope_digest": "sha256:"
            + lock["mode_scope_digests"]["vllm-mooncake"],
            "effective_config_digest": config_digest,
            "model": {"artifact": "Qwen/Qwen3-0.6B", "revision": "pinned-model"},
            "hardware": {"vendor": "nvidia", "model": "RTX 4090"},
            "features": [],
            "transport": "Mooncake",
            "roles": {
                role: {
                    "backend": backend,
                    "platform": "linux/amd64",
                    "version": version,
                    "image_digest": digest,
                    "replicas": 1,
                }
                for role, backend, version in (
                    ("prefill", "vLLM", "0.33.0"),
                    ("decode", "vLLM", "0.33.0"),
                    ("router", "vLLM Router", "0.1.17"),
                )
            },
        },
        "evidence": "Test fixture",
    }
    full = _case(_coverage([runner], proofs={"records": [proof]}), **identity)
    assert (
        full["revisions"][0]["evidence"][0]["status"] == "verified_for_recorded_scope"
    )
    failed = _case(
        _coverage([runner], proofs={"records": [{**proof, "outcome": "failed"}]}),
        **identity,
    )
    [observation] = failed["revisions"][0]["evidence"]
    assert observation["status"] == "related"
    assert observation["outcome"] == "failed"
    unknown_revision = _case(
        _coverage([runner], proofs={"records": [{**proof, "recipe": identity}]}),
        **identity,
    )
    [observation] = unknown_revision["revisions"][0]["evidence"]
    assert observation["status"] == "related"
    other = deepcopy(proof)
    other["verification_scope"]["roles"]["router"]["image_digest"] = config_digest
    for document in (
        {"records": [other]},
        {"illustration_only": True, "records": [proof]},
    ):
        row = _case(_coverage([runner], proofs=document), **identity)
        assert row["status"] == "match"
        assert row["revisions"][0]["evidence"][0]["status"] == "related"


def test_grouped_runner_export_retains_platform_facts():
    image = _runner(dependencies={"vllm-router": "0.1.17"}, bundles=[])
    platform = {
        key: image[key]
        for key in ("platform", "docker_image", "dependencies", "bundles")
    }
    grouped = [
        {
            "service": "vllm",
            "versions": [
                {
                    "version": "0.33.0",
                    "backends": [
                        {
                            "backend": "cuda",
                            "versions": [
                                {
                                    "version": "13.0",
                                    "variants": [
                                        {
                                            "variant": "",
                                            "deprecated": False,
                                            "platforms": [platform],
                                        }
                                    ],
                                }
                            ],
                        }
                    ],
                }
            ],
        }
    ]
    assert list(runner_rows(grouped)) == [image | {"deprecated": False}]
    assert _coverage(grouped) == _coverage([image])


def test_cli_loads_packaged_evidence_and_accepts_an_explicit_override(
    tmp_path, monkeypatch
):
    runner = tmp_path / "runner.json"
    runner.write_text(json.dumps([_runner("sglang", "0.5.23", bundles=[])]))
    output = tmp_path / "report.json"
    command = ["pd_coverage", "--runner-metadata", str(runner), "--output", str(output)]

    def evidence():
        report = json.loads(output.read_text())
        row = _case(report, mode="sglang-nixl", router="sgl-router")
        return row["revisions"][0]["evidence"]

    monkeypatch.setattr(sys, "argv", command)
    main()
    assert any(entry["status"] == "related" for entry in evidence())

    override = tmp_path / "empty.yaml"
    override.write_text("records: []\n")
    monkeypatch.setattr(sys, "argv", [*command, "--verified", str(override)])
    main()
    assert evidence() == []

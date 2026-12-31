import json
from copy import deepcopy
from types import SimpleNamespace

import httpx
import pytest
import yaml

from hack import recipe_review as review
from hack.recipe_submission import _excerpt, parse_submission
from tests.hack.test_recipe_submission import EXAMPLE, issue


def export(**overrides):
    doc = yaml.safe_load(EXAMPLE)
    doc["recipes"][0]["variants"][0].update(overrides)
    return doc


def compare(doc, existing):
    return review.compare(review._exports(doc), review._exports(existing, "existing"))


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("LLM_URL", "https://review.example/v1")
    monkeypatch.delenv("LLM_THINKING", raising=False)
    monkeypatch.delenv("LLM_REASONING_EFFORT", raising=False)
    monkeypatch.setenv("LLM_MODEL", "review")
    monkeypatch.setenv("LLM_AUTH_TOKEN", "test")
    monkeypatch.setattr(
        httpx, "post", lambda *a, **k: pytest.fail("unexpected request")
    )


def test_equivalent_launch_ignores_metadata_and_argument_order():
    doc = export(
        name="other",
        repo_id="qwen/qwen3-8b",
        backend_parameters=["--max-model-len", "65536", "--tp=2"],
    )
    [match] = compare(doc, export())
    assert match.duplicate
    draft, text = review.review([match], {"results": "TTFT 65 ms"})
    assert not draft and "Duplicate of existing" in text and "test results" in text


@pytest.mark.parametrize(
    "params,other,duplicate",
    [
        (["--x=1", "2", "--y"], ["--y", "--x", "1", "2"], True),
        (["--x", "1", "2"], ["--x", "2", "1"], False),
        (["--x=1", "--x=2"], ["--x=2", "--x=1"], False),
        (["--tp=2", "--tensor-parallel-size=4"], ["--tp=4", "--tp=2"], False),
        (["--x={}", "--x.key=1"], ["--x.key=1", "--x={}"], False),
    ],
)
def test_argument_groups_preserve_value_and_override_order(params, other, duplicate):
    [match] = compare(
        export(backend_parameters=params), export(backend_parameters=other)
    )
    assert match.duplicate is duplicate


@pytest.mark.parametrize(
    "change",
    [
        {"backend": "SGLang"},
        {"repo_id": "Qwen/Other"},
        {"source": "model_scope"},
        {"quantization": "fp8"},
        {"backend_version": ">=0.17.0"},
        {"env": {"OMP_NUM_THREADS": "16"}},
        {"deployment": {"replicas": 2}},
        {"backend_parameters": ["--tp=4"]},
    ],
)
def test_launch_differences_remain_reviewable(change):
    [match] = compare(export(**change), export())
    assert not match.duplicate
    if "repo_id" in change or "backend" in change:
        assert match.match is None


def test_roles_features_and_hardware_participate_in_equality():
    doc = export(
        disaggregation={
            "mode": "vllm-nixl",
            "roles": [{"name": "prefill"}, {"name": "decode"}],
        },
        features=["tuning"],
    )
    doc["recipes"][0]["features"] = [
        {"backend": "vLLM", "name": "tuning", "args": ["--foo"]}
    ]
    other = deepcopy(doc)
    variant = other["recipes"][0]["variants"][0]
    roles = variant["disaggregation"]["roles"]
    roles.reverse()
    assert compare(doc, other)[0].duplicate
    roles[0]["replicas"] = 2
    variant["hardware"]["worker_count"] = 2
    other["recipes"][0]["features"][0]["args"] = ["--bar"]
    [match] = compare(doc, other)
    assert set(match.changes) == {"disaggregation", "hardware", "feature_definitions"}


def test_closest_match_and_duplicate_inside_a_mixed_export():
    doc = export(backend_parameters=["--max-model-len=32768", "--tp=2"])
    variants = doc["recipes"][0]["variants"]
    variants.append(dict(variants[0], name="another"))
    distant = export()
    distant["recipes"][0]["variants"][0]["hardware"]["id"] = "h200"
    existing = [
        *review._exports(distant, "different card"),
        *review._exports(export(), "same card"),
    ]
    matches = review.compare(review._exports(doc), existing)
    assert matches[0].match.link == "same card"
    assert matches[0].changes == ["--max-model-len"]
    draft, text = review.review(matches, {})
    assert not draft and "remove the duplicate" in text
    assert "Duplicate of configuration 1" in text


@pytest.mark.parametrize(
    "decision,expected,feedback",
    [
        ("coverage", True, "coverage"),
        ("tuning", True, "tuning"),
        ("workload", False, "Additional Notes"),
        ("measurements", False, "Validation Results"),
        ("manual", False, "maintainer"),
        ("close", False, "unavailable"),
    ],
)
def test_only_structured_decisions_control_the_draft(
    monkeypatch, decision, expected, feedback
):
    def respond(url, **kwargs):
        assert url == "https://review.example/v1/chat/completions"
        data = kwargs["json"]
        assert data["model"] == "review"
        assert "thinking" not in data and "reasoning_effort" not in data
        assert "private" not in json.dumps(data)
        payload = json.loads(data["messages"][1]["content"])
        [config] = payload["configurations"]
        assert "env" in config["changes"]
        assert config["new_coverage"] == []
        assert config["parameter_changes"] == {
            "--max-model-len": "decreased",
            "--parser": "added",
        }
        assert config["closest"]["hardware"]["gpu_count"] == 2
        assert config["submitted"]["degrees_and_limits"]["--max-model-len"] == "32768"
        assert payload["evidence"] == {
            "notes": "Batch inference",
            "results": "TTFT 65 ms",
        }
        content = json.dumps(
            {
                "decision": decision,
                "reason": "New gpu_count: lower inter-token-latency with torch.compile.",
            }
        )
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={"choices": [{"message": {"content": content}}]},
        )

    monkeypatch.setattr(httpx, "post", respond)
    doc = export(
        name="private",
        env={"MY_SETTING": "private"},
        backend_parameters=["--tp=2", "--max-model-len=32768", "--parser=private"],
    )
    draft, text = review.review(
        compare(doc, export()), {"notes": "Batch inference", "results": "TTFT 65 ms"}
    )
    assert ("New gpu_count: lower inter-token-latency with torch.compile." in text) == (
        decision != "close"
    )
    assert ("independently verified" in text) == (decision == "tuning")
    assert draft is expected
    assert feedback in text and "--max-model-len" in text
    assert "draft" not in text.lower() and "retry" not in text.lower()
    assert "`65536` → `32768`" in text
    assert "private" not in text


@pytest.mark.parametrize(
    "reply",
    [
        None,
        "not json",
        '{"decision":"coverage","message":"private"}',
        '{"decision":[]}',
        '{"decision":"tuning"}',
        '{"decision":"tuning","reason":"Ping @private now."}',
        '{"decision":"coverage","reason":"See private.internal now."}',
        '{"decision":"coverage","reason":"See [private](https://example.com)"}',
        '{"decision":"coverage","reason":"Use sk-private instead."}',
        '{"decision":"tuning","reason":"See #1234 for details."}',
        '{"decision":"coverage","reason":"Please read this.","extra":"private"}',
        '{"decision":"tuning","reason":null}',
        '{"decision":"coverage","reason":"Ping ＠private now."}',
    ],
)
def test_unavailable_or_malformed_review_defers_to_maintainers(
    monkeypatch, reply, caplog
):
    def respond(url, **kwargs):
        if reply is None:
            raise httpx.ReadTimeout("private")
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"choices": [{"message": {"content": reply}}]},
        )

    monkeypatch.setattr(httpx, "post", respond)
    draft, text = review.review(review.compare(review._exports(export()), []), {})
    assert not draft and "unavailable" in text and "private" not in text
    assert "unavailable" in caplog.text and "private" not in caplog.text


@pytest.mark.parametrize(
    "text", ["", "-", "—", "...", "N/A", "_No response_", "TBD", "暂无"]
)
def test_missing_or_placeholder_evidence_is_empty(text):
    assert _excerpt(text) == ""


def test_only_bounded_public_excerpts_reach_the_model():
    notes = """Batch inference at concurrency 32.
HF_TOKEN=private
Authorization: Bearer private
http://intranet.example:8000
Contact person@example.com
Worker 10.2.3.4
/home/private/model
![screenshot](https://example.org/private)
```text
private log
```
"""
    body = (
        issue()
        .replace("Unstructured notes stay on GitHub.", notes)
        .replace(
            "Screenshots and test results stay on the issue.",
            "Throughput 720 tokens/s. " * 100,
        )
    )
    evidence = parse_submission(body)["evidence"]
    assert evidence["notes"] == "Batch inference at concurrency 32."
    assert evidence["results"].startswith("Throughput 720 tokens/s.")
    assert len(evidence["results"]) == 1000


@pytest.mark.parametrize("pending", [True, False])
def test_exact_match_links_to_the_published_or_pending_version(
    tmp_path, monkeypatch, pending
):
    monkeypatch.chdir(tmp_path)
    for name, value in {
        "GITHUB_OUTPUT": str(tmp_path / "output"),
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_SHA": "abc",
        "GITHUB_REPOSITORY": "gpustack/gpustack",
        "GITHUB_SERVER_URL": "https://github.com",
        "ISSUE": "11",
    }.items():
        monkeypatch.setenv(name, value)
    (tmp_path / "recipe-evidence.json").write_text("{}")
    staged = json.dumps({"document": export()})
    staging = tmp_path / "recipes/staging"
    staging.mkdir(parents=True)
    (staging / "issue-11.json").write_text(staged)
    catalog = export(repo_id="other/model") if pending else export()
    catalog["recipes"][0]["variants"][0]["origin"] = {"source": "gpustack-recipes"}
    review._CATALOG.parent.mkdir(parents=True)
    review._CATALOG.write_text(yaml.safe_dump(catalog, sort_keys=False))
    if pending:
        (tmp_path / "pending").mkdir()
        partial = export()
        partial["recipes"].append({"invalid": "private"})
        (tmp_path / "pending/12.json").write_text(json.dumps({"document": partial}))
        (tmp_path / "pending/13.json").write_text("{")
        (tmp_path / "pending/14.json").write_text("{}")
        (tmp_path / "pending/42.json").write_text(staged)
    review.main()
    assert (tmp_path / "output").read_text() == "draft=false\n"
    text = (tmp_path / "recipe-review.md").read_text()
    assert (
        "/pull/42" if pending else "/blob/abc/gpustack/assets/model-recipes.yaml#L"
    ) in text


@pytest.mark.parametrize("params", [[" --tp=2"], ["--tp  2"], ["--tp", " 2 "]])
def test_display_memory_and_flag_spacing_do_not_change_a_launch(params):
    published = export(backend_parameters=["--tensor-parallel-size=2"])
    published["recipes"][0]["variants"][0]["hardware"]["memory_gb"] = 80
    [match] = compare(export(backend_parameters=params), published)
    assert match.duplicate
    assert review._limits(match.launch.settings) == {"--tp": "2"}


def test_benchmark_excerpts_keep_technical_terms_and_tabular_results():
    results = """input_len=2048 output_len=512 max_num_seqs=128 gpu_count=4
Prefill / Decode
inter-token-latency\t~45ms\t~20%
multi-token-prediction with torch.compile reduced time per-token.
Qwen3-235B-A22B-Instruct-2507-FP8
DeepSeek-R1-Distill-Qwen-32B-FP8
--speculative-draft-tensor-parallel-size"""
    assert _excerpt(results) == results.replace("\t", " ")


@pytest.mark.parametrize(
    "private",
    [
        "internal_token=private",
        "service_token private",
        "torch.compile/private",
        "client_secret: private",
        "WORKER_NAME=private",
        "HF_TOKEN\tprivate",
        "Bearer private",
        "token: private",
        "logs in ~/private",
        "logs in ../private",
        "server.internal",
        "0123456789abcdef0123456789abcdef",
    ],
)
def test_private_lines_in_benchmark_tables_are_omitted(private):
    assert _excerpt(f"TTFT\t100ms\n{private}\nTPS\t500") == "TTFT 100ms\nTPS 500"


def test_variant_links_respect_yaml_quoting_and_section_boundaries():
    text = """recipes:
- name: '*'
  variants:
  - name: 'TP: 2'
  features:
  - name: 'TP: 2'
"""
    assert review._variant_lines(text) == {("*", "TP: 2"): 4}


def test_fenced_answer_and_code_review_model_options(monkeypatch):
    monkeypatch.setenv("LLM_THINKING", "enabled")
    monkeypatch.setenv("LLM_REASONING_EFFORT", "low")

    def respond(url, **kwargs):
        data = kwargs["json"]
        assert data["thinking"] == {"type": "enabled"}
        assert data["reasoning_effort"] == "low"
        content = '```json\n{"decision":"coverage","reason":"Adds a new GPU."}\n```'
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={"choices": [{"message": {"content": content}}]},
        )

    monkeypatch.setattr(httpx, "post", respond)
    draft, text = review.review(review.compare(review._exports(export()), []), {})
    assert draft and "Adds a new GPU." in text


@pytest.mark.parametrize(
    "failure,diagnostic",
    [
        ("missing", "missing configuration"),
        ("http", "HTTP 503"),
        ("length", "output truncated"),
        ("stop", "empty content"),
    ],
)
def test_failure_diagnostics_exclude_response_and_request_details(
    failure, diagnostic, monkeypatch, caplog
):
    if failure == "missing":
        monkeypatch.delenv("LLM_MODEL")

    def respond(url, **kwargs):
        choice = {"finish_reason": failure, "message": {"content": None}}
        return httpx.Response(
            503 if failure == "http" else 200,
            request=httpx.Request("POST", url),
            json={"choices": [choice], "debug": "private"},
        )

    monkeypatch.setattr(httpx, "post", respond)
    draft, text = review.review(review.compare(review._exports(export()), []), {})
    assert not draft and "unavailable" in text
    assert diagnostic in caplog.text
    assert "private" not in caplog.text and "review.example" not in caplog.text


@pytest.mark.parametrize(
    "reason",
    [
        "Coverage for 2× H100 — why use TP=2?",
        "模型支持 2× H100。",
        "What’s the p95 latency at 128 → 256 sequences?",
        "The contributor reports ~20% higher throughput; TTFT rose.",
    ],
)
def test_public_explanation_preserves_technical_text(reason):
    content = json.dumps({"decision": "workload", "reason": reason})
    response = httpx.Response(
        200, json={"choices": [{"message": {"content": content}}]}
    )
    assert review._parse_answer(response) == ("workload", reason)


@pytest.mark.parametrize(
    "decision,reason,expected",
    [
        ("coverage", "New **hardware** support.", True),
        ("tuning", "unpublishable " * 20, True),
        ("measurements", "Add data.\nUse two runs.", False),
        ("workload", "", False),
    ],
)
def test_format_only_failure_keeps_decision_and_uses_standard_message(
    monkeypatch, caplog, decision, reason, expected
):
    def respond(url, **kwargs):
        content = json.dumps({"decision": decision, "reason": reason})
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={"choices": [{"message": {"content": content}}]},
        )

    monkeypatch.setattr(httpx, "post", respond)
    draft, text = review.review(review.compare(review._exports(export()), []), {})
    assert draft is expected
    assert review._MESSAGES[decision] in text
    assert "unavailable" not in text
    assert "standard recipe feedback" in caplog.text
    if reason:
        assert reason.strip() not in text + caplog.text


def test_coverage_considers_pending_launches_and_prior_entries_in_the_batch():
    two_cards = export()
    one_card = export(backend_parameters=["--tp=1"])
    one_card["recipes"][0]["variants"][0]["hardware"]["gpu_count"] = 1
    other = deepcopy(one_card)
    other["recipes"][0]["variants"][0]["hardware"]["id"] = "h200"
    pending = export(backend_parameters=["--tp=2", "--max-num-seqs=64"])
    assert compare(two_cards, one_card)[0].new_coverage == ["gpu_layout"]
    assert compare(other, one_card)[0].new_coverage == ["accelerator"]
    assert compare(export(repo_id="org/other"), two_cards)[0].new_coverage == [
        "checkpoint_backend"
    ]
    other_pair = deepcopy(two_cards)
    other_pair["recipes"][0]["variants"][0]["hardware"]["id"] = "h200"
    known = [*review._exports(one_card), *review._exports(other_pair)]
    [combined] = review.compare(review._exports(two_cards), known)
    assert combined.new_coverage == ["combination"]

    known = [*review._exports(one_card), *review._exports(pending, "pending")]
    [matched] = review.compare(review._exports(two_cards), known)
    assert not matched.duplicate and matched.new_coverage == []
    assert matched.match.link == "pending"
    submitted = [*review._exports(two_cards), *review._exports(pending)]
    first, second = review.compare(submitted, review._exports(one_card))
    assert first.new_coverage == ["gpu_layout"]
    assert second.new_coverage == []


def test_coverage_distinguishes_topology_and_engine_layout_from_tuning():
    pd = export(
        disaggregation={
            "mode": "vllm-nixl",
            "roles": [{"name": "prefill"}, {"name": "decode"}],
        }
    )
    epd = deepcopy(pd)
    roles = epd["recipes"][0]["variants"][0]["disaggregation"]
    roles["topology"] = "epd"
    roles["roles"].append({"name": "encoder"})
    assert "topology" in compare(epd, pd)[0].new_coverage
    scaled = deepcopy(epd)
    scaled["recipes"][0]["variants"][0]["disaggregation"]["roles"][0]["replicas"] = 2
    assert compare(scaled, epd)[0].new_coverage == ["role_layout"]
    original = deepcopy(epd)
    roles["roles"].append({"name": "router", "replicas": 2})
    assert compare(epd, original)[0].new_coverage == []
    assert compare(export(env={"OMP_NUM_THREADS": "4"}), export())[0].new_coverage == []


@pytest.mark.parametrize(
    "old,new,direction,label",
    [
        ([], ["129"], "added", "(added `129`)"),
        (["129"], [], "removed", "(removed `129`)"),
        (["128"], ["129"], "increased", "(`128` → `129`)"),
        (["129"], ["128"], "decreased", "(`129` → `128`)"),
        (["128", "256"], ["129"], "changed", ""),
    ],
)
def test_parameter_facts_and_comment_use_only_explicit_values(
    old, new, direction, label
):
    def launch(values):
        return export(
            backend_parameters=[f"--max-num-seqs={value}" for value in values]
        )

    [match] = compare(launch(new), launch(old))
    assert review._parameter_changes(match) == {"--max-num-seqs": direction}
    assert review._describe_changes(match) == f"`--max-num-seqs` {label}".strip()


def test_gpu_patterns_identify_the_same_card_across_catalog_ids():
    card = dict(
        id="rtx_pro_6000",
        label="RTX PRO 6000",
        vendor="nvidia",
        gpu_names=["NVIDIA RTX PRO 6000*", "rtx pro 6000*"],
        gpu_count=8,
    )
    alias = dict(
        card, id="rtx_pro_6000_8x", label="8x RTX PRO 6000", gpu_names=["RTX PRO 6000*"]
    )
    submitted = export(hardware=card, backend_parameters=["--tp=8"])
    published = export(hardware=alias, backend_parameters=["--tp=8"])
    assert compare(submitted, published)[0].duplicate

    other = export(
        hardware=dict(card, gpu_names=["L40S*"]), backend_parameters=["--tp=8"]
    )
    tuning = export(hardware=card, backend_parameters=["--tp=8", "--max-num-seqs=129"])
    known = [*review._exports(other, "other"), *review._exports(published, "same")]
    [match] = review.compare(review._exports(tuning), known)
    assert match.match.link == "same"
    assert match.new_coverage == []
    assert match.changes == ["--max-num-seqs"]


@pytest.mark.parametrize("patterns", [False, True])
def test_custom_id_distinguishes_models_by_pattern_or_label(patterns):
    def card(name):
        return export(
            hardware=dict(
                id="custom",
                label=name,
                vendor="nvidia",
                gpu_count=2,
                gpu_names=[name + "*"] if patterns else [],
            )
        )

    [match] = compare(card("L40S"), card("A100"))
    assert match.new_coverage == ["accelerator"]
    assert not match.duplicate
    assert compare(card("NVIDIA L40S"), card("L40S"))[0].duplicate
    if not patterns:
        assert review._summary(match.launch)["hardware"]["label"] == "l40s"
        [private] = review._exports(card("gpu.internal"))
        assert "label" not in review._summary(private)["hardware"]


def test_underscores_are_aliases_only_in_option_names():
    [match] = compare(
        export(backend_parameters=["--max_model_len=4096"]),
        export(backend_parameters=["--max-model-len=8192"]),
    )
    assert review._parameter_changes(match) == {"--max-model-len": "decreased"}
    assert review._describe_changes(match) == "`--max-model-len` (`8192` → `4096`)"
    original = export(backend_parameters=["--some-config.inner_key=a_b"])

    def changed(value):
        return compare(export(backend_parameters=[value]), original)[0]

    assert changed("--some_config.inner_key=a_b").duplicate
    assert not changed("--some_config.inner-key=a_b").duplicate
    assert not changed("--some_config.inner_key=a-b").duplicate


def test_vendor_coverage_without_hardware_includes_filters_and_pd_vendor():
    ascend = export(hardware=None, gpu_filters={"vendor": "Ascend"})
    [match] = compare(ascend, export())
    assert match.new_coverage == ["vendor"]
    assert review._summary(match.launch)["vendors"] == ["ascend"]
    multi = export(hardware=None, gpu_filters={"vendor": ["nvidia", "ascend"]})
    known = [*review._exports(ascend), *review._exports(export())]
    assert review.compare(review._exports(multi), known)[0].new_coverage == []
    pd = dict(mode="vllm-nixl", roles=[{"name": "prefill"}, {"name": "decode"}])
    [match] = compare(
        export(hardware=None, disaggregation=dict(pd, vendor="ascend")),
        export(hardware=None, disaggregation=dict(pd, vendor="nvidia")),
    )
    assert match.new_coverage == ["vendor"]
    assert review._summary(match.launch)["total_gpus"] is None


@pytest.mark.parametrize(
    "backend,params,total",
    [
        ("vLLM", ["--tp", "8"], 8),
        ("vLLM", ["--tp=2", "--pp=4"], 8),
        ("SGLang", ["--tp_size=8", "--dp=2", "--enable_dp_attention"], 8),
        ("vLLM", [], None),
        ("vLLM", ["--tp=invalid"], None),
    ],
)
def test_parallelism_supplies_only_a_known_total(backend, params, total):
    submitted = export(backend=backend, hardware=None, backend_parameters=params)
    [match] = compare(
        submitted, export(backend=backend, hardware=None, backend_parameters=["--tp=2"])
    )
    assert match.new_coverage == (["gpu_layout"] if total else [])
    summary = review._summary(match.launch)
    assert summary["total_gpus"] == total
    assert "worker_count" not in summary["hardware"]
    distributed = export(
        backend=backend,
        hardware=dict(
            id="h100", label="H100", vendor="nvidia", gpu_count=4, worker_count=2
        ),
        backend_parameters=["--tp=8"],
    )
    assert compare(submitted, distributed)[0].new_coverage == []


def test_closest_launch_prefers_same_role_layout_over_same_parameters():
    def pd(replicas, limit):
        return export(
            hardware=None,
            disaggregation=dict(
                mode="vllm-nixl",
                roles=[dict(name="prefill", replicas=replicas), dict(name="decode")],
            ),
            backend_parameters=[f"--max-model-len={limit}"],
        )

    known = [
        *review._exports(pd(1, 4096), "different"),
        *review._exports(pd(2, 8192), "same"),
    ]
    [match] = review.compare(review._exports(pd(2, 4096)), known)
    assert match.match.link == "same"
    assert match.new_coverage == []
    assert match.changes == ["--max-model-len"]

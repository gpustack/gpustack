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

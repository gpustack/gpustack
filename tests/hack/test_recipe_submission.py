import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from gpustack.schemas.custom_recipes import RecipeVariantRef
from gpustack.schemas.recipes import Recipe
from gpustack.server.custom_recipes import export_recipe_document, read_recipe_import
from gpustack.server.recipes import RecipeIndex, recipe_id
from hack import recipe_submission as submission

FORM = yaml.safe_load(
    (Path(__file__).parents[2] / ".github/ISSUE_TEMPLATE/6_recipe.yml").read_text()
)
FIELDS = {field["id"]: field["attributes"] for field in FORM["body"] if "id" in field}
EXAMPLE = FIELDS["submission"]["placeholder"].strip()
FENCE = "```"


def issue(recipe=EXAMPLE, credit="Yes", fenced=True):
    def section(key, content):
        field = FIELDS[key]
        if fenced and content and "render" in field:
            content = f"{FENCE}{field['render']}\n{content}\n{FENCE}"
        return f"### {field['label']}\n\n{content or '_No response_'}"

    return "\n\n".join(
        [
            section("submission", recipe),
            section("environment", "Test hardware"),
            section("validation", "Screenshots and test results stay on the issue."),
            section("notes", "Unstructured notes stay on GitHub."),
            *([section("credit", credit)] if credit is not None else []),
            section("consent", "- [x] " + FIELDS["consent"]["options"][0]["label"]),
        ]
    ).replace("\n", "\r\n")


def test_recipe_issue_defaults():
    assert FORM["type"] == "Enhancement"
    assert FORM["labels"] == ["recipe"]
    assert FORM["title"].startswith("[Recipe]")
    assert FIELDS["credit"]["options"][FIELDS["credit"]["default"]] == "Yes"
    assert read_recipe_import(EXAMPLE)[0].variants[0].hardware.gpu_count == 2


@pytest.mark.parametrize("credit", ["Yes", "No", None, "_No response_", "not yes"])
def test_staging_includes_only_the_export_and_approved_credit(
    monkeypatch, tmp_path, credit
):
    monkeypatch.chdir(tmp_path)
    payload = {"number": 71, "user": {"login": "author"}, "body": issue(credit=credit)}
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
    assert submission.main() == 0
    staged = tmp_path / "recipes/staging/issue-71.json"
    assert json.loads(staged.read_text()) == {
        "issue": 71,
        "credit": credit == "Yes",
        **({"contributor": "author"} if credit == "Yes" else {}),
        "document": yaml.safe_load(EXAMPLE),
    }
    assert not list(tmp_path.rglob("*.yaml"))


@pytest.mark.parametrize("fenced", [True, False])
def test_export_can_be_pasted_verbatim_with_multiple_variants_and_roles(fenced):
    recipe = yaml.safe_load(EXAMPLE)["recipes"][0]
    launch = recipe["variants"][0]
    launch["origin"] = {"source": "custom", "custom_recipe_id": 1}
    launch["hardware"]["worker_count"] = 2
    launch["backend_parameters"] = ["--tensor-parallel-size", "4"]
    recipe["variants"].append(
        {
            **launch,
            "name": "epd",
            "disaggregation": {
                "mode": "vllm-nixl",
                "topology": "epd",
                "roles": [
                    {"name": "encoder", "default_suppressions": {"env": ["OPTIONAL"]}},
                    {"name": "prefill", "replicas": 2},
                    {"name": "decode", "env": {"OMP_NUM_THREADS": "8"}},
                    {
                        "name": "router",
                        "backend_parameters": ["--policy", "cache_aware"],
                    },
                ],
            },
        }
    )
    recipe["modelscope_ids"] = {recipe["name"]: recipe["name"]}
    index = RecipeIndex.build([Recipe(**recipe)])
    refs = [
        RecipeVariantRef(recipe_id=recipe_id(recipe["name"]), name=v["name"])
        for v in recipe["variants"]
    ]
    raw, count = export_recipe_document(index, refs)
    assert count == 2
    assert submission.parse_submission(issue(raw, fenced=fenced))[
        "document"
    ] == yaml.safe_load(raw)


def test_one_export_can_include_multiple_models():
    doc = yaml.safe_load(EXAMPLE)
    doc["recipes"].append(
        {
            "name": "*",
            "title": "Any model",
            "variants": [{"name": "any", "backend": "SGLang", "repo_id": ""}],
        }
    )
    assert submission.parse_submission(issue(yaml.safe_dump(doc)))["document"] == doc
    doc["recipes"].append(dict(doc["recipes"][0]))
    with pytest.raises(submission.SubmissionError):
        submission.parse_submission(issue(yaml.safe_dump(doc)))


@pytest.mark.parametrize("location", ["role", "feature", "mode"])
def test_checks_every_launch_context(location):
    doc = yaml.safe_load(EXAMPLE)
    recipe = doc["recipes"][0]
    variant = recipe["variants"][0]
    if location == "role":
        variant["disaggregation"] = {
            "mode": "vllm-nixl",
            "roles": [
                {"name": "prefill"},
                {"name": "decode", "backend_parameters": ["--api-key", "private"]},
            ],
        }
    else:
        feature = {"name": "tuning", "backend": "vLLM"}
        recipe["features"] = [feature]
        variant["features"] = ["tuning"]
        if location == "feature":
            feature["args"] = ['--config-json={"nested":{"secret":"private"}}']
        else:
            feature["modes"] = [{"name": "fast", "env": {"APIKEY": "private"}}]
    with pytest.raises(submission.SubmissionError, match="credentials"):
        submission.parse_submission(issue(yaml.safe_dump(doc)))


@pytest.mark.parametrize(
    "body,feedback",
    [
        (issue().replace("[x]", "[ ]"), "consent"),
        (issue().replace("### Public contribution", "### Notes"), "consent"),
        (issue() + "\n### Recipe YAML\n\n" + EXAMPLE, "heading"),
        (issue("schema_version: 1\nrecipes: []"), "Export YAML"),
        (
            issue(EXAMPLE.replace("schema_version: 1", "schema_version: 2")),
            "Export YAML",
        ),
        (issue(EXAMPLE.replace("gpu_count: 2", "gpu_count: 0")), "hardware"),
        (issue(EXAMPLE.replace("Qwen/Qwen3-8B", "../private")), "paths"),
        (
            issue(EXAMPLE.replace("repo_id:", "source: local_path\n        repo_id:")),
            "local",
        ),
        (issue(EXAMPLE + "\nschema_version: 1"), "duplicate"),
        (issue(EXAMPLE + "\nfile: ../another"), "Export YAML"),
        (issue(EXAMPLE + "\n        contributor: private"), "attribution"),
        (issue(EXAMPLE + "\n          HF_TOKEN: private"), "credentials"),
        (
            issue(EXAMPLE.replace("--max-model-len=65536", "--api-key=private")),
            "credentials",
        ),
        (issue(EXAMPLE.replace("--max-model-len=65536", "--config=/private")), "paths"),
        (issue(EXAMPLE.replace("gpu_count: 2", "gpu_count: &size 2")), "anchors"),
        (issue("recipes: [private"), "syntax"),
    ],
)
def test_invalid_issues_get_actionable_feedback_without_echoing_input(
    body, feedback, monkeypatch, tmp_path, capsys
):
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    payload = {"number": 71, "user": {"login": "contributor"}, "body": body}
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
    assert submission.main() == 1
    assert not (tmp_path / "recipes").exists()
    captured = capsys.readouterr()
    assert not captured.out
    assert feedback in captured.err
    assert output.read_text() == "feedback=" + captured.err
    assert "private" not in captured.err.replace("private model references", "")


@pytest.mark.parametrize(
    "fields",
    [
        {"models": [{"repo_id": "unqualified"}]},
        {"models": [{"repo_id": "org/Model", "base_repo_id": "/local/model"}]},
        {"modelscope_ids": {"/local/model": "org/Model"}},
        {"modelscope_ids": {"org/Model": "~/model"}},
    ],
)
def test_all_checkpoint_references_require_repository_ids(fields):
    doc = yaml.safe_load(EXAMPLE)
    doc["recipes"][0].update(fields)
    with pytest.raises(submission.SubmissionError, match="owner/model"):
        submission.parse_submission(issue(yaml.safe_dump(doc)))


@pytest.mark.parametrize(
    "fields",
    [
        {"models": [{"repo_id": "org/Model"}]},
        {"modelscope_ids": {"org/Model": "mirror/Model"}},
        {"features": [{"name": "tuning", "backend": "vLLM"}]},
        {"variants": [{"name": "any", "backend": "vLLM", "repo_id": "org/Model"}]},
        {
            "variants": [
                {
                    "name": "any",
                    "backend": "vLLM",
                    "repo_id": "",
                    "features": ["tuning"],
                }
            ]
        },
    ],
)
def test_any_model_submissions_are_checkpoint_independent(fields):
    recipe = {
        "name": "*",
        "title": "Any model",
        "variants": [{"name": "any", "backend": "vLLM", "repo_id": ""}],
        **fields,
    }
    doc = {"schema_version": 1, "recipes": [recipe]}
    with pytest.raises(submission.SubmissionError, match="Any-model"):
        submission.parse_submission(issue(yaml.safe_dump(doc)))


@pytest.mark.skipif(not shutil.which("jq"), reason="GitHub Actions uses jq")
@pytest.mark.parametrize(
    "change,expected",
    [
        ({"updated_at": "later", "comments": 1}, True),
        ({"body": "edited"}, False),
        ({"state": "closed"}, False),
        ({"labels": []}, False),
        ({"type": {"name": "Bug"}}, False),
    ],
)
def test_workflow_checks_the_current_submission(tmp_path, change, expected):
    workflow = Path(__file__).parents[2] / ".github/workflows/recipe-submission.yml"
    job = yaml.safe_load(workflow.read_text())["jobs"]["submit"]
    original = dict(
        title="[Recipe] Test",
        body=issue(),
        state="open",
        labels=[{"name": "recipe"}],
        updated_at="earlier",
    )
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"issue": original}))
    result = subprocess.check_output(
        ["jq", "--slurpfile", "event", str(event), job["env"]["CURRENT_SUBMISSION"]],
        input=json.dumps({**original, **change}),
        text=True,
    )
    assert json.loads(result) is expected


@pytest.mark.skipif(not shutil.which("jq"), reason="GitHub Actions uses jq")
@pytest.mark.parametrize(
    "pulls,expected",
    [
        ([], "new"),
        ([{"state": "open", "merged_at": None}], "open"),
        ([{"state": "closed", "merged_at": None}], "closed"),
        ([{"state": "closed", "merged_at": "2026-01-10T00:00:00Z"}], "merged"),
    ],
)
def test_workflow_distinguishes_closed_reviews_from_merged_submissions(pulls, expected):
    workflow = Path(__file__).parents[2] / ".github/workflows/recipe-submission.yml"
    job = yaml.safe_load(workflow.read_text())["jobs"]["submit"]
    result = subprocess.check_output(
        ["jq", "-r", job["env"]["PR_STATE"]], input=json.dumps(pulls), text=True
    )
    assert result.strip() == expected


@pytest.mark.parametrize(
    "names", [["NAME=private"], ["--flag=/local/path"], {"NAME": "value"}]
)
def test_suppressed_defaults_are_names_only(names):
    doc = yaml.safe_load(EXAMPLE)
    doc["recipes"][0]["variants"][0]["disaggregation"] = {
        "mode": "vllm-nixl",
        "roles": [
            {"name": "prefill", "default_suppressions": {"env": names}},
            {"name": "decode"},
        ],
    }
    with pytest.raises(submission.SubmissionError):
        submission.parse_submission(issue(yaml.safe_dump(doc)))

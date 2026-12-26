import io
import json
import os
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


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_appended_translation_cannot_supply_consent_or_override_original(newline):
    divider = (
        "\n<!--This is a translation content dividing line, the content below is generated "
        "by machine, please do not modify the content below-->\n---\n"
    ).replace("\n", newline)
    original = issue(credit="No")
    translated = issue(credit="Yes").replace("Qwen3-8B", "Other")
    assert submission.parse_submission(original + divider + translated) == (
        submission.parse_submission(original)
    )
    with pytest.raises(submission.SubmissionError, match="consent"):
        submission.parse_submission(
            original.replace("[x]", "[ ]") + divider + translated
        )
    with pytest.raises(submission.SubmissionError, match="heading only once"):
        submission.parse_submission(original + "\n---\n" + translated)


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
            "hardware": {**launch["hardware"], "worker_count": 4},
            "backend_parameters": ["--tp", "2"],
            "disaggregation": {
                "mode": "vllm-nixl",
                "topology": "epd",
                "roles": [
                    {
                        "name": "encoder",
                        "gpu_count": 2,
                        "default_suppressions": {"env": ["OPTIONAL"]},
                    },
                    {"name": "prefill", "gpu_count": 2, "replicas": 2},
                    {"name": "decode", "gpu_count": 2, "env": {"OMP_NUM_THREADS": "8"}},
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


@pytest.mark.parametrize(
    "flags",
    [["--tp=8"], ["--tensor_parallel_size", "8"], ["--tp 4", "--pp=2"]],
)
def test_inconsistent_parallelism_fails_before_staging(flags):
    doc = yaml.safe_load(EXAMPLE)
    variant = doc["recipes"][0]["variants"][0]
    variant["backend_parameters"] = flags
    variant["hardware"]["gpu_count"] = 1
    with pytest.raises(submission.SubmissionError, match="needs 8 GPUs.*provides 1"):
        submission.parse_submission(issue(yaml.safe_dump(doc)))


def test_default_features_and_role_overrides_set_parallelism_per_replica():
    doc = yaml.safe_load(EXAMPLE)
    recipe = doc["recipes"][0]
    recipe["features"] = [{"backend": "vLLM", "name": "scale", "args": ["--tp=4"]}]
    variant = recipe["variants"][0]
    variant.update(
        features=["scale"],
        disaggregation={
            "mode": "vllm-nixl",
            "roles": [
                {"name": "prefill", "replicas": 2, "gpu_count": 2, "worker_count": 2},
                {"name": "decode", "gpu_count": 2, "backend_parameters": ["--tp=2"]},
                {"name": "router", "backend_parameters": ["--policy=cache_aware"]},
            ],
        },
    )
    variant["hardware"].update(worker_count=5)
    submission.parse_submission(issue(yaml.safe_dump(doc)))
    variant["disaggregation"]["roles"][1]["gpu_count"] = 1
    with pytest.raises(
        submission.SubmissionError, match="decode.*needs 2 GPUs.*provides 1"
    ):
        submission.parse_submission(issue(yaml.safe_dump(doc)))


def test_evidence_is_only_in_a_temporary_review_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))
    payload = {
        "number": 8,
        "body": issue(credit="No").replace(
            "Unstructured notes stay on GitHub.",
            "Interactive chats at concurrency 32.\nHF_TOKEN=private",
        ),
    }
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
    assert submission.main() == 0
    evidence = json.loads((tmp_path / "recipe-evidence.json").read_text())
    assert evidence["notes"] == "Interactive chats at concurrency 32."
    assert not (tmp_path / "output").exists()
    staged = (tmp_path / "recipes/staging/issue-8.json").read_text()
    assert "Interactive chats" not in staged and "private" not in staged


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


def _workflow():
    path = Path(__file__).parents[2] / ".github/workflows/recipe-submission.yml"
    return yaml.safe_load(path.read_text())["jobs"]["submit"]


@pytest.mark.skipif(not shutil.which("jq"), reason="GitHub Actions uses jq")
@pytest.mark.parametrize(
    "action,permission,approved",
    [
        ("labeled", "write", True),
        ("labeled", "admin", True),
        ("labeled", "read", False),
        ("labeled", "missing", False),
        ("edited", "write", False),
    ],
)
def test_only_a_writer_applying_the_label_can_approve(
    tmp_path, action, permission, approved
):
    job = _workflow()
    step = next(s for s in job["steps"] if s.get("id") == "check")
    event = tmp_path / "event"
    event.write_text(
        json.dumps(
            {
                "action": action,
                "label": {"name": "recipe-approved"},
                "sender": {"login": "maintainer"},
            }
        )
    )
    output = tmp_path / "out"
    subprocess.run(
        [
            "bash",
            "-c",
            """
        gh() {
          case "$*" in
            *collaborators/maintainer/permission*)
              [[ "$PERMISSION" != missing ]] || return 1
              echo "$PERMISSION" ;;
            *pulls*) echo '[]' ;;
            *) return 1 ;;
          esac
        }
        """
            + step["run"],
        ],
        env={
            **job["env"],
            "PATH": os.environ["PATH"],
            "GITHUB_REPOSITORY_OWNER": "owner",
            "GITHUB_OUTPUT": str(output),
            "GITHUB_EVENT_PATH": str(event),
            "RUNNER_TEMP": str(tmp_path),
            "GITHUB_EVENT_NAME": "issues",
            "DRY_RUN": "false",
            "PERMISSION": permission,
        },
        check=True,
    )
    assert "can_stage=true" in output.read_text()
    assert ("approved=true" in output.read_text()) is approved


@pytest.mark.skipif(not shutil.which("jq"), reason="GitHub Actions uses jq")
@pytest.mark.parametrize("edit", ["removed", "changed", "same"])
def test_approval_requires_the_same_issue_body_and_live_label(tmp_path, edit):
    original = {
        "title": "[Recipe] Test",
        "state": "open",
        "body": issue(),
        "labels": [{"name": "recipe"}, {"name": "recipe-approved"}],
    }
    event = tmp_path / "event"
    event.write_text(
        json.dumps(
            {
                "issue": original,
                "action": "labeled",
                "label": {"name": "recipe-approved"},
            }
        )
    )
    if edit == "removed":
        original["labels"].pop()
    if edit == "changed":
        original["body"] += "updated"
    live = subprocess.check_output(
        [
            "jq",
            "--slurpfile",
            "event",
            str(event),
            _workflow()["env"]["CURRENT_SUBMISSION"],
        ],
        input=json.dumps(original),
        text=True,
    )
    assert json.loads(live) is (edit == "same")


@pytest.mark.skipif(not shutil.which("jq"), reason="GitHub Actions uses jq")
@pytest.mark.parametrize("number,files", [("9", ["4.json"]), ("1", [])])
def test_pending_drafts_exclude_forks_and_the_issue_under_review(
    tmp_path, number, files
):
    step = next(
        s for s in _workflow()["steps"] if s.get("name", "").startswith("Collect open")
    )
    subprocess.run(
        [
            "bash",
            "-c",
            """
        gh() {
          case "$*" in
            *pulls?state*)
              echo '[{"number":2,"base":{"repo":{"full_name":"org/main"}},"head":{"repo":{"full_name":"org/main"},"ref":"recipe-submissions/issue-7"}},
              {"number":3,"base":{"repo":{"full_name":"org/main"}},"head":{"repo":{"full_name":"org/main"},"ref":"recipe-submissions/issue-8"}},
              {"number":4,"base":{"repo":{"full_name":"org/main"}},"head":{"repo":{"full_name":"org/main"},"ref":"recipe-submissions/issue-1"}},
              {"number":5,"base":{"repo":{"full_name":"org/main"}},"head":{"repo":{"full_name":"fork/main"},"ref":"recipe-submissions/issue-2"}},
              {"number":6,"base":{"repo":{"full_name":"org/main"}},"head":{"repo":{"full_name":"org/main"},"ref":"recipe-submissions/issue-3"}}]'
              ;;
            *pulls/2/files*) return 1 ;;
            *pulls/3/files*) echo '[{"filename":"recipes/staging/issue-8.json","sha":"bad","status":"added"}]' ;;
            *git/blobs/bad*) echo "e30=" ; return 1 ;;
            *pulls/4/files*) echo '[{"filename":"recipes/staging/issue-1.json","sha":"abc","status":"added"}]' ;;
            *pulls/6/files*) echo '[{"filename":"recipes/staging/issue-3.json","status":"removed"}]' ;;
            *git/blobs/abc*) echo "e30=" ;;
            *) return 1 ;;
          esac
        }
        """
            + step["run"],
        ],
        env={"PATH": os.environ["PATH"], "RUNNER_TEMP": str(tmp_path), "ISSUE": number},
        check=True,
    )
    assert [p.name for p in (tmp_path / "pending").iterdir()] == files
    if files:
        assert (tmp_path / "pending/4.json").read_text() == "{}"


@pytest.mark.skipif(not shutil.which("jq"), reason="GitHub Actions uses jq")
@pytest.mark.parametrize(
    "state", ["held", "approved", "draft", "stale", "unavailable", "lookup", "invalid"]
)
def test_bot_updates_the_review_and_links_the_draft(tmp_path, state):
    job = _workflow()
    step = job["steps"][-1]
    live = dict(
        title="[Recipe] Test", state="open", body=issue(), labels=[{"name": "recipe"}]
    )
    event = tmp_path / "issue-event.json"
    event.write_text(json.dumps({"issue": live}))
    if state == "stale":
        live["body"] += "revision"
    (tmp_path / "recipe-review.md").write_text("Review result")
    url = "https://github.com/org/main/pull/42"
    subprocess.run(
        [
            "bash",
            "-c",
            """
        gh() {
          case "$*" in
            *labels/recipe-approved*) return 1 ;;
            "label create recipe-approved"*) touch label ;;
            *issues/comments/123*) echo "$*" > comment ;;
            *issues/7/comments*) echo 123 ;;
            *issues/7) echo "$LIVE" ;;
            *) return 1 ;;
          esac
        }
        """
            + step["run"],
        ],
        env={
            **job["env"],
            "PATH": os.environ["PATH"],
            "ISSUE": "7",
            "RUNNER_TEMP": str(tmp_path),
            "GITHUB_EVENT_PATH": str(event),
            "LIVE": json.dumps(live),
            "GITHUB_EVENT_NAME": "issues",
            "GITHUB_SERVER_URL": "https://github.com",
            "GITHUB_REPOSITORY": "org/main",
            "GITHUB_RUN_ID": "123",
            "CHECK_OUTCOME": "failure" if state == "lookup" else "success",
            "REVIEW_STATE": "" if state == "lookup" else "new",
            "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
            "DRY_RUN": "false",
            "CAN_STAGE": "" if state == "lookup" else "true",
            "FEEDBACK": "Invalid export." if state == "invalid" else "",
            "CONFLICT": "",
            "COLLECT": "failure" if state == "unavailable" else "success",
            "DRAFT": (
                ""
                if state in ("unavailable", "lookup", "invalid")
                else ("false" if state in ("held", "stale") else "true")
            ),
            "APPROVED": "true" if state == "approved" else "",
            "PR_URL": url if state in ("draft", "approved") else "",
        },
        cwd=tmp_path,
        check=True,
    )
    assert (tmp_path / "label").exists() == (state in ("held", "unavailable"))
    if state == "stale":
        assert not (tmp_path / "comment").exists()
        return
    comment = (tmp_path / "comment").read_text()
    assert "PATCH" in comment
    assert "Thanks for contributing a recipe!\n\n" in comment
    if state == "lookup":
        assert "could not process" in comment and "/actions/runs/123" in comment
        return
    if state == "invalid":
        assert "Invalid export." in comment and "edit the original issue" in comment
        return
    if state == "held":
        assert "Edit the original issue to retry" in comment
    if state == "unavailable":
        assert "could not check pending submissions" in comment
        assert url not in comment
        return
    assert ("Review result" in comment) == (state != "approved")
    assert (url in comment) == (state != "held")


@pytest.mark.skipif(not shutil.which("jq"), reason="GitHub Actions uses jq")
@pytest.mark.parametrize(
    "state,preview,changes,expected",
    [
        ("new", False, {}, "stage"),
        ("new", True, {"labels": []}, "summary"),
        ("new", False, {"labels": []}, "reject"),
        ("new", True, {"pull_request": {}}, "reject"),
        ("new", True, {"title": "Unrelated", "body": "Bug report"}, "reject"),
        ("new", False, {"state": "closed"}, "reject"),
        ("open", True, {}, "summary"),
        ("open", False, {}, "accepted"),
        ("open", False, {}, "held"),
        ("open", False, {}, "invalid"),
        ("open", False, {}, "unavailable"),
        ("closed", False, {}, "accepted"),
        ("closed", False, {}, "held"),
        ("closed", False, {}, "invalid"),
        ("closed", False, {}, "unavailable"),
        ("merged", False, {}, "reject"),
        ("merged", True, {"state": "closed"}, "summary"),
    ],
)
def test_manual_review_uses_latest_body_and_respects_existing_pr(
    tmp_path, state, preview, changes, expected
):
    job = _workflow()
    check = next(s for s in job["steps"] if s.get("id") == "check")
    live = {
        "number": 7,
        "title": "[Recipe] Example",
        "body": issue(),
        "state": "open",
        "labels": [{"name": "recipe"}, {"name": "recipe-approved"}],
        "user": {"login": "contributor"},
        **changes,
    }
    url = "https://github.com/org/main/pull/42"
    pulls = (
        []
        if state == "new"
        else [
            {
                "html_url": url,
                "state": state,
                "merged_at": "today" if state == "merged" else None,
            }
        ]
    )
    env = {
        **job["env"],
        "PATH": os.environ["PATH"],
        "ISSUE": "7",
        "DRY_RUN": str(preview).lower(),
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "GITHUB_REF": "refs/heads/main",
        "GITHUB_REPOSITORY_OWNER": "org",
        "GITHUB_REPOSITORY": "org/main",
        "GITHUB_SERVER_URL": "https://github.com",
        "GITHUB_OUTPUT": str(tmp_path / "out"),
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
        "RUNNER_TEMP": str(tmp_path),
        "LIVE": json.dumps(live),
        "PULLS": json.dumps(pulls),
    }
    github = """
    gh() {
      case "$*" in
        *issues/7) echo "$LIVE" ;;
        *pulls*) echo "$PULLS" ;;
        *issues/7/comments*) echo 123 ;;
        *issues/comments/123*) echo "$*" > comment ;;
        *) echo "$*" >> unexpected ; return 1 ;;
      esac
    }
    """
    result = subprocess.run(
        ["bash", "-c", github + check["run"]], env=env, cwd=tmp_path
    )
    assert (result.returncode != 0) == (expected == "reject")
    if expected == "reject":
        env["CHECK_OUTCOME"] = "failure"
        subprocess.run(
            [
                "bash",
                "-c",
                'gh() { touch unexpected; return 1; }\n' + job["steps"][-1]["run"],
            ],
            env=env,
            cwd=tmp_path,
            check=True,
        )
        assert not (tmp_path / "unexpected").exists()
        assert "Could not start" in (tmp_path / "summary").read_text()
        return
    event = json.loads((tmp_path / "recipe-event.json").read_text())
    assert event["issue"] == live
    outputs = dict(
        line.split("=", 1) for line in (tmp_path / "out").read_text().splitlines()
    )
    assert outputs["state"] == state and outputs["review"] == "true"
    assert "approved" not in outputs
    assert ("can_stage" in outputs) == (expected == "stage")
    if expected == "stage":
        return

    outcome = expected if not preview else "accepted"
    (tmp_path / "recipe-review.md").write_text("New review")
    env.update(
        CHECK_OUTCOME="success",
        REVIEW_STATE=state,
        EXISTING_PR=outputs.get("url", ""),
        CAN_STAGE=outputs.get("can_stage", ""),
        DRAFT={"accepted": "true", "held": "false"}.get(outcome, ""),
        FEEDBACK="Invalid export." if outcome == "invalid" else "",
        CONFLICT="",
        COLLECT="failure" if outcome == "unavailable" else "success",
        APPROVED="",
        PR_URL="",
    )
    subprocess.run(
        ["bash", "-c", github + job["steps"][-1]["run"]],
        env=env,
        cwd=tmp_path,
        check=True,
    )
    assert not (tmp_path / "unexpected").exists()
    assert (tmp_path / "comment").exists() == (not preview)
    assert (tmp_path / "summary").exists() == preview
    report = (tmp_path / ("summary" if preview else "comment")).read_text()
    message = {
        "invalid": "Invalid export.",
        "unavailable": "could not check pending submissions",
    }.get(outcome, "New review")
    assert message in report
    assert "edit the original issue" not in report.lower()
    assert "approve a draft" not in report.lower()
    if state != "new":
        assert outputs["url"] in report
    if not preview:
        assert ("manually" if state == "open" else "closed without merging") in report

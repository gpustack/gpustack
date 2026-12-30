"""Unit tests for the Actions summary renderer."""

import json

from e2e.utils.release_summary import (
    find_manifest,
    render_no_verdict,
    render_summary,
)


def _manifest(tmp_path):
    manifest = {
        "summary": {
            "status": "PASS",
            "trusted": True,
            "tests_run": 9,
            "tests_skipped": 0,
            "validated_models": 1,
            "reasons": [],
        },
        "target": {
            "engine": "vLLM",
            "engine_version": "0.32.0",
            "accelerator": "cuda",
            "accelerator_version": "12.9",
            "platform": "linux/amd64",
        },
        "provenance": {
            "run_id": "42-1",
            "gpustack_git_sha": "a" * 40,
            "server_image": "gpustack/gpustack:dev",
            "server_image_digest": "sha256:bbb",
            "selection_expression": "runner_release and vllm",
            "selected_test_count": 9,
            "catalog": {
                "delivery": "custom-runner-source",
                "package_version": "0.1.34",
                "expected_sha256": "c" * 64,
                "server_sha256": "c" * 64,
                "entry_count": 120,
            },
        },
        "junit": {"path": "/tmp/junit.xml", "problem": None},
        "models": [
            {
                "model_name": "model-a",
                "backend": "vLLM",
                "backend_version": "0.32.0",
                "trusted": True,
                "instances": [
                    {
                        "instance_name": "model-a-1",
                        "role": None,
                        "runtime_versions": {"vllm": "0.32.0"},
                        "engine_check": "passed",
                        "image_digest": "sha256:ddd",
                    }
                ],
            }
        ],
    }
    (tmp_path / "run-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def test_summary_renders_status_provenance_and_catalog(tmp_path):
    manifest = _manifest(tmp_path)

    text = render_summary(manifest)

    assert "# Runner release validation: PASS" in text
    assert "### Instances" in text
    assert "Image digest" in text
    assert "sha256:ddd" in text
    assert "`gpustack_git_sha`" in text
    assert "sha256:bbb" in text
    assert "custom-runner-source" in text
    assert "model-a-1" in text
    assert "0.32.0" in text


def test_find_manifest_locates_the_only_manifest(tmp_path):
    _manifest(tmp_path)

    assert find_manifest(tmp_path) is not None
    assert find_manifest(tmp_path / "absent") is None


def test_no_verdict_summary_names_the_directory():
    text = render_no_verdict("/tmp/gone")

    assert "NO VERDICT" in text
    assert "/tmp/gone" in text

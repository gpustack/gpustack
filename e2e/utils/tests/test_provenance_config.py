"""Unit tests for release run provenance resolution."""

from e2e.utils.config import (
    _apply_target_env_overrides,
    _github_run_url,
    load_config,
)


def _clear_github_env(monkeypatch):
    for name in (
        "GITHUB_RUN_URL",
        "GITHUB_SERVER_URL",
        "GITHUB_REPOSITORY",
        "GITHUB_RUN_ID",
        "GITHUB_EVENT_NAME",
        "E2E_RUN_URL",
        "E2E_TRIGGERED_BY",
    ):
        monkeypatch.delenv(name, raising=False)


def test_github_run_url_is_assembled_from_defined_variables(monkeypatch):
    _clear_github_env(monkeypatch)
    monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.com")
    monkeypatch.setenv("GITHUB_REPOSITORY", "gpustack/gpustack")
    monkeypatch.setenv("GITHUB_RUN_ID", "1234567890")

    assert _github_run_url() == (
        "https://github.com/gpustack/gpustack/actions/runs/1234567890"
    )


def test_explicit_github_run_url_wins_over_assembly(monkeypatch):
    _clear_github_env(monkeypatch)
    monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.com")
    monkeypatch.setenv("GITHUB_REPOSITORY", "gpustack/gpustack")
    monkeypatch.setenv("GITHUB_RUN_ID", "1234567890")
    monkeypatch.setenv("GITHUB_RUN_URL", "https://custom/runner/url")

    assert _github_run_url() == "https://custom/runner/url"


def test_no_github_context_leaves_the_url_empty(monkeypatch):
    _clear_github_env(monkeypatch)

    assert _github_run_url() == ""


def test_provenance_env_priority(tmp_path, monkeypatch):
    _clear_github_env(monkeypatch)
    monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.com")
    monkeypatch.setenv("GITHUB_REPOSITORY", "gpustack/gpustack")
    monkeypatch.setenv("GITHUB_RUN_ID", "123")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
    config_file = tmp_path / "config.yaml"
    config_file.write_text("{}")
    config = load_config(str(config_file))

    _apply_target_env_overrides(config)
    assert config.run_url == "https://github.com/gpustack/gpustack/actions/runs/123"
    assert config.triggered_by == "push"

    monkeypatch.setenv("E2E_RUN_URL", "https://e2e/override")
    monkeypatch.setenv("E2E_TRIGGERED_BY", "nightly")
    _apply_target_env_overrides(config)
    assert config.run_url == "https://e2e/override"
    assert config.triggered_by == "nightly"

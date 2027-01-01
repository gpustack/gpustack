"""Unit tests for catalog deployment backend selection."""

from unittest.mock import Mock

import pytest

from e2e.utils.models import ModelHelper

_CATALOG_ENTRY = {"id": 7, "name": "Qwen3-0.6B", "categories": ["llm"]}

_SPECS = {
    "items": [
        {
            "backend": "vLLM",
            "backend_version": "0.33.0",
            "source": "huggingface",
            "huggingface_repo_id": "Qwen/Qwen3-0.6B",
            "backend_parameters": ["--max-model-len=8192"],
        },
        {
            "backend": "SGLang",
            "backend_version": "0.5.23",
            "source": "huggingface",
            "huggingface_repo_id": "Qwen/Qwen3-0.6B",
        },
    ]
}


def _helper() -> tuple:
    client = Mock()
    client.list_catalog_models.return_value = {"items": [_CATALOG_ENTRY]}
    client.get_catalog_model_specs.return_value = _SPECS
    client.create_model.return_value = {"id": 11, "name": "e2e-catalog"}
    return ModelHelper(client), client


def test_backend_selection_picks_the_matching_spec():
    helper, client = _helper()

    model = helper.deploy_model_from_catalog(
        catalog_name="Qwen3-0.6B", backend="SGLang", cluster_id=1, wait=False
    )

    assert model["id"] == 11
    payload = client.create_model.call_args.kwargs
    assert payload["backend"] == "SGLang"
    assert payload["backend_version"] == "0.5.23"
    # The vLLM-only parameter of the other spec must not leak into the
    # SGLang deployment.
    assert "backend_parameters" not in payload


def test_without_backend_the_first_spec_is_used():
    helper, client = _helper()

    helper.deploy_model_from_catalog(
        catalog_name="Qwen3-0.6B", cluster_id=1, wait=False
    )

    payload = client.create_model.call_args.kwargs
    assert payload["backend"] == "vLLM"
    assert payload["backend_parameters"] == ["--max-model-len=8192"]


def test_missing_backend_spec_names_the_offered_backends():
    helper, _ = _helper()

    with pytest.raises(RuntimeError, match=r"no MindIE spec.*\['SGLang', 'vLLM'\]"):
        helper.deploy_model_from_catalog(
            catalog_name="Qwen3-0.6B", backend="MindIE", cluster_id=1, wait=False
        )


def test_catalog_backends_lists_unique_sorted_backends():
    helper, _ = _helper()

    assert helper.catalog_backends("Qwen3-0.6B") == ["SGLang", "vLLM"]

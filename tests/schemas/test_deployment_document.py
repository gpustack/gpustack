import pytest
import yaml

from gpustack.schemas.deployment_document import (
    diff_entries,
    dump_deployments,
    entry_document_form,
    load_deployments,
)
from gpustack.schemas.models import Model


@pytest.mark.parametrize(
    "fields,expected",
    [
        ({}, "vLLM"),
        ({"backend": None}, "vLLM"),
        ({"backend": ""}, "vLLM"),
        ({"huggingface_filename": "weights.gguf"}, "Custom"),
        ({"backend": "vendor-engine"}, "vendor-engine"),
    ],
)
def test_legacy_import_matches_the_exported_backend(fields, expected):
    raw = dict(
        name="test", source="huggingface", huggingface_repo_id="org/test", **fields
    )
    (loaded,) = load_deployments(yaml.safe_dump([raw]))
    assert not loaded.errors
    assert loaded.entry.backend == expected

    stored = Model(**loaded.entry.model_dump())
    stored.backend = raw.get("backend")
    exported = yaml.safe_load(dump_deployments([stored], set(), {}))
    assert exported["backend"] == expected
    assert stored.backend == raw.get("backend")
    assert diff_entries(exported, entry_document_form(loaded.entry, None)) == []


@pytest.mark.parametrize("backend", ["  ", False])
def test_import_reports_invalid_backend_without_replacing_it(backend):
    raw = dict(name="test", source="local_path", local_path="/model", backend=backend)
    (loaded,) = load_deployments(yaml.safe_dump(raw))
    assert loaded.entry is None
    assert loaded.errors[0].startswith("backend:")
    assert loaded.raw == raw

"""An adapter name SGLang cannot read back is refused when the model is saved."""

import pytest

from gpustack.api.exceptions import BadRequestException
from gpustack.routes.models import validate_and_normalize_lora_list
from gpustack.schemas.models import BackendEnum, LoraListEntry, ModelCreate


def _model(name: str, lora_names: list[str], backend: str = "SGLang") -> ModelCreate:
    return ModelCreate(
        name=name,
        source="huggingface",
        huggingface_repo_id="Qwen/Qwen3-0.6B",
        backend=backend,
        backend_version="1.0.0",
        lora_list=[
            LoraListEntry(
                lora_name=lora_name, source="local_path", local_path="/data/lora"
            )
            for lora_name in lora_names
        ],
    )


def test_sglang_refuses_a_lora_name_holding_the_entry_separator():
    model = _model("qwen3", ["a=b"])

    with pytest.raises(BadRequestException) as exc_info:
        validate_and_normalize_lora_list(model, backend_family=BackendEnum.SGLANG)

    assert "must not contain '='" in exc_info.value.message


def test_sglang_refuses_the_separator_after_the_base_prefix():
    model = _model("qwen3", ["qwen3:a=b"])

    with pytest.raises(BadRequestException) as exc_info:
        validate_and_normalize_lora_list(model, backend_family=BackendEnum.SGLANG)

    assert "must not contain '='" in exc_info.value.message


def test_sglang_keeps_an_ordinary_lora_name():
    model = _model("qwen3", ["adapter1"])

    validate_and_normalize_lora_list(model, backend_family=BackendEnum.SGLANG)

    assert model.lora_list[0].lora_name == "qwen3:adapter1"


def test_another_backend_keeps_the_separator_in_a_lora_name():
    # Only SGLang splits --lora-paths entries on '='; the other backends hand
    # the adapters over as config entries, so the name is left alone.
    model = _model("qwen3", ["a=b"], backend="vLLM")

    validate_and_normalize_lora_list(model, backend_family=BackendEnum.VLLM)

    assert model.lora_list[0].lora_name == "qwen3:a=b"

import asyncio
from unittest.mock import AsyncMock
from types import SimpleNamespace

import pytest

from gpustack.scheduler import calculator, scheduler
from gpustack.schemas.models import CategoryEnum, SourceEnum, Model
from tests.utils.model import new_model


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "categories,expected", [([], ["video"]), (["image"], ["image"])]
)
@pytest.mark.parametrize("shape", ["dict", "list"])
async def test_video_artifact_classification_preserves_explicit_categories(
    monkeypatch, categories, expected, shape
):
    index = {"_diffusers_version": "0.32", "_class_name": "WanPipeline"}
    monkeypatch.setattr(
        calculator,
        "get_diffusers_model_index",
        lambda *a, **k: index if shape == "dict" else [index],
    )
    model = new_model(
        1, "custom-alias", categories=categories, huggingface_repo_id="org/custom"
    )
    assert await scheduler.evaluate_diffusion_model(model)
    assert model.categories == expected


@pytest.mark.asyncio
async def test_remote_local_path_video_index_is_preserved(monkeypatch):
    monkeypatch.setattr(calculator, "get_diffusers_model_index", lambda *a, **k: None)
    read = AsyncMock(
        return_value={
            "_diffusers_version": "0.32",
            "_class_name": "WanImageToVideoPipeline",
        }
    )
    monkeypatch.setattr(calculator, "read_local_path_file_from_workers", read)
    model = Model(
        id=1,
        name="local",
        source=SourceEnum.LOCAL_PATH,
        local_path="/worker/model",
        categories=["image"],
    )
    workers = [object()]
    assert await scheduler.evaluate_diffusion_model(model, workers)
    assert model.categories == [CategoryEnum.IMAGE]
    read.assert_awaited_once_with(
        model, "model_index.json", workers, missing_ok=True, backend_family=None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("categories", [[], ["image"], ["video"]])
async def test_known_h3_source_preserves_explicit_categories(monkeypatch, categories):
    read = AsyncMock(side_effect=AssertionError("Known source needs no inspection"))
    monkeypatch.setattr(scheduler, "get_diffusers_model_index_with_workers", read)
    model = new_model(
        1, "h3", categories=categories, huggingface_repo_id="MiniMaxAI/MiniMax-H3"
    )
    assert await scheduler.evaluate_diffusion_model(model)
    assert model.categories == (categories or [CategoryEnum.VIDEO])
    read.assert_not_awaited()


@pytest.mark.asyncio
async def test_manual_video_category_does_not_require_known_pipeline(monkeypatch):
    read = AsyncMock(side_effect=AssertionError("Explicit video needs no discovery"))
    monkeypatch.setattr(scheduler, "get_diffusers_model_index_with_workers", read)
    model = new_model(
        1, "custom", huggingface_repo_id="org/custom", categories=["video"]
    )
    assert await scheduler.evaluate_pretrained_config(model)
    assert model.categories == ["video"]
    read.assert_not_awaited()


@pytest.mark.asyncio
async def test_video_named_image_and_vision_models_are_not_reclassified(monkeypatch):
    read = AsyncMock(
        return_value={"_diffusers_version": "1", "_class_name": "FluxPipeline"}
    )
    monkeypatch.setattr(scheduler, "get_diffusers_model_index_with_workers", read)
    image = new_model(
        1, "wan-video-alias", huggingface_repo_id="org/custom", categories=["image"]
    )
    assert await scheduler.evaluate_diffusion_model(image)
    assert image.categories == ["image"]
    vision = new_model(
        2, "video-understanding", huggingface_repo_id="org/custom", categories=["llm"]
    )
    assert not await scheduler.evaluate_diffusion_model(vision)
    assert vision.categories == ["llm"]
    assert read.await_count == 1


@pytest.mark.asyncio
async def test_remote_video_metadata_uses_only_model_cluster_workers(monkeypatch):
    model = Model(
        id=1,
        name="local",
        source=SourceEnum.LOCAL_PATH,
        local_path="/worker/model",
        cluster_id=7,
    )
    selected = SimpleNamespace(cluster_id=7)
    other = SimpleNamespace(cluster_id=8)
    monkeypatch.setattr(calculator, "get_diffusers_model_index", lambda *a, **k: None)
    read = AsyncMock(
        return_value={"_diffusers_version": "1", "_class_name": "WanPipeline"}
    )
    monkeypatch.setattr(calculator, "read_local_path_file_from_workers", read)
    await calculator.get_diffusers_model_index_with_workers(model, [selected, other])
    read.assert_awaited_once_with(
        model, "model_index.json", [selected], missing_ok=True, backend_family=None
    )


@pytest.mark.asyncio
async def test_worker_metadata_timeout_is_logged_and_remains_retryable(
    monkeypatch, caplog
):
    model = Model(
        id=1, name="local", source=SourceEnum.LOCAL_PATH, local_path="/worker/model"
    )
    monkeypatch.setattr(calculator, "get_diffusers_model_index", lambda *a, **k: None)
    monkeypatch.setattr(calculator, "_DIFFUSERS_INDEX_TIMEOUT_SECONDS", 0.01)

    async def slow_read(*args, **kwargs):
        await asyncio.sleep(60)

    monkeypatch.setattr(calculator, "read_local_path_file_from_workers", slow_read)
    with pytest.raises(TimeoutError):
        await calculator.get_diffusers_model_index_with_workers(model, [object()])
    assert "Timed out inspecting Diffusers metadata for model 1" in caplog.text
    assert "/worker/model" in caplog.text


@pytest.mark.asyncio
async def test_missing_workers_cannot_confirm_local_metadata_absence(
    monkeypatch, tmp_path
):
    model = Model(
        id=1, name="local", source=SourceEnum.LOCAL_PATH, local_path=str(tmp_path)
    )
    monkeypatch.setattr(calculator, "get_diffusers_model_index", lambda *a, **k: None)
    with pytest.raises(ValueError, match="No workers are available"):
        await calculator.get_diffusers_model_index_with_workers(model, [])


@pytest.mark.asyncio
async def test_metadata_failure_without_a_model_id_keeps_its_diagnostic(
    monkeypatch, caplog
):
    model = SimpleNamespace(source=SourceEnum.HUGGING_FACE, readable_source="org/model")

    def unavailable(*args, **kwargs):
        raise ConnectionError("hub unavailable")

    monkeypatch.setattr(calculator, "get_diffusers_model_index", unavailable)
    with pytest.raises(ConnectionError, match="hub unavailable"):
        await calculator.get_diffusers_model_index_with_workers(model)
    assert "org/model" in caplog.text
    assert "ConnectionError" in caplog.text
    assert "hub unavailable" not in caplog.text


@pytest.mark.asyncio
async def test_stale_video_metadata_is_reported_without_skipping_model_evaluation(
    monkeypatch,
):
    model = new_model(
        1,
        "image",
        huggingface_repo_id="org/image",
        categories=["image"],
        meta={"video": {"family": "minimax_h3", "source_index": "old-source"}},
    )
    monkeypatch.setattr(
        scheduler,
        "get_diffusers_model_index_with_workers",
        AsyncMock(return_value=None),
    )
    config = AsyncMock(return_value=SimpleNamespace(architectures=["ImageModel"]))
    monkeypatch.setattr(scheduler, "get_pretrained_config_with_workers", config)
    monkeypatch.setattr(scheduler, "detect_model_type", lambda _: CategoryEnum.IMAGE)
    monkeypatch.setattr(scheduler, "get_model_meta", lambda _: None)
    monkeypatch.setattr(scheduler, "pd_layout_config", AsyncMock(return_value=None))
    monkeypatch.setattr(scheduler, "environment_pairing_factors", lambda *a, **k: [])
    monkeypatch.setattr(scheduler, "_record_pd_connector_variant", lambda *a: False)
    monkeypatch.setattr(
        scheduler, "set_model_gpus_per_replica", lambda _, *, backend_family: False
    )

    assert await scheduler.evaluate_pretrained_config(model)
    config.assert_awaited_once()
    assert "video" not in model.meta
    assert model.categories == ["image"]

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gpustack.scheduler.evaluator import evaluate_model_metadata
from gpustack.schemas.model_sets import ModelSpec
from gpustack.schemas.models import SourceEnum
from gpustack.utils.hub import is_repo_cached, list_repo


def _list_repo(repo_id, root_dir_only):
    fs = MagicMock()
    fs.ls.return_value = [{"name": f"{repo_id}/config.json", "size": 1}]
    with patch("gpustack.utils.hub.HfFileSystem", return_value=fs):
        list_repo(repo_id, SourceEnum.HUGGING_FACE, root_dir_only=root_dir_only)


@pytest.mark.parametrize("root_dir_only", [False, True])
def test_a_listed_repo_counts_as_cached(config, root_dir_only):
    repo_id = f"org/listed-{root_dir_only}"
    _list_repo(repo_id, root_dir_only)

    assert is_repo_cached(repo_id, SourceEnum.HUGGING_FACE)


def test_an_unlisted_repo_does_not_count_as_cached(config):
    _list_repo("org/listed", False)

    assert not is_repo_cached("org/unlisted", SourceEnum.HUGGING_FACE)


@pytest.mark.asyncio
async def test_evaluation_of_a_cached_repo_does_not_need_the_hub(config):
    repo_id = "org/air-gapped"
    _list_repo(repo_id, True)
    spec = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id=repo_id,
        backend="vLLM",
        replicas=1,
    )

    with (
        patch(
            "gpustack.scheduler.evaluator.auth_check",
            side_effect=ConnectionError("huggingface.co is unreachable"),
        ) as auth_check,
        patch(
            "gpustack.scheduler.evaluator.scheduler.evaluate_pretrained_config",
            new=AsyncMock(return_value=True),
        ),
    ):
        result = await evaluate_model_metadata(config, spec, [])

    assert result == (True, [])
    auth_check.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("hub", ["hf", "ms"])
async def test_gguf_refreshes_a_stale_listing_only_on_missing_filename(config, hub):
    from gpustack.scheduler.calculator import _gguf_parser_command_args_from_source
    from tests.utils.model import new_model

    repo = f"org/stale-{hub}"
    pattern = "new-*.gguf"
    if hub == "hf":
        model = new_model(
            1, "test", huggingface_repo_id=repo, huggingface_filename=pattern
        )
        api = patch("gpustack.utils.hub.HfFileSystem")
        expected = ["--hf-repo", repo, "--hf-file", "new-q4.gguf"]
    else:
        model = new_model(
            1, "test", model_scope_model_id=repo, model_scope_file_path=pattern
        )
        api = patch("gpustack.utils.hub.HubApi")
        expected = ["--ms-repo", repo, "--ms-file", "new-q4.gguf"]

    with api as client:
        if hub == "hf":
            listing = client.return_value.ls
            listing.side_effect = [
                [{"name": f"{repo}/{name}", "size": 1}]
                for name in ["old.gguf", "new-q4.gguf"]
            ]
        else:
            listing = client.return_value.get_model_files
            listing.side_effect = [
                [{"Path": name, "Size": 1}] for name in ["old.gguf", "new-q4.gguf"]
            ]

        list_repo(repo, model.source)
        for _ in range(2):
            assert await _gguf_parser_command_args_from_source(model) == expected
        assert listing.call_count == 2


@pytest.mark.asyncio
async def test_gguf_unknown_filename_reports_pattern_without_retrying_fresh_listing(
    config,
):
    from gpustack.scheduler.calculator import _gguf_parser_command_args_from_source
    from tests.utils.model import make_model

    model = make_model(repo_id="org/missing", huggingface_filename="absent.gguf")
    with patch("gpustack.utils.hub.HfFileSystem") as fs:
        fs.return_value.ls.return_value = []
        with pytest.raises(
            Exception, match=r"File absent\.gguf not found in org/missing"
        ):
            await _gguf_parser_command_args_from_source(model)
        fs.return_value.ls.assert_called_once()

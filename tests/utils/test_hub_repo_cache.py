from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from cachetools import TTLCache
from huggingface_hub import HfApi, RepoFile

from gpustack.scheduler.evaluator import evaluate_model_metadata
from gpustack.schemas.model_sets import ModelSpec
from gpustack.schemas.models import SourceEnum
from gpustack.utils import hub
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


def test_required_filename_refreshes_hugging_face_directory_cache(config):
    repo = "org/hf-directory-cache"
    source = SourceEnum.HUGGING_FACE
    old = RepoFile(path="old.gguf", oid="a" * 40, size=1)
    new = RepoFile(path="new.gguf", oid="b" * 40, size=2)

    with (
        patch.object(HfApi, "repo_info"),
        patch.object(HfApi, "list_repo_tree", side_effect=[[old], [old, new]]) as tree,
    ):
        assert list_repo(repo, source, required_filename="old.gguf") == [
            {"name": "old.gguf", "size": 1}
        ]
        for _ in range(2):
            files = list_repo(repo, source, required_filename="new.gguf")
            assert {"name": "new.gguf", "size": 2} in files
        assert tree.call_count == 2


@pytest.mark.asyncio
async def test_gguf_unknown_filename_reports_pattern_without_retrying_fresh_listing(
    config,
):
    from gpustack.scheduler.calculator import _gguf_parser_command_args_from_source
    from tests.utils.model import make_model

    model = make_model(repo_id="org/missing", huggingface_filename="absent.gguf")
    with patch("gpustack.utils.hub.HfFileSystem") as fs:
        fs.return_value.ls.return_value = []
        for _ in range(2):
            with pytest.raises(
                Exception, match=r"File absent\.gguf not found in org/missing"
            ):
                await _gguf_parser_command_args_from_source(model)
        fs.return_value.ls.assert_called_once()


@pytest.mark.parametrize("other_depth", [False, True])
def test_confirmed_miss_only_suppresses_same_pattern_and_listing(config, other_depth):
    repo = f"org/quantizations-{other_depth}"
    source = SourceEnum.HUGGING_FACE
    _list_repo(repo, False)
    if other_depth:
        _list_repo(repo, True)
    with patch("gpustack.utils.hub.HfFileSystem") as fs:
        listing = fs.return_value.ls
        listing.return_value = []
        for _ in range(2):
            assert list_repo(repo, source, required_filename="q4-*.gguf") == []
        listing.assert_called_once()

        quant = "q4" if other_depth else "q8"
        listing.return_value = [{"name": f"{repo}/{quant}-new.gguf", "size": 1}]
        files = list_repo(
            repo, source, root_dir_only=other_depth, required_filename=f"{quant}-*.gguf"
        )
        assert files == [{"name": f"{quant}-new.gguf", "size": 1}]
        assert listing.call_count == 2


@pytest.mark.parametrize("found", [True, False])
def test_concurrent_lookups_share_refresh_only_for_the_same_listing(config, found):
    repo = f"org/concurrent-{found}"
    source = SourceEnum.HUGGING_FACE
    _list_repo(repo, False)
    started, waiting, release = Event(), Event(), Event()
    load = hub.load_cache

    def read_cache(*args):
        result = load(*args)
        if started.is_set():
            waiting.set()
        return result

    def fetch(path, **kwargs):
        if path == repo:
            started.set()
            assert release.wait(10)
        return [{"name": f"{path}/new.gguf", "size": 1}] if found else []

    def lookup(path, pattern="new.gguf"):
        return list_repo(path, source, required_filename=pattern)

    with (
        patch.object(hub, "load_cache", read_cache),
        patch.object(hub, "HfFileSystem") as fs,
        ThreadPoolExecutor(max_workers=3) as pool,
    ):
        fs.return_value.ls.side_effect = fetch
        first = pool.submit(lookup, repo)
        try:
            assert started.wait(10)
            # A successful listing can satisfy a different pattern too.
            second = pool.submit(lookup, repo, "new*.gguf" if found else "new.gguf")
            assert waiting.wait(10)
            other = pool.submit(lookup, f"{repo}-other")
            expected = [{"name": "new.gguf", "size": 1}] if found else []
            assert other.result(timeout=10) == expected
        finally:
            release.set()

        assert first.result(timeout=10) == second.result(timeout=10) == expected
        assert fs.return_value.ls.call_count == 2


def test_failed_refresh_can_be_retried_immediately(config):
    repo = "org/retry-refresh"
    _list_repo(repo, False)
    with patch("gpustack.utils.hub.HfFileSystem") as fs:
        fs.return_value.ls.side_effect = [
            ConnectionError("hub unavailable"),
            [{"name": f"{repo}/new.gguf", "size": 1}],
        ]
        with pytest.raises(ConnectionError, match="hub unavailable"):
            list_repo(repo, SourceEnum.HUGGING_FACE, required_filename="new.gguf")
        files = list_repo(repo, SourceEnum.HUGGING_FACE, required_filename="new.gguf")
        assert files == [{"name": "new.gguf", "size": 1}]


def test_confirmed_miss_expires_without_extending_on_retries(config, monkeypatch):
    now = 0
    misses = hub._repo_listing_misses
    monkeypatch.setattr(
        hub,
        "_repo_listing_misses",
        TTLCache(maxsize=misses.maxsize, ttl=misses.ttl, timer=lambda: now),
    )
    repo = "org/late-upload"
    with patch("gpustack.utils.hub.HubApi") as api:
        listing = api.return_value.get_model_files
        listing.side_effect = [[], [{"Path": "new.gguf", "Size": 1}]]
        for second in (0, 119):
            now = second
            files = list_repo(
                repo, SourceEnum.MODEL_SCOPE, required_filename="new.gguf"
            )
            assert files == []
        now = 120
        files = list_repo(repo, SourceEnum.MODEL_SCOPE, required_filename="new.gguf")
        assert files == [{"name": "new.gguf", "size": 1}]
        assert listing.call_count == 2

import sys

import pytest

from gpustack.utils.file import get_sharded_file_paths

_NO_WINDOWS_WILDCARDS = pytest.mark.skipif(
    sys.platform == "win32", reason="'*' and '?' are not valid Windows file names"
)


def _touch_shards(directory, prefix, total=3, extension="gguf"):
    directory.mkdir(parents=True, exist_ok=True)
    paths = [
        directory / f"{prefix}-{index:05d}-of-{total:05d}.{extension}"
        for index in range(1, total + 1)
    ]
    for path in paths:
        path.touch()
    return paths


def test_returns_input_when_not_sharded(tmp_path):
    path = tmp_path / "model.gguf"
    path.touch()

    assert get_sharded_file_paths(str(path)) == [str(path)]


def test_collects_all_shards_from_any_shard(tmp_path):
    shards = _touch_shards(tmp_path, "model")

    assert get_sharded_file_paths(str(shards[0])) == [str(p) for p in shards]


@pytest.mark.parametrize("extension", ["gguf", "safetensors"])
def test_collects_only_the_selected_shard_set(tmp_path, extension):
    shards = _touch_shards(tmp_path, "model", total=2, extension=extension)
    _touch_shards(tmp_path, "model", total=3, extension=extension)
    _touch_shards(tmp_path, "model-q4", total=2, extension=extension)
    (tmp_path / f"model-draft-of-00002.{extension}").touch()

    assert get_sharded_file_paths(str(shards[1])) == [str(p) for p in shards]


def test_shard_sidecar_is_not_a_shard(tmp_path):
    shards = _touch_shards(tmp_path, "model")
    sidecar = str(shards[0]) + ".sha256"

    assert get_sharded_file_paths(sidecar) == [sidecar]


@pytest.mark.parametrize(
    "directory, prefix",
    [
        ("models [v2]", "model"),
        ("models", "model[q4]"),
        pytest.param("models", "model*", marks=_NO_WINDOWS_WILDCARDS),
        pytest.param("models?", "model?", marks=_NO_WINDOWS_WILDCARDS),
    ],
)
def test_names_with_glob_characters_are_matched_literally(tmp_path, directory, prefix):
    shards = _touch_shards(tmp_path / directory, prefix)
    _touch_shards(tmp_path / directory, "other")

    assert get_sharded_file_paths(str(shards[1])) == [str(p) for p in shards]

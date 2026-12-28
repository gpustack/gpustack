"""Unit tests for downloader file selection and ordering.

The first entry of the returned paths feeds the instance resolved_path;
main weights must always precede mmproj projector files.
"""

import asyncio
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gpustack.schemas.models import SourceEnum


class _NullLock:
    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_hf_download_file_keeps_main_file_first(monkeypatch, tmp_path):
    from gpustack.worker import downloaders

    # Simulate a user pattern that matches both the projector and the main
    # weights, with the projector leading (alphabetical sort would keep it).
    matching = [
        "mmproj-vllm-d3-mini-Q8_0.gguf",
        "vllm-d3-mini-BF16.gguf",
    ]
    monkeypatch.setattr(downloaders, 'HeartbeatSoftFileLock', _NullLock)
    monkeypatch.setattr(
        downloaders,
        'match_hugging_face_files',
        lambda repo_id, filename, extra_filename, token: matching,
    )

    def fake_download(repo_id, filename, token, local_dir, tqdm_class):
        path = os.path.join(str(local_dir), filename)
        with open(path, 'wb') as f:
            f.write(b'0' * 16)
        return path

    monkeypatch.setattr(
        downloaders,
        'hf_hub_download',
        fake_download,
    )

    got = downloaders.HfDownloader.download_file(
        repo_id='ggml-org/vllm-d3-mini-GGUF',
        filename='*.gguf',
        local_dir=str(tmp_path),
    )

    assert got == [
        str(tmp_path) + "/vllm-d3-mini-BF16.gguf",
        str(tmp_path) + "/mmproj-vllm-d3-mini-Q8_0.gguf",
    ]


@pytest.mark.parametrize("source", [SourceEnum.HUGGING_FACE, SourceEnum.MODEL_SCOPE])
def test_tokenizer_download_uses_only_whitelisted_files_and_reuses_cache(
    monkeypatch, tmp_path, source
):
    from gpustack.worker import downloaders

    model = _tokenizer_model_file(source)
    contents = {
        'quantized/tokenizer.json': b'{"version":"1.0"}',
        'quantized/tokenizer_config.json': b'{}',
        'quantized/chat_template.jinja': b'{{ messages }}',
    }
    files = [
        downloaders.FileEntry(name, len(data)) for name, data in contents.items()
    ] + [
        downloaders.FileEntry('quantized/model-1.gguf', 1 << 30),
        downloaders.FileEntry('quantized/model.safetensors', 1 << 30),
        downloaders.FileEntry('quantized/tokenizer.py', 4096),
        downloaders.FileEntry('tokenizer_config.json', 2),
        downloaders.FileEntry('../tokenizer.json', 2),
    ]
    cache_key = f"{'a' * 64}-{model.id}"
    real_cache = tmp_path / 'actual-cache'
    real_cache.mkdir()
    cache_alias = tmp_path / 'cache'
    cache_alias.symlink_to(real_cache, target_is_directory=True)
    destination = cache_alias / "_tokenizers" / cache_key
    downloads = []

    def fetch(name, local_dir):
        assert not destination.exists()
        downloads.append(name)
        path = Path(local_dir) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents[name])
        (Path(local_dir) / 'download.metadata').write_text('SDK metadata')
        return str(path.resolve())

    if source == SourceEnum.HUGGING_FACE:
        api = Mock()
        api.repo_info.return_value = SimpleNamespace(sha="commit", siblings=files)
        monkeypatch.setattr(downloaders, "HfApi", Mock(return_value=api))

        def hf_download(*, repo_id, filename, revision, token, local_dir):
            assert repo_id == 'example/model' and token == 'hf-test'
            assert revision == 'commit'
            return fetch(filename, local_dir)

        monkeypatch.setattr(downloaders, "hf_hub_download", hf_download)
    else:
        monkeypatch.setattr(
            downloaders.ModelScopeDownloader,
            "get_model_file_info",
            Mock(return_value=files),
        )

        def ms_download(*, model_id, file_path, revision, local_dir):
            assert model_id == 'example/model'
            assert revision == downloaders.DEFAULT_MODEL_REVISION
            return fetch(file_path, local_dir)

        monkeypatch.setattr(downloaders, "model_file_download", ms_download)

    got, size = downloaders.download_tokenizer(
        model, str(cache_alias), 'hf-test', Mock()
    )

    assert got == destination
    assert set(downloads) == contents.keys()
    assert size == sum(len(data) for data in contents.values())
    assert got.stat().st_mode & 0o777 == 0o555
    assert {asset.name for asset in got.iterdir()} == {
        Path(name).name for name in contents
    }
    assert all(asset.stat().st_mode & 0o777 == 0o444 for asset in got.iterdir())
    # A reused snapshot is resealed for the Router's unprivileged reader.
    got.chmod(0o700)
    (got / 'tokenizer.json').chmod(0o600)
    assert downloaders.download_tokenizer(
        model, str(cache_alias), 'hf-test', Mock()
    ) == (
        got,
        size,
    )
    assert len(downloads) == len(contents)
    assert got.stat().st_mode & 0o777 == 0o555
    assert all(asset.stat().st_mode & 0o777 == 0o444 for asset in got.iterdir())
    assert got.parent.stat().st_mode & 0o777 == 0o700
    assert list(got.parent.iterdir()) == [got]

    downloaders.delete_tokenizer_cache(model, str(cache_alias))
    assert not got.exists()


def test_tokenizer_download_without_repository_listing_is_reported(
    monkeypatch, tmp_path
):
    from gpustack.utils.model_tokenizer import TokenizerAssetError
    from gpustack.worker import downloaders

    api = Mock()
    api.repo_info.return_value = SimpleNamespace(sha="commit", siblings=None)
    monkeypatch.setattr(downloaders, "HfApi", Mock(return_value=api))

    with pytest.raises(TokenizerAssetError):
        downloaders.download_tokenizer(
            _tokenizer_model_file(), str(tmp_path), None, Mock()
        )


def _tokenizer_model_file(source=SourceEnum.HUGGING_FACE):
    from gpustack.schemas.model_files import (
        TOKENIZER_ONLY_SOURCE_INDEX_PREFIX,
        ModelFile,
    )

    coordinates = (
        {
            'huggingface_repo_id': 'example/model',
            'huggingface_filename': 'quantized/*.gguf',
        }
        if source == SourceEnum.HUGGING_FACE
        else {
            'model_scope_model_id': 'example/model',
            'model_scope_file_path': 'quantized/*.gguf',
        }
    )
    return ModelFile(
        id=4,
        worker_id=2,
        source=source,
        source_index=TOKENIZER_ONLY_SOURCE_INDEX_PREFIX + 'a' * 64,
        **coordinates,
    )


@pytest.mark.parametrize('failure', ['symlink', 'size_limit', 'cancelled'])
def test_failed_tokenizer_download_does_not_publish(monkeypatch, tmp_path, failure):
    from gpustack.utils.model_tokenizer import MAX_TOKENIZER_BYTES, TokenizerAssetError
    from gpustack.worker import downloaders

    filenames = [
        f'quantized/{name}' for name in ('tokenizer.json', 'tokenizer_config.json')
    ]
    listings = [
        downloaders.FileEntry(filenames[0], 2),
        downloaders.FileEntry(
            filenames[1], MAX_TOKENIZER_BYTES if failure == 'size_limit' else 2
        ),
        downloaders.FileEntry('quantized/model.gguf', 1 << 30),
    ]
    api = Mock()
    api.repo_info.return_value = SimpleNamespace(sha='commit', siblings=listings)
    monkeypatch.setattr(downloaders, 'HfApi', Mock(return_value=api))
    untouched = tmp_path / 'outside.json'
    untouched.write_bytes(b'{}')
    calls = []

    def download(*, filename, local_dir, **other):
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        if failure == 'symlink':
            path.symlink_to(untouched)
        else:
            path.write_bytes(b'{}')
        calls.append(filename)
        return str(path)

    def check_cancel():
        if failure == 'cancelled' and calls:
            raise asyncio.CancelledError()

    monkeypatch.setattr(downloaders, 'hf_hub_download', download)
    expected_error = (
        asyncio.CancelledError if failure == 'cancelled' else TokenizerAssetError
    )
    with pytest.raises(expected_error):
        downloaders.download_tokenizer(
            _tokenizer_model_file(), str(tmp_path), None, check_cancel
        )

    assert list((tmp_path / '_tokenizers').iterdir()) == []
    assert untouched.read_bytes() == b'{}'
    if failure == 'size_limit':
        assert not calls


def test_modelscope_tokenizer_download_rejects_sha256_mismatch_with_same_size(
    monkeypatch, tmp_path
):
    from gpustack.utils.model_tokenizer import TokenizerAssetError
    from gpustack.worker import downloaders

    expected_tokenizer = b'{"version":"1.0"}'
    drifted_tokenizer = b'{"version":"2.0"}'
    assert len(expected_tokenizer) == len(drifted_tokenizer)
    config_bytes = b'{}'
    files = [
        downloaders.FileEntry(
            'quantized/tokenizer.json',
            len(expected_tokenizer),
            sha256=hashlib.sha256(expected_tokenizer).hexdigest(),
        ),
        downloaders.FileEntry(
            'quantized/tokenizer_config.json',
            len(config_bytes),
            sha256=hashlib.sha256(config_bytes).hexdigest(),
        ),
        downloaders.FileEntry('quantized/model.gguf', 1 << 30),
    ]
    monkeypatch.setattr(
        downloaders.ModelScopeDownloader,
        'get_model_file_info',
        Mock(return_value=files),
    )

    def ms_download(*, model_id, file_path, revision, local_dir):
        assert model_id == 'example/model'
        assert revision == downloaders.DEFAULT_MODEL_REVISION
        path = Path(local_dir) / file_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(
            drifted_tokenizer if file_path.endswith('tokenizer.json') else config_bytes
        )
        return str(path.resolve())

    monkeypatch.setattr(downloaders, 'model_file_download', ms_download)

    with pytest.raises(
        TokenizerAssetError, match='differs from its repository metadata'
    ):
        downloaders.download_tokenizer(
            _tokenizer_model_file(SourceEnum.MODEL_SCOPE),
            str(tmp_path),
            None,
            Mock(),
        )

    assert list((tmp_path / '_tokenizers').iterdir()) == []

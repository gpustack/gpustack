"""Generation-local tokenizer snapshots for ordinary SGLang Routers."""

import shutil
import stat
from pathlib import Path

import pytest

from gpustack.utils.model_tokenizer import MAX_TOKENIZER_BYTES, TokenizerAssetError
from gpustack.worker.tokenizer_assets import (
    cleanup_sglang_tokenizer,
    prepare_sglang_tokenizer,
    validate_tokenizer_directory,
)


@pytest.fixture
def model(tmp_path):
    root = tmp_path / 'model'
    root.mkdir(mode=0o700)
    for name in ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja'):
        (root / name).write_text('{}')
        (root / name).chmod(0o600)
    (root / 'model.safetensors').write_bytes(b'weights')
    (root / '.credentials').write_text('private')
    return root


@pytest.fixture
def identity(tmp_path):
    return (str(tmp_path / 'cache'), 2, 15, 0)


def test_router_gets_only_sealed_tokenizer_files(identity, model):
    assets = prepare_sglang_tokenizer(*identity, str(model))
    assert assets == Path(identity[0]) / '_tokenizers/sglang-smg/2/15-r0/assets'
    assert validate_tokenizer_directory(assets) == assets
    assert stat.S_IMODE(assets.stat().st_mode) == 0o555
    assert stat.S_IMODE((Path(identity[0]) / '_tokenizers').stat().st_mode) == 0o700
    assert {p.name for p in assets.iterdir()} == {
        'tokenizer.json',
        'tokenizer_config.json',
        'chat_template.jinja',
    }
    for asset in assets.iterdir():
        source = model / asset.name
        assert asset.read_bytes() == source.read_bytes()
        assert not asset.samefile(source)
        assert stat.S_IMODE(asset.stat().st_mode) == 0o444
        assert stat.S_IMODE(source.stat().st_mode) == 0o600
    inode = assets.stat().st_ino
    assert prepare_sglang_tokenizer(*identity, str(model)).stat().st_ino == inode


@pytest.mark.parametrize('source', [None, 'model', '/', '/tmp/../', '/bad\0directory'])
def test_router_requires_a_resolved_model_directory(identity, source):
    with pytest.raises(TokenizerAssetError):
        prepare_sglang_tokenizer(*identity, source)


@pytest.mark.parametrize(
    'fault',
    ['file', 'link', 'linked-directory', 'auto_map', 'oversize', 'invalid', 'missing'],
)
def test_router_rejects_unsafe_or_unusable_model_files(identity, model, fault):
    path = model
    asset = model / 'tokenizer.json'
    if fault == 'file':
        path = model / 'model.safetensors'
    elif fault == 'link':
        asset.unlink()
        asset.symlink_to(model / 'tokenizer_config.json')
    elif fault == 'linked-directory':
        path = model.parent / 'alias'
        path.symlink_to(model, target_is_directory=True)
    elif fault == 'auto_map':
        (model / 'tokenizer_config.json').write_text('{"auto_map":{"key":"custom"}}')
    elif fault == 'oversize':
        with asset.open('wb') as stream:
            stream.truncate(MAX_TOKENIZER_BYTES + 1)
    elif fault == 'invalid':
        asset.write_text('private value')
    elif fault == 'missing':
        asset.unlink()
    with pytest.raises(TokenizerAssetError) as error:
        prepare_sglang_tokenizer(*identity, str(path))
    assert str(model.parent) not in str(error.value)
    assert 'private value' not in str(error.value)
    assert not list(Path(identity[0]).rglob('assets'))


@pytest.mark.parametrize(
    'fault', ['path', 'source', 'data', 'mode', 'extra', 'link', 'digest']
)
def test_router_does_not_replace_an_inconsistent_snapshot(identity, model, fault):
    assets = prepare_sglang_tokenizer(*identity, str(model))
    inode = assets.stat().st_ino
    asset = assets / 'tokenizer.json'
    if fault == 'path':
        model = shutil.copytree(model, model.parent / 'other')
    elif fault == 'source':
        (model / 'tokenizer.json').write_text('{"changed":true}')
    elif fault == 'data':
        asset.chmod(0o600)
        asset.write_text('{"changed":true}')
        asset.chmod(0o444)
    elif fault == 'mode':
        asset.chmod(0o644)
    elif fault == 'digest':
        (assets.parent / 'digest').write_bytes(b'corrupt')
    else:
        assets.chmod(0o755)
        if fault == 'extra':
            (assets / 'weights').write_bytes(b'weights')
        else:
            asset.unlink()
            asset.symlink_to(model / 'tokenizer.json')
        assets.chmod(0o555)
    with pytest.raises(TokenizerAssetError):
        prepare_sglang_tokenizer(*identity, str(model))
    assert assets.stat().st_ino == inode


def test_cleanup_is_scoped_to_the_retired_generation(identity, model):
    path = prepare_sglang_tokenizer(*identity, str(model))
    peers = [
        prepare_sglang_tokenizer(identity[0], worker, instance, restart, str(model))
        for worker, instance, restart in ((2, 15, 1), (2, 16, 0), (3, 15, 0))
    ]
    other = Path(identity[0]) / '_tokenizers' / 'pd-tokenizer'
    other.mkdir()
    cleanup_sglang_tokenizer(*identity)
    cleanup_sglang_tokenizer(*identity)
    assert not path.parent.exists()
    assert other.is_dir()
    assert all(validate_tokenizer_directory(peer) == peer for peer in peers)
    assert (model / 'model.safetensors').read_bytes() == b'weights'


@pytest.mark.parametrize('during_prepare', [True, False])
def test_interrupted_staging_cleanup_is_generation_local(
    identity, model, during_prepare
):
    root = Path(identity[0]) / '_tokenizers/sglang-smg/2'
    abandoned = root / '.15-r0.staging-abandoned'
    sibling = root / '.15-r1.staging-busy'
    (abandoned / 'assets').mkdir(parents=True)
    (abandoned / 'assets/tokenizer.json').write_text('{}')
    (abandoned / 'assets').chmod(0o555)
    sibling.mkdir()
    if during_prepare:
        assert prepare_sglang_tokenizer(*identity, str(model)).is_dir()
    else:
        cleanup_sglang_tokenizer(*identity)
    assert not abandoned.exists()
    assert sibling.is_dir()


@pytest.mark.parametrize('ids', [(0, 1, 0), (1, '../other', 0), (1, 2, -1)])
def test_invalid_snapshot_identity_cannot_create_or_clean_a_cache(identity, model, ids):
    with pytest.raises(TokenizerAssetError):
        prepare_sglang_tokenizer(identity[0], *ids, str(model))
    with pytest.raises(TokenizerAssetError):
        cleanup_sglang_tokenizer(identity[0], *ids)
    assert not Path(identity[0]).exists()


@pytest.mark.parametrize('part', ['_tokenizers', 'sglang-smg', '2', '15-r0', 'assets'])
def test_cleanup_never_follows_links_to_other_directories(identity, model, part):
    path = Path(identity[0])
    for component in ('_tokenizers', 'sglang-smg', '2', '15-r0', 'assets'):
        path = path / component
        if component == part:
            break
    path.parent.mkdir(parents=True)
    path.symlink_to(model, target_is_directory=True)
    with pytest.raises(TokenizerAssetError):
        prepare_sglang_tokenizer(*identity, str(model))
    with pytest.raises(TokenizerAssetError):
        cleanup_sglang_tokenizer(*identity)
    assert (model / 'model.safetensors').read_bytes() == b'weights'
    assert stat.S_IMODE(model.stat().st_mode) == 0o700


def test_failed_publication_leaves_no_partial_snapshot(identity, model, monkeypatch):
    def reject(*_args):
        raise OSError('sensitive filesystem failure')

    with monkeypatch.context() as patch:
        patch.setattr(Path, 'rename', reject)
        with pytest.raises(TokenizerAssetError) as error:
            prepare_sglang_tokenizer(*identity, str(model))
    assert 'sensitive' not in str(error.value)
    assert not list(Path(identity[0]).rglob('assets'))
    assert prepare_sglang_tokenizer(*identity, str(model)).is_dir()

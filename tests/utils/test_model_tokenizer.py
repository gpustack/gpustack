import pytest


def test_router_reads_only_tokenizer_assets(tmp_path):
    from gpustack.utils.model_tokenizer import read_tokenizer_files

    assets = {"tokenizer.json": b'{"model": {}}', "tokenizer_config.json": b'{}'}
    for name, contents in assets.items():
        (tmp_path / name).write_bytes(contents)
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "modeling_custom.py").write_bytes(b"model code")

    assert read_tokenizer_files(tmp_path, router="SGLang Router") == assets


@pytest.mark.parametrize(
    "filename, contents, message",
    [
        ("tokenizer.json", b"{", "valid tokenizer JSON"),
        (
            "tokenizer_config.json",
            b'{"auto_map": {"AutoTokenizer": "code.X"}}',
            "custom tokenizer code",
        ),
        ("tokenizer_config.json", None, "requires tokenizer.json"),
    ],
)
def test_router_rejects_invalid_tokenizer_assets(tmp_path, filename, contents, message):
    from gpustack.utils.model_tokenizer import TokenizerAssetError, read_tokenizer_files

    for name in ["tokenizer.json", "tokenizer_config.json"]:
        path = tmp_path / name
        if name != filename:
            path.write_bytes(b"{}")
        elif contents is not None:
            path.write_bytes(contents)
    with pytest.raises(TokenizerAssetError, match=message):
        read_tokenizer_files(tmp_path, router="SGLang Router")


def test_router_rejects_symlinked_tokenizer_files(tmp_path):
    from gpustack.utils.model_tokenizer import TokenizerAssetError, read_tokenizer_files

    (tmp_path / "tokenizer_config.json").write_bytes(b"{}")
    (tmp_path / "data.json").write_bytes(b"{}")
    (tmp_path / "tokenizer.json").symlink_to(tmp_path / "data.json")

    with pytest.raises(TokenizerAssetError, match="tokenizer.json"):
        read_tokenizer_files(tmp_path, router="SGLang Router")

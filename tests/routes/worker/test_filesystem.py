from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi import HTTPException
import pytest

from gpustack.routes.worker import filesystem
from gpustack.scheduler import calculator
from gpustack.schemas.filesystem import GGUFParseRequest
from gpustack.schemas.models import Model, SourceEnum


def _make_request(cache_dir: Path) -> SimpleNamespace:
    return SimpleNamespace(
        app=SimpleNamespace(
            state=SimpleNamespace(config=SimpleNamespace(cache_dir=str(cache_dir)))
        )
    )


def _model_dict(source: SourceEnum, local_path: str, **extra) -> dict:
    return Model(
        name="test-gguf",
        source=source,
        local_path=local_path,
        replicas=1,
        distributed_inference_across_workers=False,
        **extra,
    ).model_dump(mode="json")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source,extra",
    [
        (
            SourceEnum.HUGGING_FACE,
            {
                "huggingface_repo_id": "org/repo",
                "huggingface_filename": "model.gguf",
            },
        ),
        (
            SourceEnum.MODEL_SCOPE,
            {
                "model_scope_model_id": "org/repo",
                "model_scope_file_path": "model.gguf",
            },
        ),
    ],
)
async def test_parse_gguf_rejects_non_local_source(
    monkeypatch, tmp_path, source, extra
):
    """Worker /files/parse-gguf rejects non-LOCAL_PATH sources even when local_path exists."""
    decoy_file = tmp_path / "decoy.gguf"
    decoy_file.write_bytes(b"GGUF")

    list_repo_mock = MagicMock(side_effect=AssertionError("list_repo must not run"))
    subprocess_mock = MagicMock(side_effect=AssertionError("subprocess must not run"))
    monkeypatch.setattr(calculator, "list_repo", list_repo_mock)
    monkeypatch.setattr(filesystem.subprocess, "run", subprocess_mock)

    body = GGUFParseRequest(
        model_dict=_model_dict(
            source,
            str(decoy_file),
            backend_parameters=["--header", "X-Leak: 1", "--skip-tls-verify"],
            **extra,
        )
    )

    with pytest.raises(HTTPException) as exc_info:
        await filesystem.parse_gguf_file(_make_request(tmp_path), body)

    assert exc_info.value.status_code == 400
    assert "LOCAL_PATH" in exc_info.value.detail
    list_repo_mock.assert_not_called()
    subprocess_mock.assert_not_called()


@pytest.mark.asyncio
async def test_parse_gguf_local_path_strips_remote_network_flags(monkeypatch, tmp_path):
    """Worker /files/parse-gguf runs locally without remote network flags or HF_TOKEN."""
    gguf_file = tmp_path / "model.gguf"
    gguf_file.write_bytes(b"GGUF")

    captured = {}

    def fake_run(command, env=None, stdout=None, stderr=None, timeout=None):
        captured["command"] = [str(arg) for arg in command]
        captured["env"] = env
        return SimpleNamespace(returncode=0, stdout=b'{"estimate":{}}', stderr=b"")

    list_repo_mock = MagicMock(side_effect=AssertionError("list_repo must not run"))
    monkeypatch.setattr(calculator, "list_repo", list_repo_mock)
    monkeypatch.setattr(
        calculator.pkg_resources, "files", lambda _: Path("/opt/gguf-parser")
    )
    monkeypatch.setattr(
        calculator,
        "get_global_config",
        lambda: SimpleNamespace(huggingface_token="hf_secret_token"),
    )
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(filesystem.subprocess, "run", fake_run)

    body = GGUFParseRequest(
        model_dict=_model_dict(
            SourceEnum.LOCAL_PATH,
            str(gguf_file),
            backend_parameters=[
                "--ctx-size=4096",
                "--header",
                "Authorization: Bearer secret",
                "--skip-tls-verify",
                "--skip-proxy",
                "--skip-dns-cache",
                "--skip-range-download-detect",
            ],
        )
    )

    response = await filesystem.parse_gguf_file(_make_request(tmp_path), body)

    assert response.success is True
    assert response.output == '{"estimate":{}}'
    assert "--ctx-size=4096" in captured["command"]
    assert captured["command"][-2:] == ["--path", str(gguf_file.resolve())]
    for forbidden in (
        "--header",
        "--skip-tls-verify",
        "--skip-proxy",
        "--skip-dns-cache",
        "--skip-range-download-detect",
        "--hf-repo",
        "--ms-repo",
    ):
        assert not any(arg.startswith(forbidden) for arg in captured["command"])
    assert "HF_TOKEN" not in captured["env"]
    list_repo_mock.assert_not_called()

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi import FastAPI, HTTPException
import httpx
import pytest

from gpustack import envs
from gpustack.api import exceptions
from gpustack.routes.worker import filesystem
from gpustack.scheduler import calculator
from gpustack.schemas.filesystem import GGUFParseRequest
from gpustack.schemas.models import Model, SourceEnum


def _make_request(cache_dir: Path, data_dir: Path = None) -> SimpleNamespace:
    cfg = SimpleNamespace(cache_dir=str(cache_dir))
    if data_dir is not None:
        cfg.data_dir = str(data_dir)
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(config=cfg)))


def _make_app(data_dir: Path, cache_dir: Path) -> FastAPI:
    app = FastAPI()
    app.state.token = "worker-token"
    app.state.config = SimpleNamespace(
        token="registration-token",
        data_dir=str(data_dir),
        cache_dir=str(cache_dir),
    )
    app.include_router(filesystem.router)
    exceptions.register_handlers(app)
    return app


def _auth_headers(token: str = "worker-token", header: str = "Authorization") -> dict:
    if header == "Authorization":
        return {"Authorization": f"Bearer {token}"}
    return {header: token}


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


@pytest.mark.asyncio
@pytest.mark.parametrize("header", ["Authorization", "X-API-Key"])
@pytest.mark.parametrize(
    "method, url, json_body",
    [
        ("GET", "/files/file-exists?path=/tmp/model", None),
        ("GET", "/files/model-config?path=/tmp/model/config.json", None),
        ("GET", "/files/model-weight-size?path=/tmp/model", None),
        ("GET", "/files/safetensors-tensors?path=/tmp/model&marker=.engram.", None),
        (
            "POST",
            "/files/parse-gguf",
            {
                "model_dict": _model_dict(SourceEnum.LOCAL_PATH, "/tmp/model.gguf"),
                "offload": "full",
            },
        ),
    ],
)
async def test_filesystem_routes_reject_registration_token(
    tmp_path, header, method, url, json_body
):
    """Worker /files/* endpoints accept only the node worker token, not registration tokens."""
    data_dir = tmp_path / "data"
    cache_dir = data_dir / "cache"
    cache_dir.mkdir(parents=True)
    app = _make_app(data_dir, cache_dir)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://worker"
    ) as client:
        response = await client.request(
            method,
            url,
            json=json_body,
            headers=_auth_headers("registration-token", header=header),
        )

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_filesystem_blocks_worker_data_dir_outside_cache_dir(
    monkeypatch, tmp_path
):
    """Worker runtime state under data_dir outside cache_dir is inaccessible via /files/*."""
    monkeypatch.setattr(envs, "WORKER_ALLOWED_MODEL_PATHS", [])
    data_dir = tmp_path / "gpustack_data"
    cache_dir = data_dir / "cache"
    higress_dir = data_dir / "higress"
    external_dir = tmp_path / "external_models"
    cache_model_dir = cache_dir / "qwen"
    for d in (cache_model_dir, higress_dir, external_dir):
        d.mkdir(parents=True)

    worker_token_file = data_dir / "worker_token"
    worker_token_file.write_text("secret-worker-token", encoding="utf-8")
    higress_cfg = higress_dir / "config.json"
    higress_cfg.write_text(json.dumps({"secret": "internal"}), encoding="utf-8")
    cache_cfg = cache_model_dir / "config.json"
    cache_cfg.write_text(json.dumps({"model_type": "qwen2"}), encoding="utf-8")
    external_cfg = external_dir / "config.json"
    external_cfg.write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")

    # Symlink outside data_dir pointing back into data_dir outside cache_dir.
    escape_link = external_dir / "config.json.link"
    escape_link.symlink_to(higress_cfg)
    cache_escape_link = cache_model_dir / "config.json.escape"
    cache_escape_link.symlink_to(worker_token_file)

    app = _make_app(data_dir, cache_dir)
    headers = _auth_headers()

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://worker"
    ) as client:
        for forbidden_path in (
            str(data_dir),
            str(worker_token_file),
            str(higress_cfg),
            str(escape_link),
            str(cache_escape_link),
        ):
            r_exists = await client.get(
                "/files/file-exists", params={"path": forbidden_path}, headers=headers
            )
            assert r_exists.status_code == 403

        r_cfg = await client.get(
            "/files/model-config", params={"path": str(higress_cfg)}, headers=headers
        )
        assert r_cfg.status_code == 403

        r_size = await client.get(
            "/files/model-weight-size",
            params={"path": str(higress_dir)},
            headers=headers,
        )
        assert r_size.status_code == 403

        r_tensors = await client.get(
            "/files/safetensors-tensors",
            params={"path": str(higress_dir), "marker": ".engram."},
            headers=headers,
        )
        assert r_tensors.status_code == 403

        r_gguf = await client.post(
            "/files/parse-gguf",
            json={
                "model_dict": _model_dict(
                    SourceEnum.LOCAL_PATH, str(worker_token_file)
                ),
                "offload": "full",
            },
            headers=headers,
        )
        assert r_gguf.status_code == 403

        # Paths under cache_dir and external local_path remain allowed by default.
        r_cache_cfg = await client.get(
            "/files/model-config", params={"path": str(cache_cfg)}, headers=headers
        )
        assert r_cache_cfg.status_code == 200
        assert r_cache_cfg.json() == {"model_type": "qwen2"}

        r_ext_cfg = await client.get(
            "/files/model-config", params={"path": str(external_cfg)}, headers=headers
        )
        assert r_ext_cfg.status_code == 200
        assert r_ext_cfg.json() == {"model_type": "llama"}


@pytest.mark.asyncio
async def test_filesystem_enforces_worker_allowed_model_paths(monkeypatch, tmp_path):
    """Configured GPUSTACK_WORKER_ALLOWED_MODEL_PATHS confines all /files/* access."""
    data_dir = tmp_path / "data"
    cache_dir = data_dir / "cache"
    allowed_dir = tmp_path / "models"
    sibling_dir = tmp_path / "models_evil"
    unrelated_dir = tmp_path / "unrelated"
    for d in (cache_dir, allowed_dir, sibling_dir, unrelated_dir):
        d.mkdir(parents=True)

    allowed_cfg = allowed_dir / "config.json"
    allowed_cfg.write_text(json.dumps({"model_type": "allowed"}), encoding="utf-8")
    cache_cfg = cache_dir / "config.json"
    cache_cfg.write_text(json.dumps({"model_type": "cached"}), encoding="utf-8")
    sibling_cfg = sibling_dir / "config.json"
    sibling_cfg.write_text(json.dumps({"secret": "sibling"}), encoding="utf-8")
    unrelated_cfg = unrelated_dir / "config.json"
    unrelated_cfg.write_text(json.dumps({"secret": "unrelated"}), encoding="utf-8")

    # Symlink inside allowed_dir pointing outside allowed_dir.
    symlink_escape = allowed_dir / "escape_dir"
    symlink_escape.symlink_to(unrelated_dir)

    monkeypatch.setattr(envs, "WORKER_ALLOWED_MODEL_PATHS", [str(allowed_dir)])
    app = _make_app(data_dir, cache_dir)
    headers = _auth_headers()

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://worker"
    ) as client:
        # Allowed root and cache_dir both succeed.
        assert (
            await client.get(
                "/files/model-config",
                params={"path": str(allowed_cfg)},
                headers=headers,
            )
        ).status_code == 200
        assert (
            await client.get(
                "/files/model-config", params={"path": str(cache_cfg)}, headers=headers
            )
        ).status_code == 200

        # Sibling prefix, unrelated directory, and symlink escape are all denied.
        for denied in (
            str(sibling_cfg),
            str(unrelated_cfg),
            str(symlink_escape / "config.json"),
        ):
            r_cfg = await client.get(
                "/files/model-config", params={"path": denied}, headers=headers
            )
            assert r_cfg.status_code == 403
            r_exists = await client.get(
                "/files/file-exists", params={"path": denied}, headers=headers
            )
            assert r_exists.status_code == 403

        # Even if a parent of data_dir is allowlisted, data_dir outside cache_dir stays denied.
        monkeypatch.setattr(envs, "WORKER_ALLOWED_MODEL_PATHS", [str(tmp_path)])
        token_file = data_dir / "token"
        token_file.write_text("cluster-token", encoding="utf-8")
        r_data_secret = await client.get(
            "/files/file-exists", params={"path": str(token_file)}, headers=headers
        )
        assert r_data_secret.status_code == 403

        # Misconfigured allowlist containing only "/" fails closed outside cache_dir.
        monkeypatch.setattr(envs, "WORKER_ALLOWED_MODEL_PATHS", ["/"])
        r_root_only = await client.get(
            "/files/file-exists", params={"path": str(allowed_cfg)}, headers=headers
        )
        assert r_root_only.status_code == 403


@pytest.mark.asyncio
async def test_file_exists_does_not_leak_symlink_target_and_rejects_traversal(
    monkeypatch, tmp_path
):
    """GET /files/file-exists hides symlink targets and returns 400/403 on bad paths."""
    monkeypatch.setattr(envs, "WORKER_ALLOWED_MODEL_PATHS", [])
    data_dir = tmp_path / "data"
    cache_dir = data_dir / "cache"
    real_dir = tmp_path / "storage" / "real_model"
    link_parent = tmp_path / "links"
    for d in (cache_dir, real_dir, link_parent):
        d.mkdir(parents=True)

    symlink_path = link_parent / "alias_model"
    symlink_path.symlink_to(real_dir)

    app = _make_app(data_dir, cache_dir)
    headers = _auth_headers()

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://worker"
    ) as client:
        response = await client.get(
            "/files/file-exists", params={"path": str(symlink_path)}, headers=headers
        )
        assert response.status_code == 200
        body = response.json()
        assert body["exists"] is True
        assert body["is_dir"] is True
        assert body["path"] == str(symlink_path)
        assert body["path"] != str(real_dir.resolve())

        for bad_path, expected_status in (
            ("/", 403),
            (f"{real_dir}/../real_model", 403),
            ("relative/path/model", 400),
            ("   ", 400),
            (f"{real_dir}\x00.json", 400),
        ):
            r = await client.get(
                "/files/file-exists", params={"path": bad_path}, headers=headers
            )
            assert r.status_code == expected_status


@pytest.mark.asyncio
async def test_model_config_enforces_whitelist_before_exists_and_size_limit(
    monkeypatch, tmp_path
):
    """GET /files/model-config checks whitelist before stat and enforces size limits."""
    monkeypatch.setattr(envs, "WORKER_ALLOWED_MODEL_PATHS", [])
    data_dir = tmp_path / "data"
    cache_dir = data_dir / "cache"
    model_dir = tmp_path / "models"
    for d in (cache_dir, model_dir):
        d.mkdir(parents=True)

    # Non-whitelisted file returns 403 regardless of whether it exists.
    existing_secret = model_dir / "secret.txt"
    existing_secret.write_text("top-secret", encoding="utf-8")
    missing_secret = model_dir / "does-not-exist.txt"

    # Symlink named config.json targeting a non-whitelisted filename is rejected.
    disguised_link = model_dir / "config.json"
    disguised_link.symlink_to(existing_secret)

    # Oversized config file is rejected with 413.
    big_dir = tmp_path / "big_model"
    big_dir.mkdir()
    big_cfg = big_dir / "config.json"
    big_cfg.write_text('{"a":"' + ("x" * 2048) + '"}', encoding="utf-8")
    monkeypatch.setattr(filesystem, "MAX_MODEL_CONFIG_BYTES", 512)

    app = _make_app(data_dir, cache_dir)
    headers = _auth_headers()

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://worker"
    ) as client:
        for denied in (existing_secret, missing_secret, disguised_link):
            r = await client.get(
                "/files/model-config", params={"path": str(denied)}, headers=headers
            )
            assert r.status_code == 403

        r_big = await client.get(
            "/files/model-config", params={"path": str(big_cfg)}, headers=headers
        )
        assert r_big.status_code == 413

        # Invalid UTF-8 bytes return 400 rather than 500.
        bad_utf8_dir = tmp_path / "bad_utf8_model"
        bad_utf8_dir.mkdir()
        bad_utf8_cfg = bad_utf8_dir / "config.json"
        bad_utf8_cfg.write_bytes(b"\xff\xfe\xfd")
        r_bad_utf8 = await client.get(
            "/files/model-config", params={"path": str(bad_utf8_cfg)}, headers=headers
        )
        assert r_bad_utf8.status_code == 400


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_allowlist",
    [
        ["."],
        [".."],
        ["relative/dir"],
        ["models/../unrelated"],
    ],
)
async def test_allowed_model_paths_rejects_relative_and_dotdot_entries(
    monkeypatch, tmp_path, bad_allowlist
):
    """Relative or dotdot allowlist entries are ignored so misconfiguration fails closed."""
    data_dir = tmp_path / "data"
    cache_dir = data_dir / "cache"
    target_dir = tmp_path / "relative" / "dir"
    for d in (cache_dir, target_dir):
        d.mkdir(parents=True)
    cfg = target_dir / "config.json"
    cfg.write_text("{}", encoding="utf-8")

    # Even when CWD is tmp_path, relative allowlist entries must not authorize target_dir.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(envs, "WORKER_ALLOWED_MODEL_PATHS", bad_allowlist)

    app = _make_app(data_dir, cache_dir)
    headers = _auth_headers()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://worker"
    ) as client:
        r = await client.get(
            "/files/file-exists", params={"path": str(cfg)}, headers=headers
        )
        assert r.status_code == 403


@pytest.mark.asyncio
async def test_allowed_model_paths_rejects_absolute_dotdot_entry(monkeypatch, tmp_path):
    """Absolute allowlist entries containing '..' segments are ignored and fail closed."""
    data_dir = tmp_path / "data"
    cache_dir = data_dir / "cache"
    target_dir = tmp_path / "target"
    for d in (cache_dir, target_dir):
        d.mkdir(parents=True)
    cfg = target_dir / "config.json"
    cfg.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(
        envs, "WORKER_ALLOWED_MODEL_PATHS", [f"{tmp_path}/models/../target"]
    )
    app = _make_app(data_dir, cache_dir)
    headers = _auth_headers()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://worker"
    ) as client:
        r = await client.get(
            "/files/file-exists", params={"path": str(cfg)}, headers=headers
        )
        assert r.status_code == 403


@pytest.mark.asyncio
async def test_file_exists_preserves_trailing_whitespace_in_reported_path(
    monkeypatch, tmp_path
):
    """GET /files/file-exists reports the exact normalized path that was checked."""
    monkeypatch.setattr(envs, "WORKER_ALLOWED_MODEL_PATHS", [])
    data_dir = tmp_path / "data"
    cache_dir = data_dir / "cache"
    model_dir = tmp_path / "models" / "qwen"
    for d in (cache_dir, model_dir):
        d.mkdir(parents=True)

    trailing_space_path = f"{model_dir} "
    app = _make_app(data_dir, cache_dir)
    headers = _auth_headers()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://worker"
    ) as client:
        r = await client.get(
            "/files/file-exists",
            params={"path": trailing_space_path},
            headers=headers,
        )
        assert r.status_code == 200
        body = r.json()
        assert body["exists"] is False
        assert body["path"] == trailing_space_path


@pytest.mark.asyncio
@pytest.mark.parametrize("cache_rel", ["equal", "parent"])
async def test_data_dir_remains_blocked_when_cache_dir_equals_or_contains_data_dir(
    monkeypatch, tmp_path, cache_rel
):
    """Misconfiguring cache_dir to data_dir or its parent does not expose worker state."""
    monkeypatch.setattr(envs, "WORKER_ALLOWED_MODEL_PATHS", [])
    data_dir = tmp_path / "gpustack"
    data_dir.mkdir(parents=True)
    token_file = data_dir / "worker_token"
    token_file.write_text("secret", encoding="utf-8")

    cache_dir = data_dir if cache_rel == "equal" else tmp_path
    app = _make_app(data_dir, cache_dir)
    headers = _auth_headers()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://worker"
    ) as client:
        r = await client.get(
            "/files/file-exists", params={"path": str(token_file)}, headers=headers
        )
        assert r.status_code == 403


@pytest.mark.asyncio
async def test_model_weight_size_validates_symlinked_model_index(monkeypatch, tmp_path):
    """Symlinked model_index.json targets must satisfy path policy, while cache blobs work."""
    data_dir = tmp_path / "data"
    cache_dir = data_dir / "cache"
    blobs_dir = cache_dir / "blobs"
    cached_model = cache_dir / "snapshots" / "rev1"
    allowed_model = tmp_path / "models" / "diff"
    outside_dir = tmp_path / "outside"
    for d in (blobs_dir, cached_model, allowed_model, outside_dir):
        d.mkdir(parents=True)

    # Valid diffusion model_index.json symlinked into cache_dir/blobs succeeds.
    blob_index = blobs_dir / "sha256-abc"
    blob_index.write_text(json.dumps({"_class_name": "Diffusion"}), encoding="utf-8")
    (cached_model / "model_index.json").symlink_to(blob_index)

    # Diffusion model_index.json symlink escaping outside allowed dirs is rejected.
    outside_index = outside_dir / "config.json"
    outside_index.write_text(json.dumps({"_class_name": "Outside"}), encoding="utf-8")
    (allowed_model / "model_index.json").symlink_to(outside_index)

    monkeypatch.setattr(envs, "WORKER_ALLOWED_MODEL_PATHS", [str(tmp_path / "models")])
    app = _make_app(data_dir, cache_dir)
    headers = _auth_headers()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://worker"
    ) as client:
        r_ok = await client.get(
            "/files/model-weight-size",
            params={"path": str(cached_model)},
            headers=headers,
        )
        assert r_ok.status_code == 200
        assert r_ok.json() == {"size": 0}

        r_escape = await client.get(
            "/files/model-weight-size",
            params={"path": str(allowed_model)},
            headers=headers,
        )
        assert r_escape.status_code == 403

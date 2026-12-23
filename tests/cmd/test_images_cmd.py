import argparse
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from gpustack_runner.cmds import images as runner_images

import gpustack.cmd.images as cmd_images
import gpustack.extension as extension
from gpustack.schemas.role_images import (
    RoleImage,
    RoleImageCatalog,
    embedded_role_images,
)
from gpustack.utils.motor_kv_conductor import MOTOR_IMAGE
from gpustack.utils.pd_router_launch import (
    LEGACY_NATIVE_VLLM_ROUTER_IMAGE,
    NATIVE_VLLM_ROUTER_AMD64_IMAGE,
)


@pytest.fixture(autouse=True)
def restore_extra_images(monkeypatch):
    saved = list(runner_images._EXTRA_IMAGES)
    monkeypatch.setattr(extension, "iter_plugin_classes", lambda: iter([]))
    embedded_role_images.cache_clear()
    try:
        yield
    finally:
        runner_images._EXTRA_IMAGES[:] = saved
        embedded_role_images.cache_clear()


def _setup_parser():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command")
    cmd_images.setup_images_cmd(subparsers)
    return parser


def _sample_role_catalog() -> RoleImageCatalog:
    fixture = Path(__file__).parents[1] / "fixtures" / "pd_role_images.json"
    catalog = RoleImageCatalog.model_validate(
        json.loads(fixture.read_text(encoding="utf-8"))
    )
    digest = "sha256:" + "a" * 64
    extra = [
        RoleImage.model_validate(
            {
                "programs": [
                    {
                        "name": "sgl-router",
                        "version": "0.1.0",
                        "entrypoint": ["/usr/local/bin/sgl-router"],
                    }
                ],
                "image": "gpustack/mirrored-sgl-router:v0.1.0",
                "platform": platform,
                "manifest_digest": digest,
                "release": "0.1.0",
            }
        )
        for platform in ("linux/amd64", "linux/arm64")
    ]
    deprecated = RoleImage.model_validate(
        {
            "programs": [
                {
                    "name": "vLLM Router",
                    "version": "0.1.16",
                    "entrypoint": ["/usr/local/bin/vllm-router"],
                }
            ],
            "image": "gpustack/mirrored-vllm-router:v0.1.16",
            "platform": "linux/amd64",
            "manifest_digest": "sha256:" + "b" * 64,
            "release": "0.1.16",
            "deprecated": True,
        }
    )
    return catalog.model_copy(update={"images": [*catalog.images, *extra, deprecated]})


def test_list_images_includes_pd_cpu_routers_without_db_init(capsys):
    parser = _setup_parser()

    args = parser.parse_args(
        ["list-images", "--backend", "cuda", "--platform", "linux/amd64"]
    )
    args.func(args).run()
    cuda_lines = capsys.readouterr().out.splitlines()

    assert "gpustack/mirrored-vllm-router:v0.1.17" in cuda_lines
    assert "gpustack/mirrored-sgl-router:v0.1.0" in cuda_lines
    assert any("mirrored-mindie-motor:3.3.0-" in line for line in cuda_lines)

    args = parser.parse_args(
        ["list-images", "--backend", "cann", "--platform", "linux/arm64"]
    )
    args.func(args).run()
    cann_lines = capsys.readouterr().out.splitlines()

    assert "gpustack/mirrored-vllm-router:v0.1.17" in cann_lines
    assert "gpustack/mirrored-sgl-router:v0.1.0" in cann_lines
    assert any("mirrored-mindie-motor:3.3.0-" in line for line in cann_lines)


def test_list_images_falls_back_to_static_pd_cpu_routers_without_embedded_catalog(
    monkeypatch, capsys
):
    monkeypatch.setattr(
        "gpustack.schemas.role_images.embedded_role_images", lambda: None
    )
    parser = _setup_parser()

    args = parser.parse_args(
        ["list-images", "--backend", "cuda", "--platform", "linux/amd64"]
    )
    args.func(args).run()
    cuda_lines = capsys.readouterr().out.splitlines()

    assert NATIVE_VLLM_ROUTER_AMD64_IMAGE in cuda_lines
    assert LEGACY_NATIVE_VLLM_ROUTER_IMAGE in cuda_lines
    assert MOTOR_IMAGE not in cuda_lines

    args = parser.parse_args(
        ["list-images", "--backend", "cann", "--platform", "linux/arm64"]
    )
    args.func(args).run()
    cann_lines = capsys.readouterr().out.splitlines()

    assert LEGACY_NATIVE_VLLM_ROUTER_IMAGE in cann_lines
    assert MOTOR_IMAGE in cann_lines
    assert NATIVE_VLLM_ROUTER_AMD64_IMAGE not in cann_lines


def test_list_images_includes_embedded_role_catalog_routers_and_skips_deprecated(
    monkeypatch,
):
    catalog = _sample_role_catalog()
    monkeypatch.setattr(
        "gpustack.schemas.role_images.embedded_role_images", lambda: catalog
    )
    _setup_parser()

    cuda_amd64 = {
        img.name
        for img in runner_images.list_images(backend="cuda", platform="linux/amd64")
    }
    assert "gpustack/mirrored-vllm-router:v0.1.18-x86_64" in cuda_amd64
    assert "gpustack/mirrored-vllm-router:v0.1.17" in cuda_amd64
    assert "gpustack/mirrored-sgl-router:v0.1.0" in cuda_amd64
    assert "gpustack/mirrored-vllm-router:v0.1.16" not in cuda_amd64
    assert MOTOR_IMAGE not in cuda_amd64

    cann_arm64 = {
        img.name
        for img in runner_images.list_images(backend="cann", platform="linux/arm64")
    }
    assert "gpustack/mirrored-vllm-router:v0.1.17" in cann_arm64
    assert "gpustack/mirrored-sgl-router:v0.1.0" in cann_arm64
    assert MOTOR_IMAGE in cann_arm64
    assert "gpustack/mirrored-vllm-router:v0.1.18-x86_64" not in cann_arm64
    assert "gpustack/mirrored-vllm-router:v0.1.16" not in cann_arm64


@pytest.mark.parametrize(
    ("backend", "platform", "expected_present", "expected_absent"),
    [
        (
            "cuda",
            "linux/amd64",
            {
                NATIVE_VLLM_ROUTER_AMD64_IMAGE,
                LEGACY_NATIVE_VLLM_ROUTER_IMAGE,
                "gpustack/mirrored-sgl-router:v0.1.0",
            },
            {MOTOR_IMAGE},
        ),
        (
            "cann",
            "linux/arm64",
            {
                LEGACY_NATIVE_VLLM_ROUTER_IMAGE,
                "gpustack/mirrored-sgl-router:v0.1.0",
                MOTOR_IMAGE,
            },
            {NATIVE_VLLM_ROUTER_AMD64_IMAGE},
        ),
    ],
)
def test_save_images_includes_pd_cpu_routers_without_db_init(
    monkeypatch, tmp_path, backend, platform, expected_present, expected_absent
):
    catalog = _sample_role_catalog()
    monkeypatch.setattr(
        "gpustack.schemas.role_images.embedded_role_images", lambda: catalog
    )
    monkeypatch.setattr(runner_images, "_ensure_required_tools", lambda: None)
    monkeypatch.setattr(runner_images.time, "sleep", lambda _s: None)

    executed = []

    def fake_execute(title, description, command):
        executed.append(command)
        return Mock(returncode=0, stderr="")

    monkeypatch.setattr(runner_images, "_execute_command", fake_execute)

    parser = _setup_parser()
    args = parser.parse_args(
        [
            "save-images",
            "--backend",
            backend,
            "--platform",
            platform,
            str(tmp_path),
        ]
    )
    args.func(args).run()

    saved_refs = [
        arg.removeprefix("docker://docker.io/")
        for cmd in executed
        for arg in cmd
        if arg.startswith("docker://")
    ]
    for image in expected_present:
        assert image in saved_refs
    for image in expected_absent:
        assert image not in saved_refs


def test_list_images_uses_gpustack_namespace_for_all_default_images(
    monkeypatch, capsys
):
    """All default exported images must live under gpustack/ for mirror sync."""
    monkeypatch.delenv("GPUSTACK_IMAGE_REPO", raising=False)
    parser = _setup_parser()

    args = parser.parse_args(["list-images"])
    args.func(args).run()
    listed = capsys.readouterr().out.splitlines()

    assert listed
    non_gpustack = [img for img in listed if not img.startswith("gpustack/")]
    assert non_gpustack == []

import re
import shutil
from pathlib import Path
from typing import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from gpustack.routes import skills
from gpustack.routes.routes import api_router

SKILL_NAME = "gpustack-model-management"
SKILL_URL = f"/skills/{SKILL_NAME}"
BUNDLED_SKILL = Path(__file__).resolve().parents[2] / "skills" / SKILL_NAME
BUNDLED_FILES = {
    "SKILL.md",
    "references/api.md",
    "references/gotchas.md",
    "references/openclaw.md",
}


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    app = FastAPI()
    app.include_router(api_router)
    with TestClient(app) as test_client:
        yield test_client


def test_llms_txt(client: TestClient):
    response = client.get("/llms.txt")
    assert response.status_code == 200
    assert response.headers["content-type"] == "text/markdown; charset=utf-8"
    assert response.headers["cache-control"] == "public, no-cache"
    body = response.text
    assert body.startswith("# GPUStack\n\n> ")
    assert "## Optional" not in body
    assert "Base URL:" not in body
    assert "://" not in body
    preamble, setup, guides, docs = body.split("\n## ")
    for term in (
        "Authorization: Bearer $GPUSTACK_API_KEY",
        "X-API-Key",
        "management",
        "X-Organization-Id",
        "explicit user confirmation",
    ):
        assert term in preamble
    for term in ("Claude Code", "Codex", "OpenClaw", "Antigravity", "Streamable HTTP"):
        assert term in setup
    for tool in ("search_docs", "read_doc", "lookup_runtime_config"):
        assert tool in docs
    for section in (setup, guides, docs):
        assert re.search(r"^- \[.+?\]\(/[^)]+\)", section, re.MULTILINE)
    links = re.findall(r"\[[^\]]+\]\(([^)]+)\)", body)
    assert set(links) == {"/mcp", "/help/"} | {
        f"{SKILL_URL}/{file}" for file in BUNDLED_FILES
    }
    for link in links:
        if link.startswith("/skills/"):
            file = client.get(link)
            assert file.status_code == 200
            assert file.headers["content-type"] == "text/markdown; charset=utf-8"
            assert file.headers["cache-control"] == "public, no-cache"
            relative = link.removeprefix(f"{SKILL_URL}/")
            assert file.content == (BUNDLED_SKILL / relative).read_bytes()


def test_llms_txt_is_public_and_static(client: TestClient):
    response = client.get(
        "/llms.txt?cluster_id=123&worker_id=456&model_id=789",
        headers={"Host": "private.example:9000", "X-Organization-Id": "123"},
    )
    assert response.status_code == 200
    assert response.content == client.get("/llms.txt").content
    for private in ("private.example", "cluster_id", "worker_id", "model_id", "123"):
        assert private not in response.text


@pytest.mark.parametrize("path", ["/llms.txt", f"{SKILL_URL}/SKILL.md"])
def test_public_docs_are_read_only(client: TestClient, path: str):
    assert client.post(path).status_code == 405


def test_skill_routes_are_excluded_from_openapi(client: TestClient):
    paths = client.get("/openapi.json").json()["paths"]
    assert "/llms.txt" not in paths
    assert not any(path.startswith("/skills/") for path in paths)


@pytest.mark.parametrize(
    "path",
    [
        "/.well-known/agent-skills/index.json",
        f"/.well-known/agent-skills/{SKILL_NAME}.tar.gz",
        "/.well-known/skills/index.json",
        f"/.well-known/skills/{SKILL_NAME}/SKILL.md",
        f"{SKILL_URL}.tar.gz",
        "/skills/unknown/SKILL.md",
        f"{SKILL_URL}/references/unknown.md",
        f"{SKILL_URL}/%2e%2e/%2e%2e/pyproject.toml",
        f"{SKILL_URL}/references/%2e%2e/SKILL.md",
        f"{SKILL_URL}/%2e%2e%2f{SKILL_NAME}/SKILL.md",
        f"{SKILL_URL}/references%5capi.md",
    ],
)
def test_skill_routes_return_404_for_unlisted_paths(client: TestClient, path: str):
    assert client.get(path, follow_redirects=False).status_code == 404


@pytest.mark.parametrize(
    ("directory_name", "frontmatter"),
    [
        ("sample", "Sample without frontmatter."),
        ("sample", "---\nname: sample\ndescription: Sample"),
        ("sample", "---\n[invalid\n---\n"),
        ("sample", "---\n- sample\n---\n"),
        ("sample", "---\nname: another\ndescription: Sample\n---\n"),
        ("sample", "---\nname: true\ndescription: Sample\n---\n"),
        ("invalid--name", "---\nname: invalid--name\ndescription: Sample\n---\n"),
        ("a" * 65, f"---\nname: {'a' * 65}\ndescription: Sample\n---\n"),
        ("sample", "---\nname: sample\ndescription: true\n---\n"),
        ("sample", "---\nname: sample\ndescription: ' '\n---\n"),
        ("sample", f"---\nname: sample\ndescription: {'a' * 1025}\n---\n"),
    ],
)
def test_catalog_skips_invalid_frontmatter(
    tmp_path: Path, directory_name: str, frontmatter: str
):
    package_dir = tmp_path / "gpustack"
    skill_dir = package_dir / "skills" / directory_name
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(frontmatter, encoding="utf-8")

    assert skills._load_catalog(package_dir) == {}


def test_catalog_uses_installed_skills_and_excludes_hidden_files_and_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, client: TestClient
):
    package_dir = tmp_path / "gpustack"
    skill_dir = package_dir / "skills" / "sample"
    source_dir = tmp_path / "skills" / "source-only"
    source_dir.mkdir(parents=True)
    (source_dir / "SKILL.md").write_text(
        "---\nname: source-only\ndescription: Source Skill\n---\n", encoding="utf-8"
    )
    assert skills._load_catalog(package_dir) == {}
    (tmp_path / "pyproject.toml").touch()
    assert list(skills._load_catalog(package_dir)) == ["source-only"]

    for folder in ("references", ".private", "nested/__pycache__"):
        (skill_dir / folder).mkdir(parents=True)
        (skill_dir / folder / "detail.md").write_bytes(b"Detail")
    doc = skill_dir / "SKILL.md"
    doc.write_text(
        "---\nname: sample\ndescription: Sample Skill\n---\n", encoding="utf-8"
    )
    (skill_dir / ".hidden.md").write_bytes(b"Hidden")
    (skill_dir / "references" / "data.bin").write_bytes(b"\x00\xff")
    (skill_dir / "references" / "linked.md").symlink_to(source_dir / "SKILL.md")
    (skill_dir / "linked-folder").symlink_to(source_dir, target_is_directory=True)
    (skill_dir.parent / "source-only").symlink_to(source_dir, target_is_directory=True)
    (skill_dir.parent / "linked-doc").mkdir()
    external_doc = tmp_path / "external.md"
    external_doc.write_text(
        "---\nname: linked-doc\ndescription: External Skill\n---\n", encoding="utf-8"
    )
    (skill_dir.parent / "linked-doc" / "SKILL.md").symlink_to(external_doc)

    catalog = skills._load_catalog(package_dir)
    assert list(catalog) == ["sample"]
    assert set(catalog["sample"]) == {"SKILL.md", "references/detail.md"}
    monkeypatch.setattr(skills, "_CATALOG", catalog)
    shutil.rmtree(skill_dir)
    response = client.get("/skills/sample/references/detail.md")
    assert response.status_code == 200
    assert response.content == b"Detail"
    for path in (
        "references/data.bin",
        ".hidden.md",
        ".private/detail.md",
        "nested/__pycache__/detail.md",
        "references/linked.md",
        "linked-folder/SKILL.md",
    ):
        assert client.get(f"/skills/sample/{path}").status_code == 404


def test_missing_skills_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, client: TestClient
):
    (tmp_path / "pyproject.toml").touch()
    monkeypatch.setattr(skills, "_CATALOG", skills._load_catalog(tmp_path / "gpustack"))

    assert client.get(f"{SKILL_URL}/SKILL.md").status_code == 404

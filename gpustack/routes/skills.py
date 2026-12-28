import logging
import os
import re
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import yaml
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

router = APIRouter()
logger = logging.getLogger(__name__)

_SKILL_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_CACHE_HEADERS = {"Cache-Control": "public, no-cache"}
_LLMS_TXT = Path(__file__).with_name("llms.txt").read_bytes()


def _valid_frontmatter(content: bytes, name: str) -> bool:
    try:
        lines = content.decode("utf-8-sig").splitlines()
        if not lines or lines[0] != "---":
            return False
        metadata = yaml.safe_load("\n".join(lines[1 : lines.index("---", 1)]))
    except (ValueError, yaml.YAMLError):
        return False

    if not isinstance(metadata, dict) or metadata.get("name") != name:
        return False
    description = metadata.get("description")
    return (
        isinstance(description, str)
        and bool(description.strip())
        and len(description) <= 1024
    )


def _is_hidden(name: str) -> bool:
    return name.startswith(".") or name == "__pycache__"


def _collect_files(directory: Path, skill_md: bytes) -> Mapping[str, bytes]:
    files = {"SKILL.md": skill_md}
    for current, directories, filenames in os.walk(directory, followlinks=False):
        directories[:] = sorted(name for name in directories if not _is_hidden(name))
        for filename in sorted(filenames):
            if _is_hidden(filename) or not filename.endswith(".md"):
                continue
            path = Path(current) / filename
            relative = path.relative_to(directory).as_posix()
            if relative != "SKILL.md" and not path.is_symlink() and path.is_file():
                files[relative] = path.read_bytes()
    return MappingProxyType(files)


def _load_catalog(package_dir: Path) -> Mapping[str, Mapping[str, bytes]]:
    catalog = {}
    root = package_dir / "skills"
    if root.is_symlink() or not root.is_dir():
        checkout = package_dir.parent
        # The source fallback must stay out of sibling site-packages data.
        if not (checkout / "pyproject.toml").is_file():
            return MappingProxyType(catalog)
        root = checkout / "skills"
        if root.is_symlink() or not root.is_dir():
            return MappingProxyType(catalog)

    for directory in sorted(root.iterdir()):
        name = directory.name
        if len(name) > 64 or not _SKILL_NAME.fullmatch(name):
            continue
        if directory.is_symlink() or not directory.is_dir():
            continue
        try:
            skill_md = directory / "SKILL.md"
            if skill_md.is_symlink() or not skill_md.is_file():
                continue
            content = skill_md.read_bytes()
            if _valid_frontmatter(content, name):
                catalog[name] = _collect_files(directory, content)
        except OSError as error:
            logger.warning("Could not bundle skill %s: %s", name, error)
    return MappingProxyType(catalog)


# Snapshot the bundle once so request paths can only address indexed bytes.
_CATALOG = _load_catalog(Path(__file__).resolve().parents[1])


@router.get("/llms.txt", response_class=Response)
async def get_llms_txt() -> Response:
    return Response(_LLMS_TXT, media_type="text/markdown", headers=_CACHE_HEADERS)


# Requiring the suffix prevents slash redirects to an empty file path.
@router.get("/skills/{name}/{file_path:path}.md", response_class=Response)
async def get_skill_file(name: str, file_path: str) -> Response:
    content = _CATALOG.get(name, {}).get(f"{file_path}.md")
    if content is None:
        raise HTTPException(status_code=404)
    return Response(content, media_type="text/markdown", headers=_CACHE_HEADERS)

"""Unit tests for unified filesystem path boundary primitives."""

import pytest

from gpustack.utils.path_security import (
    InvalidPathError,
    PathTraversalError,
    is_path_within,
    resolve_safe_path,
)


def test_resolve_safe_path_allows_in_bounds_files_and_base(tmp_path):
    base = tmp_path / "models"
    nested = base / "llama"
    nested.mkdir(parents=True)
    target = nested / "config.json"
    target.write_text("{}", encoding="utf-8")

    assert resolve_safe_path(target, base_dir=base) == target.resolve()
    assert resolve_safe_path("llama/config.json", base_dir=base) == target.resolve()
    assert (
        resolve_safe_path(base, base_dir=base, allow_base_itself=True) == base.resolve()
    )
    assert is_path_within(target, base) is True


def test_resolve_safe_path_blocks_traversal_sibling_prefix_and_symlink_escape(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    sibling = tmp_path / "base_evil"
    sibling.mkdir()
    secret = sibling / "secret.txt"
    secret.write_text("top-secret", encoding="utf-8")

    # Parent traversal out of base_dir.
    with pytest.raises(PathTraversalError):
        resolve_safe_path("../base_evil/secret.txt", base_dir=base)

    # Sibling directory sharing the same string prefix (/tmp/.../base vs /tmp/.../base_evil).
    with pytest.raises(PathTraversalError):
        resolve_safe_path(secret, base_dir=base)
    assert is_path_within(secret, base) is False

    # Symlink placed inside base_dir pointing outside base_dir.
    escape_link = base / "escape.txt"
    escape_link.symlink_to(secret)
    with pytest.raises(PathTraversalError):
        resolve_safe_path(escape_link, base_dir=base)
    assert is_path_within(escape_link, base) is False

    # Disallow resolving to base_dir itself when allow_base_itself=False.
    with pytest.raises(PathTraversalError):
        resolve_safe_path(".", base_dir=base, allow_base_itself=False)
    assert is_path_within(base, base, allow_equal=False) is False


def test_resolve_safe_path_enforces_relative_and_dotdot_flags(tmp_path):
    base = tmp_path / "pkg"
    sub = base / "routes"
    sub.mkdir(parents=True)
    target = sub / "models.py"
    target.write_text("", encoding="utf-8")

    with pytest.raises(PathTraversalError):
        resolve_safe_path(
            str(target),
            base_dir=base,
            reject_absolute_relative=True,
        )

    with pytest.raises(PathTraversalError):
        resolve_safe_path(
            "\\windows\\system32",
            base_dir=base,
            reject_absolute_relative=True,
        )

    with pytest.raises(PathTraversalError):
        resolve_safe_path(
            "routes/../routes/models.py",
            base_dir=base,
            reject_dotdot_segments=True,
        )


@pytest.mark.parametrize("bad_path", ["", "   ", "config.json\x00.txt"])
def test_resolve_safe_path_rejects_empty_and_nul_bytes(tmp_path, bad_path):
    with pytest.raises(InvalidPathError):
        resolve_safe_path(bad_path, base_dir=tmp_path)
    with pytest.raises(InvalidPathError):
        resolve_safe_path(bad_path)
    assert is_path_within(bad_path, tmp_path) is False


def test_resolve_safe_path_handles_symlink_loop(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    link_a = base / "a"
    link_b = base / "b"
    link_a.symlink_to(link_b)
    link_b.symlink_to(link_a)

    with pytest.raises(InvalidPathError):
        resolve_safe_path(link_a, base_dir=base)
    with pytest.raises(InvalidPathError):
        resolve_safe_path(link_a)
    assert is_path_within(link_a, base) is False

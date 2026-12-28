"""Unified filesystem path boundary and traversal-prevention primitives.

Centralizes symlink-aware resolution, NUL-byte rejection, and base-directory
confinement checks so route handlers and worker filesystem endpoints share one
hardened implementation.
"""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Optional, Union


PathLike = Union[str, os.PathLike]


class PathSecurityError(ValueError):
    """Base exception raised when a filesystem path fails security validation."""


class InvalidPathError(PathSecurityError):
    """Raised when a path is empty, contains NUL bytes, or cannot be resolved."""


class PathTraversalError(PathSecurityError):
    """Raised when a path attempts to escape its allowed base directory."""


def _stringify_path(value: PathLike, *, label: str) -> str:
    try:
        raw = os.fspath(value)
    except TypeError as exc:
        raise InvalidPathError(f"Invalid {label}: {exc}") from None
    if not isinstance(raw, str):
        raise InvalidPathError(f"{label} must be a string path")
    if not raw or not raw.strip():
        raise InvalidPathError(f"{label} must not be empty")
    if "\x00" in raw:
        raise InvalidPathError(f"{label} must not contain NUL bytes")
    return raw


def _is_any_absolute(raw: str) -> bool:
    win = PureWindowsPath(raw)
    return (
        Path(raw).is_absolute()
        or PurePosixPath(raw).is_absolute()
        or win.is_absolute()
        or bool(win.root)
    )


def resolve_safe_path(
    path: PathLike,
    base_dir: Optional[PathLike] = None,
    *,
    reject_absolute_relative: bool = False,
    reject_dotdot_segments: bool = False,
    allow_base_itself: bool = True,
) -> Path:
    """Resolve ``path`` following symlinks and enforce optional ``base_dir`` confinement.

    Args:
        path: Candidate file or directory path.
        base_dir: Optional directory that the resolved path must remain within.
        reject_absolute_relative: When ``base_dir`` is given, reject absolute
            ``path`` inputs even if they happen to point inside ``base_dir``.
        reject_dotdot_segments: Reject raw ``..`` path segments prior to
            resolution.
        allow_base_itself: Whether resolving to ``base_dir`` itself is allowed.

    Returns:
        The resolved ``Path`` object.

    Raises:
        InvalidPathError: If ``path`` or ``base_dir`` is empty, contains NUL
            bytes, or cannot be resolved.
        PathTraversalError: If ``path`` escapes ``base_dir`` (including via
            ``..`` segments, symlinks, or sibling prefix names).
    """
    raw = _stringify_path(path, label="path")

    if reject_dotdot_segments and (
        ".." in Path(raw).parts
        or ".." in PurePosixPath(raw).parts
        or ".." in PureWindowsPath(raw).parts
    ):
        raise PathTraversalError("Path must not contain parent-directory segments")

    if base_dir is None:
        try:
            return Path(raw).resolve(strict=False)
        except (OSError, RuntimeError):
            raise InvalidPathError("Unable to resolve path") from None

    raw_base = _stringify_path(base_dir, label="base_dir")
    if reject_absolute_relative and _is_any_absolute(raw):
        raise PathTraversalError("Path must be relative to the allowed directory")

    try:
        resolved_base = Path(raw_base).resolve(strict=False)
        candidate = Path(raw) if Path(raw).is_absolute() else (resolved_base / raw)
        resolved_path = candidate.resolve(strict=False)
    except (OSError, RuntimeError):
        raise InvalidPathError("Unable to resolve path") from None

    if not resolved_path.is_relative_to(resolved_base):
        raise PathTraversalError("Path is outside allowed directory")
    if not allow_base_itself and resolved_path == resolved_base:
        raise PathTraversalError("Path must point inside allowed directory")

    return resolved_path


def is_path_within(
    path: PathLike,
    base_dir: PathLike,
    *,
    allow_equal: bool = True,
) -> bool:
    """Return True if ``path`` resolves inside ``base_dir`` without escaping."""
    try:
        resolve_safe_path(path, base_dir=base_dir, allow_base_itself=allow_equal)
        return True
    except (PathSecurityError, OSError):
        return False

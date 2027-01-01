"""Directories where inference engines keep what they compiled between starts."""

import logging
import os
import re
import shutil
import stat
from pathlib import Path
from typing import Iterable, List, Optional

logger = logging.getLogger(__name__)

VLLM_CACHE_SUBDIRECTORY = "vllm"
SGLANG_CACHE_SUBDIRECTORY = "sglang"

_COMPILER_ERROR = re.compile(r"\bInductorError\b")
_ASCEND_CACHE_ROOTS = frozenset({"triton", "ascend", "torchair"})
_CACHE_DAMAGE = re.compile(
    r"\b(?:UnpicklingError|EOFError|UnicodeDecodeError|bad magic|invalid magic|"
    r"ran out of input|unexpected (?:EOF|end of (?:file|input))|"
    r"pickle data was truncated|(?:corrupt(?:ed|ion)?|incompatible|truncated)"
    r"[^\n]{0,48}cache|cache[^\n]{0,48}(?:corrupt(?:ed|ion)?|incompatible|truncated))\b",
    re.IGNORECASE,
)
_OTHER_STARTUP_FAILURE = re.compile(
    r"\b(?:OutOfMemoryError|out of memory|unrecognized arguments?|unknown option|"
    r"no such option|to serve at least one request with)\b",
    re.IGNORECASE,
)
_COMMUNICATION_FAILURE = re.compile(
    r"\b(?:HCCL|NCCL)\b[^\n]*\b(?:error|fail(?:ed|ure)?|timeout|timed out)\b"
    r"|\b(?:RuntimeError|DistBackendError):[^\n]*\b(?:HCCL|NCCL)\b",
    re.IGNORECASE,
)
_RECOVERED_CACHE_MESSAGE = re.compile(r"\b(?:INFO|WARNING|DEBUG)\b")
_READING_CACHE = re.compile(
    r"\b(?:File [\"']|(?:loading|reading) (?:the )?cache)", re.I
)

_VLLM_CACHE_HINT = re.compile(
    r"\b(?:using cache directory:|load failure from)\s+", re.I
)
_SGLANG_COMPILER_FAILURE = re.compile(
    r"\b(?:CompilationError|CompileError|CompilerError|SyntaxError|IndentationError|"
    r"TabError):"
    r"|\bRuntimeError:[^\n]*\b(?:compil(?:e|es|ed|er|ing|ation)|ptxas)\b",
    re.IGNORECASE,
)

# vLLM names an entry after the hash of everything it was compiled for. Tasks that
# share a container keep theirs in a directory per number of devices.
_VLLM_ENTRY = (
    r"(?:/isolated_devices/\d+)?"
    r"/torch_compile_cache/(?:torch_aot_compile/)?[0-9a-f]{8,}(?=/|$)"
)

# The library in a traceback, and where SGLang makes it keep its kernels.
_SGLANG_LIBRARIES = (
    ("flashinfer/jit", ".cache/flashinfer"),
    ("triton", "triton"),
)


def writable_by(path: str, uid: Optional[int], gid: Optional[int]) -> bool:
    """
    Whether an engine can keep files in a directory.

    Args:
        path: The directory.
        uid: User the engine's container runs as, None for the image's default,
            which is root.
        gid: Group the engine's container runs as.

    Returns:
        False if the directory is on a read-only filesystem, or if its mode keeps
        the engine's user out.
    """
    if not os.access(path, os.W_OK | os.X_OK):
        return False
    if not uid:
        return True
    info = os.stat(path)
    if info.st_uid == uid:
        needed = stat.S_IWUSR | stat.S_IXUSR
    elif info.st_gid == (gid or 0):
        needed = stat.S_IWGRP | stat.S_IXGRP
    else:
        needed = stat.S_IWOTH | stat.S_IXOTH
    return info.st_mode & needed == needed


def discard_broken_entries(cache_dir: str, log: str) -> List[str]:
    """
    Remove the cache entries that an engine failed to start with.

    Damaged files, such as the ones a power failure leaves behind, fail every start
    that reads them, and the engines never replace them. Only what this engine used
    is removed, so that other deployments keep their caches.

    Args:
        cache_dir: The worker's cache directory.
        log: Log of the engine that failed to start.

    Returns:
        The cache files and directories that were removed.
    """
    lines = log.splitlines()
    failure_lines = [
        line for line in lines if not _RECOVERED_CACHE_MESSAGE.search(line)
    ]
    if _OTHER_STARTUP_FAILURE.search(log) or any(
        _COMMUNICATION_FAILURE.search(line) for line in failure_lines
    ):
        return []
    root = Path(cache_dir)
    damage = list(_damaged_cache_contexts(log))
    entries = {
        entry
        for context in damage
        for entry in _logged_entries(root, context, ascend=True)
    }
    if damage and not entries:
        # Ascend may report a bad pickle without a cache path in the
        # traceback. Its startup message identifies the compile entry.
        for line in lines:
            if hint := _VLLM_CACHE_HINT.search(line):
                entries.update(_logged_entries(root, line[hint.end() :]))
    if not entries and _COMPILER_ERROR.search(log):
        entries.update(_logged_entries(root, log))
    entries.update(_sglang_startup_entries(root, log, failure_lines, bool(damage)))
    removed = []
    for entry in sorted(map(Path, entries)):
        # The log can name arbitrary paths. Reject symlinks below the cache
        # root, including a symlink to a directory containing the named entry.
        try:
            if entry.resolve() != root.resolve() / entry.relative_to(root):
                continue
            if entry.is_dir():
                shutil.rmtree(entry)
            elif entry.is_file():
                entry.unlink()
            else:
                continue
        except (OSError, RuntimeError) as e:
            logger.warning("Failed to remove compile cache %s: %s", entry, e)
            continue
        removed.append(str(entry))
    return removed


def _damaged_cache_contexts(log: str) -> Iterable[str]:
    """Find cache damage and nearby read frames in the same traceback."""
    lines = log.splitlines()
    for index, line in enumerate(lines):
        if not _CACHE_DAMAGE.search(line) or _RECOVERED_CACHE_MESSAGE.search(line):
            continue
        yield line
        for previous in reversed(lines[max(0, index - 12) : index]):
            if "Traceback (most recent call last)" in previous:
                break
            if _READING_CACHE.search(previous):
                yield previous


def _logged_entries(
    root: Path, text: str, *, ascend: bool = False, sglang: bool = False
) -> set[str]:
    """Resolve logged files to their individual entry, keeping the cache root."""
    entries = set()
    pattern = rf"""(?<![\w./-]){re.escape(str(root))}/([^\s"'\`:,;()\[\]<>]+)"""
    for relative in re.findall(pattern, text):
        parts = relative.split("/")
        if len(parts) < 2 or ".." in parts or "." in parts:
            continue
        directory = parts[0]
        if directory == VLLM_CACHE_SUBDIRECTORY:
            match = re.match(_VLLM_ENTRY, "/" + "/".join(parts[1:]))
            if match:
                entries.add(str(root / directory / match.group()[1:]))
        elif ascend and directory in _ASCEND_CACHE_ROOTS:
            entries.add(str(root / directory / parts[1]))
        elif sglang and directory == SGLANG_CACHE_SUBDIRECTORY:
            if parts[1] == "triton" and len(parts) >= 3:
                entries.add(str(root.joinpath(*parts[:3])))
            if parts[1:3] == [".cache", "flashinfer"] and len(parts) >= 4:
                entries.add(str(root.joinpath(*parts[:4])))
    return entries


def _sglang_startup_entries(
    root: Path, log: str, failure_lines: Iterable[str], damaged: bool
) -> Iterable[str]:
    if damaged or any(_SGLANG_COMPILER_FAILURE.search(line) for line in failure_lines):
        yield from _sglang_entries(str(root), log)
        return
    # Imports can fail anywhere in the compiler. An exception naming a
    # generated file identifies just that entry, not the shared cache.
    for line in failure_lines:
        if re.search(r"\bImportError:", line):
            yield from _logged_entries(root, line, sglang=True)


def _sglang_entries(cache_dir: str, log: str) -> List[str]:
    # SGLang does not say what it reads, but the traceback leads through the
    # library whose kernels they are. All of them amount to about a megabyte.
    if "/sglang/" not in log:
        return []
    root = os.path.join(cache_dir, SGLANG_CACHE_SUBDIRECTORY)
    return [
        os.path.join(root, directory)
        for frame, directory in _SGLANG_LIBRARIES
        if re.search(rf'File "[^"]*/{frame}/', log)
    ]

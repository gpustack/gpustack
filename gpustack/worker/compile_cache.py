"""Directories where inference engines keep what they compiled between starts."""

import logging
import os
import re
import shutil
import stat
from typing import List, Optional

logger = logging.getLogger(__name__)

VLLM_CACHE_SUBDIRECTORY = "vllm"
SGLANG_CACHE_SUBDIRECTORY = "sglang"

_COMPILER_ERROR = re.compile(r"\bInductorError\b")
# vLLM names an entry after the hash of everything it was compiled for. Tasks that
# share a container keep theirs in a directory per number of devices.
_VLLM_ENTRY = (
    r"(?:/isolated_devices/\d+)?"
    r"/torch_compile_cache/(?:torch_aot_compile/)?[0-9a-f]{8,}"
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
        The directories that were removed.
    """
    removed = []
    for entry in _vllm_entries(cache_dir, log) + _sglang_entries(cache_dir, log):
        if not os.path.isdir(entry):
            continue
        try:
            shutil.rmtree(entry)
        except OSError as e:
            logger.warning(f"Failed to remove compile cache {entry}: {e}")
            continue
        removed.append(entry)
    return removed


def _vllm_entries(cache_dir: str, log: str) -> List[str]:
    if not _COMPILER_ERROR.search(log):
        return []
    root = os.path.join(cache_dir, VLLM_CACHE_SUBDIRECTORY)
    return sorted(set(re.findall(re.escape(root) + _VLLM_ENTRY, log)))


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

import os

import pytest

from gpustack.worker import compile_cache
from gpustack.worker.compile_cache import discard_broken_entries, writable_by

AOT = "torch_compile_cache/torch_aot_compile/1041b8afcd7076c6b653353cf2689bae"
DYNAMO = "torch_compile_cache/1f76a5a2ee"
OTHER = "torch_compile_cache/torch_aot_compile/ffffffffffffffffffffffffffffffff"


def _entries(cache_dir):
    for entry in (AOT, DYNAMO, OTHER):
        (cache_dir / "vllm" / entry / "rank_0_0").mkdir(parents=True)
    return cache_dir / "vllm"


def _log(root, error):
    return (
        f"INFO Using cache directory: {root}/{DYNAMO}/rank_0_0/backbone\n"
        f"WARNING Compiling model again due to a load failure from "
        f"{root}/{AOT}/rank_0_0/model, reason: Ran out of input\n"
        f"{error}\n"
    )


@pytest.mark.parametrize(
    "error",
    [
        "torch._inductor.exc.InductorError: ValueError: could not convert string "
        "to float: ''",
        "torch._inductor.exc.InductorError: RuntimeError: Failed to import kernel.py",
    ],
)
def test_entries_of_an_engine_that_could_not_compile_are_removed(tmp_path, error):
    root = _entries(tmp_path)

    removed = discard_broken_entries(str(tmp_path), _log(root, error))

    assert removed == [str(root / DYNAMO), str(root / AOT)]
    assert not (root / DYNAMO).exists()
    assert not (root / AOT).exists()
    assert (root / OTHER).is_dir()


@pytest.mark.parametrize(
    "error",
    [
        "torch.OutOfMemoryError: CUDA out of memory.",
        "ValueError: To serve at least one request with the model's max seq len",
    ],
)
def test_other_failures_keep_the_cache(tmp_path, error):
    root = _entries(tmp_path)

    assert discard_broken_entries(str(tmp_path), _log(root, error)) == []
    assert (root / AOT).is_dir()


def test_entries_of_tasks_that_share_a_container_are_removed(tmp_path):
    entry = tmp_path / "vllm" / "isolated_devices" / "2" / AOT
    entry.mkdir(parents=True)

    removed = discard_broken_entries(
        str(tmp_path), f"InductorError: Failed to import {entry}/inductor_cache/a.py"
    )

    assert removed == [str(entry)]


@pytest.mark.parametrize(
    "frame, removed",
    [
        ("flashinfer/jit/utils.py", ["sglang/.cache/flashinfer"]),
        ("triton/compiler/compiler.py", ["sglang/triton"]),
        ("torch/cuda/__init__.py", []),
    ],
)
def test_sglang_kernels_are_removed_by_the_library_that_failed(
    tmp_path, frame, removed
):
    for directory in ("sglang/.cache/flashinfer", "sglang/triton", "vllm"):
        (tmp_path / directory).mkdir(parents=True)
    log = (
        'File "/sgl-workspace/sglang/python/sglang/srt/managers/scheduler.py", line 1\n'
        f'File "/opt/sglang/lib/python3.12/site-packages/{frame}", line 25\n'
        "UnicodeDecodeError: 'utf-8' codec can't decode byte 0xae in position 1\n"
    )

    assert discard_broken_entries(str(tmp_path), log) == [
        str(tmp_path / directory) for directory in removed
    ]


def test_paths_outside_the_cache_are_never_removed(tmp_path):
    root = _entries(tmp_path / "cache")
    outside = tmp_path / "models"
    outside.mkdir()
    log = (
        "InductorError\n"
        f"{root}/../../models\n"
        f"{root}/torch_compile_cache/../../../models\n"
        f"{outside}/torch_compile_cache/{'a' * 10}\n"
    )

    assert discard_broken_entries(str(tmp_path / "cache"), log) == []
    assert outside.is_dir()
    assert (root / AOT).is_dir()


@pytest.mark.parametrize(
    "mode, uid, gid, expected",
    [
        (0o755, None, None, True),
        (0o755, 0, None, True),
        (0o755, "owner", None, True),
        (0o755, "other", None, False),
        (0o775, "other", "group", True),
        (0o775, "other", None, False),
        (0o777, "other", None, True),
        (0o555, None, None, False),
    ],
)
def test_writable_by(tmp_path, monkeypatch, mode, uid, gid, expected):
    info = os.stat(tmp_path)
    ids = {"owner": info.st_uid, "other": info.st_uid + 1, "group": info.st_gid}
    # The result must not depend on whether the tests run as root.
    monkeypatch.setattr(compile_cache.os, "access", lambda *_: mode != 0o555)
    tmp_path.chmod(mode)
    try:
        assert (
            writable_by(str(tmp_path), ids.get(uid, uid), ids.get(gid, gid)) is expected
        )
    finally:
        tmp_path.chmod(0o755)


@pytest.mark.parametrize(
    "cache_entry, filename, error",
    [
        (f"vllm/{AOT}", "model.pkl", "AscendCompiler: EOFError: Ran out of input"),
        ("triton/1f76a5a2ee", "kernel.bin", "triton: RuntimeError: invalid magic"),
        ("ascend/graph-1", "kernel.om", "acl: RuntimeError: corrupt cache"),
        (
            "torchair/graph-1",
            "graph.pkl",
            "torch_npu: UnpicklingError: invalid load key",
        ),
    ],
)
def test_ascend_removes_only_the_named_damaged_entry(
    tmp_path, cache_entry, filename, error
):
    entry = tmp_path / cache_entry
    entry.mkdir(parents=True)
    keep = entry.with_name("other")
    keep.mkdir()
    nearby = keep / "healthy"
    nearby.touch()
    log = (
        f"INFO Using cache {nearby}\n"
        f'Traceback (most recent call last):\n  File "{entry / filename}", line 1\n'
        f"{error}\n"
    )
    assert discard_broken_entries(str(tmp_path), log) == [str(entry)]
    assert not entry.exists()
    assert nearby.is_file()


def test_bad_ascend_cache_file_can_be_removed_without_its_root(tmp_path):
    root = tmp_path / "ascend"
    root.mkdir()
    entry = root / "kernel.json"
    entry.touch()
    assert discard_broken_entries(str(tmp_path), f"acl: corrupted cache {entry}") == [
        str(entry)
    ]
    assert root.is_dir() and not entry.exists()


@pytest.mark.parametrize(
    "error",
    [
        "RuntimeError: NPU out of memory",
        "error: unrecognized arguments: --bad",
        "RuntimeError: HCCL communication failed",
    ],
)
def test_ascend_and_sglang_unrelated_failures_keep_compiler_caches(tmp_path, error):
    ascend = tmp_path / "triton" / "kernel"
    sglang = tmp_path / "sglang" / "triton"
    for entry in (ascend, sglang):
        entry.mkdir(parents=True)
    log = (
        'File "/opt/sglang/python/sglang/entry.py", line 1\n'
        'File "/opt/lib/triton/compiler.py", line 2\n'
        f"torch_npu: {error}: {ascend}/a.bin\n"
    )
    assert discard_broken_entries(str(tmp_path), log) == []
    assert ascend.is_dir() and sglang.is_dir()


def test_ascend_cache_symlinks_are_not_followed(tmp_path):
    external = tmp_path / "external"
    entry = external / "hash"
    entry.mkdir(parents=True)
    root = tmp_path / "cache"
    root.mkdir()
    (root / "triton").symlink_to(external, target_is_directory=True)
    log = f"triton: incompatible cache {root}/triton/hash/kernel.bin"
    assert discard_broken_entries(str(root), log) == []
    assert entry.is_dir()


@pytest.mark.parametrize(
    "message, error",
    [
        ("Using cache directory:", "EOFError: Ran out of input"),
        (
            "Failed to load cache, load failure from",
            "UnpicklingError: invalid load key",
        ),
    ],
)
def test_ascend_compiler_uses_logged_entry_when_traceback_only_names_source(
    tmp_path, message, error
):
    root = _entries(tmp_path)
    log = (
        "INFO HCCL connection timeout configured for this worker\n"
        f"INFO [backends.py] {message} {root}/{DYNAMO}/rank_0_0/backbone\n"
        "Traceback (most recent call last):\n"
        '  File "/vllm-workspace/vllm-ascend/vllm_ascend/compilation/'
        'compiler_interface.py", line 215\n'
        f"{error}\n"
    )
    assert discard_broken_entries(str(tmp_path), log) == [str(root / DYNAMO)]
    assert not (root / DYNAMO).exists()
    assert (root / AOT).is_dir() and (root / OTHER).is_dir()


@pytest.mark.parametrize("wrapper", ["", "torch._inductor.exc.InductorError: "])
def test_ascend_compiler_prefers_explicit_damage_path_to_startup_hint(
    tmp_path, wrapper
):
    root = _entries(tmp_path)
    log = (
        f"INFO [backends.py] Using cache directory: {root}/{DYNAMO}/rank_0_0/backbone\n"
        "Traceback (most recent call last):\n"
        f"{wrapper}EOFError: Ran out of input while reading cache {root}/{AOT}/model.pkl\n"
    )
    assert discard_broken_entries(str(tmp_path), log) == [str(root / AOT)]
    assert (root / DYNAMO).is_dir() and (root / OTHER).is_dir()


def test_ascend_compiler_startup_hint_cannot_follow_a_symlink(tmp_path):
    root = _entries(tmp_path / "cache")
    external = tmp_path / "external"
    external.mkdir()
    (root / "torch_compile_cache" / "fe12fe12").symlink_to(
        external, target_is_directory=True
    )
    log = (
        f"INFO Using cache directory: {root}/torch_compile_cache/fe12fe12/rank_0_0\n"
        "Traceback (most recent call last):\n"
        "EOFError: Ran out of input\n"
    )
    assert discard_broken_entries(str(tmp_path / "cache"), log) == []
    assert external.is_dir()


@pytest.mark.parametrize(
    "frame, directory, error",
    [
        ("flashinfer/jit/utils.py", ".cache/flashinfer", "SyntaxError: invalid syntax"),
        (
            "triton/compiler/compiler.py",
            "triton",
            "IndentationError: unexpected indent",
        ),
        (
            "flashinfer/jit/core.py",
            ".cache/flashinfer",
            "RuntimeError: kernel compilation failed",
        ),
        (
            "triton/compiler/compiler.py",
            "triton",
            "triton.compiler.errors.CompilationError: bad input",
        ),
    ],
)
def test_sglang_compiler_startup_errors_remove_the_affected_cache(
    tmp_path, frame, directory, error
):
    flashinfer = tmp_path / "sglang" / ".cache/flashinfer"
    triton = tmp_path / "sglang" / "triton"
    flashinfer.mkdir(parents=True)
    triton.mkdir(parents=True)
    log = (
        "Traceback (most recent call last):\n"
        '  File "/sgl-workspace/sglang/python/sglang/srt/managers/scheduler.py", line 1\n'
        f'  File "/opt/sglang/lib/python3.12/site-packages/{frame}", line 25\n'
        f"{error}\n"
    )
    removed = tmp_path / "sglang" / directory
    assert discard_broken_entries(str(tmp_path), log) == [str(removed)]
    assert not removed.exists()
    assert (triton if removed == flashinfer else flashinfer).is_dir()


@pytest.mark.parametrize("library", ["HCCL", "NCCL"])
def test_sglang_communication_failures_do_not_clear_caches(tmp_path, library):
    entry = tmp_path / "sglang" / "triton"
    entry.mkdir(parents=True)
    log = (
        '  File "/sglang/python/sglang/srt/managers/scheduler.py", line 1\n'
        '  File "/opt/site-packages/triton/compiler/compiler.py", line 25\n'
        f"RuntimeError: compilation interrupted because {library} communication failed\n"
    )
    assert discard_broken_entries(str(tmp_path), log) == []
    assert entry.is_dir()


def test_only_a_cached_triton_module_named_in_an_import_failure_is_removed(tmp_path):
    root = tmp_path / "sglang" / "triton"
    broken = root / "broken"
    healthy = root / "healthy"
    broken.mkdir(parents=True)
    healthy.mkdir()
    frames = (
        'File "/sglang/python/sglang/srt/managers/scheduler.py", line 1\n'
        'File "/lib/python/site-packages/triton/compiler/compiler.py", line 25\n'
    )
    log = frames + "ImportError: cannot import compiler from dependency"
    assert discard_broken_entries(str(tmp_path), log) == []
    assert broken.is_dir() and healthy.is_dir()
    log = frames + f"ImportError: {broken}/launcher.so: undefined symbol"
    assert discard_broken_entries(str(tmp_path), log) == [str(broken)]
    assert not broken.exists() and healthy.is_dir()

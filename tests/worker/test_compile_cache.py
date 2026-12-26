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

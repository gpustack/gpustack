"""Sharded test execution partitions files completely and propagates generator errors."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def shard_workspace(tmp_path):
    root = tmp_path / "repo"
    (root / "hack/lib").mkdir(parents=True)
    (root / "tests").mkdir(parents=True)
    shutil.copy2(ROOT / "hack/test.sh", root / "hack/test.sh")
    (root / "hack/lib/init.sh").write_text(
        "gpustack::log::info() { printf '%s\\n' \"$*\"; }\n"
        "gpustack::log::fatal() { printf '%s\\n' \"$*\" >&2; exit 1; }\n"
    )
    binary = tmp_path / "bin"
    binary.mkdir()
    uv = binary / "uv"
    uv.write_text(
        f"#!{sys.executable}\n"
        "import json, os, subprocess, sys\n"
        "args = sys.argv[1:]\n"
        "if args[:2] == ['run', 'python']:\n"
        "    raise SystemExit(subprocess.call([sys.executable, *args[2:]]))\n"
        "with open(os.environ['TEST_SHARD_LOG'], 'a') as output:\n"
        "    output.write(json.dumps(args) + '\\n')\n"
    )
    uv.chmod(0o755)
    log = tmp_path / "commands.jsonl"
    env = dict(os.environ, TEST_SHARD_LOG=str(log))
    env["PATH"] = str(binary) + os.pathsep + env["PATH"]
    return root, env, log


def invoke(root, env, *, shard_index, shard_total, extra_args=()):
    run_env = dict(
        env,
        TEST_SHARD_INDEX=str(shard_index),
        TEST_SHARD_TOTAL=str(shard_total),
    )
    return subprocess.run(
        ["bash", str(root / "hack/test.sh"), *extra_args],
        cwd=root,
        env=run_env,
        capture_output=True,
        text=True,
    )


def test_sharding_partitions_all_files_without_overlap(shard_workspace):
    root, env, log = shard_workspace
    expected = {
        "tests/a/test_one.py": "x" * 100,
        "tests/a/test_two.py": "x" * 500,
        "tests/b/three_test.py": "x" * 300,
        "tests/b/test_four.py": "x" * 200,
        "tests/test_five.py": "x" * 50,
    }
    for rel, content in expected.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)

    seen = []
    for idx in range(1, 4):
        result = invoke(root, env, shard_index=idx, shard_total=3)
        assert result.returncode == 0, result.stderr

    commands = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(commands) == 3
    for args in commands:
        assert args[:5] == ["run", "pytest", "-n", "auto", "--dist=loadscope"]
        seen.extend(args[5:])
    assert len(seen) == len(expected)
    assert set(seen) == set(expected)


def test_empty_shard_skips_pytest(shard_workspace):
    root, env, log = shard_workspace
    (root / "tests/test_only.py").write_text("def test_ok():\n    assert True\n")

    result = invoke(root, env, shard_index=2, shard_total=3)

    assert result.returncode == 0, result.stderr
    assert not log.exists()


def test_shard_generation_error_fails_instead_of_skipping(shard_workspace):
    root, env, log = shard_workspace
    (root / "tests/test_broken.py").symlink_to(root / "tests/nonexistent.py")

    result = invoke(root, env, shard_index=1, shard_total=2)

    assert result.returncode != 0
    assert not log.exists()

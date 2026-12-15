#!/usr/bin/env bash

set -o errexit
set -o nounset
set -o pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "${ROOT_DIR}/hack/lib/init.sh"

function test() {
  local pytest_args=()
  local workers="${PYTEST_WORKERS:-auto}"
  local has_workers_arg="false"
  local arg

  for arg in "$@"; do
    case "${arg}" in
      -n|-n=*|--numprocesses|--numprocesses=*)
        has_workers_arg="true"
        ;;
    esac
  done

  if [[ "${has_workers_arg}" == "false" && "${workers}" != "0" ]]; then
    pytest_args+=(-n "${workers}" --dist=loadscope)
  fi

  local shard_total="${TEST_SHARD_TOTAL:-1}"
  local shard_index="${TEST_SHARD_INDEX:-1}"

  if (( shard_total > 1 )); then
    if (( shard_index < 1 || shard_index > shard_total )); then
      gpustack::log::fatal "TEST_SHARD_INDEX (${shard_index}) must be between 1 and TEST_SHARD_TOTAL (${shard_total})"
    fi

    local shard_output
    shard_output="$(
      uv run python - "${ROOT_DIR}/tests" "${shard_index}" "${shard_total}" <<'PY'
import os
import sys
from pathlib import Path

tests_dir = Path(sys.argv[1])
shard_index = int(sys.argv[2])
shard_total = int(sys.argv[3])

files = sorted(
    {
        p.relative_to(tests_dir.parent).as_posix()
        for pattern in ("test_*.py", "*_test.py")
        for p in tests_dir.rglob(pattern)
    }
)
sized = sorted(files, key=lambda p: (-os.path.getsize(tests_dir.parent / p), p))
shards = [[] for _ in range(shard_total)]
totals = [0] * shard_total
for f in sized:
    idx = min(range(shard_total), key=lambda i: totals[i])
    shards[idx].append(f)
    totals[idx] += os.path.getsize(tests_dir.parent / f)

for f in sorted(shards[shard_index - 1]):
    print(f)
PY
    )"

    local shard_files=()
    local file
    while IFS= read -r file; do
      if [[ -n "${file}" ]]; then
        shard_files+=("${file}")
      fi
    done <<< "${shard_output}"

    if (( ${#shard_files[@]} == 0 )); then
      gpustack::log::info "no test files in shard ${shard_index}/${shard_total}, skipping"
      return 0
    fi

    gpustack::log::info "running test shard ${shard_index}/${shard_total} (${#shard_files[@]} files)"
    uv run pytest ${pytest_args[@]+"${pytest_args[@]}"} "$@" "${shard_files[@]}"
  else
    uv run pytest ${pytest_args[@]+"${pytest_args[@]}"} "$@"
  fi
}

#
# main
#

gpustack::log::info "+++ TEST +++"
test "$@"
gpustack::log::info "--- TEST ---"

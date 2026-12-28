#!/usr/bin/env bash

set -o errexit
set -o nounset
set -o pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "${ROOT_DIR}/hack/lib/init.sh"

function test_changed() {
  local base_args=()
  if [[ -n "${BASE_REF:-}" ]]; then
    base_args=(--base-ref "${BASE_REF}")
  fi

  local targets_output
  targets_output="$(
    uv run python "${ROOT_DIR}/hack/changed_files.py" --mode test-targets \
      ${base_args[@]+"${base_args[@]}"}
  )"

  local targets=()
  local target
  while IFS= read -r target; do
    if [[ -n "${target}" ]]; then
      targets+=("${target}")
    fi
  done <<< "${targets_output}"

  if (( ${#targets[@]} == 0 )); then
    gpustack::log::info "no mapped unit tests for changed files"
    return 0
  fi

  gpustack::log::info "running focused tests: ${targets[*]}"
  "${ROOT_DIR}/hack/test.sh" "$@" "${targets[@]}"
}

#
# main
#

gpustack::log::info "+++ TEST CHANGED +++"
test_changed "$@"
gpustack::log::info "--- TEST CHANGED ---"

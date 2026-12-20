#!/usr/bin/env bash

set -o errexit
set -o nounset
set -o pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "${ROOT_DIR}/hack/lib/init.sh"

function lint_changed() {
  local base_args=()
  if [[ -n "${BASE_REF:-}" ]]; then
    base_args=(--base-ref "${BASE_REF}")
  fi

  local changed_output
  changed_output="$(
    uv run python "${ROOT_DIR}/hack/changed_files.py" --mode files \
      ${base_args[@]+"${base_args[@]}"}
  )"

  local changed_files=()
  local file
  while IFS= read -r file; do
    if [[ -n "${file}" ]]; then
      changed_files+=("${file}")
    fi
  done <<< "${changed_output}"

  if (( ${#changed_files[@]} == 0 )); then
    gpustack::log::info "no changed files to lint"
    return 0
  fi

  gpustack::log::info "running pre-commit on ${#changed_files[@]} changed file(s)"
  uv run pre-commit run --show-diff-on-failure --files "${changed_files[@]}"

  local py_output
  py_output="$(
    uv run python "${ROOT_DIR}/hack/changed_files.py" --mode python-lint \
      ${base_args[@]+"${base_args[@]}"}
  )"

  local py_files=()
  while IFS= read -r file; do
    if [[ -n "${file}" ]]; then
      py_files+=("${file}")
    fi
  done <<< "${py_output}"

  if (( ${#py_files[@]} > 0 )); then
    gpustack::log::info "running flake8-bugbear on ${#py_files[@]} changed Python file(s)"
    uv run flake8 --select=B --ignore=B008,B950 "${py_files[@]}"
  fi
}

#
# main
#

gpustack::log::info "+++ LINT CHANGED +++"
lint_changed
gpustack::log::info "--- LINT CHANGED ---"

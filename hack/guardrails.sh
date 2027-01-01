#!/usr/bin/env bash

set -o errexit
set -o nounset
set -o pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "${ROOT_DIR}/hack/lib/init.sh"

function require_flake8_bugbear() {
  local version_out
  if ! version_out="$(uv run flake8 --version 2>&1)"; then
    gpustack::log::fatal "flake8 is required for bugbear checks: ${version_out}"
  fi
  if [[ "${version_out}" != *"flake8-bugbear"* ]]; then
    gpustack::log::fatal "flake8-bugbear plugin is not installed in the active environment (${version_out})"
  fi
}

function run_guardrails() {
  local base_args=()
  if [[ -n "${BASE_REF:-}" ]]; then
    base_args=(--base-ref "${BASE_REF}")
  fi

  local base_ref
  base_ref="$(
    uv run python "${ROOT_DIR}/hack/changed_files.py" --mode base-ref \
      ${base_args[@]+"${base_args[@]}"}
  )"

  local migration_args=(--base-ref "${base_ref}")
  local py_lint_args=(--mode python-lint --base-ref "${base_ref}")
  if [[ "${COMMITTED_ONLY:-false}" == "true" ]]; then
    py_lint_args+=(--committed-only)
  else
    migration_args+=(--include-working-tree)
  fi
  if [[ "${REQUIRE_RELEASE_TAG:-false}" == "true" ]]; then
    migration_args+=(--require-release-tag)
  fi

  gpustack::log::info "checking Alembic migration guardrails (base: ${base_ref})"
  uv run python "${ROOT_DIR}/hack/check_migrations.py" "${migration_args[@]}"

  gpustack::log::info "checking generated client freshness"
  uv run python "${ROOT_DIR}/hack/check_codegen.py"

  gpustack::log::info "checking AST security guardrails"
  uv run python "${ROOT_DIR}/hack/check_security.py" --all

  gpustack::log::info "checking AST performance guardrails"
  uv run python "${ROOT_DIR}/hack/check_perf_guardrails.py" --all

  local py_output
  py_output="$(
    uv run python "${ROOT_DIR}/hack/changed_files.py" "${py_lint_args[@]}"
  )"

  local py_files=()
  local file
  while IFS= read -r file; do
    if [[ -n "${file}" ]]; then
      py_files+=("${file}")
    fi
  done <<< "${py_output}"

  if (( ${#py_files[@]} > 0 )); then
    require_flake8_bugbear
    gpustack::log::info "running flake8-bugbear on ${#py_files[@]} changed Python file(s)"
    uv run flake8 --select=B --ignore=B008,B950 "${py_files[@]}"
  else
    gpustack::log::info "no changed Python files for flake8-bugbear"
  fi
}

#
# main
#

gpustack::log::info "+++ GUARDRAILS +++"
run_guardrails
gpustack::log::info "--- GUARDRAILS ---"

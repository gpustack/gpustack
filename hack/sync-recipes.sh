#!/usr/bin/env bash

set -o errexit
set -o nounset
set -o pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "${ROOT_DIR}/hack/lib/init.sh"

# Regenerates gpustack/assets/model-recipes.yaml from vLLM recipes, the SGLang
# cookbook and the Hygon inference cookbook. vLLM recipes is read from its
# published JSON API. The SGLang cookbook lives in the sglang repository, which
# exports the command each of its cells renders; only those exports and the
# pages and configs naming their images are checked out, at SGLANG_REF. The
# Hygon cookbook lives in HYGON_COOKBOOK_REPO at HYGON_COOKBOOK_REF; only its
# vLLM/SGLang deployment docs and docker image table are checked out. An image
# tagged latest stands for the release SGLang marks latest on GitHub: a version
# tag is pushed while its release is still being prepared.
# Models the packaged catalogs name are imported whatever their age, since the
# catalog deploys through their recipes.
#
# Each repository is looked up on ModelScope, for clusters that reach only
# ModelScope. What the importer cannot find there is mapped in
# hack/recipes/modelscope.yaml; with RECIPES_AGENT set to an agent's
# non-interactive command that reads a prompt on stdin (e.g. "claude -p"), the
# agent is asked to map it, and the import runs again with its answers.
#
# HF_TOKEN, when set, lets the importer read gated repositories' creation dates
# and configs; without it those models are reported and left out.
SGLANG_REPO="${SGLANG_REPO:-https://github.com/sgl-project/sglang.git}"
SGLANG_REF="${SGLANG_REF:-main}"
SGLANG_LATEST_RELEASE_URL="${SGLANG_LATEST_RELEASE_URL:-https://api.github.com/repos/sgl-project/sglang/releases/latest}"
HYGON_COOKBOOK_REPO="${HYGON_COOKBOOK_REPO:-https://github.com/HYGON-AI/inference-cookbook-das.git}"
HYGON_COOKBOOK_REF="${HYGON_COOKBOOK_REF:-main}"
RECIPES_AGENT="${RECIPES_AGENT:-}"

function sglang_latest_release() {
  curl --fail --silent --show-error --location "${SGLANG_LATEST_RELEASE_URL}" |
    sed -n 's#^ *"tag_name": *"v\([0-9][0-9.]*\(\.post[0-9]*\)\{0,1\}\)",*$#\1#p'
}

function sync_recipes() {
  local workdir release
  workdir="$(mktemp -d)"
  # shellcheck disable=SC2064
  trap "rm -rf '${workdir}'" EXIT

  gpustack::log::info "cloning the cookbook from ${SGLANG_REPO} at ${SGLANG_REF}"
  git clone --quiet --depth 1 --filter=blob:none --sparse --branch "${SGLANG_REF}" \
    "${SGLANG_REPO}" "${workdir}/sglang"
  git -C "${workdir}/sglang" sparse-checkout set \
    python/sglang/cli/_commands docs/cookbook docs/src/snippets/configs

  gpustack::log::info "cloning the Hygon cookbook from ${HYGON_COOKBOOK_REPO} at ${HYGON_COOKBOOK_REF}"
  git clone --quiet --depth 1 --filter=blob:none --sparse --branch "${HYGON_COOKBOOK_REF}" \
    "${HYGON_COOKBOOK_REPO}" "${workdir}/hygon-cookbook"
  git -C "${workdir}/hygon-cookbook" sparse-checkout set --no-cone \
    /docs/model-deployment/vllm \
    /docs/model-deployment/sglang \
    /docs/model-deployment/docker_images.md
  release="$(sglang_latest_release)"
  if [[ -z "${release}" ]]; then
    gpustack::log::fatal "no SGLang release found at ${SGLANG_LATEST_RELEASE_URL}"
  fi
  gpustack::log::info "the newest SGLang release is ${release}"

  local unresolved="${workdir}/modelscope-unresolved.txt"
  import_recipes "${workdir}" "${release}" "${unresolved}" "$@"

  if [[ -n "${RECIPES_AGENT}" ]] && [[ -s "${unresolved}" ]]; then
    gpustack::log::info "asking the agent to map $(wc -l <"${unresolved}" | tr -d ' ') repositories on ModelScope"
    # shellcheck disable=SC2086
    cat "${ROOT_DIR}/hack/recipes/modelscope-agent.md" "${unresolved}" |
      (cd "${ROOT_DIR}" && ${RECIPES_AGENT})
    import_recipes "${workdir}" "${release}" "${unresolved}" "$@"
  fi
}

function import_recipes() {
  local workdir="$1" release="$2" unresolved="$3"
  shift 3
  uv run python "${ROOT_DIR}/hack/import_recipes.py" \
    --sglang "${workdir}/sglang" \
    --sglang-release "${release}" \
    --hygon-cookbook "${workdir}/hygon-cookbook" \
    --modelscope-unresolved "${unresolved}" \
    --output "${ROOT_DIR}/gpustack/assets/model-recipes.yaml" \
    "$@"
}

#
# main
#

gpustack::log::info "+++ SYNC RECIPES +++"
sync_recipes "$@"
gpustack::log::info "--- SYNC RECIPES ---"

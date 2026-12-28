#!/usr/bin/env bash

set -o errexit -o nounset -o pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "${ROOT_DIR}/hack/lib/init.sh"

uv run python "${ROOT_DIR}/hack/import_recipes.py" --build-only "$@"

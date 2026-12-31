#!/usr/bin/env bash
# One-time (or per-release) prep: build the DinD workspace, start the
# private registry, push the offline image set via `gpustack copy-images`,
# and stage the model into the shared cache. Host daemon is never touched.
# Idempotent: existing registry tags are skipped by skopeo digest checks
# and an already-staged model is not re-downloaded.
set -euo pipefail
cd "$(dirname "$0")"
# shellcheck disable=SC1091
source .env

# Preflight: fail fast on external port conflicts instead of dying deep inside
# `docker compose up -d` with a bare "address already in use". Ports already
# published by this stack are expected during idempotent prep and upgrades.
compose_project="${COMPOSE_PROJECT_NAME:-airgap-sandbox}"
port_conflict=0
for port in "${REGISTRY_PORT}" "${UI_PORT}"; do
  holders=""
  own_port=0
  while IFS='|' read -r project holder; do
    [ -n "${holder}" ] || continue
    if [ "${project}" = "${compose_project}" ]; then
      own_port=1
    else
      holders+="${holders:+$'\n'}${holder}"
    fi
  done < <(docker ps --format '{{.Label "com.docker.compose.project"}}|{{.Names}} ({{.Image}})' --filter "publish=${port}")
  if [ -n "${holders}" ]; then
    echo "FAIL: port ${port} is published by container(s): ${holders}" >&2
    port_conflict=1
    continue
  fi
  if [ "${own_port}" -eq 1 ]; then
    continue
  fi
  if listeners=$(ss -tlnH "sport = :${port}" 2>/dev/null) && [ -n "${listeners}" ]; then
    echo "FAIL: port ${port} is already in use on the host:" >&2
    # name the owning process when passwordless sudo is available
    sudo -n ss -tlnp "sport = :${port}" >&2 2>/dev/null || echo "${listeners}" >&2
    port_conflict=1
  fi
done
if [ "${port_conflict}" -ne 0 ]; then
  echo "free the port(s) above, or set different registry_port/ui_port in the e2e airgap config" >&2
  exit 1
fi

HOST_IP=$(hostname -I | awk '{print $1}')
MODEL_DIR_NAME="${MODEL_REPO##*/}"

mkdir -p "${AIRGAP_DATA}"/{registry,docker,gpustack/cache}

docker compose build workspace
docker compose up -d

echo "waiting for registry on ${HOST_IP}:${REGISTRY_PORT}..."
until curl -s -o /dev/null "http://${HOST_IP}:${REGISTRY_PORT}/v2/"; do sleep 2; done

# Offline image set: docker.io -> private registry (skopeo push, no host daemon involvement)
docker pull "gpustack/gpustack:${GPUSTACK_TAG}"
docker run --rm --entrypoint "" "gpustack/gpustack:${GPUSTACK_TAG}" gpustack copy-images \
  --platform linux/amd64 --backend cuda --backend-version "${CUDA_VERSION}" \
  --service vllm --service-version "${VLLM_VERSION}" \
  --destination "${HOST_IP}:${REGISTRY_PORT}"

# Stage the model into the cache shared with the workspace (jumper-equivalent step)
if [ ! -f "${AIRGAP_DATA}/gpustack/cache/${MODEL_DIR_NAME}/config.json" ]; then
  docker run --rm -v "${AIRGAP_DATA}/gpustack/cache:/cache" python:3.12-slim bash -c \
    "pip install -q 'huggingface_hub[cli]' && hf download ${MODEL_REPO} --local-dir /cache/${MODEL_DIR_NAME}"
fi

docker pull curlimages/curl

echo "prep done. host=${HOST_IP} ui=http://${HOST_IP}:${UI_PORT} gpustack=${GPUSTACK_TAG} cuda=${CUDA_VERSION} vllm=${VLLM_VERSION}"

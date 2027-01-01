#!/usr/bin/env bash
# Per-round airgap test: prove the network isolation, start GPUStack inside
# the workspace, and leave the sandbox ready for deployment via deploy.sh
# (or the UI). Running it again with a different GPUSTACK_TAG restarts the
# gpustack container over the same data directory (upgrade path).
set -euo pipefail
cd "$(dirname "$0")"
# shellcheck disable=SC1091
source .env

echo "== waiting for inner dockerd =="
for _ in $(seq 1 30); do
  docker compose exec -T workspace docker info >/dev/null 2>&1 && break
  sleep 2
done
docker compose exec -T workspace docker info >/dev/null 2>&1 || { echo "inner dockerd not ready"; exit 1; }

echo "== V1: airgap proof =="
if docker compose exec -T workspace curl -m 5 -sI https://gpustack.ai >/dev/null 2>&1; then
  echo "FAIL: workspace can reach the internet"
else
  echo "OK: workspace has no internet"
fi
docker run --rm curlimages/curl -s -o /dev/null -m 5 https://gpustack.ai \
  && echo "OK: online plane still reachable (control)"
if docker run --rm --network airgap-net curlimages/curl -m 5 -sI https://gpustack.ai >/dev/null 2>&1; then
  echo "FAIL: airgap-net reachable"
else
  echo "OK: airgap-net blocks egress"
fi

echo "== V2: inner daemon registry config =="
docker compose exec -T workspace docker info 2>/dev/null | grep -iA 10 "registry"

echo "== start gpustack inside the workspace (original step 12, verbatim) =="
docker compose exec -T workspace docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
docker compose exec -T workspace docker run -d --restart unless-stopped --runtime nvidia \
  --name "${CONTAINER_NAME}" --network host --privileged \
  -v /var/run/docker.sock:/var/run/docker.sock -v /var/lib/gpustack:/var/lib/gpustack \
  "gpustack/gpustack:${GPUSTACK_TAG}" --enable-worker --bootstrap-password "${BOOTSTRAP_PASSWORD}"

echo "UI: http://$(hostname -I | awk '{print $1}'):${UI_PORT}  tag=${GPUSTACK_TAG} vllm=${VLLM_VERSION}"
echo "registry hits: docker compose logs -f registry   |   deploy: ./deploy.sh"

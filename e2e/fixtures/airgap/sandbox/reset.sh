#!/usr/bin/env bash
# Standard round reset: stop the stack, wipe the workspace filesystems
# (inner docker image store + gpustack data, keeping the model cache), so
# the next round re-pulls every image through the mirror — the path under
# test. The registry and staged model are kept.
set -euo pipefail
cd "$(dirname "$0")"
# shellcheck disable=SC1091
source .env

docker compose down
# inner-store and gpustack data are root-owned (written by the privileged
# workspace); clean them from a container instead of sudo. The container
# also creates the gpustack dir (missing on a fresh host or after the
# data root was wiped) and hands the data root itself back to the SSH
# user — docker creates a missing bind-mount source as root, which would
# otherwise block prep.sh's host-side mkdir
HOST_UID=$(id -u)
HOST_GID=$(id -g)
docker run --rm -v "${AIRGAP_DATA}:/d" alpine:3 sh -c \
  "chown ${HOST_UID}:${HOST_GID} /d && mkdir -p /d/gpustack && rm -rf /d/docker && find /d/gpustack -mindepth 1 -maxdepth 1 ! -name cache -exec rm -rf {} + && chown -R 1000:1000 /d/gpustack"
echo "reset done (registry + model cache kept). next: ./prep.sh && ./run.sh && ./deploy.sh"

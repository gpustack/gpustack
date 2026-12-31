#!/command/with-contenv /bin/bash
# shellcheck shell=bash
# shellcheck disable=SC1091,SC1090

SCRIPT_ROOT=/etc/s6-overlay/scripts
source "$SCRIPT_ROOT/base.sh"

stopGPUStackServer "${GPUSTACK_RUN_DIR}/server.pid" "${GPUSTACK_STOP_WAIT_SECONDS:-5}"

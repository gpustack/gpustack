#!/bin/bash

function readinessCheck() {
    # $1=name
    # $2=port
    # $3=timeout
    timeout="${3:-0}"
    while true; do
        if [ "$timeout" -gt 0 ]; then
            timeout=$((timeout - 1))
            if [ "$timeout" -eq 0 ]; then
                echo "[ERROR] Timeout while waiting for $1 to be ready."
                exit 1
            fi
        fi
        echo "Checking the readiness of $1..."
        if nc -z 127.0.0.1 "$2"; then
            break
        fi
        sleep 1
    done
}

function httpReadinessCheck() {
    # $1=name
    # $2=url
    # $3=timeout_seconds (optional; 0 = wait forever)
    # $4=interval_seconds (optional; default 0.2)
    local name="$1"
    local url="$2"
    local timeout="${3:-0}"
    local interval="${4:-0.2}"
    local deadline=0
    if [ "$timeout" -gt 0 ]; then
        deadline=$((SECONDS + timeout))
    fi
    while true; do
        if curl -sf --noproxy '*' --max-time 1 "$url" >/dev/null 2>&1; then
            return 0
        fi
        if [ "$timeout" -gt 0 ] && [ "$SECONDS" -ge "$deadline" ]; then
            echo "[ERROR] Timeout after ${timeout}s while waiting for ${name} (${url}) to be ready." >&2
            return 1
        fi
        sleep "$interval"
    done
}

function drainGatewayListeners() {
    # $1=envoy_admin_port
    local admin_port="${1:-15000}"
    # Activate immediate Connection: close / GOAWAY draining on existing
    # connections, then stop accepting new connections immediately while
    # preserving in-flight requests and the Wasm token-usage flush tick.
    curl -sf --noproxy '*' --max-time 1 -X POST \
        "http://127.0.0.1:${admin_port}/drain_listeners?graceful" >/dev/null 2>&1 || true
    curl -sf --noproxy '*' --max-time 1 -X POST \
        "http://127.0.0.1:${admin_port}/drain_listeners" >/dev/null 2>&1 || true
}

function runGatewayWithDrain() {
    # $1=envoy_admin_port
    # $2..=pilot-agent command and arguments
    local admin_port="$1"
    shift
    local child_pid=""
    local stopping=0
    local signaled=0

    # shellcheck disable=SC2317,SC2329
    _on_gateway_signal() {
        signaled=1
        if [ "$stopping" -eq 1 ]; then
            return 0
        fi
        stopping=1
        echo "[INFO] Draining Envoy listeners before stopping pilot-agent."
        drainGatewayListeners "$admin_port"
        if [ -n "$child_pid" ]; then
            kill -TERM "$child_pid" 2>/dev/null || true
        fi
    }
    trap _on_gateway_signal TERM INT

    "$@" &
    child_pid=$!
    if [ "$stopping" -eq 1 ]; then
        kill -TERM "$child_pid" 2>/dev/null || true
    fi

    local exit_status=0
    local wait_status=0
    local first_wait=1
    # `wait` returns >128 when interrupted by a trapped signal; retry whenever
    # the trap ran so we collect pilot-agent's actual exit status even if it
    # exited before `wait` returned. Ignore 127 on retries so a post-wait
    # signal race cannot overwrite an already-collected exit status.
    while true; do
        signaled=0
        wait "$child_pid" && wait_status=0 || wait_status=$?
        if [ "$first_wait" -eq 1 ] || [ "$wait_status" -ne 127 ]; then
            exit_status=$wait_status
        fi
        first_wait=0
        if [ "$signaled" -eq 0 ] || [ "$wait_status" -le 128 ]; then
            break
        fi
    done
    trap - TERM INT
    # pilot-agent exits 0 even when Envoy terminates abnormally (e.g. SIGKILL
    # or crash). Translate an unexpected zero exit without a shutdown signal
    # into a non-zero exit so s6 restarts the gateway longrun.
    if [ "$stopping" -eq 0 ] && [ "$exit_status" -eq 0 ] && [ "$(_serviceWantedUp "${GATEWAY_SERVICE_DIR:-.}")" != "false" ]; then
        echo "[WARN] Gateway proxy exited with code 0 without a shutdown signal; exiting non-zero for s6 restart." >&2
        return 1
    fi
    return "$exit_status"
}

function stopGPUStackServer() {
    # $1=pid_file
    # $2=timeout_seconds (default 4)
    local pid_file="$1"
    local timeout="${2:-4}"
    if [ ! -f "$pid_file" ]; then
        return 0
    fi
    local pid
    pid=$(tr -d '[:space:]' < "$pid_file" 2>/dev/null || true)
    if [[ ! "$pid" =~ ^[0-9]+$ ]] || ! kill -0 "$pid" 2>/dev/null; then
        return 0
    fi
    if [ -r "/proc/${pid}/cmdline" ]; then
        local cmdline
        cmdline=$(tr '\0' ' ' < "/proc/${pid}/cmdline" 2>/dev/null || true)
        if [[ "$cmdline" != *"gpustack"* ]] || [[ "$cmdline" != *"start"* ]] || [[ "$cmdline" == *"serve-usage"* ]]; then
            echo "[WARN] Skipping SIGTERM for PID ${pid} from ${pid_file}: unexpected command line." >&2
            return 0
        fi
    fi
    echo "[INFO] Sending SIGTERM to GPUStack server (PID ${pid}) before stopping PostgreSQL."
    kill -TERM "$pid" 2>/dev/null || true
    local deadline=$((SECONDS + timeout))
    while kill -0 "$pid" 2>/dev/null; do
        if [ "$SECONDS" -ge "$deadline" ]; then
            echo "[WARN] GPUStack server (PID ${pid}) did not exit within ${timeout}s; continuing shutdown." >&2
            return 0
        fi
        sleep 0.1
    done
    echo "[INFO] GPUStack server (PID ${pid}) exited cleanly."
    return 0
}

function createDir() {
    mkdir -p "$1"
    chmod 755 "$1"
}

function waitForConfig() {
    local name="$1"
    local path="$2"
    local silent_mode="${3:-false}"
    local count=0
    local sleep_time=1
    while true; do
        if [ -f "$path" ]; then
            break
        fi
        ((count++))
            if [ $count -le 10 ]; then
                if [ "$silent_mode" != "true" ]; then
                    echo "Waiting for $name configuration from GPUStack..."
                fi
                sleep_time=1
        else
            if [ "$silent_mode" != "true" ]; then
                echo "$name configuration is still missing. This component may be disabled."
            fi
            sleep_time=$((sleep_time * 2))
            [ $sleep_time -gt 30 ] && sleep_time=30
        fi
        sleep $sleep_time
    done
}

function _serviceWantedUp() {
  local service_dir="${1:-.}"
  if command -v s6-svstat >/dev/null 2>&1; then
    local wanted_up
    if wanted_up="$(s6-svstat -o wantedup "${service_dir}" 2>/dev/null)" && [[ -n "${wanted_up}" ]]; then
      echo "${wanted_up}"
      return 0
    fi
  fi
  echo "true"
}

function handleServiceExit() {
  local service_name="$1"
  local exit_code_service="$2"
  local exit_code_signal="$3"

  local exit_code_file="${S6_EXIT_CODE_FILE:-/run/s6-linux-init-container-results/exitcode}"
  local halt_bin="${S6_HALT_BIN:-/run/s6/basedir/bin/halt}"
  local exit_code_container=0

  [[ -f "${exit_code_file}" ]] && exit_code_container=$(<"${exit_code_file}")

  # During intentional s6-rc teardown, do not re-trigger halt or overwrite the
  # container exit code if a service had to be terminated by signal.
  if [[ "$(_serviceWantedUp)" == "false" ]]; then
    if [[ "${exit_code_service}" -eq 256 ]]; then
      if [[ "${exit_code_signal}" -eq 15 ]]; then
        echo "[INFO] Service '${service_name}' stopped by signal ${exit_code_signal} during shutdown."
      else
        echo "[WARN] Service '${service_name}' terminated by signal ${exit_code_signal} during shutdown (code: ${exit_code_service}); continuing shutdown." >&2
      fi
    elif [[ "${exit_code_service}" -ne 0 ]]; then
      echo "[WARN] Service '${service_name}' exited with code ${exit_code_service} during shutdown; continuing shutdown." >&2
    else
      echo "[INFO] Service '${service_name}' stopped cleanly."
    fi
    return 0
  fi

  echo "[INFO] Service '${service_name}' exited (code: ${exit_code_service}, signal: ${exit_code_signal})"

  # Case 1: Exit by signal
  if [[ "${exit_code_service}" -eq 256 ]]; then
    # If SIGTERM, stop the container cleanly unless a failure exit code is already set
    if [[ "${exit_code_signal}" -eq 15 ]]; then
      if [[ "${exit_code_container}" -eq 0 ]]; then
        echo 0 > "${exit_code_file}"
      fi
    elif [[ "${exit_code_container}" -eq 0 ]]; then
      # Write translated signal code if the container exit code isn't already set
      echo $((128 + exit_code_signal)) > "${exit_code_file}"
    fi

    echo "[INFO] Service '${service_name}' exited by signal, shutting down container..."
    exec "${halt_bin}"

  # Case 2: non-zero exit → fatal → shutdown container
  elif [[ "${exit_code_service}" -ne 0 ]]; then

    # Update container exit code if not already set
    if [[ "${exit_code_container}" -eq 0 ]]; then
      echo "${exit_code_service}" > "${exit_code_file}"
    fi

    echo "[INFO] Service '${service_name}' exited with non-zero code, shutting down container..."
    exec "${halt_bin}"
  fi

  # Case 3: zero exit → exit normally
  echo "[INFO] Service '${service_name}' exited normally."
  exec "${halt_bin}"
}

function handleOptionalServiceExit() {
  # For optional and restartable services, allow s6 to restart instead of halting the container
  #
  # s6 finish script exit codes:
  # - exit 0: finish script succeeded, s6 will restart the service (default policy for longrun)
  # - exit 125: tell s6 not to restart the service
  # - other non-zero: finish script failed
  #
  # Service exit codes:
  # - EXIT_CODE 256: process was killed by a signal (signal number in EXIT_SIGNAL)
  # - EXIT_CODE 0: process exited normally
  # - other non-zero: process crashed or errored

  local service_name="$1"
  local exit_code_service="${2:-0}"
  local exit_code_signal="${3:-0}"

  if [[ "$(_serviceWantedUp)" == "false" ]]; then
    if [[ "${exit_code_service}" -eq 256 ]] && [[ "${exit_code_signal}" -ne 15 ]]; then
      echo "[WARN] Service '${service_name}' terminated by signal ${exit_code_signal} during shutdown (code: ${exit_code_service})." >&2
    elif [[ "${exit_code_service}" -ne 0 ]] && [[ "${exit_code_service}" -ne 256 ]]; then
      echo "[WARN] Service '${service_name}' exited with code ${exit_code_service} during shutdown." >&2
    else
      echo "[INFO] Service '${service_name}' stopped during shutdown." >&2
    fi
    exit 125
  fi

  # Case 1: Exit by SIGTERM (signal 15) - container is shutting down
  if [[ "${exit_code_service}" -eq 256 ]] && [[ "${exit_code_signal}" -eq 15 ]]; then
    echo "[INFO] Service '${service_name}' received SIGTERM (container shutting down)" >&2
    echo "[INFO] Service '${service_name}' will not be restarted." >&2
    exit 125  # Tell s6 not to restart during shutdown

  # Case 2: Exit by other signals (SIGKILL, SIGHUP, etc.)
  elif [[ "${exit_code_service}" -eq 256 ]]; then
    echo "[WARN] Service '${service_name}' exited by signal ${exit_code_signal} (exit code: ${exit_code_service})" >&2
    echo "[INFO] Service '${service_name}' will be restarted by s6." >&2
    exit 0  # Allow s6 to restart the service

  # Case 3: Non-zero exit code (crash, error)
  elif [[ "${exit_code_service}" -ne 0 ]]; then
    echo "[ERROR] Service '${service_name}' exited with non-zero code: ${exit_code_service}" >&2
    echo "[INFO] Service '${service_name}' will be restarted by s6." >&2
    exit 0  # Allow s6 to restart the service

  # Case 4: Normal exit (code 0, no signal)
  else
    echo "[INFO] Service '${service_name}' exited normally (code: ${exit_code_service}, signal: ${exit_code_signal})" >&2
    echo "[INFO] Service '${service_name}' will not be restarted." >&2
    exit 125  # Tell s6 not to restart
  fi
}

export GPUSTACK_RUN_DIR="${GPUSTACK_RUN_DIR:-/run/gpustack}"
createDir "$GPUSTACK_RUN_DIR"

# shellcheck disable=SC2034
export GPUSTACK_GATEWAY_CONFIG="${GPUSTACK_RUN_DIR}/gateway/.env"

# shellcheck disable=SC2034
export GPUSTACK_POSTGRES_CONFIG="${GPUSTACK_RUN_DIR}/postgresql/.env"

# shellcheck disable=SC2034
export GPUSTACK_OBSERVABILITY_CONFIG="${GPUSTACK_RUN_DIR}/observability/.env"

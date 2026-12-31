# GPUStack E2E Test Framework

## Overview

This test framework is designed for GPUStack release regression testing. It supports flexible test case selection via tags, suitable for different GPU environments.

## Prerequisites

- Docker installed and configured
- NVIDIA Container Toolkit configured (for NVIDIA GPU environments)
- Python 3.10+
- Network access (for pulling models and images)

## Directory Structure

```
e2e/
├── README.md                 # This document
├── conftest.py               # pytest fixtures and configuration
├── pytest.ini                # pytest configuration and markers
├── config.yaml.example       # Configuration example
├── release_matrix.yaml       # Release support matrix (case → coordinates)
├── release_hardware.yaml     # CI GPU machine routes (workflow ↔ runners)
├── utils/                    # Client, config, docker/k8s/ssh helpers, plus
│   └── tests/                #   release-validation, soak, airgap and
│                             #   evidence modules (unit-tested here)
├── fixtures/                 # Test data
│   ├── __init__.py           # Path helpers (ASSETS_DIR, asset_path)
│   ├── assets/               # Static test assets (images, audio)
│   └── airgap/               # Airgap offline-deployment sandbox (compose
│       └── sandbox/          #   project + scripts, driven over SSH)
└── tests/                    # Test cases
    ├── installation/         # Installation and deployment tests (incl. airgap)
    ├── model/                # Model deployment, multimodal, tool call and
    │                         #   dense core matrix tests
    ├── worker/               # Worker management tests
    ├── upgrade/              # Upgrade tests
    ├── provider/             # Provider tests
    ├── route/                # Route tests
    ├── stability/            # Stability and engine soak tests
    ├── distributed/          # Distributed deployment tests
    ├── benchmark/            # Benchmark tests
    └── auth/                 # API key security tests
```

Three files from the initial commit still await their per-case Allure labels
(`@allure.title` / `@allure.story`): `tests/installation/test_version.py`,
`tests/benchmark/test_benchmark.py` and `tests/worker/test_worker_management.py`.
Until converted they appear in Allure with the bare function name as the
title and no story layer.

## Test Modes

### 1. Auto Mode (Default)

Connect to the configured GPUStack server when `server.url` is reachable;
otherwise deploy a session-shared GPUStack container via Docker and run the
client-based tests against it:

```bash
uv run pytest -c e2e/pytest.ini e2e/tests -v
GPUSTACK_ADMIN_PASSWORD=123456 uv run pytest -c e2e/pytest.ini e2e/tests -v
GPUSTACK_SERVER_URL=http://192.168.1.100:80 GPUSTACK_ADMIN_PASSWORD=123456 \
  uv run pytest -c e2e/pytest.ini e2e/tests -v
```

The auto-deployed server container (`<container_prefix>-shared-server`):

- runs in all-in-one mode and is shared by every test that needs a
  connection, so it is deployed only once per session
- bind-mounts `docker.data_dir` to `/var/lib/gpustack`, so its data persists
  across test runs; an existing container is reused (or restarted when
  stopped) instead of being recreated
- is left running after the session for reuse; remove it with
  `docker rm -f gpustack-e2e-shared-server` (and delete `docker.data_dir`
  for a fresh state) when needed
- keeps the model instances it runs when it is reused: a session start
  removes leftover e2e containers, but not those of the instances the
  running server reports (so a deployment left in place by `--skip-cleanup`,
  such as an engine soak, survives another session). Removing them would
  make the server restart every replica at once, which on a shared GPU
  fails their cold starts
- takes over the server ports exclusively: deploying or restarting it
  removes every other e2e container first, and conversely, tests that
  deploy their own host-network container (upgrade, installation
  deployment, stability) remove the shared server. Run those suites in
  their own session (e.g. `uv run pytest e2e/tests/upgrade -v`) so
  client-based tests don't lose the shared server mid-session

Note: with a persisted data directory the bootstrap password only applies on
the first deployment; a reused server keeps the password stored in its data.

### 2. Connect Mode

Always connect to an existing GPUStack deployment and run tests:

```bash
E2E_TEST_MODE=connect uv run pytest -c e2e/pytest.ini e2e/tests -v
```

### 3. Deploy Mode

Always deploy the session-shared GPUStack container via Docker, even when
`server.url` is reachable:

```bash
E2E_TEST_MODE=deploy uv run pytest -c e2e/pytest.ini e2e/tests -v
```

### 4. Remote Execution via SSH

Run tests on a machine without Docker/GPU (e.g. a laptop) while Docker commands
execute on a remote GPU server over SSH. Docker-based tests (upgrade,
installation, stability) pick this up automatically:

```yaml
# config.yaml
ssh:
  host: "root@192.168.1.100"  # [user@]host
  port: 22
```

```bash
uv run pytest -c e2e/pytest.ini e2e/tests/upgrade -v
```

Requirements for the remote host:

- SSH key-based authentication from this machine (password prompts are disabled)
- Docker and NVIDIA Container Toolkit installed
- Port 80 reachable from the machine running pytest (containers use host network)

Bind mount paths (`docker.cache_dir`, the upgrade data directory) resolve on the
remote host.

### 5. Airgap Offline-Deployment Suite

`tests/installation/test_airgap.py` reproduces the customer airgap topology on
a single NVIDIA GPU host: a Docker-in-Docker workspace on an internal-only
network pulls GPUStack and runner images through a private registry mirror
(`gpustack copy-images` populated), then serves the UI on a published port —
the offline equivalent of the "jumper + airgap GPU EC2" cloud flow. The suite
verifies network isolation, mirror image distribution (per-layer digest
verification included), local-path model deployment + chat, a registry-outage
negative control, and the offline version-switch (upgrade) path.

The sandbox compose project and scripts live in `fixtures/airgap/sandbox/`
and are uploaded to the host over SSH; the host itself is not modified beyond
two published ports (5000/8080) and the sandbox data directory, so it can
coexist with other stacks on shared QA machines.

```yaml
# config.yaml
airgap:
  enabled: true
  host: "user@192.168.1.101"   # GPU host, SSH key auth
  data_dir: "~/airgap-data"    # real disk (ext4/xfs), ~100GB free
  version:                     # version under test
    gpustack_tag: "v2.1.1rc1"
    cuda_version: "12.9"
    vllm_version: "0.17.1"
  upgrade_to:                   # optional: enables the version-switch test
    gpustack_tag: "dev"
    cuda_version: "13.0"
    vllm_version: "0.33.0"
```

```bash
uv run pytest -c e2e/pytest.ini e2e/tests/installation/test_airgap.py -v
```

A full clean round (reset + prep + deploy) re-pulls every image through the
mirror and takes 10–40 minutes depending on the host's internet bandwidth;
the registry and staged model cache persist between rounds, so re-runs with
an unchanged version are much faster. By default (`airgap.fresh_round:
false`) a healthy sandbox from a previous round that already runs the
configured version is reused as-is — single-case iteration skips the round
entirely; the round only re-runs when nothing is reusable (nothing running,
a different version, a missing registry tag or staged model). Release-
regression lanes that must exercise the offline fresh-install path set
`fresh_round: true` (or `E2E_AIRGAP_FRESH_ROUND=1`). The suite is skipped
when the `airgap` section is not configured.

### 6. Helm Install / Upgrade and GPU Service (k3s)

The Helm suites cover the cluster-level install and upgrade paths that the
render-time chart tests (`tests/charts/`) cannot: real `helm install` /
`helm upgrade` on a k3s cluster, secret stability across upgrades, embedded
database migration, and the GPU Service (gpu_instances) instance lifecycle.
A shared `helm_cluster` session fixture provisions the cluster — either a
disposable k3s installed with the official script (traefik disabled: its
LoadBalancer competes with the bundled Higress gateway for 80/443) or an
existing k3s on the host (`provision: existing` only manages the chart
releases) — and every helm/kubectl command runs on that host over SSH.

```yaml
# config.yaml
helm:
  enabled: true
  provision: "k3s"            # or "existing" to reuse a k3s already there
  host: "user@192.168.1.102"  # empty = local execution
  gpu_vendors: "nvidia"       # empty = CPU worker only; on a GPU-only host
                              # the vendor must be set or no worker schedules
gpu_service:
  enabled: true
  provision: "helm"           # install the stack + register the cluster, or
                              # "existing" to attach to a registered server
```

```bash
# Install suites (server-only and full stack with operator/CRDs/APIServices)
uv run pytest -c e2e/pytest.ini -m helm_install

# Upgrade suite: installs each upgrade.from_versions entry full stack, seeds
# an API key and (with a GPU vendor configured) a model, snapshots the
# preserved secrets, then runs helm upgrade. Chart versions derive from the
# version matrix (chart X.Y.Z for image vX.Y.Z).
uv run pytest -c e2e/pytest.ini -m helm_upgrade

# GPU Service lifecycle: create→Ready→access→delete and the stop/start
# cycle with phase gates and edit-while-stopped. Prefers a CPU-only
# instance type, so no real GPU is consumed unless the cluster offers none.
uv run pytest -c e2e/pytest.ini -m gpu_service
```

The host must be able to reach the OCI chart registry and pull images, and
its ports 80/443 must be free — stop any Docker GPUStack running on it
first. Both suites are skipped when the `helm` section is not enabled.

### 7. Engine Soak (Sustained Load)

`tests/stability/test_engine_soak.py` holds replicas of a configured model
under a mixed load for hours and judges every replica and the service the
whole time. It holds the GPUs for the entire run, so it is deselected unless
the `-m` expression names the marker:

```bash
# vLLM 0.33.0, 9 replicas at --gpu-memory-utilization 0.15 each, 10 hours
E2E_SSH_HOST=user@192.168.1.101 uv run pytest -c e2e/pytest.ini \
  e2e/tests/stability/test_engine_soak.py \
  -m soak --test-mode deploy --backend-version vLLM=0.33.0 \
  --soak-duration 10h --skip-cleanup
```

Deployment is configured independently under `soak.deployment`; the load,
observation and verdict code is shared by every model. With no deployment
section, the scenario keeps its legacy behavior and deploys
`models.default_model`. The two modes are:

- **managed** (default): deploy `repo_id` with the configured backend
  parameters, environment and GPU/worker selectors. `repo_id`, `source` and
  `deploy_timeout` default to the corresponding `models` settings. The
  framework appends `--gpu-memory-utilization` from `soak` to the custom
  `backend_parameters`, deletes a same-name leftover and scales replicas one
  at a time.
- **existing**: attach to the deployment named by `soak.deployment.name`.
  The scenario reads the model ID, request name and replica count from the
  running deployment. It does not stop other models, change or delete the
  target, or inject faults into it; the detector check is recorded as
  skipped. A missing model, a model with no running instances, or any
  non-running instance stops the run before the load starts.

One pytest invocation is the complete pipeline. In managed mode it runs the
scratch detector check, deploys the target, verifies direct and gateway
health, runs the load and writes the verdict. In existing mode it attaches,
checks health and continues with the same load and reports. Deployment or
pre-flight failure prevents the load from starting; there is no second
command and no model ID to copy between stages.

`config-soak-deepseek-v41-h100.yaml.example` is a single-replica TP8 8×H100
setup for a model that is deployed manually before the run: the soak attaches
to it by name (`soak.deployment.mode: existing`) and never modifies it. The
example keeps the deployment's backend parameters as a commented reference.
Copy it to a YAML file, set the server connection and the deployed model's
name, then run:

```bash
uv run pytest -c e2e/pytest.ini e2e/tests/stability/test_engine_soak.py \
  --e2e-config e2e/config-soak-deepseek-v41-h100.yaml \
  -m soak --backend-version vLLM=0.33.0 --skip-cleanup
```

For an already running model, the deployment section is only:

```yaml
soak:
  deployment:
    mode: existing
    name: my-running-model
```

#### Multiple manual models: soak.targets

`soak.targets` replaces the single deployment with any number of manually
deployed models, each with its own load configuration and its own verdict;
the scenario becomes one test item per target, and `--soak-target NAME`
(repeatable) runs a subset. Every target attaches read-only exactly like
the existing mode above. On attach the run records what it found —
deployment fingerprint, replica topology, route cap, and any non-target
models sharing the target's workers — in `resolved-<model>.json` next to
its report, and asserts at the end that the fingerprint did not change
under the load.

The load settings resolve layer by layer: the common `soak` section, then
the named recipe's `settings`, then the target's `overrides` (mappings
merge key by key, lists replace). Unknown keys are refused at every layer,
so a typo fails the run instead of silently dropping a setting.

```yaml
soak:
  deployment:
    mode: existing        # targets always attach read-only
  duration: 5h
  concurrency: 8          # per target, not shared
  recipes:
    - name: small
      settings:
        concurrency: 16
    - name: large
      settings:
        concurrency: 4
  targets:
    - name: qwen3-0.6b
      recipe: small
      overrides:
        concurrency: 24
    - name: qwen3-32b
      recipe: large
      route_name: team-a  # optional; defaults to the model name
```

The scenario-level `--soak-*` options (and the `E2E_SOAK_*` variables) are
only accepted when a single target is selected; with several targets they
would silently rewrite every model's load, so per-target values belong in
`overrides`.

A config without `soak.targets` keeps the single-model behavior above,
including the managed mode.

- **Replicas**: `--soak-replicas` (default `soak.replicas`, 9) and
  `--soak-gpu-util` (default `soak.gpu_memory_utilization`, 0.15) set the
  vLLM memory utilization each replica is started with; without vGPU this
  is what decides how many replicas fit on a GPU.
- **Load**: `--soak-concurrency` requests in flight (default 32): short
  chat, long prompts and long outputs, mostly streaming, 1% aborted by the
  client and 0.2% invalid on purpose. Every 5 minutes fixed-answer canary
  prompts are replayed through the gateway. `soak.load.profile` shapes the
  ceiling over time — `sustained` (the constant legacy curve), `step`,
  `burst`, `overload_recovery` (a baseline quarter, an overload half at
  `overload_multiplier`× the concurrency, a recovery quarter) and `custom`
  explicit steps; the driver writes the curve to `segments.jsonl` and the
  verdict slices the requests by it. `soak.anomalies` injects a small
  fraction of contract-breaking requests (empty input, overlong context,
  broken parameters, client-side timeouts) judged by their class contract,
  and `soak.diversity` mixes sampling parameters, multi-turn sessions and
  batched `n>1` requests in. A target whose route has a
  `max_running_requests` cap gets its 429s with the documented cap
  rejection body recorded as `capped_429` — the contract answer under
  load-shedding, not a failure.
- **Observation**: every 30 seconds each replica is sampled through the
  management API and probed directly on its own port, bypassing the
  gateway, which is what attributes a stall to one replica. Host memory and
  GPU memory are sampled every minute, and the engine metrics of every
  replica (KV cache usage, requests running and waiting, the preemption and
  request counters) are read from the workers' metrics exporters.
- **Detector check**: before a managed load starts, a scratch replica uses
  the same deployment configuration and is made to hang (its processes
  stopped) and then to crash (its containers killed); the run goes on only
  once the observer has reported both, the evidence of both is captured and
  the replica serves again. `soak.deployment.detector_recovery_timeout`
  controls recovery waits independently for large models (default 420s). A
  detector that stays quiet here would stay quiet all night. The check needs
  Docker on the host under test and runs on its own as
  `tests/stability/test_detector_check.py`.
- **Evidence**: a restart count change, a replica leaving `running`, two
  consecutive failed probes or a burst of 5xx triggers a capture before
  GPUStack retires the logs: the instance logs of the current and the
  previous restart, container logs, vLLM watchdog stack dumps, py-spy
  stacks when the engine is alive but silent, `dmesg` and `nvidia-smi -q`.
- **Verdict**: the first `soak.warmup` (30 minutes; a quarter of the run
  when that is shorter) is the baseline and the rest is judged. Hard
  criteria: no restart, every replica stays `running`, every direct probe
  succeeds, no unexpected request failure, canary answers stay correct.
  A run with an overload segment in `segments.jsonl` swaps the single
  zero-tolerance failure criterion for the segment contract: every other
  segment (and any request the records fail to place) at zero, the
  overload segment within `soak.overload_error_budget` (default 1%), and
  `recovery_clean` — failures back to zero, p99 back within 2× the
  pre-overload baseline and preemptions stopped — which reads INCONCLUSIVE
  rather than passing quietly when its samples are missing. Soft findings
  compare the run against itself: hourly p99 drift, container RSS growth,
  GPU memory growth, and the per-class conformance rate of the injected
  anomaly requests (target 99%, reported only once a class drew 20).
- **Coverage**: a clean run is PASS only when the load also reached the
  targets of `soak.coverage` (`--soak-coverage-kv-peak`, 85% KV cache usage
  on every replica; `--soak-coverage-preemptions`, 1 preempted request on
  every replica; `--soak-coverage-inflight-ratio`, 80% of the concurrency
  in flight at the replicas). Segment-aware targets — off unless set —
  name the overload and burst states: `overload_preemptions` (preemptions
  summed over the replicas during the overload segments),
  `overload_waiting_multiple` (the overload waiting peak over the baseline
  waiting peak), `burst_queued` (every burst builds a queue that drains in
  the quiet stretch after it) and `prefix_hit_rate` (the engines' prefix
  cache counters, where they expose them). The quiesced drain windows a
  measurement writes are left out of every peak and growth read. A target
  not reached, or not readable, makes the run INCONCLUSIVE and the verdict
  names it: nothing went wrong, but the state that goes wrong was never
  entered. The peaks are read from the model metrics API of the server
  (per-replica history at one point every 15 seconds, kept in
  `coverage_history.json`); the preemptions come from the exporters.
- **Benchmark points**: with `soak.benchmark.enabled` the run measures a
  fixed point of the concurrency axis in a clean window — B0 before any
  load starts (after a cache-warming round of the same shape), B1, B2, ...
  every `soak.benchmark.every`, and a final point after the load stops.
  Each point quiets every active request source (load drivers quiesced,
  canaries paused, the observer's chat probes paused while its passive
  sampling continues), confirms every replica reads nothing running or
  waiting twice five seconds apart, and only then runs one product-built
  Benchmark against the pinned replica (`bpoints.jsonl` holds the
  records). A benchmark that outlives its budget is stopped and waited
  to a terminal state before anything resumes — a stuck one keeps the run
  quiet and ends it rather than overlapping load and measurement. The
  verdict judges the series against B0: throughput below 90% or a p95
  TTFT/TPOT above 120% of the baseline is a soft warning, and with
  `hard_gate: true` a confirmed hard breach (throughput at 80%, p95 at
  130%, confirmed by two consecutive points or the executor's immediate
  retest) fails the run — unless the generator shares the target's worker
  or neighbors sit on the card, which downgrade every breach to a soft
  trend. `sweep` adds one full auto-tune measurement after B0 and/or the
  final point.
- **Exposure**: the verdict states the replica-hours and the requests
  behind it, and what a run without a restart rules out: the crash rate per
  replica-hour is below ln(20) / replica-hours at 95% confidence, so nine
  replicas for one night rule out far less than nine nights of them. Runs
  judged with the same settings are added up.
- **Report**: `test-reports/<timestamp>-engine-soak-vLLM-<version>/` holds
  `requests.jsonl`, `samples.jsonl`, `canary.jsonl`, `incidents.jsonl`,
  `segments.jsonl`, `coverage_history.json`, the `evidence/` captures,
  `summary.json` and `verdict.md`. Every hour the verdict on the run so
  far is rewritten to `verdict-partial.md`, so an interrupted run is still
  readable.

Pass `--skip-cleanup` to leave a managed deployment and the API key in
place. An existing deployment is never removed. The settings also live in
the `soak:` config section and in `E2E_SOAK_*` environment variables. The
analysis is unit-tested in `e2e/utils/tests` (`uv run pytest
e2e/utils/tests`).

## Trusted Runner Release Validation

A release run uses a complete target instead of treating `--backend-version` as
proof of the engine under test. The target separates the engine service version
from the accelerator stack, device variant and execution platform:

```yaml
release_validation: true
run_id: "vllm-0.32.0-cuda12.9-001"
test_mode: "deploy"
gpu:
  type: "nvidia"
target:
  engine: "vllm"                  # vllm, sglang or mindie
  engine_version: "0.32.0"       # runner service_version
  accelerator: "cuda"             # cuda, rocm or cann
  accelerator_version: "12.9"    # runner backend_version
  accelerator_variant: ""         # CANN: 910b, a3, 310p, etc.
  platform: "linux/amd64"         # linux/amd64 or linux/arm64
  gpu_model: ""                   # optional exact GPU model constraint
  compute_capability: ""          # optional NVIDIA compute capability
  selection_mode: "auto"          # auto or pinned-image
  runner_image: ""                # required for pinned-image
  expected_runtime_versions: {}   # explicit override when catalog data is absent
  host_driver_version: ""         # optional exact host constraint
  host_runtime_version: ""        # optional exact host constraint
```

Release mode requires `test_mode=deploy`, a unique `run_id`, and explicit engine,
engine version, accelerator, accelerator version and platform values. It creates
a unique server container, data directory, model namespace and artifact directory.
It forbids model reuse across runs. A model can be reused within the same run
only after every requested compatibility check passes. Existing local and
connect-mode runs retain their normal reuse behavior.

### Declarative support matrix

`e2e/release_matrix.yaml` maps every release test to a case and declares the
engine/accelerator coordinates it supports. Test paths, `-k` and `-m` select the
requested scope; they do not declare support. A supported case produces an
execution target. An explicitly unsupported case is deselected before runner or
hardware checks and is recorded in `selection.excluded`, not as a pytest skip.
For example, Ascend FP8 never produces an execution target. A coordinate with
no matching matrix rule is `INCONCLUSIVE`, not implicitly unsupported.

Rules can also declare hardware requirements. ROCm FP8 needs two matching GPUs
on one worker; PD deployment and scaling each need two matching GPUs — the
scaling case co-locates its 2P1D members on two cards through the low
`--gpu-memory-utilization` the test passes. Release preflight checks every
selected case before any model deployment. Any unsatisfied requirement makes
the whole run `NO_HARDWARE`. An unreadable or incomplete worker inventory is
`INCONCLUSIVE` instead. Ordinary non-release runs keep their existing marker
and skip behavior.

The FP8 cases match on the target's `compute_capability`: they are supported
only when the run declares a capable value (`--target-compute-capability`,
e.g. 9.0 on H100, 7.5 on T4). A declared-but-incapable card — or none declared
at all — excludes the case as `UNSUPPORTED` with the reason recorded, instead
of failing inside the engine; the local (non-release) runs skip the same way
through a runtime guard.

In `auto` mode, the target must resolve to exactly one entry in the packaged
runner catalog. The runner's `dependencies` provide the expected container
package versions. If those declarations are absent, set explicit package
expectations. For example, a CUDA vLLM target can use:

```yaml
target:
  expected_runtime_versions:
    vllm: "0.32.0+cu129"  # use the selected image's real package version
```

Apply the same rule to MindIE with the packages and versions present in its
image. A MindIE runner without dependency declarations or explicit expectations
cannot produce a trusted result.

An explicit `expected_runtime_versions` map replaces the catalog dependency set.
The release fails before inference if a model, instance, host device, image or
runtime package does not match the target. PD validates every prefill/decode
member. A router is recorded as a non-engine role.

### Automatic runner selection example

```bash
uv run pytest -c e2e/pytest.ini e2e/tests/model/test_model_deploy.py \
  --release-validation --test-mode deploy --run-id "vllm-0320-cuda129-001" \
  --gpustack-image gpustack/gpustack:dev --gpu-type nvidia \
  --target-engine vllm --target-engine-version 0.32.0 \
  --target-accelerator cuda --target-accelerator-version 12.9 \
  --target-platform linux/amd64 \
  -m "runner_release and vllm and smoke"
```

If port 80 is unavailable, add `--gpustack-port 8088`. The container startup,
health checks and inference API calls all use that port. Set
`E2E_DOCKER_HEALTH_TIMEOUT=900` when the initial migration and gateway startup
need more than the default 300 seconds.

The equivalent environment variables are `E2E_RELEASE_VALIDATION=true`,
`E2E_RUN_ID`, `E2E_TARGET_ENGINE`, `E2E_TARGET_ENGINE_VERSION`,
`E2E_TARGET_ACCELERATOR`, `E2E_TARGET_ACCELERATOR_VERSION`,
`E2E_TARGET_ACCELERATOR_VARIANT`, `E2E_TARGET_PLATFORM`,
`E2E_TARGET_GPU_MODEL`, `E2E_TARGET_COMPUTE_CAPABILITY`,
`E2E_TARGET_SELECTION_MODE`, `E2E_TARGET_RUNNER_IMAGE`,
`E2E_HOST_DRIVER_VERSION` and `E2E_HOST_RUNTIME_VERSION`.

Release runs also record their provenance: `--run-url` and `--triggered-by`
(or `E2E_RUN_URL` / `E2E_TRIGGERED_BY`) override the values assembled from
the GitHub run variables when the run happens inside Actions. Local runs
may leave them empty; CI acceptance requires them. A release run without
an explicit `--junitxml` gets one at
`<test.artifacts_dir>/<target_id>/<run_id>/junit.xml` automatically: the
JUnit plugin consumes the option during `pytest_configure`, so the
default is applied at that point, before collection.

### Pinned-image example

Use this mode to test a custom or forced image. It does not verify automatic
runner selection:

```bash
uv run pytest -c e2e/pytest.ini e2e/tests/model/test_model_deploy.py \
  --release-validation --test-mode deploy --run-id "vllm-custom-001" \
  --gpustack-image gpustack/gpustack:dev --gpu-type nvidia \
  --target-engine vllm --target-engine-version 0.32.0 \
  --target-accelerator cuda --target-accelerator-version 12.9 \
  --target-platform linux/amd64 \
  --target-selection-mode pinned-image \
  --target-runner-image gpustack/runner:cuda12.9-vllm0.32.0 \
  --expected-runtime-package vllm=0.32.0+cu129 \
  -m "runner_release and vllm and smoke"
```

The run writes a schema-3 `run-manifest.json` under
`<test.artifacts_dir>/<target_id>/<run_id>/`, next to the JUnit report. The
manifest's `provenance` block carries the run URL, trigger, the checkout's git
SHA, the deployed server image (reference, image ID and registry digest), the
selection expression and the final parametrized nodeid list; a PASS requires
the git SHA and the server image to be present, so a run cannot go trusted
without saying which build it exercised. The JUnit report is reconciled
against that selection and the recorded outcomes — a missing report, a lost or
extra testcase, or a disagreement about which tests failed makes the run
`INCONCLUSIVE` instead of `PASS` (a real test failure still wins as `FAIL`).
`summary.status` has one of these
values:

| Status | Meaning |
| --- | --- |
| `PASS` | Every selected case passed and at least one model passed all evidence checks |
| `UNSUPPORTED` | The requested scope contained only explicitly unsupported cases; no target or test ran |
| `NO_RUNNER` | No catalog runner matched the complete auto-selection coordinate |
| `NO_HARDWARE` | A complete inventory proved that selected hardware requirements were unmet |
| `INCONCLUSIVE` | Support, runner, inventory, test or model evidence was insufficient, including a selected-test skip |
| `FAIL` | A test, server setup or evidence assertion failed |

Only `PASS` sets `summary.trusted=true` and exits zero. Every other status exits
nonzero and includes machine-readable reasons. `selection.excluded` is separate
from `tests_skipped`, and early runner failures still write a manifest. The
manifest contains only whitelisted target, selection, runner, model, instance,
test-result and host fields; credentials and environment variables are not
recorded.

The final manifest is also attached to an Allure result named `Runner Release
Validation: <target_id>`. This summary result is written even when runner or
hardware preflight prevents ordinary tests from running. `PASS` maps to Allure
`passed`, `FAIL` to `failed`, and every other release status to `broken`; the
original status remains available in the `release_status` parameter and manifest
attachment. The summary result is not included in the manifest's `tests_run`
count. Allure output failures do not change the release decision or pytest exit
code, which remain backed by the manifest.

Set `test.artifacts_dir` to `/tmp/gpustack-e2e-artifacts` to keep CI manifests
out of the repository. Model evidence is attached to the corresponding Allure
test on both success and failure. When `test.save_logs_on_failure` is enabled,
model instance logs are attached directly to Allure instead of being written as
separate files under `artifacts_dir`.

### CI workflow

`.github/workflows/e2e-runner-release.yml` runs the same validation as three
jobs. It is active on merge through `workflow_dispatch` (manual dispatch
requires repository write access) and `repository_dispatch` (event type
`runner-release`, authenticated by a repository-scoped token). Its lack of a
`pull_request` trigger is not by itself fork protection: `pull_request`
workflows execute workflow files from the pull request, so a fork could edit
`pr.yml` `runs-on` to a GPU runner label. Self-hosted GPU runners must
instead be registered with two repository/runner prerequisites: (1) in a
runner group restricted to this workflow (selected workflows allowlist),
and (2) with Actions approval policy set to require approval for all
external contributors' workflow runs before fork jobs can execute. Jobs:
`plan` (diff the baseline catalog —
the lockfile's gpustack-runner — against a candidate package and plan one
validate job per added or changed coordinate), `validate` (the pytest release
run on the self-hosted GPU machine matched by `e2e/release_hardware.yaml`, with
`run_id` derived from the workflow run) and `aggregate` (green only when every
planned coordinate passed: all `SUPPORTED` legs succeeded and the plan produced
no `NO_HARDWARE` or `INCONCLUSIVE` gaps). A
candidate run passes `--runner-catalog-file`/`--runner-catalog-sha256`; pytest
then injects the catalog as the server's custom `built-in-backend` OTA source
(`PUT /v2/ota-sources/built-in-backend`) and stops as `INCONCLUSIVE` unless the
server's stored document hashes back to the same value, so the server and the
assertions provably used one catalog. The canonical form hashed everywhere is:
entries sorted by the natural key (`service`, `service_version`, `backend`,
`backend_version`, `backend_variant`, `platform`), JSON keys sorted, UTF-8 —
see `e2e/utils/catalog_plan.py`; the `repository_dispatch` payload (event type
`runner-release`) contract is
`runner_package_version`, `catalog_sha256` (both required), `gpustack_image`
and `ref` (optional). A manual dispatch without a candidate plans exactly the
requested target from the lockfile catalog.

## Editions

The framework tests both product editions. `edition` (config file), the
`E2E_EDITION` environment variable or the `--edition` pytest option selects
the edition; it defaults to `community`. The edition has two effects:

- **Test selection** — `enterprise` runs every test; `community` skips the
  enterprise-only suite (`tests/enterprise`, including its `license/`
  subsuite) at collection time
- **Deployment image** — in deploy/auto mode, when no image is configured
  explicitly (`docker.image`, `E2E_DOCKER_IMAGE` or `--gpustack-image`),
  the image is the edition's repository tagged with the configured version
  (`docker.version`, `E2E_DOCKER_VERSION` or `--gpustack-version`,
  default `dev`):
  - `community` — `gpustack/gpustack:<version>`
  - `enterprise` — `swr.cn-south-1.myhuaweicloud.com/gpustack/gpustack-ee:<version>`

```bash
# Deploy the enterprise image and run the full suite against it
E2E_TEST_MODE=deploy uv run pytest -c e2e/pytest.ini e2e/tests -v \
  --edition enterprise

# Deploy a specific enterprise build
E2E_TEST_MODE=deploy uv run pytest -c e2e/pytest.ini e2e/tests -v \
  --edition enterprise --gpustack-version v2.3.1rc1-ent1
```

In connect mode the edition only drives test selection, so set it to match
the server under test. As a safety net the enterprise-only suites also probe
the server's `/version` endpoint at runtime and skip themselves when they end
up running against a community server.

## Tag System

### GPU Type Tags
- `@pytest.mark.nvidia` - Requires NVIDIA GPU
- `@pytest.mark.amd` - Requires AMD GPU
- `@pytest.mark.ascend` - Requires Huawei Ascend NPU
- `@pytest.mark.wsl` - Windows WSL environment
- `@pytest.mark.cpu_only` - CPU only
- `@pytest.mark.skip_gpu_types("amd", ...)` - Inverse of the tags above: skipped at collection time when any listed GPU type is configured, so a model that does not run on a particular platform is excluded without touching the rest of the suite. In a mixed cluster (e.g. `nvidia,amd`) the test is skipped when any configured type is excluded, since the scheduler may place the model on the excluded GPU.

### Deployment Mode Tags
- `@pytest.mark.allinone` - All-in-one deployment
- `@pytest.mark.server_only` - Server-only deployment
- `@pytest.mark.distributed` - Distributed deployment

### Feature Tags
- `@pytest.mark.installation` - Installation tests
- `@pytest.mark.tls` - TLS installation tests
- `@pytest.mark.airgap` - Airgap offline-deployment sandbox tests
- `@pytest.mark.model` - Model deployment tests
- `@pytest.mark.worker` - Worker management tests
- `@pytest.mark.upgrade` - Upgrade tests
- `@pytest.mark.provider` - Provider tests
- `@pytest.mark.route` - Route tests
- `@pytest.mark.stability` - Stability tests
- `@pytest.mark.multimodal` - Multimodal tests (TTS/ASR/Image)
- `@pytest.mark.benchmark` - Benchmark tests
- `@pytest.mark.monitoring` - Monitoring tests

### Dense Core Matrix Tags
Dimensions of the Dense core matrix, the strict dual-backend (vLLM/SGLang)
gate suite. A case carries `dense` plus the dimension markers it covers;
backend selection stays with the `vllm`/`sglang` backend tags.
- `@pytest.mark.dense` - Dense core matrix cases (one arm per backend)
- `@pytest.mark.openai_api` - Strict OpenAI-compatible API contract assertions
- `@pytest.mark.inference_correctness` - Inference correctness verdicts (fixed answers, no non-empty-only checks)
- `@pytest.mark.concurrency` - Concurrent and sustained load gates

### Backend Tags
- `@pytest.mark.vllm` - vLLM backend
- `@pytest.mark.sglang` - SGLang backend
- `@pytest.mark.mindie` - MindIE backend (Ascend)
- `@pytest.mark.gguf` - GGUF/llama.cpp backend
- `@pytest.mark.custom_backend` - Custom inference backend

### Worker Type Tags
- `@pytest.mark.do_worker` - DigitalOcean Worker
- `@pytest.mark.k8s_worker` - Kubernetes Worker

### Priority Tags
- `@pytest.mark.smoke` - Smoke tests (core functionality)
- `@pytest.mark.regression` - Regression tests (full)
- `@pytest.mark.slow` - Slow running tests
- `@pytest.mark.soak` - Multi-hour sustained-load tests (deselected unless `-m` names the marker)
- `@pytest.mark.runner_release` - Tests eligible for runner release validation
- `@pytest.mark.runner` - Tests selected to run on GPU runner machines

## Quick Start

```bash
# Run all tests against the configured server (default localhost:80,
# password Admin@123)
uv run pytest -c e2e/pytest.ini e2e/tests -v

# Smoke tests only
uv run pytest -c e2e/pytest.ini e2e/tests -v -m smoke

# Model tests on NVIDIA GPU
uv run pytest -c e2e/pytest.ini e2e/tests -v -m "model and nvidia"

# Deploy the session-shared server via Docker, then test
E2E_TEST_MODE=deploy uv run pytest -c e2e/pytest.ini e2e/tests -v

# Deploy with a specific image
E2E_TEST_MODE=deploy E2E_DOCKER_IMAGE=gpustack/gpustack:v0.5 \
  uv run pytest -c e2e/pytest.ini e2e/tests -v

# Deploy the enterprise edition image
E2E_TEST_MODE=deploy E2E_EDITION=enterprise \
  uv run pytest -c e2e/pytest.ini e2e/tests -v

# Single test / substring selection
uv run pytest -c e2e/pytest.ini e2e/tests -v -k test_version
```

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `GPUSTACK_SERVER_URL` | GPUStack server URL | `http://localhost:80` |
| `GPUSTACK_ADMIN_PASSWORD` | Admin password | `Admin@123` |
| `GPUSTACK_API_KEY` | API key (optional) | - |
| `E2E_CONFIG_FILE` | Config file path | `e2e/config.yaml` |
| `E2E_TEST_MODE` | Test mode (auto, connect, deploy) | `auto` |
| `E2E_EDITION` | Product edition (community, enterprise) | `community` |
| `E2E_LICENSE_FILE` | Enterprise license file imported after deployment (enterprise 2.3.1+) | - |
| `E2E_DOCKER_IMAGE` | Docker image for the deployed server | `gpustack/gpustack:dev` |
| `E2E_DOCKER_VERSION` | Image tag combined with the edition's repository when no image is set | `dev` |
| `E2E_DOCKER_PORT` | Gateway port for the deployed server | `80` |
| `E2E_DOCKER_HEALTH_TIMEOUT` | Server health wait timeout in seconds | `300` |
| `E2E_SSH_HOST` | SSH target ([user@]host) for remote Docker execution | - |
| `E2E_SSH_PORT` | SSH port | `22` |
| `E2E_SKIP_CLEANUP` | Skip cleanup after tests | `false` |
| `E2E_GPU_TYPE` | GPU type (comma-separated for mixed-GPU clusters) | Auto-detect |
| `E2E_MODEL_SOURCE` | Model source for repository-based deployments (huggingface, model_scope) | `huggingface` |

Run pytest from the repository root, as the examples above do: the e2e
`pytest.ini` writes Allure results to `e2e/allure-results` relative to the
working directory.

## Advanced Usage

### Direct pytest Commands

```bash
# Run specific test file
uv run pytest -c e2e/pytest.ini e2e/tests/model/test_model_deploy.py -v

# Run with multiple markers
uv run pytest -c e2e/pytest.ini e2e/tests -v -m "nvidia and vllm and smoke"

# Exclude certain tests
uv run pytest -c e2e/pytest.ini e2e/tests -v -m "not upgrade"

# Generate HTML report
uv run pytest -c e2e/pytest.ini e2e/tests -v --html=e2e_report.html --self-contained-html

# Generate JUnit XML report (for CI)
uv run pytest -c e2e/pytest.ini e2e/tests -v --junitxml=e2e_results.xml

# Generate Allure report (requires allure CLI: brew install allure)
uv run pytest -c e2e/pytest.ini e2e/tests -v --alluredir=e2e/allure-results
allure serve e2e/allure-results
```

## Allure Report

The framework reports a three-level hierarchy to Allure, in addition to the
pytest markers used for test selection:

- **Epic** - `GPUStack Release Regression` (applied to every test)
- **Feature** - derived automatically from the `tests/<category>/` directory
  via `DIR_TO_ALLURE_FEATURE` in `conftest.py`
- **Story / Title** - declared per test with `@allure.story` / `@allure.title`
- **GPU type parameter** - the effective `--gpu-type` is stamped into every
  test id (e.g. `test_x[nvidia]`, `test_x[ascend]`), so the same case run on
  different GPU types shows up as distinct records instead of overwriting
  each other, and can be filtered by the `gpu_type` parameter in the report

New tests only need story/title; the feature label comes from the directory:

```python
import allure
import pytest

@allure.story("Version Upgrade")
@pytest.mark.upgrade
class TestVersionUpgrade:

    @allure.title("Deploy old version with embedded database (all-in-one)")
    @allure.severity(allure.severity_level.BLOCKER)
    def test_deploy_old_version(self, ...):
        with allure.step("Start all-in-one container"):
            ...
```

Use `with allure.step(...)` around each user-perceivable phase (deploy,
upgrade, verify inference) so a failure points at the exact phase, and
`allure.attach(...)` for diagnostic material (server version, container logs).

Release validation adds one `Runner Release Validation: <target_id>` summary
result with the final `run-manifest.json` attached. Its `run_id`, `target_id`,
`release_status` and `trusted` parameters provide the release outcome at a
glance. This additional Allure result does not change the release test counts in
the manifest. To generate a browsable report instead of starting a server:

```bash
allure generate e2e/allure-results --clean -o e2e/allure-report
```

## Test Case List

| ID | Description | Tags |
|----|-------------|------|
| 1 | Verify RC version UI/backend display | smoke, installation |
| 2 | All-in-one/server-only deployment, catalog model deployment | smoke, installation, allinone, vllm, sglang, mindie, nvidia |
| 3 | Add DO Worker, deploy/delete model | worker, do_worker, model |
| 4 | Add K8s Worker, deploy/delete model | worker, k8s_worker, model |
| 5 | Windows WSL installation | installation, wsl, nvidia |
| 6 | AMD GPU deployment (GPU detection) | installation, amd |
| 7 | Ascend NPU deployment (NPU detection) | installation, ascend |
| 8 | Version upgrade, verify API key and model compatibility | upgrade |
| 9 | vLLM multimodal model deployment (CUDA) | multimodal, vllm, nvidia |
| 10 | vLLM multimodal model deployment (Ascend) | multimodal, vllm, ascend |
| 11 | vLLM/SGLang multi-replica deployment | model, vllm, sglang, distributed |
| 12 | vLLM distributed deployment | distributed, vllm |
| 13 | SGLang distributed deployment | distributed, sglang |
| 14 | MindIE distributed deployment | distributed, mindie, ascend |
| 15 | Add community inference backend | model |
| 16 | Benchmark functionality | benchmark |
| 17 | Grafana dashboard verification | smoke, monitoring |
| 18 | Doubao provider | provider |
| 19 | Qwen provider | provider |
| 20 | OpenAI provider | provider |
| 21 | Route modification and model access | route |
| 22 | Fallback route verification | route |
| 23 | Delete and redeploy model | stability, model |
| 24 | Worker restart model verification | stability |
| 25 | Server restart model verification | stability |
| 26 | Airgap offline deployment: isolation proof, mirror image pull, local-path deploy + chat, registry outage negative control, version switch (offline upgrade) | airgap, installation, nvidia |
| 27 | Engine soak: multi-replica sustained load with per-replica probing, canary answers, evidence capture, coverage gate and exposure accounting | soak, stability, vllm, slow, nvidia |
| 28 | Detector check: an injected hang and crash are reported, captured and recovered from | stability, vllm, slow, nvidia |
| 29 | Dense core matrix: strict OpenAI API contract, inference correctness and concurrent load, one arm per backend | dense, openai_api, inference_correctness, concurrency, model, vllm, sglang |

## Writing New Tests

### Example: Add a new model deployment test

```python
import pytest
from e2e.utils.client import GPUStackClient
from e2e.utils.models import ModelHelper

@pytest.mark.nvidia
@pytest.mark.vllm
@pytest.mark.model
@pytest.mark.smoke
class TestModelDeployment:
    """Model deployment tests."""
    
    def test_deploy_qwen_from_catalog(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config,
        cleanup_models,
    ):
        """Deploy Qwen model from catalog."""
        model = model_helper.deploy_huggingface_model(
            repo_id="Qwen/Qwen2.5-0.5B-Instruct",
            name="e2e-test-qwen",
            backend="vLLM",
            wait=True,
            timeout=600,
        )
        
        cleanup_models.append(model["id"])
        
        # Verify model inference
        response = model_helper.verify_model_inference(
            model_name=model["name"],
            prompt="Hello",
        )
        assert response["choices"][0]["message"]["content"]
```

## Troubleshooting

### Common Issues

1. **Cannot connect to GPUStack Server**
   - Check if `GPUSTACK_SERVER_URL` is correct
   - Verify server is running and port is accessible

2. **Model deployment timeout**
   - Check GPU resource availability
   - Check network connectivity for model download
   - Increase `timeout` parameter

3. **Permission errors**
   - Verify `GPUSTACK_ADMIN_PASSWORD` or `GPUSTACK_API_KEY` is correct

4. **Docker errors in deploy mode**
   - Ensure Docker is running
   - Check if NVIDIA Container Toolkit is properly configured
   - Try with `use_sudo: true` in config if permission denied

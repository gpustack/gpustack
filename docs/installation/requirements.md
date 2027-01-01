# Installation Requirements

This page outlines the software and networking requirements for nodes running GPUStack.

## Operating System Requirements

GPUStack supports most modern Linux distributions on **AMD64** and **ARM64** architectures.

!!! note

    - Installing GPUStack directly via PyPI is not supported. For best compatibility, use the provided Docker images.
    - The Network Time Protocol (NTP) package must be installed to ensure consistent state synchronization between nodes.

## Database Requirements

The GPUStack server stores its state in a SQL database. The server container image bundles an embedded PostgreSQL database, which works out of the box without any configuration.

Alternatively, you can use an external database by setting the `--database-url` argument (or the `GPUSTACK_DATABASE_URL` environment variable). The following databases are compatible:

| Database   | Verified Versions     | Database URL Format                              |
| ---------- | --------------------- | ------------------------------------------------ |
| PostgreSQL | `13.0+`               | `postgresql://username:password@host:port/dbname` |
| MySQL      | `8.0.36+`             | `mysql://username:password@host:port/dbname`      |
| openGauss  | `v6.0.5`, `v7.0.0-RC3` | `postgresql://username:password@host:port/dbname` |
| OceanBase  | `CE-v4.3.5`           | `mysql://username:password@host:port/dbname`      |

!!! note

    - openGauss is PostgreSQL-compatible and OceanBase is MySQL-compatible, so they use the `postgresql://` and `mysql://` URL schemes respectively.
    - For openGauss, the default `sha256`-only password format (`password_encryption_type = 2`) is not supported. Before creating or updating the database role, configure `password_encryption_type = 1` (recommended) or `0` via `gs_guc reload` (for example, `gs_guc reload -D <data_dir> -c "password_encryption_type = 1"`, or `-N all -I all` for a cluster; in-session `SET` is not supported), then create the role or reset an existing role's password with `ALTER USER`.
    - For OceanBase on Kubernetes (Helm), initial migrations on an empty database can exceed the default 300-second server `startupProbe` window. Set `--set server.startupProbe.failureThreshold=90` (15 minutes) during the first install.

See [Using an External Database](installation.md#using-an-external-database) for configuration examples.

## Accelerator Runtime Requirements

GPUStack supports a variety of General-Purpose Accelerators as inference backends, including:

- [x] NVIDIA GPU
- [x] AMD GPU
- [x] Ascend NPU
- [x] Hygon DCU
- [x] T-Head PPU
- [x] MetaX GPU
- [x] MThreads GPU (Experimental)
- [x] Iluvatar GPU (Experimental)
- [x] Cambricon MLU (Experimental)
- [x] Intel GPU (Experimental)
- [x] Denglin GPU (Experimental)

Ensure all required drivers and toolkits are installed before running GPUStack.

### NVIDIA GPU

#### Requirements

- [NVIDIA GPU Driver](https://www.nvidia.com/en-us/drivers/) that supports NVIDIA CUDA 12.8 or higher.
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit)

!!! note "Kubernetes GPU Nodes"

    When the GPUs are provided by Kubernetes nodes, install the driver and toolkit on each node as above, or let the [NVIDIA GPU Operator](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/overview.html) manage them. If the NVIDIA GPU Operator is already installed, disable its device plugin, GPU Feature Discovery, Node Feature Discovery, MIG Manager, and CDI components, which conflict with GPUStack's device management. See [Vendor Prerequisites](https://docs.gpustack.ai/gpustack-operator/main/docs/getting-started/vendor-prerequisites/#nvidia) for details.

Run the following commands to verify:

```bash
sudo nvidia-smi

# If using Docker
sudo docker info 2>/dev/null | grep -q "nvidia" \
    && echo "NVIDIA Container Toolkit OK" \
    || (echo "NVIDIA Container Toolkit not configured"; exit 1)
```

#### Supported Inference Backends

- [x] [vLLM](https://github.com/vllm-project/vllm)
- [x] [SGLang](https://github.com/sgl-project/sglang)
- [x] [VoxBox](https://github.com/gpustack/vox-box)
- [x] Custom

### AMD GPU

#### Requirements

- [AMD GPU Driver](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/) that supports AMD ROCm 7.0 or higher.
- [AMD Container Runtime](https://instinct.docs.amd.com/projects/container-toolkit/en/latest/container-runtime/overview.html)

!!! note "Kubernetes GPU Nodes"

    When the GPUs are provided by Kubernetes nodes, install the driver on each node as above, or let the [AMD GPU Operator](https://instinct.docs.amd.com/projects/gpu-operator/en/latest/index.html) manage it. If the AMD GPU Operator is already installed, disable its device plugin, node labeller, bundled Node Feature Discovery, and Kernel Module Management components, which conflict with GPUStack's device management. See [Vendor Prerequisites](https://docs.gpustack.ai/gpustack-operator/main/docs/getting-started/vendor-prerequisites/#amd) for details.

Run the following commands to verify:

```bash
sudo amd-smi static

# If using Docker
sudo docker info 2>/dev/null | grep -q "amd" \
    && echo "AMD Container Toolkit OK" \
    || (echo "AMD Container Toolkit not configured"; exit 1)
```

#### Supported Inference Backends

- [x] [vLLM](https://github.com/vllm-project/vllm)
- [x] [SGLang](https://github.com/sgl-project/sglang) (requires gfx9 series GPUs)
- [x] Custom

### Ascend NPU

#### Requirements

- [Ascend NPU Driver](https://www.hiascend.com/hardware/firmware-drivers/community)
- [Ascend Docker Runtime](https://www.hiascend.com/document/detail/zh/mindcluster/730/clustersched/dlug/dlug_installation_017.html)

Run the following commands to verify:

```bash
sudo npu-smi info

# If using Docker
sudo docker info 2>/dev/null | grep -q "ascend" \
    && echo "Ascend Container Toolkit OK" \
    || (echo "Ascend Container Toolkit not configured"; exit 1)
```

!!! note "Start the worker with the Ascend runtime"

    When using Docker, start the worker with `--runtime ascend`, as in the command shown by `Add Worker`. The inference containers inherit the runtime of the worker, and it is the runtime that gives them host tools such as `npu-smi`.

#### Supported Devices

- [x] Ascend NPU 910C series
- [x] Ascend NPU 910B series (910B1 ~ 910B4)
- [x] Ascend NPU 310P3

#### Supported Inference Backends

- [x] [vLLM](https://github.com/vllm-project/vllm)
- [x] [SGLang](https://github.com/sgl-project/sglang)
- [x] [MindIE](https://www.hiascend.com/document/detail/zh/mindie/21RC2/index/index.html)
- [x] Custom

### Hygon DCU

#### Requirements

- [Hygon DCU Driver](https://developer.sourcefind.cn/tool/)
- [Hygon DTK Toolkit](https://developer.sourcefind.cn/tool/)

!!! note "Kubernetes GPU Nodes"

    When the DCUs are provided by Kubernetes nodes, install the driver and toolkit on each node as above, or let the [Hygon DCU Operator](https://developer.sourcefind.cn/document/7541efc4-54b1-11f1-8265-0242ac150003) manage them. If the Hygon DCU Operator is already installed, disable its device plugin and node labeller components, which conflict with GPUStack's device management. See [Vendor Prerequisites](https://docs.gpustack.ai/gpustack-operator/main/docs/getting-started/vendor-prerequisites/#hygon) for details.

Run the following commands to verify:

```bash
sudo hy-smi
```

#### Supported Devices

- [x] Hygon DCUs

#### Supported Inference Backends

- [x] [vLLM](https://github.com/vllm-project/vllm)
- [x] Custom

### T-Head PPU

#### Requirements { #requirements_8 }

- T-Head PPU Driver
- T-Head PPU SDK

Run the following commands to verify:

```bash
sudo ppu-smi
```

#### Supported Inference Backends { #supported-inference-backends_8 }

- [x] [vLLM](https://github.com/vllm-project/vllm)
- [x] [SGLang](https://github.com/sgl-project/sglang)
- [x] Custom

### MetaX GPU

#### Requirements { #requirements_4 }

- [MetaX GPU Driver](https://developer.metax-tech.com/softnova/download?package_kind=Driver)
- [MetaX MACA SDK](https://developer.metax-tech.com/softnova/download?package_kind=SDK)

!!! note "Kubernetes GPU Nodes"

    When the GPUs are provided by Kubernetes nodes, install the driver and SDK on each node as above, or let the [MetaX GPU Operator](https://developer.metax-tech.com/api/client/document/preview/1411/k8s/00_overview.html) manage them. The MetaX GPU Operator's device plugin cannot be disabled, so if the operator is already installed, uninstall it — keeping the driver and SDK on the node — before adding the nodes to GPUStack. See [Vendor Prerequisites](https://docs.gpustack.ai/gpustack-operator/main/docs/getting-started/vendor-prerequisites/#metax) for details.

Run the following commands to verify:

```bash
sudo mx-smi
```

#### Supported Inference Backends { #supported-inference-backends_4 }

- [x] [vLLM](https://github.com/vllm-project/vllm)
- [x] [SGLang](https://github.com/sgl-project/sglang)
- [x] Custom

### MThreads GPU

#### Requirements { #requirements_5 }

- [MThreads GPU Driver](https://docs.mthreads.com/)
- [MThreads Container Toolkit](https://developer.mthreads.com/sdk/download/CloudNative)

!!! note "Kubernetes GPU Nodes"

    When the GPUs are provided by Kubernetes nodes, install the driver and toolkit on each node as above, or let the [MT GPU Operator](https://docs.mthreads.com/cloud-native/cloud-native-doc-online/introduction/) manage them. The MT GPU Operator's device plugin cannot be disabled in its default `full` mode, so if the operator is already installed, switch to `core` mode without the device plugin or uninstall the operator — keeping the driver and toolkit on the node — before adding the nodes to GPUStack. See [Vendor Prerequisites](https://docs.gpustack.ai/gpustack-operator/main/docs/getting-started/vendor-prerequisites/#moore-threads) for details.

Run the following commands to verify:

```bash
sudo mthreads-gmi

# If using Docker
sudo docker info 2>/dev/null | grep -q "mthreads" \
    && echo "MThreads Container Toolkit OK" \
    || (echo "MThreads Container Toolkit not configured"; exit 1)
```

#### Supported Inference Backends { #supported-inference-backends_5 }

- [x] [vLLM](https://github.com/vllm-project/vllm)
- [x] [SGLang](https://github.com/sgl-project/sglang)
- [x] Custom

### Iluvatar GPU

#### Requirements { #requirements_6 }

- [Iluvatar GPU Driver](https://support.iluvatar.com/#/login)
- [Iluvatar Container Toolkit](https://github.com/Deep-Spark/ix-container-toolkit)

!!! note "Kubernetes GPU Nodes"

    When the GPUs are provided by Kubernetes nodes, install the driver and toolkit on each node as above, or let the [ix-GPU-Operator](https://developer.iluvatar.com/docs/generaldocs_ix_gpu_operator) manage them. If the ix-GPU-Operator is already installed, disable its device plugin and feature discovery components, which conflict with GPUStack's device management. See [Vendor Prerequisites](https://docs.gpustack.ai/gpustack-operator/main/docs/getting-started/vendor-prerequisites/#iluvatar) for details.

Run the following commands to verify:

```bash
sudo ixsmi

# If using Docker
sudo docker info 2>/dev/null | grep -q "iluvatar" \
    && echo "Iluvatar Container Toolkit OK" \
    || (echo "Iluvatar Container Toolkit not configured"; exit 1)
```

#### Supported Inference Backends { #supported-inference-backends_6 }

- [x] [vLLM](https://github.com/vllm-project/vllm)
- [x] Custom

### Cambricon MLU

#### Requirements { #requirements_7 }

- Cambricon MLU Driver
- Cambricon NeuWare Toolkit

Run the following commands to verify:

```bash
sudo cnmon
```

#### Supported Inference Backends { #supported-inference-backends_7 }

- [x] Custom

### Intel GPU

Verified on Intel Arc Pro B60 (Battlemage) with Docker and Kubernetes deployments.

#### Requirements

- An [Intel GPU kernel driver](https://dgpu-docs.intel.com/driver/installation.html) (`i915` or `xe`) that exposes `/dev/dri/card*` and `/dev/dri/renderD*`.
- **Docker**: Docker with [CDI](https://docs.docker.com/reference/cli/dockerd/#enable-cdi-devices) enabled (`"features": {"cdi": true}` in `/etc/docker/daemon.json` on Docker < 28). Intel does not provide a container runtime, so devices are injected through CDI (`intel.com/gpu`). Pass `-e GPUSTACK_RUNTIME_DOCKER_RESOURCE_INJECTION_POLICY=CDI` and bind-mount the CDI spec directory into the worker container (default `/var/run/cdi:/var/run/cdi`). The worker names a device like Intel's own `intel-cdi-specs-generator` does (`0000-2b-00-0-0xe211`) and writes the same file name (`intel.com-gpu.yaml`), so the two replace each other instead of conflicting.
- **Kubernetes**: No container `RuntimeClass` is required. Workers are scheduled onto Intel GPU nodes via a class-scoped NFD `NodeFeatureRule` (`feature.node.kubernetes.io/pci-03_8086.present=true`). Clusters that already publish Intel's own NFD labels (for example `intel.feature.node.kubernetes.io/gpu=true`) can pin the worker with `worker.intel.nodeSelector`.

!!! note "Kubernetes isolation"

    By default `worker.intel.injectionPolicy` is left empty so the runtime uses `Auto`: it injects cards through the operator's device plugin (`KDP`) when the cluster's operator manages Intel cards (v0.13.0+), and falls back to `Env` otherwise. Under `Env`, model Pods run privileged and select cards with `ZE_AFFINITY_MASK` and `ZE_ENABLE_PCI_ID_DEVICE_ORDER=1`; the Kubernetes scheduler does not know which card a Pod uses, so do not share those cards with workloads that request them through a device plugin or DRA. Set `worker.intel.injectionPolicy` explicitly to `Auto`, `KDP`, or `Env` to override.

The Level Zero loader and the Intel GPU user-mode driver are bundled in the GPUStack worker image, so no user-space driver is needed on the host for device detection. Inference backend images carry their own copy.

Run the following command to verify:

```bash
ls /dev/dri/card* /dev/dri/renderD*
```

!!! note "Running the worker without `--privileged`"

    Pass the devices through CDI, by the uuid of the card, and add the `PERFMON` capability so that the worker can read the memory usage and the utilization:

    ```bash
    docker run ... \
        --device intel.com/gpu=<uuid> \
        --cap-add PERFMON \
        ...
    ```

    Without `PERFMON` (or `CAP_SYS_ADMIN`) the Xe driver hides the used VRAM and the engine activity, so every card is reported as entirely free, its utilization is reported as unavailable, and the worker logs a warning. Utilization and power additionally depend on the platform exposing the engine and power counters, which some virtual machines do not. A worker lists only the cards it was given, so give it the cards it should manage.

!!! note "Mounting the host Level Zero libraries instead"

    If you replace the bundled libraries by mounting the host's, `libze_loader.so.1` must be found by the dynamic linker (`ldconfig` or `LD_LIBRARY_PATH`). Distribution packages that are too old (for example Ubuntu 24.04's `libze-intel-gpu1` 23.43) cannot initialize Battlemage GPUs; use packages from Intel's [compute-runtime](https://github.com/intel/compute-runtime/releases) releases.

#### Supported Inference Backends

- [x] [vLLM](https://github.com/vllm-project/vllm) (requires a custom image; no built-in runner image yet)
- [x] Custom

### Denglin GPU

#### Requirements

- Denglin host driver suite, including DL-SMI (`dlsmi`) and DLML (`libdlml.so`).
- Denglin container runtime (DLRT), registered as the OCI runtime `dlrt` in Docker or containerd.
- **Docker**: Start the worker with `--runtime dlrt`. The GPUStack worker image declares `DENGLIN_DEVICES=all`, allowing DLRT to inject DLML and all devices for detection. Model containers receive only their authorized devices.
- **Kubernetes**: Register the `dlrt` handler in containerd on every Denglin node. The GPUStack Operator publishes the `dlrt` RuntimeClass, and the worker DaemonSet uses it when `worker.gpuVendors` includes `denglin`. See [Denglin vendor prerequisites](https://docs.gpustack.ai/gpustack-operator/main/docs/getting-started/vendor-prerequisites/#denglin) for setup and conflict checks.

The host driver and DLRT are vendor prerequisites; GPUStack does not bundle them.

Run the following commands to verify the host driver and Docker runtime:

```bash
sudo dlsmi

sudo docker info 2>/dev/null | grep -q "dlrt" \
    && echo "Denglin Container Runtime OK" \
    || (echo "Denglin Container Runtime not configured"; exit 1)
```

For Kubernetes, verify that the RuntimeClass exists:

```bash
kubectl get runtimeclass dlrt
```

#### Supported Inference Backends

- [x] [vLLM](https://github.com/vllm-project/vllm) (requires a custom Denglin image; no built-in runner image yet)
- [x] Custom

## Networking Requirements

### Connectivity Requirements

The following network connectivity is required for GPUStack to function properly:

**Server-to-Worker:** The server must be able to reach workers to proxy inference requests.

**Worker-to-Server:** Workers must be able to reach the server to register and send updates.

**Worker-to-Worker:** Required for distributed inference across multiple workers.

### Port Requirements

GPUStack uses these ports for communication:

#### Server Ports

| Port      | Description                                                  |
| --------- | ------------------------------------------------------------ |
| TCP 80    | Default port for GPUStack UI and API endpoints               |
| TCP 443   | Default port for GPUStack UI and API endpoints (TLS enabled) |
| TCP 10161 | Default port for server metrics endpoint                     |
| TCP 30080 | Default port for GPUStack server internal API                |
| TCP 30082 | Internal Worker trace receiver. Keep this port private.      |
| TCP 5432  | Default port for embedded Postgres Database                  |

#### Worker Ports

| Port            | Description                                                    |
| --------------- | -------------------------------------------------------------- |
| TCP 10150       | Default port for GPUStack worker                               |
| TCP 10151       | Default port for worker metrics endpoint                       |
| TCP 40000-40063 | Port range for inference services                              |
| TCP 41000-41999 | Port range for Ray services(vLLM distributed deployment using) |

##### Distributed vLLM with Ray Ports

When using distributed vLLM, GPUStack will parse the above port range for Ray services,
and assign them in order as below:

1. GCS server port (the first port of the range)
2. Client Server port (reserved for compatibility, not used anymore, see https://github.com/gpustack/gpustack/issues/4171)
3. Dashboard port
4. Dashboard gRPC port (no longer used since Ray 2.45.0, kept for backward compatibility)
5. Dashboard agent gRPC port
6. Dashboard agent listen port
7. Metrics export port
8. Node Manager port
9. Object Manager port
10. Raylet runtime env agent port
11. Minimum port number for the worker
12. Maximum port number for the worker (the last port of the range)

For more details on Ray ports, see the [Ray documentation](https://docs.ray.io/en/latest/ray-core/configure.html#ports-configurations).

#### Embedded Gateway Ports

The embedded gateway for both server and worker uses the following ports for internal communications.

| Port      | Host      | Description                                          |
| --------- | --------- | ---------------------------------------------------- |
| TCP 18443 | 127.0.0.1 | Port for the file-based APIServer serving via HTTPS  |
| TCP 15000 | 127.0.0.1 | Management port for the Envoy gateway                |
| TCP 15021 | 0.0.0.0   | Health check port for the Envoy gateway              |
| TCP 15090 | 0.0.0.0   | Metrics port for the Envoy gateway                   |
| TCP 9876  | 127.0.0.1 | Introspection port for the Pilot-discovery           |
| TCP 15010 | 127.0.0.1 | Port for Pilot-discovery serving XDS via HTTP/gRPC   |
| TCP 15012 | 127.0.0.1 | Port for Pilot-discovery serving XDS via secure gRPC |
| TCP 15020 | 0.0.0.0   | Metrics port for Pilot-agent                         |
| TCP 8888  | 127.0.0.1 | Port for Controller serving XDS via HTTP             |
| TCP 15051 | 127.0.0.1 | Port for Controller serving XDS via gRPC             |

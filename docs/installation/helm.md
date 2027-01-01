# Installation via Helm

Since v2.2.0, GPUStack can be deployed on Kubernetes with an in-cluster [Higress](https://higress.io/) API gateway using the official Helm chart.

!!! note

    Deploying GPUStack on Kubernetes with Higress is currently considered **experimental**. Review the [limitations](#limitations) before proceeding.

## Prerequisites

| Component  | Version    |
| ---------- | ---------- |
| Helm       | >= v3.18.4 |
| Kubernetes | >= v1.30.0 |
| GPUStack   | >= v2.2.0  |

In addition:

- A default `StorageClass` must be configured in the cluster for the server's data volume (in k3s the default is `local-path`). Alternatively, set `server.dataVolume.hostPath` to use a host path volume instead of a PVC.
- For GPU workers, ensure the appropriate GPU drivers and container toolkits are installed on the nodes (see [Installation Requirements](./requirements.md)), and that [Node Feature Discovery (NFD)](https://kubernetes-sigs.github.io/node-feature-discovery/) is installed so GPU nodes are labeled.

## Limitations

- The GPUStack server is deployed as a `StatefulSet` and currently does **not** support more than one replica.
- By default, the bundled embedded `PostgreSQL` database is used. It is recommended to specify an external database via `server.externalDatabaseURL` for production.
- Higress plugins are served by a dedicated Deployment installed alongside GPUStack, running on the gpustack server image by default so its plugin modules stay version-locked to the server. The Higress gateway downloads plugins from this service on restart; if the service is unavailable, gateway startup is blocked until the plugins become accessible. Every gateway replica downloads each plugin module from this service at start, all at once, so the service's resources (`higressPlugins.resources`) must carry that burst: a download the service cannot finish within the gateway agent's timeout leaves that gateway pod unready until it is restarted.
- The bundled `higress-core` sub-chart deploys Higress as the cluster's ingress controller. If another ingress controller is already running, set `higress-core.enabled=false` and point `gateway.ingressClassname` at an existing Higress instance.

## Install k3s (optional)

The following steps use k3s as an example Kubernetes distribution. Other CNCF-conformant distributions (RKE2, kubeadm-based clusters, or managed cloud Kubernetes) work as well, as long as they meet the version requirements above.

Install k3s with Traefik disabled, since Higress is used as the ingress controller. For high-availability k3s clusters, refer to the [k3s documentation](https://docs.k3s.io/datastore/ha).

```bash
curl -sfL https://get.k3s.io | INSTALL_K3S_VERSION=v1.30.11+k3s1 INSTALL_K3S_EXEC="--disable=traefik" sh -
```

Verify the setup:

```bash
kubectl version
```

## Install GPUStack with Helm

The chart is published as an OCI artifact on Docker Hub at `oci://registry-1.docker.io/gpustack/gpustack-chart`. The chart version tracks the GPUStack release (e.g. chart `2.2.0` ships GPUStack `v2.2.0`).

Install the latest stable release. When `--version` is omitted, Helm resolves the newest stable chart version automatically and skips dev/pre-release builds:

```bash
helm install gpustack-server oci://registry-1.docker.io/gpustack/gpustack-chart \
  --namespace gpustack-system --create-namespace
```

!!! note

    The release is deliberately named `gpustack-server` instead of `gpustack`: registering the server's own cluster as a worker (via **Register Cluster**) installs a worker-only Helm release whose name is fixed to `gpustack` in the same `gpustack-system` namespace. A distinct name for the server release avoids this conflict, so registering the same-namespace cluster and upgrading its workers later carry no release-name risk. An existing installation released as `gpustack` keeps working; only run `helm upgrade gpustack-server …` if you install with the name shown above.

    This holds for the default `worker.enabled=false`. If you enable chart-managed workers on the server release (`worker.enabled=true`), the server release also renders objects with fixed names — the `worker-config` ConfigMap, the `worker` Service and the `registration-token` Secret — and registering the same namespace is then refused by the bootstrap pre-flight check (after the registration manifest has already replaced the `registration-token` Secret the server pod reads). With workers enabled on the server release, register the cluster into a different namespace instead.

To pin a specific version, append `--version <chart-version>` (the chart version matches the GPUStack release, e.g. `2.2.0`):

```bash
helm install gpustack-server oci://registry-1.docker.io/gpustack/gpustack-chart \
  --namespace gpustack-system --create-namespace \
  --version <chart-version>
```

By default, the `higress-core` sub-chart is enabled and deployed alongside GPUStack. If you already have Higress installed in your cluster, disable the bundled Higress and point GPUStack at your existing instance:

```bash
helm install gpustack-server oci://registry-1.docker.io/gpustack/gpustack-chart \
  --namespace gpustack-system --create-namespace \
  --set higress-core.enabled=false \
  --set gateway.ingressClassname=<your-higress-ingressclass>
```

To customize parameters, use `--set key=value` or `-f your-values.yaml` during installation. See [Chart Parameters](#chart-parameters) below.

### Installing from a Cloned Repository

Alternatively, clone the repository and install from the local chart directory (useful for air-gapped environments or when modifying the chart):

```bash
git clone https://github.com/gpustack/gpustack.git
cd gpustack/charts
helm dependency update ./gpustack-chart
helm install gpustack-server ./gpustack-chart \
  --namespace gpustack-system --create-namespace
```

### Installing Higress Separately

If you set `higress-core.enabled=false`, install a compatible Higress instance before deploying GPUStack:

```bash
# Add the Higress Helm repository
helm repo add higress.io https://higress.io/helm-charts

# Install higress-core (match the version pinned by the GPUStack chart)
helm install higress higress.io/higress-core \
  --namespace higress-system --create-namespace \
  --version 2.2.8
```

Verify the IngressClass is available, and that its name matches `gateway.ingressClassname`:

```bash
kubectl get ingressclass higress
# NAME      CONTROLLER                      PARAMETERS   AGE
# higress   higress.io/higress-controller   <none>       3m46s
```

For Higress customization, refer to the [Higress documentation](https://higress.cn/en/docs/latest/ops/deploy-by-helm).

## Accessing GPUStack

Wait for the server pod to become ready:

```bash
kubectl get pods -n gpustack-system -w
```

Retrieve the initial admin password. The server pod is named `<release-name>-server-0` — `gpustack-server-server-0` for the default `gpustack-server` release:

```bash
kubectl exec -it -n gpustack-system gpustack-server-server-0 -- \
  cat /var/lib/gpustack/initial_admin_password
```

If you did not set `server.ingress.hostname`, obtain the GPUStack UI address from the ingress, which carries the release name (`gpustack-server` for the default release):

```bash
kubectl get ingress -n gpustack-system gpustack-server \
  -o jsonpath="{.status.loadBalancer.ingress[0].ip}"
```

Open the address in a browser and log in with username `admin` and the password retrieved above.

## Common Configuration

### Enabling Worker DaemonSets

Worker DaemonSets are disabled by default (`worker.enabled=false`). When enabled, the chart renders a CPU worker DaemonSet (`<release>-worker`), and one DaemonSet per GPU vendor listed in `worker.gpuVendors` (named `<release>-worker-<vendor>`).

```bash
helm install gpustack-server oci://registry-1.docker.io/gpustack/gpustack-chart \
  --namespace gpustack-system --create-namespace \
  --set worker.enabled=true \
  --set 'worker.gpuVendors={nvidia}'
```

Supported `worker.gpuVendors` values: `nvidia`, `mthreads`, `amd`, `ascend`, `hygon`, `metax`, `iluvatar`, `cambricon`, `denglin`, `thead`, `intel`. Any other name (for example a typo) makes the render fail and lists the supported values.

!!! note

    Each GPU DaemonSet receives an automatic PCI-presence `nodeSelector` label (e.g. `feature.node.kubernetes.io/pci-10de.present: "true"` for NVIDIA), advertised by Node Feature Discovery. **NFD must be installed** in the cluster, otherwise no nodes carry the required labels and all worker pods stay `Pending`.

    The `intel` vendor is the exception: Intel's PCI vendor ID (`8086`) is shared with NICs and integrated GPUs, so the chart installs an NFD `NodeFeatureRule` that publishes `feature.node.kubernetes.io/pci-03_8086.present` for Intel display-class (`03xx`) devices, and selects on it together with `feature.gpustack.ai/acceleratable=true`. This requires the NFD `NodeFeatureRule` CRD. To use your own labels instead (this also skips the bundled rule), set `worker.intel.nodeSelector`, e.g. `--set-string 'worker.intel.nodeSelector.intel\.feature\.node\.kubernetes\.io/gpu=true'`. Nodes that only carry an integrated GPU are marked `acceleratable=false` by the operator and run the CPU worker instead; however, a workstation node with an Intel integrated GPU alongside another vendor's discrete GPU (for example NVIDIA) is `acceleratable=true` via the other vendor, so it matches both vendor DaemonSets when multiple vendors are enabled (e.g. `worker.gpuVendors={nvidia,intel}`) and races under the hostname anti-affinity — set `worker.intel.nodeSelector` to pin Intel workers to discrete Intel GPU nodes. Model Pods get their Intel cards through `worker.intel.injectionPolicy` (empty by default, letting the runtime use `Auto`: KDP when the operator manages Intel cards, falling back to `Env` otherwise); see the [Intel GPU requirements](requirements.md#intel-gpu).

Whenever at least one GPU vendor is listed (i.e. `worker.gpuVendors` is non-empty), every worker pod additionally gets a required `podAntiAffinity` (topologyKey=hostname) so two workers cannot share a node — this protects the `hostNetwork: true` ports from collision.

The CPU worker DaemonSet covers the nodes no GPU vendor claims, through the `nodeSelector` `feature.gpustack.ai/acceleratable: "false"`. Set `worker.cpuEnabled=false` to leave those nodes alone — typically when the control plane shares the cluster with the GPU nodes and must not gain workers:

```bash
helm install gpustack-server oci://registry-1.docker.io/gpustack/gpustack-chart \
  --namespace gpustack-system --create-namespace \
  --set worker.enabled=true \
  --set worker.cpuEnabled=false \
  --set 'worker.gpuVendors={nvidia}'
```

`worker.gpuVendors` must then name at least one supported vendor; otherwise the release would render no worker DaemonSet at all and the install is refused. The GPU DaemonSets keep their `-<vendor>` suffix either way, so turning the CPU one off never renames one of them to `<release>-worker`.

Alternatively, add GPU clusters and worker nodes through the UI on the **Clusters** and **Workers** pages after installation.

### Using an External Database

By default GPUStack uses the embedded PostgreSQL database. To use an external PostgreSQL or MySQL database, set `server.externalDatabaseURL`:

```bash
helm install gpustack-server oci://registry-1.docker.io/gpustack/gpustack-chart \
  --namespace gpustack-system --create-namespace \
  --set server.externalDatabaseURL="postgresql://user:password@host:port/dbname"
```

!!! note

    When installing against an empty OceanBase database for the first time, initial schema migrations can take longer than the default 300-second server startup probe (`server.startupProbe.failureThreshold=30`, `periodSeconds=10`). Raise `server.startupProbe.failureThreshold` (for example to `90`, giving 15 minutes) during the initial install:

    ```bash
    helm install gpustack-server oci://registry-1.docker.io/gpustack/gpustack-chart \
      --namespace gpustack-system --create-namespace \
      --set server.externalDatabaseURL="mysql://user:password@host:port/dbname" \
      --set server.startupProbe.failureThreshold=90
    ```

### Enabling HTTPS with a Custom Certificate

Provide the certificate and key contents (PEM) via `server.ingress.tls`. When both are set, the ingress schema becomes HTTPS:

```yaml
# values.yaml
server:
  ingress:
    hostname: gpustack.example.com
    tls:
      cert: |-
        -----BEGIN CERTIFICATE-----
        MIID...
        -----END CERTIFICATE-----
      key: |-
        -----BEGIN PRIVATE KEY-----
        MIIE...
        -----END PRIVATE KEY-----
```

```bash
helm install gpustack-server oci://registry-1.docker.io/gpustack/gpustack-chart \
  --namespace gpustack-system --create-namespace \
  -f values.yaml
```

### Sizing the Higress Gateway

The Higress gateway (Envoy) carries all client inference traffic. Its memory footprint grows with route/configuration churn and the number of concurrent connections, and LLM workloads hold connections open for long streaming responses — so memory keeps climbing under sustained load. The bundled `higress-core` sub-chart defaults to `2` CPU / `2Gi` for both requests and limits, which is not enough for sustained operation; the GPUStack chart therefore raises the gateway **limits** to `4` CPU / `4096Mi` (requests keep the sub-chart defaults of `2` CPU / `2048Mi`).

!!! warning

    An OOMKilled gateway is not just an inference interruption. Every in-flight request through the gateway is dropped, and — if workers reach the server through the gateway address — every worker connection drops with it, triggering a cluster-wide reconnect that can take model services offline. See [Connecting Workers Directly to the Server](#connecting-workers-directly-to-the-server) below.

Tuning rules:

- **Watch memory before it hits the limit.** The bundled Prometheus scrapes the gateway's Envoy stats, so alert on `envoy_server_memory_allocated` and `envoy_server_memory_heap_size` (see `gateway.namespace` when Higress runs in another namespace). `container_memory_working_set_bytes` is a kubelet/cAdvisor metric and is only available from a cluster-level Prometheus. If memory trends toward the limit during normal operation, raise `higress-core.gateway.resources.limits.memory` — do not wait for the first OOMKill.
- **Keep at least 2 replicas for availability.** The gateway Deployment defaults to `2` replicas (`higress-core.gateway.replicas`), so a rolling restart or a single pod failure does not take down all traffic. Replicas do not lower memory per pod for configuration and connection load — every replica holds the full route set — but they do split request traffic, so fewer large requests are in flight on each pod. Note that `higress-core.gateway.service.externalTrafficPolicy` is `Local`: with a LoadBalancer/NodePort service, the external LB must health-check `healthCheckNodePort`, or nodes without a gateway pod drop traffic.
- **Let long-lived streams drain before shutdown.** The bundled gateway defaults to `higress-core.gateway.env.EXIT_ON_ZERO_ACTIVE_CONNECTIONS=true`, `MINIMUM_DRAIN_DURATION=15s`, a 15-second `preStop` sleep, and `terminationGracePeriodSeconds=600`. The `preStop` delay lets Service/EndpointSlice updates propagate before SIGTERM; the proxy agent then waits for active connections to drain within the grace period. The grace period includes both the `preStop` delay and the proxy's drain time, so raise it when serving longer SSE streams or lower it for faster rollouts. For fixed-duration shutdown instead of connection-based draining, set `EXIT_ON_ZERO_ACTIVE_CONNECTIONS=false` and tune `terminationGracePeriodSeconds` to cover the longest request. Apply equivalent values to an external Higress installation when `higress-core.enabled=false`.
- **The memory limit is the lever against OOM.** The sub-chart ships a CPU-utilization HPA. It smooths request load; it does **not** protect against OOM, because gateway memory grows with connection count and request size rather than CPU. Always size memory limits with headroom even when autoscaling is on.
- **The HPA overrides `replicas`.** With `higress-core.gateway.autoscaling.enabled=true` the Deployment no longer takes `replicas`, and the sub-chart's `autoscaling.minReplicas` defaults to `1`, so enabling the HPA alone lets the gateway scale down to one pod. Set `autoscaling.minReplicas` to at least `2` whenever the HPA is on.

```yaml
# values.yaml
higress-core:
  gateway:
    replicas: 2
    resources:
      requests:
        cpu: 2000m
        memory: 4096Mi
      limits:
        cpu: 4000m
        memory: 8192Mi   # raise further if memory keeps climbing
    autoscaling:
      enabled: true
      minReplicas: 2    # the HPA ignores `replicas`; keep this >= 2
      maxReplicas: 5
      targetCPUUtilizationPercentage: 80
```

#### Sizing for Image Requests

Route and connection load is the steady part of the footprint; what makes it spike is request size. The gateway plugins that inspect or rewrite the request each buffer the whole request body, so memory scales with the request bytes in flight — concurrency multiplied by body size. Requests carrying base64-encoded images are the common way to get there: each image costs 1.33× its file size inside the JSON.

The figures below come from one gateway pod (2 CPU / 4Gi) with the default GPUStack plugin chain, a mock upstream and 60 seconds of streaming load per case, each case started from a fresh pod. They are an order-of-magnitude reference, not a sizing formula:

| Images | Request body | Concurrency | In flight | Memory above idle |
|---|---|---|---|---|
| 1 | 1.3 MB | 64 | 85 MB | about 0.1 GiB |
| 8 | 10.7 MB | 4 | 43 MB | about 0.2 GiB |
| 32 | 42.7 MB | 4 | 171 MB | about 1.8 GiB |
| 32 | 42.7 MB | 16 | 683 MB | **OOMKilled** |

Cost per request grows faster than the body itself, and the memory is not returned promptly once the load ends, so budget on bytes in flight rather than on request count. For a 4Gi pod keep request bodies in flight below roughly 200 MB, or raise `higress-core.gateway.resources.limits.memory` (8Gi is a reasonable starting point for multi-image traffic); additional replicas help here as well, since they split the requests.

For further Higress customization, refer to the [Higress Helm documentation](https://higress.cn/en/docs/latest/ops/deploy-by-helm).

### Connecting Workers Directly to the Server

Workers talk to the server for registration, heartbeats, and model/instance watches (and, in `tunnel` proxy mode, a persistent WebSocket). This control traffic is separate from client inference traffic and **should not pass through the Higress gateway** — otherwise a gateway restart or OOMKill also severs every worker connection at once.

The chart wires this correctly for chart-managed workers: with `worker.enabled=true` and no `worker.serverURL`, workers register against the server's in-cluster Service (`http://<release>-server.<namespace>.svc:<server.apiPort>`), bypassing the gateway entirely. When you set the address yourself, prefer the ClusterIP Service (`<release>-server-cluster-ip`) over that headless one: the headless name resolves to pod IPs that can go stale when the server fails over.

The path to check is a cluster registered through **Register Cluster** (or any worker started with `--server-url`). The registration manifest takes its `worker.serverURL` from the server, which resolves the cluster's own **Server URL** first, then `server_external_url`, then the request host — so unless the cluster has an override, it is the server's *external* URL. On a Helm deployment that is usually the ingress address, i.e. the Higress gateway. In that layout, a gateway OOM has a blast radius beyond dropped requests:

- All workers lose their server connections at once. In `tunnel` mode every in-flight inference stream relayed over the tunnels is cut, and the tunnel client reconnects with exponential backoff (1s up to 60s, with jitter). In `direct`/`worker` modes there is no tunnel, but the model and instance watches are long-lived HTTP streams that are cut as well and re-established with a mass reconnect and re-list; heartbeats are periodic calls that simply fail and retry on their next interval.
- If the outage outlasts the heartbeat grace period (`GPUSTACK_WORKER_HEARTBEAT_GRACE_PERIOD`, default 150s), workers are marked offline and their model routes are withdrawn — model services become unavailable even though the inference processes are still running.

To decouple the control path from the gateway, point workers at an address that reaches the server directly:

- **Register Cluster clusters:** set the cluster's **Server URL** to a direct address — the in-cluster Service when the workers run in the server's cluster, otherwise a dedicated NodePort/LoadBalancer on the server Service — then fetch and re-apply the registration manifest. Do this on the cluster, not with `helm upgrade --set worker.serverURL=…`: the bootstrap Job re-installs the worker release from the server-rendered values the next time the manifest is applied, and the gateway URL comes back. Do not add a second worker-only release next to the manifest-managed one either; that gives duplicate worker DaemonSets (whose pods stay Pending under the `hostNetwork` port anti-affinity) and a second operator.
- **Workers outside Kubernetes:** start them with `--server-url` pointing at the direct address.
- **Workers installed by Helm without a registration manifest:** a worker-only release in the server's cluster. It lives in the same namespace as the server release, so it must not render the Secrets that release already owns: set `imagePullSecret.create: false` and point `registrationTokenSecretName` at the server's `registration-token` Secret (`worker.enabled` defaults to `false` while `server` and `higress-core` default to enabled, so all three must be stated as well):

```yaml
# values.yaml for a worker-only release in the server's cluster
server:
  enabled: false
higress-core:
  enabled: false
imagePullSecret:
  create: false
registrationTokenSecretName: registration-token
worker:
  enabled: true
  serverURL: http://gpustack-server-server-cluster-ip.gpustack-system.svc:30080
```

The gateway then carries only client inference traffic, and a gateway restart no longer touches worker registration, heartbeats or watches. See [Worker Connection Modes](../user-guide/cluster-management.md#worker-connection-modes) for the proxy modes themselves.

### Isolating Watch Requests in Higress

Long-lived Watch streams to the server's `/v2` API used to ride the gateway's `/` route, where every request creates a context in each inference Wasm filter. A context pins the Wasm VM generation it was created in, so Higress could not release old VMs while a stream was open. The server now isolates the whole `/v2` prefix from those filters by default: it creates a `<release>-api` Ingress (`/v2`, `pathType: Prefix`) next to its main Ingress and an EnvoyFilter that disables the inference Wasm filters on that route. Authentication and request header cleanup stay enabled; existing streams keep their original route until they reconnect.

The server's `gateway_watch_isolation` setting (`--gateway-watch-isolation`, `GPUSTACK_GATEWAY_WATCH_ISOLATION`) controls it:

- `auto` (default): enabled when the gateway is Higress 2.2.8 or newer. The version is read from the `app.kubernetes.io/version` label on the `higress-config` ConfigMap, then the `higress-gateway` Deployment, in the gateway namespace; the embedded gateway uses its bundled version. If the version cannot be determined, the isolation is off and the server logs why.
- `on`: enabled regardless of the gateway version. Use it only on a gateway known to honor a per-route `FilterConfig.disabled`; an older Envoy rejects the whole route configuration.
- `off`: the resources are not created, and any created earlier are deleted.

For a server older than this one, `gateway.watchIsolation.enabled=true` on the server release remains the manual switch. It requires `higress-core.global.enableIstioAPI=true` and creates a `<release>-watch` Ingress that matches only new `GET` requests with `watch=true` on the exact paths `/v2/models`, `/v2/model-instances`, `/v2/model-files`, `/v2/inference-backends`, `/v2/benchmarks`, and `/v2/cache-service-instances`, plus a `<release>-watch-disable-ai-wasm` EnvoyFilter that skips ten inference Wasm filters. Before enabling it, check Helm ownership if you manually created those resources.

### Pulling Images From a Private Registry

To pull the GPUStack server/worker, higress-plugins, and bundled higress-core gateway/controller/pilot images from a mirrored private registry, override `global.hub`:

```bash
helm install gpustack-server oci://registry-1.docker.io/gpustack/gpustack-chart \
  --namespace gpustack-system --create-namespace \
  --set global.hub=myregistry.example.com
```

`global.hub` is also passed to the server as `GPUSTACK_SYSTEM_DEFAULT_CONTAINER_REGISTRY`, ensuring inference engine images (e.g. vLLM, llama.cpp) are pulled from the same registry.

If you enable Promtail or the Higress built-in Plugin Server, configure their
[private image repositories separately](./air-gapped.md#optional-higress-images-for-helm).

To supply pull credentials for the GPUStack workloads, the chart can create a `docker-registry` Secret named `gpustack-image-pull-secret`:

```bash
helm install gpustack-server oci://registry-1.docker.io/gpustack/gpustack-chart \
  --namespace gpustack-system --create-namespace \
  --set imagePullSecret.credentials.registry=registry.example.com \
  --set imagePullSecret.credentials.username=myuser \
  --set imagePullSecret.credentials.password=mypassword
```

To reference your own pre-existing Secrets instead, replace `global.imagePullSecrets`:

```yaml
global:
  imagePullSecrets:
    - name: my-existing-secret
```

## Chart Parameters

The most commonly used parameters are listed below. For the complete and authoritative list, see the chart's [`values.yaml`](https://github.com/gpustack/gpustack/blob/main/charts/gpustack-chart/values.yaml) and [README](https://github.com/gpustack/gpustack/blob/main/charts/gpustack-chart/README.md).

| Parameter                              | Default                  | Description                                                                |
| -------------------------------------- | ------------------------ | -------------------------------------------------------------------------- |
| `debug`                                | `false`                  | Enable debug mode.                                                         |
| `registrationToken`                    | `null`                   | Worker registration token; a random one is generated and reused if `null`. |
| `clusterDomain`                        | `cluster.local`          | Kubernetes cluster service domain suffix.                                  |
| `global.hub`                           | `docker.io`              | Container registry host; override for a private registry.                  |
| `global.imagePullSecrets`              | `[gpustack-image-pull-secret]` | Image pull Secrets attached to all pods and propagated to sub-charts. |
| `global.nodeSelector`                  | `{}`                     | Default nodeSelector for every component; replaced by component-level value. |
| `image.repository`                     | `gpustack/gpustack`      | Image repo with namespace; final ref is `{global.hub}/{repository}:{tag}`. |
| `image.tag`                            | `null`                   | Image tag; defaults to the chart's `appVersion`.                           |
| `image.pullPolicy`                     | `IfNotPresent`           | Image pull policy.                                                         |
| `imagePullSecret.credentials.registry` | `docker.io`              | Registry host used when the chart creates the pull Secret.                 |
| `imagePullSecret.credentials.username` | `null`                   | Registry username; creates the Secret when set with password.             |
| `imagePullSecret.credentials.password` | `null`                   | Registry password; creates the Secret when set with username.             |
| `server.ingress.hostname`              | `null`                   | Ingress hostname for the server.                                          |
| `server.ingress.tls.cert`              | `null`                   | Ingress TLS certificate (PEM); enables HTTPS when set with key.           |
| `server.ingress.tls.key`               | `null`                   | Ingress TLS private key (PEM).                                            |
| `server.externalDatabaseURL`           | `null`                   | External database connection string (PostgreSQL or MySQL).                 |
| `server.dataVolume.hostPath`           | `null`                   | Host path for the server data volume; uses hostPath instead of a PVC.      |
| `server.dataVolume.size`               | `100Gi`                  | Server data volume size (PVC).                                            |
| `server.apiPort`                       | `30080`                  | API service port.                                                         |
| `server.metricsPort`                   | `10161`                  | Server metrics port.                                                      |
| `server.environmentConfig`             | `{}`                     | Extra environment variables for the GPUStack server.                      |
| `server.nodeSelector`                  | `{}`                     | Server pod nodeSelector; replaces `global.nodeSelector` when non-empty.    |
| `gateway.ingressClassname`             | `higress`                | Higress IngressClass name; enables in-cluster gateway mode when found.     |
| `gateway.watchIsolation.enabled`       | `false`                  | Manual Watch isolation for servers that do not isolate the `/v2` route themselves; see [Isolating Watch Requests in Higress](#isolating-watch-requests-in-higress). |
| `higress-core.enabled`                 | `true`                   | Deploy the bundled Higress gateway; disable if already installed.          |
| `higress-core.gateway.replicas`        | `2`                      | Higress gateway replica count; keep >= 2 for availability.                 |
| `higress-core.gateway.resources`       | limits `4` CPU / `4096Mi` | Gateway resources; limits raised over the sub-chart defaults. See [Sizing the Higress Gateway](#sizing-the-higress-gateway). |
| `higress-core.gateway.autoscaling.enabled` | `false`              | CPU-based HPA for the gateway; does not prevent OOM — size memory limits regardless. |
| `higress-core.gateway.autoscaling.minReplicas` | `1`                      | Minimum replicas while the HPA is on. The HPA overrides `replicas`; keep this >= 2. |
| `higress-core.gateway.env`             | `EXIT_ON_ZERO_ACTIVE_CONNECTIONS=true`, `MINIMUM_DRAIN_DURATION=15s` | Gateway proxy drain settings. See [Graceful shutdown](#sizing-the-higress-gateway). |
| `higress-core.gateway.lifecycle`       | `preStop` sleep 15s      | Optional gateway lifecycle hooks; the default delays SIGTERM for endpoint propagation. |
| `higress-core.gateway.terminationGracePeriodSeconds` | `600`        | Gateway pod grace period, including `preStop` and active-connection drain. |
| `worker.serverURL`                     | `""`                     | Server address workers register with; empty uses the in-cluster server Service. Avoid routing it through the gateway. |
| `worker.enabled`                       | `false`                  | Render worker DaemonSets.                                                 |
| `worker.gpuVendors`                    | `[nvidia]`               | GPU vendors; one DaemonSet per vendor plus the CPU DaemonSet.              |
| `worker.cpuEnabled`                    | `true`                   | Render the CPU worker DaemonSet; `false` requires a GPU vendor.            |
| `worker.nodeSelector`                  | `{}`                     | Base worker nodeSelector; replaces `global.nodeSelector` when non-empty.   |
| `worker.port`                          | `10150`                  | Worker service port.                                                      |
| `worker.metricsPort`                   | `10151`                  | Worker metrics port.                                                      |
| `worker.dataDir`                       | `/var/lib/gpustack`      | Host path mounted at `/var/lib/gpustack` inside each worker pod.           |
| `worker.environmentConfig`             | `{}`                     | Extra environment variables for the GPUStack worker.                      |

## Uninstallation

The release deploys more than the server: the `gpustack-operator` sub-chart brings the Kueue and Node Feature Discovery controllers, and the operator creates custom resources that carry finalizers. `helm uninstall` removes the controllers with everything else, so the custom resources have to be gone **first** — deleted while the controllers are still running — or the objects stay in `Terminating` forever and the `gpustack-system` namespace never leaves it. In order:

1. Drain the workloads while **every** controller is still running. The operator cleans up the finalizers on its `Instance` objects, and Kueue refuses to release a `ClusterQueue` while admitted `Workload`s still occupy it — so these have to go before anything is switched off. `Instance`s are namespaced and live in the tenants' namespaces, so enumerate all of them with `-A`. Delete the models from the server (or their instances directly); each instance's pod terminates with it, and the Workload goes with the Instance. Do not delete the namespace's pods wholesale — that takes the operator, Kueue and NFD controllers down with it, and they are what finish the cleanup:

    ```bash
    kubectl delete instances.worker.gpustack.ai --all -A
    kubectl get instances.worker.gpustack.ai -A; kubectl get workloads.kueue.x-k8s.io -A   # both empty before moving on
    ```

    If Kueue is shared with other applications, do not use `--all` here or in step 3 — delete only GPUStack's objects. Everything the operator creates in Kueue is named with a `gpustack` prefix (`clusterqueue/gpustack--…`, `admissioncheck/gpustack-node-devices`). The cluster-scoped kinds select by name alone; the namespaced ones need the namespace carried along, because `-o name` omits it:

    ```bash
    kubectl get clusterqueues.kueue.x-k8s.io -o name | grep '/gpustack' \
      | xargs -I {} kubectl delete {}                # clusterqueues, resourceflavors, admissionchecks
    kubectl get localqueues.kueue.x-k8s.io -A -o jsonpath='{range .items[*]}{.metadata.namespace} {.metadata.name}{"\n"}{end}' \
      | awk '$2 ~ /^gpustack/' | while read ns name; do \
        kubectl -n "$ns" delete localqueues.kueue.x-k8s.io "$name"; done
    ```

2. Stop the operator's own controllers, but leave the release installed so the Kueue controllers keep running — they are what finalize the deletions in the next step. As long as `gpustack-operator-worker` and the `gpustack-operator-device-manager-*` DaemonSets run, they recreate the `LocalQueue`s, `ClusterQueue`s and the `gpustack-node-devices` AdmissionCheck as soon as you delete them, so the counts never reach zero:

    ```bash
    kubectl -n gpustack-system scale deploy -l app.kubernetes.io/part-of=gpustack-operator,app.kubernetes.io/component=operator --replicas=0
    kubectl -n gpustack-system get ds -l app.kubernetes.io/part-of=gpustack-operator,app.kubernetes.io/component=device-manager -o name | xargs -I {} \
      kubectl -n gpustack-system patch {} -p '{"spec":{"template":{"spec":{"nodeSelector":{"gpustack.ai/uninstall-pause":"true"}}}}}'
    ```

3. Delete the Kueue resources in dependency order — `LocalQueue`s, then `ClusterQueue`s, then `AdmissionCheck`s, then `ResourceFlavor`s. Kueue holds the `kueue.x-k8s.io/resource-in-use` finalizer on an object whose users are still present: the `gpustack-node-devices` AdmissionCheck stays in deletion until every ClusterQueue is gone, and each ClusterQueue until its LocalQueues and admitted Workloads are. Wait for each kind to be empty before moving to the next. On a shared cluster, apply the `gpustack`-prefix scoping from step 1 to every command instead of `--all`:

    ```bash
    kubectl delete localqueues.kueue.x-k8s.io --all -A
    kubectl delete clusterqueues.kueue.x-k8s.io --all
    kubectl delete admissionchecks.kueue.x-k8s.io --all
    kubectl delete resourceflavors.kueue.x-k8s.io --all
    ```

4. Uninstall **every** GPUStack release in the namespace. With the layout this page recommends — the server installed as `gpustack-server` with the default `worker.enabled=false`, and the same cluster registered through **Register Cluster**, which installs a worker-only release named `gpustack` into `gpustack-system` — the operator, Kueue and Node Feature Discovery all belong to the worker release, not the server release, so uninstalling the server release alone leaves the worker release and its controllers running. Check `helm list -n gpustack-system` and uninstall each GPUStack release it shows. If you registered the cluster into a different namespace (for example with `worker.enabled=true` on the server release, see the note above), repeat this uninstall in that namespace as well — its worker-only release carries its own operator, Kueue and Node Feature Discovery. Do not pass `--wait`: the Node Feature Discovery post-delete prune hook blocks the deletion wait for longer than its `--timeout`, and killing Helm to escape it leaves the prune RBAC behind ownerless (step 5 removes those by hand — and run step 5 even without `--wait`):

    ```bash
    helm list -n gpustack-system -q | grep -E '^gpustack(-server)?$' \
      | xargs -r -n 1 helm uninstall -n gpustack-system
    ```

5. Remove what `helm uninstall` does not. Helm never deletes CRDs, and the operator registers admission webhooks and APIServices that no release owns — both fail closed against the now-gone operator Service, and the webhooks reject the finalizer strip below until they are deleted:

    ```bash
    kubectl delete mutatingwebhookconfiguration gpustack-worker-mutation --ignore-not-found
    kubectl delete validatingwebhookconfiguration gpustack-worker-validation --ignore-not-found
    kubectl delete apiservice v1.gpustack.ai v1.worker.gpustack.ai --ignore-not-found
    kubectl get instances.worker.gpustack.ai -A -o jsonpath='{range .items[*]}{.metadata.namespace} {.metadata.name}{"\n"}{end}' \
      | while read ns name; do [ -n "$name" ] && kubectl -n "$ns" patch instances.worker.gpustack.ai "$name" \
        --type=json -p='[{"op":"remove","path":"/metadata/finalizers"}]' 2>/dev/null; done
    kubectl get instancetypes.worker.gpustack.ai -o name | xargs -I {} \
      kubectl patch {} --type=json -p='[{"op":"remove","path":"/metadata/finalizers"}]' 2>/dev/null
    kubectl delete crd devices.worker.gpustack.ai instances.worker.gpustack.ai \
      instancetypes.worker.gpustack.ai --ignore-not-found
    kubectl delete clusterrole node-feature-discovery-prune --ignore-not-found
    kubectl delete clusterrolebinding node-feature-discovery-prune --ignore-not-found
    ```

    The `worker.gpustack.ai` group is always GPUStack's own — no other component uses it — so its CRDs are safe to delete unconditionally.

6. Delete the CRDs the release leaves behind — **only the ones this release installed**. Deleting a CRD deletes every object of that kind in the whole cluster, so if the cluster already ran Kueue, Node Feature Discovery or Higress before GPUStack (see `higress-core.enabled` above) and anything else still uses them, leave their CRDs in place and skip this step for those groups. Discover what this release owns rather than guessing:

    ```bash
    kubectl get crd -o json | jq -r '.items[]
      | select(((.metadata.annotations // {})["meta.helm.sh/release-name"] // "") | test("^gpustack(-server)?$"))
      | .metadata.name'
    ```

    On a stock install that lists Kueue's CRDs, and NFD's and Higress's if the chart installed them:

    ```bash
    kubectl get crd -o name | grep 'kueue\.x-k8s\.io' | xargs -I {} kubectl delete {} --ignore-not-found
    kubectl delete crd nodefeatures.nfd.k8s-sigs.io nodefeaturerules.nfd.k8s-sigs.io \
      nodefeaturegroups.nfd.k8s-sigs.io --ignore-not-found
    kubectl delete crd envoyfilters.networking.istio.io http2rpcs.networking.higress.io \
      mcpbridges.networking.higress.io wasmplugins.extensions.higress.io --ignore-not-found
    ```

    The cluster provider's own CRDs are never GPUStack's to delete — `*.k3s.cattle.io` and `helm.cattle.io` on a k3s cluster, for instance, belong to the cluster.

7. *(Optional)* Delete the namespace, which takes the Higress objects, the bootstrap ConfigMap, ServiceAccount and the registration token Secret with it. Know what goes with it: the namespace holds the server's PVC (`gpustack-data-dir-<release-name>-server-0`, e.g. `gpustack-data-dir-gpustack-server-server-0` for the default `gpustack-server` release), which carries the server's persisted data — the embedded PostgreSQL database with its users, models and clusters. On a `Delete` reclaim policy (the `local-path` default) the underlying volume is deleted as well. Keep the namespace if you want the data for a reinstall; otherwise delete the namespace (and the PVC first, if the reclaim policy does not already remove it):

    ```bash
    kubectl get pvc -n gpustack-system -o name | grep -E '^persistentvolumeclaim/gpustack-data-dir-.*-server-0$' \
      | xargs -r -n 1 kubectl delete -n gpustack-system
    kubectl delete namespace gpustack-system
    ```

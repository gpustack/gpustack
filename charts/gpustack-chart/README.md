# GPUStack Helm Chart

Since v2.2.0, deploying GPUStack on Kubernetes with an in-cluster gateway is supported. Follow this guide to build a k3s cluster and install GPUStack.

Deploying GPUStack in a Kubernetes cluster with Higress is still considered experimental. Please review the [limitations](#limitations) before proceeding with installation.

## Requirements

| Component  | Version   |
| ---------- | --------- |
| Helm       | v3.18.4   |
| Kubernetes | >=v1.30.0 |
| GPUStack   | v2.2.0    |

## Limitations

Please note the following limitations when deploying GPUStack on Kubernetes:

- GPUStack Server is deployed as a StatefulSet and currently does not support more than one replica.
- By default, the built-in `Postgres` database is used at startup. It is recommended to specify an external database using the `server.externalDatabaseURL` parameter.
- By default, the Server StatefulSet requests a `100Gi` PVC per replica using the cluster's default `StorageClass` (`local-path` in k3s). Set `server.dataVolume.size` to request a different capacity, or set `server.dataVolume.hostPath` to use a host path volume.
- Higress plugins are served by a dedicated Deployment installed alongside GPUStack. It runs on the gpustack server image by default, so its plugin modules stay version-locked to the server. When the Higress gateway restarts, it will attempt to download the plugins from this service. If the service is unavailable, the gateway's startup will be blocked until the plugins are accessible. Every gateway replica downloads each plugin module from this service at start, all at once, so the service's resources (`higressPlugins.resources`) must carry that burst: a download the service cannot finish within the gateway agent's timeout leaves that gateway pod unready until it is restarted.
- The bundled `higress-core` sub-chart deploys Higress as the cluster's ingress controller. If another ingress controller is already running in the cluster, set `higress-core.enabled=false` and configure `gateway.ingressClassname` to use the existing Higress instance instead.

## Install k3s

> **Note:** The following steps use k3s as an example Kubernetes distribution. Other CNCF-conformant Kubernetes distributions (such as RKE2, kubeadm-based clusters, or managed cloud Kubernetes services) should work as well, as long as they meet the version requirements above.

Use the following script to install k3s v1.30.11. Traefik is disabled because Higress will be used as the ingress controller. For high-availability k3s clusters, please refer to the [k3s documentation](https://docs.k3s.io/datastore/ha).

```bash
curl -sfL https://get.k3s.io | INSTALL_K3S_VERSION=v1.30.11+k3s1 INSTALL_K3S_EXEC="--disable=traefik" sh -
```

After installation, you can verify your setup with:

```bash
kubectl version
```

## Install GPUStack with Helm

The GPUStack Helm chart is published as an OCI artifact to Docker Hub at `oci://registry-1.docker.io/gpustack/gpustack-chart`. Install GPUStack directly from the registry:

```bash
helm install -n gpustack-system gpustack-server oci://registry-1.docker.io/gpustack/gpustack-chart --create-namespace
```

To install a specific chart version, append `--version <chart-version>`:

```bash
helm install -n gpustack-system gpustack-server oci://registry-1.docker.io/gpustack/gpustack-chart --create-namespace \
  --version <chart-version>
```

For a source checkout, run `helm dependency update charts/gpustack-chart`
before rendering or packaging the chart.

By default, the `higress-core` sub-chart is enabled and deployed alongside GPUStack. If you already have Higress installed in your cluster, disable the bundled Higress and point GPUStack to your existing instance:

```bash
helm install -n gpustack-system gpustack-server oci://registry-1.docker.io/gpustack/gpustack-chart --create-namespace \
  --set higress-core.enabled=false \
  --set gateway.ingressClassname=<your-higress-ingressclass>
```

### Isolating Watch Requests

The server isolates its `/v2` API route from the inference Wasm filters by default (`gateway_watch_isolation=auto`: on with Higress 2.2.8 or newer), so long-lived Watch streams no longer hold old Wasm VMs after a rebuild. It creates the `<release>-api` Ingress and the `<release>-api-disable-wasm` EnvoyFilter itself; nothing in this chart needs to be set for that.

For a server older than that, set `gateway.watchIsolation.enabled=true` on the server release. This requires the bundled Higress gateway with `higress-core.global.enableIstioAPI=true`. Only new `GET` requests with `watch=true` on the six exact Watch paths skip the inference filters. Authentication and request header cleanup stay enabled. Existing streams use their original route until they reconnect. If you manually created the `<release>-watch` Ingress or the `<release>-watch-disable-ai-wasm` EnvoyFilter, check Helm ownership before enabling this option.

### Installing Higress Separately

If you set `higress-core.enabled=false`, install a compatible Higress instance before deploying GPUStack:

```bash
# Add the Higress Helm repository
helm repo add higress.io https://higress.io/helm-charts

# Install higress-core v2.2.8
helm install higress higress.io/higress-core -n higress-system --create-namespace --version 2.2.8
```

Verify the IngressClass is available:

```bash
kubectl get ingressclass higress
# NAME      CONTROLLER                      PARAMETERS   AGE
# higress   higress.io/higress-controller   <none>       3m46s
```

If you need to customize Higress parameters, refer to the [Higress documentation](https://higress.cn/en/docs/latest/ops/deploy-by-helm).

### Observability

Setting `logging.endpoint` enables the release's Alloy Deployment using
`gpustack/mirrored-alloy:v1.22.0`. The chart mounts the Alloy ConfigMap at
`/etc/gpustack/logging`. Alloy stores Kubernetes log read positions in an
`emptyDir`. Replacing its Pod can replay logs that Kubernetes still retains.

With tracing enabled and `tracing.endpoint` empty, the Server release runs a
separate `gpustack/mirrored-tempo:2.10.10` Deployment. It reads the mounted ConfigMap at
`/etc/tempo/config.yaml` and stores the WAL and blocks under `/var/tempo`.
By default, Tempo uses an `emptyDir` and replacing its Pod discards traces stored
there. Set `tracing.tempo.existingClaim` to an existing PVC in the
release namespace to retain traces across Pod replacements. The volume must be
writable by UID or group `10001`. The default Tempo volume works without a
StorageClass. Upgrading from a release that ran Tempo in a Server Pod leaves
the old `<data_dir>/tempo` files on the Server volume and starts Tempo on its
own volume.

Tempo removes aged blocks during periodic cleanup. Total disk use depends on
ingest volume, WAL, compaction, and blocks pending deletion.

All Server Pods query Tempo via
`https://<release>-tempo.<namespace>.svc.<cluster-domain>:3200` with mTLS, including
when there is one Server. The Server and bundled Higress write to Tempo with
mTLS. Workers and engines use an instance-authenticated local proxy and the
Server's authenticated ingest API; they do not receive Tempo client certificates.
Worker-only releases can use this API without an explicit receiver address.
A live Helm upgrade reuses the generated TLS Secret. Offline
rendering generates fresh certificates. For GitOps, create a Secret with
`ca.crt`, `server.crt`, `server.key`, `client.crt`, `client.key`, `tls.crt`, and
`tls.key`, then set
`tracing.tempo.queryTLSSecretName`. `tls.crt` and `tls.key` must contain the same
client certificate and key as `client.crt` and `client.key`; Higress loads these
aliases through SDS. The server certificate must cover the full
Tempo Service DNS name. To renew certificates, sign them with the same CA,
create a new Secret, and update the Helm value to roll the Tempo and Server Pods.

#### Manage external exports in Settings

Managed trace and log exports are experimental. Enable either or both on a
release that includes the Server. These values enable collection. A platform
administrator must configure and enable the external destinations in Settings
before data is exported.

```yaml
server:
  settingsKeySecretName: gpustack-settings
tracing:
  managedExport: true
logging:
  managedExport: true
```

For saved credentials, provision an existing Secret with a
`GPUSTACK_SYSTEM_SETTINGS_KEY` entry containing a persistent Fernet key shared by
all Server replicas. Keep it separate from the JWT key and back it up separately
from the database. The chart passes the key to the Server container via
`secretKeyRef`. Never put it in `environmentConfig`, which creates a ConfigMap.
Restart the Server Pods after changing the Secret. Without the key, Settings
cannot store new credentials or decrypt existing ones.

- **Traces** require built-in Tempo and an empty `tracing.advertiseEndpoint`.
  Leave `tracing.endpoint` empty. When using bundled Higress, enable
  `higress-core.global.enableIstioAPI`. Server and Higress send OTLP/gRPC to
  `<release>-alloy.<namespace>.svc.<clusterDomain>:4317`. Worker traffic still
  uses the authenticated Server API, which forwards verified traces over HTTPS
  to the same Service on port 4318. Each Alloy sidecar forwards traces to Tempo
  with a separate queue and sends a copy to the local Server. The existing Tempo
  storage, query URL, ports and TLS Secret stay in use.
- **Logs** require empty `logging.endpoint`, `logging.authorizationSecret.name`
  and `logging.caSecret.name`. Opting in creates one Alloy Deployment per release
  with a namespace Role granting read access to Pods and their logs. This
  collector uses the existing release selectors, engine filters and
  `logging.redactPatterns`. It sends redacted records to the Alloy Service over
  mTLS on port 4319. A separate Worker-only release retains its own collection
  configuration. It cannot opt into this release's managed log pipeline.

The chart creates separate mTLS identities for the trace and log receivers.
Live Helm upgrades reuse the generated Secrets. Offline rendering generates
fresh identities, so coordinate certificate replacement and restart clients
and receivers together when applying offline manifests or changing the cluster
DNS domain. The Server Pod creates a private token on a memory-backed volume
for the loopback bridge at `127.0.0.1:19318`. Only the Server and sidecar mount
it during normal operation. Restrict access to namespace Secrets and Pod exec,
including the permissions of the Worker service account.

Managed copies use no retries or sending queue. A bridge outage can lose
external copies. The optional test in Settings sends one sample from the Server.
Check the Collector for actual traffic after saving. A directly configured
destination for the other signal can remain in place.

### Deployment values and Settings

Leave `debug` unset or `null` to manage the Server log level in Settings.
Workers default to `false` and keep their deployment log level when the Server
level changes. An explicit `debug: true` or `debug: false` configures both
components and makes the Server log level read-only in Settings. A component's
`environmentConfig.GPUSTACK_DEBUG` takes precedence over `debug` for that
component only. Remove any explicit Server override when returning control to
Settings.

The chart always supplies `global.hub` (default `docker.io`) as the default
container registry, so that setting is read-only. Setting
`server.ingress.hostname` also makes the Server external URL read-only. An
explicit `server.environmentConfig.GPUSTACK_SERVER_EXTERNAL_URL` takes
precedence over the URL derived from the hostname.

### GPUStack Helm Chart Parameters

| Parameter                                | Default                           | Description                                                               |
| ---------------------------------------- | --------------------------------- | ------------------------------------------------------------------------- |
| debug                                    | null                              | Optional debug mode for Server and Workers. See [Deployment values and Settings](#deployment-values-and-settings). |
| registrationToken                        | null                              | Registration token; auto-generated if null, reused across upgrades. Required when `server.enabled` is false |
| registrationTokenSecretName              | ""                                | Reference an existing Secret holding `GPUSTACK_TOKEN` instead of creating one |
| defaultDataDir                           | /var/lib/gpustack                 | Host data directory path for worker nodes                                 |
| enableWorkers                            | true                              | Enable worker nodes                                                       |
| clusterDomain                            | cluster.local                     | Kubernetes cluster service domain suffix                                  |
| global.hub                               | docker.io                         | Default container registry host; see the private registry section       |
| global.nodeSelector                      | {}                                | Default nodeSelector for every component; replaced by server/worker value |
| image.repository                         | gpustack/gpustack                 | Image repo with namespace; see note below                                 |
| image.tag                                | null                              | Image tag; **required** — published charts carry it, a checkout must state it |
| image.pullPolicy                         | IfNotPresent                      | Image pull policy                                                         |
| global.imagePullSecrets                  | [gpustack-image-pull-secret]      | List of `{name}` refs on every pod; replace to use existing Secrets       |
| imagePullSecret.create                   | true                              | Create the canonical pull Secret; false references it without creating     |
| imagePullSecret.credentials.registry     | docker.io                         | Registry host used when the chart creates a docker-registry Secret        |
| imagePullSecret.credentials.username     | null                              | Registry username; creates Secret when set with password                  |
| imagePullSecret.credentials.password     | null                              | Registry password; creates Secret when set with username                  |
| imagePullSecret.credentials.email        | null                              | Optional email for the docker-registry Secret                             |
| server.ingress.hostname                  | null                              | Ingress hostname                                                          |
| server.ingress.tls.cert                  | null                              | Ingress TLS certificate content                                           |
| server.ingress.tls.key                   | null                              | Ingress TLS private key content                                           |
| server.externalDatabaseURL               | null                              | External database connection string                                       |
| server.dataVolume.hostPath               | null                              | Host path for data volume; if set, uses hostPath instead of PVC           |
| server.dataVolume.size                   | `100Gi`                           | PVC storage request per Server replica. An explicit empty value falls back to `10Gi`. |
| logging.managedExport                    | false                             | Collect release logs for a Settings-managed external destination. Requires the Server. |
| logging.endpoint                         | `""`                              | Full OTLP/HTTP logs ingest URL. A value enables the release's Alloy Deployment. |
| tracing.managedExport                    | false                             | Send a trace copy to the Settings-managed exporter alongside built-in Tempo. |
| tracing.enabled                          | true                              | Enable GPUStack-managed tracing. |
| tracing.endpoint                         | `""`                              | External OTLP/gRPC `host:port`. A value overrides built-in Tempo. With a built-in Server receiver, Worker-only releases use the authenticated Server API. |
| tracing.queryURL                         | `""`                              | Tempo HTTP(S) base URL for trace queries. The built-in Service URL is used by default when the release deploys Tempo. |
| tracing.advertiseEndpoint                | `""`                              | Override the external OTLP/gRPC address in Worker registration commands. Built-in Tempo always uses the Server API. |
| tracing.tempo.retention                  | `168h`                            | Built-in Tempo block retention. Use a positive Go duration such as `72h`. Invalid or empty values use `168h`. |
| tracing.tempo.existingClaim               | `""`                              | Existing PVC for built-in Tempo. An empty value selects `emptyDir`. |
| tracing.tempo.queryTLSSecretName          | `""`                              | Existing mTLS Secret for built-in Tempo queries and ingestion, including the client `tls.crt` / `tls.key` aliases used by Higress. |
| server.apiPort                           | 30080                             | API service port                                                          |
| server.metricsPort                       | 10161                             | Metrics port                                                              |
| server.settingsKeySecretName             | `""`                              | Existing Secret with `GPUSTACK_SYSTEM_SETTINGS_KEY` for Server-side encryption. |
| server.environmentConfig                 | {}                                | Extra environment variables for GPUStack server                           |
| server.extraVolumeMounts                 | []                                | Extra volume mounts appended to the server container                      |
| server.extraVolumes                      | []                                | Extra volumes appended to the server StatefulSet                          |
| server.nodeSelector                      | {}                                | Server pod nodeSelector; replaces `global.nodeSelector` when non-empty    |
| gateway.ingressClassname                 | higress                           | Higress IngressClass name; enables in-cluster mode when found             |
| gateway.watchIsolation.enabled           | false                             | Manual Watch isolation for servers that do not isolate the `/v2` route themselves; see [Isolating Watch Requests](#isolating-watch-requests). |
| higress-core.enabled                     | true                              | Deploy Higress gateway as a sub-chart; disable if already installed       |
| higress-core.global.ingressClass         | higress                           | Must match `gateway.ingressClassname`                                     |
| higress-core.global.enablePluginServer   | false                             | GPUStack manages its own plugin server; keep disabled                     |
| higress-core.global.defaultUpstreamConcurrencyThreshold | 100000             | Upstream circuit-breaker connection/request limit for Higress Pilot       |
| higress-core.global.hub                  | (inherits global.hub)             | Override hub for higress-core images only                                 |
| higress-core.downstream.idleTimeout      | 1800                              | Downstream idle timeout in seconds                                        |
| higress-core.upstream.idleTimeout        | 3                                 | Upstream idle timeout in seconds                                          |
| higress-core.gateway.hub                 | null                              | Image hub override for the gateway component                              |
| higress-core.gateway.image               | gpustack/mirrored-higress-gateway | Gateway image name (with namespace)                                       |
| higress-core.gateway.imagePullSecrets    | [gpustack-image-pull-secret]      | Gateway pull secrets; pre-populated to pick up the auto-created Secret    |
| higress-core.gateway.env                 | EXIT_ON_ZERO_ACTIVE_CONNECTIONS=true, MINIMUM_DRAIN_DURATION=15s | Gateway proxy connection-draining settings                                |
| higress-core.gateway.lifecycle           | preStop sleep 15s                 | Gateway pod lifecycle hook; delays SIGTERM for endpoint propagation       |
| higress-core.gateway.terminationGracePeriodSeconds | 600                      | Gateway pod grace period, including preStop and active-request drain      |
| higress-core.controller.hub              | null                              | Image hub override for the controller component                           |
| higress-core.controller.image            | gpustack/mirrored-higress-higress | Controller image name (with namespace)                                    |
| higress-core.controller.imagePullSecrets | [gpustack-image-pull-secret]      | Controller pull secrets; pre-populated to pick up the auto-created Secret |
| higress-core.pilot.hub                   | null                              | Image hub override for the pilot component                                |
| higress-core.pilot.image                 | gpustack/mirrored-higress-pilot   | Pilot image name (with namespace)                                         |
| higressPlugins.replicas                  | 1                                 | Number of higress-plugins deployment replicas                             |
| higressPlugins.image.repository          | "" (server image)                 | Image repo with namespace; empty runs the gpustack server image           |
| higressPlugins.image.tag                 | "" (follows image.tag)            | Required together with repository when pinning a dedicated image          |
| higressPlugins.image.pullPolicy          | IfNotPresent                      | Higress plugins image pull policy                                         |
| higressPlugins.resources                 | limits 2000m / 1024Mi             | Plugin-server pod resources; the limits carry the gateway start-up wasm download burst |
| worker.gpuVendors                        | [nvidia]                          | GPU vendors; `[]` renders the CPU DaemonSet only; unknown names fail      |
| worker.intel.nodeSelector                | {}                                | `intel` vendor only: replaces the class-scoped NFD GPU label and skips the bundled `NodeFeatureRule` |
| worker.intel.injectionPolicy             | ""                                | `intel` vendor only: how model Pods get their cards (`Env`, `Auto`, `KDP`); empty leaves it to the runtime (`Auto`) |
| worker.cpuEnabled                        | true                              | Render the CPU worker DaemonSet; `false` requires a GPU vendor            |
| worker.nodeSelector                      | {}                                | Base worker nodeSelector; replaces `global.nodeSelector` when non-empty   |
| worker.port                              | 10150                             | Worker service port                                                       |
| worker.metricsPort                       | 10151                             | Worker metrics port                                                       |
| worker.environmentConfig                 | {}                                | Extra environment variables for GPUStack worker                           |
| worker.dataDir                           | /var/lib/gpustack                 | Host path mounted at /var/lib/gpustack inside every worker pod            |
| worker.extraVolumeMounts                 | []                                | Extra volume mounts appended to the worker container                      |
| worker.extraVolumes                      | []                                | Extra volumes appended to the worker DaemonSet                            |

To customize parameters, use `--set key=value` or `-f your-values.yaml` during installation.

> **Note:** `image.repository` is resolved as `{global.hub}/{image.repository}:{image.tag}`. `higressPlugins.image.repository` follows the same pattern **when set**; left empty (the default) the plugin-server Deployment runs on the gpustack server image resolved above, ignoring `higressPlugins.image.tag`.

### Multi-vendor Worker Deployment

When `worker.gpuVendors` lists one or more vendors, the chart renders a per-vendor DaemonSet (`<release>-worker-<vendor>`) for each, alongside the CPU DaemonSet (`<release>-worker`) unless `worker.cpuEnabled` is false. Each vendor DS gets the per-vendor driver mounts and an automatic PCI-presence nodeSelector label (e.g. `feature.node.kubernetes.io/pci-10de.present: "true"` for NVIDIA) based on the vendor's PCI ID. Whenever at least one GPU vendor is listed, all worker pods additionally get a required `podAntiAffinity` (topologyKey=hostname, namespaceSelector={}) so two workers can't share a node — protects the `hostNetwork: true` ports from collision across namespaces.

Workers use the bundled operator's RuntimeClass when the runtime injects the vendor's driver libraries (`runtimeInjectsDriver: true`). The defaults are `nvidia` for NVIDIA, `mthreads` for Moore Threads, `dlrt` for Denglin, and `ascend` for Ascend. CPU workers and workers that only need device injection omit `runtimeClassName`. A worker also omits the field if the operator's effective configuration has no entry for its vendor or the entry has an empty `runtimeName`.

Set `global.manufacturers.<vendor>.runtimeName` to the runtime handler configured on the nodes. For example, if NVIDIA nodes use `runc` with `nvidia-container-runtime`, override the `nvidia` default with `--set global.manufacturers.nvidia.runtimeName=runc`. With this override, the NVIDIA worker requests `runc`. If RuntimeClass creation is enabled and the class is absent, the operator creates it with name and handler `runc`.

> **Prerequisite:** The PCI-presence labels are advertised by [Node Feature Discovery (NFD)](https://kubernetes-sigs.github.io/node-feature-discovery/). NFD must be installed in the cluster for worker pods to schedule onto GPU nodes. Without NFD, no nodes will carry the required labels and all worker pods will remain Pending.

Example values:

```yaml
worker:
  gpuVendors:
    - nvidia
    - amd
```

The CPU DaemonSet covers the nodes no GPU runtime claims, via the nodeSelector `feature.gpustack.ai/acceleratable: "false"`. Set `worker.cpuEnabled: false` to leave those nodes alone — typically when the control plane shares the cluster with its GPU nodes and must not gain workers. `worker.gpuVendors` must then name at least one vendor; otherwise the release would render no worker DaemonSet at all and the install is refused. The vendor DaemonSets keep their `-<vendor>` suffix either way, so switching the CPU one off never promotes one of them onto the unsuffixed `<release>-worker` name.

```yaml
worker:
  cpuEnabled: false
  gpuVendors:
    - nvidia
```

### NodeSelector Scoping

`global.nodeSelector` is the chart-wide default. Component-level values override it as follows:

- **Server pod** uses `server.nodeSelector` when non-empty, otherwise falls back to `global.nodeSelector`. Override semantics — no merging.
- **Worker base** uses `worker.nodeSelector` with the same fallback to `global.nodeSelector`.
- **Per-vendor worker DS** merges the vendor's PCI-presence label on top of the worker base; PCI label wins on conflict.

### Pulling Images From a Private Registry

To pull the GPUStack server/worker, higress-plugins, bundled Higress gateway/controller/pilot, and operator images from a mirrored private registry, override `global.hub`:

```bash
helm install -n gpustack-system gpustack-server oci://registry-1.docker.io/gpustack/gpustack-chart --create-namespace \
  --set global.hub=myregistry.example.com
```

`higress-core` uses `global.hub` for the gateway, controller, and pilot. The `gpustack-operator` chart and its Kueue, NFD, and CSI dependencies accept it as an alias for `global.imageRegistry`. If you enable Promtail or the Higress built-in Plugin Server, configure their [private image repositories separately](../../docs/installation/air-gapped.md#optional-higress-images-for-helm).

The `image.repository` values include the namespace (e.g. `gpustack/gpustack`), so `global.hub` only needs the registry host. Mirrors that flatten namespaces are not covered by it: those need the per-image `repository` values overridden individually.

Tempo and Alloy also use `global.hub`, which defaults to `docker.io`. For a
private registry, mirror `gpustack/mirrored-tempo:2.10.10` and
`gpustack/mirrored-alloy:v1.22.0` under the `gpustack` namespace.

> `global.hub` reaches the `gpustack-operator` sub-chart tree through an alias that chart added in **0.8.7**. When this chart is pinned to an older operator — check the dependency version in `Chart.yaml` — a mirrored install with `worker.enabled=true` needs one more value, or the operator, Kueue, NFD and the CSI drivers keep pulling from Docker Hub:
>
> ```bash
>   --set gpustack-operator.global.imageRegistry=myregistry.example.com
> ```


The chart passes `global.hub` as `GPUSTACK_SYSTEM_DEFAULT_CONTAINER_REGISTRY` to the server, ensuring that inference engine images (e.g. vLLM, llama.cpp backends) are also pulled from the same registry.

If individual components live in a different namespace, override the `image` fields (e.g. `higress-core.gateway.image`, `higress-core.controller.image`, `higress-core.pilot.image`).

#### Image Pull Credentials

GPUStack supports two ways to configure image pull credentials, which may be combined:

1. Reference one or more existing Secrets in the release namespace:

   ```bash
   helm install -n gpustack-system gpustack-server oci://registry-1.docker.io/gpustack/gpustack-chart --create-namespace \
     --set global.imagePullSecrets[0].name=my-existing-secret
   ```

2. Provide registry credentials; the chart creates a `docker-registry` Secret named `gpustack-image-pull-secret` and references it automatically:

   ```bash
   helm install -n gpustack-system gpustack-server oci://registry-1.docker.io/gpustack/gpustack-chart --create-namespace \
     --set imagePullSecret.credentials.registry=registry.example.com \
     --set imagePullSecret.credentials.username=myuser \
     --set imagePullSecret.credentials.password=mypassword
   ```

Both options apply to the gpustack server, worker, and higress-plugins pods.

The chart always creates a `docker-registry` Secret named `gpustack-image-pull-secret`. When credentials are provided (option 2), it contains the auth data; otherwise it contains an empty `{"auths":{}}`. This Secret is pre-wired into the bundled `higress-core` sub-chart so that gateway and controller pods can pull images without additional configuration. An empty auth Secret is harmless — kubelet ignores it and falls back to other available credentials.

If you use option 1 only and need the existing Secret(s) to apply to `higress-core` as well, append them under the sub-chart fields:

```yaml
higress-core:
  gateway:
    imagePullSecrets:
      - name: gpustack-image-pull-secret
      - name: my-existing-secret
  controller:
    imagePullSecrets:
      - name: gpustack-image-pull-secret
      - name: my-existing-secret
```

## Accessing GPUStack

After installing all required charts, retrieve the initial admin password for the GPUStack server with:

```bash
kubectl exec -it -n gpustack-system gpustack-server-server-0 -- cat /var/lib/gpustack/initial_admin_password
```

If you did not specify `server.ingress.hostname`, you can obtain the GPUStack Server UI address with:

```bash
kubectl get ingress -n gpustack-system gpustack-server -o jsonpath="{.status.loadBalancer.ingress[0].ip}"
```

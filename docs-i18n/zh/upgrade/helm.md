# 通过 Helm 升级 { #upgrade-via-helm }

对于基于 Kubernetes 安装的 GPUStack，可以使用 `helm upgrade` 升级。

以下升级说明仅适用于 GPUStack v2.2.0 及更高版本，这是首个支持通过 Helm 部署的版本。

!!! note

    使用 Higress 在 Kubernetes 上部署和升级 GPUStack 目前属于**实验性**功能。

!!! warning

    **先备份：** 升级之前，强烈建议备份数据库。

    如果使用内置的内嵌 PostgreSQL 数据库，其数据位于 GPUStack Server 的 PVC 中。PVC 名称为 `gpustack-data-dir-<release-name>-server-0`，例如默认 `gpustack-server` Release 对应 `gpustack-data-dir-gpustack-server-server-0`。该 PVC 在 GPUStack Server Pod 内挂载到 `/var/lib/gpustack`，内嵌 PostgreSQL 数据目录位于挂载路径下的 `postgresql/data`。升级前请备份。

    如果使用外部数据库（`server.externalDatabaseURL`），请改用数据库提供方的备份流程。

!!! note

    请将 Helm values 和包含 `GPUSTACK_SYSTEM_SETTINGS_KEY` 的 Secret 与数据库分开备份。

    如果当前版本已支持设置页，请先使用当前 Chart 版本和原有配置执行一次 `helm upgrade`，加上 [`--set-string server.environmentConfig.GPUSTACK_SYSTEM_SETTINGS_READ_ONLY=true`](../environment-variables.md#authentication-security)。等待所有 Server Pod 重启并进入只读模式后，再升级版本。

    保持各副本使用相同的密钥和部署参数。如果部署参数将覆盖尚未挂起的在线配置组，新副本会在就绪前停止启动。撤销冲突参数后重试。升级期间保持只读。所有 Server 都升级完成后，更新 UI，再将该参数设为 `false`，等待所有 Server Pod 滚动更新完成。

    若要回退到仅支持 Loki 查询 URL 的版本，请先在当前版本允许写入时，通过设置页清除查询凭据。若目标版本不支持设置页，请在回退前通过部署参数恢复必要的集成。

!!! note "升级外部 Higress 后验证网关插件"

    适用于外部 Higress 网关通过 HTTP 从 GPUStack Server 拉取插件模块的情况。滚动升级期间，如果旧 Server 仍在运行时发生拉取失败，网关会继续保留旧版插件，直到推送新的 `WasmPlugin` spec 更新。升级后的 Server 会在滚动稳定后自动校验 HTTP 地址，并在每个受管 `WasmPlugin` 上写入 `spec.sha256`。

    网关命名空间中只要有任意一个 `WasmPlugin` 无法拉取（包括第三方或自定义 `WasmPlugin`），都会阻塞 Higress 中所有插件的更新，因此必须确保网关命名空间内的每个 `WasmPlugin` 均可拉取。

    如需将 Envoy 当前加载的插件摘要（`15000/config_dump`、`EcdsConfigDump`）与升级后 Server 内置的插件摘要进行对比，请在安装了 `python3` 的工作站上运行第一条命令（网关镜像不含 `python3`，且 `127.0.0.1:15000` 仅在网关 Pod 内可访问），并对升级后的 Server Pod 运行第二条命令。资源名称与清单名称有所不同（例如 `gpustack-llm-ext-auth` 与 `gpustack-ext-auth`、`gpustack-model-mapper` 与 `gpustack-lb`），请以 SHA-256 摘要为准进行对比：

    ```bash
    kubectl exec -n higress-system <gateway-pod> -- curl -sS http://127.0.0.1:15000/config_dump | python3 -c '
    import json, os, sys
    doc = json.load(sys.stdin)
    for cfg in doc.get("configs", []):
        if cfg.get("@type", "").endswith("EcdsConfigDump"):
            for item in cfg.get("ecds_filters", []):
                ec = item.get("ecds_filter", {})
                name = ec.get("name", "")
                fn = ec.get("typed_config", {}).get("config", {}).get("vm_config", {}).get("code", {}).get("local", {}).get("filename", "")
                if "gpustack" in name and fn:
                    print(name, os.path.basename(fn).removesuffix(".wasm"))
    '
    ```

    ```bash
    kubectl exec -n gpustack-system <gpustack-server-pod> -- python3 -c '
    from gpustack.gateway.plugins import supported_plugins
    for p in supported_plugins:
        print(p.name, p.version, p.get_local_sha256())
    '
    ```

    如果所有旧 Server 停止后网关仍保留旧版插件，请确认已无旧 Server 运行且网关命名空间中的所有 `WasmPlugin` 均可拉取，然后将对应 `WasmPlugin` 的 `spec.sha256` 更新为 Server 内置插件的摘要（或重启网关 Pod）。

## Helm 升级中的追踪存储 { #trace-storage-on-helm-upgrades }

使用内置 Tempo 时，请在每个 Server Pod 内为 Worker 的追踪上报预留 TCP 端口 `30082`。端口冲突会导致 Server 启动失败。如需更换内部端口，请在升级前修改 values 文件中的 `server.environmentConfig.GPUSTACK_TRACE_INGEST_PORT`。如需关闭追踪，请设置 `tracing.enabled=false`。

内置 Tempo 作为独立工作负载运行。升级原先在 Server Pod 内运行 Tempo 的 release 时，新 Tempo 工作负载会使用自己的存储卷。Helm 将旧的 `<data_dir>/tempo` 文件留在 Server 数据卷上。若需保留历史 Trace，请单独备份这些文件。

新 Tempo Pod 默认使用 `emptyDir`，每次替换 Pod 时都会从空的追踪存储开始。若要在后续替换 Pod 时保留 Trace，请在升级前将 `tracing.tempo.existingClaim` 设为已有的 PVC。参见[配置 Helm](../user-guide/observability.md#configure-helm)。

## 升级 Release { #upgrade-the-release }

如果为内置 Tempo 配置了 `tracing.tempo.queryTLSSecretName`，请先更新该 Secret，再升级。将 `tls.crt` 和 `tls.key` 的值分别设为与 `client.crt` 和 `client.key` 相同。内置 Higress 使用这两个字段向 Tempo 进行身份认证。

始终通过 `--version <chart-version>` 固定目标版本，以确保升级到已知且可重复部署的版本（Chart 版本与 GPUStack 发布版本对应，例如 `2.2.0`），并通过传入安装时使用的相同 `-f values.yaml` 和/或 `--set` 参数复用配置，也可以使用 `--reuse-values` 保留之前应用的值。release 名称取决于安装时遵循的文档——旧版文档使用 `gpustack`，当前文档使用 `gpustack-server`——因此下面的命令会从命名空间内各 StatefulSet 的 `meta.helm.sh/release-name` 注解中自动推导该名称（通过 GPUStack 集群注册产生的 worker-only release 不拥有 StatefulSet，会被匹配模式排除），且只有在恰好找到一个匹配的 release 时才会执行升级：

```bash
RELEASE_NAME=$(kubectl get statefulset -n gpustack-system \
  -o jsonpath='{range .items[*]}{.metadata.annotations.meta\.helm\.sh/release-name}{"\n"}{end}' \
  | grep -E '^gpustack(-server)?$' | sort -u)
[ "$(printf '%s\n' "$RELEASE_NAME" | grep -c .)" -eq 1 ] \
  || { echo "expected one GPUStack server release in gpustack-system, got: '$RELEASE_NAME'" >&2; false; } \
  && helm upgrade "$RELEASE_NAME" oci://registry-1.docker.io/gpustack/gpustack-chart \
    --namespace gpustack-system \
    --version <chart-version> \
    -f values.yaml
```

!!! warning

    省略 `--version` 时，Helm 会自动选择最新稳定 Chart 版本。升级时应避免这样做，因为您无法控制最终升级到哪个版本。始终使用 `--version` 指定目标发布版本。

## GPUStack Server 和 Worker 的升级顺序 { #server-and-worker-ordering }

GPUStack Server 部署为 `StatefulSet`，Chart 管理的 Worker 部署为 `DaemonSet`，因此 Release 升级时，两者都会滚动更新到新镜像。由于 GPUStack Server 和 Worker 属于**同一个 Release**，单次 `helm upgrade` 无法保证“先 GPUStack Server，后 Worker”的顺序。如果环境要求严格顺序，请先等待 GPUStack Server Pod 就绪，再允许 Worker Pod 滚动更新：

```bash
kubectl rollout status statefulset/${RELEASE_NAME}-server -n gpustack-system
```

通过 GPUStack 集群在 Chart 之外注册的 Worker，例如通过界面添加的 Docker 或 Kubernetes 集群，不受此 Helm Release 管理，必须按照[升级集群部署](cluster.md)中的步骤升级。

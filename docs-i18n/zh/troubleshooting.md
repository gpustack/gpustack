---
translation_status: translated
---

# 故障排查 { #troubleshooting }

## 查看 GPUStack 日志 { #view-gpustack-logs }

默认配置下，可通过以下命令查看 GPUStack 日志：
```bash
docker logs -f gpustack
```

## 启用调试模式 { #enable-debug-mode }

运行 GPUStack 时，可通过 `--debug` 参数启用 `DEBUG` 模式：
```diff
sudo docker run -d --name gpustack \
    ...
    gpustack/gpustack \
+    --debug
    ...
```

也可在运行期间，在 **Server 容器**内执行以下命令启用 GPUStack 调试模式：
```bash
gpustack reload-config --set debug=true
```

`--debug` 启用详细日志，不会启动 Python 内存分配追踪。如需分析内存，请在启动 GPUStack 前设置 `GPUSTACK_DEBUG_ENABLE_TRACEMALLOC=true`。该设置默认为 `false`，独立于 `--debug`，修改后需要重启。内存追踪会增加 CPU 和内存开销，建议在排查内存问题时启用。

## 配置日志级别 { #configure-log-level }

日志级别端点要求身份认证。

可在运行期间，在 **Server 容器**内执行以下命令配置 GPUStack Server 的日志级别。使用管理员 API key 进行身份认证：
```bash
curl -X PUT http://localhost/debug/log_level \
    -H "Authorization: Bearer <YOUR_API_KEY>" \
    -d "debug"
```

GPUStack Worker 同样适用。使用本地 Worker token 进行身份认证（默认路径为 `/var/lib/gpustack/worker_token`）：
```bash
curl -X PUT http://localhost:10150/debug/log_level \
    -H "Authorization: Bearer $(cat /var/lib/gpustack/worker_token)" \
    -d "debug"
```

可用的日志级别为：`trace`、`debug`、`info`、`warning`、`error`、`critical`。

## 重置管理员密码 { #reset-admin-password }

如果忘记管理员密码，可在 **Server 容器**内执行以下命令重置：
```bash
gpustack reset-admin-password
```

如果启动 GPUStack 时通过 `--port` 修改了默认端口，请使用 `--server-url` 参数指定 GPUStack URL。此命令必须在 Server 本机运行，并通过 `localhost` 访问：
```bash
gpustack reset-admin-password --server-url http://localhost:9090
```

## 协助诊断加速器检测 { #assist-in-accelerators-detection-diagnosis }

按照[安装指南](./installation/requirements.md)成功部署 GPUStack Worker 后，\
如果 Worker 未能检测到设备，\
请进入相应 Worker 容器执行以下命令，并将结果反馈给 [GPUStack](https://github.com/gpustack/gpustack/issues)。
```bash
time GPUSTACK_RUNTIME_LOG_LEVEL=debug GPUSTACK_RUNTIME_LOG_EXCEPTION=1 gpustack-runtime detect --format json
```

## 协助诊断模型部署 { #assist-in-model-deployment-diagnosis }

如果部署模型后遇到问题，
请进入相应 Worker 容器执行以下命令，并将结果反馈给 [GPUStack](https://github.com/gpustack/gpustack/issues)。
```bash
gpustack-runtime inspect <model instance name>
```

## 隧道 Worker 在同一地址重新注册后一直不可达 { #tunnel-worker-stays-unreachable-after-re-registering-on-the-same-address }

处于[隧道代理模式](user-guide/cluster-management.md#tunnel-mode-worker-behind-a-firewall-or-nat)的 worker 被移除后，在同一台机器上以相同的 `--worker-ip` 重新注册，会显示 `Not Ready` 并附带以下消息：

```text
Server cannot access the worker's health check endpoint at http://<advertise_address>:<port>/healthz.
Please verify the port requirements in the documentation
```

心跳仍然正常，worker 会一直处于该状态，直到 server 重启。

server 日志每隔几秒会在 `gpustack.websocket_proxy.message_server` logger 上给出原因：

```text
[Server] Rejecting client <worker-uuid> claiming CIDRs owned by another client: <ip>/32 (owner <other-worker-uuid>)
```

每个地址同一时间只能由一条隧道提供服务。前一个 worker 仍持有 `<ip>` 的声明：要么它的记录被删除时进程仍在运行，要么它的隧道处于半开状态（在 NAT 后被断开而 server 没有察觉），从未报告断开。`owner` id 是持有该声明的 worker 的 `worker_uuid`；在多 server 集群中，请在该 worker 所连接的 server 上执行下一步。

1. 通过 `worker_uuid` 找到持有者。如果它仍在列表中，请在 UI 中移除它。移除 worker 会在每台 server 上释放其隧道，并在其进程仍在运行时关闭该进程的隧道。
2. 如果持有者已不在列表中，说明它的隧道处于半开状态。具备隧道存活检查的 server 会在隧道静默超过读取超时后回收它；否则请重启 server。
3. 被拒绝的 worker 会自行重连并变为 `Ready`。无需重启 worker。

其他原因的拒绝会以不同的措辞记录，含义也不同：

```text
[Server] Rejecting client <worker-uuid> with invalid claims: [...]
[Server] Rejecting client <worker-uuid> claiming CIDRs outside its addresses: [...]
[Server] Rejecting client <worker-uuid>: its worker is no longer registered
```

前两种是 worker 宣告了它无权提供服务的地址或 socket 路径，通常指向错误的 `--worker-ip` 或被修改过的客户端。第三种是记录已被删除的 worker：它的进程会不断重连并被拒绝，直到重新注册。

早于这些消息的版本把以上所有情况都记录为 `Rejecting client <worker-uuid> with out-of-policy claims: [...]`，且不指明持有者。在这种情况下，重启 server 以清除过期声明，或使用不同的 `--worker-ip` 重新注册 worker。

## 无法保存 Kubernetes 集群设置 { #kubernetes-cluster-settings-cannot-be-saved }

编辑 `Kubernetes` 集群的任何字段都会失败，并提示：

```text
The first k8s_options.volumeMounts entry is reserved for the gpustack data dir (/var/lib/gpustack) and is required. Send back the entry the cluster already carries, or omit k8s_options entirely to leave the stored options unchanged.
```

Kubernetes 集群的第一个 `volumeMounts` 条目是保留的 gpustack 数据目录，提交的每个 `k8s_options` 都必须携带它——参见 [Volume Mounts](user-guide/cluster-management.md#kubernetes-cluster-options)。该集群没有保存这样的条目，因此没有可回传的内容：`GET /v2/clusters/<id>` 要么在响应中完全省略 `k8s_options`，要么返回不含 `volumeMounts` 的 `k8s_options`。设置表单每次保存都会附带一个 `k8s_options` 对象，因此任何编辑都会被拒绝；只有完全不带 `k8s_options` 的 `PUT` 才会被接受。

受影响的是默认集群由服务端自身创建为 Kubernetes 集群（Helm chart 会设置 `GPUSTACK_DEFAULT_CLUSTER_KUBERNETES=true`）、且早于在启动时写入该条目的版本的安装。修复旧集群的回填在默认集群创建之前运行，因此从未见过这一行，而且一旦被标记就不会再次运行——空选项在升级后依然存在。服务本身不受影响：Worker 清单仍会渲染出数据目录，由 chart 管理的 Worker 则从 chart 获取卷。被阻塞的只是保存设置。

通过 API 修复已保存的行。请先读取集群：`PUT` 会整体替换 `k8s_options`，因此它携带的其他键（`namespace`、`gpuInstanceOptions` 等）必须先合并进请求体，并且 `name` 必须与集群当前名称一致。

```bash
# Read the cluster.
curl -s http://<server>/v2/clusters/<id> \
  -H "Authorization: Bearer <YOUR_API_KEY>"

# Send it back with the reserved entry in the first slot.
curl -X PUT http://<server>/v2/clusters/<id> \
  -H "Authorization: Bearer <YOUR_API_KEY>" -H "Content-Type: application/json" \
  -d '{
    "name": "<current cluster name>",
    "k8s_options": {
      "volumeMounts": [{
        "name": "gpustack-data-dir",
        "mountPath": "/var/lib/gpustack",
        "readOnly": false,
        "volumeSource": {"hostPath": {"path": "/var/lib/gpustack", "type": "DirectoryOrCreate"}}
      }]
    }
  }'
```

校验拒绝的是*空的* `volumeMounts`；它并不要求该条目已存在于存储中，因此该请求会把它写入。此后 `GET` 会返回该条目，设置表单的往返可以通过校验，保存恢复正常——无需重启。由写入该条目的版本创建的集群不会出现这种状态。

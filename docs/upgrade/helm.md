# Upgrade via Helm

You can upgrade a Kubernetes-based GPUStack installation with `helm upgrade`.

The following upgrade instructions apply only to GPUStack v2.2.0 and later, which is the first version deployable via Helm.

!!! note

    Deploying and upgrading GPUStack on Kubernetes with Higress is currently considered **experimental**.

!!! warning

    **Backup First:** Before proceeding with an upgrade, it’s strongly recommended to back up your database.

    If you use the bundled embedded PostgreSQL database, its data lives in the server's PVC (named `gpustack-data-dir-<release-name>-server-0`, e.g. `gpustack-data-dir-gpustack-server-server-0` for the default `gpustack-server` release), which is mounted inside the server pod at `/var/lib/gpustack`; the embedded PostgreSQL data directory lives under that mount at `postgresql/data`. Back it up before upgrading.

    If you use an external database (`server.externalDatabaseURL`), follow your database provider's backup procedure instead.

!!! note

    Back up the Helm values and the Secret containing `GPUSTACK_SYSTEM_SETTINGS_KEY` separately from the database.

    If the current version supports Settings, first run `helm upgrade` with the current chart version, the existing values and [`--set-string server.environmentConfig.GPUSTACK_SYSTEM_SETTINGS_READ_ONLY=true`](../environment-variables.md#authentication-security). Wait for all Server Pods to restart in read-only mode before upgrading the version.

    Keep the same key and deployment options across replicas. If a deployment option would override an unsuspended settings group, the new replica stops before becoming ready. Revert the conflicting option and retry. Keep the flag enabled throughout the upgrade. Once all Servers are upgraded, update the UI, set the flag to `false` and wait for the Server rollout to finish.

    Before rolling back to a version that only supports a Loki query URL, clear the query credential in the current UI while writes are enabled. For versions without Settings, restore the required integrations in the deployment before rollback.

!!! note "Verify gateway plugins after upgrading an external Higress"

    This applies when an external Higress gateway fetches plugin modules from GPUStack servers over HTTP. During a rolling upgrade, if a fetch fails while old servers are still running, the gateway keeps the previous plugin until a new `WasmPlugin` spec update is pushed. Upgraded servers automatically verify the HTTP endpoints and write `spec.sha256` on each managed `WasmPlugin` once the rollout stabilizes.

    Any single `WasmPlugin` in the gateway namespace that cannot be fetched — including a third-party or custom `WasmPlugin` — holds back updates for all plugins in Higress, so every `WasmPlugin` in the gateway namespace must be fetchable.

    To compare the plugin digests currently loaded in Envoy (`15000/config_dump`, `EcdsConfigDump`) against the bundled digests on an upgraded server, run the first command from a workstation that has `python3` (the gateway image does not include `python3`, and `127.0.0.1:15000` is local to the gateway pod), and run the second command against an upgraded server pod. Resource names differ from manifest names (for example, `gpustack-llm-ext-auth` vs `gpustack-ext-auth`, and `gpustack-model-mapper` vs `gpustack-lb`), so compare the SHA-256 digests:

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

    If the gateway keeps the previous plugin after all old servers have stopped, confirm that no old server is still running and that every `WasmPlugin` in the gateway namespace is fetchable, then patch `spec.sha256` on the affected `WasmPlugin` to the server's bundled digest (or restart the gateway pod).

## Trace Storage on Helm Upgrades

With built-in Tempo, reserve TCP port `30082` in each Server Pod for Worker trace uploads. A conflict prevents Server startup. To use a different internal port, set `server.environmentConfig.GPUSTACK_TRACE_INGEST_PORT` in your values file before upgrading. To disable tracing, set `tracing.enabled=false`.

Built-in Tempo runs in a separate workload. When upgrading a release where Tempo ran in a Server Pod, the new Tempo workload uses its own volume. Helm leaves the old `<data_dir>/tempo` files in the Server data volume. Back up those files separately if you need to retain historical traces.

By default, the new Tempo Pod uses an `emptyDir` and starts with empty trace storage on every Pod replacement. To keep traces across later Pod replacements, set `tracing.tempo.existingClaim` to an existing PVC before upgrading. See [Configure Helm](../user-guide/observability.md#configure-helm).

## Upgrade the Release

If you set `tracing.tempo.queryTLSSecretName` for built-in Tempo, update that Secret before upgrading. Set `tls.crt` and `tls.key` to the same values as `client.crt` and `client.key`, respectively. The bundled Higress uses these aliases to authenticate to Tempo.

Always pin the target version with `--version <chart-version>` so the upgrade lands on a known, reproducible release (the chart version matches the GPUStack release, e.g. `2.2.0`), and reuse the values you supplied at install time by passing the same `-f values.yaml` (and/or `--set`) flags you used originally, or `--reuse-values` to keep the previously applied values. The release name depends on the documentation you followed at install time — older instructions used `gpustack`, current ones use `gpustack-server` — so the snippet below derives it from the `meta.helm.sh/release-name` annotations on the namespace's StatefulSets (worker-only releases registered through GPUStack clusters own no StatefulSet and are excluded by the pattern) and only runs the upgrade when exactly one matching release is found:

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

    If you omit `--version`, Helm resolves the newest stable chart version automatically. Avoid this for upgrades: you cannot control which version you land on. Always specify `--version` to target a specific release.

## Server and Worker Ordering

The GPUStack server is deployed as a `StatefulSet` and chart-managed workers as `DaemonSet`s, so both are rolled to the new image as part of the release upgrade. Because the server and workers belong to the **same release**, the "server first, then workers" ordering cannot be enforced by a single `helm upgrade`. If strict ordering matters in your environment, wait for the server pod to become ready before allowing the worker pods to roll:

```bash
kubectl rollout status statefulset/${RELEASE_NAME}-server -n gpustack-system
```

Workers that were registered outside the chart through GPUStack clusters (for example, Docker or Kubernetes clusters added through the UI) are not managed by this Helm release and must be upgraded following the [Upgrade a Cluster Deployment](cluster.md) steps.

# Upgrade via Docker

You can upgrade a Docker-based GPUStack installation by pulling a newer image and recreating the containers.

The following upgrade instructions apply only to GPUStack v2.0 and later.

For installations prior to v0.7, please refer to the [migration guide](../migration.md).

!!! note

    1. When upgrading, upgrade the GPUStack server first, then upgrade the workers.

    2. Please **DO NOT** upgrade from/to the main(dev) version or a release candidate(rc) version, as they may contain breaking changes. Use a fresh installation if you want to try the main or rc versions.

!!! warning

    **Backup First:** Before proceeding with an upgrade, it’s strongly recommended to back up your database.

    For default installations that use the embedded PostgreSQL database, stop the GPUStack server and create a backup of the PostgreSQL database directory located inside the container at:

    ```
    /var/lib/gpustack/postgresql/data
    ```

    If you use an external database, follow your database provider's backup procedure instead.

!!! note "Verify gateway plugins after upgrading an external Higress"

    This applies when an external Higress gateway fetches plugin modules from GPUStack servers over HTTP. During a rolling upgrade, if a fetch fails while old servers are still running, the gateway keeps the previous plugin until a new `WasmPlugin` spec update is pushed. Upgraded servers automatically verify the HTTP endpoints and write `spec.sha256` on each managed `WasmPlugin` once the rollout stabilizes.

    Any single `WasmPlugin` in the gateway namespace that cannot be fetched — including a third-party or custom `WasmPlugin` — holds back updates for all plugins in Higress, so every `WasmPlugin` in the gateway namespace must be fetchable.

    To compare the plugin digests currently loaded in Envoy (`15000/config_dump`, `EcdsConfigDump`) against the bundled digests on an upgraded server, run the first command from a host that has `python3` (the gateway image does not include `python3`, and `127.0.0.1:15000` is local to the gateway container), and run the second command against an upgraded server container. Resource names differ from manifest names (for example, `gpustack-llm-ext-auth` vs `gpustack-ext-auth`, and `gpustack-model-mapper` vs `gpustack-lb`), so compare the SHA-256 digests:

    ```bash
    docker exec <gateway-container> curl -sS http://127.0.0.1:15000/config_dump | python3 -c '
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
    docker exec <gpustack-server-container> python3 -c '
    from gpustack.gateway.plugins import supported_plugins
    for p in supported_plugins:
        print(p.name, p.version, p.get_local_sha256())
    '
    ```

    If the gateway keeps the previous plugin after all old servers have stopped, confirm that no old server is still running and that every `WasmPlugin` in the gateway namespace is fetchable, then patch `spec.sha256` on the affected `WasmPlugin` to the server's bundled digest (or restart the gateway container).

Upgrade the **server** first, then upgrade the **workers**. The server is upgraded by pulling a new image (either a specific version tag or the `latest` tag), removing the old container, and starting a new one with the updated image using the **same arguments and volumes** as before.

!!! note

    Back up the deployment configuration and `GPUSTACK_SYSTEM_SETTINGS_KEY` separately from the database. If Docker generated the key, preserve `<data_dir>/system_settings_key` on the data volume.

    During a rolling upgrade, set [`GPUSTACK_SYSTEM_SETTINGS_READ_ONLY=true`](../environment-variables.md#authentication-security) on all Servers that support Settings. Keep the same key and deployment options across replicas. If a deployment option would override an unsuspended settings group, the new replica stops before becoming ready. Revert the conflicting option and retry. Upgrade all Servers before updating the UI and lifting the freeze.

    Before rolling back to a version that only supports a Loki query URL, clear the query credential in the current UI while writes are enabled. For versions without Settings, restore the required integrations in the deployment before rollback.

## Upgrade the Server

With the embedded gateway and built-in Tempo, the Server needs TCP port `30082` on loopback for Worker trace uploads. If another process is listening there, the Server refuses to start to protect Worker credentials. In that case, set `GPUSTACK_TRACE_INGEST_PORT` to a free port or set `GPUSTACK_DISABLE_TRACING=true` to disable managed tracing. Do not publish the receiver port.

```bash
docker pull gpustack/gpustack:latest  # or: docker pull gpustack/gpustack:vx.y.z

docker stop -t 60 gpustack
docker rm gpustack

docker run -d --name gpustack \
  --stop-timeout 60 \
  ... \
  gpustack/gpustack:latest
  ...
```

Existing containers created without `--stop-timeout 60` do not inherit the 60-second stop timeout automatically; pass `docker stop -t 60` when stopping them and include `--stop-timeout 60` when recreating the container.

## Upgrade the Workers

After the server is up and running with the new version, upgrade the workers in each cluster. See [Upgrade a Cluster Deployment](cluster.md) for the Docker, Kubernetes, and cloud cluster procedures.

SGLang deployments using DP Attention may have incomplete port reservations from an older version. After upgrading all participating workers, use **Restart Model** on the deployment or redeploy it to create new instances with complete reservations. Restarting an engine process or worker alone preserves the existing instance's ports.

For custom `run_command` templates, declare DP Attention options in the model or role's `backend_parameters` so port planning can reserve the required range before launch. The worker checks the rendered command and reports insufficient reservations without changing published ports.

## Upgrade via Docker Compose

If you deployed with Docker Compose from a cloned repository, check out the new release tag and recreate the containers with the updated image:

```bash
cd gpustack

# Fetch the tags and check out the target stable release
git fetch --tags
git checkout <new-tag>   # e.g. vx.y.z

cd docker-compose

# Pull the new image and recreate the containers
sudo docker compose -f docker-compose.server.yaml pull
sudo docker compose -f docker-compose.server.yaml up -d
```

!!! note

    The bundled `docker-compose.server.yaml` configures `stop_grace_period: 60s` on the GPUStack server service so embedded services have enough time to shut down cleanly; custom Docker Compose files should set `stop_grace_period: 60s` as well, and standalone `docker run` deployments should pass `--stop-timeout 60`. Inside the container, the embedded PostgreSQL service is capped by an s6 `timeout-kill` limit of `40s`, so raising `--stop-timeout`, `docker stop -t`, or `stop_grace_period` alone does not extend that 40-second PostgreSQL shutdown limit.

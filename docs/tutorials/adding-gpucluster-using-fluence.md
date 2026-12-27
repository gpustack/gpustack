# Adding a GPU Cluster Using Fluence

When creating a cluster, GPUStack can use the [Fluence](https://fluence.ai) GPU cloud to create workers and add them to the GPUStack cluster. Workers are Fluence GPU VMs, rented by the hour from the offers in its catalog.

## Preparation

You need a Fluence API key with the `gpu:read` and `gpu:write` scopes. GPUStack sends it in the `X-API-KEY` header and does not log it.

When starting the GPUStack Server, specify the `--server-external-url` parameter. Fluence VMs reach the server through this address to register and to keep their tunnel open, so it must be reachable from them. If your server is running behind a proxy, set the proxy address here.

## Create Fluence Cluster

### Create Cloud Credential

Create a `Fluence` cloud credential on the `Cloud Credentials` page. The `API Key` is the only field to fill in.

### Create Cluster with Cloud Credential

On the cluster creation page, select `Fluence` as the `Cloud Provider`, enter a name, select the cloud credential you just created, and configure the `GPUStack Server URL`. Fluence has no regions to pick: the location comes with the offer you choose for the worker pool.

### Create Worker Pool

Fill in the `Name`, `Replicas`, and `Batch Size` as needed.

The `Instance Type` is a Fluence offer id. Offers are listed by the public catalog endpoint, which needs no API key:

```bash
curl "https://api.fluence.dev/v3/gpu/offers?workload=vm"
```

Each offer shows its GPU model and count, location, hourly price, and the OS images it can boot. Pick an offer whose `capabilities.startupScript` is `true`: GPUStack uses the startup script to start the worker, and an offer without it is rejected before anything is rented.

The `OS Image` is one of the offer's `osImages`. Leave it empty for the offer's default, which GPUStack takes to be an Ubuntu image with CUDA and Docker.

The worker setup installs with `apt`, so only Ubuntu and Debian images work, and GPUStack rejects any other (AlmaLinux, for example) before renting anything. What an image already ships decides what the first boot does:

| Image name contains | First boot |
| --- | --- |
| `cuda` | Uses the NVIDIA driver that ships with the image and points Docker at the NVIDIA runtime. |
| no `cuda` (for example `debian-12`) | Installs the NVIDIA driver and toolkit, then reboots, which adds several minutes. |

Every image keeps the Docker it already ships. GPUStack installs `docker.io` only when there is none.

Labels are supported, up to 16 per instance. Volumes are not supported yet.

Click `Save` if all set.

## Waiting for Workers to be Provisioned

After saving the cluster, navigate to the `Workers` page to view the provisioning progress of Fluence workers. The process includes several steps:

1. Generate an SSH key. Fluence takes the public key by value in the create request, so nothing is registered with the provider.
2. Create the instance. Creation is asynchronous: Fluence accepts the request and the instance moves from `pending` and `provisioning` to `running`.
3. Wait for the instance to start.
4. Wait for its connection details to be assigned.
5. The worker enters the `Initialized` status and waits for the worker container to start and connect to the server.

Once the worker reaches the `Ready` status, you can deploy models on it.

The startup script is the worker's cloud-config rendered as a shell script, because Fluence runs a plain script (starting with `#!`) once, as root, on first boot. Its output is written to `/var/log/gpustack-bootstrap.log` on the instance.

## Connecting to a Worker over SSH

Use `View SSH Access` in the worker's operations menu to get the `Host`, `Port` and `Connection Command` that reach the instance. The listed IP is the host Fluence reports for the instance.

The cluster uses the `tunnel` proxy mode by default, so workers serve inference through the server's WebSocket tunnel and do not need to be reachable inbound. Leave it as it is unless your network routes to the instances directly.

## Retrying a Failed Worker

Fluence binds each idempotency key to its instance for good, even after that instance fails. GPUStack sends a new key for every creation attempt of a worker, so to retry a failed worker, delete it and let the pool create a replacement.

If a create request fails in a way that leaves it unclear whether Fluence accepted it, such as a dropped connection, GPUStack looks the instance up by its idempotency key before doing anything else, so a retry does not rent a second instance. The lookup is repeated for about 20 seconds, and the idempotency key is written to the server log if it never settles. In that case an instance may exist under the key, so check your Fluence console before recreating the worker.

## Safely Scale Down Fluence Workers

When a Fluence worker is no longer needed, follow these steps to end the instance and stop its billing:

- Adjust the replica count of the worker pool to match the number of workers you want to delete. Note that workers are not deleted automatically in this step.
- Ensure that no model instances are deployed on the workers you intend to delete.
- Delete the workers as needed. The corresponding instances will be ended accordingly.

## Troubleshooting

**The worker stays in `Initialized` and never becomes `Ready`.** The instance booted but the worker container did not start. Connect over SSH and check:

```bash
sudo tail -n 100 /var/log/gpustack-bootstrap.log
docker ps -a
```

**The worker is `Ready` but reports no GPUs.** Docker is not using the NVIDIA runtime:

```bash
nvidia-smi
which nvidia-ctk
docker info | grep -i runtime
```

**The create request is rejected with `no_offer_matches` or `offer_out_of_stock`.** The offer is no longer available. Pick another offer from the catalog and update the worker pool's `Instance Type`.

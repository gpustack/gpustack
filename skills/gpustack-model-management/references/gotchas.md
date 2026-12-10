# Gotchas

Behavior that commonly trips up agents driving GPUStack through its API.

## Approval and unknown outcomes

GET queries and read-only `POST /v2/model-evaluations` may run before write confirmation. For every
other POST, PUT or DELETE, and for benchmark stop via PATCH, show the exact target and parameter
or config change. Include any restart, interruption, GPU allocation or benchmark load, then wait for
explicit approval. Cover each step of a batch, including any restart and inference check, in the
approval. If the target or diff has changed since confirmation, present the new proposal.

A timeout can occur after the server accepted a write. Look for the created model, route or benchmark
by name in the correct organization. For updates and rollback, check the current config and revision
history. For restart, compare instance IDs and inspect `restarting_since`. For benchmark creation or
stop, inspect the run identity and state. Resolve the actual outcome before considering another
mutation. Never blindly retry a create, restart, rollback or benchmark mutation.

The [audit headers](api.md) help correlate logs from instrumented management handlers. They are
supplied by the client. Authentication and authorization are decided by the server, and a matching
correlation ID does not deduplicate requests or prove user approval.

## A server without a worker has no cluster

A server started without `--enable-worker` and without a registration token has no cluster, so
`/v2/clusters` is empty. That is the normal starting state, not a permission problem. Create a cluster,
then register a worker before deploying.

## Always send `cluster_id` on create

`cluster_id` is optional in the shared schema, but the create handler rejects a missing value with
`400`. Pick the owned cluster before evaluating and creating the model.

## Organization keys see clusters they cannot deploy to

A key created inside an organization also sees clusters shared with that organization, including the
default organization's clusters. Deploying to one of those returns
`403 The selected cluster does not belong to the current organization`. Use `GET /v2/clusters?mine=true`
to list the clusters the organization owns.

## The model row lags; read the instances

The response to a PUT still shows the model's previous `state`, and the model row reports `running` as
soon as one replica is ready. Decide whether a deploy, scale or restart worked from
`/v2/model-instances?model_id=ID`: the number of instances in `running` should equal `replicas`. For a
model with `roles`, `replicas` is only an on/off switch: after a start or scale, check that each role's
`ready` equals its `desired` in `role_status` and that the model's `state` is `running`; after a stop,
check that no instances remain.

A `202` restart with an empty `deleted_instances` list can still be waiting for old workloads to
stop. Watch the returned `observe_url` and verify readiness after `restarting_since` clears. That
field can clear before all replicas are ready. If replacement instances report `error`, check
`state_message` and bounded logs even when the restart marker remains set. For PD, compare old and
new groups and confirm every role is ready before testing inference.

## Send a sparse model PUT

Read `GET /v2/models/{id}` before proposing a change. For `PUT /v2/models/{id}`, send the required
identity fields and the approved changes only. Replaying the entire GET response can overwrite
unrelated edits. For example, to scale a standard deployment without an enabled schedule, send
`{"name":"demo","source":"huggingface","huggingface_repo_id":"Qwen/Qwen3-8B","replicas":2}`
with the actual model identity. Omit `scaling_schedule` unless changing it.

For configuration and metadata edits, set `X-GPUStack-Expected-Updated-At` to the exact `updated_at`
value reviewed with the user. For standard replica-only scaling or restart, use the reviewed
`configuration_fingerprint` in `X-GPUStack-Expected-Configuration-Fingerprint` so runtime status
changes alone do not invalidate the proposal. The fingerprint does not cover all metadata, such as
the description. If a precondition fails with `409`, read the latest configuration, recompute the
diff and request approval again. Do not simply replace the header and retry.

Omitting `distributed_inference_across_workers` preserves its stored value when the backend stays
the same. Sending `null` for this flag or switching to a different backend while omitting it selects
the effective backend family's default (`true` for vLLM, SGLang and MindIE, `false` otherwise).
Send a boolean to explicitly choose the setting.

## A PUT does not restart running instances

Changing `run_command`, `backend_parameters`, `env` or the image saves the new configuration, but running
instances keep the old one. An approved whole-model restart applies it. For a group with a saved
configuration change, `stale: true` signals that members still run the earlier configuration.
Restart the whole model, or stop and wait for all instances to disappear before starting it again
with approval. Restarting one member can be rejected while the group is stale.

## A scaling schedule owns `replicas`

With `scaling_schedule.enabled: true`, changing `replicas` alone returns
`400 Disable scheduled scaling before manually changing replicas.`, and a PUT that includes the schedule
has its `replicas` replaced by the schedule's current value. A sent `scaling_schedule` replaces the
stored one, and its fields default to disabled with no rules, so send the whole object from GET with
only `paused` or `enabled` changed: `paused: true` to stop the model, or `enabled: false` with new
`replicas` to scale by hand.

## A stopped model shows `pending`

With `replicas: 0` the model row reports `state: pending` and there are no instances. That is the stopped
state, not a stuck deploy.

## Route target changes replace the whole set

Both `PUT /v2/model-routes/{id}` with `targets` and `POST /v2/model-routes/{id}/add-targets` make the list
you send the route's complete target set. Existing targets you leave out are deleted, and an entry without
an `id` creates a new target even for a model that is already on the route. `add-targets` takes a bare
JSON list (`[{"model_id": 1}]`, not `{"targets": [...]}`). List the current targets first, reading every
page of `/v2/model-route-targets` (100 per page by default), and send back the ones to keep with their
`id`.

## Routes you create outlive the model

Deleting a model removes the route created by `enable_model_route` (its `created_model_id` is the model's
id) unless other targets still use it. A route created with `POST /v2/model-routes` has no
`created_model_id` key at all and is kept. If it served only this model it is left with no targets and
answers `503 No running instances available`; delete it explicitly. If other targets remain it keeps
serving them, so check its targets before deleting it.

## Deletes reach the gateway a few seconds late

Right after a model is deleted, its route can still answer requests for a few seconds even though the
instances are gone and `/v1/models` no longer lists it. Retry before deciding a delete did not work.

## No route, no `/v1`

A running model without a route answers `404 Model not found` on `/v1`. Add a route with
`POST /v2/model-routes`; there is no need to recreate the model. A route created this way has empty
`categories`, unlike one created by `enable_model_route`.

## The model name must be a valid route name

With `enable_model_route: true`, the model name is also the route name: it starts with a letter, ends
with a letter or digit, and contains only letters, digits, `_`, `-`, `.` and `:`. An invalid one, such as
a purely numeric name, is rejected with `422` before the model is created.

## Custom backends report their own model name

An OpenAI-compatible server started by a `Custom` backend returns whatever model name it chooses; llama.cpp
returns the GGUF file path. Pass the GPUStack name in `run_command` (for llama.cpp,
`--alias {{model_name}}`) so the `model` field in responses matches the route name.

## Failed instances retry on their own

With `restart_on_error` (the default), an instance in `error` is restarted with growing back-off (roughly
doubling, at most 5 minutes apart) and its `restart_count` goes up. A configuration error will not fix
itself: read the instance log and correct the model instead of waiting.

## A listed catalog spec may not run on your cluster

`/v2/model-sets/{id}/specs?cluster_id=N` can return specs the cluster cannot run, such as a vLLM spec on
a cluster with no GPUs. Only `POST /v2/model-evaluations` tells you: check `compatible`, and read
`scheduling_messages` for the reason (for example `No backend versions are available for CPU device`).

## Some backend flags belong to GPUStack

GPUStack assigns the port, API key and served model name. Built-in backends reject `--port`, `--api-key`
and `--served-model-name` in `backend_parameters` (`400 Setting the port using --port is not supported`);
`Custom` backends are not checked, so leave them out of a custom `run_command` too and use the
`{{port}}` and `{{model_name}}` placeholders instead.

## Key scope and organization role

Use the existing `management` or `*` scopes for `/v2` and `inference` or `*` for `/v1`. An
`inference`-only key gets `403` on `/v2`. Managing models, instances and routes also needs the key's
user to be an organization owner or platform admin. A scope check and an organization role check
can both produce `403`. On `/v1`, a route hidden by its access policy or key allowlist can also return
`404`. Check access and target readiness before changing permissions.

## Logs and metrics can have gaps

A log tail can miss an earlier startup error. Check the instance, worker, role and restart that the
excerpt belongs to. Treat unavailable previous logs or a truncated excerpt as missing evidence.
Likewise, check the monitoring interval, retention and metric coverage before inferring that a GPU
was idle or that the deployment had no latency.

## Successful benchmark creation starts a run

Create returns a record before it produces results. Poll for completion and verify sample counts
before comparing it with the baseline. A stopped run can retain partial results. A shared route can
serve other targets during a benchmark, and a repeated synthetic dataset can benefit from a warm
prefix cache. Confirm the actual target and match cache conditions before attributing a measurement
to a config change.

## Rollback saves deployment configuration

Review the chosen revision and current config before approval, including replica and scaling changes.
After rollback, check the saved config and whether the instances are still serving the previous
settings. Apply the restored settings through an approved restart or stop/start when needed, then
verify readiness and rerun an approved check under the baseline conditions.

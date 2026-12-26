# Model Route Management

GPUStack provides model route management capabilities. Through model routes, you can implement model aliases, traffic distribution, disaster recovery, and unified entry for both public and private models.

## Create Route

1. Go to `Routes` page.
2. Click `Add Route`.
3. Fill the route `Name` as the serving model name.
4. Select one or more `Route Targets`.
5. Click the `Save` button.

## Manage Route Targets

1. Go to `Routes` page.
2. Unfold the model route you want to manage targets for.
3. Click the `Delete` button in `Operations` column for the target you don't want to keep.
4. Click the `Edit` button in the `Operations` column. On the edit route page, add or remove targets for the model route, or adjust the traffic weight for the targets.
5. On the edit route page, select or clear the fallback route target for this route.

## Load Balancing

When a model route has multiple targets, GPUStack's gateway-side LB plugin decides which target serves each request. The routing behavior is derived from the route's configuration: the target weights and the enabled policy plugins (Session Affinity, Least Inflight Request, Decision Service Routing) together determine the `Route By` mode shown on the route.

### Route By

The `Route By` column on the route list shows how requests are distributed across the route's targets. It is derived from the configuration — the target weights and the enabled policy plugins — computed by GPUStack on every route change, never client input.

| Route By | Configuration shape | Routing behavior |
| --- | --- | --- |
| `Target Weight` | Every target has a weight greater than 0 | Split traffic across targets by weight; every target must have a weight greater than 0 |
| `Policy` | No weights, at least one policy plugin (Session Affinity, Least Inflight Request, Decision Service Routing) enabled on the route | Targets are picked by the enabled policy plugins |
| *(round-robin)* | No target has a weight and no policy enabled | Round-robin across targets |

Notes:

- Weights and policies are mutually exclusive: every target must carry a weight, or none of them may. A mixed configuration makes the route unavailable — set every target weight to greater than 0, or all to 0.
- Fallback targets never count as candidates; their weight is ignored by the mode derivation.
- The mode describes the configuration's shape, not live instance health — an all-weighted route stays `Target Weight` while its instances are down.

### Policy Plugins

Policy plugins participate in `Policy` routing: each one returns a score for every target, and the gateway picks the target with the best weighted sum. Each plugin's `Weight` (a positive number, fractional allowed) dials how much it counts in the sum; leaving it unset uses the plugin's built-in default.

#### Session Affinity

Route requests of the same session to the same target, keeping prompt caches warm. Sessions are identified by an ordered key chain.

- `Session Keys (Ordered, First Match Wins)` — ordered chain of key sources; the first one that yields a value wins. Each entry is either a request `Header` (e.g. `session-id`) or a `Body Key` (e.g. `prompt_cache_key`). At least one session key is required when session affinity is enabled.

By default, the gateway checks body keys only on paths ending in `/responses` or `/messages`. On `/v1/chat/completions`, `prompt_cache_key` alone cannot keep a session on the same target. Send the same `session-id` header with every request in the session. The default key chain already includes this header. If your custom chain lacks it, add `session-id` as a `Header`.

If your client can only send `prompt_cache_key`, set `enableOnPathSuffix` to `["/responses", "/messages", "/v1/chat/completions"]` under `plugins["session-affinity"]` in the route API payload. This keeps the default suffixes and adds chat completions. The section replaces the stored configuration, so send the full section with your `sessionKeys` and make sure the chain includes `prompt_cache_key` as a `Body Key`. The gateway buffers a copy of the request body when it checks a body key.

#### Least Inflight Request

Score targets by their number of inflight requests and prefer routing requests to the target with the fewest inflight requests.

When Session Affinity and Least Inflight Request are both enabled, session affinity rewards the sticky owner while least inflight request rewards the idle target. A session migrates away from its owner only when the least inflight request plugin's vote gap exceeds affinity's — at the default weights this happens easily on 2–3 target routes and never on routes with 5 or more targets. Tune the plugins' `Weight` to shift that balance; see [Routing with LB Policies](../tutorials/routing-with-lb-policies.md) for the numbers and worked examples.

#### Decision Service Routing

Score targets by task difficulty: each request is sent (truncated) with a model-selection question to a Jev-compatible decision service — an external `TypeSafe Decision Service (Jev)` provider on the `Model` - `Provider` page, or a locally deployed decision model (see [Using Decision Models](../using-models/using-decision-models.md)) — whose answer becomes a weighted vote. Decision failures, timeouts, or non-2xx responses fall back silently to the other plugins.

Settings:

- `Decision Service` — the decision service source (required): an external TypeSafe provider, or a locally deployed decision model (running deployments in the `decision` category). The two are mutually exclusive — pick exactly one.
- `Decision Model` — the decision engine to ask, derived from the selected source: the picked engine for an external provider (e.g. `jev-latest`, read from the engines cached in the provider), or the deployment's name for a local deployment. If unset or invalid, decision routing is skipped and requests fall back to the other plugins.
- `Instructions` — extra guidance for the model-selection question sent to the decision service.
- `Model Criteria` — model name → capability description: the basis the decision service uses to pick a model. At least one criterion is required; entries can be generated from the route's targets.
- `Weight` — contribution weight in the weighted sum when combined with other policies; unset uses the built-in default (10).

See [Routing with LB Policies](../tutorials/routing-with-lb-policies.md) for an end-to-end example routing between a small and a large model.

### Target Groups

Target groups narrow a route's candidate pool per request before weights or policy plugins apply. Each target carries a `groups` list of group names, and the route's LB plugin config defines those groups under `plugins.lb.groups` as an ordered list of `{name, match}` entries:

- `name` — the selector targets join by; lowercase DNS-label style (`a-z`, `0-9`, `-`, starting with a letter, up to 63 characters), unique on the route.
- `match` — conditions AND-ed together; the first group whose conditions all hold wins, and only the targets listing its name remain candidates. Conditions:
    - `headers[]` — request header `name` with exactly one of `exact` or `prefix`.
    - `context_length` — request body length in bytes within `min` / `max`. A bound that cannot be measured never matches, so the request stays on the full pool.
    - `context_tokens` — the request's **estimated** prompt token count within `min` / `max`: a real tokenizer count of the request text, measured by the gateway's proxy router rather than derived from bytes. Requests the router did not measure match neither bound. Mutually exclusive with `context_length` (the plugin evaluates bytes only and drops the token bounds); needs an LB plugin release that ships the condition and `gpustack-generic-proxy-router` 1.3.0 or later. The router measures by default; there is no gateway setting to turn on.
    - `has_image` — `true` / `false`: whether the request carries image content parts. `false` is a real condition ("this pool has no vision"), not "unset". Needs the same plugin release as `context_tokens`.
    - An empty `match` is a catch-all: every request narrows to the group's members.

`match.model` is not supported and is refused with a 422: a route serves one model name, so a group keyed on the requested model has nothing to match on.

A request that matches no group is served by the full candidate pool, grouped or not. A target can belong to several groups. Fallback targets never take part in groups. On an LB route `fallback_status_codes` only marks a target as a fallback-tier candidate — the codes themselves are not consulted; whatever group matched, the tier is entered only once the main tier is exhausted or its budget is spent (see Re-selection Budget).

Names are resolved when the route is rendered: a target listing a name the route does not define stays on the full pool only, and a definition no target references is dropped (with a warning in the server log). Typical uses are pinning a class of traffic (a tenant header, a long-context request) to specific targets while everything else keeps the weighted split.

### Re-selection Budget

When a dispatch fails with a retryable status, the request re-enters the route so the LB plugin can move it to a different candidate. Two budgets bound this, one per tier:

- `plugins.lb.max_reselections`: how many times the request may be moved to another **main-tier** candidate. Unset means the adaptive default: on a route **without** a fallback tier, the main pool is drained on retryable failures — one re-selection per cluster, so a transient failure (a scale-up that registered an instance before its cluster is live, an endpoint dying mid-rollout) is absorbed by a healthy peer instead of surfacing the 503 to the client; on a route **with** a fallback tier, unset means 0: the first failure goes straight to the tier, which is what configuring it asks for.
- `plugins.lb.fallback_max_reselections`: how many times it may be moved to another **fallback-tier** candidate after the first one. Unset renders 0: the fallback tier's first target is the whole attempt.

They count re-selections, not retries: a cluster is never dispatched twice, so a pool of three clusters stops at three attempts whatever the budget. An explicit `max_reselections: 0` closes main-tier re-selection even on a route without a fallback tier — the first failure reaches the client (or the fallback tier). The two budgets are counted independently -- spending the main budget never decides whether a fallback target is reached. When both are spent the LB plugin answers with its `no_candidate` 503 on the spot, without further redirects.

What counts as retryable depends on the pool. A route without a fallback tier re-enters only on `503` -- the status Envoy produces when the request never reached an engine (cluster not found, connection failure, no healthy upstream). Every other error -- a `400` for an over-long prompt, an engine `500`, a provider `401` or `429` -- reaches the client unchanged after the first attempt. An `503` that comes back from an upstream is not distinguishable from the synthesised one by this matcher, so the pool-draining default is enabled only for pools of GPUStack-managed instances, where a `503` means the engine is unavailable and moving to a healthy peer is the right answer. A provider candidate load-sheds with `503` for real, often with a `Retry-After` hint to honour, so a pool that includes one keeps the opt-in: set `max_reselections` explicitly to drain it. A route with a fallback tier keeps the broader 4xx/5xx trigger, because entering the tier is the answer to those failures too. A single-cluster route installs no redirect policy whatever the budget: there is nowhere to move.

Fallback targets (`fallback_status_codes`) form the fallback tier of the route's LB candidate pool: they take no share of normal traffic and are entered only once the main tier is exhausted or its budget is spent.
## Authorize Route Access

1. Go to `Routes` page.
2. Find the route for which you want to change the authorization setting.
3. Click the `Access Settings` button in the `Operations` column.
4. Change the `Access Scope` as needed.
5. For the `Allowed Users` scope, select the users you want to authorize for this route and click `>` to confirm.
6. Click the `Save` button.

## Edit Route

1. Go to `Routes` page.
2. Find the route you want to edit.
3. Click the `Edit` button in the `Operations` column.
4. Modify name, model category, description and route targets as needed.
5. Click the `Save` button.

## Delete Route

1. Go to `Routes` page.
2. Find the route you want to delete.
3. Click the `Delete` button in the `Operations` column.
4. Confirm the deletion.

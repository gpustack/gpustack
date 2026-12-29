import os

from fastapi import APIRouter, Depends, Request

from gpustack.routes import (
    api_keys,
    artifact_storage,
    assistant,
    auth,
    cache_providers,
    cacerts,
    cache_service_instances,
    cache_services,
    cluster_access,
    config,
    dashboard,
    dashboard_overview,
    debug,
    draft_models,
    gpu_devices,
    gpu_instance_ssh_public_keys,
    gpu_instance_templates,
    inference_backend,
    me_orgs,
    mcp_servers,
    mcp_tools,
    metrics,
    model_evaluations,
    model_files,
    model_instances,
    model_instance_ports,
    model_revisions,
    model_sets,
    organization_members,
    organizations,
    ota_sources,
    pd_modes,
    probes,
    proxy,
    recipes,
    request_priority_classes,
    request_traces,
    skills,
    custom_recipes,
    source_probe,
    system_diagnostics,
    update,
    user_groups,
    users,
    models,
    openai,
    workers,
    usage,
    usage_details,
    usage_requests,
    resource_usage,
    resource_monitoring,
    cloud_credentials,
    worker_pools,
    clusters,
    cluster_topology,
    token,
    benchmarks,
    benchmark_profiles,
    model_provider,
    rerank,
    model_routes,
    grafana,
    prometheus,
    gpu_instance_persistent_volume_types,
    gpu_instance_persistent_volumes,
    gpu_instance_types,
    gpu_instance_type_flavors,
    gpu_instances,
)

from gpustack.api.exceptions import error_responses, openai_api_error_responses
from gpustack.api.auth import (
    get_admin_user,
    get_current_user,
    get_cluster_principal,
    get_worker_principal,
    management_scope,
    inference_scope,
    require_system_route_access,
)
from gpustack.api.tenant import require_org_role
from gpustack.schemas.principals import OrgRole
from gpustack.websocket_proxy.message_server import router as message_server_router
from gpustack.routes.gateway_metrics import router as gateway_metrics_router

from gpustack_higress_plugins.server import router as higress_plugins_router

versioned_prefix = "/v2"

# Worker runtime operations. Membership grants access to
# the endpoint only; its handler remains responsible for resource authorization.
SYSTEM_ROUTES = frozenset(
    {
        ("GET", workers.get_workers),
        ("GET", workers.get_worker),
        ("POST", workers.create_worker),
        ("POST", workers.create_worker_status),
        ("POST", workers.heartbeat),
        ("GET", models.get_models),
        ("GET", models.get_model),
        ("PUT", models.update_model),
        ("GET", model_instances.get_model_instances),
        ("GET", model_instances.get_model_instance),
        ("GET", model_instances.get_pd_execution_config),
        ("GET", model_instances.get_motor_router_launch_config),
        ("POST", model_instances.create_model_instance),
        ("PUT", model_instances.update_model_instance),
        ("PUT", model_instances.report_model_instance_workloads),
        ("POST", model_instances.confirm_model_instance_stop),
        ("DELETE", model_instances.delete_model_instance),
        ("GET", model_instance_ports.availability),
        ("POST", model_instance_ports.reserve),
        ("DELETE", model_instance_ports.release),
        ("GET", model_files.get_model_files),
        ("GET", model_files.get_model_file),
        ("PUT", model_files.update_model_file),
        ("GET", cache_services.get_cache_service),
        ("GET", cache_providers.list_cache_providers),
        ("GET", cache_service_instances.get_cache_service_instances),
        ("GET", cache_service_instances.get_cache_service_instance),
        ("PUT", cache_service_instances.update_cache_service_instance),
        ("GET", benchmarks.get_benchmarks),
        ("GET", benchmarks.get_benchmark),
        ("PATCH", benchmarks.update_benchmark_state),
        ("POST", benchmarks.update_benchmark_metrics),
        ("POST", benchmarks.update_benchmark_results),
        ("GET", inference_backend.get_runner_override_entries),
        ("GET", inference_backend.get_inference_backends),
        ("GET", inference_backend.get_all_inference_backends),
        ("GET", inference_backend.get_inference_backend),
        ("GET", inference_backend.get_inference_backend_by_name),
        ("GET", inference_backend.list_backend_configs),
        ("GET", metrics.get_metrics_config),
        ("GET", metrics.get_default_metrics_config),
        ("POST", request_traces.ingest_worker_traces),
    }
)
# Cluster credentials serve bootstrap and controller Kubernetes operations.
# Proxy handlers must authorize the target cluster before forwarding requests.
CLUSTER_SYSTEM_ROUTES = frozenset(
    {
        ("GET", clusters.get_cluster_manifests),
        ("GET", clusters.cluster_apiserver_proxy),
        ("POST", clusters.cluster_apiserver_proxy),
        ("PUT", clusters.cluster_apiserver_proxy),
        ("PATCH", clusters.cluster_apiserver_proxy),
        ("DELETE", clusters.cluster_apiserver_proxy),
    }
)
_system_route_access = require_system_route_access(
    SYSTEM_ROUTES, cluster_routes=CLUSTER_SYSTEM_ROUTES
)

# Shared runtime routers admit service accounts for worker reads and callbacks.
# Their handlers must enforce the caller's cluster scope on each resource.
_org_owner_only = [Depends(require_org_role(OrgRole.OWNER, allow_system=True))]
# Org-wide provider and routing configuration has no worker callback surface.
_org_management_only = [Depends(require_org_role(OrgRole.OWNER))]

# Toggle for surfacing extended API endpoints in the OpenAPI schema
# and ``/docs``. Endpoints stay mounted regardless — only the public
# docs surface is gated. Off by default; set the env var to a truthy
# value to expose the full surface.
_EXTENDED_API_IN_SCHEMA = os.getenv("GPUSTACK_EXTENDED_API_DOCS", "").lower() in (
    "1",
    "true",
    "yes",
)

api_router = APIRouter(responses=error_responses)
management_router = APIRouter(
    dependencies=[Depends(_system_route_access), Depends(management_scope)]
)
management_router.include_router(
    grafana.router,
    prefix="/grafana",
    dependencies=[Depends(get_admin_user)],
    include_in_schema=False,
)
management_router.include_router(
    prometheus.router,
    prefix="/prometheus",
    dependencies=[Depends(get_admin_user)],
    include_in_schema=False,
)

# authed routes

v1_base_router = APIRouter(dependencies=[Depends(get_current_user)])
# Mount frequent worker polling routes first so Starlette's linear route scan
# matches them before traversing user and management routers.
v1_base_router.include_router(workers.router, prefix="/workers", tags=["Workers"])
v1_base_router.include_router(
    cache_providers.router,
    prefix="/cache-providers",
    tags=["Cache Providers"],
)
v1_base_router.include_router(users.me_router, prefix="/users", tags=["Users"])
v1_base_router.include_router(users.directory_router, tags=["Users"])
v1_base_router.include_router(api_keys.router, prefix="/api-keys", tags=["API Keys"])
v1_base_router.include_router(usage.router, prefix="/usage", tags=["Usage"])
# Per-request audit list over model_usage_details (+ archive). Mounted on the
# authenticated router, but the handler is a door: it refuses anyone who
# cannot see a whole Org's usage — an ordinary user, and a worker / cluster
# service account — since a detail row names the API key behind each call.
v1_base_router.include_router(usage_details.router, prefix="/usage", tags=["Usage"])
# A user's own requests, over the same rows as the audit list. Open to every
# user: the rows are pinned to the caller and the item carries nothing about
# the serving side or anybody else.
v1_base_router.include_router(usage_requests.router, prefix="/usage", tags=["Usage"])
v1_base_router.include_router(resource_usage.router, prefix="/usage", tags=["Usage"])
v1_base_router.include_router(
    me_orgs.router,
    prefix="/users/me",
    tags=["My Organizations"],
    include_in_schema=_EXTENDED_API_IN_SCHEMA,
)
v1_base_router.include_router(
    organization_members.router,
    tags=["Organization Members"],
    include_in_schema=_EXTENDED_API_IN_SCHEMA,
)
v1_base_router.include_router(
    user_groups.router,
    tags=["User Groups"],
    include_in_schema=_EXTENDED_API_IN_SCHEMA,
)
# Reading the request priority classes is for every authenticated caller: a
# grant names one and a recorded request's value is shown as one. Each
# mutating route carries its own platform-admin check.
v1_base_router.include_router(
    request_priority_classes.router,
    prefix="/request-priority-classes",
    tags=["Request Priority Classes"],
)
v1_base_router.include_router(
    metrics.router, prefix="/metrics", include_in_schema=False
)
v1_base_router.include_router(
    model_routes.my_models_router,
    dependencies=[Depends(get_current_user)],
    prefix="/my-models",
    tags=["My Models"],
)
# BYO cluster: clusters / worker-pools live on the user-level router so
# Org members can view visible cluster infrastructure, while mutations
# enforce per-row ownership via assert_cluster_writable and friends
# (platform-only operations like set-default still require is_admin).
# Cloud credentials store provider secrets and bridge directly into cloud
# APIs, so the entire router is restricted to Org owners and platform
# admins via _org_management_only.
v1_base_router.include_router(clusters.router, prefix="/clusters", tags=["Clusters"])
# Same prefix, separate module: the topology preview is read-only and answers a
# question about a declaration that has not been saved, which shares nothing
# with cluster CRUD beyond the id in the path.
v1_base_router.include_router(
    cluster_topology.router, prefix="/clusters", tags=["Clusters"]
)
v1_base_router.include_router(
    cloud_credentials.router,
    prefix="/cloud-credentials",
    tags=["Cloud Credentials"],
    dependencies=_org_management_only,
)
v1_base_router.include_router(
    worker_pools.router, prefix="/worker-pools", tags=["Worker Pools"]
)

cluster_client_router = APIRouter(dependencies=[Depends(_system_route_access)])
cluster_client_router.add_api_route(
    path="/clusters/{id}/manifests",
    endpoint=clusters.get_cluster_manifests,
    methods=["GET"],
)
cluster_client_router.add_api_route(
    path="/workers",
    endpoint=workers.create_worker,
    methods=["POST"],
)

model_routers = [
    {
        "router": models.router,
        "prefix": "/models",
        "tags": ["Models"],
        "dependencies": _org_owner_only,
    },
    {
        "router": request_traces.router,
        "prefix": "/models",
        "tags": ["Models"],
        "dependencies": _org_owner_only,
    },
    {
        "router": model_instances.router,
        "prefix": "/model-instances",
        "tags": ["Model Instances"],
        "dependencies": _org_owner_only,
    },
    {
        "router": model_files.router,
        "prefix": "/model-files",
        "tags": ["Model Files"],
        "dependencies": _org_owner_only,
    },
    {
        "router": cache_services.router,
        "prefix": "/cache-services",
        "tags": ["Cache Services"],
        "dependencies": _org_owner_only,
    },
    {
        "router": cache_service_instances.router,
        "prefix": "/cache-service-instances",
        "tags": ["Cache Service Instances"],
        "dependencies": _org_owner_only,
    },
    {
        "router": benchmarks.router,
        "prefix": "/benchmarks",
        "tags": ["Benchmarks"],
        "dependencies": _org_owner_only,
    },
    {
        "router": benchmark_profiles.router,
        "prefix": "/benchmark-profiles",
        "tags": ["Benchmark Profiles"],
        "dependencies": _org_owner_only,
    },
    {
        "router": model_routes.target_router,
        "prefix": "/model-route-targets",
        "tags": ["Model Route Targets"],
        "dependencies": _org_management_only,
    },
    {
        "router": gpu_instance_persistent_volume_types.router,
        "prefix": "/gpu-instance-persistent-volume-types",
        "tags": ["GPU Instance Persistent Volume Types"],
    },
    {
        "router": gpu_instance_persistent_volumes.router,
        "prefix": "/gpu-instance-persistent-volumes",
        "tags": ["GPU Instance Persistent Volumes"],
    },
    {
        "router": gpu_instance_ssh_public_keys.router,
        "prefix": "/gpu-instance-ssh-public-keys",
        "tags": ["GPU Instance SSH Public Keys"],
    },
    {
        "router": gpu_instance_templates.router,
        "prefix": "/gpu-instance-templates",
        "tags": ["GPU Instance Templates"],
    },
    {
        "router": gpu_instance_types.router,
        "prefix": "/gpu-instance-types",
        "tags": ["GPU Instance Types"],
    },
    {
        "router": gpu_instance_type_flavors.router,
        "prefix": "/gpu-instance-type-flavors",
        "tags": ["GPU Instance Type Flavors"],
    },
    {
        "router": gpu_instances.router,
        "prefix": "/gpu-instances",
        "tags": ["GPU Instances"],
    },
]
# Worker-only paths complement the shared runtime routes on v1_base_router.
worker_client_router = APIRouter(dependencies=[Depends(_system_route_access)])
worker_client_router.include_router(
    model_instance_ports.router,
    prefix="/model-instances",
    include_in_schema=False,
)
worker_client_router.add_api_route(
    path="/worker-status",
    endpoint=workers.create_worker_status,
    methods=["POST"],
    include_in_schema=False,
)
worker_client_router.add_api_route(
    path="/worker-heartbeat",
    endpoint=workers.heartbeat,
    methods=["POST"],
    include_in_schema=False,
)
worker_client_router.add_api_route(
    path="/runner-override-entries",
    endpoint=inference_backend.get_runner_override_entries,
    methods=["GET"],
    response_model=inference_backend.RunnerOverrideEntriesPublic,
    tags=["Inference Backend"],
)
worker_client_router.include_router(request_traces.worker_trace_router)

# Tenant-aware routers: any logged-in user can hit them; the handlers
# filter by TenantContext (owner_principal_id / cluster visibility).
tenant_routers = model_routers + [
    {"router": assistant.router, "prefix": "/assistant", "tags": ["Assistant"]},
    {"router": resource_monitoring.router, "tags": ["Resource Monitoring"]},
    {
        "router": model_revisions.router,
        "prefix": "/models",
        "tags": ["Models"],
        "dependencies": _org_owner_only,
    },
    {"router": gpu_devices.router, "prefix": "/gpu-devices", "tags": ["GPU Devices"]},
    {
        "router": model_provider.router,
        "prefix": "/model-providers",
        "tags": ["Model Providers"],
        "dependencies": _org_management_only,
    },
    {
        "router": model_routes.router,
        "prefix": "/model-routes",
        "tags": ["Model Routes"],
        "dependencies": _org_management_only,
    },
    # Reads are open to any org member (the handlers filter by
    # TenantContext); writes gate inside each handler on the Org OWNER
    # role, because members also list servers and open their detail pages.
    {
        "router": mcp_servers.router,
        "prefix": "/mcp-servers",
        "tags": ["MCP Servers"],
    },
    {
        "router": mcp_servers.my_mcp_servers_router,
        "prefix": "/my-mcp-servers",
        "tags": ["My MCP Servers"],
    },
    # Tool catalog: reads filter by the parent server's Org inside the
    # handlers; governance writes gate on the Org OWNER role.
    {
        "router": mcp_tools.router,
        "prefix": "/mcp-tools",
        "tags": ["MCP Tools"],
    },
    {
        "router": mcp_tools.my_mcp_tools_router,
        "prefix": "/my-mcp-tools",
        "tags": ["My MCP Tools"],
    },
    {
        "router": model_evaluations.router,
        "prefix": "/model-evaluations",
        "tags": ["Model Evaluations"],
        "dependencies": _org_owner_only,
    },
    # Deployment recipes are platform content, but only someone who can deploy
    # a model has a use for them; evaluation reads the caller's cluster.
    {
        "router": recipes.router,
        "prefix": "/recipes",
        "tags": ["Recipes"],
        "dependencies": _org_owner_only,
    },
    # Recipes managed in the UI. An Org owner manages the Org's own, which no
    # other Org sees. An admin in All manages platform recipes visible to every Org.
    {
        "router": custom_recipes.router,
        "prefix": "/custom-recipes",
        "tags": ["Custom Recipes"],
        "dependencies": _org_management_only,
    },
    # Read-only platform catalogs (no tenant data) — every logged-in user
    # needs them to deploy models, including Org owners/managers.
    {"router": model_sets.router, "prefix": "/model-sets", "tags": ["Model Sets"]},
    {
        "router": draft_models.router,
        "prefix": "/draft-models",
        "tags": ["Draft Models"],
    },
    {
        "router": pd_modes.router,
        "prefix": "/pd-modes",
        "tags": ["PD Modes"],
    },
    {
        "router": pd_modes.recipe_router,
        "prefix": "/pd-recipes",
        "tags": ["PD Modes"],
    },
    {
        "router": pd_modes.deployment_router,
        "prefix": "/pd-deployments",
        "tags": ["PD Modes"],
        "dependencies": _org_management_only,
    },
    # Inference backends are platform-wide (admin curates) but every Org
    # owner/manager needs to read them to pick a backend at deploy time.
    # Worker / cluster system principals also reach this through
    # v1_base_router since `get_current_user` accepts ``kind=SYSTEM``
    # callers.
    {
        "router": inference_backend.router,
        "prefix": "/inference-backends",
        "tags": ["Inference Backend"],
    },
    # Dashboard sub-routes gate themselves inside the handler. The
    # per-cluster ``GET /dashboard?cluster_id=X`` accepts anyone who
    # can see the cluster for infrastructure statistics. Model activity,
    # aggregate ``GET /dashboard``, and ``/usage`` require platform admin
    # or Org owner permissions and use the caller's tenant scope.
    {"router": dashboard.router, "prefix": "/dashboard", "tags": ["Dashboard"]},
    {
        "router": dashboard_overview.router,
        "prefix": "/dashboard",
        "tags": ["Dashboard"],
    },
    # cluster_access GET is open to anyone who can see the cluster
    # (cluster-detail audience); POST / DELETE gate inside the
    # handler to platform admin OR cluster owner Org owner
    # (`assert_cluster_writable`) — share-out is part of running
    # the cluster, non-owner grantees can't re-grant.
    {
        "router": cluster_access.router,
        "tags": ["Cluster Access"],
        "include_in_schema": _EXTENDED_API_IN_SCHEMA,
    },
    # Slim org-list endpoint for picker UIs (cluster-access "Grant
    # access" form, etc.). Gated inside the handler to platform admin
    # OR owner-role in any Org context; the full /organizations CRUD
    # stays admin-only under admin_routers below.
    {
        "router": organizations.directory_router,
        "tags": ["Organizations"],
        "include_in_schema": _EXTENDED_API_IN_SCHEMA,
    },
]

# Platform-only routers — admin can manage globally; non-admin gets 403.
admin_routers = [
    {
        "router": system_diagnostics.router,
        "prefix": "/system",
        "tags": ["System Diagnostics"],
        "include_in_schema": _EXTENDED_API_IN_SCHEMA,
    },
    {
        'router': artifact_storage.router,
        'prefix': '/artifact-storage',
        'tags': ['Benchmark Archive Capacity'],
    },
    {"router": users.router, "prefix": "/users", "tags": ["Users"]},
    {
        "router": organizations.router,
        "prefix": "/organizations",
        "tags": ["Organizations"],
        "include_in_schema": _EXTENDED_API_IN_SCHEMA,
    },
    # The OTA content family: per-kind source configuration, and the probe that
    # reports on it. Top-level rather than hanging off each consumer — see
    # ``routes/ota_sources.py``. Versioned, because both responses mirror the
    # source rows rather than the server itself, unlike the unversioned /debug
    # and /update.
    {
        "router": ota_sources.router,
        "prefix": "/ota-sources",
        "tags": ["OTA Sources"],
    },
    {
        "router": source_probe.router,
        "prefix": "/source-probe",
        "tags": ["Source Probe"],
    },
]

for tr in tenant_routers:
    v1_base_router.include_router(**tr)

v1_admin_router = APIRouter()
for admin_router in admin_routers:
    v1_admin_router.include_router(**admin_router)

# Shared routes authenticate users and service accounts through get_current_user.
# The management-level gate applies SYSTEM_ROUTES to the dispatched endpoint;
# worker-only paths additionally require get_worker_principal. Register
# worker_client_router ahead of v1_base_router so frequent worker heartbeats
# and status reports match early in Starlette's linear route scan.
management_router.include_router(
    worker_client_router,
    dependencies=[Depends(get_worker_principal)],
    prefix=versioned_prefix,
)
management_router.include_router(
    v1_base_router, dependencies=[Depends(get_current_user)], prefix=versioned_prefix
)
management_router.include_router(
    cluster_client_router,
    dependencies=[Depends(get_cluster_principal)],
    prefix=versioned_prefix,
)
management_router.include_router(
    v1_admin_router, dependencies=[Depends(get_admin_user)], prefix=versioned_prefix
)
management_router.include_router(
    config.router,
    dependencies=[Depends(get_admin_user)],
    prefix=versioned_prefix,
    include_in_schema=False,
)
management_router.include_router(
    debug.router,
    dependencies=[Depends(get_admin_user)],
    prefix="/debug",
    include_in_schema=False,
)
management_router.include_router(
    update.router,
    dependencies=[Depends(get_admin_user)],
    prefix="/update",
    include_in_schema=False,
)
management_router.include_router(
    proxy.router,
    dependencies=[Depends(get_current_user)],
    prefix="/proxy",
    tags=["Server-Side Proxy"],
    include_in_schema=False,
)

inference_router = APIRouter(
    dependencies=[Depends(get_current_user), Depends(inference_scope)]
)

inference_router.include_router(
    openai.get_legacy_api_router(),
    prefix="/v1-openai",
    responses=openai_api_error_responses,
    tags=["OpenAI-Compatible APIs (Legacy alias)"],
)
inference_router.include_router(
    openai.get_api_router(),
    prefix="/v1",
    responses=openai_api_error_responses,
    tags=["OpenAI-Compatible APIs"],
)
inference_router.include_router(
    rerank.router,
    prefix="/v1",
    tags=["Rerank"],
)


async def mark_internal_inference(request: Request):
    """Marks a request as coming from the benchmark proxy, not from a client.

    The OpenAI handler keeps the trace context of a marked request when it
    forwards it to the worker. It does not relax model access: the caller is
    still checked against the models it may call, and a worker may call only
    the routes of its own live route-mode benchmarks. The marker lives on
    this prefix, so a request to `/v1` never has it.

    This inference router has its own worker authentication and is outside
    the management endpoint allowlist. The marker does not grant access to
    management APIs.
    """
    request.state.internal_inference = True


# Compatibility endpoint for benchmark containers still running during a
# rolling upgrade. Their target is fixed in their command line until they
# finish. Keep worker authentication while those containers drain; new route
# benchmarks use the gateway entrance recorded in their snapshot.
benchmark_proxy_router = APIRouter(
    dependencies=[Depends(get_worker_principal), Depends(mark_internal_inference)]
)


@benchmark_proxy_router.get("/health", include_in_schema=False)
async def benchmark_proxy_health():
    """What the load generator probes before it starts.

    guidellm validates a backend by GETting `{target}/health` with the auth
    headers, and treats a non-200 as "cannot reach or configure this backend"
    -- so without this the whole run dies before its first request. Serving it
    on the prefix rather than switching the check off keeps the probe worth
    making: reaching this handler proves both that the proxy is up and that
    the worker token authenticates, which is the failure it would otherwise
    discover as a wall of 401s mid-ramp.
    """
    return {"status": "ok"}


benchmark_proxy_router.include_router(
    openai.get_api_router(),
    prefix="/v1",
    responses=openai_api_error_responses,
    tags=["Benchmark inference proxy"],
)

# Mount high-frequency internal gateway and probe routes first so Starlette's
# linear route scan matches them before traversing management and inference
# routes. These routes do not check api scope.
api_router.include_router(
    gateway_metrics_router,
    prefix=f"{versioned_prefix}/usage",
    include_in_schema=False,
)
api_router.include_router(
    router=token.router,
    prefix="/token-auth",
    include_in_schema=False,
)
api_router.include_router(probes.server_router, tags=["Probes"])
# Workers retrieve this public-key material before they can authenticate. The
# registration command's checksum gates what an unverified download may install.
api_router.include_router(
    cacerts.router, prefix=versioned_prefix, tags=["TLS"], include_in_schema=False
)
api_router.include_router(auth.router, prefix="/auth", tags=["Auth"])
api_router.include_router(management_router)
api_router.include_router(
    benchmark_proxy_router,
    prefix=f"{versioned_prefix}/benchmark-proxy",
)
# Only bundled public skill documentation is served here, with no cluster or tenant data.
api_router.include_router(skills.router, include_in_schema=False)
api_router.include_router(inference_router)
api_router.include_router(higress_plugins_router, include_in_schema=False)
api_router.include_router(
    message_server_router,
    tags=["WebSocket Proxy"],
    include_in_schema=True,
)

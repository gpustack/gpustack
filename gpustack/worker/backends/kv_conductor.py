"""CPU launch and health check for the managed Motor KV Conductor."""

from contextlib import nullcontext
from typing import Optional

import httpx
from gpustack_runtime.deployer import (
    Container,
    ContainerEnv,
    ContainerExecution,
    ContainerResources,
    ContainerRestartPolicyEnum,
    WorkloadPlan,
)

from gpustack.api.exceptions import NotFoundException
from gpustack.client import ClientSet
from gpustack.config.config import Config
from gpustack.schemas.models import (
    ModelInstance,
    ModelInstanceBase,
    ModelInstancePublic,
    ModelInstanceStateEnum,
    RoleResources,
)
from gpustack.schemas.pd_mode_resolution import PDResolvedRole
from gpustack.server.bus import EventType
from gpustack.utils.motor_kv_conductor import (
    KV_CONDUCTOR_CPU,
    KV_CONDUCTOR_CPU_ENV,
    KV_CONDUCTOR_MEMORY,
    KV_CONDUCTOR_ROLE,
    kv_conductor_host,
)
from gpustack.utils.runtime import transform_workload_plan
from gpustack.utils.template import render, render_values


def kv_conductor_ready(
    host: Optional[str], port: Optional[int], client: Optional[httpx.Client] = None
) -> bool:
    """Check the Conductor's native health endpoint on the assigned Worker."""
    address = kv_conductor_host(host)
    if not address or type(port) is not int or not 0 < port <= 65535:
        return False
    with (
        nullcontext(client)
        if client is not None
        else httpx.Client(timeout=3, trust_env=False)
    ) as http:
        try:
            response = http.get(f'http://{address}:{port}/health')
            return response.status_code == 200 and response.content == b'OK'
        except httpx.HTTPError:
            return False


def build_kv_conductor_workload(
    instance: ModelInstanceBase, resources: RoleResources, executable: PDResolvedRole
) -> WorkloadPlan:
    """Build the isolated CPU service using the bound platform image."""
    host = kv_conductor_host(instance.worker_ip)
    if (
        instance.role != KV_CONDUCTOR_ROLE
        or not host
        or type(instance.port) is not int
        or not 0 < instance.port <= 65535
        or instance.gpu_indexes
        or instance.spans_workers
    ):
        raise ValueError(
            'KV Conductor requires its own address, port and CPU placement'
        )
    image = executable.pull_reference
    if not image or not executable.entrypoint:
        raise ValueError('KV Conductor requires a verified image and entrypoint')
    variables = {'worker_ip': str(host), 'port': instance.port}
    command = [
        render(token, variables, context='KV Conductor entrypoint')
        for token in executable.entrypoint
    ]
    tunables = [
        render(token, variables, context='KV Conductor argument')
        for token in executable.backend_parameters
    ]
    if any(
        token.partition('=')[0] in ('--host', '--port') or token.startswith('-p')
        for token in (*command[1:], *tunables)
    ):
        raise ValueError('KV Conductor address and port are assigned by GPUStack')
    env = render_values({**executable.env, **KV_CONDUCTOR_CPU_ENV}, variables)
    limits = ContainerResources()
    limits['cpu'] = resources.cpu or KV_CONDUCTOR_CPU
    limits['memory'] = resources.memory or KV_CONDUCTOR_MEMORY
    container = Container(
        image=image,
        name='default',
        restart_policy=ContainerRestartPolicyEnum.NEVER,
        execution=ContainerExecution(
            command=command,
            args=['--host', str(host), '--port', str(instance.port), *tunables],
            privileged=False,
            run_as_user=1000,
            run_as_group=1000,
        ),
        resources=limits,
        envs=[ContainerEnv(name=key, value=value) for key, value in env.items()],
    )
    return WorkloadPlan(
        name=instance.name,
        host_network=True,
        host_ipc=False,
        pid_shared=False,
        shm_size=1 << 30,
        run_as_user=1000,
        run_as_group=1000,
        fs_group=1000,
        containers=[container],
    )


class KVConductorServer:
    """Start the bound Conductor instance without inference model files."""

    _LAUNCH_FIELDS = (
        'id',
        'worker_id',
        'worker_ip',
        'group_id',
        'port',
        'pd_revision_id',
        'restart_count',
    )

    def __init__(
        self,
        clientset: ClientSet,
        instance: ModelInstance,
        config: Config,
        worker_id: int,
        fallback_registry: Optional[str] = None,
    ):
        self._clientset = clientset
        self._instance = instance
        self._config = config
        self._worker_id = worker_id
        self._fallback_registry = fallback_registry

    def _same_launch(self, current: ModelInstanceBase) -> bool:
        return (
            current.role == KV_CONDUCTOR_ROLE
            and current.worker_id == self._worker_id
            and bool(current.group_id)
            and current.pd_revision_id is not None
            and getattr(current, 'draining_since', None) is None
            and getattr(current, 'deleted_at', None) is None
            and all(
                getattr(current, field, None) == getattr(self._instance, field, None)
                for field in self._LAUNCH_FIELDS
            )
        )

    def _stop_waiting(self, event) -> bool:
        if getattr(event, 'type', None) == EventType.DELETED:
            return True
        current = ModelInstancePublic.model_validate(event.data)
        return not self._same_launch(current) or current.state not in (
            ModelInstanceStateEnum.SCHEDULED,
            ModelInstanceStateEnum.INITIALIZING,
        )

    def _current_start(self) -> Optional[ModelInstancePublic]:
        try:
            current = self._clientset.model_instances.get(
                self._instance.id, use_cache=False
            )
        except NotFoundException:
            return None
        if (
            self._same_launch(current)
            and current.state == ModelInstanceStateEnum.STARTING
        ):
            return current
        return None

    def start(self) -> None:
        from gpustack.worker.motor_deployer import private_cpu_deployer

        self._clientset.model_instances.watch(
            callback=None,
            stop_condition=self._stop_waiting,
            params={'id': self._instance.id},
        )
        current = self._current_start()
        if current is None:
            return
        config = self._clientset.model_instances.get_pd_execution_config(id=current.id)
        executable = config.plan.roles.get(KV_CONDUCTOR_ROLE)
        if executable is None or 'kv_event_routing' not in config.plan.features:
            raise ValueError('KV Conductor requires a bound Motor KV Events plan')
        plan = build_kv_conductor_workload(
            current, executable.resources or RoleResources(), executable
        )
        plan = transform_workload_plan(self._config, plan, self._fallback_registry)
        deployer = private_cpu_deployer(
            {item.name: item.value for item in plan.containers[0].envs}
        )
        if self._current_start() is not None:
            deployer.create(workload=plan)

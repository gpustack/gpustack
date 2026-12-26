"""CPU launch and health check for the managed Motor KV Conductor."""

import logging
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

from gpustack_runtime.logging import setup_logging as setup_runtime_logging

from gpustack.api.exceptions import NotFoundException
from gpustack.client import ClientSet
from gpustack.config.config import Config, set_global_config
from gpustack.logging import setup_logging
from gpustack.schemas.models import (
    ModelInstance,
    ModelInstanceBase,
    ModelInstancePublic,
    ModelInstanceStateEnum,
    RoleResources,
)
from gpustack.schemas.pd_mode_resolution import PDResolvedRole
from gpustack.server.bus import EventType
from gpustack.utils.config import apply_registry_override_to_image
from gpustack.utils.model_instance_workers import (
    build_member_state_report,
    model_instance_legacy_stop,
)
from gpustack.utils.motor_kv_conductor import (
    KV_CONDUCTOR_CPU,
    KV_CONDUCTOR_CPU_ENV,
    KV_CONDUCTOR_MEMORY,
    KV_CONDUCTOR_ROLE,
    kv_conductor_host,
)
from gpustack.utils.runtime import transform_workload_plan
from gpustack.utils.template import placeholders, render, render_values
from gpustack.worker.instance_watch import follow_model_instance
from gpustack.worker.log_export import pod_log_labels

logger = logging.getLogger(__name__)


def kv_conductor_ready(
    host: Optional[str],
    port: Optional[int],
    client: Optional[httpx.Client] = None,
    *,
    timeout: float = 3,
) -> bool:
    """Check the Conductor's native health endpoint on the assigned Worker."""
    address = kv_conductor_host(host)
    if not address or type(port) is not int or not 0 < port <= 65535:
        return False
    with (
        nullcontext(client)
        if client is not None
        else httpx.Client(timeout=timeout, trust_env=False)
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
    explicit_bind = any(
        set(placeholders(token)) & {'worker_ip', 'port'}
        for token in executable.entrypoint[1:]
    )
    command = [
        render(token, variables, context='KV Conductor entrypoint')
        for token in executable.entrypoint
    ]
    tunables = [
        render(token, variables, context='KV Conductor argument')
        for token in executable.backend_parameters
    ]
    checked = tunables if explicit_bind else (*command[1:], *tunables)
    if any(
        token.partition('=')[0] in ('--host', '--port', '-host', '-p')
        or token.startswith('-p')
        for token in checked
    ):
        raise ValueError('KV Conductor address and port are assigned by GPUStack')
    env = render_values({**executable.env, **KV_CONDUCTOR_CPU_ENV}, variables)
    limits = ContainerResources()
    limits['cpu'] = resources.cpu or KV_CONDUCTOR_CPU
    limits['memory'] = resources.memory or KV_CONDUCTOR_MEMORY
    args = (
        tunables
        if explicit_bind
        else ['--host', str(host), '--port', str(instance.port), *tunables]
    )
    container = Container(
        image=image,
        name='default',
        restart_policy=ContainerRestartPolicyEnum.NEVER,
        execution=ContainerExecution(
            command=command,
            args=args,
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
            and model_instance_legacy_stop(current) is None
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

    def _current_instance(self) -> Optional[ModelInstancePublic]:
        try:
            current = self._clientset.model_instances.get(
                self._instance.id, use_cache=False
            )
        except NotFoundException:
            return None
        return current if self._same_launch(current) else None

    def _current_start(self) -> Optional[ModelInstancePublic]:
        current = self._current_instance()
        if current is not None and current.state == ModelInstanceStateEnum.STARTING:
            return current
        return None

    def start(self) -> None:
        setup_logging(debug=self._config.debug)
        setup_runtime_logging()
        set_global_config(self._config)
        try:
            self._start()
        except Exception as error:
            import traceback

            from gpustack.worker.backends.motor import (
                _format_error_chain,
                _sanitize_error_text,
            )

            message = 'KV Conductor launch failed. Check the CPU image and runtime.'
            logger.warning('%s (%s)', message, _format_error_chain(error))
            logger.debug(
                'KV Conductor launch traceback:\n%s',
                _sanitize_error_text(
                    ''.join(
                        traceback.format_exception(
                            type(error), error, error.__traceback__
                        )
                    )
                ),
            )
            try:
                current = self._current_start()
                if current is not None:
                    self._clientset.model_instances.report_workloads(
                        id=current.id,
                        report=build_member_state_report(
                            current,
                            self._worker_id,
                            state=ModelInstanceStateEnum.ERROR,
                            state_message=message,
                        ),
                    )
            except Exception as report_error:
                logger.warning(
                    'Failed to report KV Conductor launch failure: %s',
                    _format_error_chain(report_error),
                )
            raise RuntimeError(message) from None

    def _start(self) -> None:
        from gpustack.worker.motor_deployer import private_cpu_deployer

        current = self._current_instance()
        if current is None:
            return
        if current.state in (
            ModelInstanceStateEnum.SCHEDULED,
            ModelInstanceStateEnum.INITIALIZING,
        ):
            try:
                follow_model_instance(
                    self._clientset,
                    self._instance.id,
                    self._instance.name,
                    self._stop_waiting,
                )
            except NotFoundException:
                return
            current = self._current_start()
        elif current.state != ModelInstanceStateEnum.STARTING:
            return
        if current is None:
            return
        config = self._clientset.model_instances.get_pd_execution_config(id=current.id)
        executable = config.plan.roles.get(KV_CONDUCTOR_ROLE)
        router = config.plan.roles.get('router')
        custom_motor = getattr(config.plan, 'mode', None) == 'custom' and (
            router is None or getattr(router, 'backend', None) == 'MindIE-Motor'
        )
        if executable is None or (
            'kv_event_routing' not in config.plan.features and not custom_motor
        ):
            raise ValueError('KV Conductor requires a bound Motor KV Events plan')
        plan = build_kv_conductor_workload(
            current, executable.resources or RoleResources(), executable
        )
        container = plan.containers[0]
        container.image = apply_registry_override_to_image(
            self._config, container.image, self._fallback_registry
        )
        labels = pod_log_labels(self._config, current, self._worker_id)
        if labels:
            plan.labels = {**(plan.labels or {}), **labels}
        plan = transform_workload_plan(self._config, plan, self._fallback_registry)
        deployer = private_cpu_deployer(
            {item.name: item.value for item in plan.containers[0].envs}
        )
        if self._current_start() is not None:
            deployer.create(workload=plan)

"""Pure SGLang port contracts shared by admission, allocation and launch.

Fixed native listeners are reserved by GPUStack. Dynamic DP scheduler sockets
and PD KV sockets remain engine-owned and are not counted as reserved bands.
Engine TCP listeners follow runtime options. Only a known native Router can
omit the standalone SMG metrics reservation during admission.
"""

import json
from dataclasses import dataclass
from ipaddress import ip_address
from typing import Dict, List, Optional, Tuple

from gpustack.schemas.inference_backend import InferenceBackend
from gpustack.schemas.models import (
    BackendEnum,
    Model,
    ModelInstance,
    ModelInstancePreparation,
    PortBand,
    SGLangRoutingPlan,
    get_backend,
    is_frozen_pd_role,
    is_image_or_video_model,
    require_backend_family,
)
from gpustack.utils.command import (
    SGLANG_WEIGHT_OPTIONS,
    SGLangPDLaunch,
    find_bool_parameter,
    find_last_int_parameter,
    find_last_parameter,
    find_parameter,
    flatten_to_argv,
    sglang_run_command_args,
)
from gpustack.utils.inference_backend import versioned_run_command
from gpustack.utils.model_instance_workers import (
    SGLANG_ROUTING_PUBLISHER_NODE_ERROR,
    bound_sglang_pd_launch,
    get_model_instance_workloads,
    is_native_sglang_version,
    parse_sglang_routing,
    sglang_routing_plan,
    sglang_routing_ranks,
    sglang_runner_version,
)

SGLANG_CONNECTING_BAND = '_sglang_connecting'
SGLANG_ENGINE_API_BAND = '_sglang_engine_api'
SGLANG_SMG_API_BAND = '_sglang_smg_api'
SGLANG_SMG_METRICS_BAND = '_sglang_smg_metrics'
SGLANG_KV_EVENTS_BAND = '_sglang_kv_events'
SGLANG_LOAD_BAND = '_sglang_load'


def uses_sglang_rust_server(model: Model, env: Dict[str, str]) -> bool:
    """Match SGLang's boolean parsing for the embedded Rust frontend."""
    value = str(env.get('SGLANG_RUST_SERVER', '')).lower()
    if value == 'on':
        # 0.5.x ignores "on". Reserve the Rust slots until Auto resolves the image.
        version = sglang_runner_version(model, backend_family=BackendEnum.SGLANG)
        return version is None or is_native_sglang_version(version)
    return value in ('1', 'true', 'yes', 'y')


def sglang_pd_launch(
    model: Model,
    role: Optional[str],
    definition: Optional[InferenceBackend] = None,
) -> SGLangPDLaunch:
    """Read a projected launch or use the Worker's selected backend definition."""
    if launch := bound_sglang_pd_launch(model):
        return launch
    entrypoint = getattr(model, '_frozen_pd_entrypoints', {}).get(role)
    command = getattr(model, 'run_command', None)
    env = getattr(model, 'env', None) or {}
    if definition is not None and not is_frozen_pd_role(model, role):
        version = model.backend_version
        if not version and not model.image_name:
            # Image selection fills the version before the Worker builds argv.
            version = definition.resolve_target_version(None)
        entrypoint = definition.get_container_entrypoint(version)
        family = bool(
            definition.backend_family and definition.backend_name == model.backend
        )
        if not command:
            command, _ = versioned_run_command(
                definition, version, family_backend=family
            )
        if family:
            defaults = definition.get_backend_env(
                definition.resolve_target_version(version)
            )
            env = {**defaults, **env}
    return SGLangPDLaunch(
        [
            *(entrypoint or []),
            *sglang_run_command_args(command, env),
            *flatten_to_argv(model.backend_parameters),
        ],
        env,
    )


def sglang_kv_event_parallelism(
    entrypoint: Optional[List[str]],
    command: Optional[str],
    env: Optional[Dict[str, str]],
    parameters: List[str],
    *,
    nnodes: Optional[int] = None,
) -> Tuple[int, bool]:
    """Resolve the publisher count and DPA port demand from a Prefill's argv."""
    argv = [*(entrypoint or []), *sglang_run_command_args(command, env), *parameters]
    return _kv_event_parallelism(argv, nnodes)


def _kv_event_parallelism(argv: List[str], nnodes: Optional[int]) -> Tuple[int, bool]:
    ranks, attention = sglang_routing_ranks(argv)
    nodes = nnodes or find_last_int_parameter(argv, ['nnodes'], tokenized=True) or 1
    # Without a weight override a distributed PD Worker injects at least one
    # pipeline stage per node. Only the first stage publishes KV Events.
    if (
        ranks > 1
        and nodes > 1
        and find_parameter(argv, SGLANG_WEIGHT_OPTIONS, tokenized=True) is not None
    ):
        _check_publisher_nodes(argv, nodes)
    return ranks, attention


def _check_publisher_nodes(argv: List[str], nodes: int) -> None:
    pp = (
        find_last_int_parameter(
            argv, ['pp-size', 'pipeline-parallel-size'], tokenized=True
        )
        or 1
    )
    if nodes // pp > 1:
        raise ValueError(
            'SGLang KV Events advertises one host per Prefill. Keep all publishing '
            'ranks on the head node or disable KV Event Routing.'
        )


def cp_uses_attention_tcp(
    parameters: Optional[List[str]],
    *,
    tokenized: bool = False,
    is_mla: Optional[bool] = None,
) -> bool:
    """Budget possible CP TCP listeners; launch can exclude known non-MLA models."""
    if find_bool_parameter(
        parameters, ['enable-nsa-prefill-context-parallel'], tokenized=tokenized
    ):
        # The NSA compatibility contract also covers single-DP TCP runtimes.
        return True
    dp = find_last_int_parameter(
        parameters, ['dp', 'dp-size', 'data-parallel-size'], tokenized=tokenized
    )
    if is_mla is False or dp is None or dp <= 1:
        return False
    return find_bool_parameter(
        parameters,
        [
            'enable-dsa-prefill-context-parallel',
            'enable-prefill-context-parallel',
            'enable-prefill-cp',
        ],
        tokenized=tokenized,
    )


@dataclass(frozen=True)
class SGLangRuntimePort:
    """A runtime-selected listener, outside the platform's fixed reservation."""

    name: str
    owner: str
    scope: str


@dataclass(frozen=True)
class SGLangPortBindings:
    """Allocated endpoints consumed by commands and container declarations."""

    arguments: Tuple[str, ...]
    declared_ports: Tuple[int, ...]
    expected_parameters: Tuple[Tuple[str, str], ...]
    runtime_ports: Tuple[SGLangRuntimePort, ...]
    enforce_parameters: bool

    def validate_parameters(self, parameters: List[str]) -> None:
        """Reject options redirecting platform-owned listeners or topology."""
        for key, expected in self.expected_parameters:
            aliases = [key, 'nccl-init-addr'] if key == 'dist-init-addr' else [key]
            supplied = find_last_parameter(parameters, aliases, tokenized=True)
            if key == 'host' and supplied in ('0.0.0.0', '::'):
                try:
                    if ip_address(supplied).version == ip_address(expected).version:
                        continue
                except ValueError:
                    pass
            if supplied is not None and supplied != expected:
                raise ValueError(
                    f'Managed SGLang --{key} conflicts with its reserved allocation'
                )


@dataclass(frozen=True)
class SGLangPortLayout:
    """Native listener rules before any concrete port has been allocated."""

    role: Optional[str]
    nnodes: int
    ranks: int
    attention: bool
    rust: bool
    managed: bool
    components: bool
    engine: bool
    engine_version: Optional[str]
    rendezvous_override: Optional[str]
    cp_model_is_mla: Optional[bool] = None
    native_router: bool = False
    kv_events: bool = False
    publishes_kv_events: bool = False
    publishes_load: bool = False

    @property
    def api_band(self) -> str:
        return SGLANG_ENGINE_API_BAND if self.components else '_api'

    @property
    def nccl_offset(self) -> Optional[int]:
        if not self.attention:
            return None
        # Rust assigns scheduler inputs at +7..6+ranks. NCCL follows them.
        return 7 + self.ranks if self.rust else 7

    @property
    def internal_count(self) -> int:
        offsets = self.internal_offsets
        if not offsets:
            return 0
        # Keep the DPA protection window on one node too, independent of
        # startup order. Wider native layouts grow from their highest offset.
        return max(
            14 if self.attention else 1, max(offset for _, offset in offsets) + 1
        )

    @property
    def internal_offsets(self) -> Tuple[Tuple[str, int], ...]:
        if not self.engine or not (
            self.attention or self.components or self.nnodes > 1
        ):
            return ()
        ports = [('rendezvous', 0)]
        if self.attention:
            ports.extend(
                [
                    ('tokenizer', 1),
                    ('detokenizer', 2),
                    ('rpc', 3),
                    ('metrics', 4),
                    ('controller_input', 5),
                    ('load_collector', 6),
                    ('nccl', self.nccl_offset),
                ]
            )
            if self.rust:
                ports.extend(
                    (f'scheduler_input_{rank}', 7 + rank) for rank in range(self.ranks)
                )
            else:
                ports.append(('controller_handshake', 13))
        return tuple(sorted(ports, key=lambda item: item[1]))

    @property
    def runtime_ports(self) -> Tuple[SGLangRuntimePort, ...]:
        if not self.engine:
            return ()
        ports = []
        if not self.attention:
            ports.append(SGLangRuntimePort('native_nccl', 'sglang', 'tp_group'))
        elif not self.rust:
            ports.append(
                SGLangRuntimePort('dp_scheduler_input', 'sglang', 'routing_rank')
            )
        if self.role in ('prefill', 'decode'):
            ports.append(SGLangRuntimePort('pd_kv_rank', 'sglang', 'transfer_rank'))
        if self.rendezvous_override:
            ports.append(SGLangRuntimePort('rendezvous', 'external', 'instance'))
        return tuple(ports)

    def _publisher_names(self) -> Tuple[str, ...]:
        """Ordinary Engine publishers. The load feed is discovered via KV Events."""
        if not self.publishes_kv_events:
            return ()
        if self.nnodes > 1:
            raise ValueError(SGLANG_ROUTING_PUBLISHER_NODE_ERROR)
        if self.publishes_load:
            return (SGLANG_KV_EVENTS_BAND, SGLANG_LOAD_BAND)
        return (SGLANG_KV_EVENTS_BAND,)

    def port_requests(self) -> List[Tuple[str, int, Optional[int]]]:
        """Return native Engine/SMG bands without PD connector declarations."""
        internal = (
            [(SGLANG_CONNECTING_BAND, self.internal_count, None)]
            if self.internal_count
            else []
        )
        if self.components:
            router = [(SGLANG_SMG_API_BAND, 1, None)]
            if not self.native_router:
                router.append((SGLANG_SMG_METRICS_BAND, 1, None))
            publishers = [(name, self.ranks, None) for name in self._publisher_names()]
            return [(self.api_band, 1, None)] + internal + router + publishers
        return internal + [(self.api_band, 1, None)]

    def validate_publisher_bands(self, instance: ModelInstance) -> Dict[str, PortBand]:
        """Check persisted reservations, including unused Auto bands for overlap."""
        required = self._publisher_names()
        if not required:
            return {}
        bands = instance.named_ports or {}
        ModelInstancePreparation(ports=instance.ports, named_ports=bands)
        for name in required:
            if (
                name not in bands
                or bands[name].count != self.ranks
                or bands[name].base not in (instance.ports or [])
            ):
                raise ValueError(
                    f'SGLang {name} requires {self.ranks} consecutive publisher ports. '
                    'Use Restart Model to allocate the required ports.'
                )
        return {name: bands[name] for name in required}

    def publisher_arguments(self, instance: ModelInstance) -> List[str]:
        """Bind local KV events and explicitly place the distinct load range."""
        bands = self.validate_publisher_bands(instance)
        if not bands:
            return []
        events = {
            'publisher': 'zmq',
            'endpoint': f'tcp://127.0.0.1:{bands[SGLANG_KV_EVENTS_BAND].base}',
            'bind': True,
            'topic': '',
        }
        args = ['--kv-events-config', json.dumps(events, separators=(',', ':'))]
        if self.publishes_load:
            # SGLang requires a wildcard host for load. Auto packing cannot
            # follow a loopback KV endpoint or account for other reservations.
            args.extend(
                ['--load-publish-endpoint', f'tcp://*:{bands[SGLANG_LOAD_BAND].base}']
            )
        return args

    def _check_publisher_demand(
        self, instance: ModelInstance, parameters: List[str]
    ) -> None:
        if self.publishes_kv_events:
            if (
                find_last_int_parameter(parameters, ['nnodes'], tokenized=True) or 1
            ) > 1:
                raise ValueError(SGLANG_ROUTING_PUBLISHER_NODE_ERROR)
            self.validate_publisher_bands(instance)
        if self.kv_events:
            publishers = (instance.named_ports or {}).get('kv_events')
            ranks, _ = sglang_routing_ranks(parameters)
            if publishers is None or publishers.count != ranks:
                raise ValueError(
                    f'SGLang KV Events requires {ranks} consecutive publisher ports. '
                    'Recreate the deployment with a new PD plan.'
                )
            if ranks > 1:
                _check_publisher_nodes(parameters, self.nnodes)

    def validate_runtime_port_demand(
        self, instance: ModelInstance, parameters: List[str]
    ) -> None:
        """Check rendered publisher and DPA demand without expanding reservations."""
        if self.components:
            ranks, attention = sglang_routing_ranks(parameters)
            if ranks != self.ranks:
                raise ValueError(
                    f'SGLang requires {ranks} routing ranks but the allocated DP/DPA '
                    f'layout has {self.ranks}. Use Restart Model to reallocate ports.'
                )
            plan = getattr(instance.distributed_servers, 'sglang_routing_plan', None)
            if plan and attention != plan.attention:
                raise ValueError(
                    'SGLang attention DP changed after allocation. Use Restart Model.'
                )
        self._check_publisher_demand(instance, parameters)
        band = (instance.named_ports or {}).get(SGLANG_CONNECTING_BAND)
        implicit_dpa = cp_uses_attention_tcp(
            parameters, tokenized=True, is_mla=self.cp_model_is_mla
        )
        if not self.engine or (
            self.nnodes == 1
            and not self.components
            and self.role is None
            and (band is None or band.count <= 1)
            and not implicit_dpa
        ):
            return
        dp = (
            find_last_int_parameter(
                parameters, ['dp', 'dp-size', 'data-parallel-size'], tokenized=True
            )
            or 1
        )
        attention_dp = (
            find_last_int_parameter(
                parameters,
                ['attn-dp-size', 'attention-data-parallel-size'],
                tokenized=True,
            )
            or 1
        )
        if not (
            implicit_dpa
            or attention_dp > 1
            or (
                dp > 1
                and find_bool_parameter(
                    parameters, ['enable-dp-attention'], tokenized=True
                )
            )
        ):
            return
        ranks = dp * attention_dp
        required = max(14, ranks + 8) if self.rust else 14
        if band is None or band.count < required:
            raise ValueError(
                f'SGLang DPA requires a complete reserved internal port band '
                f'of {required} ports. Check the command and backend_parameters, '
                'then restart the model deployment after all Workers are upgraded.'
            )

    def _uses_native_ports(self, band: Optional[PortBand]) -> bool:
        return (
            not self.components
            and self.nnodes == 1
            and self.role is None
            and (band is None or band.count <= 1)
        )

    def bind(
        self,
        instance: ModelInstance,
        worker_ip: str,
        *,
        is_leader: bool = True,
        api_port: Optional[int] = None,
    ) -> SGLangPortBindings:
        """Resolve published reservations without allocating or expanding them."""
        bands = instance.named_ports or {}
        band = bands.get(SGLANG_CONNECTING_BAND)
        native = self._uses_native_ports(band)
        arguments = self._internal_arguments(
            instance, worker_ip, is_leader, band, native
        )
        port = api_port if api_port is not None else instance.port
        expected = {'host': worker_ip}
        if port is not None:
            expected['port'] = str(port)
        if arguments:
            expected.update({'nnodes': '1', 'node-rank': '0'})
            expected.update(
                (arguments[index].removeprefix('--'), arguments[index + 1])
                for index in range(0, len(arguments), 2)
            )
        runtime = self.runtime_ports
        if native and self.attention:
            runtime += (SGLangRuntimePort('native_dpa_tcp', 'sglang', 'instance'),)
        return SGLangPortBindings(
            arguments=arguments,
            declared_ports=self._declared_ports(instance, is_leader, band),
            expected_parameters=tuple(expected.items()),
            runtime_ports=runtime,
            enforce_parameters=self.managed or band is not None,
        )

    def _internal_arguments(
        self, instance: ModelInstance, worker_ip: str, leader: bool, band, native: bool
    ) -> Tuple[str, ...]:
        if not self.engine or native or not (self.attention or self.nnodes > 1):
            return ()
        if self.attention and (band is None or band.count < self.internal_count):
            raise ValueError(
                'SGLang DPA requires a complete reserved internal port band '
                f'of {self.internal_count} ports. Check the command and '
                'backend_parameters, then restart the model deployment after '
                'all Workers are upgraded to allocate it.'
            )
        published = instance.ports or []
        if band is None and not published:
            raise ValueError(
                'SGLang distributed initialization port has not been reserved'
            )
        # Non-DPA legacy instances publish the connecting port at the tail.
        connecting = band.base if band is not None else published[-1]
        host = instance.worker_ip if self.nnodes > 1 else '127.0.0.1'
        from gpustack.utils.pd_router_command import router_peer_url_host

        arguments = ['--dist-init-addr', f'{router_peer_url_host(host)}:{connecting}']
        if self.nccl_offset is not None:
            arguments.extend(['--nccl-port', str(connecting + self.nccl_offset)])
        if self.nnodes > 1:
            subordinates = (
                instance.distributed_servers.subordinate_workers
                if instance.distributed_servers
                else []
            ) or []
            rank = (
                0
                if leader
                else next(
                    (
                        index + 1
                        for index, item in enumerate(subordinates)
                        if item.worker_ip == worker_ip
                    ),
                    None,
                )
            )
            if rank is None:
                raise ValueError(f'Worker {worker_ip} is not a SGLang subordinate')
            arguments.extend(['--nnodes', str(self.nnodes), '--node-rank', str(rank)])
        return tuple(arguments)

    def _declared_ports(
        self, instance: ModelInstance, leader: bool, band
    ) -> Tuple[int, ...]:
        if self.components:
            ports = {instance.port} if leader and instance.port is not None else set()
            for item in self.validate_publisher_bands(instance).values():
                ports.update(range(item.base, item.base + item.count))
        else:
            ports = set(instance.ports or [])
            if instance.port is not None:
                ports.add(instance.port)
            for item in (instance.named_ports or {}).values():
                ports.update(range(item.base, item.base + item.count))
        if band is not None:
            ports.update(range(band.base, band.base + band.count))
        return tuple(sorted(ports))


def sglang_port_layout(
    model: Model,
    role: Optional[str],
    gpu_per_node: List[int],
    *,
    backend_family: Optional[str] = None,
    managed: bool = True,
    is_mla: Optional[bool] = None,
    native_router: Optional[bool] = None,
    routing_plan: Optional[SGLangRoutingPlan] = None,
) -> SGLangPortLayout:
    """Describe native ports; PD connector ports are supplied by the catalog."""
    engine = role in (
        None,
        'encoder',
        'prefill',
        'decode',
    ) and not is_image_or_video_model(model)
    mode = getattr(model, '_frozen_pd_mode', None)
    kv_events = bool(
        engine
        and role == 'prefill'
        and mode
        and mode.router
        and mode.router.sglang_kv_events
    )
    env = getattr(model, 'env', None) or {}
    parameters = model.backend_parameters
    ordinary = engine and role is None and model.disaggregation is None
    if ordinary:
        routing_plan = routing_plan or sglang_routing_plan(
            model, native_router=native_router, backend_family=backend_family
        )
        ranks, attention = routing_plan.ranks, routing_plan.attention
    elif engine:
        launch = sglang_pd_launch(model, role)
        parameters, env = launch.argv, launch.env
        ranks, attention = (
            _kv_event_parallelism(parameters, len(gpu_per_node))
            if kv_events
            else sglang_routing_ranks(parameters)
        )
    else:
        ranks, attention = 1, False
    components = (
        ordinary
        and managed
        and require_backend_family(get_backend(model), backend_family)
        == BackendEnum.SGLANG
        and routing_plan.router is not None
    )
    routing = None
    if components:
        if native_router is None:
            native_router = routing_plan.native_router
        _, routing = parse_sglang_routing(
            model.backend_parameters, native=native_router
        )
    return SGLangPortLayout(
        role=role,
        nnodes=max(1, len(gpu_per_node)),
        ranks=ranks,
        attention=attention
        or (
            engine
            and cp_uses_attention_tcp(parameters, tokenized=not ordinary, is_mla=is_mla)
        ),
        rust=uses_sglang_rust_server(model, env),
        managed=managed,
        components=components,
        kv_events=kv_events,
        native_router=components and native_router is True,
        publishes_kv_events=routing is not None and routing.needs_kv_events,
        publishes_load=routing is not None and routing.needs_load,
        engine=engine,
        engine_version=model.backend_version,
        rendezvous_override=env.get('SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE'),
        cp_model_is_mla=is_mla,
    )


def sglang_port_layout_for_instance(
    model: Model,
    instance: ModelInstance,
    *,
    backend_family: Optional[str] = None,
    is_mla: Optional[bool] = None,
    native_router: Optional[bool] = None,
) -> SGLangPortLayout:
    """Build the same contract from a persisted instance allocation."""
    servers = instance.distributed_servers
    allocation = (
        [len(instance.gpu_indexes or [])]
        + [len(item.gpu_indexes or []) for item in (servers.subordinate_workers or [])]
        if servers
        else [len(instance.gpu_indexes or [])]
    )
    return sglang_port_layout(
        model,
        getattr(instance, 'role', None),
        allocation,
        managed=get_model_instance_workloads(instance) is not None,
        is_mla=is_mla,
        native_router=native_router,
        routing_plan=getattr(servers, 'sglang_routing_plan', None),
        backend_family=backend_family,
    )

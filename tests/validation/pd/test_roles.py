"""Structural validation of a multi-role (PD) model on create/update.

``validate_roles`` is the API-layer gate on the role graph. It rejects
rather than reinterprets: every rule here exists because folding the request
into something adjacent — reading ``replicas: 3`` as a multiplier, letting a
schedule overwrite it later, injecting one engine's connector into another —
produces a deployment that behaves unlike what the user typed.
"""

from contextlib import contextmanager

import pytest
from pydantic import ValidationError

from gpustack.api.exceptions import BadRequestException
from gpustack.validation.pd.roles import validate_roles
from gpustack.schemas.models import (
    DisaggregationSpec,
    Model,
    ModelCreate,
    ModelUpdate,
    PDModeEnum,
    RoleResources,
    RoleSpec,
    ScalingSchedule,
    ScalingScheduleRule,
)


def _model(**kwargs):
    base = dict(
        name="m",
        source="local_path",
        local_path="/models/m",
        backend="vLLM",
    )
    base.update(kwargs)
    return ModelCreate(**base)


def _pd(mode=PDModeEnum.VLLM_NIXL):
    return DisaggregationSpec(mode=mode)


@contextmanager
def rejects(fragment):
    """The API's HTTPException carries its text on ``.message``, not on
    ``str()``, so ``pytest.raises(match=...)`` would match the empty string."""
    with pytest.raises(BadRequestException) as excinfo:
        yield
    assert fragment in excinfo.value.message, excinfo.value.message


def test_no_roles_is_untouched():
    validate_roles(_model())


def test_disaggregation_without_roles_is_rejected():
    with rejects("requires roles"):
        validate_roles(_model(disaggregation=_pd()))


def test_plain_multi_role_needs_no_disaggregation():
    # roles without disaggregation is orchestration, not PD.
    validate_roles(
        _model(roles=[RoleSpec(name="prefill"), RoleSpec(name="decode")], replicas=1)
    )


@pytest.mark.parametrize('cpu', [float('inf'), float('-inf'), float('nan'), 0, -1])
def test_router_cpu_request_must_be_finite_and_positive(cpu):
    role = RoleSpec(name='router', resources=RoleResources(cpu=cpu))
    with rejects('CPU request must be'):
        validate_roles(_model(roles=[role]))


@pytest.mark.parametrize('cpu', [None, 0.001, 1.25])
def test_router_accepts_default_or_fractional_cpu(cpu):
    role = RoleSpec(name='router', resources=RoleResources(cpu=cpu))
    validate_roles(_model(roles=[role]))


@pytest.mark.parametrize(
    'memory', [float('nan'), float('inf'), float('-inf'), 'nan', 'inf']
)
def test_router_memory_must_parse_as_integer_bytes(memory):
    with pytest.raises(ValidationError) as error:
        RoleResources(memory=memory)
    assert error.value.errors()[0]['loc'] == ('memory',)


def test_minimal_pd_group_is_accepted():
    validate_roles(
        _model(
            roles=[
                RoleSpec(name="prefill", replicas=3),
                RoleSpec(name="decode"),
                RoleSpec(
                    name="router", cpu_only=True, dependencies=["prefill", "decode"]
                ),
            ],
            disaggregation=_pd(),
            replicas=1,
        )
    )


def test_stopped_pd_group_is_accepted():
    # replicas is the on/off switch, so zero is a stopped group, not an error.
    validate_roles(
        _model(
            roles=[RoleSpec(name="prefill"), RoleSpec(name="decode")],
            disaggregation=_pd(),
            replicas=0,
        )
    )


def test_duplicate_role_name_is_rejected():
    with rejects("Duplicate role name"):
        validate_roles(
            _model(roles=[RoleSpec(name="prefill"), RoleSpec(name="prefill")])
        )


def test_unknown_role_name_is_rejected():
    # The data model allows any name; this validation does not.
    with rejects("Unsupported role name"):
        validate_roles(_model(roles=[RoleSpec(name="unsupported-role")]))


def test_router_is_pinned_to_one_replica():
    with rejects("exactly one replica"):
        validate_roles(
            _model(
                roles=[
                    RoleSpec(name="prefill"),
                    RoleSpec(name="decode"),
                    RoleSpec(name="router", replicas=2),
                ]
            )
        )


def test_motor_kv_conductor_can_declare_cpu_resources():
    validate_roles(
        _model(
            roles=[
                RoleSpec(name="prefill"),
                RoleSpec(name="decode"),
                RoleSpec(name="router", backend="MindIE-Motor"),
                RoleSpec(
                    name="kv-conductor",
                    worker_selector={"pool": "cpu"},
                    resources={"cpu": 2, "memory": 1 << 30},
                ),
            ],
            disaggregation=DisaggregationSpec(
                mode="vllm-ascend-mooncake",
                topology="pd",
                features=["kv_event_routing"],
            ),
            replicas=1,
        )
    )


@pytest.mark.parametrize(
    "conductor_kwargs",
    [
        {"image_name": "example/conductor:1"},
        {"backend": "Custom", "image_name": "example/conductor:1"},
    ],
)
def test_motor_kv_conductor_accepts_explicit_image_override(conductor_kwargs):
    validate_roles(
        _model(
            roles=[
                RoleSpec(name="prefill"),
                RoleSpec(name="decode"),
                RoleSpec(name="router", backend="MindIE-Motor"),
                RoleSpec(name="kv-conductor", **conductor_kwargs),
            ],
            disaggregation=DisaggregationSpec(
                mode="vllm-ascend-mooncake",
                topology="pd",
                features=["kv_event_routing"],
            ),
            replicas=1,
        )
    )


@pytest.mark.parametrize(
    ("conductor_kwargs", "error_pattern"),
    [
        ({"backend": "KV Conductor"}, "inherits its backend from MindIE-Motor"),
        ({"backend": "vLLM"}, "inherits its backend from MindIE-Motor"),
        ({"backend": "Custom"}, "inherits its backend from MindIE-Motor"),
        ({"backend_version": "0.1.0"}, "cannot set backend_version"),
        (
            {"image_name": "example/conductor:1", "backend_version": "0.1.0"},
            "cannot set backend_version",
        ),
        ({"image_name": "   "}, "image_name cannot be blank"),
    ],
)
def test_motor_kv_conductor_rejects_standalone_backend_or_version(
    conductor_kwargs, error_pattern
):
    with rejects(error_pattern):
        validate_roles(
            _model(
                roles=[
                    RoleSpec(name="prefill"),
                    RoleSpec(name="decode"),
                    RoleSpec(name="router", backend="MindIE-Motor"),
                    RoleSpec(name="kv-conductor", **conductor_kwargs),
                ],
                disaggregation=DisaggregationSpec(
                    mode="vllm-ascend-mooncake",
                    topology="pd",
                    features=["kv_event_routing"],
                ),
                replicas=1,
            )
        )


def test_conductor_role_requires_motor_events():
    with rejects("MindIE-Motor KV Event Routing"):
        validate_roles(
            _model(
                roles=[
                    RoleSpec(name="prefill"),
                    RoleSpec(name="decode"),
                    RoleSpec(name="router", backend="MindIE-Motor"),
                    RoleSpec(name="kv-conductor"),
                ],
                disaggregation=_pd(),
                replicas=1,
            )
        )


def test_zero_role_replicas_is_rejected_by_the_schema():
    # Not wanting a role means removing it. A zero would leave dependencies
    # pointing at a role that never appears.
    with pytest.raises(ValueError):
        RoleSpec(name="prefill", replicas=0)


def test_dependency_on_an_undeclared_role_is_rejected():
    with rejects("not declared"):
        validate_roles(
            _model(roles=[RoleSpec(name="prefill", dependencies=["decode"])])
        )


def test_self_dependency_is_rejected():
    with rejects("depend on itself"):
        validate_roles(
            _model(roles=[RoleSpec(name="prefill", dependencies=["prefill"])])
        )


def test_dependency_cycle_is_rejected():
    with rejects("cycle"):
        validate_roles(
            _model(
                roles=[
                    RoleSpec(name="prefill", dependencies=["decode"]),
                    RoleSpec(name="decode", dependencies=["router"]),
                    RoleSpec(name="router", dependencies=["prefill"]),
                ]
            )
        )


@pytest.mark.parametrize("replicas", [2, 3, 8])
def test_model_replicas_above_one_is_rejected(replicas):
    # Not silently read as a multiplier: an implicit mode switch is the thing
    # this rule exists to prevent.
    with rejects("on/off switch"):
        validate_roles(
            _model(
                roles=[RoleSpec(name="prefill"), RoleSpec(name="decode")],
                replicas=replicas,
            )
        )


def test_enabled_scaling_schedule_is_rejected():
    # The scheduler writes model.replicas directly, bypassing this validation,
    # so a window rule holding 3 would break the group at its next tick.
    schedule = ScalingSchedule(
        enabled=True,
        baseline_replicas=1,
        rules=[
            ScalingScheduleRule(
                name="peak", start_cron="0 9 * * *", duration_seconds=32400, replicas=3
            )
        ],
    )
    with rejects("Scheduled scaling"):
        validate_roles(
            _model(
                roles=[RoleSpec(name="prefill"), RoleSpec(name="decode")],
                replicas=1,
                scaling_schedule=schedule,
            )
        )


def test_disabled_scaling_schedule_is_allowed():
    schedule = ScalingSchedule(
        enabled=False,
        baseline_replicas=1,
        rules=[
            ScalingScheduleRule(
                name="peak", start_cron="0 9 * * *", duration_seconds=32400, replicas=3
            )
        ],
    )
    validate_roles(
        _model(
            roles=[RoleSpec(name="prefill"), RoleSpec(name="decode")],
            replicas=1,
            scaling_schedule=schedule,
        )
    )


@pytest.mark.parametrize(
    "roles, expected",
    [
        ([RoleSpec(name="prefill")], "one decode role"),
        ([RoleSpec(name="decode")], "one prefill role"),
        (
            [
                RoleSpec(name="prefill"),
                RoleSpec(name="decode"),
                RoleSpec(name="router"),
            ],
            None,
        ),
    ],
)
def test_disaggregation_requires_one_prefill_and_one_decode(roles, expected):
    model = _model(roles=roles, disaggregation=_pd(), replicas=1)
    if expected is None:
        validate_roles(model)
    else:
        with rejects(expected):
            validate_roles(model)


@pytest.mark.parametrize('mode', [PDModeEnum.VLLM_NIXL, PDModeEnum.VLLM_MOONCAKE])
def test_mismatched_role_backend_is_rejected(mode):
    # A recipe supplies backend-specific connector settings to every role.
    with rejects(f"pd mode '{mode.value}' cannot configure"):
        validate_roles(
            _model(
                roles=[
                    RoleSpec(name="prefill", backend_parameters=['--dph', '--dpl=2']),
                    RoleSpec(
                        name="decode", backend="SGLang", backend_parameters=['--dp=8']
                    ),
                ],
                disaggregation=_pd(mode),
                replicas=1,
            )
        )


def test_model_level_backend_is_checked_too():
    with rejects("cannot configure"):
        validate_roles(
            _model(
                backend="SGLang",
                roles=[RoleSpec(name="prefill"), RoleSpec(name="decode")],
                disaggregation=_pd(PDModeEnum.VLLM_NIXL),
                replicas=1,
            )
        )


def test_custom_mode_permits_a_mixed_engine_group():
    # #5871: vLLM prefill with a different decode engine. Allowed only here,
    # where the user supplies the connection state themselves.
    validate_roles(
        _model(
            roles=[
                RoleSpec(name="prefill", backend="vLLM"),
                RoleSpec(
                    name="decode",
                    backend="Custom",
                    image_name="my/decode:1",
                    run_command="decode-server",
                ),
            ],
            disaggregation=_pd(PDModeEnum.CUSTOM),
            replicas=1,
        )
    )


def test_sglang_mode_accepts_sglang_roles():
    validate_roles(
        _model(
            backend="SGLang",
            roles=[RoleSpec(name="prefill"), RoleSpec(name="decode")],
            disaggregation=_pd(PDModeEnum.SGLANG_MOONCAKE),
            replicas=1,
        )
    )


# --- a sparse PUT is judged against the merged state -----------------------


def _stored(**kwargs):
    """The row a PUT is updating."""
    base = dict(
        name="m",
        source="local_path",
        local_path="/models/m",
        backend="vLLM",
        replicas=1,
    )
    base.update(kwargs)
    return Model(**base)


def _enabled_schedule():
    return ScalingSchedule(
        enabled=True,
        baseline_replicas=1,
        rules=[
            ScalingScheduleRule(
                name="peak", start_cron="0 9 * * *", duration_seconds=32400, replicas=3
            )
        ],
    )


def test_a_sparse_put_cannot_add_a_schedule_to_a_stored_group():
    # The request never mentions `roles`, so judged on its own it looks like a
    # plain model and the schedule would be accepted onto a group — the exact
    # combination the rule forbids, reached by not mentioning the thing that
    # makes it illegal.
    stored = _stored(
        roles=[RoleSpec(name="prefill"), RoleSpec(name="decode")],
        disaggregation=_pd(),
    )
    submitted = ModelUpdate(
        name="m",
        source="local_path",
        local_path="/models/m",
        backend="vLLM",
        replicas=1,
        scaling_schedule=_enabled_schedule(),
    )

    validate_roles(submitted)  # no stored row: passes, which is the hole
    with rejects("Scheduled scaling"):
        validate_roles(submitted, stored=stored)


def test_a_sparse_put_cannot_raise_replicas_on_a_stored_group():
    stored = _stored(
        roles=[RoleSpec(name="prefill"), RoleSpec(name="decode")],
        disaggregation=_pd(),
    )
    submitted = ModelUpdate(
        name="m",
        source="local_path",
        local_path="/models/m",
        backend="vLLM",
        replicas=5,
    )

    with rejects("on/off switch"):
        validate_roles(submitted, stored=stored)


def test_a_submitted_value_still_wins_over_the_stored_one():
    # Removing the roles in the same request must be allowed to make the
    # schedule legal again — the merge is a fallback, not an override.
    stored = _stored(roles=[RoleSpec(name="prefill"), RoleSpec(name="decode")])
    submitted = ModelUpdate(
        name="m",
        source="local_path",
        local_path="/models/m",
        backend="vLLM",
        replicas=3,
        roles=[],
        scaling_schedule=_enabled_schedule(),
    )

    validate_roles(submitted, stored=stored)


def test_a_stored_plain_model_is_unaffected():
    stored = _stored(replicas=3)
    submitted = ModelUpdate(
        name="m",
        source="local_path",
        local_path="/models/m",
        backend="vLLM",
        replicas=3,
        scaling_schedule=_enabled_schedule(),
    )

    validate_roles(submitted, stored=stored)


# --- one flag, two writers, composed --------------------------------------- #


def _cache(enabled=True):
    from gpustack.schemas.models import ExtendedKVCacheConfig

    return ExtendedKVCacheConfig(enabled=enabled)


def test_a_connector_mode_and_an_extended_cache_are_allowed_together():
    """They are complementary, not conflicting. A prefill that can ask a
    shared cache first skips the prefill work for a prefix it already holds,
    and what is left is what disaggregation exists to optimise — so the pair
    is worth more than either alone. GPUStack folds the two connectors into a
    MultiConnector; the engine has always been able to run them."""
    validate_roles(
        _model(
            extended_kv_cache=_cache(),
            roles=[RoleSpec(name="prefill"), RoleSpec(name="decode")],
            disaggregation=_pd(),
        )
    )


def test_one_role_may_take_the_cache_and_the_other_not():
    """The composition is per role, so which sides take a cache is too — and
    the prefill side is the one where it pays."""
    validate_roles(
        _model(
            roles=[
                RoleSpec(name="prefill", extended_kv_cache=_cache()),
                RoleSpec(name="decode", extended_kv_cache=_cache(enabled=False)),
            ],
            disaggregation=_pd(),
        )
    )


def test_custom_mode_has_nothing_to_compose_the_cache_into():
    """`custom` injects no connection state at all — that is its whole
    contract. Quietly injecting a cache connector under a mode that promises
    not to inject anything is the surprise worth rejecting; by hand, both
    still fit in one flag."""
    with rejects("nothing for GPUStack to compose"):
        validate_roles(
            _model(
                extended_kv_cache=_cache(),
                roles=[RoleSpec(name="prefill"), RoleSpec(name="decode")],
                disaggregation=_pd(mode=PDModeEnum.CUSTOM),
            )
        )


def test_custom_mode_without_a_cache_is_fine():
    validate_roles(
        _model(
            roles=[RoleSpec(name="prefill"), RoleSpec(name="decode")],
            disaggregation=_pd(mode=PDModeEnum.CUSTOM),
        )
    )


def test_custom_mode_cache_refusal_names_every_enabled_role():
    with pytest.raises(BadRequestException) as refused:
        validate_roles(
            _model(
                roles=[
                    RoleSpec(name="prefill", extended_kv_cache=_cache()),
                    RoleSpec(name="decode", extended_kv_cache=_cache()),
                ],
                disaggregation=_pd(mode=PDModeEnum.CUSTOM),
            )
        )
    assert "'prefill'" in refused.value.message
    assert "'decode'" in refused.value.message


def test_sglang_never_touched_that_flag_and_is_unaffected():
    """SGLang configures disaggregation through its own --disaggregation-*
    flags, so there was never a clash to compose or to reject."""
    validate_roles(
        _model(
            backend="SGLang",
            extended_kv_cache=_cache(),
            roles=[RoleSpec(name="prefill"), RoleSpec(name="decode")],
            disaggregation=_pd(mode=PDModeEnum.SGLANG_MOONCAKE),
        )
    )


@pytest.mark.parametrize(
    "prefill_params,decode_params",
    [
        (["--data-parallel-size-local", "2"], ["--dpl=1"]),
        (["--dpl=2"], ["--data-parallel-size-local=4"]),
    ],
)
def test_static_hybrid_roles_refuse_explicit_different_local_dp(
    prefill_params, decode_params
):
    with rejects("same local DP"):
        validate_roles(
            _model(
                roles=[
                    RoleSpec(
                        name="prefill", backend_parameters=["--dph", *prefill_params]
                    ),
                    RoleSpec(
                        name="decode",
                        backend_parameters=[
                            "--data-parallel-hybrid-lb",
                            *decode_params,
                        ],
                    ),
                    RoleSpec(name="router"),
                ],
                disaggregation=_pd(PDModeEnum.VLLM_MOONCAKE),
            )
        )


@pytest.mark.parametrize('override', [None, ['--dp=2']])
def test_static_hybrid_roles_use_effective_command_dp(override):
    model = _model(
        roles=[
            RoleSpec(name='prefill', backend_parameters=['--dph', '--dpl=2']),
            RoleSpec(
                name='decode',
                run_command='serve {{model_path}} --data_parallel_size={{DP}}',
                env={'DP': '1'},
                backend_parameters=override,
            ),
            RoleSpec(name='router'),
        ],
        disaggregation=_pd(PDModeEnum.VLLM_MOONCAKE),
    )
    if override is None:
        with rejects('same local DP'):
            validate_roles(model)
    else:
        validate_roles(model)


@pytest.mark.parametrize(
    'flag,hybrid',
    [
        ('data-parallel-size-local', True),
        ('dpl', True),
        ('data-parallel-size', False),
        ('dp', False),
    ],
)
@pytest.mark.parametrize('value', ['invalid', '0', '-1'])
def test_static_hybrid_roles_reject_invalid_explicit_api_dp_size(flag, hybrid, value):
    parameters = [f'--{flag}={value}']
    if hybrid:
        parameters.insert(0, '--dph')
    with rejects('positive integer'):
        validate_roles(
            _model(
                roles=[
                    RoleSpec(name='prefill', backend_parameters=parameters),
                    RoleSpec(name='decode', backend_parameters=['--dph', '--dpl=2']),
                    RoleSpec(name='router'),
                ],
                disaggregation=_pd(PDModeEnum.VLLM_MOONCAKE),
            )
        )


@pytest.mark.parametrize(
    "mode", [PDModeEnum.VLLM_NIXL, PDModeEnum.VLLM_ASCEND_MOONCAKE]
)
def test_dynamic_hybrid_roles_keep_independent_local_dp(mode):
    validate_roles(
        _model(
            roles=[
                RoleSpec(name="prefill", backend_parameters=["--dph", "--dpl=2"]),
                RoleSpec(name="decode", backend_parameters=["--dph", "--dpl=1"]),
                RoleSpec(name="router"),
            ],
            disaggregation=_pd(mode),
        )
    )


def test_static_hybrid_roles_use_inherited_parameters_on_sparse_update():
    model = Model.model_validate(
        _model(
            backend_parameters=["--dph", "--dpl=2"],
            roles=[
                RoleSpec(name="prefill"),
                RoleSpec(name="decode"),
                RoleSpec(name="router"),
            ],
            disaggregation=_pd(PDModeEnum.VLLM_MOONCAKE),
        ).model_dump()
    )
    validate_roles(
        ModelUpdate(
            name=model.name,
            source=model.source,
            local_path=model.local_path,
            description="unchanged layout",
        ),
        model,
    )
    with rejects("same local DP"):
        validate_roles(
            ModelUpdate(
                name=model.name,
                source=model.source,
                local_path=model.local_path,
                roles=[
                    RoleSpec(name="prefill"),
                    RoleSpec(name="decode", backend_parameters=["--dph", "--dpl=1"]),
                    RoleSpec(name="router"),
                ],
            ),
            model,
        )


def test_static_hybrid_hand_written_router_keeps_independent_role_parameters():
    validate_roles(
        _model(
            roles=[
                RoleSpec(name="prefill", backend_parameters=["--dph", "--dpl=2"]),
                RoleSpec(name="decode", backend_parameters=["--dph", "--dpl=1"]),
                RoleSpec(name="router", run_command="my-router"),
            ],
            disaggregation=_pd(PDModeEnum.VLLM_MOONCAKE),
        )
    )


def test_custom_mode_accepts_mindie_motor_and_kv_conductor():
    validate_roles(
        _model(
            roles=[
                RoleSpec(name="prefill"),
                RoleSpec(name="decode"),
                RoleSpec(
                    name="router",
                    backend="MindIE-Motor",
                    image_name="example/custom-motor:dev",
                ),
                RoleSpec(
                    name="kv-conductor",
                    run_command="my-conductor --listen {{worker_ip}}:{{port}}",
                    worker_selector={"pool": "cpu"},
                    resources={"cpu": 2, "memory": 1 << 30},
                ),
            ],
            disaggregation=DisaggregationSpec(mode=PDModeEnum.CUSTOM, topology="pd"),
            replicas=1,
        )
    )


def test_custom_mode_mindie_motor_requires_image_and_rejects_conductor_for_other_routers():
    with rejects("MindIE-Motor in custom transport requires an image"):
        validate_roles(
            _model(
                roles=[
                    RoleSpec(name="prefill"),
                    RoleSpec(name="decode"),
                    RoleSpec(name="router", backend="MindIE-Motor"),
                ],
                disaggregation=DisaggregationSpec(
                    mode=PDModeEnum.CUSTOM, topology="pd"
                ),
                replicas=1,
            )
        )

    with rejects("custom transport with MindIE-Motor"):
        validate_roles(
            _model(
                roles=[
                    RoleSpec(name="prefill"),
                    RoleSpec(name="decode"),
                    RoleSpec(
                        name="router",
                        backend="Custom",
                        image_name="example/router:1",
                        run_command="router --port {{port}}",
                    ),
                    RoleSpec(name="kv-conductor"),
                ],
                disaggregation=DisaggregationSpec(
                    mode=PDModeEnum.CUSTOM, topology="pd"
                ),
                replicas=1,
            )
        )


@pytest.mark.parametrize("gpu_ids", [None, []])
def test_pd_role_rejects_gpus_per_replica_without_gpu_ids(gpu_ids):
    from gpustack.schemas.models import GPUSelector

    with rejects("gpu_selector.gpus_per_replica requires gpu_selector.gpu_ids"):
        validate_roles(
            _model(
                roles=[
                    RoleSpec(
                        name="prefill",
                        gpu_selector=GPUSelector(gpu_ids=gpu_ids, gpus_per_replica=8),
                    ),
                    RoleSpec(name="decode"),
                    RoleSpec(name="router"),
                ],
                disaggregation=_pd(),
                replicas=1,
            )
        )


def test_pd_role_allows_unchanged_stored_count_only_selector_and_rejects_changes():
    from gpustack.schemas.models import GPUSelector, Model

    count_only = GPUSelector(gpu_ids=None, gpus_per_replica=8)
    roles = [
        RoleSpec(name="prefill", gpu_selector=count_only),
        RoleSpec(name="decode"),
        RoleSpec(name="router"),
    ]
    stored = Model(
        id=1,
        name="pd",
        source="local_path",
        local_path="/models/qwen",
        backend="vLLM",
        replicas=1,
        disaggregation=_pd(),
        roles=roles,
    )
    # Unrelated updates (stop, start, role scaling, router env) keep working
    # when the stored role's count-only selector is unchanged.
    validate_roles(
        _model(roles=roles, disaggregation=_pd(), replicas=0),
        stored=stored,
    )
    scaled_roles = [
        RoleSpec(
            name="prefill",
            replicas=2,
            gpu_selector=GPUSelector(gpu_ids=[], gpus_per_replica=8),
        ),
        RoleSpec(name="decode"),
        RoleSpec(name="router", env={"LOG_LEVEL": "debug"}),
    ]
    validate_roles(
        _model(roles=scaled_roles, disaggregation=_pd(), replicas=1),
        stored=stored,
    )

    # Modifying the count-only selector or adding one on another role is rejected.
    modified_roles = [
        RoleSpec(
            name="prefill",
            gpu_selector=GPUSelector(gpu_ids=None, gpus_per_replica=4),
        ),
        RoleSpec(name="decode"),
        RoleSpec(name="router"),
    ]
    with rejects("gpu_selector.gpus_per_replica requires gpu_selector.gpu_ids"):
        validate_roles(
            _model(roles=modified_roles, disaggregation=_pd(), replicas=1),
            stored=stored,
        )


def test_pd_role_allows_gpus_per_replica_with_gpu_type_selector():
    from gpustack.schemas.models import GPUSelector, GPUTypeSelector

    validate_roles(
        _model(
            roles=[
                RoleSpec(
                    name="prefill",
                    gpu_selector=GPUSelector(gpu_ids=[], gpus_per_replica=1),
                    gpu_type_selector=GPUTypeSelector(
                        type="a10g-pool", accelerator_sliced_memory_percentage=25
                    ),
                ),
                RoleSpec(name="decode"),
                RoleSpec(name="router"),
            ],
            disaggregation=_pd(),
            replicas=1,
        )
    )


@pytest.mark.parametrize(
    "selector_kwargs",
    [
        {"gpu_ids": ["worker-1:cuda:0"]},
        {"gpu_ids": ["worker-1:cuda:0"], "gpus_per_replica": 1},
        {"label_selector": {"gpu-tier": "a100"}},
        {"label_selector": {"gpu-tier": "a100"}, "gpus_per_replica": 1},
        {"gpus_per_replica": 2},
    ],
)
def test_pd_rejects_top_level_gpu_selector(selector_kwargs):
    from gpustack.schemas.models import GPUSelector

    with rejects("PD deployments do not support top-level gpu_selector"):
        validate_roles(
            _model(
                gpu_selector=GPUSelector(**selector_kwargs),
                roles=[
                    RoleSpec(name="prefill"),
                    RoleSpec(name="decode"),
                    RoleSpec(name="router"),
                ],
                disaggregation=_pd(),
                replicas=1,
            )
        )


def test_pd_allows_empty_top_level_gpu_selector_and_role_level_selectors():
    from gpustack.schemas.models import GPUSelector

    validate_roles(
        _model(
            gpu_selector=GPUSelector(),
            roles=[
                RoleSpec(
                    name="prefill",
                    gpu_selector=GPUSelector(
                        gpu_ids=["worker-1:cuda:0"], gpus_per_replica=1
                    ),
                ),
                RoleSpec(
                    name="decode",
                    gpu_selector=GPUSelector(label_selector={"gpu-tier": "a100"}),
                ),
                RoleSpec(name="router"),
            ],
            disaggregation=_pd(),
            replicas=1,
        )
    )


def test_pd_legacy_top_level_gpu_selector_allows_unchanged_and_clear_but_rejects_edits():
    from gpustack.schemas.models import GPUSelector, Model, ModelUpdate

    legacy_selector = GPUSelector(gpu_ids=["worker-1:cuda:0"], gpus_per_replica=1)
    roles = [
        RoleSpec(name="prefill"),
        RoleSpec(name="decode"),
        RoleSpec(name="router"),
    ]
    stored = Model(
        id=1,
        name="pd",
        source="local_path",
        local_path="/models/qwen",
        backend="vLLM",
        replicas=1,
        gpu_selector=legacy_selector,
        disaggregation=_pd(),
        roles=roles,
    )

    # Sparse update (omitting gpu_selector) and unchanged echoed selector stay valid.
    validate_roles(
        ModelUpdate(
            name="pd",
            source="local_path",
            local_path="/models/qwen",
            replicas=0,
        ),
        stored=stored,
    )
    validate_roles(
        _model(
            gpu_selector=GPUSelector(
                gpu_ids=["worker-1:cuda:0"], label_selector={}, gpus_per_replica=1
            ),
            roles=[
                RoleSpec(name="prefill", replicas=2),
                RoleSpec(name="decode"),
                RoleSpec(name="router", env={"LOG_LEVEL": "debug"}),
            ],
            disaggregation=_pd(),
            replicas=1,
        ),
        stored=stored,
    )

    # Clearing top-level gpu_selector (migrating to role-level or auto) is allowed.
    validate_roles(
        _model(
            gpu_selector=None,
            roles=[
                RoleSpec(
                    name="prefill",
                    gpu_selector=GPUSelector(
                        gpu_ids=["worker-1:cuda:0"], gpus_per_replica=1
                    ),
                ),
                RoleSpec(name="decode"),
                RoleSpec(name="router"),
            ],
            disaggregation=_pd(),
            replicas=1,
        ),
        stored=stored,
    )

    # Changing the legacy top-level selector is rejected.
    with rejects("PD deployments do not support top-level gpu_selector"):
        validate_roles(
            _model(
                gpu_selector=GPUSelector(
                    gpu_ids=["worker-1:cuda:1"], gpus_per_replica=1
                ),
                roles=roles,
                disaggregation=_pd(),
                replicas=1,
            ),
            stored=stored,
        )

    # Adding a top-level gpu_selector to a stored PD model without one is rejected.
    stored_without_selector = stored.model_copy(update={"gpu_selector": None})
    with rejects("PD deployments do not support top-level gpu_selector"):
        validate_roles(
            _model(
                gpu_selector=legacy_selector,
                roles=roles,
                disaggregation=_pd(),
                replicas=1,
            ),
            stored=stored_without_selector,
        )

    # Converting a standalone model with top-level gpu_selector to PD without
    # clearing top-level gpu_selector is also rejected.
    stored_standalone = stored.model_copy(
        update={"roles": None, "disaggregation": None}
    )
    with rejects("PD deployments do not support top-level gpu_selector"):
        validate_roles(
            _model(
                gpu_selector=legacy_selector,
                roles=roles,
                disaggregation=_pd(),
                replicas=1,
            ),
            stored=stored_standalone,
        )

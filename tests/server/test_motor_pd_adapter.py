from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.schemas.models import PortBand
from gpustack.utils.motor_kv_conductor import (
    MOTOR_ENTRYPOINT,
    MOTOR_IMAGE,
    MOTOR_IMAGE_PLATFORM,
    MOTOR_IMAGE_TAG,
    MOTOR_PROGRAM_VERSION,
    UPSTREAM_MOTOR_IMAGE,
)


def _router(**changes):
    identity = {
        "id": 72,
        "model_id": 12,
        "owner_principal_id": 2,
        "group_id": "pdo",
        "worker_id": 8,
        "restart_count": 0,
        "last_restart_time": None,
        "spec_digest": "pinned",
        "pd_revision_id": 91,
        "port": 40001,
        "named_ports": {
            "management": PortBand(base=40002),
            "prometheus": PortBand(base=40003),
        },
    }
    return SimpleNamespace(**{**identity, **changes})


def test_motor_config_uses_platform_ports_and_launch_fences_private_key():
    from gpustack.server.pd.motor_config import coordinator_config, management_key

    router = _router()
    config = coordinator_config(router)["motor_coordinator_config"]
    assert config["api_config"]["coordinator_api_infer_port"] == 40001
    assert config["api_config"]["coordinator_api_mgmt_port"] == 40002
    assert config["api_config"]["coordinator_obs_port"] == 40003
    assert config["scheduler_config"]["prefill_scheduler_type"] == "load_balance"
    assert (
        config["scheduler_config"]["enable_pd_separation_fallback_to_hybrid"] is False
    )
    key = management_key("server-test-secret", router)
    assert len(key) == 64 and key not in str(config)
    assert key != management_key("server-test-secret", _router(pd_revision_id=92))
    assert key != management_key("server-test-secret", _router(restart_count=1))
    with pytest.raises(ValueError, match="distinct"):
        coordinator_config(_router(port=40003))


@pytest.mark.parametrize("enabled", [False, True])
def test_motor_coordinator_config_uses_hybrid_fallback_opt_in(enabled):
    from gpustack.server.pd.motor_config import coordinator_config

    config = coordinator_config(_router(), hybrid_fallback=enabled)
    scheduler = config["motor_coordinator_config"]["scheduler_config"]
    assert scheduler["enable_pd_separation_fallback_to_hybrid"] is enabled


@pytest.mark.parametrize(
    "mode,topology,backend,frozen_adapter,enabled",
    [
        ("vllm-ascend-mooncake", None, "MindIE-Motor", None, True),
        ("vllm-ascend-mooncake", "pd", "MindIE-Motor", None, True),
        ("vllm-ascend-mooncake", "epd", "MindIE-Motor", None, False),
        ("vllm-ascend-mooncake", "pd", "vLLM Router", None, False),
        ("vllm-ascend-mooncake", "pd", None, None, False),
        ("vllm-nixl", "pd", "MindIE-Motor", None, False),
        ("vllm-ascend-mooncake", "pd", "vLLM Router", "motor_v1", True),
        ("vllm-ascend-mooncake", "pd", "MindIE-Motor", "vllm_router", False),
    ],
)
def test_motor_hybrid_fallback_uses_bound_adapter_or_unbound_role(
    mode, topology, backend, frozen_adapter, enabled
):
    from gpustack.schemas.models import DisaggregationSpec, Model, RoleSpec
    from gpustack.server.pd.mode_catalog import get_pd_mode
    from gpustack.server.pd.motor_config import (
        motor_hybrid_fallback_enabled,
        motor_mode_spec,
    )

    model = Model(
        roles=[RoleSpec(name="router", backend=backend)] if backend else [],
        disaggregation=DisaggregationSpec(
            mode=mode, topology=topology, features=["hybrid_fallback"]
        ),
    )
    if frozen_adapter is not None:
        frozen_mode = get_pd_mode(mode)
        model._frozen_pd_mode = (
            motor_mode_spec(frozen_mode)
            if frozen_adapter == "motor_v1"
            else frozen_mode
        )
    assert motor_hybrid_fallback_enabled(model) is enabled

    model.disaggregation.features.clear()
    assert motor_hybrid_fallback_enabled(model) is False
    model.disaggregation = None
    assert motor_hybrid_fallback_enabled(model) is False


def test_motor_preserves_unchanged_member_ids_and_never_reuses_retired_ids():
    from gpustack.server.pd.motor_membership import allocate_ids

    sources = {"p1": {"role": "prefill"}, "d1": {"role": "decode"}}
    state, desired = allocate_ids(None, sources)
    saved_ids = {entry["role"]: entry["id"] for entry in desired}
    updated = {"p2": {"role": "prefill"}, "d1": {"role": "decode"}}
    next_state, replacement = allocate_ids(state, updated)
    assert next_state.next_id == state.next_id + 1
    ids = {entry["role"]: entry["id"] for entry in replacement}
    assert ids["decode"] == saved_ids["decode"]
    assert ids["prefill"] > max(saved_ids.values())


@pytest.mark.parametrize('port', [None, 0, 65536, 40100])
def test_motor_membership_rejects_invalid_prefill_event_port(port):
    from gpustack.server.pd.motor_membership import desired_sources

    router = _router()
    prefill = _router(
        id=73,
        role='prefill',
        state='running',
        port=40100,
        named_ports={'kv_events': PortBand.model_construct(base=port)},
        distributed_servers=None,
        gpu_indexes=[0],
    )
    model = SimpleNamespace(name='test-model', roles=[], backend_parameters=[])
    with pytest.raises(ValueError, match='reserved Prefill event port'):
        desired_sources(model, router, [prefill], {8: '10.1.0.4'}, affinity=True)


@pytest.mark.asyncio
async def test_motor_reconcile_updates_only_its_namespace(monkeypatch):
    from unittest.mock import Mock

    from gpustack.schemas.motor import MotorMembershipState
    from gpustack.server.pd import motor_membership

    router = _router(
        adapter_state={
            "motor_v1": MotorMembershipState(
                next_id=8,
                identities={"prefill": 7},
                conductor_endpoint="10.1.0.4:40100",
            ).model_dump(mode="json"),
            "another_adapter": {"generation": 1},
        }
    )
    session = SimpleNamespace(add=Mock(), commit=AsyncMock(), rollback=AsyncMock())
    sources = {"prefill": {"role": "prefill"}, "decode": {"role": "decode"}}
    monkeypatch.setattr(
        motor_membership,
        "_control_inputs",
        AsyncMock(return_value=(router, sources, False)),
    )

    reservation = await motor_membership.reserve_membership(
        session, router.model_id, router.id, "test-root"
    )
    assert router.adapter_state["motor_v1"]["identities"] == {"prefill": 7, "decode": 8}
    assert router.adapter_state["another_adapter"] == {"generation": 1}

    router.adapter_state = {
        **router.adapter_state,
        "another_adapter": {"generation": 2},
    }
    router.restart_count += 1
    assert not await motor_membership.confirm_membership(session, reservation)
    assert router.adapter_state["motor_v1"]["confirmed_fingerprint"] is None
    session.rollback.assert_awaited_once()

    next_reservation = await motor_membership.reserve_membership(
        session, router.model_id, router.id, "test-root"
    )
    assert await motor_membership.confirm_membership(session, next_reservation)
    assert router.adapter_state["another_adapter"] == {"generation": 2}
    assert router.adapter_state["motor_v1"]["conductor_endpoint"] == "10.1.0.4:40100"
    assert router.adapter_state["motor_v1"]["confirmed_fingerprint"] == (
        next_reservation.desired_fingerprint
    )


@pytest.mark.asyncio
async def test_motor_records_failed_outcome_and_continues_after_router_database_error(
    monkeypatch, caplog
):
    from unittest.mock import MagicMock

    from sqlalchemy.exc import OperationalError

    from gpustack.schemas.models import ModelInstance
    from gpustack.server.pd import motor_membership, membership as pd_membership
    from gpustack.server.pd.motor_config import launch_fence

    eligible = dict(
        role='router', state='running', deleted_at=None, draining_since=None
    )
    router, next_router = _router(**eligible), _router(id=74, **eligible)
    model = SimpleNamespace(id=router.model_id)
    session = SimpleNamespace(bind=object(), commit=AsyncMock())
    failed_control, next_control, client = MagicMock(), MagicMock(), MagicMock()
    controls = iter([failed_control, next_control])
    monkeypatch.setattr(
        motor_membership, 'AsyncSession', lambda **kwargs: next(controls)
    )
    monkeypatch.setattr(
        motor_membership.aiohttp, 'ClientSession', lambda **kwargs: client
    )
    reserved = motor_membership.Reservation(
        model.id,
        next_router.id,
        launch_fence(next_router),
        'next-fingerprint',
        [{'role': 'prefill'}, {'role': 'decode'}],
    )
    reserve = AsyncMock(
        side_effect=[
            OperationalError(None, None, RuntimeError('lock failed')),
            reserved,
        ]
    )
    monkeypatch.setattr(motor_membership, 'reserve_membership', reserve)
    monkeypatch.setattr(ModelInstance, 'one_by_id', AsyncMock(return_value=next_router))
    monkeypatch.setattr(
        motor_membership, 'reconcile_membership', AsyncMock(return_value=True)
    )
    monkeypatch.setattr(motor_membership, 'control_ready', AsyncMock(return_value=True))
    confirm = AsyncMock(return_value=True)
    monkeypatch.setattr(motor_membership, 'confirm_membership', confirm)
    dial = AsyncMock(return_value=('10.1.0.4', None, None))

    pd_membership.record(model.id, pd_membership.MembershipOutcome(ok=True))
    try:
        await motor_membership.reconcile_motor_router(
            session, model, [router, next_router], dial
        )
        assert reserve.await_count == 2
        failed_control.__aexit__.assert_awaited_once()
        confirm.assert_awaited_once_with(next_control.__aenter__.return_value, reserved)
        assert not pd_membership.outcome_for(model.id).ok
        assert 'OperationalError' in caplog.text
        assert 'lock failed' not in caplog.text
    finally:
        pd_membership.forget(model.id)


@pytest.mark.asyncio
async def test_motor_ctl_requires_readback_before_ready():
    from gpustack.server.pd.motor_membership import control_ready, reconcile_membership

    members = [
        {
            "id": 1,
            "job_name": "gpustack-p",
            "model_name": "m",
            "role": "prefill",
            "endpoints": {
                "10.1.0.4": {"0": {"id": 0, "ip": "10.1.0.4", "business_port": "40100"}}
            },
        }
    ]
    empty = {"count": 0, "instances": []}
    full = {"count": 1, "instances": members}
    answers = iter([empty, {"status": "success"}, full, {"ready": True}])
    requests = []

    class Response:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def json(self):
            return next(answers)

    def request(method, url, **kwargs):
        requests.append((method, url, kwargs))
        return Response()

    client = SimpleNamespace(request=request)
    assert await reconcile_membership(client, "http://motor:40002", "test-key", members)
    assert await control_ready(client, "http://motor:40002")
    assert requests[1][2]["json"]["event"] == "set"
    assert requests[0][2]["headers"]["X-Motor-Management-Key"] == "test-key"


@pytest.mark.parametrize(
    ('selection', 'version', 'platform', 'failure'),
    [
        ('auto', None, 'linux/arm64', None),
        ('pin', MOTOR_PROGRAM_VERSION, 'linux/arm64', None),
        ('inherit', None, 'linux/arm64', None),
        ('pin', '3.2.0', 'linux/arm64', 'router_catalog_image_unavailable'),
        ('auto', None, 'linux/amd64', 'router_catalog_image_unavailable'),
        ('alias', MOTOR_PROGRAM_VERSION, 'linux/arm64', 'router_incompatible'),
    ],
)
def test_motor_recipe_resolves_the_verified_cpu_image_and_management_ports(
    selection, version, platform, failure
):
    from gpustack.schemas.models import ModelCreate
    from gpustack.server.pd.mode_resolver import resolve_pd_deployment
    from tests.pd_role_catalog import role_catalog

    builtin_name = 'MindIE-Motor'
    backend_name = 'alias-custom' if selection == 'alias' else builtin_name
    model = ModelCreate.model_validate(
        {
            "name": "example",
            "source": "local_path",
            "local_path": "/model",
            "backend": "vLLM",
            "env": {"ASCEND_RT_VISIBLE_DEVICES": "1"},
            "disaggregation": {
                "mode": "vllm-ascend-mooncake",
                "features": ["kv_event_routing"] if selection == "inherit" else [],
            },
            "roles": [
                {"name": "prefill"},
                {"name": "decode"},
                {
                    "name": "router",
                    "backend": None if selection == "inherit" else backend_name,
                    "backend_version": version,
                },
            ],
        }
    )
    runner = SimpleNamespace(
        backend="cann",
        backend_variant="910b",
        service_version="0.30.0",
        docker_image="example/ascend-engine:0.30.0",
        platform=platform,
        image_manifest_digest="sha256:" + "0" * 64,
        dependencies={"mooncake-transfer-engine": "1"},
        bundles=[],
    )
    resolution = resolve_pd_deployment(
        model,
        {"ascend"},
        {},
        {"vLLM": [runner]},
        role_catalog=role_catalog(),
        router_platforms={platform},
        conductor_platforms={platform},
    )
    if failure:
        assert resolution.status == "mismatch", resolution.reasons
        assert resolution.plan is None
        candidates = [c for c in resolution.candidates if c.router == builtin_name]
        assert len(candidates) == 1
        assert all(
            any(reason.code == failure for reason in candidate.reasons)
            for candidate in candidates
        ), candidates
        return
    assert resolution.status == "satisfied", resolution.reasons
    router = resolution.plan.roles["router"]
    assert router.image_name == MOTOR_IMAGE
    assert router.pull_reference == MOTOR_IMAGE
    assert router.entrypoint == list(MOTOR_ENTRYPOINT)
    assert router.bundle.version == MOTOR_PROGRAM_VERSION
    assert router.backend_version == (version or MOTOR_PROGRAM_VERSION)
    assert "conductor_query" in router.capabilities
    assert "ASCEND_RT_VISIBLE_DEVICES" not in router.env
    assert {port.name for port in router.ports} == {"management", "prometheus"}
    assert resolution.plan.mode_spec.router.adapter == "motor_v1"
    assert resolution.plan.mode_spec.router.health_path == "/v1/models"


def test_motor_tuning_rejects_an_empty_value_before_a_valid_token():
    from gpustack.utils.motor_parameters import parse_motor_parameters

    with pytest.raises(ValueError, match="--log-level requires"):
        parse_motor_parameters(["--log-level", "", "debug"])


@pytest.mark.parametrize(
    "argv",
    [
        ["--log-level=INFO ", "--kv-affinity-hit-rate-threshold=0.7 "],
        ["--log-level", " INFO ", "--kv-affinity-hit-rate-threshold", " 0.7 "],
    ],
)
def test_motor_tuning_accepts_padded_tokens_in_saved_plans(argv):
    from gpustack.utils.motor_parameters import parse_motor_parameters

    expected = {"log_level": "INFO", "kv_affinity_hit_rate_threshold": 0.7}
    assert parse_motor_parameters(argv) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("hybrid_fallback", [False, True])
async def test_private_motor_launch_requires_worker_and_exact_fence(
    monkeypatch, config, hybrid_fallback
):
    from fastapi import Response

    from gpustack.api.exceptions import ConflictException, ForbiddenException
    from gpustack.routes import model_instances
    from gpustack.schemas.models import Model, ModelInstance
    from gpustack.schemas.principals import PrincipalType
    from gpustack.server.pd.motor_config import launch_fence, management_key

    instance = _router(
        state="starting",
        role="router",
        deleted_at=None,
        draining_since=None,
        cluster_id=5,
    )
    user = SimpleNamespace(
        kind=PrincipalType.SYSTEM, worker=SimpleNamespace(id=8, cluster_id=5)
    )
    ctx = SimpleNamespace(user=user)
    live_model = SimpleNamespace(owner_principal_id=2)
    monkeypatch.setattr(ModelInstance, "one_by_id", AsyncMock(return_value=instance))
    monkeypatch.setattr(Model, "one_by_id", AsyncMock(return_value=live_model))
    monkeypatch.setattr(
        model_instances, "bound_member_may_launch", lambda model, item: True
    )
    locked = SimpleNamespace(
        plan=SimpleNamespace(
            mode_spec=SimpleNamespace(router=SimpleNamespace(adapter="motor_v1")),
            roles={"router": SimpleNamespace(backend_parameters=[])},
            features=["hybrid_fallback"] if hybrid_fallback else [],
        )
    )
    monkeypatch.setattr(
        model_instances, "get_pd_execution_config", AsyncMock(return_value=locked)
    )
    query = {
        "session": None,
        "ctx": ctx,
        "id": instance.id,
        "response": Response(),
        "group_id": instance.group_id,
        "pd_revision_id": instance.pd_revision_id,
        "restart_count": 0,
        "spec_digest": instance.spec_digest,
    }
    with pytest.raises(ConflictException):
        await model_instances.get_motor_router_launch_config(
            **{**query, "restart_count": 1}
        )
    user.worker.id = 9
    with pytest.raises(ForbiddenException):
        await model_instances.get_motor_router_launch_config(**query)
    user.worker.id = 8

    material = await model_instances.get_motor_router_launch_config(**query)
    assert query["response"].headers["cache-control"] == "no-store"
    assert material["launch_identity"] == launch_fence(instance)
    assert material["management_key"] == management_key(config.jwt_secret_key, instance)
    assert material["management_key"] not in str(material["coordinator_config"])
    scheduler = material["coordinator_config"]["motor_coordinator_config"][
        "scheduler_config"
    ]
    assert scheduler["enable_pd_separation_fallback_to_hybrid"] is hybrid_fallback

    router = locked.plan.roles["router"]
    router.backend_parameters = ["--log-level", " debug "]
    material = await model_instances.get_motor_router_launch_config(**query)
    coordinator = material["coordinator_config"]["motor_coordinator_config"]
    assert coordinator["logging_config"]["log_level"] == "DEBUG"

    router.backend_parameters = [
        "--log-level=INFO --kv-affinity-hit-rate-threshold=0.7"
    ]
    with pytest.raises(ConflictException):
        await model_instances.get_motor_router_launch_config(**query)


def test_motor_counts_claimed_devices_when_gpu_indexes_are_not_reported():
    from gpustack.server.pd.motor_membership import desired_sources

    router = _router()
    prefill = _router(
        id=73,
        role='prefill',
        state='running',
        port=40100,
        named_ports={},
        distributed_servers=None,
        gpu_indexes=[],
        computed_resource_claim=SimpleNamespace(vram={0: 1, 1: 1}),
    )
    model = SimpleNamespace(name='test-model', roles=[], backend_parameters=[])
    (source,) = desired_sources(
        model, router, [prefill], {8: '10.1.0.4'}, affinity=False
    ).values()
    assert source['parallel_config'] == {'tp_size': 2, 'dp_size': 1}


@pytest.mark.asyncio
async def test_motor_router_without_an_address_waits_without_committing_the_caller(
    monkeypatch, caplog
):
    from unittest.mock import MagicMock

    from gpustack.schemas.models import ModelInstance
    from gpustack.server.pd import motor_membership, membership as pd_membership
    from gpustack.server.pd.motor_config import launch_fence

    router = _router(
        role='router', state='running', deleted_at=None, draining_since=None
    )
    model = SimpleNamespace(id=router.model_id)
    session = SimpleNamespace(bind=object(), commit=AsyncMock())
    monkeypatch.setattr(motor_membership, 'AsyncSession', lambda **kwargs: MagicMock())
    reserved = motor_membership.Reservation(
        model.id, router.id, launch_fence(router), 'fingerprint', []
    )
    monkeypatch.setattr(
        motor_membership, 'reserve_membership', AsyncMock(return_value=reserved)
    )
    monkeypatch.setattr(ModelInstance, 'one_by_id', AsyncMock(return_value=router))
    reconcile = AsyncMock(return_value=True)
    monkeypatch.setattr(motor_membership, 'reconcile_membership', reconcile)
    try:
        await motor_membership.reconcile_motor_router(
            session, model, [router], AsyncMock(return_value=(None, None, None))
        )
        session.commit.assert_not_awaited()
        reconcile.assert_not_awaited()
        assert not pd_membership.outcome_for(model.id).ok
        assert 'TypeError' not in caplog.text
        assert 'Motor Router address is not known yet' in caplog.text
    finally:
        pd_membership.forget(model.id)


@pytest.mark.parametrize(
    ('backend_version', 'manifest_digest', 'expected_status'),
    [
        (None, None, 'satisfied'),
        ('0.32.0', None, 'satisfied'),
        (None, 'sha256:' + '0' * 64, 'satisfied'),
        ('0.32.0', 'sha256:' + '0' * 64, 'satisfied'),
    ],
)
def test_motor_kv_events_arm64_runner_without_manifest_digest_is_not_mismatch(
    backend_version, manifest_digest, expected_status
):
    from gpustack.schemas.models import ModelCreate
    from gpustack.server.pd.mode_resolver import (
        resolution_can_commit,
        resolve_pd_deployment,
    )
    from tests.pd_role_catalog import role_catalog

    model = ModelCreate.model_validate(
        {
            'name': 'example',
            'source': 'local_path',
            'local_path': '/model',
            'backend': 'vLLM',
            'backend_version': backend_version,
            'disaggregation': {
                'mode': 'vllm-ascend-mooncake',
                'features': ['kv_event_routing'],
            },
            'roles': [
                {'name': 'prefill'},
                {'name': 'decode'},
                {'name': 'router', 'backend': 'MindIE-Motor'},
            ],
        }
    )
    runner = SimpleNamespace(
        backend='cann',
        backend_variant='910b',
        service_version='0.32.0',
        docker_image='gpustack/runner:cann8.3-910b-vllm0.32.0',
        platform='linux/arm64',
        image_manifest_digest=manifest_digest,
        dependencies={
            'mooncake-transfer-engine': '1',
            'vllm-ascend': '0.32.0',
        },
        bundles=[],
    )
    resolution = resolve_pd_deployment(
        model,
        {'ascend'},
        {},
        {'vLLM': [runner]},
        role_catalog=role_catalog(),
        router_platforms={'linux/arm64'},
        conductor_platforms={'linux/arm64'},
    )
    assert resolution.status == expected_status, resolution.reasons
    assert resolution.plan is not None
    assert resolution_can_commit(resolution)
    assert not any(
        reason.code == 'motor_events_engine_unverified' for reason in resolution.reasons
    )
    assert resolution.reasons == []


def test_motor_kv_events_reports_accurate_engine_unverified_reasons():
    from gpustack.schemas.models import ModelCreate
    from gpustack.schemas.pd_mode_resolution import PDImageArtifact, PDResolvedRole
    from gpustack.server.pd.mode_catalog import load_pd_mode_catalog
    from gpustack.server.pd.mode_resolver import (
        resolution_can_commit,
        resolve_pd_deployment,
    )
    from gpustack.server.pd.recipe_features import resolve_motor_conductor
    from gpustack.validation.pd.effective import PDRoleConflict
    from tests.pd_role_catalog import role_catalog

    # 1. Wrong platform on official runner (linux/amd64)
    amd64_model = ModelCreate.model_validate(
        {
            'name': 'example',
            'source': 'local_path',
            'local_path': '/model',
            'backend': 'vLLM',
            'backend_version': '0.32.0',
            'disaggregation': {
                'mode': 'vllm-ascend-mooncake',
                'recipe_revision': 2,
                'features': ['kv_event_routing'],
            },
            'roles': [
                {'name': 'prefill'},
                {'name': 'decode'},
                {'name': 'router', 'backend': 'MindIE-Motor'},
            ],
        }
    )
    amd64_runner = SimpleNamespace(
        backend='cann',
        backend_variant='910b',
        service_version='0.32.0',
        docker_image='example/ascend-engine',
        platform='linux/amd64',
        image_manifest_digest='sha256:' + '0' * 64,
        dependencies={'mooncake-transfer-engine': '1', 'vllm-ascend': '0.32.0'},
        bundles=[],
    )
    amd64_res = resolve_pd_deployment(
        amd64_model,
        {'ascend'},
        {},
        {'vLLM': [amd64_runner]},
        role_catalog=role_catalog(),
        router_platforms={'linux/arm64'},
        conductor_platforms={'linux/arm64'},
    )
    assert amd64_res.status == 'mismatch'
    assert amd64_res.plan is not None
    assert resolution_can_commit(amd64_res)
    platform_reasons = [
        r for r in amd64_res.reasons if r.code == 'motor_events_engine_unverified'
    ]
    assert {r.role for r in platform_reasons} == {'prefill', 'decode'}
    assert all(
        r.message
        == (
            'Motor KV Events requires an ARM64 vLLM-Ascend Runner '
            '(current platform: linux/amd64).'
        )
        for r in platform_reasons
    )

    # 2. Custom image (image_source != 'runner') stays non-blocking with accurate
    # message.
    # 2a. Custom image with no runner match (artifact.platform is None) and explicit
    # router image.
    custom_model = ModelCreate.model_validate(
        {
            'name': 'example',
            'source': 'local_path',
            'local_path': '/model',
            'backend': 'vLLM',
            'disaggregation': {
                'mode': 'vllm-ascend-mooncake',
                'recipe_revision': 2,
                'features': ['kv_event_routing'],
            },
            'roles': [
                {'name': 'prefill', 'image_name': 'example/custom-vllm-ascend:0.32.0'},
                {'name': 'decode', 'image_name': 'example/custom-vllm-ascend:0.32.0'},
                {
                    'name': 'router',
                    'backend': 'MindIE-Motor',
                    'image_name': MOTOR_IMAGE,
                },
            ],
        }
    )
    custom_res = resolve_pd_deployment(
        custom_model,
        {'ascend'},
        {},
        {},
        role_catalog=role_catalog(),
        router_platforms={'linux/arm64'},
        conductor_platforms={'linux/arm64'},
    )
    assert custom_res.status == 'mismatch'
    assert custom_res.plan is not None
    assert resolution_can_commit(custom_res)
    custom_reasons = [
        r for r in custom_res.reasons if r.code == 'motor_events_engine_unverified'
    ]
    assert {r.role for r in custom_reasons} == {'prefill', 'decode'}
    assert all(
        r.message
        == (
            'Motor KV Events is only verified with official vLLM-Ascend '
            'Runner images. Please review the configuration.'
        )
        for r in custom_reasons
    )

    # 2b. Role-pinned image_name matching an ARM64 runner (image_source == 'role')
    pinned_image_model = ModelCreate.model_validate(
        {
            'name': 'example',
            'source': 'local_path',
            'local_path': '/model',
            'backend': 'vLLM',
            'disaggregation': {
                'mode': 'vllm-ascend-mooncake',
                'recipe_revision': 2,
                'features': ['kv_event_routing'],
            },
            'roles': [
                {'name': 'prefill', 'image_name': 'example/ascend-engine'},
                {'name': 'decode', 'image_name': 'example/ascend-engine'},
                {'name': 'router', 'backend': 'MindIE-Motor'},
            ],
        }
    )
    arm64_runner = SimpleNamespace(
        backend='cann',
        backend_variant='910b',
        service_version='0.32.0',
        docker_image='example/ascend-engine',
        platform='linux/arm64',
        image_manifest_digest='sha256:' + '0' * 64,
        dependencies={'mooncake-transfer-engine': '1', 'vllm-ascend': '0.32.0'},
        bundles=[],
    )
    pinned_res = resolve_pd_deployment(
        pinned_image_model,
        {'ascend'},
        {},
        {'vLLM': [arm64_runner]},
        role_catalog=role_catalog(),
        router_platforms={'linux/arm64'},
        conductor_platforms={'linux/arm64'},
    )
    assert pinned_res.status == 'mismatch'
    assert pinned_res.plan is not None
    assert resolution_can_commit(pinned_res)
    pinned_reasons = [
        r for r in pinned_res.reasons if r.code == 'motor_events_engine_unverified'
    ]
    assert {r.role for r in pinned_reasons} == {'prefill', 'decode'}
    assert all(
        r.message
        == (
            'Motor KV Events is only verified with official vLLM-Ascend '
            'Runner images. Please review the configuration.'
        )
        for r in pinned_reasons
    )

    # 3. Direct resolve_motor_conductor checks for version below >=0.30.0,
    # unparseable version, and missing artifact.
    catalog = load_pd_mode_catalog()
    [motor_recipe] = [
        recipe
        for recipe in catalog.recipes['vllm-ascend-mooncake']
        if recipe.router == 'MindIE-Motor'
    ]
    motor_role_catalog = role_catalog().with_motor_coverage(motor_recipe.motor_images)
    compatible_engines = [
        ('vllm-ascend', '0.32.0', 'a2'),
        ('vllm-ascend', '0.32.0', 'a2'),
    ]
    router_role = PDResolvedRole(
        backend='MindIE-Motor',
        backend_version=MOTOR_PROGRAM_VERSION,
        image_name=MOTOR_IMAGE,
        image_source='role_catalog',
        command_source='recipe',
        artifact=PDImageArtifact(
            image_name=MOTOR_IMAGE,
            platform=MOTOR_IMAGE_PLATFORM,
        ),
    )

    def _runner_role(version: str | None, *, has_artifact: bool = True):
        return PDResolvedRole(
            backend='vLLM',
            backend_version=version,
            image_name='example/ascend-engine' if has_artifact else None,
            image_source='runner' if has_artifact else None,
            command_source='recipe',
            artifact=(
                PDImageArtifact(
                    image_name='example/ascend-engine',
                    platform='linux/arm64',
                    manifest_digest=None,
                )
                if has_artifact
                else None
            ),
        )

    # 3a. Version below >=0.30.0
    below_issues = []
    resolve_motor_conductor(
        motor_recipe,
        ['kv_event_routing'],
        {
            'prefill': _runner_role('0.29.0'),
            'decode': _runner_role('0.29.0'),
            'router': router_role,
        },
        amd64_model,
        None,
        role_catalog=motor_role_catalog,
        platforms={'linux/arm64'},
        engines=compatible_engines,
        issues=below_issues,
    )
    assert [r.code for r in below_issues] == [
        'motor_events_engine_unverified',
        'motor_events_engine_unverified',
    ]
    assert all(
        r.message
        == 'Motor KV Events requires vLLM-Ascend >=0.30.0 (current version: 0.29.0).'
        for r in below_issues
    )

    # 3b. Unparseable/unknown version
    unknown_issues = []
    resolve_motor_conductor(
        motor_recipe,
        ['kv_event_routing'],
        {
            'prefill': _runner_role('custom-nightly'),
            'decode': _runner_role(None),
            'router': router_role,
        },
        amd64_model,
        None,
        role_catalog=motor_role_catalog,
        platforms={'linux/arm64'},
        engines=compatible_engines,
        issues=unknown_issues,
    )
    assert [r.code for r in unknown_issues] == [
        'motor_events_engine_unverified',
        'motor_events_engine_unverified',
    ]
    assert all(
        r.message
        == 'Unable to confirm vLLM-Ascend version satisfies >=0.30.0 for Motor KV Events.'
        for r in unknown_issues
    )

    # 3c. Missing artifact raises PDRoleConflict
    with pytest.raises(PDRoleConflict) as exc_info:
        resolve_motor_conductor(
            motor_recipe,
            ['kv_event_routing'],
            {
                'prefill': _runner_role('0.32.0', has_artifact=False),
                'decode': _runner_role('0.32.0'),
                'router': router_role,
            },
            amd64_model,
            None,
            role_catalog=motor_role_catalog,
            platforms={'linux/arm64'},
            engines=compatible_engines,
            issues=[],
        )
    assert exc_info.value.reason.code == 'motor_events_engine_unverified'
    assert (
        exc_info.value.reason.message
        == 'Motor KV Events requires an ARM64 vLLM-Ascend >=0.30.0 Runner.'
    )
    assert exc_info.value.reason.role == 'prefill'


@pytest.mark.asyncio
async def test_motor_control_inputs_locks_instances_in_pk_order_without_one_by_id(
    monkeypatch,
):
    from gpustack.schemas.models import (
        DisaggregationSpec,
        Model,
        ModelInstance,
        PDRevisionState,
    )
    from gpustack.server.pd import (
        motor_membership,
        mode_catalog as pd_mode_catalog,
        router_membership as pd_router_membership,
    )
    from gpustack.server.pd import runtime as pd_runtime

    model = SimpleNamespace(
        id=12,
        name="m",
        cluster_id=1,
        owner_principal_id=2,
        replicas=1,
        roles=[],
        backend_parameters=[],
        disaggregation=DisaggregationSpec(mode="vllm-ascend-mooncake", features=[]),
        pd_revision_state=PDRevisionState(running_revision_id=91, execution_id="pdo"),
    )
    prefill = _router(
        id=10,
        role="prefill",
        state="running",
        cluster_id=1,
        group_id="12-pdo",
        deleted_at=None,
        draining_since=None,
        port=40100,
        distributed_servers=None,
        gpu_indexes=[0],
    )
    decode = _router(
        id=20,
        role="decode",
        state="running",
        cluster_id=1,
        group_id="12-pdo",
        deleted_at=None,
        draining_since=None,
        port=40200,
        distributed_servers=None,
        gpu_indexes=[1],
    )
    router = _router(
        id=72,
        role="router",
        state="running",
        cluster_id=1,
        group_id="12-pdo",
        deleted_at=None,
        draining_since=None,
    )
    lock_calls = []

    async def load_model(session, model_id, *, for_update=False, refresh=False):
        lock_calls.append(("model", model_id, for_update, refresh))
        return model

    async def load_members(session, field, value, *, refresh=False, for_update=False):
        lock_calls.append(("members", field, value, for_update, refresh))
        return [prefill, decode, router]

    one_instance = AsyncMock(
        side_effect=AssertionError("ModelInstance.one_by_id must not be called")
    )
    monkeypatch.setattr(Model, "one_by_id", AsyncMock(side_effect=load_model))
    monkeypatch.setattr(ModelInstance, "one_by_id", one_instance)
    monkeypatch.setattr(
        ModelInstance, "all_by_field", AsyncMock(side_effect=load_members)
    )
    monkeypatch.setattr(
        pd_runtime, "load_pd_execution_model", AsyncMock(return_value=model)
    )
    monkeypatch.setattr(
        pd_mode_catalog,
        "pd_mode_for_model",
        lambda _m: SimpleNamespace(router=SimpleNamespace(adapter="motor_v1")),
    )
    monkeypatch.setattr(
        pd_router_membership,
        "router_worker_ips",
        AsyncMock(return_value={8: "10.1.0.4"}),
    )

    found_router, sources, hybrid_fallback = await motor_membership._control_inputs(
        SimpleNamespace(), model.id, router.id
    )

    assert found_router is router
    assert len(sources) == 2
    assert hybrid_fallback is False
    one_instance.assert_not_awaited()
    assert lock_calls == [
        ("model", 12, True, True),
        ("members", "model_id", 12, True, True),
    ]

    with pytest.raises(ValueError, match="no longer active"):
        await motor_membership._control_inputs(SimpleNamespace(), model.id, 999)
    one_instance.assert_not_awaited()


@pytest.mark.parametrize(
    "image",
    [
        MOTOR_IMAGE,
        f"docker.io/{MOTOR_IMAGE}",
        UPSTREAM_MOTOR_IMAGE,
        f"docker.io/{UPSTREAM_MOTOR_IMAGE}",
    ],
)
def test_motor_standalone_artifact_accepts_mirrored_and_upstream_references(image):
    from gpustack.server.pd.role_resolution import _standalone_router_artifact

    artifact = _standalone_router_artifact(image, "linux/arm64")
    assert artifact.image_name == image
    assert artifact.pull_reference == image
    assert artifact.platform == "linux/arm64"
    assert artifact.bundles and artifact.bundles[0].name == "motor"
    assert artifact.bundles[0].version == MOTOR_PROGRAM_VERSION


def test_motor_image_tag_matches_pd_modes_catalog_and_single_source_of_truth():
    from gpustack.server.pd import motor_config
    from gpustack.server.pd.mode_catalog import load_pd_mode_catalog
    from gpustack.utils import motor_kv_conductor

    assert motor_config.MOTOR_IMAGE is motor_kv_conductor.MOTOR_IMAGE
    assert (
        motor_config.MOTOR_PROGRAM_VERSION is motor_kv_conductor.MOTOR_PROGRAM_VERSION
    )
    assert motor_config.MOTOR_IMAGE_PLATFORM is motor_kv_conductor.MOTOR_IMAGE_PLATFORM
    assert motor_config.MOTOR_ENTRYPOINT is motor_kv_conductor.MOTOR_ENTRYPOINT

    catalog = load_pd_mode_catalog()
    motor_recipes = [
        recipe
        for recipes in catalog.recipes.values()
        for recipe in recipes
        if recipe.router == "MindIE-Motor"
    ]
    tags = {
        f"{entry.release}-{entry.variant.engine.replace('-', '_')}"
        f"{entry.variant.engine_version}-{entry.variant.chip}-"
        f"{entry.variant.os}-py{entry.variant.python}"
        for recipe in motor_recipes
        for entry in recipe.motor_images
    }
    assert MOTOR_IMAGE_TAG in tags


def test_motor_events_engine_requirement_falls_back_to_mode_spec_backend_versions():
    from gpustack.schemas.models import ModelCreate
    from gpustack.schemas.pd_mode_resolution import PDImageArtifact, PDResolvedRole
    from gpustack.server.pd.mode_catalog import load_pd_mode_catalog
    from gpustack.server.pd.recipe_features import resolve_motor_conductor
    from tests.pd_role_catalog import role_catalog

    catalog = load_pd_mode_catalog()
    [motor_recipe] = [
        recipe
        for recipe in catalog.recipes["vllm-ascend-mooncake"]
        if recipe.router == "MindIE-Motor"
    ]
    # When per-role requires is empty, resolve_motor_conductor falls back to
    # mode_spec.backend_versions (>=0.23.0), NOT a hardcoded '0.30.0'.
    fallback_recipe = motor_recipe.model_copy(
        update={"requires": {"router": ">=3.3.0"}}
    )
    assert "prefill" not in fallback_recipe.requires
    assert fallback_recipe.mode_spec.backend_versions

    model = ModelCreate.model_validate(
        {
            "name": "example",
            "source": "local_path",
            "local_path": "/model",
            "backend": "vLLM",
            "disaggregation": {
                "mode": "vllm-ascend-mooncake",
                "features": ["kv_event_routing"],
            },
            "roles": [
                {"name": "prefill"},
                {"name": "decode"},
                {"name": "router", "backend": "MindIE-Motor"},
            ],
        }
    )

    def _roles(engine_version: str):
        return {
            "prefill": PDResolvedRole(
                backend="vLLM",
                backend_version=engine_version,
                image_name=f"example/ascend-engine:{engine_version}",
                image_source="runner",
                command_source="recipe",
                artifact=PDImageArtifact(
                    image_name=f"example/ascend-engine:{engine_version}",
                    platform="linux/arm64",
                ),
            ),
            "decode": PDResolvedRole(
                backend="vLLM",
                backend_version=engine_version,
                image_name=f"example/ascend-engine:{engine_version}",
                image_source="runner",
                command_source="recipe",
                artifact=PDImageArtifact(
                    image_name=f"example/ascend-engine:{engine_version}",
                    platform="linux/arm64",
                ),
            ),
            "router": PDResolvedRole(
                backend="MindIE-Motor",
                backend_version=MOTOR_PROGRAM_VERSION,
                image_name=MOTOR_IMAGE,
                image_source="role_catalog",
                command_source="recipe",
                artifact=PDImageArtifact(
                    image_name=MOTOR_IMAGE,
                    platform=MOTOR_IMAGE_PLATFORM,
                ),
            ),
        }

    issues = []
    motor_role_catalog = role_catalog().with_motor_coverage(motor_recipe.motor_images)
    resolve_motor_conductor(
        fallback_recipe,
        ["kv_event_routing"],
        _roles("0.28.0"),
        model,
        None,
        role_catalog=motor_role_catalog,
        platforms={"linux/arm64"},
        engines=[("vllm-ascend", "0.30.0", "a2")] * 2,
        issues=issues,
    )
    assert issues == []

    # When neither recipe.requires nor mode_spec.backend_versions is set, skip check.
    no_req_recipe = fallback_recipe.model_copy(
        update={
            "requires": {},
            "mode_spec": fallback_recipe.mode_spec.model_copy(
                update={"backend_versions": None}
            ),
        }
    )
    issues_empty = []
    resolve_motor_conductor(
        no_req_recipe,
        ["kv_event_routing"],
        _roles("0.1.0"),
        model,
        None,
        role_catalog=motor_role_catalog,
        platforms={"linux/arm64"},
        engines=[("vllm-ascend", "0.30.0", "a2")] * 2,
        issues=issues_empty,
    )
    assert issues_empty == []


@pytest.mark.asyncio
async def test_reserve_membership_rolls_back_read_lock_before_deleting_moved_motor(
    monkeypatch,
):
    from gpustack.schemas.models import ModelInstance
    from gpustack.server.pd import motor_membership
    from gpustack.server.services import ModelInstanceService

    router = _router(role="router", state="running")
    reloaded = _router(id=router.id, role="router", state="running")
    events = []

    async def rollback():
        events.append("rollback")

    async def reload_instance(session, instance_id):
        events.append(("reload", instance_id))
        return reloaded

    async def delete_instance(self, instance):
        assert instance is reloaded
        events.append(("delete", instance.id))
        return True

    session = SimpleNamespace(rollback=rollback, commit=AsyncMock())
    monkeypatch.setattr(
        motor_membership,
        "_control_inputs",
        AsyncMock(side_effect=motor_membership._ConductorMoved(router.id)),
    )
    monkeypatch.setattr(ModelInstance, "one_by_id", reload_instance)
    monkeypatch.setattr(ModelInstanceService, "delete", delete_instance)

    with pytest.raises(ValueError, match="replacement KV Conductor"):
        await motor_membership.reserve_membership(
            session, router.model_id, router.id, "secret"
        )

    assert events == ["rollback", ("reload", router.id), ("delete", router.id)]
    session.commit.assert_not_awaited()

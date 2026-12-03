from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.schemas.inference_backend import get_built_in_backend
from gpustack.schemas.models import PortBand
from gpustack.server.motor_config import MOTOR_PROGRAM_VERSION, MOTOR_VERSION
from gpustack.utils.motor_kv_conductor import (
    MOTOR_ARM64_MANIFEST,
    MOTOR_IMAGE,
    MOTOR_MANIFEST_IMAGE,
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
    from gpustack.server.motor_config import coordinator_config, management_key

    router = _router()
    config = coordinator_config(router)["motor_coordinator_config"]
    assert config["api_config"]["coordinator_api_infer_port"] == 40001
    assert config["api_config"]["coordinator_api_mgmt_port"] == 40002
    assert config["api_config"]["coordinator_obs_port"] == 40003
    assert config["scheduler_config"]["prefill_scheduler_type"] == "load_balance"
    key = management_key("server-test-secret", router)
    assert len(key) == 64 and key not in str(config)
    assert key != management_key("server-test-secret", _router(pd_revision_id=92))
    assert key != management_key("server-test-secret", _router(restart_count=1))
    with pytest.raises(ValueError, match="distinct"):
        coordinator_config(_router(port=40003))


def test_motor_preserves_unchanged_member_ids_and_never_reuses_retired_ids():
    from gpustack.server.motor_membership import allocate_ids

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
    from gpustack.server.motor_membership import desired_sources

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
    from gpustack.server import motor_membership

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
        motor_membership, "_control_inputs", AsyncMock(return_value=(router, sources))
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
    from gpustack.server import motor_membership, pd_membership
    from gpustack.server.motor_config import launch_fence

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
    from gpustack.server.motor_membership import control_ready, reconcile_membership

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
        ('legacy', MOTOR_VERSION, 'linux/arm64', None),
        ('inherit', None, 'linux/arm64', None),
        ('pin', '3.2.0', 'linux/arm64', 'router_entrypoint_unverified'),
        ('auto', None, 'linux/amd64', 'motor_artifact_unverified'),
        ('alias', MOTOR_VERSION, 'linux/arm64', 'motor_artifact_unverified'),
    ],
)
def test_motor_recipe_resolves_the_verified_cpu_image_and_management_ports(
    selection, version, platform, failure
):
    from gpustack.schemas.inference_backend import InferenceBackend, VersionConfigDict
    from gpustack.schemas.models import ModelCreate
    from gpustack.server.pd_mode_resolver import resolve_pd_deployment

    builtin_name = 'MindIE-Motor'
    backend_name = 'alias-custom' if selection == 'alias' else builtin_name
    motor = next(
        row for row in get_built_in_backend() if row.backend_name == builtin_name
    )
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
    backends = {builtin_name: motor}
    if selection in ('legacy', 'alias'):
        backend = (
            motor
            if selection == 'legacy'
            else InferenceBackend(backend_name=backend_name)
        )
        backend.version_configs = VersionConfigDict(
            root={
                MOTOR_VERSION: {
                    'image_name': (
                        MOTOR_MANIFEST_IMAGE
                        if selection == 'legacy'
                        else 'example/unverified'
                    ),
                    'pd_router': {
                        'compatible_with': builtin_name,
                        'upstream_version': MOTOR_PROGRAM_VERSION,
                    },
                    'capabilities': ['conductor_query'],
                }
            }
        )
        backends[backend_name] = backend
    runner = SimpleNamespace(
        service_version="0.30.0" if selection == "inherit" else "0.33.0",
        docker_image="example/ascend-engine",
        platform=platform,
        image_manifest_digest="sha256:" + "0" * 64,
        dependencies={"mooncake-transfer-engine": "1"},
        bundles=[],
    )
    resolution = resolve_pd_deployment(model, {"ascend"}, backends, {"vLLM": [runner]})
    if failure:
        assert resolution.status == "mismatch", resolution.reasons
        assert resolution.plan is None
        [candidate] = [c for c in resolution.candidates if c.router == builtin_name]
        assert any(
            reason.code == failure for reason in candidate.reasons
        ), candidate.reasons
        return
    assert resolution.status == "satisfied", resolution.reasons
    router = resolution.plan.roles["router"]
    assert router.image_name == (
        MOTOR_MANIFEST_IMAGE if selection == 'legacy' else MOTOR_IMAGE
    )
    assert router.artifact.manifest_digest == MOTOR_ARM64_MANIFEST
    assert router.pull_reference == MOTOR_MANIFEST_IMAGE
    assert router.entrypoint == ["python3", "-m", "motor.coordinator.main"]
    assert router.bundle.version == MOTOR_PROGRAM_VERSION
    assert router.backend_version == (version or MOTOR_PROGRAM_VERSION)
    assert "conductor_query" in router.capabilities
    assert "ASCEND_RT_VISIBLE_DEVICES" not in router.env
    assert {port.name for port in router.ports} == {"management", "prometheus"}
    assert resolution.plan.mode_spec.router.adapter == "motor_v1"
    assert resolution.plan.mode_spec.router.health_path == "/v1/models"


@pytest.mark.asyncio
async def test_private_motor_launch_requires_worker_and_exact_fence(
    monkeypatch, config
):
    from fastapi import Response

    from gpustack.api.exceptions import ConflictException, ForbiddenException
    from gpustack.routes import model_instances
    from gpustack.schemas.models import Model, ModelInstance
    from gpustack.schemas.principals import PrincipalType
    from gpustack.server.motor_config import launch_fence, management_key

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
            features=[],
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

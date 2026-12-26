"""Model access for SYSTEM principals: worker and cluster service accounts.

The owner of a non-platform Org runs its own clusters, so it can read their
registration tokens and, with root on a worker, the worker token. Those
credentials authenticate as SYSTEM principals, so their model access must not
reach past what the Org's own workers need. A worker may call only the routes
its own live route-mode benchmarks drive, and a cluster may call none. Both
inference doors, the gateway's ``/token-auth`` callback and the server's
OpenAI proxy, including the benchmark proxy prefix, enforce the same rule.

The tests use real API keys against an in-memory database, so authentication,
principal lookup and the benchmark query all run as in production.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from fastapi import Request
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession
from starlette.datastructures import State

from gpustack.api.exceptions import ForbiddenException, NotFoundException
from gpustack.config.config import Config
from gpustack.routes import openai as openai_route
from gpustack.routes import token as token_routes
from gpustack.schemas import principals as principals_mod
from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.benchmark import (
    Benchmark,
    BenchmarkSnapshot,
    BenchmarkStateEnum,
    BenchmarkTargetModeEnum,
)
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.config import GatewayModeEnum
from gpustack.schemas.model_provider import (
    ModelProvider,
    ModelProviderTypeEnum,
    OpenAIConfig,
    ProviderModel,
)
from gpustack.schemas.model_routes import (
    AccessPolicyEnum,
    ModelRoute,
    ModelRouteTarget,
    TargetStateEnum,
)
from gpustack.schemas.models import Model, SourceEnum
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.schemas.users import User
from gpustack.schemas.workers import Worker
from gpustack.security import (
    API_KEY_PREFIX,
    JWTManager,
    generate_access_key,
    generate_secret_key,
    get_secret_hash,
    new_secret_key_digest,
)
from gpustack.server.cache import cache
from gpustack.server.services import ModelRouteService, UserService

OWN_ROUTE = "org-a/own-llm"
OTHER_ORG_NAMES = [
    "org-b/private-llm",
    "private-llm",
    "org-b/paid-gpt4o",
    "paid-gpt4o",
]


def _api_key(principal: Principal):
    access_key, secret_key = generate_access_key(), generate_secret_key()
    row = ApiKey(
        name=principal.name,
        access_key=access_key,
        hashed_secret_key=get_secret_hash(secret_key),
        secret_key_digest=new_secret_key_digest(
            secret_key=secret_key, is_custom=False, access_key=access_key
        ),
        user_id=principal.id,
    )
    return row, f"{API_KEY_PREFIX}_{access_key}_{secret_key}"


async def _route(session, name, owner, *, model=None, provider=None, model_name=None):
    route = ModelRoute(
        name=name,
        owner_principal_id=owner.id,
        access_policy=AccessPolicyEnum.ALLOWED_PRINCIPALS,
        targets=1,
        ready_targets=1,
    )
    session.add(route)
    await session.flush()
    session.add(
        ModelRouteTarget(
            name=f"{name}-target",
            route_name=name,
            route_id=route.id,
            model_id=model.id if model else None,
            provider_id=provider.id if provider else None,
            overridden_model_name=model_name,
            weight=100,
            state=TargetStateEnum.ACTIVE,
        )
    )
    return route


@pytest_asyncio.fixture
async def env(monkeypatch):
    await cache.clear()
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)

    async with AsyncSession(engine, expire_on_commit=False) as session:
        platform = Principal(name="default", kind=PrincipalType.ORG)
        org_a = Principal(name="org-a", kind=PrincipalType.ORG)
        org_b = Principal(name="org-b", kind=PrincipalType.ORG)
        admin = User(
            name="admin", kind=PrincipalType.USER, is_admin=True, hashed_password=""
        )
        worker_a_sys = Principal(name="system/worker-a", kind=PrincipalType.SYSTEM)
        worker_b_sys = Principal(name="system/worker-b", kind=PrincipalType.SYSTEM)
        cluster_a_sys = Principal(name="system/cluster-a", kind=PrincipalType.SYSTEM)
        session.add_all(
            [platform, org_a, org_b, admin, worker_a_sys, worker_b_sys, cluster_a_sys]
        )
        await session.flush()
        monkeypatch.setattr(principals_mod, "_PLATFORM_PRINCIPAL_ID", platform.id)

        worker_key, worker_token = _api_key(worker_a_sys)
        cluster_key, cluster_token = _api_key(cluster_a_sys)
        cluster_a = Cluster(
            name="cluster-a",
            owner_principal_id=org_a.id,
            system_principal_id=cluster_a_sys.id,
            hashed_suffix="aaa111",
            registration_token=cluster_token,
        )
        cluster_b = Cluster(
            name="cluster-b",
            owner_principal_id=org_b.id,
            hashed_suffix="bbb222",
            registration_token="cluster-b-token",
        )
        session.add_all([worker_key, cluster_key, cluster_a, cluster_b])
        await session.flush()

        workers = {}
        for name, cluster, owner, system in [
            ("worker-a", cluster_a, org_a, worker_a_sys),
            ("worker-b", cluster_b, org_b, worker_b_sys),
        ]:
            workers[name] = Worker(
                name=name,
                hostname=name,
                ip="10.0.0.10",
                ifname="eth0",
                port=10150,
                cluster_id=cluster.id,
                owner_principal_id=owner.id,
                system_principal_id=system.id,
                worker_uuid=f"uuid-{name}",
            )
            session.add(workers[name])
        model_a = Model(
            name="own-llm",
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="Qwen/Qwen3-0.6B",
            cluster_id=cluster_a.id,
            owner_principal_id=org_a.id,
        )
        model_b = Model(
            name="private-llm",
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="Qwen/Qwen3-0.6B",
            cluster_id=cluster_b.id,
            owner_principal_id=org_b.id,
        )
        provider_b = ModelProvider(
            name="org-b-openai",
            owner_principal_id=org_b.id,
            config=OpenAIConfig(type=ModelProviderTypeEnum.OPENAI),
            models=[ProviderModel(name="gpt-4o")],
        )
        session.add_all([model_a, model_b, provider_b])
        await session.flush()

        await _route(session, "own-llm", org_a, model=model_a)
        await _route(session, "private-llm", org_b, model=model_b)
        await _route(
            session, "paid-gpt4o", org_b, provider=provider_b, model_name="gpt-4o"
        )
        await session.commit()

        state = SimpleNamespace(
            engine=engine,
            cluster_id=cluster_a.id,
            worker_ids={name: worker.id for name, worker in workers.items()},
            admin_id=admin.id,
            worker_sys_id=worker_a_sys.id,
            cluster_sys_id=cluster_a_sys.id,
            worker_token=worker_token,
            cluster_token=cluster_token,
        )

    yield state

    await engine.dispose()
    await cache.clear()


async def _add_benchmark(
    env,
    *,
    route_name=OWN_ROUTE,
    worker="worker-a",
    state=BenchmarkStateEnum.RUNNING,
    target_mode=BenchmarkTargetModeEnum.ROUTE,
) -> int:
    async with AsyncSession(env.engine, expire_on_commit=False) as session:
        benchmark = Benchmark(
            name=f"bench-{worker}-{route_name}-{state}-{target_mode}",
            model_instance_name="own-llm-0",
            cluster_id=env.cluster_id,
            worker_id=env.worker_ids[worker],
            target_mode=target_mode,
            state=state,
            snapshot=BenchmarkSnapshot(route_name=route_name),
        )
        session.add(benchmark)
        await session.commit()
        return benchmark.id


async def _set_benchmark_state(env, benchmark_id, state):
    async with AsyncSession(env.engine, expire_on_commit=False) as session:
        benchmark = await Benchmark.one_by_id(session, benchmark_id)
        benchmark.state = state
        session.add(benchmark)
        await session.commit()


async def _allowed(env, user_id, model_name):
    async with AsyncSession(env.engine, expire_on_commit=False) as session:
        return await UserService(session).model_allowed_for_user(
            model_name=model_name, user_id=user_id, api_key=None
        )


def _token_auth_request(token: str, model_name: str) -> Request:
    headers = {
        "authorization": f"Bearer {token}",
        "x-higress-llm-model": model_name,
        "x-gpustack-downstream-conn": "10.0.0.10:55555",
    }
    return Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/token-auth",
            "headers": [(k.encode(), v.encode()) for k, v in headers.items()],
            "app": SimpleNamespace(
                state=SimpleNamespace(
                    jwt_manager=JWTManager("test-secret-key"),
                    server_config=Config.model_construct(
                        gateway_mode=GatewayModeEnum.incluster
                    ),
                )
            ),
        }
    )


async def _token_auth(env, token, model_name):
    async with AsyncSession(env.engine, expire_on_commit=False) as session:
        return await token_routes.server_auth(
            _token_auth_request(token, model_name), session
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", OTHER_ORG_NAMES + [OWN_ROUTE, "own-llm"])
async def test_worker_and_cluster_principals_have_no_standing_access(env, model_name):
    assert not await _allowed(env, env.worker_sys_id, model_name)
    assert not await _allowed(env, env.cluster_sys_id, model_name)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_name", ["org-b/private-llm", "org-b/paid-gpt4o", OWN_ROUTE]
)
async def test_admin_keeps_access_to_every_route(env, model_name):
    assert await _allowed(env, env.admin_id, model_name)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state,allowed",
    [
        (BenchmarkStateEnum.PENDING, True),
        (BenchmarkStateEnum.QUEUED, True),
        (BenchmarkStateEnum.RUNNING, True),
        (BenchmarkStateEnum.COMPLETED, False),
        (BenchmarkStateEnum.STOPPED, False),
        (BenchmarkStateEnum.ERROR, False),
        (BenchmarkStateEnum.UNREACHABLE, False),
    ],
)
async def test_worker_reaches_only_its_live_route_benchmark(env, state, allowed):
    await _add_benchmark(env, state=state)

    assert await _allowed(env, env.worker_sys_id, OWN_ROUTE) is allowed
    # A bare name resolves to the platform Org's route of that name, which is
    # not the benchmarked route.
    for name in OTHER_ORG_NAMES + ["own-llm"]:
        assert not await _allowed(env, env.worker_sys_id, name)
    # The benchmark binds the worker that runs it, not its cluster.
    assert not await _allowed(env, env.cluster_sys_id, OWN_ROUTE)


@pytest.mark.asyncio
async def test_benchmark_access_follows_state_without_cache_delay(env):
    assert not await _allowed(env, env.worker_sys_id, OWN_ROUTE)

    benchmark_id = await _add_benchmark(env, state=BenchmarkStateEnum.QUEUED)
    assert await _allowed(env, env.worker_sys_id, OWN_ROUTE)

    await _set_benchmark_state(env, benchmark_id, BenchmarkStateEnum.COMPLETED)
    assert not await _allowed(env, env.worker_sys_id, OWN_ROUTE)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "benchmark",
    [
        # Another worker's benchmark grants nothing to this one.
        {"worker": "worker-b", "route_name": "org-b/private-llm"},
        # An instance-mode run sends its load straight to the instance.
        {
            "route_name": "org-b/private-llm",
            "target_mode": BenchmarkTargetModeEnum.INSTANCE,
        },
    ],
)
async def test_worker_gains_nothing_from_other_benchmarks(env, benchmark):
    await _add_benchmark(env, **benchmark)

    for name in OTHER_ORG_NAMES + [OWN_ROUTE]:
        assert not await _allowed(env, env.worker_sys_id, name)


@pytest.mark.asyncio
@pytest.mark.parametrize("token_attr", ["worker_token", "cluster_token"])
@pytest.mark.parametrize("model_name", ["org-b/private-llm", "org-b/paid-gpt4o"])
async def test_token_auth_refuses_system_tokens_for_other_org_routes(
    env, token_attr, model_name
):
    await _add_benchmark(env)

    with pytest.raises(ForbiddenException):
        await _token_auth(env, getattr(env, token_attr), model_name)


@pytest.mark.asyncio
async def test_token_auth_admits_worker_token_for_its_route_benchmark(env):
    await _add_benchmark(env)

    response = await _token_auth(env, env.worker_token, OWN_ROUTE)

    assert response.status_code == 200
    with pytest.raises(ForbiddenException):
        await _token_auth(env, env.cluster_token, OWN_ROUTE)


class _Resolved(Exception):
    """Raised in place of route resolution: the access check has passed."""


async def _benchmark_proxy(env, monkeypatch, model_name):
    async with AsyncSession(env.engine, expire_on_commit=False) as session:
        user = await UserService(session).get_by_id(env.worker_sys_id)
    monkeypatch.setattr(
        openai_route,
        "async_session",
        lambda: AsyncSession(env.engine, expire_on_commit=False),
    )
    monkeypatch.setattr(
        openai_route,
        "parse_request_body",
        AsyncMock(return_value=(model_name, False, {"model": model_name}, None)),
    )
    monkeypatch.setattr(
        ModelRouteService, "resolve_route_targets", AsyncMock(side_effect=_Resolved)
    )
    request = MagicMock()
    request.state = State()
    request.state.internal_inference = True
    request.url.path = "/v2/benchmark-proxy/v1/chat/completions"
    await openai_route.proxy_request_by_model(request, user)


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", ["org-b/private-llm", "private-llm"])
async def test_benchmark_proxy_refuses_worker_for_other_org_model(
    env, monkeypatch, model_name
):
    await _add_benchmark(env)

    with pytest.raises(NotFoundException):
        await _benchmark_proxy(env, monkeypatch, model_name)


@pytest.mark.asyncio
async def test_benchmark_proxy_admits_worker_for_its_route_benchmark(env, monkeypatch):
    await _add_benchmark(env)

    with pytest.raises(_Resolved):
        await _benchmark_proxy(env, monkeypatch, OWN_ROUTE)

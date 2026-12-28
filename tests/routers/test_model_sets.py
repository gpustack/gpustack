from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest
from sqlmodel import select

from gpustack.api import auth, tenant
from gpustack.api.exceptions import register_handlers
from gpustack.routes.draft_models import get_draft_models
from gpustack.routes.model_sets import filter_specs_by_gpu, get_model_sets
from gpustack.routes.routes import management_router
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.common import ListParams
from gpustack.schemas.gpu_devices import GPUDevice
from gpustack.schemas.model_sets import (
    DraftModel,
    GPUFilters,
    ModelSetPublic,
    ModelSpec,
)
from gpustack.schemas.models import SourceEnum
from gpustack.schemas.principals import OrgRole, PrincipalType
from gpustack.server.db import get_session


def make_model_spec(**kwargs):
    return ModelSpec(
        source=SourceEnum.HUGGING_FACE, huggingface_repo_id="Qwen/Qwen3-0.6B", **kwargs
    )


@pytest.mark.parametrize(
    "case_name, gpus, model_specs, filtered_specs_expected",
    [
        (
            "filter by gpu vendor",
            [
                GPUDevice(vendor="nvidia", compute_capability="8.0"),
            ],
            [
                make_model_spec(
                    mode="standard", gpu_filters=GPUFilters(vendor=["nvidia"])
                ),
                make_model_spec(
                    mode="standard", gpu_filters=GPUFilters(vendor=["amd"])
                ),
            ],
            [
                make_model_spec(
                    mode="standard", gpu_filters=GPUFilters(vendor=["nvidia"])
                ),
            ],
        ),
        (
            "filter by gpu vendor ascend",
            [
                GPUDevice(vendor="ascend"),
            ],
            [
                make_model_spec(
                    mode="standard", gpu_filters=GPUFilters(vendor=["nvidia"])
                ),
                make_model_spec(
                    mode="standard", gpu_filters=GPUFilters(vendor=["ascend"])
                ),
                make_model_spec(
                    mode="throughput", gpu_filters=GPUFilters(vendor=["ascend"])
                ),
            ],
            [
                make_model_spec(
                    mode="throughput", gpu_filters=GPUFilters(vendor=["ascend"])
                ),
                make_model_spec(
                    mode="standard", gpu_filters=GPUFilters(vendor=["ascend"])
                ),
            ],
        ),
        (
            "filter by gpu vendor and compute capability",
            [
                GPUDevice(vendor="nvidia", compute_capability="7.0"),
            ],
            [
                make_model_spec(
                    mode="standard",
                    gpu_filters=GPUFilters(
                        vendor=["nvidia"], compute_capability=">=7.0"
                    ),
                ),
                make_model_spec(
                    mode="standard",
                    gpu_filters=GPUFilters(vendor=["amd"], compute_capability=">=7.0"),
                ),
                make_model_spec(
                    mode="throughput",
                    gpu_filters=GPUFilters(
                        vendor=["nvidia"], compute_capability=">=8.0"
                    ),
                ),
                make_model_spec(
                    mode="latency",
                    gpu_filters=GPUFilters(
                        vendor=["nvidia"], compute_capability=">=7.0,<=9.0"
                    ),
                ),
            ],
            [
                make_model_spec(
                    mode="latency",
                    gpu_filters=GPUFilters(
                        vendor=["nvidia"], compute_capability=">=7.0,<=9.0"
                    ),
                ),
                make_model_spec(
                    mode="standard",
                    gpu_filters=GPUFilters(
                        vendor=["nvidia"], compute_capability=">=7.0"
                    ),
                ),
            ],
        ),
        (
            "filter by gpu vendor and CANN variant",
            [
                GPUDevice(vendor="ascend", arch_family="Ascend910B2"),
            ],
            [
                make_model_spec(
                    mode="standard",
                    gpu_filters=GPUFilters(vendor=["nvidia"]),
                ),
                make_model_spec(
                    mode="standard",
                    gpu_filters=GPUFilters(vendor=["ascend"], vendor_variant="310p"),
                ),
                make_model_spec(
                    mode="standard",
                    gpu_filters=GPUFilters(vendor=["ascend"], vendor_variant="910b"),
                ),
                make_model_spec(
                    mode="throughput",
                    gpu_filters=GPUFilters(vendor=["ascend"], vendor_variant="310p"),
                ),
                make_model_spec(
                    mode="latency",
                    gpu_filters=GPUFilters(vendor=["ascend"], vendor_variant="910b"),
                ),
                make_model_spec(
                    mode="any-ascend",
                    gpu_filters=GPUFilters(vendor=["ascend"]),
                ),
            ],
            [
                make_model_spec(
                    mode="latency",
                    gpu_filters=GPUFilters(vendor=["ascend"], vendor_variant="910b"),
                ),
                make_model_spec(
                    mode="standard",
                    gpu_filters=GPUFilters(vendor=["ascend"], vendor_variant="910b"),
                ),
                make_model_spec(
                    mode="any-ascend",
                    gpu_filters=GPUFilters(vendor=["ascend"]),
                ),
            ],
        ),
        (
            "unmapped ascend SoC falls back to vendor-only",
            [
                GPUDevice(vendor="ascend", arch_family="AscendUnknownSoC"),
            ],
            [
                make_model_spec(
                    mode="standard",
                    gpu_filters=GPUFilters(vendor=["ascend"], vendor_variant="910b"),
                ),
                make_model_spec(
                    mode="any-ascend",
                    gpu_filters=GPUFilters(vendor=["ascend"]),
                ),
            ],
            [
                make_model_spec(
                    mode="any-ascend",
                    gpu_filters=GPUFilters(vendor=["ascend"]),
                ),
            ],
        ),
        (
            "no gpu filters",
            [
                GPUDevice(vendor="amd", compute_capability=None),
            ],
            [
                make_model_spec(mode="standard", gpu_filters=None),
                make_model_spec(
                    mode="throughput", gpu_filters=GPUFilters(vendor=["nvidia"])
                ),
            ],
            [
                make_model_spec(mode="standard", gpu_filters=None),
            ],
        ),
    ],
)
def test_filter_specs_by_gpu(
    config, case_name, gpus, model_specs, filtered_specs_expected
):
    try:
        actual_specs = filter_specs_by_gpu(gpus, model_specs)
        assert actual_specs == filtered_specs_expected
    except AssertionError as e:
        print(f"Test case '{case_name}' failed.")
        raise e


# --- GET /model-sets and GET /draft-models: search, filters, pagination -------
# Both handlers read the catalog from the database and then search, filter and
# paginate it in Python; stubbing that read drives them without one.

CATALOG = [
    ModelSetPublic(id=1, name="Qwen3-235B-A22B-Instruct-2507", categories=["llm"]),
    ModelSetPublic(id=2, name="Qwen3.5-0.8B", categories=["llm"]),
    ModelSetPublic(id=3, name="Qwen3.5-9B", categories=["llm"]),
    ModelSetPublic(id=4, name="Qwen3.5-27B", categories=["llm"]),
    ModelSetPublic(id=5, name="Qwen3-Embedding-8B", categories=["embedding"]),
    ModelSetPublic(id=6, name="FLUX.2-klein-9B", categories=["image"]),
]


@pytest.fixture(autouse=True)
def stub_catalog(monkeypatch):
    async def model_sets(_session):
        return CATALOG

    async def draft_models(_session):
        return DRAFT_MODELS

    async def without_recipes(_session, sets, _org=None):
        return sets

    monkeypatch.setattr(
        "gpustack.routes.model_sets.list_catalog_model_sets", model_sets
    )
    # Search and category filters are what these tests read; the recipe links
    # and upstream-only cards are covered in tests/server/test_recipes.py.
    monkeypatch.setattr(
        "gpustack.routes.model_sets.catalog_with_recipes", without_recipes
    )
    monkeypatch.setattr(
        "gpustack.routes.draft_models.get_catalog_draft_models", draft_models
    )


def params(page=1, perPage=100):
    return ListParams(page=page, perPage=perPage, watch=False, sort_by=None)


async def call(**kwargs):
    kwargs.setdefault("params", params())
    kwargs.setdefault("session", None)
    kwargs.setdefault("ctx", MagicMock(current_principal_id=None, user=None))
    # Both are declared with FastAPI defaults, which are marker objects rather
    # than None when the handler is called directly.
    kwargs.setdefault("search", None)
    kwargs.setdefault("categories", None)
    return await get_model_sets(**kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "search",
    ["qwen3.5 9b", "9b qwen3.5", "qwen3.5_9b", "qwen 3.5 9b", "  QWEN3.5-9B  "],
)
async def test_search_finds_the_model_however_it_is_typed(search):
    result = await call(search=search)
    assert [item.name for item in result.items] == ["Qwen3.5-9B"]
    assert result.pagination.total == 1


@pytest.mark.asyncio
async def test_search_ranks_and_excludes_incidental_matches():
    result = await call(search="qwen 3.5")
    names = [item.name for item in result.items]
    # `35` also sits inside `235B`, and the total is what feeds pagination, so
    # it has to count only the relevant ones.
    assert names == ["Qwen3.5-0.8B", "Qwen3.5-9B", "Qwen3.5-27B"]
    assert result.pagination.total == 3


@pytest.mark.asyncio
async def test_blank_search_returns_the_whole_catalog():
    # Whitespace-only input reaches the route as a truthy string; it has to
    # behave as no query rather than matching nothing.
    for search in ["   ", "\t", None]:
        result = await call(search=search)
        assert result.pagination.total == len(CATALOG)


@pytest.mark.asyncio
async def test_search_combines_with_categories():
    result = await call(search="9b", categories=["image"])
    assert [item.name for item in result.items] == ["FLUX.2-klein-9B"]
    assert result.pagination.total == 1


@pytest.mark.asyncio
async def test_search_survives_pagination():
    first = await call(search="qwen 3.5", params=params(page=1, perPage=2))
    second = await call(search="qwen 3.5", params=params(page=2, perPage=2))

    assert [item.name for item in first.items] == ["Qwen3.5-0.8B", "Qwen3.5-9B"]
    assert [item.name for item in second.items] == ["Qwen3.5-27B"]
    assert first.pagination.total == second.pagination.total == 3
    assert first.pagination.totalPage == 2


@pytest.mark.asyncio
async def test_search_with_no_match_is_empty():
    result = await call(search="nonexistent-model")
    assert result.items == []
    assert result.pagination.total == 0


@pytest.fixture(scope="module")
def _model_specs_app():
    app = FastAPI()
    register_handlers(app)
    app.include_router(management_router)
    return app


@pytest.fixture
def model_specs_api(_model_specs_app, monkeypatch):
    app = _model_specs_app
    monkeypatch.setattr(app, "dependency_overrides", {})
    user = SimpleNamespace(id=7, kind=PrincipalType.USER, is_admin=False)
    org = SimpleNamespace(id=10, kind=PrincipalType.ORG, deleted_at=None)
    tenant_session = Mock(
        exec=AsyncMock(
            side_effect=[
                Mock(
                    scalars=Mock(
                        return_value=Mock(all=Mock(return_value=[OrgRole.MEMBER]))
                    )
                ),
                Mock(all=Mock(return_value=[])),
                Mock(all=Mock(return_value=[(5, 20)])),
                Mock(first=Mock(return_value=org)),
            ]
        )
    )

    @asynccontextmanager
    async def open_tenant_session():
        yield tenant_session

    monkeypatch.setattr(auth, "async_session", open_tenant_session)
    monkeypatch.setattr(
        tenant, "get_authenticated_principal_id", AsyncMock(return_value=90)
    )
    app.dependency_overrides[auth.get_current_user] = lambda: user

    session = Mock(exec=AsyncMock(return_value=Mock(all=Mock(return_value=[]))))
    app.dependency_overrides[get_session] = lambda: session
    cluster_lookup = AsyncMock(
        side_effect=lambda _session, cluster_id: {
            1: SimpleNamespace(id=1, owner_principal_id=10, deleted_at=None),
            2: SimpleNamespace(id=2, owner_principal_id=20, deleted_at=None),
            4: SimpleNamespace(id=4, owner_principal_id=10, deleted_at=object()),
            5: SimpleNamespace(id=5, owner_principal_id=20, deleted_at=None),
        }.get(cluster_id)
    )
    monkeypatch.setattr(Cluster, "one_by_id", cluster_lookup)

    filters_310p = GPUFilters(vendor=["ascend"], vendor_variant="310p")
    specs = [
        make_model_spec(mode="standard", gpu_filters=filters_310p),
        make_model_spec(
            mode="standard",
            gpu_filters=GPUFilters(vendor=["ascend"], vendor_variant="910b"),
        ),
        make_model_spec(mode="latency", gpu_filters=filters_310p),
    ]
    monkeypatch.setattr(
        "gpustack.routes.model_sets.get_catalog_model_set_specs",
        AsyncMock(return_value=specs),
    )

    with TestClient(app) as client:
        yield client, user, session, cluster_lookup


@pytest.mark.parametrize(
    "cluster_id", [2, 3, 0, 4], ids=["invisible", "missing", "zero", "deleted"]
)
def test_model_specs_rejects_cluster_before_gpu_query(model_specs_api, cluster_id):
    client, _, session, cluster_lookup = model_specs_api
    response = client.get(
        "/v2/model-sets/1/specs",
        headers={"X-Organization-Id": "10"},
        params={"cluster_id": cluster_id},
    )

    assert response.status_code == 404
    assert response.json()["message"] == "Cluster not found"
    cluster_lookup.assert_awaited_once_with(session, cluster_id)
    session.exec.assert_not_awaited()


def test_model_specs_shared_cluster_keeps_gpu_owner_filter(model_specs_api):
    client, _, session, _ = model_specs_api
    response = client.get(
        "/v2/model-sets/1/specs",
        headers={"X-Organization-Id": "10"},
        params={"cluster_id": 5},
    )
    assert response.status_code == 200
    assert response.json()["items"] == []
    (statement,) = session.exec.await_args.args
    assert statement.compare(
        select(GPUDevice).where(
            GPUDevice.cluster_id == 5, GPUDevice.owner_principal_id == 10
        )
    )


@pytest.mark.parametrize(
    "is_admin, org_id, cluster_id",
    [
        (False, 10, None),
        (False, 10, 1),
        (True, 10, None),
        (True, None, None),
        (True, None, 2),
    ],
    ids=["org", "explicit-visible", "admin-org", "admin-all", "admin-explicit"],
)
def test_model_specs_uses_visible_gpus(model_specs_api, is_admin, org_id, cluster_id):
    client, user, session, cluster_lookup = model_specs_api
    user.is_admin = is_admin
    headers = {"X-Organization-Id": str(org_id)} if org_id is not None else {}
    query = {"page": 2, "perPage": 1}
    expected_statement = select(GPUDevice)
    if cluster_id is not None:
        query["cluster_id"] = cluster_id
        expected_statement = expected_statement.where(
            GPUDevice.cluster_id == cluster_id
        )
    if org_id is not None:
        expected_statement = expected_statement.where(
            GPUDevice.owner_principal_id == org_id
        )

    gpus = [
        GPUDevice(
            cluster_id=1,
            owner_principal_id=10,
            vendor="ascend",
            arch_family="Ascend910B2",
        ),
        GPUDevice(
            cluster_id=2,
            owner_principal_id=20,
            vendor="ascend",
            arch_family="Ascend310P3",
        ),
    ]
    session.exec.return_value.all.return_value = [
        gpu
        for gpu in gpus
        if (cluster_id is None or gpu.cluster_id == cluster_id)
        and (org_id is None or gpu.owner_principal_id == org_id)
    ]

    response = client.get("/v2/model-sets/1/specs", headers=headers, params=query)

    assert response.status_code == 200
    session.exec.assert_awaited_once()
    (statement,) = session.exec.await_args.args
    assert statement.compare(expected_statement)
    if cluster_id is None:
        cluster_lookup.assert_not_awaited()
    else:
        cluster_lookup.assert_awaited_once_with(session, cluster_id)
    data = response.json()
    expected_specs = (
        [("standard", ["910b"])]
        if org_id is not None
        else [
            ("latency", ["310p"]),
            ("standard", ["310p"]),
        ]
    )
    assert [
        (item["mode"], item["gpu_filters"]["vendor_variant"]) for item in data["items"]
    ] == expected_specs
    assert data["pagination"] == {
        "page": 2,
        "perPage": 1,
        "total": len(expected_specs),
        "totalPage": 1,
    }


@pytest.mark.parametrize("per_page", [0, -1])
def test_model_specs_treats_page_size_below_one_as_unpaginated(
    model_specs_api, per_page
):
    client, user, session, _ = model_specs_api
    user.is_admin = True
    session.exec.return_value.all.return_value = [
        GPUDevice(
            cluster_id=1,
            owner_principal_id=10,
            vendor="ascend",
            arch_family="Ascend910B2",
        ),
        GPUDevice(
            cluster_id=2,
            owner_principal_id=20,
            vendor="ascend",
            arch_family="Ascend310P3",
        ),
    ]

    response = client.get("/v2/model-sets/1/specs", params={"perPage": per_page})

    assert response.status_code == 200
    data = response.json()
    assert [item["mode"] for item in data["items"]] == ["latency", "standard"]
    assert data["pagination"] == {
        "page": 1,
        "perPage": per_page,
        "total": 2,
        "totalPage": 1,
    }


@pytest.mark.parametrize("per_page", [0, -1])
def test_model_specs_with_no_results_has_no_pages(model_specs_api, per_page):
    client, user, session, _ = model_specs_api
    user.is_admin = True
    session.exec.return_value.all.return_value = []

    response = client.get("/v2/model-sets/1/specs", params={"perPage": per_page})

    assert response.status_code == 200
    data = response.json()
    assert data["items"] == []
    assert data["pagination"] == {
        "page": 1,
        "perPage": per_page,
        "total": 0,
        "totalPage": 0,
    }


# --- /draft-models: same catalog, same matching --------------------------------


def draft(name, repo):
    return DraftModel(
        name=name,
        algorithm="eagle3",
        source="huggingface",
        huggingface_repo_id=repo,
    )


DRAFT_MODELS = [
    draft("Qwen3-8B-EAGLE3", "Tengyunw/qwen3_8b_eagle3"),
    draft("Qwen3-30B-A3B-EAGLE3", "Tengyunw/qwen3_30b_moe_eagle3"),
    draft("Qwen3-235B-A22B-EAGLE3", "lmsys/Qwen3-235B-A22B-EAGLE3"),
    draft("gpt-oss-120b-EAGLE3", "lmsys/EAGLE3-gpt-oss-120b-bf16"),
]


async def call_drafts(**kwargs):
    kwargs.setdefault("params", params())
    kwargs.setdefault("session", None)
    kwargs.setdefault("search", None)
    kwargs.setdefault("algorithm", None)
    return await get_draft_models(**kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "search",
    ["qwen3 235b eagle3", "eagle3 qwen3-235b", "qwen3_235b_a22b", "  QWEN3 235B  "],
)
async def test_draft_model_search_matches_like_model_sets(search):
    result = await call_drafts(search=search)
    assert [item.name for item in result.items] == ["Qwen3-235B-A22B-EAGLE3"]


@pytest.mark.asyncio
async def test_draft_model_blank_search_returns_everything():
    result = await call_drafts(search="   ")
    assert result.pagination.total == len(DRAFT_MODELS)


@pytest.mark.asyncio
async def test_draft_model_search_combines_with_algorithm():
    result = await call_drafts(search="gpt oss", algorithm="eagle3")
    assert [item.name for item in result.items] == ["gpt-oss-120b-EAGLE3"]
    result = await call_drafts(search="gpt oss", algorithm="medusa")
    assert result.items == []


@pytest.mark.asyncio
async def test_only_recipe_aware_clients_receive_virtual_cards(monkeypatch):
    from gpustack.schemas.model_sets import ModelSetPublic

    async def combined(session, sets, owner):
        return [*sets, ModelSetPublic(name="Recipes only", recipe_id="recipe")]

    monkeypatch.setattr("gpustack.routes.model_sets.catalog_with_recipes", combined)
    assert not any(item.recipe_id for item in (await call()).items)
    assert (await call(include_recipes=True)).items[-1].recipe_id == "recipe"

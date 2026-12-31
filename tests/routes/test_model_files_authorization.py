from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.api.exceptions import (
    AlreadyExistsException,
    ForbiddenException,
    InvalidException,
    NotFoundException,
)
from gpustack.api.tenant import TenantContext
from gpustack.routes import model_files as routes
from gpustack.schemas.model_files import (
    ModelFile,
    ModelFileCreate,
    ModelFileListParams,
    ModelFileStateEnum,
    ModelFileUpdate,
)
from gpustack.schemas.models import SourceEnum
from gpustack.schemas.principals import OrgRole, PrincipalType


def _context(
    principal_id=10, admin=False, shared=False, system=False, scoped_cluster_id=None
):
    return TenantContext(
        user=SimpleNamespace(
            kind=PrincipalType.SYSTEM if system else PrincipalType.USER
        ),
        is_platform_admin=admin,
        current_principal_id=principal_id,
        org_role=OrgRole.OWNER,
        accessible_cluster_ids={200} if shared else set(),
        scoped_cluster_id=scoped_cluster_id,
        scoped_cluster_owner_id=10,
    )


def _create_payload(**kwargs):
    return ModelFileCreate(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="test/model",
        **{"worker_id": 20, "local_dir": "/models/custom", **kwargs},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "system, opt_in, expected",
    [(True, False, [1]), (True, True, [1, 2]), (False, False, [1, 2])],
)
async def test_model_file_watch_replays_tokenizer_rows_only_to_supported_workers(
    monkeypatch, system, opt_in, expected
):
    ctx = _context(system=system, scoped_cluster_id=200 if system else None)
    if system:
        ctx.user.worker = SimpleNamespace(id=20)
    rows = [
        ModelFile(
            id=1, source=SourceEnum.HUGGING_FACE, huggingface_repo_id="test/model"
        ),
        ModelFile(
            id=2,
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="test/model",
            source_index=f"tokenizer-only:{'a' * 64}",
        ),
    ]

    async def replay(_model, _ctx, *, fields, filter_func, event_transform=None):
        for row in rows:
            if filter_func is None or filter_func(row):
                yield row.id

    monkeypatch.setattr(routes, "tenant_streaming", replay)
    response = await routes.get_model_files(
        ctx,
        ModelFileListParams(watch=True),
        include_tokenizer_only=opt_in,
    )

    assert [item async for item in response.body_iterator] == expected


@pytest.fixture
def persistence(monkeypatch):
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    worker = SimpleNamespace(
        id=20, name="worker-20", cluster_id=200, owner_principal_id=10, deleted_at=None
    )
    cluster = SimpleNamespace(id=200, owner_principal_id=10, deleted_at=None)

    def _persist(session, row):
        row.id = 1
        row.created_at = now
        row.updated_at = now
        return row

    mocks = SimpleNamespace(
        worker=worker,
        cluster=cluster,
        get_worker=AsyncMock(return_value=worker),
        get_cluster=AsyncMock(return_value=cluster),
        find_file=AsyncMock(return_value=None),
        list_files=AsyncMock(return_value=[]),
        create=AsyncMock(side_effect=_persist),
    )
    monkeypatch.setattr(routes.Worker, "one_by_id", mocks.get_worker)
    monkeypatch.setattr(routes.Cluster, "one_by_id", mocks.get_cluster)
    monkeypatch.setattr(routes.ModelFile, "one_by_fields", mocks.find_file)
    monkeypatch.setattr(routes.ModelFile, "all_by_field", mocks.list_files)
    monkeypatch.setattr(routes.ModelFile, "create", mocks.create)
    return mocks


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "context,owner,error",
    [
        pytest.param(_context(), 99, NotFoundException, id="other-org"),
        pytest.param(
            _context(shared=True), 99, ForbiddenException, id="shared-other-org"
        ),
        pytest.param(
            _context(shared=True), None, ForbiddenException, id="shared-global"
        ),
        pytest.param(_context(), None, NotFoundException, id="hidden-global"),
        pytest.param(
            _context(admin=True), 99, NotFoundException, id="admin-act-as-other-org"
        ),
        pytest.param(
            _context(admin=True, shared=True),
            99,
            ForbiddenException,
            id="admin-act-as-shared",
        ),
        pytest.param(
            _context(system=True, scoped_cluster_id=100),
            10,
            NotFoundException,
            id="system-other-cluster-same-org",
        ),
        pytest.param(
            _context(system=True, scoped_cluster_id=100, shared=True),
            99,
            NotFoundException,
            id="system-other-cluster-shared",
        ),
    ],
)
async def test_create_denies_unauthorized_worker_before_file_queries(
    persistence, context, owner, error
):
    persistence.cluster.owner_principal_id = owner
    persistence.worker.owner_principal_id = owner
    # Existing files must not reveal model sources or occupied directories.
    persistence.find_file.return_value = object()
    with pytest.raises(error):
        await routes.create_model_file(None, context, _create_payload())

    persistence.find_file.assert_not_awaited()
    persistence.list_files.assert_not_awaited()
    persistence.create.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "context,owner",
    [
        pytest.param(_context(), 10, id="org-owner"),
        pytest.param(_context(admin=True), 10, id="admin-act-as-own-org"),
        pytest.param(_context(principal_id=None, admin=True), 99, id="admin-all"),
        pytest.param(_context(principal_id=None, admin=True), None, id="admin-global"),
        pytest.param(
            _context(principal_id=None, system=True, scoped_cluster_id=200),
            99,
            id="system-own-cluster",
        ),
        pytest.param(
            _context(principal_id=None, system=True), 99, id="platform-system"
        ),
    ],
)
async def test_create_uses_authorized_cluster_scope(persistence, context, owner):
    persistence.cluster.owner_principal_id = owner
    # The cluster is authoritative even if the worker's copied owner is stale.
    persistence.worker.owner_principal_id = 1234
    payload = _create_payload()

    result = await routes.create_model_file(None, context, payload)

    assert result.worker_id == 20
    assert result.cluster_id == 200
    assert result.owner_principal_id == owner
    assert result.local_dir == "/models/custom"
    assert result.source_index == payload.model_source_index
    persistence.create.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid_target",
    [
        "missing-worker",
        "deleted-worker",
        "no-cluster",
        "missing-cluster",
        "deleted-cluster",
    ],
)
async def test_create_rejects_invalid_worker_scope(persistence, invalid_target):
    deleted_at = datetime.now(timezone.utc)
    if invalid_target == "missing-worker":
        persistence.get_worker.return_value = None
    elif invalid_target == "deleted-worker":
        persistence.worker.deleted_at = deleted_at
    elif invalid_target == "no-cluster":
        persistence.worker.cluster_id = None
    elif invalid_target == "missing-cluster":
        persistence.get_cluster.return_value = None
    else:
        persistence.cluster.deleted_at = deleted_at

    with pytest.raises(NotFoundException):
        await routes.create_model_file(None, _context(), _create_payload())

    persistence.find_file.assert_not_awaited()
    persistence.list_files.assert_not_awaited()
    persistence.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_create_requires_target_worker(persistence):
    with pytest.raises(InvalidException):
        await routes.create_model_file(
            None, _context(), _create_payload(worker_id=None)
        )

    persistence.get_worker.assert_not_awaited()
    persistence.find_file.assert_not_awaited()
    persistence.create.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("directory_conflict", [False, True])
async def test_create_checks_duplicates_for_authorized_worker(
    persistence, directory_conflict
):
    if directory_conflict:
        persistence.list_files.return_value = [_create_payload()]
    else:
        persistence.find_file.return_value = _create_payload()

    with pytest.raises(AlreadyExistsException):
        await routes.create_model_file(None, _context(), _create_payload())

    persistence.create.assert_not_awaited()


@pytest.fixture
def stored_file(monkeypatch):
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    row = SimpleNamespace(
        id=1,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="test/model",
        huggingface_filename=None,
        model_scope_model_id=None,
        model_scope_file_path=None,
        local_path=None,
        local_dir=None,
        worker_id=20,
        cluster_id=200,
        owner_principal_id=10,
        cleanup_on_delete=None,
        is_lora=False,
        base_model=None,
        size=None,
        download_progress=None,
        resolved_paths=[],
        state=ModelFileStateEnum.DOWNLOADING,
        state_message=None,
        source_index=None,
        created_at=now,
        updated_at=now,
        tokenizer_only=False,
        update=AsyncMock(),
    )
    monkeypatch.setattr(routes.ModelFile, "one_by_id", AsyncMock(return_value=row))
    monkeypatch.setattr(
        routes, "fetch_worker_names", AsyncMock(return_value={20: "worker-20"})
    )
    return row


@pytest.mark.asyncio
@pytest.mark.parametrize("worker_id", [None, 21])
@pytest.mark.parametrize("system", [False, True])
async def test_update_cannot_reassign_worker(stored_file, worker_id, system):
    payload = ModelFileUpdate(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="test/model",
        worker_id=worker_id,
    )
    with pytest.raises(InvalidException):
        await routes.update_model_file(
            None, _context(system=system, scoped_cluster_id=200), 1, payload
        )

    stored_file.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("include_worker", [False, True])
async def test_worker_can_report_download_progress(stored_file, include_worker):
    payload = ModelFileUpdate(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="test/model",
        download_progress=50,
        resolved_paths=["/models/custom/model.bin"],
        **({"worker_id": 20} if include_worker else {}),
    )
    context = _context(principal_id=None, system=True, scoped_cluster_id=200)

    result = await routes.update_model_file(None, context, 1, payload)

    assert result.id == stored_file.id
    assert result.worker_name == "worker-20"
    stored_file.update.assert_awaited_once_with(None, payload)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "patch",
    [
        {"huggingface_repo_id": "other/model"},
        {"huggingface_filename": "other.safetensors"},
        {"local_dir": "/elsewhere"},
        {"source": SourceEnum.LOCAL_PATH, "local_path": "/models/other"},
        {"is_lora": True},
        {"download_progress": 100, "resolved_paths": ["/assets/tokenizer"]},
    ],
)
async def test_tokenizer_file_updates_preserve_the_acquisition_identity(
    stored_file, patch
):
    snapshot = _create_payload().model_dump()
    for field, value in snapshot.items():
        setattr(stored_file, field, value)
    stored_file.tokenizer_only = True
    payload = ModelFileUpdate.model_validate({**snapshot, **patch})
    ctx = _context(system=True, scoped_cluster_id=200)
    if "download_progress" in patch:
        result = await routes.update_model_file(None, ctx, 1, payload)
        assert result.id == stored_file.id
        stored_file.update.assert_awaited_once_with(None, payload)
    else:
        with pytest.raises(InvalidException) as error:
            await routes.update_model_file(None, ctx, 1, payload)
        assert "Tokenizer file identity" in error.value.message
        stored_file.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "context",
    [_context(principal_id=99), _context(system=True, scoped_cluster_id=100)],
)
async def test_update_denies_invisible_file(stored_file, context):
    payload = ModelFileUpdate(
        source=SourceEnum.HUGGING_FACE, huggingface_repo_id="test/model", worker_id=20
    )
    with pytest.raises(NotFoundException):
        await routes.update_model_file(None, context, 1, payload)

    stored_file.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["update", "delete", "reset"])
@pytest.mark.parametrize(
    "context",
    [
        pytest.param(_context(principal_id=10), id="org-owner"),
        pytest.param(_context(principal_id=10, admin=True), id="admin-act-as"),
    ],
)
async def test_global_model_file_mutations_require_platform_admin_all_mode(
    stored_file, action, context
):
    """Global (owner_principal_id=None) model files are not writable by Org owners or act-as admins."""
    stored_file.owner_principal_id = None
    stored_file.instances = []
    stored_file.cleanup_on_delete = False
    stored_file.delete = AsyncMock()

    with pytest.raises(ForbiddenException):
        if action == "update":
            payload = ModelFileUpdate(
                source=SourceEnum.HUGGING_FACE,
                huggingface_repo_id="test/model",
                worker_id=20,
            )
            await routes.update_model_file(None, context, 1, payload)
        elif action == "delete":
            await routes.delete_model_file(None, context, 1, cleanup=True)
        else:
            await routes.reset_model_file(None, context, 1)

    stored_file.update.assert_not_awaited()
    stored_file.delete.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["update", "delete", "reset"])
async def test_global_model_file_mutations_allow_platform_admin_all_mode(
    stored_file, action
):
    """Platform admin in All mode can update, reset, and delete Global model files."""
    stored_file.owner_principal_id = None
    stored_file.instances = []
    stored_file.cleanup_on_delete = False
    stored_file.delete = AsyncMock()
    ctx = _context(principal_id=None, admin=True)

    if action == "update":
        payload = ModelFileUpdate(
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="test/model",
            worker_id=20,
        )
        result = await routes.update_model_file(None, ctx, 1, payload)
        assert result.id == stored_file.id
        stored_file.update.assert_awaited_once()
    elif action == "delete":
        await routes.delete_model_file(None, ctx, 1, cleanup=False)
        stored_file.delete.assert_awaited_once()
    else:
        result = await routes.reset_model_file(None, ctx, 1)
        assert result.id == stored_file.id
        stored_file.update.assert_awaited_once()


@pytest.mark.asyncio
async def test_create_ignores_client_supplied_runtime_fields(persistence):
    payload = _create_payload(
        resolved_paths=["/tmp/arbitrary.txt"],
        size=1234,
        download_progress=100.0,
        state=ModelFileStateEnum.READY,
        state_message="spoofed",
    )

    result = await routes.create_model_file(None, _context(), payload)

    assert result.resolved_paths == []
    assert result.size is None
    assert result.download_progress is None
    assert result.state == ModelFileStateEnum.DOWNLOADING
    assert result.state_message is None
    persistence.create.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(
            ModelFileCreate(
                source=SourceEnum.LOCAL_PATH,
                local_path="/mnt/models/qwen",
                worker_id=20,
                cleanup_on_delete=True,
            ),
            id="local-path",
        ),
        pytest.param(
            ModelFileCreate(
                source=SourceEnum.HUGGING_FACE,
                huggingface_repo_id="test/model",
                local_dir="/mnt/models/custom",
                worker_id=20,
                cleanup_on_delete=True,
            ),
            id="custom-local-dir",
        ),
    ],
)
async def test_create_rejects_cleanup_on_delete_for_external_paths(
    persistence, payload
):
    with pytest.raises(InvalidException):
        await routes.create_model_file(None, _context(), payload)

    persistence.create.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("cleanup_on_delete", [None, False])
async def test_create_allows_local_path_without_cleanup_on_delete(
    persistence, cleanup_on_delete
):
    payload = ModelFileCreate(
        source=SourceEnum.LOCAL_PATH,
        local_path="/mnt/models/qwen",
        worker_id=20,
        cleanup_on_delete=cleanup_on_delete,
    )

    result = await routes.create_model_file(None, _context(), payload)

    assert result.source == SourceEnum.LOCAL_PATH
    assert result.local_path == "/mnt/models/qwen"
    assert result.resolved_paths == []
    persistence.create.assert_awaited_once()


@pytest.mark.asyncio
async def test_update_strips_runtime_fields_from_non_system_callers(stored_file):
    stored_file.source = SourceEnum.HUGGING_FACE
    stored_file.local_dir = None
    stored_file.cleanup_on_delete = False
    stored_file.resolved_paths = ["/cache/huggingface/model"]
    stored_file.size = 42
    stored_file.download_progress = 60.0
    stored_file.state = ModelFileStateEnum.DOWNLOADING
    stored_file.state_message = None

    # Full-object PUT with stale or modified worker-managed fields strips them
    # rather than failing while a download is in progress.
    payload = ModelFileUpdate(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="test/model",
        worker_id=20,
        cleanup_on_delete=True,
        resolved_paths=["/tmp/other"],
        size=999,
        download_progress=10.0,
        state=ModelFileStateEnum.READY,
        state_message="spoofed",
    )

    result = await routes.update_model_file(None, _context(), 1, payload)

    assert result.id == stored_file.id
    stored_file.update.assert_awaited_once()
    submitted = stored_file.update.await_args.args[1]
    assert isinstance(submitted, dict)
    assert submitted["cleanup_on_delete"] is True
    assert set(submitted).isdisjoint(routes._WORKER_MANAGED_FIELDS)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "existing_source,existing_local_dir,patch",
    [
        pytest.param(
            SourceEnum.LOCAL_PATH,
            None,
            {"source": SourceEnum.HUGGING_FACE, "huggingface_repo_id": "test/model"},
            id="change-source-local-to-hf",
        ),
        pytest.param(
            SourceEnum.HUGGING_FACE,
            None,
            {"source": SourceEnum.LOCAL_PATH, "local_path": "/mnt/models/qwen"},
            id="change-source-hf-to-local",
        ),
        pytest.param(
            SourceEnum.HUGGING_FACE,
            "/mnt/models/custom",
            {"huggingface_repo_id": "test/model", "local_dir": None},
            id="clear-local-dir",
        ),
        pytest.param(
            SourceEnum.HUGGING_FACE,
            None,
            {"huggingface_repo_id": "test/model", "local_dir": "/mnt/models/custom"},
            id="set-local-dir",
        ),
    ],
)
async def test_update_rejects_source_or_local_dir_changes_from_non_system(
    stored_file, existing_source, existing_local_dir, patch
):
    stored_file.source = existing_source
    stored_file.local_dir = existing_local_dir
    stored_file.cleanup_on_delete = False
    payload = ModelFileUpdate(
        source=patch.get("source", existing_source),
        worker_id=20,
        **{k: v for k, v in patch.items() if k != "source"},
    )

    with pytest.raises(InvalidException):
        await routes.update_model_file(None, _context(), 1, payload)

    stored_file.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "existing_source,existing_local_dir",
    [
        pytest.param(SourceEnum.LOCAL_PATH, None, id="local-path"),
        pytest.param(
            SourceEnum.HUGGING_FACE, "/mnt/models/custom", id="custom-local-dir"
        ),
    ],
)
async def test_update_rejects_enabling_cleanup_on_delete_for_external_paths(
    stored_file, existing_source, existing_local_dir
):
    stored_file.source = existing_source
    stored_file.local_dir = existing_local_dir
    stored_file.cleanup_on_delete = False
    source_kwargs = (
        {"local_path": "/mnt/models/qwen"}
        if existing_source == SourceEnum.LOCAL_PATH
        else {"huggingface_repo_id": "test/model"}
    )
    payload = ModelFileUpdate(
        source=existing_source,
        local_dir=existing_local_dir,
        worker_id=20,
        cleanup_on_delete=True,
        **source_kwargs,
    )

    with pytest.raises(InvalidException):
        await routes.update_model_file(None, _context(), 1, payload)

    stored_file.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_update_allows_noop_cleanup_flag_on_grandfathered_local_path(stored_file):
    stored_file.source = SourceEnum.LOCAL_PATH
    stored_file.local_path = "/mnt/models/qwen"
    stored_file.local_dir = None
    stored_file.cleanup_on_delete = True
    payload = ModelFileUpdate(
        source=SourceEnum.LOCAL_PATH,
        local_path="/mnt/models/qwen",
        worker_id=20,
        cleanup_on_delete=True,
    )

    result = await routes.update_model_file(None, _context(), 1, payload)

    assert result.id == stored_file.id
    stored_file.update.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source,local_dir",
    [
        pytest.param(SourceEnum.LOCAL_PATH, None, id="local-path"),
        pytest.param(
            SourceEnum.HUGGING_FACE, "/mnt/models/custom", id="custom-local-dir"
        ),
    ],
)
async def test_delete_rejects_cleanup_true_for_external_paths(
    stored_file, source, local_dir
):
    stored_file.source = source
    stored_file.local_dir = local_dir
    stored_file.instances = []
    stored_file.cleanup_on_delete = False
    stored_file.delete = AsyncMock()

    with pytest.raises(InvalidException):
        await routes.delete_model_file(None, _context(), 1, cleanup=True)

    stored_file.update.assert_not_awaited()
    stored_file.delete.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("cleanup_param", [None, False])
@pytest.mark.parametrize(
    "source,local_dir",
    [
        pytest.param(SourceEnum.LOCAL_PATH, None, id="local-path"),
        pytest.param(
            SourceEnum.HUGGING_FACE, "/mnt/models/custom", id="custom-local-dir"
        ),
    ],
)
async def test_delete_clears_legacy_cleanup_flag_on_external_paths(
    stored_file, source, local_dir, cleanup_param
):
    stored_file.source = source
    stored_file.local_dir = local_dir
    stored_file.instances = []
    stored_file.cleanup_on_delete = True
    stored_file.delete = AsyncMock()

    await routes.delete_model_file(None, _context(), 1, cleanup=cleanup_param)

    assert stored_file.cleanup_on_delete is False
    stored_file.update.assert_awaited_once_with(None)
    stored_file.delete.assert_awaited_once_with(None)

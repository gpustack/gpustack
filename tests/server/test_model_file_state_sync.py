"""Regression tests for distributed download-progress → STARTING promotion.

Completion is decided by ModelFile.state alone, not by the display-only
subordinate_workers[].download_progress mirror, and a subordinate
READY event must re-check completion even when its progress already reached 100.
"""

import contextlib
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Optional
from unittest.mock import ANY, AsyncMock, MagicMock, patch

import pytest
from sqlalchemy.orm.attributes import set_committed_value

from gpustack.schemas.model_files import ModelFile, ModelFileStateEnum
from gpustack.schemas.models import (
    DistributedServers,
    LoraListEntry,
    Model,
    ModelInstance,
    ModelInstanceStateEnum,
    ModelInstanceSubordinateWorker,
    ModelSource,
    SourceEnum,
)
from gpustack.schemas.pd_modes import PDPeerStyleEnum
from gpustack.schemas.workers import Worker
from gpustack.server import controllers
from gpustack.server.controllers import (
    _first_resolved_path,
    _refresh_instance_download_progress,
    _sync_main_worker_ready,
    _sync_subordinate_worker,
    ensure_instance_model_file,
    sync_distributed_model_file_state,
    sync_main_worker_model_file_state,
)
from gpustack.utils.lora_model_source import lora_entry_to_model_source
from tests.utils.model import new_model, new_model_instance

MAIN_WORKER_ID = 1
SUB_WORKER_ID = 2


def _model_file(
    id: int,
    worker_id: int,
    state: ModelFileStateEnum,
    resolved_paths,
) -> ModelFile:
    return ModelFile(
        id=id,
        worker_id=worker_id,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="Qwen/Qwen3-0.6B",
        state=state,
        download_progress=100,
        resolved_paths=resolved_paths,
        is_lora=False,
    )


def _distributed_instance(sub_download_progress: Optional[float]) -> ModelInstance:
    instance = new_model_instance(
        1,
        "distributed-instance",
        1,
        worker_id=MAIN_WORKER_ID,
        state=ModelInstanceStateEnum.DOWNLOADING,
    )
    instance.download_progress = 0
    instance.distributed_servers = DistributedServers(
        download_model_files=True,
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=SUB_WORKER_ID,
                download_progress=sub_download_progress,
            )
        ],
    )
    # Both workers' files are physically READY — the single source of truth.
    instance.model_files = [
        _model_file(10, MAIN_WORKER_ID, ModelFileStateEnum.READY, ["/cache/main"]),
        _model_file(20, SUB_WORKER_ID, ModelFileStateEnum.READY, ["/cache/sub"]),
    ]
    return instance


@pytest.fixture(
    params=[
        pytest.param(
            ModelSource(source=SourceEnum.LOCAL_PATH, local_path="/models/base"),
            id="local-exact",
        ),
        pytest.param(
            ModelSource(source=SourceEnum.LOCAL_PATH, local_path="/models/base/"),
            id="local-normalized",
        ),
        pytest.param(
            ModelSource(source=SourceEnum.HUGGING_FACE, huggingface_repo_id="org/base"),
            id="huggingface",
        ),
    ]
)
def base_model_lora(request):
    adapter = request.param
    base = adapter.model_dump()
    if adapter.source == SourceEnum.LOCAL_PATH:
        base["local_path"] = "/models/base"
    model = Model(
        id=1,
        name="base",
        lora_list=[
            LoraListEntry(
                lora_name="adapter",
                source=adapter.source.value,
                local_path=adapter.local_path,
                lora_repo_name=adapter.huggingface_repo_id,
            )
        ],
        **base,
    )
    instance = ModelInstance(
        id=1, name="instance", model_id=1, model_name="base", worker_id=1, **base
    )
    file = ModelFile(
        id=1,
        worker_id=1,
        source_index=adapter.model_source_index,
        state=ModelFileStateEnum.READY,
        resolved_paths=["/cache/base"],
        **adapter.model_dump(),
    )
    return model, instance, file


@pytest.mark.asyncio
async def test_lora_acquisition_skips_base_model_source(
    monkeypatch, caplog, base_model_lora
):
    model, instance, file = base_model_lora
    lookup = AsyncMock(return_value=[file])
    update = AsyncMock()
    create = AsyncMock()
    monkeypatch.setattr(ModelFile, "all_by_field", lookup)
    monkeypatch.setattr(ModelFile, "update", update)
    monkeypatch.setattr(ModelFile, "create", create)

    assert (
        await controllers.get_or_create_lora_model_files_for_instance(
            MagicMock(), instance, model, [], workers={1: Worker(id=1)}
        )
        == []
    )
    assert not file.is_lora
    assert file.base_model is None
    lookup.assert_not_awaited()
    update.assert_not_awaited()
    create.assert_not_awaited()
    assert "matches the base model source" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("is_lora", [False, True])
async def test_lora_acquisition_persists_flag_with_matching_base_descriptor(
    monkeypatch, is_lora
):
    instance = _distributed_instance(None)
    model = new_model(1, "base", huggingface_repo_id="org/base")
    entry = LoraListEntry(lora_name="adapter", lora_repo_name="org/adapter")
    model.lora_list = [entry]
    adapter = lora_entry_to_model_source(entry)
    file = ModelFile(
        id=30,
        worker_id=MAIN_WORKER_ID,
        source_index=adapter.model_source_index,
        is_lora=is_lora,
        base_model="org/base",
        **adapter.model_dump(),
    )
    session = MagicMock()
    update = AsyncMock()
    monkeypatch.setattr(ModelFile, "all_by_field", AsyncMock(return_value=[file]))
    monkeypatch.setattr(ModelFile, "update", update)
    instance.distributed_servers = None

    result = await controllers.get_or_create_lora_model_files_for_instance(
        session,
        instance,
        model,
        [],
        workers={MAIN_WORKER_ID: Worker(id=MAIN_WORKER_ID)},
    )

    assert result == [file]
    assert file.is_lora
    if is_lora:
        update.assert_not_awaited()
    else:
        update.assert_awaited_once_with(session, auto_commit=False)


@pytest.mark.asyncio
async def test_mounted_loras_skip_base_file_marked_as_lora(
    monkeypatch, base_model_lora
):
    model, instance, file = base_model_lora
    file.is_lora = True
    instance.model_files = [file]
    monkeypatch.setattr(Model, "one_by_id", AsyncMock(return_value=model))

    mounted, skipped = await controllers._build_mounted_loras_payload(
        MagicMock(), instance
    )

    assert mounted == []
    assert skipped == ["LoRA 'adapter' skipped: matches the base model source"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "mislabeled-local",
        "mislabeled-local-normalized",
        "shared-cache-row",
        "mislabeled-cache-row",
        "shared-cache-path",
    ],
)
async def test_local_base_file_keeps_primary_role_when_preparing_loras(
    monkeypatch, case
):
    base_path = "/cache/base"
    base = ModelSource(source=SourceEnum.LOCAL_PATH, local_path=base_path)
    cached = ModelSource(source=SourceEnum.HUGGING_FACE, huggingface_repo_id="org/base")
    mislabeled_local = case.startswith("mislabeled-local")
    if mislabeled_local:
        adapter = LoraListEntry(
            lora_name="adapter", source="local_path", local_path="/cache/adapter"
        )
        entries = [adapter]
    else:
        adapter = LoraListEntry(
            lora_name="adapter",
            lora_repo_name="org/base",
            huggingface_filename="adapter.safetensors",
        )
        entries = [
            LoraListEntry(lora_name="collision", lora_repo_name="org/base"),
            adapter,
        ]
    model = Model(id=1, name="base", lora_list=entries, **base.model_dump())
    instance = ModelInstance(
        id=1,
        name="instance",
        model_id=1,
        model_name="base",
        worker_id=MAIN_WORKER_ID,
        state=ModelInstanceStateEnum.INITIALIZING,
        **base.model_dump(),
    )

    def ready_file(id, source, path, *, is_lora=False, base_model=None):
        return ModelFile(
            id=id,
            worker_id=MAIN_WORKER_ID,
            source_index=source.model_source_index,
            state=ModelFileStateEnum.READY,
            resolved_paths=[path],
            is_lora=is_lora,
            base_model=base_model,
            **source.model_dump(),
        )

    direct = ready_file(
        10,
        base,
        base_path,
        is_lora=mislabeled_local,
        base_model={
            "mislabeled-local": base_path,
            "mislabeled-local-normalized": f"{base_path}/",
        }.get(case),
    )
    cache_file = ready_file(
        11,
        cached,
        "/cache/base/" if case == "shared-cache-path" else base_path,
        is_lora=case == "mislabeled-cache-row",
        base_model=base_path if case == "mislabeled-cache-row" else None,
    )
    lora_file = ready_file(
        12,
        lora_entry_to_model_source(adapter),
        "/cache/adapter",
        is_lora=True,
        base_model=base_path,
    )
    primary = (
        cache_file if case in ("shared-cache-row", "mislabeled-cache-row") else direct
    )
    files = [primary, lora_file]
    if mislabeled_local:
        instance.model_files = files
    if case == "shared-cache-path":
        files.append(cache_file)

    async def read_source(_session, field, index):
        assert field == "source_index"
        return [file for file in files if file.source_index == index]

    async def link(_session, _instance_id, linked):
        instance.model_files = linked

    session = MagicMock()
    session.commit = AsyncMock()
    lookup = AsyncMock(side_effect=read_source)
    monkeypatch.setattr(ModelFile, "all_by_field", lookup)
    model_files = AsyncMock(return_value=files)
    monkeypatch.setattr(ModelFile, "all_by_fields", model_files)
    save = AsyncMock()
    monkeypatch.setattr(ModelFile, "save", save)
    monkeypatch.setattr(ModelInstance, "one_by_id", AsyncMock(return_value=instance))
    monkeypatch.setattr(
        ModelInstance, "one_by_id_with_model_files", AsyncMock(return_value=instance)
    )
    monkeypatch.setattr(Model, "one_by_id", AsyncMock(return_value=model))
    monkeypatch.setattr(
        Worker, "all_by_ids", AsyncMock(return_value=[Worker(id=MAIN_WORKER_ID)])
    )
    monkeypatch.setattr(controllers, "_link_instance_primary_model_files", link)
    update_instance = AsyncMock()
    monkeypatch.setattr(controllers.ModelInstanceService, "update", update_instance)

    await controllers.ensure_instance_model_file(session, instance)

    assert instance.model_files == [primary, lora_file]
    assert instance.state == ModelInstanceStateEnum.STARTING
    assert instance.resolved_path == base_path
    assert [(entry.model_file_id, entry.path) for entry in instance.mounted_loras] == [
        (lora_file.id, "/cache/adapter")
    ]
    assert lora_file.is_lora
    assert lora_file.base_model == base_path
    if mislabeled_local:
        assert not primary.is_lora
        assert primary.base_model is None
        save.assert_awaited_once_with(session, auto_commit=False)
    else:
        assert cache_file.is_lora == (case == "mislabeled-cache-row")
        save.assert_not_awaited()
    assert [call.args[2] for call in lookup.await_args_list] == [
        base.model_source_index,
        *([cached.model_source_index] if case == "shared-cache-path" else []),
        lora_file.source_index,
    ]
    model_files.assert_awaited_once()
    update_instance.assert_awaited_once_with(instance)


@pytest.mark.asyncio
async def test_mounted_loras_skip_linked_cache_copy_with_base_path(monkeypatch):
    instance = _distributed_instance(0)
    instance.source = SourceEnum.LOCAL_PATH
    instance.local_path = "/cache/main"
    model = new_model(1, "base", huggingface_repo_id="org/base")
    model.lora_list = [LoraListEntry(lora_name="adapter", lora_repo_name="org/adapter")]
    duplicate = _model_file(
        30, MAIN_WORKER_ID, ModelFileStateEnum.READY, ["/cache/main/"]
    )
    duplicate.huggingface_repo_id = "org/adapter"
    duplicate.is_lora = True
    instance.model_files.append(duplicate)
    monkeypatch.setattr(Model, "one_by_id", AsyncMock(return_value=model))

    mounted, skipped = await controllers._build_mounted_loras_payload(
        MagicMock(), instance
    )

    assert mounted == []
    assert len(skipped) == 1


@pytest.mark.asyncio
async def test_standalone_sglang_without_tokenizer_detaches_old_model_files(
    monkeypatch,
):
    from gpustack.server import controllers

    instance = new_model_instance(
        1, 'router', 2, worker_id=1, state=ModelInstanceStateEnum.INITIALIZING
    )
    instance.role = 'router'
    instance.pd_revision_id = 1
    instance.resolved_path = '/models/old'
    instance.model_files = [_model_file(20, 1, ModelFileStateEnum.ERROR, [])]
    model = new_model(2, 'model', huggingface_repo_id='Qwen/Qwen3-0.6B')
    frozen = SimpleNamespace(
        roles=[],
        _frozen_pd_router=SimpleNamespace(
            backend='sgl-router',
            image_source='role_catalog',
            run_command=None,
            backend_parameters=[],
            env={},
        ),
        _frozen_pd_mode=SimpleNamespace(
            router=SimpleNamespace(
                peers=SimpleNamespace(style=PDPeerStyleEnum.SGLANG_WORKER_URLS),
                command=['sgl-router', '--no-tokenizer'],
                adapter=None,
                protocol=None,
                env={},
            )
        ),
    )
    session = MagicMock()
    service = MagicMock()
    service.update = AsyncMock()
    monkeypatch.setattr(ModelInstance, 'one_by_id', AsyncMock(return_value=instance))
    monkeypatch.setattr(Model, 'one_by_id', AsyncMock(return_value=model))
    monkeypatch.setattr(Worker, 'all_by_ids', AsyncMock(return_value=[Worker(id=1)]))
    monkeypatch.setattr(
        controllers, 'load_pd_execution_model', AsyncMock(return_value=frozen)
    )
    monkeypatch.setattr(
        controllers, 'ModelInstanceService', MagicMock(return_value=service)
    )
    acquire_files = AsyncMock()
    monkeypatch.setattr(
        controllers, 'get_or_create_model_files_for_instance', acquire_files
    )

    await ensure_instance_model_file(session, instance)

    assert instance.state == ModelInstanceStateEnum.STARTING
    assert instance.resolved_path is None
    assert not instance.model_files
    assert not instance.draft_model_files
    service.update.assert_awaited_once_with(instance)
    acquire_files.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "local_path, supported", [(None, True), ("/models/qwen", True), (None, False)]
)
async def test_standalone_sglang_tokenizer_uses_only_required_files(
    monkeypatch, local_path, supported
):
    from gpustack.server import controllers

    instance = new_model_instance(
        1, "router", 2, worker_id=1, state=ModelInstanceStateEnum.INITIALIZING
    )
    instance.role = "router"
    instance.pd_revision_id = 1
    instance.resolved_path = "/models/old"
    instance.draft_model_resolved_path = "/models/draft"
    instance.draft_model_source = ModelSource(
        source=SourceEnum.HUGGING_FACE, huggingface_repo_id="Qwen/Qwen3-0.6B"
    )
    instance.model_files = [_model_file(20, 1, ModelFileStateEnum.ERROR, [])]
    instance.draft_model_files = [_model_file(21, 1, ModelFileStateEnum.ERROR, [])]
    instance.local_path = local_path
    if local_path:
        instance.source = SourceEnum.LOCAL_PATH
    model = new_model(2, "model", huggingface_repo_id="Qwen/Qwen3-0.6B")
    frozen = SimpleNamespace(
        roles=[],
        _frozen_pd_router=SimpleNamespace(
            backend="sgl-router",
            image_source="role_catalog",
            run_command=None,
            backend_parameters=[],
            required_args=["--tokenizer-path", "{{model_path}}/tokenizer.json"],
            env={},
        ),
        _frozen_pd_mode=SimpleNamespace(
            router=SimpleNamespace(
                peers=SimpleNamespace(style=PDPeerStyleEnum.SGLANG_WORKER_URLS),
                command=["sgl-router", "--tokenizer-path", "{{model_path}}"],
                sglang_kv_events=True,
                adapter=None,
                protocol=None,
                env={},
            )
        ),
    )
    session = MagicMock()
    session.commit = AsyncMock()
    service = SimpleNamespace(update=AsyncMock())
    acquire = AsyncMock(return_value=[])
    lora = AsyncMock(return_value=[])
    monkeypatch.setattr(ModelInstance, "one_by_id", AsyncMock(return_value=instance))
    monkeypatch.setattr(Model, "one_by_id", AsyncMock(return_value=model))
    monkeypatch.setattr(
        Worker,
        "all_by_ids",
        AsyncMock(
            return_value=[
                Worker(
                    id=1,
                    status=SimpleNamespace(
                        pd_execution_features=(
                            ["sglang_tokenizer_only"] if supported else []
                        )
                    ),
                )
            ]
        ),
    )
    monkeypatch.setattr(
        controllers, "load_pd_execution_model", AsyncMock(return_value=frozen)
    )
    monkeypatch.setattr(controllers, "ModelInstanceService", lambda session: service)
    monkeypatch.setattr(controllers, "get_or_create_model_files_for_instance", acquire)
    monkeypatch.setattr(
        controllers, "get_or_create_lora_model_files_for_instance", lora
    )
    monkeypatch.setattr(controllers, "sync_instance_files_state", AsyncMock())

    await ensure_instance_model_file(session, instance)

    if not supported:
        assert acquire.await_count == 2
        acquire.assert_any_await(session, instance, workers=ANY)
        acquire.assert_any_await(session, instance, workers=ANY, is_draft_model=True)
        lora.assert_awaited_once()
        return

    assert not instance.model_files
    assert not instance.draft_model_files
    assert instance.draft_model_resolved_path is None
    assert instance.resolved_path == local_path
    lora.assert_not_awaited()
    if local_path:
        assert instance.state == ModelInstanceStateEnum.STARTING
        acquire.assert_not_awaited()
    else:
        acquire.assert_awaited_once_with(
            session, instance, workers=ANY, tokenizer_only=True
        )


def test_model_file_watch_preserves_the_tokenizer_only_marker():
    file = _model_file(20, 1, ModelFileStateEnum.DOWNLOADING, [])
    file.source_index = f"tokenizer-only:{'a' * 64}"
    file.created_at = file.updated_at = datetime.now(timezone.utc)
    event_data = ModelFile._convert_to_public_class(file).model_dump()

    watched = ModelFile.model_validate(event_data)
    assert watched.source_index == file.source_index
    assert watched.tokenizer_only


@pytest.mark.asyncio
async def test_full_model_lookup_does_not_adopt_tokenizer_paths(monkeypatch):
    from gpustack.server.services import ModelFileService

    full = _model_file(20, 1, ModelFileStateEnum.READY, ["/models/qwen"])
    tokenizer = _model_file(21, 1, ModelFileStateEnum.READY, ["/models/qwen"])
    tokenizer.source_index = f"tokenizer-only:{'a' * 64}"
    monkeypatch.setattr(
        ModelFile, "all_by_fields", AsyncMock(return_value=[full, tokenizer])
    )

    assert await ModelFileService(MagicMock()).get_by_resolved_path("/models/qwen") == [
        full
    ]


@pytest.mark.asyncio
async def test_tokenizer_files_do_not_reuse_a_full_model_or_follow_subordinates(
    monkeypatch,
):
    from gpustack.schemas.model_files import tokenizer_only_source_index
    from gpustack.server import controllers

    instance = _distributed_instance(0)
    instance.huggingface_repo_id = "Qwen/Qwen3-0.6B"
    index = tokenizer_only_source_index(instance, MAIN_WORKER_ID)
    full = instance.model_files[0]
    full.source_index = instance.model_source_index
    created = []
    session = MagicMock()

    async def create(_session, file, *, auto_commit):
        assert not auto_commit
        created.append(file)

    async def read(_session, field, value, *, for_update):
        assert field == "source_index"
        assert for_update
        return [file for file in [full, *created] if file.source_index == value]

    monkeypatch.setattr(ModelFile, "create", create)
    monkeypatch.setattr(ModelFile, "all_by_field", read)
    workers = {
        MAIN_WORKER_ID: Worker(id=MAIN_WORKER_ID, cluster_id=5, owner_principal_id=6)
    }
    selected = await controllers.get_or_create_model_files_for_instance(
        session, instance, workers=workers, tokenizer_only=True
    )
    reused = await controllers.get_or_create_model_files_for_instance(
        session, instance, workers=workers, tokenizer_only=True
    )

    assert selected == reused == created
    [file] = created
    assert file.source_index == index != full.source_index
    assert index != tokenizer_only_source_index(instance, SUB_WORKER_ID)
    assert (file.worker_id, file.cluster_id, file.owner_principal_id) == (
        MAIN_WORKER_ID,
        5,
        6,
    )


@pytest.mark.asyncio
async def test_tokenizer_ready_promotes_router_without_a_draft_or_loras(monkeypatch):
    from gpustack.schemas.model_files import tokenizer_only_source_index
    from gpustack.server import controllers

    instance = _distributed_instance(0)
    instance.role = "router"
    instance.draft_model_source = ModelSource(
        source=SourceEnum.HUGGING_FACE, huggingface_repo_id="Qwen/Qwen3-0.6B"
    )
    file = instance.model_files[0]
    file.source_index = tokenizer_only_source_index(instance, MAIN_WORKER_ID)
    instance.model_files = [file]
    lora = AsyncMock()
    monkeypatch.setattr(controllers, "_build_mounted_loras_payload", lora)

    assert not controllers._is_draft_model_file(file, instance)
    assert await controllers._promote_to_starting_if_complete(MagicMock(), instance)
    assert instance.resolved_path == "/cache/main"
    assert instance.state == ModelInstanceStateEnum.STARTING
    lora.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('subordinate', [False, True])
async def test_discarded_download_bytes_reduce_displayed_progress(subordinate):
    instance = _distributed_instance(sub_download_progress=50)
    instance.download_progress = 50
    file = instance.model_files[1 if subordinate else 0]
    file.state = ModelFileStateEnum.DOWNLOADING
    file.download_progress = 30

    if subordinate:
        worker = instance.distributed_servers.subordinate_workers[0]
        changed = await _sync_subordinate_worker(MagicMock(), instance, worker, file)
        progress = worker.download_progress
    else:
        changed = _refresh_instance_download_progress(instance, file)
        progress = instance.download_progress

    assert changed
    assert progress == 30
    assert instance.state == ModelInstanceStateEnum.DOWNLOADING


@contextlib.contextmanager
def _patched(instance: ModelInstance, model=None):
    """Patch every DB touchpoint so the sync runs in-memory, while letting
    _download_completed execute for real against instance.model_files."""
    service = MagicMock()
    service.return_value.update = AsyncMock()
    stored_servers = instance.distributed_servers.model_copy(deep=True)

    async def load_instance(*args, **kwargs):
        # An ORM refresh replaces nested JSON with its persisted value.
        set_committed_value(
            instance, "distributed_servers", stored_servers.model_copy(deep=True)
        )
        return instance

    patches = [
        patch.object(
            ModelInstance,
            "one_by_id_with_model_files",
            AsyncMock(side_effect=load_instance),
        ),
        patch.object(ModelInstance, "one_by_id", AsyncMock(return_value=instance)),
        patch("gpustack.server.controllers.ModelInstanceService", service),
        patch.object(Model, "one_by_id", AsyncMock(return_value=model)),
    ]
    with contextlib.ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        yield service.return_value


@pytest.mark.asyncio
async def test_main_worker_ready_promotes_despite_lagging_subordinate_progress():
    """All ModelFiles are READY but the subordinate's display progress is stuck
    below 100. The final main-worker READY event must still promote to STARTING."""
    instance = _distributed_instance(sub_download_progress=50)
    main_file = instance.model_files[0]

    with _patched(instance):
        await sync_main_worker_model_file_state(MagicMock(), main_file, instance)

    assert instance.state == ModelInstanceStateEnum.STARTING
    assert instance.download_progress == 100


@pytest.mark.asyncio
async def test_subordinate_ready_promotes_when_progress_already_100():
    """The subordinate's last DOWNLOADING report already pushed progress to 100,
    so the READY event finds progress == 100. It must still re-check completion
    and promote to STARTING."""
    instance = _distributed_instance(sub_download_progress=100)
    sub_file = instance.model_files[1]  # worker_id == SUB_WORKER_ID, READY

    with _patched(instance):
        await sync_distributed_model_file_state(MagicMock(), sub_file, instance)

    assert instance.state == ModelInstanceStateEnum.STARTING


@pytest.mark.asyncio
async def test_promotion_backfills_resolved_path_from_ready_primary_file():
    """Reaching STARTING must always carry a resolved_path, otherwise the worker
    crashes with Path(None) ("expected str, bytes or os.PathLike object, not
    NoneType"). The subordinate READY path promotes without setting resolved_path,
    and a concurrent main-worker event may promote off a snapshot where it is
    still None. Promotion must backfill it from the READY primary ModelFile."""
    instance = _distributed_instance(sub_download_progress=100)
    instance.resolved_path = None
    sub_file = instance.model_files[1]  # subordinate file, never owns resolved_path

    with _patched(instance):
        await sync_distributed_model_file_state(MagicMock(), sub_file, instance)

    assert instance.state == ModelInstanceStateEnum.STARTING
    assert instance.resolved_path == "/cache/main"


@pytest.mark.asyncio
async def test_promotion_uses_primary_path_when_ready_adapter_is_first():
    instance = _distributed_instance(sub_download_progress=100)
    adapter = _model_file(
        30, MAIN_WORKER_ID, ModelFileStateEnum.READY, ["/cache/adapter"]
    )
    adapter.huggingface_repo_id = "org/adapter"
    adapter.is_lora = True
    adapter.base_model = "org/base"
    sub_file = instance.model_files[1]
    instance.model_files.insert(0, adapter)

    with _patched(instance):
        await sync_distributed_model_file_state(MagicMock(), sub_file, instance)

    assert instance.state == ModelInstanceStateEnum.STARTING
    assert instance.resolved_path == "/cache/main"
    assert adapter.is_lora
    assert adapter.base_model == "org/base"


@pytest.mark.asyncio
@pytest.mark.parametrize("is_lora", [False, True])
@pytest.mark.parametrize("main_worker_event", [False, True])
@pytest.mark.parametrize(
    "local_path,ready_weights",
    [
        pytest.param(
            "/cache/repo/B.gguf",
            ["/cache/./repo/B.gguf", "/cache/repo/B.gguf"],
            id="prefer-exact",
        ),
        pytest.param(
            "/cache/./repo/B.gguf", ["/cache/repo/B.gguf"], id="equivalent-at-ready"
        ),
    ],
)
async def test_local_base_uses_selected_path_from_shared_cache(
    is_lora, main_worker_event, local_path, ready_weights
):
    instance = _distributed_instance(sub_download_progress=100)
    instance.source = SourceEnum.LOCAL_PATH
    instance.local_path = local_path
    main_file, sub_file = instance.model_files
    for file in (main_file, sub_file):
        file.state = ModelFileStateEnum.DOWNLOADING
        file.resolved_paths = [instance.local_path]
        file.is_lora = is_lora
        file.base_model = "org/base" if is_lora else None

    session = MagicMock()
    with (
        patch.object(ModelFile, "all_by_field", AsyncMock(return_value=[])),
        patch.object(
            ModelFile, "all_by_fields", AsyncMock(return_value=[main_file, sub_file])
        ),
    ):
        instance.model_files = await controllers.get_model_files_for_instance(
            session, instance
        )
    assert instance.model_files == [main_file, sub_file]

    main_file.resolved_paths = [
        "/cache/repo/mmproj-base.gguf",
        "/cache/repo/A.gguf",
        *ready_weights,
    ]
    main_file.state = ModelFileStateEnum.READY

    with _patched(instance) as service:
        if main_worker_event:
            await sync_main_worker_model_file_state(session, main_file, instance)
            assert instance.state == ModelInstanceStateEnum.DOWNLOADING
        else:
            sub_file.resolved_paths = ["/cache/repo/B.gguf"]
            sub_file.state = ModelFileStateEnum.READY
            await sync_distributed_model_file_state(session, sub_file, instance)
            assert instance.state == ModelInstanceStateEnum.STARTING

    assert instance.resolved_path == "/cache/repo/B.gguf"
    assert main_file.is_lora is is_lora
    assert main_file.base_model == ("org/base" if is_lora else None)
    service.update.assert_awaited_once_with(instance)


@pytest.mark.asyncio
@pytest.mark.parametrize("progress", [None, 0, 50, 100])
@pytest.mark.parametrize("main_ready", [False, True])
@pytest.mark.parametrize("with_lora", [False, True])
async def test_subordinate_ready_persists_progress(progress, main_ready, with_lora):
    instance = _distributed_instance(sub_download_progress=progress)
    if not main_ready:
        instance.model_files[0].state = ModelFileStateEnum.DOWNLOADING
    model = new_model(1, "test", huggingface_repo_id="Qwen/Qwen3-0.6B")
    if with_lora:
        model.lora_list = [
            LoraListEntry(lora_name="adapter", lora_repo_name="test/adapter")
        ]
        lora_file = _model_file(
            30, MAIN_WORKER_ID, ModelFileStateEnum.READY, ["/cache/adapter"]
        )
        lora_file.is_lora = True
        lora_file.huggingface_repo_id = "test/adapter"
        instance.model_files.append(lora_file)

    with _patched(instance, model) as service:
        await sync_distributed_model_file_state(
            MagicMock(), instance.model_files[1], instance
        )

    assert instance.distributed_servers.subordinate_workers[0].download_progress == 100
    assert instance.state == (
        ModelInstanceStateEnum.STARTING
        if main_ready
        else ModelInstanceStateEnum.DOWNLOADING
    )
    if progress != 100 or main_ready:
        service.update.assert_awaited_once_with(instance)
    else:
        service.update.assert_not_awaited()
    if main_ready:
        assert instance.resolved_path == "/cache/main"
        assert len(instance.mounted_loras) == int(with_lora)
        if with_lora:
            assert instance.mounted_loras[0].path == "/cache/adapter"


@pytest.mark.asyncio
@pytest.mark.parametrize("draft_ready", [False, True])
async def test_subordinate_ready_preserves_progress_while_waiting_for_draft(
    draft_ready,
):
    instance = _distributed_instance(sub_download_progress=0)
    instance.draft_model_source = ModelSource(
        source=SourceEnum.HUGGING_FACE, huggingface_repo_id="test/draft"
    )
    draft_file = _model_file(
        30,
        MAIN_WORKER_ID,
        ModelFileStateEnum.READY if draft_ready else ModelFileStateEnum.DOWNLOADING,
        ["/cache/draft"] if draft_ready else None,
    )
    draft_file.huggingface_repo_id = "test/draft"
    instance.draft_model_files = [draft_file]

    with _patched(instance) as service:
        await sync_distributed_model_file_state(
            MagicMock(), instance.model_files[1], instance
        )

    service.update.assert_awaited_once_with(instance)
    assert instance.distributed_servers.subordinate_workers[0].download_progress == 100
    assert instance.state == (
        ModelInstanceStateEnum.STARTING
        if draft_ready
        else ModelInstanceStateEnum.DOWNLOADING
    )
    if draft_ready:
        assert instance.draft_model_resolved_path == "/cache/draft"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "file_state, instance_state, needs_files",
    [
        (ModelFileStateEnum.DOWNLOADING, ModelInstanceStateEnum.DOWNLOADING, False),
        (ModelFileStateEnum.ERROR, ModelInstanceStateEnum.DOWNLOADING, False),
        (ModelFileStateEnum.READY, ModelInstanceStateEnum.DOWNLOADING, True),
        (ModelFileStateEnum.READY, ModelInstanceStateEnum.INITIALIZING, True),
        (ModelFileStateEnum.READY, ModelInstanceStateEnum.STARTING, False),
        (ModelFileStateEnum.READY, ModelInstanceStateEnum.RUNNING, False),
    ],
)
async def test_subordinate_loads_files_only_for_completion(
    file_state, instance_state, needs_files
):
    instance = _distributed_instance(sub_download_progress=79)
    instance.state = instance_state
    file = instance.model_files[1]
    file.state = file_state
    file.download_progress = 99
    file.state_message = (
        "Download failed" if file_state == ModelFileStateEnum.ERROR else ""
    )

    with _patched(instance) as service:
        await sync_distributed_model_file_state(MagicMock(), file, instance)
        loader = ModelInstance.one_by_id_with_model_files
        if needs_files:
            loader.assert_awaited_once()
        else:
            loader.assert_not_awaited()

    service.update.assert_awaited_once_with(instance)
    if file_state == ModelFileStateEnum.ERROR:
        assert instance.state == ModelInstanceStateEnum.ERROR
        assert instance.state_message == "Download failed"
    else:
        subordinate = instance.distributed_servers.subordinate_workers[0]
        expected_progress = 100 if file_state == ModelFileStateEnum.READY else 99
        assert subordinate.download_progress == expected_progress


@pytest.mark.asyncio
@pytest.mark.parametrize('still_linked', [False, True])
async def test_file_event_rechecks_association_after_managed_recovery(
    monkeypatch, still_linked
):
    from gpustack.server import controllers
    from gpustack.server.bus import Event, EventType

    instance = _distributed_instance(sub_download_progress=0)
    old_snapshot = instance.model_copy(deep=True)
    file = instance.model_files[0]
    set_committed_value(file, 'instances', [old_snapshot])
    set_committed_value(file, 'draft_instances', [])
    if not still_linked:
        set_committed_value(instance, 'model_files', [])
    session = MagicMock()

    @contextlib.asynccontextmanager
    async def session_context():
        yield session

    monkeypatch.setattr(controllers, 'async_session', session_context)
    monkeypatch.setattr(ModelFile, 'one_by_id', AsyncMock(return_value=file))
    load = AsyncMock(return_value=instance)
    monkeypatch.setattr(ModelInstance, 'one_by_id_with_model_files', load)
    sync = AsyncMock()
    monkeypatch.setattr(controllers, 'sync_main_worker_model_file_state', sync)

    await controllers.ModelFileController()._reconcile(Event(EventType.UPDATED, file))

    load.assert_awaited_once_with(session, instance.id, for_update=True)
    assert sync.await_count == int(still_linked)
    if still_linked:
        sync.assert_awaited_once_with(session, file, instance)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case", ["missing-main", "deleted-peer", "reassigned-peer", "live"]
)
async def test_file_acquisition_requires_current_locked_workers(monkeypatch, case):
    instance = _distributed_instance(0)
    instance.state = ModelInstanceStateEnum.INITIALIZING
    instance.source = SourceEnum.HUGGING_FACE
    instance.huggingface_repo_id = "org/base"
    instance.model_files = []
    instance.draft_model_source = ModelSource(
        source=SourceEnum.HUGGING_FACE, huggingface_repo_id="org/draft"
    )
    model = new_model(1, "base", huggingface_repo_id="org/base")
    model.lora_list = [LoraListEntry(lora_name="adapter", lora_repo_name="org/adapter")]
    # A model on shared infrastructure can belong to a different organization.
    model.owner_principal_id = instance.owner_principal_id = 42
    event = instance.model_copy(deep=True)
    workers = [
        Worker(id=wid, cluster_id=5, owner_principal_id=6)
        for wid in (MAIN_WORKER_ID, SUB_WORKER_ID)
    ]
    if case == "missing-main":
        workers.pop(0)
    elif case == "deleted-peer":
        workers[1].deleted_at = datetime.now(timezone.utc)
    elif case == "reassigned-peer":
        instance.distributed_servers.subordinate_workers[0].worker_id = 3

    session = MagicMock(commit=AsyncMock())
    locks = MagicMock()
    locks.workers = AsyncMock(return_value=workers)
    locks.instance = AsyncMock(return_value=instance)
    create = AsyncMock(return_value=None)
    monkeypatch.setattr(Worker, "all_by_ids", locks.workers)
    monkeypatch.setattr(Worker, "all_by_fields", AsyncMock(return_value=workers))
    monkeypatch.setattr(ModelInstance, "one_by_id", locks.instance)
    monkeypatch.setattr(Model, "one_by_id", AsyncMock(return_value=model))
    monkeypatch.setattr(ModelFile, "all_by_field", AsyncMock(return_value=[]))
    monkeypatch.setattr(ModelFile, "create", create)
    monkeypatch.setattr(controllers, "sync_instance_files_state", AsyncMock())

    await ensure_instance_model_file(session, event)

    if case != "live":
        create.assert_not_awaited()
        session.commit.assert_not_awaited()
        return
    assert [call[0] for call in locks.mock_calls] == ["workers", "instance"]
    locks.workers.assert_awaited_once_with(
        session, {MAIN_WORKER_ID, SUB_WORKER_ID}, for_update=True, refresh=True
    )
    assert {
        (
            file.worker_id,
            file.huggingface_repo_id,
            file.cluster_id,
            file.owner_principal_id,
        )
        for file in (call.args[1] for call in create.await_args_list)
    } == {
        (wid, repo, 5, 6)
        for wid in (MAIN_WORKER_ID, SUB_WORKER_ID)
        for repo in ("org/base", "org/draft", "org/adapter")
    }
    session.commit.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize('retired', [False, True])
async def test_file_preparation_checks_generation_under_lock(monkeypatch, retired):
    from gpustack.server import controllers

    instance = _distributed_instance(sub_download_progress=0)
    instance.state = ModelInstanceStateEnum.INITIALIZING
    event = instance.model_copy(deep=True)
    if retired:
        instance.restart_count = (instance.restart_count or 0) + 1
    monkeypatch.setattr(
        Worker, "all_by_ids", AsyncMock(return_value=[Worker(id=1), Worker(id=2)])
    )
    load = AsyncMock(return_value=instance)
    monkeypatch.setattr(ModelInstance, 'one_by_id', load)
    monkeypatch.setattr(Model, 'one_by_id', AsyncMock(return_value=None))
    sync = AsyncMock()
    monkeypatch.setattr(controllers, 'sync_instance_files_state', sync)
    await controllers.ensure_instance_model_file(MagicMock(), event)
    assert sync.await_count == int(not retired)
    assert load.await_args.kwargs.get('for_update') is True
    assert load.await_args.kwargs.get('refresh') is True


@pytest.mark.asyncio
async def test_file_sync_rechecks_generation_after_each_commit(monkeypatch):
    from gpustack.server import controllers

    instance = _distributed_instance(sub_download_progress=0)
    files = list(instance.model_files)
    expected = instance.restart_count or 0

    async def load(*args, **kwargs):
        return instance

    monkeypatch.setattr(
        ModelInstance, 'one_by_id_with_model_files', AsyncMock(side_effect=load)
    )

    async def recover(*args, **kwargs):
        instance.restart_count = expected + 1

    primary = AsyncMock(side_effect=recover)
    subordinate = AsyncMock()
    monkeypatch.setattr(controllers, 'sync_main_worker_model_file_state', primary)
    monkeypatch.setattr(controllers, 'sync_distributed_model_file_state', subordinate)
    await controllers.sync_instance_files_state(MagicMock(), instance, files)
    primary.assert_awaited_once()
    subordinate.assert_not_awaited()


@pytest.mark.parametrize("prefer_projector", [False, True])
def test_first_resolved_path_skips_mmproj(prefer_projector):
    # The primary resolved path feeds `-m`; projector files must never be
    # picked even when they lead the list (stale or reordered records).
    file = _model_file(
        10,
        MAIN_WORKER_ID,
        ModelFileStateEnum.READY,
        [
            "/cache/model_scope/ggml-org/vllm-d3-mini-GGUF/mmproj-vllm-d3-mini-Q8_0.gguf",
            "/cache/model_scope/ggml-org/vllm-d3-mini-GGUF/vllm-d3-mini-BF16.gguf",
        ],
    )

    assert (
        _first_resolved_path(
            [file],
            preferred_cached_path=file.resolved_paths[0] if prefer_projector else None,
        )
        == file.resolved_paths[1]
    )


def test_first_resolved_path_preserves_local_shard_order():
    paths = ["/models/model-00001-of-00002.gguf", "/models/model-00002-of-00002.gguf"]
    file = ModelFile(
        source=SourceEnum.LOCAL_PATH, local_path=paths[1], resolved_paths=paths
    )

    assert _first_resolved_path([file], preferred_cached_path=paths[1]) == paths[0]


def test_equivalent_resolved_path_does_not_reclassify_local_lora():
    instance = _distributed_instance(sub_download_progress=100)
    instance.source = SourceEnum.LOCAL_PATH
    instance.local_path = "/models/./base"
    adapter = ModelFile(
        worker_id=MAIN_WORKER_ID,
        source=SourceEnum.LOCAL_PATH,
        local_path="/models/adapter",
        resolved_paths=["/models/base"],
        is_lora=True,
        base_model="/models/base",
    )

    assert not controllers._is_primary_instance_model_file(adapter, instance)


@pytest.mark.asyncio
async def test_main_worker_ready_picks_main_over_mmproj(monkeypatch):
    from gpustack.server import controllers

    instance = _distributed_instance(sub_download_progress=100)
    instance.state = ModelInstanceStateEnum.DOWNLOADING
    file = _model_file(
        10,
        MAIN_WORKER_ID,
        ModelFileStateEnum.READY,
        [
            "/cache/mmproj-vllm-d3-mini-Q8_0.gguf",
            "/cache/vllm-d3-mini-BF16.gguf",
        ],
    )

    async def no_promote(session, instance):
        return False

    monkeypatch.setattr(controllers, '_promote_to_starting_if_complete', no_promote)

    await _sync_main_worker_ready(MagicMock(), instance, file, False)

    assert instance.resolved_path == "/cache/vllm-d3-mini-BF16.gguf"


@pytest.mark.asyncio
async def test_main_worker_ready_skips_update_when_only_mmproj_resolved(monkeypatch):
    from gpustack.server import controllers

    # A projector-only file list leaves resolved_path unset; the handler
    # must not flag need_update, which would re-run the instance update on
    # every subsequent READY sync.
    instance = _distributed_instance(sub_download_progress=100)
    instance.state = ModelInstanceStateEnum.DOWNLOADING
    file = _model_file(
        10,
        MAIN_WORKER_ID,
        ModelFileStateEnum.READY,
        ["/cache/mmproj-vllm-d3-mini-Q8_0.gguf"],
    )

    async def no_promote(session, instance):
        return False

    monkeypatch.setattr(controllers, '_promote_to_starting_if_complete', no_promote)
    monkeypatch.setattr(
        controllers, '_refresh_instance_download_progress', lambda *a, **k: False
    )

    need_update = await _sync_main_worker_ready(MagicMock(), instance, file, False)

    assert instance.resolved_path is None
    assert need_update is False


@pytest.mark.asyncio
async def test_projector_only_ready_files_finish_download_sync():
    instance = _distributed_instance(sub_download_progress=100)
    for file in instance.model_files:
        file.resolved_paths = ["/cache/mmproj-vllm-d3-mini-Q8_0.gguf"]

    with _patched(instance) as service:
        await sync_main_worker_model_file_state(
            MagicMock(), instance.model_files[0], instance
        )

    assert instance.state == ModelInstanceStateEnum.STARTING
    assert instance.resolved_path is None
    service.update.assert_awaited_once_with(instance)

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from gpustack_runtime.deployer import WorkloadStatusStateEnum

from gpustack.schemas.models import (
    BackendEnum,
    ModelInstanceStateEnum,
    ModelPublic,
)
from gpustack.worker.serve_manager import ServeManager
from tests.utils.model import new_model, new_model_instance


def _build_serve_manager(worker_id: int = 1):
    clientset = MagicMock()
    clientset.model_instances.list.return_value = SimpleNamespace(items=[])
    clientset.cache_service_instances.list.return_value = SimpleNamespace(items=[])
    cfg = SimpleNamespace(log_dir="/tmp")
    manager = ServeManager(lambda: worker_id, lambda: clientset, cfg)
    manager._inference_backend_manager = MagicMock()
    return manager, clientset


def test_surviving_running_instance_refreshes_meta_once_and_clears_stale_keys():
    """An instance already RUNNING when the worker starts refreshes model.meta
    once per worker lifecycle and replaces stale context keys from another
    backend."""
    manager, clientset = _build_serve_manager(worker_id=1)
    raw_model = new_model(
        1,
        "qwen",
        huggingface_repo_id="org/qwen",
        backend=BackendEnum.VLLM.value,
        meta={"n_ctx": 8192, "n_slot": 2, "languages": ["en"]},
    )
    model_public = ModelPublic.model_validate(
        {
            **raw_model.model_dump(),
            "created_at": "2026-12-09T00:00:00Z",
            "updated_at": "2026-12-09T00:00:00Z",
        }
    )
    mi = new_model_instance(
        1, "qwen-1", 1, worker_id=1, state=ModelInstanceStateEnum.RUNNING
    )
    mi.worker_ip = "10.0.0.1"
    mi.port = 8000
    clientset.model_instances.list.return_value = SimpleNamespace(items=[mi])
    clientset.models.get.return_value = model_public

    with (
        patch(
            "gpustack.worker.serve_manager.get_workload",
            return_value=SimpleNamespace(state=WorkloadStatusStateEnum.RUNNING),
        ),
        patch.object(manager, "_is_provisioning", return_value=False),
        patch.object(manager, "_ensure_container_log_persistence"),
        patch.object(manager, "_get_health_check_path", return_value="/health"),
        patch(
            "gpustack.worker.serve_manager.get_meta_from_running_instance",
            return_value={"max_model_len": 262144},
        ) as fetch_meta,
    ):
        manager.sync_model_instances_state()
        # A subsequent sync tick must not re-fetch metadata for the same instance.
        manager.sync_model_instances_state()

    fetch_meta.assert_called_once()
    clientset.models.update.assert_called_once()
    assert clientset.models.update.call_args.kwargs["model_update"].meta == {
        "languages": ["en"],
        "max_model_len": 262144,
    }


def test_transition_to_running_marks_meta_synced_so_next_tick_does_not_refetch():
    """An instance that transitions into RUNNING fetches metadata during the
    transition and does not duplicate the fetch on the following RUNNING tick."""
    manager, clientset = _build_serve_manager(worker_id=1)
    raw_model = new_model(
        1,
        "qwen",
        huggingface_repo_id="org/qwen",
        backend=BackendEnum.VLLM.value,
        meta={},
    )
    model_public = ModelPublic.model_validate(
        {
            **raw_model.model_dump(),
            "created_at": "2026-12-09T00:00:00Z",
            "updated_at": "2026-12-09T00:00:00Z",
        }
    )
    mi = new_model_instance(
        1, "qwen-1", 1, worker_id=1, state=ModelInstanceStateEnum.STARTING
    )
    mi.worker_ip = "10.0.0.1"
    mi.port = 8000
    clientset.model_instances.list.return_value = SimpleNamespace(items=[mi])
    clientset.models.get.return_value = model_public

    with (
        patch(
            "gpustack.worker.serve_manager.get_workload",
            return_value=SimpleNamespace(state=WorkloadStatusStateEnum.RUNNING),
        ),
        patch.object(manager, "_is_provisioning", return_value=False),
        patch.object(manager, "_ensure_container_log_persistence"),
        patch.object(manager, "_get_health_check_path", return_value="/health"),
        patch.object(manager, "_report_model_instance", return_value=mi),
        patch(
            "gpustack.worker.serve_manager.get_meta_from_running_instance",
            return_value={"max_model_len": 262144},
        ) as fetch_meta,
        patch(
            "gpustack.worker.serve_manager.is_ready",
            return_value=True,
        ),
    ):
        manager.sync_model_instances_state()
        mi.state = ModelInstanceStateEnum.RUNNING
        manager.sync_model_instances_state()

    fetch_meta.assert_called_once()


def test_surviving_running_instance_retries_meta_refresh_after_transient_error():
    """A transient update failure during a surviving RUNNING instance's meta
    refresh leaves it eligible to retry on the next sync tick."""
    manager, clientset = _build_serve_manager(worker_id=1)
    raw_model = new_model(
        1,
        "qwen",
        huggingface_repo_id="org/qwen",
        backend=BackendEnum.VLLM.value,
        meta={"max_model_len": 1048576},
    )
    model_public = ModelPublic.model_validate(
        {
            **raw_model.model_dump(),
            "created_at": "2026-12-09T00:00:00Z",
            "updated_at": "2026-12-09T00:00:00Z",
        }
    )
    mi = new_model_instance(
        1, "qwen-1", 1, worker_id=1, state=ModelInstanceStateEnum.RUNNING
    )
    mi.worker_ip = "10.0.0.1"
    mi.port = 8000
    clientset.model_instances.list.return_value = SimpleNamespace(items=[mi])
    clientset.models.get.return_value = model_public
    clientset.models.update.side_effect = [RuntimeError("503 unavailable"), None]

    with (
        patch(
            "gpustack.worker.serve_manager.get_workload",
            return_value=SimpleNamespace(state=WorkloadStatusStateEnum.RUNNING),
        ),
        patch.object(manager, "_is_provisioning", return_value=False),
        patch.object(manager, "_ensure_container_log_persistence"),
        patch.object(manager, "_get_health_check_path", return_value="/health"),
        patch(
            "gpustack.worker.serve_manager.get_meta_from_running_instance",
            return_value={"max_model_len": 262144},
        ) as fetch_meta,
    ):
        manager.sync_model_instances_state()
        assert mi.id not in manager._meta_synced_instances
        manager.sync_model_instances_state()
        assert mi.id in manager._meta_synced_instances
        # Once succeeded, a subsequent tick does not fetch again.
        manager.sync_model_instances_state()

    assert fetch_meta.call_count == 2
    assert clientset.models.update.call_count == 2
    assert clientset.models.update.call_args.kwargs["model_update"].meta == {
        "max_model_len": 262144
    }

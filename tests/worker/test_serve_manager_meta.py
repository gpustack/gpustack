from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import requests
from gpustack_runtime.deployer import WorkloadStatusStateEnum

from gpustack.schemas.models import (
    BackendEnum,
    DisaggregationSpec,
    ModelInstanceStateEnum,
    ModelPublic,
    PDModeEnum,
    RoleSpec,
)
from gpustack.worker.serve_manager import (
    _META_REFRESH_RETRY_INTERVAL_SECONDS,
    ServeManager,
)
from tests.utils.model import new_model, new_model_instance


def _build_serve_manager(worker_id: int = 1):
    clientset = MagicMock()
    clientset.model_instances.list.return_value = SimpleNamespace(items=[])
    clientset.cache_service_instances.list.return_value = SimpleNamespace(items=[])
    cfg = SimpleNamespace(log_dir="/tmp")
    manager = ServeManager(lambda: worker_id, lambda: clientset, cfg)
    manager._inference_backend_manager = MagicMock()
    return manager, clientset


def _model_public(raw_model):
    return ModelPublic.model_validate(
        {
            **raw_model.model_dump(),
            "created_at": "2026-12-09T00:00:00Z",
            "updated_at": "2026-12-09T00:00:00Z",
        }
    )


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
    mi = new_model_instance(
        1, "qwen-1", 1, worker_id=1, state=ModelInstanceStateEnum.RUNNING
    )
    mi.worker_ip = "10.0.0.1"
    mi.port = 8000
    clientset.model_instances.list.return_value = SimpleNamespace(items=[mi])
    clientset.models.get.return_value = _model_public(raw_model)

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
    mi = new_model_instance(
        1, "qwen-1", 1, worker_id=1, state=ModelInstanceStateEnum.STARTING
    )
    mi.worker_ip = "10.0.0.1"
    mi.port = 8000
    clientset.model_instances.list.return_value = SimpleNamespace(items=[mi])
    clientset.models.get.return_value = _model_public(raw_model)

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


def test_surviving_running_instance_retries_meta_refresh_after_cooldown():
    """A transient server-update failure leaves the instance unsynced,
    throttles retries during the cooldown window, and retries once the
    cooldown elapses."""
    manager, clientset = _build_serve_manager(worker_id=1)
    raw_model = new_model(
        1,
        "qwen",
        huggingface_repo_id="org/qwen",
        backend=BackendEnum.VLLM.value,
        meta={"max_model_len": 1048576},
    )
    mi = new_model_instance(
        1, "qwen-1", 1, worker_id=1, state=ModelInstanceStateEnum.RUNNING
    )
    mi.worker_ip = "10.0.0.1"
    mi.port = 8000
    clientset.model_instances.list.return_value = SimpleNamespace(items=[mi])
    clientset.models.get.return_value = _model_public(raw_model)
    clientset.models.update.side_effect = [RuntimeError("503 unavailable"), None]

    clock = [100.0]

    with (
        patch(
            "gpustack.worker.serve_manager.time.monotonic", side_effect=lambda: clock[0]
        ),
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
        # Within cooldown: skipped without re-fetching.
        clock[0] += _META_REFRESH_RETRY_INTERVAL_SECONDS / 2
        manager.sync_model_instances_state()
        assert fetch_meta.call_count == 1
        # Past cooldown: retries and succeeds.
        clock[0] += _META_REFRESH_RETRY_INTERVAL_SECONDS
        manager.sync_model_instances_state()
        assert mi.id in manager._meta_synced_instances
        # Once succeeded, subsequent ticks do not fetch again.
        clock[0] += _META_REFRESH_RETRY_INTERVAL_SECONDS * 2
        manager.sync_model_instances_state()

    assert fetch_meta.call_count == 2
    assert clientset.models.update.call_count == 2
    assert clientset.models.update.call_args.kwargs["model_update"].meta == {
        "max_model_len": 262144
    }


def test_surviving_running_instance_retries_on_http_timeout_but_not_404():
    """Transient HTTP timeouts leave the instance eligible for retry after the
    cooldown, whereas permanent 404 responses (e.g. a custom backend without
    /v1/models) mark synced immediately so logs are not spammed."""
    manager, clientset = _build_serve_manager(worker_id=1)
    raw_model = new_model(
        1,
        "qwen",
        huggingface_repo_id="org/qwen",
        backend=BackendEnum.VLLM.value,
        meta={"max_model_len": 1048576},
    )
    mi = new_model_instance(
        1, "qwen-1", 1, worker_id=1, state=ModelInstanceStateEnum.RUNNING
    )
    mi.worker_ip = "10.0.0.1"
    mi.port = 8000
    clientset.model_instances.list.return_value = SimpleNamespace(items=[mi])
    clientset.models.get.return_value = _model_public(raw_model)

    ok_response = MagicMock()
    ok_response.raise_for_status.return_value = None
    ok_response.json.return_value = {"data": [{"max_model_len": 262144}]}

    clock = [200.0]

    with (
        patch(
            "gpustack.worker.serve_manager.time.monotonic", side_effect=lambda: clock[0]
        ),
        patch(
            "gpustack.worker.serve_manager.get_workload",
            return_value=SimpleNamespace(state=WorkloadStatusStateEnum.RUNNING),
        ),
        patch.object(manager, "_is_provisioning", return_value=False),
        patch.object(manager, "_ensure_container_log_persistence"),
        patch.object(manager, "_get_health_check_path", return_value="/health"),
        patch(
            "gpustack.worker.model_meta.requests.get",
            side_effect=[requests.Timeout("timed out"), ok_response],
        ) as http_get,
    ):
        manager.sync_model_instances_state()
        assert mi.id not in manager._meta_synced_instances
        clock[0] += _META_REFRESH_RETRY_INTERVAL_SECONDS + 1
        manager.sync_model_instances_state()
        assert mi.id in manager._meta_synced_instances

    assert http_get.call_count == 2
    clientset.models.update.assert_called_once()
    assert clientset.models.update.call_args.kwargs["model_update"].meta == {
        "max_model_len": 262144
    }

    # Permanent 404: marks synced on the first attempt and never polls again.
    manager2, clientset2 = _build_serve_manager(worker_id=1)
    clientset2.model_instances.list.return_value = SimpleNamespace(items=[mi])
    clientset2.models.get.return_value = _model_public(raw_model)
    not_found_resp = MagicMock(status_code=404)
    not_found_err = requests.HTTPError("404 Not Found", response=not_found_resp)
    not_found_resp.raise_for_status.side_effect = not_found_err

    with (
        patch(
            "gpustack.worker.serve_manager.time.monotonic", side_effect=lambda: clock[0]
        ),
        patch(
            "gpustack.worker.serve_manager.get_workload",
            return_value=SimpleNamespace(state=WorkloadStatusStateEnum.RUNNING),
        ),
        patch.object(manager2, "_is_provisioning", return_value=False),
        patch.object(manager2, "_ensure_container_log_persistence"),
        patch.object(manager2, "_get_health_check_path", return_value="/health"),
        patch(
            "gpustack.worker.model_meta.requests.get",
            return_value=not_found_resp,
        ) as http_get_404,
    ):
        manager2.sync_model_instances_state()
        assert mi.id in manager2._meta_synced_instances
        clock[0] += _META_REFRESH_RETRY_INTERVAL_SECONDS * 2
        manager2.sync_model_instances_state()

    http_get_404.assert_called_once()
    clientset2.models.update.assert_not_called()


def test_initial_running_transition_does_not_block_on_meta_timeout_and_retries():
    """A transient metadata timeout during STARTING -> RUNNING must not block
    reporting RUNNING, and the subsequent RUNNING tick retries after cooldown."""
    manager, clientset = _build_serve_manager(worker_id=1)
    raw_model = new_model(
        1,
        "qwen",
        huggingface_repo_id="org/qwen",
        backend=BackendEnum.VLLM.value,
        meta={},
    )
    mi = new_model_instance(
        1, "qwen-1", 1, worker_id=1, state=ModelInstanceStateEnum.STARTING
    )
    mi.worker_ip = "10.0.0.1"
    mi.port = 8000
    clientset.model_instances.list.return_value = SimpleNamespace(items=[mi])
    clientset.models.get.return_value = _model_public(raw_model)

    ok_response = MagicMock()
    ok_response.raise_for_status.return_value = None
    ok_response.json.return_value = {"data": [{"max_model_len": 131072}]}
    clock = [300.0]

    with (
        patch(
            "gpustack.worker.serve_manager.time.monotonic", side_effect=lambda: clock[0]
        ),
        patch(
            "gpustack.worker.serve_manager.get_workload",
            return_value=SimpleNamespace(state=WorkloadStatusStateEnum.RUNNING),
        ),
        patch.object(manager, "_is_provisioning", return_value=False),
        patch.object(manager, "_ensure_container_log_persistence"),
        patch.object(manager, "_get_health_check_path", return_value="/health"),
        patch.object(manager, "_report_model_instance", return_value=mi) as report,
        patch("gpustack.worker.serve_manager.is_ready", return_value=True),
        patch(
            "gpustack.worker.model_meta.requests.get",
            side_effect=[requests.Timeout("timed out"), ok_response],
        ),
    ):
        manager.sync_model_instances_state()
        report.assert_called_once()
        assert report.call_args.kwargs["state"] == ModelInstanceStateEnum.RUNNING
        assert mi.id not in manager._meta_synced_instances

        mi.state = ModelInstanceStateEnum.RUNNING
        clock[0] += _META_REFRESH_RETRY_INTERVAL_SECONDS + 1
        manager.sync_model_instances_state()
        assert mi.id in manager._meta_synced_instances

    clientset.models.update.assert_called_once()
    assert clientset.models.update.call_args.kwargs["model_update"].meta == {
        "max_model_len": 131072
    }


def test_unversioned_heterogeneous_pd_decode_override_preserves_prefill_context_key():
    """When a decode role overrides ``backend`` (MindIE under a vLLM parent
    with an inherited vLLM prefill role), heterogeneity is checked on the
    unprojected ``m_public`` so decode observations merge additively without
    deleting prefill's ``max_model_len``."""
    manager, clientset = _build_serve_manager(worker_id=1)
    unprojected_raw = new_model(
        1,
        "pd-mixed",
        huggingface_repo_id="org/qwen",
        backend=BackendEnum.VLLM.value,
        disaggregation=DisaggregationSpec(mode=PDModeEnum.CUSTOM),
        roles=[
            RoleSpec(name="prefill"),
            RoleSpec(name="decode", backend=BackendEnum.ASCEND_MINDIE.value),
        ],
        meta={"max_model_len": 32768},
    )
    unprojected_public = _model_public(unprojected_raw)
    mi = new_model_instance(
        1, "pd-mixed-decode-1", 1, worker_id=1, state=ModelInstanceStateEnum.RUNNING
    )
    mi.role = "decode"
    mi.worker_ip = "10.0.0.1"
    mi.port = 8000
    clientset.model_instances.list.return_value = SimpleNamespace(items=[mi])
    clientset.models.get.return_value = unprojected_public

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
            return_value={"max_total_tokens": 8192, "max_input_length": 4096},
        ),
    ):
        manager.sync_model_instances_state()

    clientset.models.update.assert_called_once()
    assert clientset.models.update.call_args.kwargs["model_update"].meta == {
        "max_model_len": 32768,
        "max_total_tokens": 8192,
        "max_input_length": 4096,
    }

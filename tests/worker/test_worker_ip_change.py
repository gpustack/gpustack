import asyncio
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gpustack.api.exceptions import (
    BadRequestException,
    NotFoundException,
    PreconditionFailedException,
)
from gpustack.websocket_proxy.message_client import MessageClient
from gpustack.worker import worker as worker_module

OLD_IP, NEW_IP = "192.0.2.4", "192.0.2.5"


def _instance(instance_id, ip=OLD_IP, ifname="eth0"):
    return SimpleNamespace(
        id=instance_id,
        name=f"instance-{instance_id}",
        worker_id=1,
        worker_ip=ip,
        worker_ifname=ifname,
    )


def _instances(*instances):
    return SimpleNamespace(items=list(instances))


def _server_worker(ip, ifname="eth0"):
    return _instances(SimpleNamespace(ip=ip, ifname=ifname))


class _BufferedStatusServer:
    """The worker record on the server, starting with the old address. Like
    the server's periodic write of buffered status reports, a reported status
    is stored by the time of the next read."""

    def __init__(self, worker):
        self._worker = worker
        self._stored = (OLD_IP, "eth0")
        self._reported = None

    def report_status(self):
        self._reported = (self._worker.worker_ip(), self._worker.worker_ifname())

    def list_workers(self, params=None, use_cache=True):
        if self._reported is not None:
            self._stored, self._reported = self._reported, None
        return _server_worker(*self._stored)


def _tunnel_worker(detected, static_ip=None):
    """A tunnel-mode worker whose IP detection returns ``detected``."""
    worker = worker_module.Worker.__new__(worker_module.Worker)
    worker._config = SimpleNamespace(worker_ip=static_ip, worker_ifname=None)
    worker._worker_ip = None if static_ip else OLD_IP
    worker._worker_ifname = "eth0"
    worker._worker_id = 1
    server = _BufferedStatusServer(worker)
    worker._worker_manager = MagicMock()
    worker._worker_manager.sync_worker_status.side_effect = server.report_status
    worker._clientset = MagicMock()
    worker._clientset.workers.list.side_effect = server.list_workers
    worker._clientset.model_instances.list.return_value = _instances(
        _instance(11), _instance(12)
    )
    worker._message_client = MessageClient(
        "http://127.0.0.1:1", uuid.uuid4(), cidrs=[f"{static_ip or OLD_IP}/32"]
    )
    worker._loop = asyncio.get_running_loop()
    worker._detect_worker_ip_and_ifname = lambda: detected
    return worker


def _deleted_ids(worker):
    delete = worker._clientset.model_instances.delete_if_placed
    return [call.args[0] for call in delete.call_args_list]


async def _check_from_thread(worker):
    # Periodic checks run in a thread that has no event loop of its own.
    await asyncio.to_thread(worker._check_worker_ip_change)


async def _report_ip_change(worker):
    """Run the check that detects the change and reports it to the server."""
    await _check_from_thread(worker)
    worker._worker_manager.sync_worker_status.assert_called_once()
    assert worker._message_client._client_info.cidrs == [f"{OLD_IP}/32"]
    worker._clientset.model_instances.list.assert_not_called()


address_changes = pytest.mark.parametrize(
    "static_ip, detected, current_address",
    [
        (None, (NEW_IP, "eth0"), (NEW_IP, "eth0")),
        # A statically configured IP keeps its route when only the ifname moves.
        (OLD_IP, (None, "eth1"), (OLD_IP, "eth1")),
    ],
)


@pytest.mark.asyncio
@address_changes
async def test_ip_change_moves_tunnel_route_and_deletes_legacy_instances(
    static_ip, detected, current_address
):
    worker = _tunnel_worker(detected, static_ip=static_ip)
    # Instance 13 was already placed with the current address and is kept.
    worker._clientset.model_instances.list.return_value = _instances(
        _instance(11), _instance(12), _instance(13, *current_address)
    )

    await _report_ip_change(worker)
    await _check_from_thread(worker)

    assert worker._message_client._client_info.cidrs == [f"{current_address[0]}/32"]
    worker._worker_manager.sync_worker_status.assert_called_once()
    assert _deleted_ids(worker) == [11, 12]
    # Each deletion applies only while the instance keeps the listed placement.
    worker._clientset.model_instances.delete_if_placed.assert_called_with(
        12, worker_id=1, worker_ip=OLD_IP, worker_ifname="eth0"
    )
    # The address guard compares against the server's complete current list,
    # not the watch cache.
    worker._clientset.model_instances.list.assert_called_once_with(
        params={"worker_id": "1", "page": -1}, use_cache=False
    )


@pytest.mark.asyncio
@address_changes
async def test_tunnel_and_cleanup_wait_until_the_server_stores_the_address(
    static_ip, detected, current_address
):
    worker = _tunnel_worker(detected, static_ip=static_ip)
    workers = worker._clientset.workers
    # The server accepted the status reports but has not stored them yet.
    workers.list.side_effect = None
    workers.list.return_value = _server_worker(OLD_IP, "eth0")

    await _report_ip_change(worker)
    await _check_from_thread(worker)

    # The status is reported again while the stored address is outdated.
    assert worker._worker_manager.sync_worker_status.call_count == 2
    assert worker._message_client._client_info.cidrs == [f"{OLD_IP}/32"]
    worker._clientset.model_instances.list.assert_not_called()

    workers.list.return_value = _server_worker(*current_address)
    await _check_from_thread(worker)

    assert worker._message_client._client_info.cidrs == [f"{current_address[0]}/32"]
    assert _deleted_ids(worker) == [11, 12]
    assert worker._worker_manager.sync_worker_status.call_count == 2
    workers.list.assert_called_with(params={"me": "true"}, use_cache=False)


@pytest.mark.asyncio
async def test_failed_tunnel_update_is_retried_on_next_check():
    worker = _tunnel_worker((NEW_IP, "eth0"))
    client = worker._message_client
    update_cidrs = client.update_cidrs
    client.update_cidrs = AsyncMock(side_effect=ConnectionError("tunnel busy"))

    await _report_ip_change(worker)
    with pytest.raises(ConnectionError):
        await _check_from_thread(worker)
    # Instance 13 was scheduled with the new IP before the retry.
    worker._clientset.model_instances.list.return_value = _instances(
        _instance(11), _instance(12), _instance(13, NEW_IP)
    )
    client.update_cidrs = update_cidrs
    await _check_from_thread(worker)

    assert client._client_info.cidrs == [f"{NEW_IP}/32"]
    assert _deleted_ids(worker) == [11, 12]
    worker._worker_manager.sync_worker_status.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "retry_result", [None, NotFoundException("model instance not found")]
)
async def test_partial_instance_cleanup_is_resumed_on_next_check(retry_result):
    worker = _tunnel_worker((NEW_IP, "eth0"))
    model_instances = worker._clientset.model_instances
    model_instances.delete_if_placed.side_effect = [
        None,
        ConnectionError("unreachable"),
        retry_result,
    ]

    await _report_ip_change(worker)
    with pytest.raises(ConnectionError):
        await _check_from_thread(worker)
    # Instance 13 replaces the deleted instance 11 and already uses the new IP.
    model_instances.list.return_value = _instances(_instance(12), _instance(13, NEW_IP))
    await _check_from_thread(worker)

    assert _deleted_ids(worker) == [11, 12, 12]
    assert worker._message_client._client_info.cidrs == [f"{NEW_IP}/32"]


@pytest.mark.asyncio
async def test_instance_placed_again_before_deletion_completes_the_cleanup():
    worker = _tunnel_worker((NEW_IP, "eth0"))
    model_instances = worker._clientset.model_instances
    # The server keeps instance 11, which the scheduler placed again after
    # the list was read.
    model_instances.delete_if_placed.side_effect = [
        PreconditionFailedException("Model instance placement has changed"),
        None,
    ]

    await _report_ip_change(worker)
    await _check_from_thread(worker)
    assert _deleted_ids(worker) == [11, 12]
    model_instances.reset_mock()
    await _check_from_thread(worker)

    model_instances.list.assert_not_called()
    model_instances.delete_if_placed.assert_not_called()


@pytest.mark.asyncio
async def test_rejected_deletion_does_not_stop_the_others_and_is_retried():
    worker = _tunnel_worker((NEW_IP, "eth0"))
    model_instances = worker._clientset.model_instances
    model_instances.delete_if_placed.side_effect = [
        BadRequestException("stale PD instance"),
        None,
        None,
    ]

    await _report_ip_change(worker)
    with pytest.raises(RuntimeError, match="instance-11: stale PD instance"):
        await _check_from_thread(worker)
    assert _deleted_ids(worker) == [11, 12]

    model_instances.list.return_value = _instances(_instance(11))
    await _check_from_thread(worker)

    assert _deleted_ids(worker) == [11, 12, 11]
    model_instances.reset_mock()
    await _check_from_thread(worker)
    model_instances.list.assert_not_called()


@pytest.mark.asyncio
async def test_checks_without_a_new_ip_change_nothing():
    worker = _tunnel_worker((NEW_IP, "eth0"))
    await _report_ip_change(worker)
    await _check_from_thread(worker)
    worker._worker_manager.reset_mock()
    worker._clientset.reset_mock()
    worker._message_client.update_cidrs = AsyncMock()

    await _check_from_thread(worker)

    worker._worker_manager.sync_worker_status.assert_not_called()
    worker._clientset.workers.list.assert_not_called()
    worker._clientset.model_instances.list.assert_not_called()
    worker._clientset.model_instances.delete_if_placed.assert_not_called()
    worker._message_client.update_cidrs.assert_not_called()


async def _restarted_worker(
    monkeypatch, instances, static_ip=None, static_ifname=None, stored_ip=NEW_IP
):
    """Start a worker process whose current address is ``(NEW_IP, "eth0")``
    from the outset, and return it with the address check it scheduled."""
    worker = _tunnel_worker((NEW_IP, "eth0"))
    worker._config = MagicMock(
        worker_ip=static_ip, worker_ifname=static_ifname, proxy_mode=None
    )
    # As in Worker.__init__, only the parts that are not configured are detected.
    detected = (None if static_ip else NEW_IP, None if static_ifname else "eth0")
    worker._detect_worker_ip_and_ifname = lambda: detected
    worker._worker_ip, worker._worker_ifname = detected
    worker._message_client = None
    worker._clientset.workers.list.side_effect = None
    worker._clientset.workers.list.return_value = _server_worker(stored_ip)
    worker._clientset.model_instances.list.return_value = _instances(*instances)
    worker._worker_manager.check_server_version = AsyncMock()
    worker._default_config = None
    worker._register = AsyncMock()
    worker._exporter_enabled = False
    worker._async_tasks = []
    for manager in (
        "_serve_manager",
        "_benchmark_manager",
        "_cache_service_manager",
        "_workload_cleaner",
        "_cache_provider_manager",
    ):
        setattr(worker, manager, MagicMock())
    for method in (
        "log_worker_config",
        "_start_trace_proxy_if_needed",
        "_stop_trace_proxy",
        "_create_async_task",
        "_serve_apis",
    ):
        setattr(worker, method, MagicMock())
    schedule = MagicMock()
    monkeypatch.setattr(worker_module, "run_periodically_in_thread", schedule)
    for name in (
        "InferenceBackendManager",
        "ModelFileManager",
        "add_signal_handlers_in_loop",
    ):
        monkeypatch.setattr(worker_module, name, MagicMock())
    monkeypatch.setattr(
        worker_module.registration, "determine_default_registry", MagicMock()
    )

    await worker.start_async()

    checks = [
        call.args[0]
        for call in schedule.call_args_list
        if call.args[0] == worker._check_worker_ip_change
    ]
    assert len(checks) == 1
    return worker, checks[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "static_ip, static_ifname",
    [(None, None), (None, "eth0"), (NEW_IP, None), (NEW_IP, "eth0")],
)
async def test_restart_with_a_new_address_deletes_outdated_instances(
    monkeypatch, static_ip, static_ifname
):
    worker, check = await _restarted_worker(
        monkeypatch,
        [
            _instance(11),
            _instance(12, NEW_IP, "eth1"),
            _instance(13, NEW_IP, "eth0"),
        ],
        static_ip=static_ip,
        static_ifname=static_ifname,
    )

    await asyncio.to_thread(check)

    assert _deleted_ids(worker) == [11, 12]
    worker._clientset.model_instances.delete_if_placed.assert_any_call(
        11, worker_id=1, worker_ip=OLD_IP, worker_ifname="eth0"
    )
    worker._clientset.reset_mock()
    await asyncio.to_thread(check)
    worker._clientset.workers.list.assert_not_called()
    worker._clientset.model_instances.list.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("ifname", ["eth0", "", None])
async def test_restart_with_the_same_address_keeps_instances(monkeypatch, ifname):
    # Model containers outlive the worker container. An instance that has no
    # recorded interface gives no evidence that its address is outdated.
    worker, check = await _restarted_worker(
        monkeypatch, [_instance(11, NEW_IP, ifname)]
    )

    await asyncio.to_thread(check)

    worker._clientset.model_instances.list.assert_called_once()
    worker._clientset.model_instances.delete_if_placed.assert_not_called()
    worker._worker_manager.sync_worker_status.assert_not_called()


@pytest.mark.asyncio
async def test_restart_cleanup_waits_until_the_server_stores_the_address(monkeypatch):
    # Replacements are placed with the address in the server's database.
    worker, check = await _restarted_worker(
        monkeypatch, [_instance(11)], stored_ip=OLD_IP
    )

    await asyncio.to_thread(check)
    worker._worker_manager.sync_worker_status.assert_called_once()
    worker._clientset.model_instances.list.assert_not_called()

    worker._clientset.workers.list.return_value = _server_worker(NEW_IP)
    await asyncio.to_thread(check)
    assert _deleted_ids(worker) == [11]


@pytest.mark.asyncio
async def test_failed_restart_cleanup_is_retried(monkeypatch):
    worker, check = await _restarted_worker(monkeypatch, [_instance(11)])
    worker._clientset.model_instances.delete_if_placed.side_effect = [
        ConnectionError("server is starting"),
        None,
    ]

    with pytest.raises(ConnectionError):
        await asyncio.to_thread(check)
    await asyncio.to_thread(check)

    assert _deleted_ids(worker) == [11, 11]

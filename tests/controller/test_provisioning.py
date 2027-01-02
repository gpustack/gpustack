import pytest
import yaml
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from gpustack.cloud_providers.digital_ocean import DigitalOceanClient
from gpustack.cloud_providers.shuihua import ShuihuaProviderClient
from gpustack.config.config import Config
from gpustack.schemas.config import PredefinedConfigNoDefaults
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.schemas.clusters import (
    Cluster,
    WorkerPool,
    CloudCredential,
    ClusterProvider,
    ClusterStateEnum,
    CloudOptions,
)
from gpustack.server.controllers import WorkerProvisioningController
from gpustack.cloud_providers.abstract import CloudInstance, InstanceState, Volume


@pytest.mark.asyncio
async def test_provisioning_flow(monkeypatch, caplog):
    session = AsyncMock()
    session.info = {}
    client = AsyncMock()
    cluster = Cluster(
        id=1, provider=ClusterProvider.DigitalOcean, region="nyc3", credential_id=1
    )
    cluster.state = ClusterStateEnum.PROVISIONED
    pool = WorkerPool(
        id=1,
        cluster=cluster,
        cloud_options=CloudOptions(
            volumes=[
                Volume(size_gb=10, format="ext4"),
                Volume(size_gb=20, format="ext4"),
            ]
        ),
    )
    worker = Worker(
        id=1,
        name="test-worker",
        cluster=cluster,
        worker_pool=pool,
        state=WorkerStateEnum.PENDING,
        provider_config={},
        cluster_id=1,
    )
    credential = CloudCredential(id=1, token="dummy")
    cfg = MagicMock()
    cfg.server_external_url = "http://dummy-server"
    cfg.effective_trace_otlp_endpoint = None
    cfg.image_name_override = "dummy-image"
    monkeypatch.setattr("gpustack.config.config.get_global_config", lambda: cfg)
    mock_sshkey = MagicMock()
    mock_sshkey.id = "ssh-key-id"
    monkeypatch.setattr(
        "gpustack.schemas.clusters.Credential.create",
        AsyncMock(return_value=mock_sshkey),
    )
    monkeypatch.setattr(
        "gpustack.cloud_providers.common.get_client_from_provider",
        lambda provider, credential: client,
    )
    monkeypatch.setattr(
        "gpustack.schemas.clusters.Credential.one_by_id",
        AsyncMock(return_value=MagicMock(id=1, external_id="ssh-key-id")),
    )
    monkeypatch.setattr(
        "gpustack.schemas.workers.Worker.one_by_id", AsyncMock(return_value=worker)
    )
    monkeypatch.setattr(
        "gpustack.schemas.clusters.CloudCredential.one_by_id",
        AsyncMock(return_value=credential),
    )
    monkeypatch.setattr("gpustack.server.services.WorkerService.update", AsyncMock())

    mock_instance = MagicMock()
    mock_instance.id = "instance-id"

    client.get_instance = AsyncMock(return_value=mock_instance)
    client.create_ssh_key = AsyncMock(return_value="ssh-key-id")
    user_data = "#cloud-config\nregistration_token: test-registration-token\n"
    mock_user_data = MagicMock()
    mock_user_data.format.return_value = user_data
    client.construct_user_data = AsyncMock(return_value=mock_user_data)
    client.create_instance = AsyncMock(return_value="instance-id")
    client.wait_for_started = AsyncMock(return_value={"id": "instance-id"})
    client.wait_for_public_ip = AsyncMock(
        return_value={"id": "instance-id", "ip_address": "1.2.3.4"}
    )
    client.determine_linux_distribution = AsyncMock(return_value=("ubuntu", True))
    client.create_volumes_and_attach = AsyncMock(return_value=["vol-1", "vol-2"])

    # First call, should enter the SSH key creation process
    await WorkerProvisioningController._provisioning_instance(
        session, client, worker, cfg
    )
    assert worker.state == WorkerStateEnum.PROVISIONING
    assert worker.state_message == "Creating SSH key"
    # Second call, should create SSH key and assign to worker.ssh_key_id
    # Here, simulate SSH key not yet created, worker.ssh_key_id should be assigned
    await WorkerProvisioningController._provisioning_instance(
        session, client, worker, cfg
    )
    assert worker.ssh_key_id == "ssh-key-id"
    assert worker.state_message == "Creating cloud instance"
    # Third call, should enter the cloud instance creation process
    with caplog.at_level("DEBUG", logger="gpustack.server.controllers"):
        await WorkerProvisioningController._provisioning_instance(
            session, client, worker, cfg
        )
    assert worker.external_id == "instance-id"
    assert worker.state_message == "Waiting for cloud instance started"
    assert "Cloud instance configuration: CloudInstanceCreate(name='test-worker'" in (
        caplog.text
    )
    assert "test-registration-token" not in caplog.text
    assert client.create_instance.await_args.args[0].user_data == user_data
    # Fourth call, should wait for cloud instance to start
    client.wait_for_started.return_value = {"id": "instance-id"}
    await WorkerProvisioningController._provisioning_instance(
        session, client, worker, cfg
    )
    assert worker.state_message == "Waiting for instance's public ip"
    # Fifth call, the instance should have public ip
    mock_instance = MagicMock()
    mock_instance.id = "instance-id"
    mock_instance.ip_address = "1.2.3.4"
    mock_instance.status = InstanceState.RUNNING
    # A provider that serves SSH on the instance itself reports no mapping.
    mock_instance.ssh_endpoint = None
    client.get_instance.return_value = mock_instance
    client.wait_for_public_ip.return_value = mock_instance
    await WorkerProvisioningController._provisioning_instance(
        session, client, worker, cfg
    )
    assert worker.state_message == "Waiting for volumes to attach"
    assert "ssh_endpoint" not in (worker.provider_config or {})

    # Sixth call, should create and attach volumes
    client.create_volumes_and_attach.return_value = ["vol-1", "vol-2"]
    await WorkerProvisioningController._provisioning_instance(
        session, client, worker, cfg
    )
    assert worker.provider_config is not None
    assert worker.provider_config.get("volume_ids") == ["vol-1", "vol-2"]

    # final call, worker provisioning state should have provisioned
    await WorkerProvisioningController._provisioning_instance(
        session, client, worker, cfg
    )
    assert worker.state == WorkerStateEnum.INITIALIZING


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["digitalocean", "shuihua"])
@pytest.mark.parametrize(
    "options, docker_runtime, expected",
    [
        ({}, True, None),
        (
            {"builtin_tempo_otlp_listen_address": "0.0.0.0"},
            True,
            None,
        ),
        (
            {"builtin_tempo_otlp_listen_address": "10.0.0.5"},
            True,
            None,
        ),
        (
            {"trace_advertise_endpoint": "collector.example:14317"},
            True,
            None,
        ),
        (
            {"trace_otlp_endpoint": "collector.example:4317"},
            True,
            "collector.example:4317",
        ),
        ({}, False, None),
        (
            {
                "disable_tracing": True,
                "trace_advertise_endpoint": "collector.example:14317",
            },
            True,
            None,
        ),
    ],
)
async def test_cloud_worker_receives_trace_endpoint(
    monkeypatch, tmp_path, provider, options, docker_runtime, expected
):
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    if docker_runtime:
        monkeypatch.setenv("GPUSTACK_RUN_DIR", str(tmp_path / "run"))
    else:
        monkeypatch.delenv("GPUSTACK_RUN_DIR", raising=False)
    cfg = Config(data_dir=str(tmp_path), advertise_address="192.0.2.10", **options)
    if provider == "digitalocean":
        client = DigitalOceanClient("test-token")
        client.client = SimpleNamespace(
            images=SimpleNamespace(
                get=AsyncMock(
                    return_value={
                        "image": {"distribution": "ubuntu", "slug": "gpu-test"}
                    }
                )
            )
        )
    else:
        client = ShuihuaProviderClient("test-token", base_url="https://cloud.example")
    construct_user_data = AsyncMock(wraps=client.construct_user_data)
    monkeypatch.setattr(client, "construct_user_data", construct_user_data)
    create_instance = AsyncMock(return_value="test-instance")
    monkeypatch.setattr(client, "create_instance", create_instance)
    ssh_key_id = "key" if provider == "digitalocean" else None
    monkeypatch.setattr(
        "gpustack.schemas.clusters.Credential.one_by_id",
        AsyncMock(
            return_value=SimpleNamespace(external_id=ssh_key_id, public_key="ssh-key")
        ),
    )
    worker = Worker(
        id=1,
        name="test-worker",
        cluster_id=1,
        ssh_key_id=1,
        cluster=Cluster(
            id=1,
            server_url="http://[2001:db8::1]:30080",
            registration_token="registration-token",
            worker_config=PredefinedConfigNoDefaults(
                huggingface_token="worker-token",
                insecure_tls=True,
            ),
        ),
        worker_pool=WorkerPool(id=1, os_image="test-image", instance_type="test-type"),
    )

    await WorkerProvisioningController._create_instances(
        AsyncMock(), client, worker, cfg
    )

    assert construct_user_data.await_args.kwargs["trace_otlp_endpoint"] == expected
    create_request = create_instance.await_args.args[0]
    assert create_request.ssh_key_id == ssh_key_id
    document = yaml.safe_load(create_request.user_data)
    if provider == "shuihua":
        assert document["ssh_authorized_keys"] == ["ssh-key"]
    else:
        assert "ssh_authorized_keys" not in document
    (entry,) = [
        file
        for file in document["write_files"]
        if file["path"] == "/var/lib/gpustack/config.yaml"
    ]
    config = yaml.safe_load(entry["content"])
    assert config["server_url"] == worker.cluster.server_url
    assert config["token"] == "registration-token"
    assert config["huggingface_token"] == "worker-token"
    assert config["insecure_tls"] is True
    if expected is None:
        assert "trace_otlp_endpoint" not in config
    else:
        assert config["trace_otlp_endpoint"] == expected


@pytest.mark.asyncio
async def test_provisioning_records_mapped_ssh_endpoint():
    """A provider that maps SSH elsewhere gets that recorded for the UI.

    Shuihua publishes every instance behind one shared IP on an
    instance-specific port, so advertise_address:22 answers nothing and the
    mapping is the only way to reach the host.
    """
    session = AsyncMock()
    client = AsyncMock()
    worker = Worker(
        id=1,
        name="w",
        hostname="h",
        ip="",
        advertise_address="",
        external_id="33",
        state=WorkerStateEnum.PROVISIONING,
        provider_config={"volume_ids": []},
    )
    worker.worker_pool = WorkerPool(id=1, cloud_options=CloudOptions())
    instance = CloudInstance(
        name="w",
        image="",
        type="",
        region="",
        ip_address="172.16.46.22",
        status=InstanceState.RUNNING,
        ssh_endpoint=("125.67.215.17", 33004),
        ssh_user="ubuntu",
    )
    client.wait_for_public_ip = AsyncMock(return_value=instance)

    changed = await WorkerProvisioningController._provisioning_started(
        session, client, worker, instance
    )

    assert changed
    # The private per-instance address stays the identity, the mapping is only
    # a connection hint.
    assert worker.advertise_address == "172.16.46.22"
    assert worker.provider_config["ssh_endpoint"] == {
        "host": "125.67.215.17",
        "port": 33004,
        "user": "ubuntu",
    }
    # Pre-existing keys survive the write.
    assert worker.provider_config["volume_ids"] == []

    # An unreported user is left out rather than stored as "".
    worker.provider_config = {"volume_ids": []}
    worker.advertise_address = ""
    instance.ssh_user = None
    await WorkerProvisioningController._provisioning_started(
        session, client, worker, instance
    )
    assert worker.provider_config["ssh_endpoint"] == {
        "host": "125.67.215.17",
        "port": 33004,
    }


@pytest.mark.asyncio
async def test_provisioning_backfills_late_ssh_endpoint():
    """A mapping published after the address appears still gets recorded.

    wait_for_public_ip returns as soon as an address exists, which can be
    before the provider has published the port mapping. That branch only runs
    while advertise_address is empty, so the endpoint has to be picked up on a
    later pass or it would stay missing for good.
    """
    session = AsyncMock()
    client = AsyncMock()
    worker = Worker(
        id=1,
        name="w",
        hostname="h",
        ip="",
        advertise_address="",
        external_id="33",
        state=WorkerStateEnum.PROVISIONING,
        provider_config={},
    )
    worker.worker_pool = WorkerPool(id=1, cloud_options=CloudOptions())
    worker.cluster = Cluster(id=1, name="c", state=ClusterStateEnum.PROVISIONED)

    def instance(ssh_endpoint):
        return CloudInstance(
            name="w",
            image="",
            type="",
            region="",
            ip_address="172.16.46.22",
            status=InstanceState.RUNNING,
            ssh_endpoint=ssh_endpoint,
            ssh_user="ubuntu",
        )

    # First pass: an address but no mapping yet.
    client.wait_for_public_ip = AsyncMock(return_value=instance(None))
    await WorkerProvisioningController._provisioning_started(
        session, client, worker, instance(None)
    )
    assert worker.advertise_address == "172.16.46.22"
    assert "ssh_endpoint" not in worker.provider_config

    # Later pass: the mapping is published, and advertise_address is set by now.
    worker.state = WorkerStateEnum.PROVISIONING
    changed = await WorkerProvisioningController._provisioning_started(
        session, client, worker, instance(("125.67.215.17", 33004))
    )
    assert changed
    assert worker.provider_config["ssh_endpoint"] == {
        "host": "125.67.215.17",
        "port": 33004,
        "user": "ubuntu",
    }

    # A later poll without the mapping must not erase what was recorded.
    worker.state = WorkerStateEnum.PROVISIONING
    await WorkerProvisioningController._provisioning_started(
        session, client, worker, instance(None)
    )
    assert worker.provider_config["ssh_endpoint"]["port"] == 33004


@pytest.mark.asyncio
async def test_deleting_flow(monkeypatch):
    session = AsyncMock()
    client = AsyncMock()
    cluster = Cluster(id=1, provider="DigitalOcean", region="nyc3", credential_id=1)
    pool = WorkerPool(id=1, cluster=cluster)
    worker = Worker(
        id=1,
        name="test-worker",
        cluster=cluster,
        worker_pool=pool,
        state=WorkerStateEnum.DELETING,
        external_id="instance-id",
        deleted_at="2025-08-29",
    )
    credential = CloudCredential(id=1, token="dummy")

    monkeypatch.setattr(
        "gpustack.cloud_providers.common.get_client_from_provider",
        lambda provider, credential: client,
    )
    monkeypatch.setattr(
        "gpustack.schemas.workers.Worker.one_by_id", AsyncMock(return_value=worker)
    )
    monkeypatch.setattr(
        "gpustack.schemas.clusters.CloudCredential.one_by_id",
        AsyncMock(return_value=credential),
    )
    monkeypatch.setattr("gpustack.server.services.WorkerService.delete", AsyncMock())

    client.delete_instance = AsyncMock()

    await WorkerProvisioningController._deleting_instance(session, client, worker)
    client.delete_instance.assert_awaited_with("instance-id")


@pytest.mark.asyncio
async def test_deleting_instance_error_preserves_tracking_and_retries_in_queue(
    monkeypatch,
):
    """A failed upstream VM deletion keeps the soft-deleted worker in DELETING
    with its external_id and SSH key intact, and re-queues with backoff."""
    import asyncio
    from gpustack.server import controllers
    from gpustack.server.bus import Event, EventType

    session = AsyncMock()
    session.expunge_all = MagicMock()
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=session)
    cm.__aexit__ = AsyncMock(return_value=False)
    monkeypatch.setattr(controllers, "async_session", lambda: cm)

    cluster = Cluster(
        id=1,
        name="cloud",
        owner_principal_id=101,
        provider=ClusterProvider.Shuihua,
        region="cn",
        credential_id=1,
    )
    pool = WorkerPool(id=1, cluster=cluster)
    worker = Worker(
        id=7,
        name="deleting-worker",
        cluster=cluster,
        worker_pool=pool,
        cluster_id=1,
        owner_principal_id=101,
        state=WorkerStateEnum.DELETING,
        external_id="vm-42",
        ssh_key_id=9,
        deleted_at="2026-01-02T00:00:00",
    )
    credential = CloudCredential(
        id=1,
        name="cred",
        owner_principal_id=101,
        provider=ClusterProvider.Shuihua,
        secret="secret",
    )
    ssh_key = MagicMock(id=9, external_id="key-9", delete=AsyncMock())
    client = SimpleNamespace(
        delete_instance=AsyncMock(
            side_effect=TimeoutError("cannot terminate while creating")
        ),
        delete_ssh_key=AsyncMock(),
        aclose=AsyncMock(),
    )
    delete_worker = AsyncMock()
    update_worker = AsyncMock()

    monkeypatch.setattr(Worker, "one_by_id", AsyncMock(return_value=worker))
    monkeypatch.setattr(
        CloudCredential, "one_by_id", AsyncMock(return_value=credential)
    )
    monkeypatch.setattr(
        "gpustack.schemas.clusters.Credential.one_by_id",
        AsyncMock(return_value=ssh_key),
    )
    monkeypatch.setattr(
        controllers, "get_client_from_provider", lambda provider, credential: client
    )
    monkeypatch.setattr(
        controllers,
        "WorkerService",
        lambda _session: SimpleNamespace(delete=delete_worker, update=update_worker),
    )

    controller = WorkerProvisioningController(MagicMock())
    controller._queue.add_rate_limited = MagicMock()
    event = Event(type=EventType.UPDATED, data=worker)
    controller.enqueue(event)
    work_event = await asyncio.wait_for(controller._queue.get(), timeout=2)
    await controller._process(work_event)

    delete_worker.assert_not_awaited()
    ssh_key.delete.assert_not_awaited()
    assert worker.external_id == "vm-42"
    assert worker.state == WorkerStateEnum.DELETING
    controller._queue.add_rate_limited.assert_called_once_with(work_event)
    client.aclose.assert_awaited_once()


@pytest.mark.asyncio
async def test_provisioning_releases_db_session_across_cloud_wait_and_does_not_block_enqueue(
    monkeypatch,
):
    """Long cloud polling neither holds an active DB session across provider I/O
    nor blocks WorkerProvisioningController.enqueue on the caller loop."""
    import asyncio
    from gpustack.server import controllers
    from gpustack.server.bus import Event, EventType

    active_sessions = 0
    sessions_during_wait = []

    class _TrackingCM:
        async def __aenter__(self):
            nonlocal active_sessions
            active_sessions += 1
            s = AsyncMock()
            s.expunge_all = MagicMock()
            return s

        async def __aexit__(self, exc_type, exc, tb):
            nonlocal active_sessions
            active_sessions -= 1
            return False

    monkeypatch.setattr(controllers, "async_session", lambda: _TrackingCM())

    cluster = Cluster(
        id=1,
        name="cloud",
        owner_principal_id=101,
        provider=ClusterProvider.DigitalOcean,
        region="nyc3",
        credential_id=1,
        server_url="https://server.example",
    )
    pool = WorkerPool(id=1, cluster=cluster, cloud_options=CloudOptions())
    worker = Worker(
        id=11,
        name="prov-worker",
        cluster=cluster,
        worker_pool=pool,
        cluster_id=1,
        owner_principal_id=101,
        state=WorkerStateEnum.PROVISIONING,
        ssh_key_id=3,
        external_id="droplet-11",
    )
    credential = CloudCredential(
        id=1,
        name="cred",
        owner_principal_id=101,
        provider=ClusterProvider.DigitalOcean,
        secret="secret",
    )

    entered_wait = asyncio.Event()
    release_wait = asyncio.Event()

    async def slow_wait_for_started(external_id):
        sessions_during_wait.append(active_sessions)
        entered_wait.set()
        await release_wait.wait()
        return CloudInstance(
            name="prov-worker",
            image="",
            type="",
            region="nyc3",
            external_id=external_id,
            status=InstanceState.RUNNING,
        )

    client = SimpleNamespace(
        get_instance=AsyncMock(
            return_value=CloudInstance(
                name="prov-worker",
                image="",
                type="",
                region="nyc3",
                external_id="droplet-11",
                status=InstanceState.CREATED,
            )
        ),
        wait_for_started=slow_wait_for_started,
        aclose=AsyncMock(),
    )

    monkeypatch.setattr(Worker, "one_by_id", AsyncMock(return_value=worker))
    monkeypatch.setattr(
        CloudCredential, "one_by_id", AsyncMock(return_value=credential)
    )
    monkeypatch.setattr(
        controllers, "get_client_from_provider", lambda provider, credential: client
    )
    update_worker = AsyncMock()
    monkeypatch.setattr(
        controllers,
        "WorkerService",
        lambda _session: SimpleNamespace(update=update_worker, delete=AsyncMock()),
    )

    controller = WorkerProvisioningController(MagicMock())
    controller.start()
    try:
        # enqueue returns immediately without waiting for slow_wait_for_started.
        controller.enqueue(Event(type=EventType.UPDATED, data=worker))
        await asyncio.wait_for(entered_wait.wait(), timeout=2)
        assert sessions_during_wait == [0]
        release_wait.set()
        await asyncio.sleep(0.05)
    finally:
        await controller.stop()

    update_worker.assert_awaited_once()
    client.aclose.assert_awaited_once()


@pytest.mark.asyncio
async def test_persist_polled_provisioning_applies_only_changed_fields_to_fresh_row(
    monkeypatch,
):
    """Persisting polled provisioning state reloads the worker in the write
    session so concurrent updates (such as labels) survive and attached cluster
    transitions do not conflict with detached relationships."""
    from gpustack.server import controllers

    session = AsyncMock()
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=session)
    cm.__aexit__ = AsyncMock(return_value=False)
    monkeypatch.setattr(controllers, "async_session", lambda: cm)

    attached_cluster = MagicMock()
    attached_cluster.state = ClusterStateEnum.PROVISIONING
    attached_cluster.update = AsyncMock()
    fresh_worker = Worker(
        id=15,
        name="fresh-worker",
        cluster_id=1,
        state=WorkerStateEnum.PROVISIONING,
        labels={"env": "concurrent-edit"},
        advertise_address="10.0.0.8",
    )
    fresh_worker.cluster = attached_cluster

    monkeypatch.setattr(Worker, "one_by_id", AsyncMock(return_value=fresh_worker))
    monkeypatch.setattr(controllers, "populate_cluster_summary_counts", AsyncMock())
    update_worker = AsyncMock()
    monkeypatch.setattr(
        controllers,
        "WorkerService",
        lambda _session: SimpleNamespace(update=update_worker),
    )

    await WorkerProvisioningController._persist_polled_provisioning(
        15,
        {
            "state": WorkerStateEnum.INITIALIZING,
            "state_message": "Initializing",
            "provider_config": {"volume_ids": []},
        },
        cluster_provisioned=True,
    )

    assert fresh_worker.labels == {"env": "concurrent-edit"}
    assert fresh_worker.state == WorkerStateEnum.INITIALIZING
    assert attached_cluster.state == ClusterStateEnum.PROVISIONED
    attached_cluster.update.assert_awaited_once_with(session=session, auto_commit=False)
    update_worker.assert_awaited_once_with(
        worker=fresh_worker, source=None, auto_commit=False
    )
    session.commit.assert_awaited_once()

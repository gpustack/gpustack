"""A Fluence worker registers without an ``external_id`` and must keep the one
provisioning recorded. Other providers keep taking the reported value."""

import pytest

from gpustack.routes.workers import update_worker_data
from gpustack.schemas.clusters import Cluster, ClusterProvider
from gpustack.schemas.workers import (
    SystemReserved,
    Worker,
    WorkerCreate,
    WorkerStateEnum,
    WorkerStatus,
)

INSTANCE_ID = "6f1f7c52-1c1a-4a54-8ef0-0c2a8d3e5b11"


def existing_worker(external_id=INSTANCE_ID):
    return Worker(
        id=1,
        name="pool-1-abc",
        labels={},
        state=WorkerStateEnum.PROVISIONING,
        cluster_id=1,
        hostname="pool-1-abc",
        ip="203.0.113.10",
        ifname="eth0",
        port=10150,
        worker_uuid="worker-uuid-1",
        external_id=external_id,
        status=WorkerStatus.get_default_status(),
    )


def reported_worker(external_id=None):
    return WorkerCreate(
        name="pool-1-abc",
        labels={},
        hostname="pool-1-abc",
        ip="203.0.113.10",
        ifname="eth0",
        port=10150,
        worker_uuid="worker-uuid-1",
        cluster_id=1,
        external_id=external_id,
        status=WorkerStatus.get_default_status(),
        system_reserved=SystemReserved(ram=0, vram=0),
    )


def test_fluence_worker_keeps_the_recorded_external_id():
    cluster = Cluster(name="c", provider=ClusterProvider.Fluence)

    updated = update_worker_data(
        reported_worker(None), existing=existing_worker(), cluster=cluster
    )

    assert updated.external_id == INSTANCE_ID


def test_fluence_worker_without_a_recorded_id_stays_without_one():
    cluster = Cluster(name="c", provider=ClusterProvider.Fluence)

    updated = update_worker_data(
        reported_worker(None), existing=existing_worker(None), cluster=cluster
    )

    assert updated.external_id is None


def test_fluence_worker_reporting_an_id_is_taken_at_its_word():
    cluster = Cluster(name="c", provider=ClusterProvider.Fluence)

    updated = update_worker_data(
        reported_worker("reported-id"), existing=existing_worker(), cluster=cluster
    )

    assert updated.external_id == "reported-id"


@pytest.mark.parametrize("provider", [ClusterProvider.DigitalOcean])
def test_other_providers_keep_the_reported_value(provider):
    cluster = Cluster(name="c", provider=provider)

    updated = update_worker_data(
        reported_worker(None), existing=existing_worker(), cluster=cluster
    )

    assert updated.external_id is None

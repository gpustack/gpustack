import pytest

from gpustack.cmd import prerun
from gpustack.cmd.prerun import check_ports_availability, prepare_s6_overlay
from gpustack.config.config import Config


def test_prepare_s6_overlay_enables_dependency_only_services(tmp_path):
    s6_base_path = tmp_path / "s6-rc.d"
    user_contents = s6_base_path / "user" / "contents.d"
    user_contents.mkdir(parents=True)

    stale_migration = user_contents / "gpustack-migration"
    stale_migration.write_text("")

    # prepare_s6_overlay should cleanup the base dir and generate base on the input services
    prepare_s6_overlay(["postgres"], ["gpustack-migration"], s6_base_path)

    assert (user_contents / "postgres").exists()
    assert (user_contents / "gpustack-migration").exists()


def test_prepare_s6_overlay_cleans_dependency_only_services(tmp_path):
    s6_base_path = tmp_path / "s6-rc.d"
    user_contents = s6_base_path / "user" / "contents.d"
    user_contents.mkdir(parents=True)
    (user_contents / "gpustack-migration").write_text("")

    prepare_s6_overlay(["postgres"], [], s6_base_path)

    assert (user_contents / "postgres").exists()
    assert not (user_contents / "gpustack-migration").exists()


def _one_gpustack_port(monkeypatch):
    monkeypatch.setattr(prerun, "ports_for_services", lambda cfg: {50000: "gpustack"})


def test_check_ports_availability_accepts_a_timewait_only_port(monkeypatch):
    """A recreated container leaves TIME_WAIT sockets on the fixed service
    ports; the check must not fail a port the services can rebind."""
    _one_gpustack_port(monkeypatch)
    monkeypatch.setattr(prerun, "is_port_available", lambda port, host=None: False)
    monkeypatch.setattr(prerun, "is_port_reusable", lambda port: True)

    check_ports_availability(None)


def test_check_ports_availability_fails_a_port_held_by_a_live_listener(monkeypatch):
    _one_gpustack_port(monkeypatch)
    monkeypatch.setattr(prerun, "is_port_available", lambda port, host=None: False)
    monkeypatch.setattr(prerun, "is_port_reusable", lambda port: False)

    with pytest.raises(Exception, match="not available"):
        check_ports_availability(None)


@pytest.mark.parametrize(
    ("gateway_mode", "disable_usage_ingest", "expected"),
    [
        ("embedded", False, True),
        ("embedded", True, False),
        ("disabled", False, False),
    ],
)
def test_usage_ingest_service_starts_only_beside_the_embedded_gateway(
    tmp_path, gateway_mode, disable_usage_ingest, expected
):
    """The ingest service exists to receive the embedded gateway's reports on
    its own core; nothing else has reports to send it."""
    cfg = Config(
        data_dir=str(tmp_path / "data"),
        gateway_mode=gateway_mode,
        disable_usage_ingest=disable_usage_ingest,
        disable_builtin_observability=True,
        usage_ingest_port=30081,
    )

    services = prerun.determine_enabled_services(cfg)

    assert ("usage-ingest" in services) is expected
    ports = prerun.ports_for_services(cfg)
    assert (30081 in ports) is expected
    if expected:
        assert ports[30081] == "usage-ingest"


def test_usage_ingest_port_conflicts_fail_prerun_like_any_other_service(tmp_path):
    """The ingest port is checked with the other services' ports, so a
    collision is a startup error rather than a restart loop in s6."""
    cfg = Config(
        data_dir=str(tmp_path / "data"),
        gateway_mode="embedded",
        disable_builtin_observability=True,
        usage_ingest_port=15000,
    )

    with pytest.raises(Exception, match="Port conflict"):
        prerun.ports_for_services(cfg)


def test_usage_ingest_port_conflicting_with_api_port_is_rejected(tmp_path):
    """The API port is assigned without a conflict check; the ingest port is
    registered after it so that path still catches an overlap."""
    cfg = Config(
        data_dir=str(tmp_path / "data"),
        gateway_mode="embedded",
        disable_builtin_observability=True,
        api_port=30081,
        usage_ingest_port=30081,
    )

    with pytest.raises(Exception, match="30081 is already used by gpustack"):
        prerun.ports_for_services(cfg)


@pytest.mark.parametrize(
    ("services", "expected"),
    [
        (["usage-ingest", "postgres"], True),
        (["usage-ingest"], False),
        (["postgres"], False),
    ],
)
def test_usage_ingest_stops_before_bundled_postgres_only_when_both_run(
    tmp_path, services, expected
):
    """s6 stops a service before its dependencies, so depending on PostgreSQL
    keeps the database up for the last flush. With an external database the
    dependency must be absent, or s6 would start the bundled one."""
    s6_base = tmp_path / "s6-rc.d"
    marker = s6_base / "usage-ingest" / "dependencies.d" / "postgres"
    marker.parent.mkdir(parents=True)
    marker.touch()

    prerun.prepare_s6_overlay(services, [], s6_base)

    assert marker.exists() is expected

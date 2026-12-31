"""Unit tests for server-side runner catalog injection."""

import json
import re
import urllib.error
import urllib.request

import pytest

from e2e.utils.catalog_plan import RUNNER_KIND, catalog_sha256
from e2e.utils.runner_catalog import (
    CatalogInjectionError,
    inject_runner_catalog,
    restore_runner_source,
    snapshot_runner_source,
)


class _StatefulServer:
    """A client stub that models the server's stored source configuration.

    A URL source is fetched at PUT time and stored as content, exactly as
    the real upsert endpoint behaves; ``None`` custom drops the custom
    source back to the platform layers.
    """

    def __init__(self, state=None):
        self.state = state or {
            "remote_enabled": False,
            "custom": None,
            "official": {"auto_update_hours": 12},
        }
        self.puts = []

    def get_ota_source(self, kind):
        return {
            "remote_enabled": self.state["remote_enabled"],
            "custom": (
                None if self.state["custom"] is None else dict(self.state["custom"])
            ),
            "official": dict(self.state["official"]),
        }

    def put_ota_source(self, kind, body, timeout=None):
        self.puts.append(body)
        custom = body.get("custom")
        if custom is None:
            self.state["custom"] = None
        else:
            stored = dict(custom)
            if stored.get("source_type") == "url":
                # The server fetches the URL at PUT time; do the same.
                with urllib.request.urlopen(stored["url"]) as response:
                    stored["content"] = response.read().decode("utf-8")
                stored["url"] = None
            self.state["custom"] = stored
        self.state["remote_enabled"] = body.get("remote_enabled", True)
        self.state["official"] = dict(body.get("official") or {})


def _entries():
    return [
        {
            "service": "vllm",
            "service_version": "0.32.0",
            "backend": "cuda",
            "backend_version": "12.9",
            "backend_variant": "",
            "platform": "linux/amd64",
            "docker_image": "runner:a",
            "deprecated": False,
            "dependencies": {"vllm": "0.32.0"},
        }
    ]


def test_injection_leaves_the_candidate_as_the_effective_source():
    entries = _entries()
    server = _StatefulServer()

    evidence, stop_serving = inject_runner_catalog(
        server, json.dumps(entries), catalog_sha256(entries), timeout=5
    )

    sent = server.puts[0]
    assert sent["custom"]["source_type"] == "url"
    assert re.fullmatch(
        r"http://127\.0\.0\.1:\d+/candidate-runners\.json", sent["custom"]["url"]
    )
    # The PUT body carries the URL only; the document travels over it.
    assert "content" not in sent["custom"]
    assert sent["custom"]["auto_update_hours"] == 0
    assert sent["official"]["auto_update_hours"] == 0
    assert evidence["delivery"] == "custom-runner-source"
    assert evidence["server_sha256"] == evidence["expected_sha256"]
    assert evidence["entry_count"] == 1

    # Models deploy after this returns, so the candidate must still be
    # the effective source — the injection itself restores nothing.
    assert len(server.puts) == 1
    effective = server.get_ota_source(RUNNER_KIND)
    assert json.loads(effective["custom"]["content"]) == entries
    assert effective["remote_enabled"] is True

    # The server may re-fetch the URL at any moment during the session,
    # so the loopback server keeps serving until the caller retires it —
    # and is gone after that.
    with urllib.request.urlopen(sent["custom"]["url"]) as response:
        assert json.loads(response.read()) == entries
    stop_serving()
    with pytest.raises(urllib.error.URLError):
        urllib.request.urlopen(sent["custom"]["url"])


def test_snapshot_and_restore_round_trip_the_servers_own_source():
    entries = _entries()
    server = _StatefulServer(
        state={
            "remote_enabled": True,
            "custom": {
                "source_type": "file",
                "content": json.dumps(entries),
                "auto_update_hours": 3,
            },
            "official": {"auto_update_hours": 24},
        }
    )
    previous = snapshot_runner_source(server)
    assert previous["official"]["auto_update_hours"] == 24

    stop_serving = inject_runner_catalog(
        server, json.dumps(entries), catalog_sha256(entries), timeout=5
    )[1]
    assert restore_runner_source(server, previous) is True
    # The restore precedes the retirement, the session teardown order.
    stop_serving()

    assert len(server.puts) == 2
    restored = server.puts[-1]
    # The upsert endpoint refuses extra keys; the body carries only the
    # writable shape even though the snapshot carried server state.
    assert "updated_at" not in restored["custom"]
    assert "content_hash" not in restored["custom"]
    assert restored["custom"]["source_type"] == "file"
    assert restored["custom"]["content"] == json.dumps(entries)
    assert restored["custom"]["auto_update_hours"] == 3
    assert restored["official"]["auto_update_hours"] == 24
    assert restored["remote_enabled"] is True


def test_snapshot_of_a_fresh_server_restores_to_no_custom_source():
    entries = _entries()
    server = _StatefulServer()
    previous = snapshot_runner_source(server)
    assert previous["custom"] is None

    stop_serving = inject_runner_catalog(
        server, json.dumps(entries), catalog_sha256(entries), timeout=5
    )[1]
    assert restore_runner_source(server, previous) is True
    stop_serving()

    effective = server.get_ota_source(RUNNER_KIND)
    assert effective["custom"] is None
    assert effective["remote_enabled"] is False
    assert effective["official"]["auto_update_hours"] == 12


def test_restore_without_a_snapshot_is_a_no_op():
    server = _StatefulServer()
    assert restore_runner_source(server, None) is False
    assert server.puts == []


def test_hash_mismatch_raises_instead_of_proceeding():
    entries = _entries()
    server = _StatefulServer()

    with pytest.raises(CatalogInjectionError, match="did not reach"):
        inject_runner_catalog(
            server, json.dumps(entries), "0" * 64, timeout=0, interval=0
        )


def test_put_failure_raises_with_the_api_error():
    class _FailingServer(_StatefulServer):
        def put_ota_source(self, kind, body, timeout=None):
            raise RuntimeError("401 unauthorized")

    with pytest.raises(CatalogInjectionError, match="401 unauthorized"):
        inject_runner_catalog(_FailingServer(), "[]", "0" * 64, timeout=1)


def test_unreadable_server_content_keeps_waiting_then_fails():
    class _GarbageServer(_StatefulServer):
        def __init__(self):
            super().__init__()
            self.state["custom"] = {"source_type": "url", "content": "not json"}

    with pytest.raises(CatalogInjectionError):
        inject_runner_catalog(_GarbageServer(), "[]", "0" * 64, timeout=0, interval=0)


def test_evidence_carries_no_credentials():
    entries = _entries()
    server = _StatefulServer()

    evidence, stop_serving = inject_runner_catalog(
        server, json.dumps(entries), catalog_sha256(entries), timeout=5
    )

    serialized = json.dumps(evidence)
    for forbidden in ("password", "api_key", "token", "Authorization"):
        assert forbidden not in serialized


def test_failure_path_stops_the_loopback_server(monkeypatch):
    stopped = []

    class _FailingPut(_StatefulServer):
        def put_ota_source(self, kind, body, timeout=None):
            raise RuntimeError("401 unauthorized")

    monkeypatch.setattr(
        "e2e.utils.runner_catalog._serve_candidate",
        lambda content: (
            "http://127.0.0.1:1/candidate-runners.json",
            lambda: stopped.append(True),
        ),
    )

    with pytest.raises(CatalogInjectionError, match="401 unauthorized"):
        inject_runner_catalog(_FailingPut(), "[]", "0" * 64, timeout=1)

    assert stopped == [True]

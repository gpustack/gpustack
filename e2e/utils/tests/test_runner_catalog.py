"""Unit tests for server-side runner catalog injection."""

import json
import re
import urllib.request
from unittest.mock import Mock

import pytest

from e2e.utils.catalog_plan import RUNNER_KIND, catalog_sha256
from e2e.utils.runner_catalog import CatalogInjectionError, inject_runner_catalog


def _client(server_entries):
    client = Mock()
    content = json.dumps(server_entries)
    client.get_ota_source.return_value = {
        "custom": {"source_type": "url", "content": content}
    }
    return client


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


def test_injection_puts_the_candidate_url_and_waits_for_the_hash():
    entries = _entries()
    client = _client(entries)
    fetched = []

    def put_and_fetch(kind, body, timeout=None):
        # The server fetches the URL at PUT time; do the same to prove
        # the loopback document is the candidate text.
        with urllib.request.urlopen(body["custom"]["url"]) as response:
            fetched.append(response.read().decode("utf-8"))

    client.put_ota_source.side_effect = put_and_fetch

    evidence = inject_runner_catalog(
        client, json.dumps(entries), catalog_sha256(entries), timeout=5
    )

    call = client.put_ota_source.call_args_list[0]
    assert call.args[0] == RUNNER_KIND
    sent = call.args[1]
    assert sent["custom"]["source_type"] == "url"
    assert re.fullmatch(
        r"http://127\.0\.0\.1:\d+/candidate-runners\.json", sent["custom"]["url"]
    )
    # The PUT body carries the URL only; the document travels over it.
    assert "content" not in sent["custom"]
    assert json.loads(fetched[0]) == entries
    assert sent["official"]["auto_update_hours"] == 0
    assert evidence["delivery"] == "custom-runner-source"
    assert evidence["server_sha256"] == evidence["expected_sha256"]
    assert evidence["entry_count"] == 1

    # The previous source configuration is restored once the run is done,
    # so the server is not left pointing at the now-dead loopback URL.
    restore = client.put_ota_source.call_args_list[-1]
    assert restore.args[0] == RUNNER_KIND
    restored = restore.args[1]
    assert restored["custom"]["source_type"] == "url"
    assert restored["custom"]["url"] is None
    assert restored["custom"]["content"] == json.dumps(entries)
    assert "updated_at" not in restored["custom"]
    assert "content_hash" not in restored["custom"]


def test_hash_mismatch_raises_instead_of_proceeding():
    entries = _entries()
    client = _client(entries)

    with pytest.raises(CatalogInjectionError, match="did not reach"):
        inject_runner_catalog(
            client, json.dumps(entries), "0" * 64, timeout=0, interval=0
        )


def test_put_failure_raises_with_the_api_error():
    client = Mock()
    client.put_ota_source.side_effect = RuntimeError("401 unauthorized")

    with pytest.raises(CatalogInjectionError, match="401 unauthorized"):
        inject_runner_catalog(client, "[]", "0" * 64, timeout=1)


def test_unreadable_server_content_keeps_waiting_then_fails():
    client = Mock()
    client.get_ota_source.return_value = {"custom": {"content": "not json"}}

    with pytest.raises(CatalogInjectionError):
        inject_runner_catalog(client, "[]", "0" * 64, timeout=0, interval=0)


def test_evidence_carries_no_credentials():
    entries = _entries()
    client = _client(entries)

    evidence = inject_runner_catalog(
        client, json.dumps(entries), catalog_sha256(entries), timeout=5
    )

    serialized = json.dumps(evidence)
    for forbidden in ("password", "api_key", "token", "Authorization"):
        assert forbidden not in serialized

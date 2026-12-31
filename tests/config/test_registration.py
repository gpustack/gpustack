from unittest.mock import Mock, call

import pytest
import requests

from gpustack.config import registration


class _FakeClientSet:
    def __init__(self, *, base_url, api_key):
        self.base_url = base_url
        self.api_key = api_key
        self.http_client = object()


def _registration_client(
    monkeypatch,
    tmp_path,
    token,
    *,
    legacy_uuid=None,
    existing_worker=False,
):
    clients = []
    if existing_worker:
        (tmp_path / "worker_name").write_text("existing-worker")

    def make_client(**kwargs):
        client = _FakeClientSet(**kwargs)
        clients.append(client)
        return client

    monkeypatch.setattr(registration, "ClientSet", make_client)
    monkeypatch.setattr(registration, "get_legacy_uuid", lambda _: legacy_uuid)

    registration.registration_client(
        data_dir=str(tmp_path),
        server_url="http://gpustack.example",
        registration_token=token,
    )
    assert len(clients) == 1
    return clients[0]


def test_fresh_worker_sends_raw_registration_token(monkeypatch, tmp_path):
    client = _registration_client(
        monkeypatch,
        tmp_path,
        "chart-generated-token",
    )

    assert client.api_key == "chart-generated-token"


def test_existing_worker_uses_legacy_registration_token(monkeypatch, tmp_path):
    client = _registration_client(
        monkeypatch,
        tmp_path,
        "cluster-token",
        legacy_uuid="worker-uuid",
    )

    assert client.api_key == "gpustack_worker-uuid_cluster-token"


def test_existing_worker_without_legacy_uuid_sends_raw_registration_token(
    monkeypatch, tmp_path
):
    client = _registration_client(
        monkeypatch,
        tmp_path,
        "cluster-token",
        existing_worker=True,
    )

    assert client.api_key == "cluster-token"


def test_standard_api_key_is_unchanged(monkeypatch, tmp_path):
    token = "gpustack_access-secret"
    client = _registration_client(monkeypatch, tmp_path, token)

    assert client.api_key == token


@pytest.fixture
def registry_get(monkeypatch):
    get = Mock()
    monkeypatch.setattr("gpustack.utils.network.requests.get", get)
    registration.determine_default_registry.cache_clear()
    yield get
    registration.determine_default_registry.cache_clear()


def _registry_response(status):
    if isinstance(status, Exception):
        return status
    response = requests.Response()
    response.status_code = status
    if status == 401:
        response.headers["WWW-Authenticate"] = 'Bearer realm="https://auth.example.com"'
    return response


@pytest.mark.parametrize(
    "override, responses, expected",
    [
        ("registry.example.com/team", [], "registry.example.com/team"),
        ("quay.io", [], "quay.io"),
        (None, [200], None),
        (None, [401], None),
        (None, [requests.Timeout(), 200], "quay.nju.edu.cn"),
        (None, [OSError("Invalid CA bundle path")] * 3, None),
        ("", [403, 200], "quay.nju.edu.cn"),
        (None, [429, 403, 401], "quay.io"),
        (None, [503, 429, 200], "quay.io"),
        (None, [503, requests.ConnectionError(), 401], "quay.io"),
        (None, [503, 404, 502], None),
    ],
)
def test_default_registry_priority(registry_get, override, responses, expected):
    registry_get.side_effect = [_registry_response(status) for status in responses]

    assert registration.determine_default_registry(override) == expected
    assert registration.determine_default_registry(override) == expected
    hosts = ["registry-1.docker.io", "quay.nju.edu.cn", "quay.io"]
    assert registry_get.call_args_list == [
        call(f"https://{host}/v2/", timeout=3) for host in hosts[: len(responses)]
    ]


def test_registry_without_auth_challenge_is_skipped(registry_get):
    registry_get.side_effect = [
        requests.Timeout(),
        Mock(status_code=401, headers={}),
        _registry_response(200),
    ]

    assert registration.determine_default_registry() == "quay.io"


def test_registry_skips_html_maintenance_page(registry_get):
    maintenance = _registry_response(200)
    maintenance.headers["Content-Type"] = "Text/HTML; charset=UTF-8"
    registry_get.side_effect = [
        requests.Timeout(),
        maintenance,
        _registry_response(200),
    ]

    assert registration.determine_default_registry() == "quay.io"
    assert registration.determine_default_registry() == "quay.io"
    assert registry_get.call_count == 3


def test_quay_fallback_accepts_html_auth_challenge(registry_get):
    challenge = requests.Response()
    challenge.status_code = 401
    challenge.headers.update(
        {
            "Content-Type": "text/html; charset=utf-8",
            "WWW-Authenticate": 'Bearer realm="https://quay.io/v2/auth",service="quay.io"',
            "Docker-Distribution-Api-Version": "registry/2.0",
        }
    )
    registry_get.side_effect = [requests.Timeout(), requests.Timeout(), challenge]

    assert registration.determine_default_registry() == "quay.io"

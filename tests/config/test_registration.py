from gpustack import envs
from gpustack.config import registration


class _FakeClientSet:
    def __init__(self, *, base_url, api_key, timeout=None):
        self.base_url = base_url
        self.api_key = api_key
        self.timeout = timeout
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
    assert client.timeout == envs.WORKER_REGISTRATION_TIMEOUT


def test_wait_token_file_preserves_http_timeout(monkeypatch, tmp_path):
    """Embedded workers waiting on the token file keep the HTTP registration
    timeout rather than adopting the 10-second token-file polling timeout."""
    (tmp_path / "token").write_text("embedded-token\n")
    clients = []

    def make_client(**kwargs):
        client = _FakeClientSet(**kwargs)
        clients.append(client)
        return client

    monkeypatch.setattr(registration, "ClientSet", make_client)
    monkeypatch.setattr(registration, "get_legacy_uuid", lambda _: None)

    registration.registration_client(
        data_dir=str(tmp_path),
        server_url="http://gpustack.example",
        registration_token=None,
        wait_token_file=True,
    )
    registration.registration_client(
        data_dir=str(tmp_path),
        server_url="http://gpustack.example",
        registration_token=None,
        wait_token_file=True,
        timeout=37,
    )

    assert [c.timeout for c in clients] == [envs.WORKER_REGISTRATION_TIMEOUT, 37]

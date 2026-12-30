"""Offline tests for the Fluence provider.

Nothing here reaches the network. Requests go through an ``httpx.MockTransport``
that answers in-process, and every response body is a static fixture under
``tests/fixtures/fluence``. The offer fixtures are real entries from the public
catalog, trimmed to nothing; the instance and error fixtures follow the shapes
in Fluence's published OpenAPI document.
"""

import copy
import json
import pickle
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest

from gpustack.cloud_providers import fluence
from gpustack.cloud_providers.abstract import (
    CloudInstanceCreate,
    InstanceProvisioningFailed,
    InstanceState,
)
from gpustack.cloud_providers.fluence import (
    DEFAULT_INSTANCE_NAME,
    MAX_INSTANCE_NAME_SIZE,
    MAX_LABELS,
    FluenceAPIError,
    FluenceClient,
    FluenceProviderClient,
    Instance,
    Offer,
    _cloud_config_to_shell,
    _idempotency_key,
    _instance_name,
    _labels,
    _raise_if_terminal,
    _ssh_endpoint,
    _to_cloud_instance,
    to_instance_state,
)

FIXTURES = Path(__file__).parent.parent / "fixtures" / "fluence"
BASE = "https://api.test"
KEY = "test-key-not-a-secret"


def fixture(name):
    return json.loads((FIXTURES / f"{name}.json").read_text())


OFFER = fixture("offer_vm")
OFFER_ID = OFFER["id"]
INSTANCE_ID = fixture("instance_running")["id"]
SSH_KEY = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIexample worker"
USER_DATA = "#!/bin/bash\necho hello\n"


class Api:
    """A scripted Fluence API: routes answer in-process and every call is recorded."""

    def __init__(self, routes):
        self.routes = routes
        self.calls = []

    def __call__(self, request):
        path = request.url.path.removeprefix("/v3/gpu")
        self.calls.append(
            {
                "method": request.method,
                "path": path,
                "headers": dict(request.headers),
                "body": json.loads(request.content) if request.content else None,
            }
        )
        route = self.routes[(request.method, path)]
        if isinstance(route, Exception):
            raise route
        if callable(route):
            route = route(len(self.calls))
        status, body, *rest = route
        return httpx.Response(status, json=body, headers=rest[0] if rest else None)

    def made(self, method, path):
        return [c for c in self.calls if (c["method"], c["path"]) == (method, path)]


def http(api):
    return httpx.AsyncClient(transport=httpx.MockTransport(api))


def client_for(api):
    return FluenceClient(api_key=KEY, base_url=BASE, client=http(api))


def provider_for(api):
    """A provider client whose HTTP traffic goes to ``api``."""
    provider = FluenceProviderClient(api_key=KEY, base_url=BASE)

    @asynccontextmanager
    async def _api():
        yield client_for(api)

    provider._api = _api
    return provider


def create_request(**overrides):
    values = dict(
        name="pool-3-abc",
        image="",
        type=OFFER_ID,
        region="",
        ssh_key_id=SSH_KEY,
        user_data=USER_DATA,
        labels={"cluster_id": "3", "worker_id": "17"},
        idempotency_key="gpustack-0123456789abcdef0123456789abcdef",
    )
    values.update(overrides)
    return CloudInstanceCreate(**values)


PROVISIONING = (201, fixture("instance_provisioning"))


def create_routes(*, create=PROVISIONING, offer=OFFER):
    return {
        ("GET", f"/offers/{OFFER_ID}"): (200, offer),
        ("POST", "/instances"): create,
        ("GET", "/instances/by-idempotency-key"): (
            404,
            fixture("error_not_found"),
        ),
    }


# --------------------------------------------------------------------------
# state mapping
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "status,is_terminal,expected",
    [
        ("pending", False, InstanceState.CREATED),
        ("provisioning", False, InstanceState.CREATED),
        ("running", False, InstanceState.RUNNING),
        ("updating", False, InstanceState.RUNNING),
        ("terminating", False, InstanceState.STOPPING),
        ("ended", True, InstanceState.TERMINATED),
        ("failed", True, InstanceState.FAILED),
    ],
)
def test_known_statuses_map_to_instance_states(status, is_terminal, expected):
    assert to_instance_state(status, is_terminal) == expected


def test_unknown_status_relies_on_is_terminal():
    """The API may add statuses, and ``isTerminal`` is its stable signal."""
    assert to_instance_state("paused", False) == InstanceState.UNKNOWN
    assert to_instance_state("paused", True) == InstanceState.TERMINATED
    assert to_instance_state(None, False) == InstanceState.UNKNOWN


def test_instance_parse_keeps_an_unknown_status_and_ignores_new_fields():
    instance = Instance(
        **{**fixture("instance_running"), "status": "paused", "brandNew": {"a": 1}}
    )

    assert instance.status == "paused"


# --------------------------------------------------------------------------
# instance mapping
# --------------------------------------------------------------------------


def test_running_instance_maps_to_a_cloud_instance():
    instance = _to_cloud_instance(Instance(**fixture("instance_running")))

    assert instance.external_id == INSTANCE_ID
    assert instance.status == InstanceState.RUNNING
    assert instance.ip_address == "203.0.113.10"
    assert instance.ssh_endpoint == ("203.0.113.10", 31022)
    assert instance.ssh_user == "ubuntu"


def test_ssh_on_port_22_still_reports_the_endpoint_and_user():
    instance = _to_cloud_instance(Instance(**fixture("instance_running_direct_ssh")))

    assert instance.ssh_endpoint == ("203.0.113.10", 22)
    assert instance.ssh_user == "ubuntu"
    assert instance.ip_address == "203.0.113.10"


def test_instance_without_a_connection_has_no_address():
    instance = _to_cloud_instance(Instance(**fixture("instance_provisioning")))

    assert instance.status == InstanceState.CREATED
    assert instance.ip_address is None
    assert instance.ssh_endpoint is None
    assert instance.ssh_user is None


def test_ssh_endpoint_ignores_an_incomplete_connection():
    assert _ssh_endpoint(None) is None
    connection = Instance(**fixture("instance_running")).connection
    connection.port = None
    assert _ssh_endpoint(connection) is None


# --------------------------------------------------------------------------
# HTTP client
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_requests_carry_the_api_key_header():
    api = Api(
        {("GET", f"/instances/{INSTANCE_ID}"): (200, fixture("instance_running"))}
    )

    instance = await client_for(api).get_instance(INSTANCE_ID)

    assert instance.id == INSTANCE_ID
    assert api.calls[0]["headers"]["x-api-key"] == KEY


@pytest.mark.asyncio
async def test_error_body_becomes_an_api_error():
    api = Api({("GET", f"/instances/{INSTANCE_ID}"): (404, fixture("error_not_found"))})

    with pytest.raises(FluenceAPIError) as caught:
        await client_for(api).get_instance(INSTANCE_ID)

    assert caught.value.status_code == 404
    assert caught.value.code == "instance_not_found"
    assert "No such instance" in str(caught.value)


@pytest.mark.asyncio
async def test_rate_limit_error_keeps_retry_after():
    api = Api(
        {
            ("GET", f"/instances/{INSTANCE_ID}"): (
                429,
                fixture("error_rate_limited"),
                {"Retry-After": "7"},
            )
        }
    )

    with pytest.raises(FluenceAPIError) as caught:
        await client_for(api).get_instance(INSTANCE_ID)

    assert caught.value.code == "rate_limited"
    assert caught.value.retry_after == "7"
    assert not caught.value.outcome_unknown


@pytest.mark.asyncio
async def test_transport_failure_never_leaks_the_api_key():
    api = Api({("GET", f"/instances/{INSTANCE_ID}"): httpx.ConnectError("boom")})

    with pytest.raises(FluenceAPIError) as caught:
        await client_for(api).get_instance(INSTANCE_ID)

    assert caught.value.outcome_unknown
    assert KEY not in str(caught.value)


@pytest.mark.asyncio
async def test_transport_error_text_is_not_kept_or_chained():
    """An httpx error can quote the rejected header bytes, key included."""
    api = Api(
        {
            ("GET", f"/instances/{INSTANCE_ID}"): httpx.LocalProtocolError(
                f"Illegal header value b'{KEY}\\n'"
            )
        }
    )

    with pytest.raises(FluenceAPIError) as caught:
        await client_for(api).get_instance(INSTANCE_ID)

    error = caught.value
    assert "LocalProtocolError" in str(error)
    assert KEY not in str(error)
    assert error.__cause__ is None and error.__context__ is None
    assert KEY not in "".join(traceback.format_exception(error))


@pytest.mark.asyncio
async def test_api_key_echoed_in_an_error_body_is_redacted():
    api = Api(
        {
            ("GET", f"/instances/{INSTANCE_ID}"): (
                401,
                {"code": "unauthorized", "error": f"bad key {KEY}"},
            )
        }
    )

    with pytest.raises(FluenceAPIError) as caught:
        await client_for(api).get_instance(INSTANCE_ID)

    assert caught.value.status_code == 401
    assert KEY not in str(caught.value)
    assert "bad key ***" in str(caught.value)


def test_api_error_survives_pickle_and_copy():
    error = FluenceAPIError(
        "boom", status_code=409, code="operation_outcome_unknown", retry_after="3"
    )

    for clone in (pickle.loads(pickle.dumps(error)), copy.copy(error)):
        assert str(clone) == str(error)
        assert clone.status_code == 409
        assert clone.retry_after == "3"


@pytest.mark.asyncio
async def test_non_object_body_is_rejected():
    api = Api({("GET", f"/instances/{INSTANCE_ID}"): (200, ["not", "an", "object"])})

    with pytest.raises(FluenceAPIError):
        await client_for(api).get_instance(INSTANCE_ID)


@pytest.mark.parametrize(
    "status,code,expected",
    [
        (None, None, True),
        (500, None, True),
        (503, "anything", True),
        (409, "operation_outcome_unknown", True),
        (409, "request_in_progress", True),
        (409, "offer_out_of_stock", False),
        (409, "idempotency_key_reused", False),
        (400, "image_unsupported", False),
        (404, "no_offer_matches", False),
        (429, "rate_limited", False),
    ],
)
def test_outcome_unknown_covers_only_errors_that_leave_the_create_open(
    status, code, expected
):
    assert (
        FluenceAPIError("m", status_code=status, code=code).outcome_unknown is expected
    )


@pytest.mark.asyncio
async def test_lookup_by_idempotency_key_maps_404_to_none():
    api = Api(
        {("GET", "/instances/by-idempotency-key"): (404, fixture("error_not_found"))}
    )

    assert await client_for(api).get_instance_by_idempotency_key("k") is None
    assert api.calls[0]["headers"]["idempotency-key"] == "k"


@pytest.mark.asyncio
async def test_lookup_by_idempotency_key_returns_the_instance():
    api = Api(
        {("GET", "/instances/by-idempotency-key"): (200, fixture("instance_running"))}
    )

    found = await client_for(api).get_instance_by_idempotency_key("k")

    assert found.id == INSTANCE_ID


@pytest.mark.asyncio
async def test_create_sends_the_documented_body():
    api = Api(create_routes())
    client = client_for(api)

    await client.create_instance(
        Offer(**OFFER),
        idempotency_key="key-1",
        ssh_key=SSH_KEY,
        startup_script=USER_DATA,
        name="pool-3-abc",
        os_image="ubuntu-24.04-cuda12.8-docker",
        labels={"cluster_id": "3"},
    )

    (call,) = api.made("POST", "/instances")
    gpu = OFFER["hardware"]["gpu"]
    assert call["headers"]["idempotency-key"] == "key-1"
    assert call["body"] == {
        "requirements": {
            "workload": "vm",
            "offerId": OFFER_ID,
            "gpu": {
                "vendor": gpu["vendor"],
                "model": gpu["model"],
                "count": gpu["count"],
            },
        },
        "vm": {
            "sshKey": SSH_KEY,
            "startupScript": USER_DATA,
            "osImage": "ubuntu-24.04-cuda12.8-docker",
        },
        "name": "pool-3-abc",
        "labels": {"cluster_id": "3"},
    }


@pytest.mark.asyncio
async def test_create_omits_unset_optional_fields():
    api = Api(create_routes())

    await client_for(api).create_instance(
        Offer(**OFFER),
        idempotency_key="key-1",
        ssh_key=SSH_KEY,
        startup_script=USER_DATA,
    )

    (call,) = api.made("POST", "/instances")
    assert set(call["body"]) == {"requirements", "vm"}
    assert "osImage" not in call["body"]["vm"]


@pytest.mark.asyncio
async def test_create_refuses_an_offer_that_does_not_describe_its_gpu():
    offer = Offer(**{**OFFER, "hardware": {"gpu": None}})

    with pytest.raises(ValueError, match="does not describe its GPU"):
        await client_for(Api({})).create_instance(
            offer, idempotency_key="k", ssh_key=SSH_KEY, startup_script=USER_DATA
        )


@pytest.mark.asyncio
async def test_delete_sends_a_delete_request():
    api = Api(
        {("DELETE", f"/instances/{INSTANCE_ID}"): (202, fixture("instance_running"))}
    )

    await client_for(api).delete_instance(INSTANCE_ID)

    assert len(api.made("DELETE", f"/instances/{INSTANCE_ID}")) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [200, 202, 204])
async def test_delete_accepts_an_empty_success_body(status):
    def empty_body(_):
        return httpx.Response(status)

    transport = httpx.MockTransport(empty_body)
    client = FluenceClient(
        api_key=KEY, base_url=BASE, client=httpx.AsyncClient(transport=transport)
    )

    await client.delete_instance(INSTANCE_ID)


@pytest.mark.asyncio
async def test_empty_body_is_still_an_error_for_other_methods():
    transport = httpx.MockTransport(lambda _: httpx.Response(200))
    client = FluenceClient(
        api_key=KEY, base_url=BASE, client=httpx.AsyncClient(transport=transport)
    )

    with pytest.raises(FluenceAPIError):
        await client.get_instance(INSTANCE_ID)


# --------------------------------------------------------------------------
# provider: create
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_create_instance_returns_the_instance_id_and_propagates_the_key():
    api = Api(create_routes())

    external_id = await provider_for(api).create_instance(create_request())

    assert external_id == fixture("instance_provisioning")["id"]
    (call,) = api.made("POST", "/instances")
    assert (
        call["headers"]["idempotency-key"]
        == "gpustack-0123456789abcdef0123456789abcdef"
    )
    assert call["body"]["vm"]["sshKey"] == SSH_KEY
    assert call["body"]["vm"]["startupScript"] == USER_DATA
    assert call["body"]["name"] == "pool-3-abc"
    assert call["body"]["labels"] == {"cluster_id": "3", "worker_id": "17"}
    assert call["body"]["requirements"]["offerId"] == OFFER_ID


@pytest.mark.asyncio
async def test_create_instance_passes_the_os_image_through():
    api = Api(create_routes())

    await provider_for(api).create_instance(
        create_request(image="ubuntu-24.04-cuda12.8-docker")
    )

    (call,) = api.made("POST", "/instances")
    assert call["body"]["vm"]["osImage"] == "ubuntu-24.04-cuda12.8-docker"


@pytest.mark.asyncio
async def test_create_instance_accepts_a_replayed_create():
    """A replay of the same key answers 200 with the instance the first call made."""
    api = Api(create_routes(create=(200, fixture("instance_running"))))

    assert await provider_for(api).create_instance(create_request()) == INSTANCE_ID


@pytest.mark.asyncio
@pytest.mark.parametrize("fixture_name", ["instance_failed", "instance_ended"])
async def test_create_instance_rejects_a_replayed_dead_instance(fixture_name):
    """The key stays bound to its instance for good, so waiting cannot help."""
    api = Api(create_routes(create=(200, fixture(fixture_name))))

    with pytest.raises(InstanceProvisioningFailed):
        await provider_for(api).create_instance(create_request())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides,message",
    [
        ({"type": "g4dn.xlarge"}, "offer id"),
        ({"ssh_key_id": None}, "SSH public key"),
        ({"user_data": None}, "user_data"),
        ({"idempotency_key": "has space"}, "idempotency key"),
        ({"idempotency_key": "x" * 129}, "idempotency key"),
    ],
)
async def test_create_instance_validates_before_any_request(overrides, message):
    api = Api({})

    with pytest.raises(ValueError, match=message):
        await provider_for(api).create_instance(create_request(**overrides))

    assert api.calls == []


@pytest.mark.asyncio
async def test_create_instance_refuses_a_container_offer():
    api = Api(create_routes(offer=fixture("offer_container")))
    api.routes[("GET", f"/offers/{OFFER_ID}")] = (200, fixture("offer_container"))

    with pytest.raises(ValueError, match="not a VM"):
        await provider_for(api).create_instance(create_request())

    assert api.made("POST", "/instances") == []


@pytest.mark.asyncio
async def test_create_instance_refuses_an_offer_without_startup_scripts():
    offer = fixture("offer_vm_no_startup_script")
    api = Api(create_routes(offer=offer))
    api.routes[("GET", f"/offers/{OFFER_ID}")] = (200, offer)

    with pytest.raises(ValueError, match="startup script"):
        await provider_for(api).create_instance(create_request())

    assert api.made("POST", "/instances") == []


@pytest.mark.asyncio
async def test_create_instance_refuses_a_script_over_the_offer_limit():
    limit = OFFER["capabilities"]["startupScriptMaxBytes"]
    api = Api(create_routes())

    with pytest.raises(ValueError, match="bytes"):
        await provider_for(api).create_instance(
            create_request(user_data="#!/bin/bash\n" + "x" * limit)
        )

    assert api.made("POST", "/instances") == []


@pytest.mark.asyncio
async def test_create_instance_surfaces_a_definite_rejection_without_a_lookup():
    api = Api(create_routes(create=(404, fixture("error_no_offer_matches"))))

    with pytest.raises(FluenceAPIError) as caught:
        await provider_for(api).create_instance(create_request())

    assert caught.value.code == "no_offer_matches"
    assert api.made("GET", "/instances/by-idempotency-key") == []


@pytest.mark.asyncio
async def test_create_instance_recovers_an_unknown_outcome_by_key():
    """The create may have landed; a lookup by key finds it instead of re-renting."""
    api = Api(
        {
            **create_routes(create=(502, fixture("error_outcome_unknown"))),
            ("GET", "/instances/by-idempotency-key"): (
                200,
                fixture("instance_provisioning"),
            ),
        }
    )

    external_id = await provider_for(api).create_instance(create_request())

    assert external_id == fixture("instance_provisioning")["id"]
    (lookup,) = api.made("GET", "/instances/by-idempotency-key")
    assert (
        lookup["headers"]["idempotency-key"]
        == "gpustack-0123456789abcdef0123456789abcdef"
    )
    assert len(api.made("POST", "/instances")) == 1


@pytest.mark.asyncio
async def test_create_instance_raises_when_an_unknown_outcome_left_no_instance(
    no_sleep,
):
    api = Api(create_routes(create=(500, fixture("error_outcome_unknown"))))

    with pytest.raises(FluenceAPIError) as caught:
        await provider_for(api).create_instance(create_request())

    assert caught.value.status_code == 500


@pytest.mark.asyncio
async def test_create_instance_raises_the_original_error_when_the_lookup_fails_too(
    no_sleep,
):
    api = Api(
        {
            **create_routes(create=(500, fixture("error_outcome_unknown"))),
            ("GET", "/instances/by-idempotency-key"): (
                429,
                fixture("error_rate_limited"),
            ),
        }
    )

    with pytest.raises(FluenceAPIError) as caught:
        await provider_for(api).create_instance(create_request())

    assert caught.value.status_code == 500


@pytest.mark.asyncio
async def test_recovery_looks_again_while_the_create_is_still_in_flight(no_sleep):
    """A create that has not landed yet is not found on the first look."""
    not_found = (404, fixture("error_not_found"))
    found = (200, fixture("instance_provisioning"))
    api = Api(
        {
            **create_routes(create=httpx.ReadTimeout("slow")),
            ("GET", "/instances/by-idempotency-key"): lambda n: (
                not_found if n < 5 else found
            ),
        }
    )

    external_id = await provider_for(api).create_instance(create_request())

    assert external_id == fixture("instance_provisioning")["id"]
    assert len(api.made("GET", "/instances/by-idempotency-key")) == 3
    assert len(api.made("POST", "/instances")) == 1
    assert no_sleep.await_count == 2


@pytest.mark.asyncio
async def test_recovery_waits_out_a_rate_limited_lookup(no_sleep):
    limited = (429, fixture("error_rate_limited"), {"Retry-After": "20"})
    found = (200, fixture("instance_provisioning"))
    api = Api(
        {
            **create_routes(create=(500, fixture("error_outcome_unknown"))),
            ("GET", "/instances/by-idempotency-key"): lambda n: (
                limited if n < 4 else found
            ),
        }
    )

    external_id = await provider_for(api).create_instance(create_request())

    assert external_id == fixture("instance_provisioning")["id"]
    assert [c.args[0] for c in no_sleep.await_args_list] == [20.0]


@pytest.mark.asyncio
async def test_recovery_gives_up_after_its_attempts_and_names_the_key(no_sleep, caplog):
    api = Api(create_routes(create=(500, fixture("error_outcome_unknown"))))

    with pytest.raises(FluenceAPIError):
        await provider_for(api).create_instance(create_request())

    attempts = 1 + len(fluence.RECOVERY_DELAYS)
    assert len(api.made("GET", "/instances/by-idempotency-key")) == attempts
    assert "gpustack-0123456789abcdef0123456789abcdef" in caplog.text


@pytest.mark.asyncio
async def test_create_instance_recovers_from_a_dropped_connection():
    api = Api(
        {
            **create_routes(create=httpx.ReadTimeout("slow")),
            ("GET", "/instances/by-idempotency-key"): (
                200,
                fixture("instance_provisioning"),
            ),
        }
    )

    external_id = await provider_for(api).create_instance(create_request())

    assert external_id == fixture("instance_provisioning")["id"]


# --------------------------------------------------------------------------
# provider: delete and get
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_delete_instance_calls_the_api():
    api = Api(
        {("DELETE", f"/instances/{INSTANCE_ID}"): (202, fixture("instance_running"))}
    )

    await provider_for(api).delete_instance(INSTANCE_ID)

    assert len(api.made("DELETE", f"/instances/{INSTANCE_ID}")) == 1


@pytest.mark.asyncio
async def test_delete_instance_tolerates_a_vanished_instance():
    api = Api(
        {("DELETE", f"/instances/{INSTANCE_ID}"): (404, fixture("error_not_found"))}
    )

    await provider_for(api).delete_instance(INSTANCE_ID)


@pytest.mark.asyncio
async def test_delete_instance_surfaces_other_failures():
    api = Api(
        {("DELETE", f"/instances/{INSTANCE_ID}"): (429, fixture("error_rate_limited"))}
    )

    with pytest.raises(FluenceAPIError):
        await provider_for(api).delete_instance(INSTANCE_ID)


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_id", ["", "33", "not-a-uuid", None])
async def test_malformed_ids_make_no_request(bad_id):
    api = Api({})
    provider = provider_for(api)

    await provider.delete_instance(bad_id)
    assert await provider.get_instance(bad_id) is None

    assert api.calls == []


@pytest.mark.asyncio
async def test_get_instance_maps_404_to_none():
    api = Api({("GET", f"/instances/{INSTANCE_ID}"): (404, fixture("error_not_found"))})

    assert await provider_for(api).get_instance(INSTANCE_ID) is None


@pytest.mark.asyncio
async def test_get_instance_reports_an_ended_instance_as_terminated():
    """Ended instances stay readable by id, so this is the normal answer."""
    ended = fixture("instance_ended")
    api = Api({("GET", f"/instances/{ended['id']}"): (200, ended)})

    instance = await provider_for(api).get_instance(ended["id"])

    assert instance.status == InstanceState.TERMINATED


# --------------------------------------------------------------------------
# provider: waiting
# --------------------------------------------------------------------------


@pytest.fixture
def no_sleep(monkeypatch):
    sleep = AsyncMock()
    monkeypatch.setattr(fluence.asyncio, "sleep", sleep)
    return sleep


def instance_route(*bodies):
    """Serve ``bodies`` in order, repeating the last one."""

    def route(call_number):
        return 200, bodies[min(call_number, len(bodies)) - 1]

    return {("GET", f"/instances/{INSTANCE_ID}"): route}


@pytest.mark.asyncio
async def test_wait_for_started_polls_until_running(no_sleep):
    api = Api(
        instance_route(
            fixture("instance_provisioning"),
            fixture("instance_provisioning"),
            fixture("instance_running"),
        )
    )

    instance = await provider_for(api).wait_for_started(INSTANCE_ID, backoff=5)

    assert instance.status == InstanceState.RUNNING
    assert no_sleep.await_count == 2
    no_sleep.assert_awaited_with(5)


@pytest.mark.asyncio
@pytest.mark.parametrize("fixture_name", ["instance_failed", "instance_ended"])
async def test_wait_for_started_gives_up_on_a_dead_instance(no_sleep, fixture_name):
    api = Api(instance_route(fixture(fixture_name)))

    with pytest.raises(InstanceProvisioningFailed):
        await provider_for(api).wait_for_started(INSTANCE_ID)

    no_sleep.assert_not_awaited()


@pytest.mark.asyncio
async def test_wait_for_started_times_out(no_sleep):
    api = Api(instance_route(fixture("instance_provisioning")))

    with pytest.raises(TimeoutError):
        await provider_for(api).wait_for_started(INSTANCE_ID, limit=3)

    assert len(api.calls) == 3


@pytest.mark.asyncio
async def test_wait_for_started_keeps_waiting_through_a_missing_instance(no_sleep):
    """A 404 right after create is a lag in the API, not a verdict."""

    def route(call_number):
        if call_number == 1:
            return 404, fixture("error_not_found")
        return 200, fixture("instance_running")

    api = Api({("GET", f"/instances/{INSTANCE_ID}"): route})

    instance = await provider_for(api).wait_for_started(INSTANCE_ID)

    assert instance.status == InstanceState.RUNNING


@pytest.mark.asyncio
async def test_wait_for_public_ip_returns_once_an_address_is_known(no_sleep):
    api = Api(
        instance_route(fixture("instance_provisioning"), fixture("instance_running"))
    )

    instance = await provider_for(api).wait_for_public_ip(INSTANCE_ID)

    assert instance.ip_address == "203.0.113.10"
    assert instance.ssh_endpoint == ("203.0.113.10", 31022)


@pytest.mark.asyncio
async def test_wait_for_public_ip_gives_up_on_a_dead_instance(no_sleep):
    api = Api(instance_route(fixture("instance_failed")))

    with pytest.raises(InstanceProvisioningFailed):
        await provider_for(api).wait_for_public_ip(INSTANCE_ID)


def test_raise_if_terminal_is_quiet_for_live_and_missing_instances():
    live = _to_cloud_instance(Instance(**fixture("instance_running")))

    _raise_if_terminal(INSTANCE_ID, live)
    _raise_if_terminal(INSTANCE_ID, None)


# --------------------------------------------------------------------------
# SSH key, volumes, proxy
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_create_ssh_key_returns_the_public_key_itself():
    provider = provider_for(Api({}))

    assert await provider.create_ssh_key("worker", f"  {SSH_KEY}\n") == SSH_KEY
    await provider.delete_ssh_key(SSH_KEY)


@pytest.mark.asyncio
async def test_create_ssh_key_rejects_a_key_the_credential_cannot_record():
    with pytest.raises(ValueError, match="characters"):
        await provider_for(Api({})).create_ssh_key("worker", "ssh-rsa " + "A" * 300)


@pytest.mark.asyncio
async def test_volumes_are_rejected_rather_than_dropped():
    provider = provider_for(Api({}))

    assert await provider.create_volumes_and_attach(1, INSTANCE_ID, "") == []
    with pytest.raises(NotImplementedError):
        await provider.create_volumes_and_attach(1, INSTANCE_ID, "", object())


def test_process_header_sets_the_api_key_header():
    headers = FluenceProviderClient.process_header(
        "ignored", KEY, {}, {"Accept": "application/json"}
    )

    assert headers == {"Accept": "application/json", "X-API-KEY": KEY}


def test_api_endpoint_follows_the_configured_base_url(monkeypatch):
    class Config:
        fluence_api_base_url = "https://api.example.test/"

    monkeypatch.setattr(fluence, "get_global_config", lambda: Config())

    assert FluenceProviderClient.get_api_endpoint() == "https://api.example.test"
    assert FluenceProviderClient(api_key=KEY)._base_url == "https://api.example.test"


# --------------------------------------------------------------------------
# idempotency key, names, labels
# --------------------------------------------------------------------------


def test_idempotency_key_prefers_the_caller_supplied_key():
    assert _idempotency_key(create_request()) == (
        "gpustack-0123456789abcdef0123456789abcdef"
    )


def test_idempotency_key_fallback_is_stable_and_valid():
    first = _idempotency_key(create_request(idempotency_key=None))
    again = _idempotency_key(create_request(idempotency_key=None))
    other = _idempotency_key(
        create_request(
            idempotency_key=None, labels={"cluster_id": "3", "worker_id": "18"}
        )
    )

    assert first == again
    assert first != other
    assert fluence.IDEMPOTENCY_KEY_PATTERN.match(first)


@pytest.mark.parametrize(
    "name,expected",
    [
        ("pool-3-abc", "pool-3-abc"),
        ("Pool_3 ABC", "pool-3-abc"),
        ("--edge--", "edge"),
        ("", DEFAULT_INSTANCE_NAME),
        (None, DEFAULT_INSTANCE_NAME),
        ("___", DEFAULT_INSTANCE_NAME),
    ],
)
def test_instance_name_is_cleaned(name, expected):
    assert _instance_name(name) == expected


def test_long_instance_names_stay_within_the_limit_and_stay_distinct():
    a = _instance_name("gpustack-production-pool-worker-001")
    b = _instance_name("gpustack-production-pool-worker-002")

    assert len(a) <= MAX_INSTANCE_NAME_SIZE
    assert len(b) <= MAX_INSTANCE_NAME_SIZE
    assert a != b
    assert a.startswith("gpustack-product")


def test_labels_are_sanitized_and_capped():
    labels = {f"key{i}": f"value{i}" for i in range(30)}

    cleaned = _labels(labels)

    assert len(cleaned) == MAX_LABELS
    assert list(cleaned)[:2] == ["key0", "key1"]


def test_labels_keep_the_alphabet_fluence_accepts():
    cleaned = _labels(
        {
            "Cluster ID": "a b/c",
            "worker_id": 17,
            "-bad": "x",
            "empty": "",
            "ok": "A.b_c-1",
        }
    )

    assert cleaned == {"cluster_id": "a_b_c", "worker_id": "17", "ok": "A.b_c-1"}
    assert _labels(None) == {}


# --------------------------------------------------------------------------
# user data
# --------------------------------------------------------------------------


def test_cloud_config_renders_as_a_shell_script():
    script = _cloud_config_to_shell(
        {
            "write_files": [
                {
                    "path": "/etc/gpustack/token",
                    "permissions": "0600",
                    "content": "secret-token",
                }
            ],
            "package_update": True,
            "package_upgrade": True,
            "packages": ["docker.io", "docker.io", "jq"],
            "runcmd": ["mkdir -p /var/lib/gpustack", ["echo", "two words"]],
            "power_state": {"mode": "reboot"},
        }
    )

    assert script.startswith("#!/bin/bash\n")
    assert "install -D -m 0600 /dev/null /etc/gpustack/token" in script
    assert "cat > /etc/gpustack/token <<'GPUSTACK_EOF_" in script
    assert "secret-token\nGPUSTACK_EOF_" in script
    assert script.count("apt-get update") == 1
    assert "apt-get -y upgrade" in script
    assert "apt-get install -y jq\n" in script
    assert script.count("apt-get install -y docker.io") == 1
    assert "mkdir -p /var/lib/gpustack" in script
    assert "echo 'two words'" in script
    assert script.rstrip().splitlines()[-1].startswith("nohup sh -c 'sleep 30; reboot'")


def test_written_file_content_cannot_close_its_own_heredoc():
    content = "line\nGPUSTACK_EOF_x\nmore"
    script = _cloud_config_to_shell(
        {"write_files": [{"path": "/f", "content": content}]}
    )

    body = script.split("<<'", 1)[1]
    delimiter = body.split("'", 1)[0]
    assert delimiter not in content
    assert body.count(f"\n{delimiter}\n") == 1


def test_empty_cloud_config_is_still_a_valid_script():
    script = _cloud_config_to_shell({})

    assert script.startswith("#!")
    assert "apt-get" not in script


@pytest.mark.asyncio
async def test_construct_user_data_fits_the_startup_script_limit():
    user_data = await FluenceProviderClient(
        api_key=KEY, base_url=BASE
    ).construct_user_data(
        server_url="https://gpustack.test",
        token="registration-token",
        image_name="gpustack/gpustack:latest",
        os_image="ubuntu-24.04-cuda12.8-docker",
        worker_name="pool-3-abc",
    )

    script = user_data.format()

    assert script.startswith("#!/bin/bash\n")
    assert "registration-token" in script
    assert "mkdir -p /var/lib/gpustack" in script
    assert len(script.encode()) <= OFFER["capabilities"]["startupScriptMaxBytes"]
    # Fluence runs a shell script, so the cloud-config header must be gone.
    assert not script.lstrip().startswith("#cloud-config")


# --------------------------------------------------------------------------
# bootstrap follows the chosen OS image
# --------------------------------------------------------------------------


async def format_user_data(os_image):
    user_data = await FluenceProviderClient(
        api_key=KEY, base_url=BASE
    ).construct_user_data(
        server_url="https://gpustack.test",
        token="registration-token",
        image_name="gpustack/gpustack:latest",
        os_image=os_image,
        worker_name="pool-3-abc",
    )
    return user_data.format()


INSTALL_DOCKER_IF_MISSING = (
    "command -v docker >/dev/null || "
    "DEBIAN_FRONTEND=noninteractive apt-get install -y docker.io\n"
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "os_image",
    ["ubuntu-24.04-cuda12.8-docker", "ubuntu-24.04-cuda12.9", "ubuntu-22.04-cuda12.4"],
)
async def test_cuda_image_needs_no_driver_and_installs_docker_only_if_missing(
    os_image,
):
    script = await format_user_data(os_image)

    assert "nvidia-ctk runtime configure" in script
    assert "cuda-toolkit" not in script
    assert "sleep 30; reboot" not in script
    assert INSTALL_DOCKER_IF_MISSING in script
    assert script.count("docker.io") == 1


@pytest.mark.asyncio
async def test_plain_image_gets_the_driver_installed_before_the_runtime_is_set_up():
    script = await format_user_data("debian-12")

    assert "docker.io" in script
    assert "cuda-toolkit" in script
    assert "nvidia-ctk runtime configure" in script
    assert script.index("cuda-toolkit") < script.index("nvidia-ctk runtime configure")
    assert "sleep 30; reboot" in script


@pytest.mark.asyncio
async def test_no_image_assumes_the_default_is_cuda_ready_ubuntu():
    script = await format_user_data("")

    assert "nvidia-ctk runtime configure" in script
    assert "cuda-toolkit" not in script


@pytest.mark.asyncio
@pytest.mark.parametrize("os_image", ["almalinux-9", "rocky-9", "weird"])
async def test_an_image_the_setup_cannot_handle_is_refused(os_image):
    with pytest.raises(ValueError, match="not supported"):
        await format_user_data(os_image)


@pytest.mark.asyncio
async def test_every_ubuntu_or_debian_offer_image_stays_within_the_script_limit():
    limit = OFFER["capabilities"]["startupScriptMaxBytes"]
    for os_image in OFFER["osImages"]:
        if os_image.split("-")[0] not in ("ubuntu", "debian"):
            continue
        script = await format_user_data(os_image)
        assert len(script.encode()) <= limit, os_image


# --------------------------------------------------------------------------
# review follow-ups: terminal flag, payload retention, caller credentials,
# unreadable successes
# --------------------------------------------------------------------------


@pytest.mark.parametrize("status", ["pending", "provisioning", "running", "updating"])
def test_terminal_flag_outranks_a_live_status(status):
    assert to_instance_state(status, True) == InstanceState.TERMINATED


def test_terminal_flag_keeps_failed_and_ended_apart():
    assert to_instance_state("failed", True) == InstanceState.FAILED
    assert to_instance_state("ended", True) == InstanceState.TERMINATED


@pytest.mark.asyncio
async def test_create_rejects_a_live_status_flagged_terminal():
    api = Api(
        create_routes(
            create=(201, {**fixture("instance_provisioning"), "isTerminal": True})
        )
    )

    with pytest.raises(InstanceProvisioningFailed):
        await provider_for(api).create_instance(create_request())


@pytest.mark.asyncio
async def test_wait_for_public_ip_refuses_a_terminal_instance_that_has_an_address(
    no_sleep,
):
    ended = {**fixture("instance_running"), "status": "ended", "isTerminal": True}
    assert ended["connection"]["host"]
    api = Api(instance_route(ended))

    with pytest.raises(InstanceProvisioningFailed):
        await provider_for(api).wait_for_public_ip(INSTANCE_ID)


@pytest.mark.asyncio
async def test_wait_for_started_refuses_a_running_status_flagged_terminal(no_sleep):
    api = Api(instance_route({**fixture("instance_running"), "isTerminal": True}))

    with pytest.raises(InstanceProvisioningFailed):
        await provider_for(api).wait_for_started(INSTANCE_ID)


@pytest.mark.asyncio
async def test_error_does_not_retain_a_body_that_echoes_the_api_key():
    api = Api(
        {
            ("GET", f"/instances/{INSTANCE_ID}"): (
                401,
                {"code": "unauthorized", "error": "denied", "echo": {"key": KEY}},
            )
        }
    )

    with pytest.raises(FluenceAPIError) as caught:
        await client_for(api).get_instance(INSTANCE_ID)

    error = caught.value
    assert not hasattr(error, "payload")
    for text in (str(error), repr(error), repr(error.args), pickle.dumps(error).hex()):
        assert KEY not in text
    assert KEY.encode().hex() not in pickle.dumps(error).hex()


@pytest.mark.asyncio
async def test_error_code_is_redacted_too():
    api = Api(
        {
            ("GET", f"/instances/{INSTANCE_ID}"): (
                400,
                {"code": f"bad_{KEY}", "error": "denied"},
            )
        }
    )

    with pytest.raises(FluenceAPIError) as caught:
        await client_for(api).get_instance(INSTANCE_ID)

    assert KEY not in repr(caught.value) and KEY not in str(caught.value.code)


@pytest.mark.parametrize(
    "name",
    ["Authorization", "authorization", "PROXY-AUTHORIZATION", "Cookie", "x-api-key"],
)
def test_process_header_drops_the_callers_credentials(name):
    headers = FluenceProviderClient.process_header(
        "ignored",
        KEY,
        {},
        {name: "Bearer gpustack-token", "Accept": "application/json"},
    )

    assert headers == {"Accept": "application/json", "X-API-KEY": KEY}


@pytest.mark.parametrize(
    "create",
    [
        (201, None),
        (201, ["not", "an", "object"]),
        (201, {"status": "provisioning"}),
        (200, {"id": None}),
    ],
)
@pytest.mark.asyncio
async def test_unreadable_success_is_recovered_by_key(create):
    """A 2xx the client cannot use may still have rented a VM, so it is looked up."""
    api = Api(
        {
            **create_routes(create=create),
            ("GET", "/instances/by-idempotency-key"): (
                200,
                fixture("instance_provisioning"),
            ),
        }
    )

    external_id = await provider_for(api).create_instance(create_request())

    assert external_id == fixture("instance_provisioning")["id"]
    assert len(api.made("POST", "/instances")) == 1
    assert len(api.made("GET", "/instances/by-idempotency-key")) == 1


def test_unusable_response_counts_as_an_unknown_outcome():
    error = FluenceAPIError("m", status_code=200, code="unusable_response")

    assert error.outcome_unknown is True

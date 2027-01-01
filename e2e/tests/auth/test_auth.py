import logging
import uuid

import allure
import httpx
import pytest

from e2e.utils.attach import attach_evidence
from e2e.utils.client import GPUStackClient, GPUStackClientError
from e2e.utils.config import E2EConfig
from e2e.utils.wait import wait_for_condition

logger = logging.getLogger(__name__)

pytestmark = [pytest.mark.regression]


def _http_client(e2e_config: E2EConfig) -> httpx.Client:
    return httpx.Client(
        base_url=e2e_config.server.url.rstrip("/"),
        timeout=e2e_config.server.timeout,
        trust_env=False,
        verify=e2e_config.server.verify_ssl,
    )


@allure.feature("API Key security")
class TestAPIKeySecurity:
    @allure.title("A deleted API Key is rejected by the gateway")
    def test_deleted_api_key_is_rejected(
        self,
        gpustack_client: GPUStackClient,
        e2e_config: E2EConfig,
        cleanup_api_keys,
    ):
        key = gpustack_client.create_api_key(
            name=f"e2e-key-revoke-{uuid.uuid4().hex[:8]}"
        )
        cleanup_api_keys.append(key["id"])
        # The key value is a credential: it goes into the probe client's
        # Authorization header only and is never attached to the report.
        attach_evidence(
            f"API Key created (id={key['id']})",
            [
                "Outcome: POST /v2/api-keys created the key for this run.",
                f"name: {key['name']!r}, id: {key['id']} — the value is "
                "withheld on purpose; only its effects on the probes below "
                "are reported.",
            ],
            {"id": key["id"], "name": key["name"]},
        )
        key_client = GPUStackClient(
            base_url=e2e_config.server.url,
            api_key=key["value"],
            timeout=e2e_config.server.timeout,
            verify_ssl=e2e_config.server.verify_ssl,
        )
        try:
            with allure.step("Verify the new API Key authenticates"):
                accepted = {}

                def is_accepted() -> bool:
                    try:
                        listed = key_client.openai_list_models()
                    except GPUStackClientError as e:
                        if e.status_code in (401, 403):
                            return False
                        raise
                    accepted["status_code"] = 200
                    accepted["models_listed"] = len(listed.get("data", []))
                    return True

                wait_for_condition(
                    is_accepted,
                    timeout=10,
                    interval=1,
                    description="new API Key accepted",
                )
                attach_evidence(
                    f"New API Key accepted (id={key['id']})",
                    [
                        "Outcome: GET /v1/models with the new key answered "
                        f"{accepted.get('status_code')} — the gateway "
                        "authenticates the key before it is deleted.",
                        f"models listed: {accepted.get('models_listed')} — a "
                        "parsable model list, so the 200 is a real answer, "
                        "not an empty success.",
                    ],
                    accepted,
                )

            with allure.step("Delete the API Key"):
                gpustack_client.delete_api_key(key["id"])
                cleanup_api_keys.remove(key["id"])
                attach_evidence(
                    f"API Key deleted (id={key['id']})",
                    [
                        f"Outcome: DELETE /v2/api-keys/{key['id']} returned "
                        "a success status — the admin client raises on "
                        "failure, so reaching this line means the row is "
                        "gone.",
                        "The rejection probes below now run against a key "
                        "that no longer exists server-side.",
                    ],
                )

            with allure.step("Verify the gateway rejects the deleted API Key"):
                reject_census = {}

                def is_revoked() -> bool:
                    try:
                        key_client.openai_list_models()
                    except GPUStackClientError as e:
                        reject_census[e.status_code] = (
                            reject_census.get(e.status_code, 0) + 1
                        )
                        if e.status_code == 401:
                            return True
                        raise
                    reject_census[200] = reject_census.get(200, 0) + 1
                    return False

                wait_for_condition(
                    is_revoked,
                    timeout=10,
                    interval=1,
                    description="deleted API Key rejected",
                )
                attach_evidence(
                    f"Deleted API Key rejected (id={key['id']})",
                    [
                        "Outcome: the gateway answered 401 for the deleted "
                        "key — the revocation is enforced on the request "
                        "path, not only in the API listing.",
                        "Probe census while waiting: a 200 count is a probe "
                        "that raced the deletion propagating to the gateway "
                        "and was retried; any status other than 200/401 "
                        "fails the wait instead of being retried.",
                    ],
                    {"probe_status_census": reject_census},
                )
        finally:
            key_client.close()

    @allure.title("A regular user cannot delete another user's API Key")
    def test_user_cannot_delete_foreign_api_key(
        self,
        gpustack_client: GPUStackClient,
        e2e_config: E2EConfig,
        cleanup_api_keys,
    ):
        suffix = uuid.uuid4().hex[:8]
        username = f"e2e-key-isolation-{suffix}"
        password = f"E2e-{uuid.uuid4().hex}-Aa1!"
        key = gpustack_client.create_api_key(name=f"e2e-key-isolation-{suffix}")
        cleanup_api_keys.append(key["id"])
        user = None
        user_client = None
        try:
            with allure.step("Create and log in as a regular user"):
                user = gpustack_client.create_user(
                    username=username,
                    password=password,
                    is_admin=False,
                )
                attach_evidence(
                    f"Regular user created (id={user['id']})",
                    [
                        "Outcome: POST /v2/users created the non-admin user "
                        "that the isolation probes authenticate as.",
                        f"username: {username!r}, is_admin: "
                        f"{user.get('is_admin')} — the per-run password is a "
                        "credential and is never attached.",
                    ],
                    {"id": user["id"], "username": username, "is_admin": False},
                )
                user_client = _http_client(e2e_config)
                response = user_client.post(
                    "/auth/login",
                    data={"username": username, "password": password},
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                )
                assert response.status_code == 200, response.text
                attach_evidence(
                    "Regular user login",
                    [
                        "Outcome: POST /auth/login with the form credentials "
                        f"answered {response.status_code} — the session the "
                        "user_client holds is valid, so the probes below act "
                        "as this regular user.",
                    ],
                    {"status_code": response.status_code},
                )

            with allure.step("Verify the foreign API Key is not visible"):
                response = user_client.get("/v2/api-keys")
                assert response.status_code == 200, response.text
                visible_ids = {item["id"] for item in response.json().get("items", [])}
                assert key["id"] not in visible_ids
                attach_evidence(
                    f"Foreign API Key invisible to the regular user "
                    f"(key id={key['id']})",
                    [
                        "Outcome: GET /v2/api-keys as the regular user "
                        f"answered {response.status_code} and the list does "
                        "not contain the admin-owned key.",
                        f"key ids visible to the user: "
                        f"{sorted(visible_ids) or 'none'} — the foreign key "
                        f"id {key['id']} is absent, so the delete probe "
                        "below is a genuine cross-owner attempt rather than "
                        "a row the user could see.",
                    ],
                    {
                        "status_code": response.status_code,
                        "visible_key_ids": sorted(visible_ids),
                        "foreign_key_id": key["id"],
                    },
                )

            with allure.step("Verify the regular user cannot delete the foreign key"):
                response = user_client.delete(f"/v2/api-keys/{key['id']}")
                assert response.status_code in (403, 404), response.text
                attach_evidence(
                    f"Foreign API Key delete rejected (key id={key['id']})",
                    [
                        f"Outcome: DELETE /v2/api-keys/{key['id']} as the "
                        f"regular user answered {response.status_code} — "
                        "the delete is rejected.",
                        "403 and 404 both conform: the API either states the "
                        "missing permission or hides the foreign row's "
                        "existence; any other status fails the assert above.",
                    ],
                    {
                        "status_code": response.status_code,
                        "body": response.text,
                    },
                )

            with allure.step("Verify the API Key still exists"):
                remaining = gpustack_client.list_api_keys()
                remaining_ids = {item["id"] for item in remaining.get("items", [])}
                assert key["id"] in remaining_ids
                attach_evidence(
                    f"Foreign API Key survived the rejected delete "
                    f"(key id={key['id']})",
                    [
                        "Outcome: the admin still lists the key after the "
                        "regular user's delete attempt — the rejection left "
                        "the row untouched.",
                        f"key id {key['id']} present among the "
                        f"{len(remaining_ids)} key(s) the admin sees.",
                    ],
                    {
                        "admin_key_ids": sorted(remaining_ids),
                        "foreign_key_id": key["id"],
                    },
                )
        finally:
            if user_client is not None:
                user_client.close()
            if user is not None:
                try:
                    gpustack_client.delete_user(user["id"])
                except Exception as e:
                    logger.warning(f"Failed to cleanup user {user['id']}: {e}")

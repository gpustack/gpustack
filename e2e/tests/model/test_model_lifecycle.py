import logging
import uuid

import allure
import pytest

from e2e.utils.attach import attach_evidence
from e2e.utils.backends import resolve_backend_version
from e2e.utils.client import GPUStackClient, GPUStackClientError
from e2e.utils.config import E2EConfig
from e2e.utils.models import ModelHelper, model_name
from e2e.utils.wait import (
    wait_for_any_worker_ready,
    wait_for_condition,
    wait_for_model_deleted,
    wait_for_model_ready,
    wait_for_model_serving,
)

logger = logging.getLogger(__name__)

pytestmark = [
    pytest.mark.regression,
    pytest.mark.slow,
    pytest.mark.vllm,
]


def _running_instances(client: GPUStackClient, model_id: int) -> list:
    instances = client.list_model_instances(model_id=model_id).get("items", [])
    return [instance for instance in instances if instance.get("state") == "running"]


@pytest.fixture
def lifecycle_models(gpustack_client: GPUStackClient, e2e_config: E2EConfig):
    if not e2e_config.test.cleanup:
        pytest.fail(
            "Model lifecycle tests require test.cleanup=true; "
            "disable E2E_SKIP_CLEANUP or enable test.cleanup in the E2E config"
        )
    model_ids = []
    yield model_ids
    for model_id in model_ids:
        try:
            gpustack_client.delete_model(model_id)
            wait_for_model_deleted(gpustack_client, model_id, timeout=120)
        except Exception as e:
            logger.warning(f"Failed to cleanup lifecycle model {model_id}: {e}")


def _deploy_lifecycle_model(
    model_helper: ModelHelper,
    e2e_config: E2EConfig,
    lifecycle_models,
    worker_selector: dict = None,
) -> dict:
    name = model_name(e2e_config, f"e2e-lifecycle-{uuid.uuid4().hex[:8]}")
    backend_version = resolve_backend_version(e2e_config, "vLLM")
    model = model_helper.deploy_model(
        repo_id=e2e_config.models.default_model,
        source=e2e_config.models.source,
        name=name,
        backend="vLLM",
        backend_version=backend_version,
        replicas=1,
        wait=False,
        worker_selector=worker_selector,
    )
    lifecycle_models.append(model["id"])
    ready = wait_for_model_ready(
        model_helper.client,
        model["id"],
        timeout=e2e_config.models.deploy_timeout,
    )
    attach_evidence(
        f"Lifecycle model ready (model id={model['id']})",
        [
            "Outcome: the model deployed and became ready "
            f"({ready.get('ready_replicas')}/{ready.get('replicas')} "
            "replicas ready) — the baseline every restart below starts from.",
            "deploy request: repo "
            f"{e2e_config.models.default_model!r} on backend vLLM "
            f"{backend_version!r}, replicas=1"
            + (f", worker_selector={worker_selector}" if worker_selector else ""),
        ],
        {
            "id": model["id"],
            "name": name,
            "replicas": ready.get("replicas"),
            "ready_replicas": ready.get("ready_replicas"),
            "backend": ready.get("backend"),
            "backend_version": ready.get("backend_version"),
        },
    )
    return ready


def _restart_model(gpustack_client: GPUStackClient, model: dict) -> dict:
    """Restart the model, assert the echoed state, and attach the outcome."""
    result = gpustack_client.restart_model(model["id"])
    assert result["restarted"] is True
    assert result["completed"] is False
    assert result["phase"] == "restarting"
    attach_evidence(
        f"Restart accepted (model id={model['id']})",
        [
            f"Outcome: POST /v2/models/{model['id']}/restart accepted the "
            "restart request.",
            f"echoed state: restarted={result['restarted']}, "
            f"completed={result['completed']}, phase={result['phase']!r} — "
            "completed stays False with phase 'restarting' because the "
            "endpoint answers before replacement instances finish booting; "
            "the recovery wait below observes that convergence.",
        ],
        result,
    )
    return result


def _wait_for_restart_recovery(
    client: GPUStackClient,
    model: dict,
    previous_instance_ids: set,
    replicas: int,
    timeout: int,
) -> dict:
    observed = {}

    def recovered() -> bool:
        current = client.get_model(model["id"])
        running = _running_instances(client, model["id"])
        observed["model"] = {
            key: current.get(key)
            for key in ("replicas", "ready_replicas", "restarting_since")
        }
        observed["running_instances"] = [
            {"id": instance["id"], "worker_id": instance["worker_id"]}
            for instance in running
        ]
        current_instance_ids = {instance["id"] for instance in running}
        return (
            previous_instance_ids.isdisjoint(current_instance_ids)
            and len(running) == replicas
            and current.get("ready_replicas") == replicas
            and not current.get("restarting_since")
        )

    wait_for_condition(
        recovered,
        timeout=timeout,
        interval=5,
        description=f"model {model['id']} restart recovery",
    )
    serving = wait_for_model_serving(
        client,
        model["name"],
        timeout=180,
        interval=5,
        max_tokens=20,
    )
    current_ids = sorted(item["id"] for item in observed["running_instances"])
    attach_evidence(
        f"Restart recovery converged (model id={model['id']})",
        [
            f"Outcome: model {model['name']!r} serves again after the "
            f"restart — {replicas} replacement instance(s) ready and a chat "
            "completion succeeded.",
            f"instance ids before the restart: "
            f"{sorted(previous_instance_ids)}; after: {current_ids} — "
            "disjoint sets, so the serving replicas are fresh replacement "
            f"instances, with running count == replicas ({replicas}), "
            f"ready_replicas={observed['model']['ready_replicas']} and "
            "restarting_since cleared.",
            "serving probe: POST /v1/chat/completions (max_tokens=20) "
            f"returned finish_reason="
            f"{serving.get('choices', [{}])[0].get('finish_reason')!r}; the "
            "full response is in the raw data.",
        ],
        {
            "model": observed["model"],
            "instances_after": observed["running_instances"],
            "serving_response": serving,
        },
    )
    return serving


@allure.feature("Model lifecycle")
class TestModelLifecycle:
    @allure.title("A running model recovers on replacement instances after restart")
    def test_restart_running_model_recovers(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        lifecycle_models,
    ):
        model = _deploy_lifecycle_model(model_helper, e2e_config, lifecycle_models)
        previous_ids = {
            instance["id"]
            for instance in _running_instances(gpustack_client, model["id"])
        }
        assert previous_ids

        with allure.step("Restart the running model"):
            _restart_model(gpustack_client, model)

        with allure.step("Verify replacement instances become ready and serve"):
            _wait_for_restart_recovery(
                gpustack_client,
                model,
                previous_ids,
                replicas=1,
                timeout=e2e_config.models.deploy_timeout,
            )

    @allure.title("Successive restart requests eventually converge")
    def test_successive_restarts_recover(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        lifecycle_models,
    ):
        model = _deploy_lifecycle_model(model_helper, e2e_config, lifecycle_models)
        previous_ids = {
            instance["id"]
            for instance in _running_instances(gpustack_client, model["id"])
        }

        with allure.step("Issue two restart requests in succession"):
            first = gpustack_client.restart_model(model["id"])
            assert first["restarted"] is True
            second = {"status_code": None, "body": None}
            try:
                echoed = gpustack_client.restart_model(model["id"])
            except GPUStackClientError as e:
                assert e.status_code == 409, e.response.text
                second["status_code"] = 409
                second["body"] = e.response.text
            else:
                assert echoed["restarted"] is True
                second.update(echoed)
            attach_evidence(
                f"Successive restart requests (model id={model['id']})",
                [
                    "Outcome: two back-to-back restart requests were both "
                    "handled without failing the run.",
                    f"first request: restarted={first['restarted']}, "
                    f"phase={first['phase']!r}.",
                    "second request: "
                    + (
                        "rejected with 409 while the first restart is still "
                        "in flight — the server refuses a concurrent restart"
                        if second["status_code"] == 409
                        else f"accepted again (restarted="
                        f"{second.get('restarted')}, phase="
                        f"{second.get('phase')!r}) — the server coalesces "
                        "or re-issues the restart"
                    )
                    + "; either answer conforms, and the recovery wait below "
                    "proves the model still converges.",
                ],
                {"first": first, "second": second},
            )

        with allure.step("Verify the model recovers and serves"):
            _wait_for_restart_recovery(
                gpustack_client,
                model,
                previous_ids,
                replicas=1,
                timeout=e2e_config.models.deploy_timeout,
            )

    @allure.title("A replica update during restart converges to the requested spec")
    def test_update_replicas_during_restart(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        lifecycle_models,
    ):
        model = _deploy_lifecycle_model(model_helper, e2e_config, lifecycle_models)
        previous_ids = {
            instance["id"]
            for instance in _running_instances(gpustack_client, model["id"])
        }

        with allure.step("Restart and immediately scale to two replicas"):
            _restart_model(gpustack_client, model)
            updated = gpustack_client.update_model(model["id"], replicas=2)
            assert updated["replicas"] == 2
            attach_evidence(
                f"Replicas scaled to two during the restart window "
                f"(model id={model['id']})",
                [
                    f"Outcome: PUT /v2/models/{model['id']} with replicas=2, "
                    "issued while the restart replacement instances are still "
                    f"converging, echoed replicas={updated['replicas']} "
                    "(ready_replicas="
                    f"{updated.get('ready_replicas')} at answer time).",
                    "The recovery wait below requires two fresh instances, "
                    "ready_replicas=2 and a served completion, which proves "
                    "the spec change was applied rather than lost in the "
                    "restart.",
                ],
                {
                    "requested": {"replicas": 2},
                    "echoed": {
                        "replicas": updated.get("replicas"),
                        "ready_replicas": updated.get("ready_replicas"),
                    },
                },
            )

        with allure.step("Verify two replacement instances become ready and serve"):
            _wait_for_restart_recovery(
                gpustack_client,
                model,
                previous_ids,
                replicas=2,
                timeout=e2e_config.models.deploy_timeout,
            )

    @allure.title("A second replica converges on the same worker")
    def test_second_replica_on_same_worker(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        lifecycle_models,
    ):
        worker = wait_for_any_worker_ready(gpustack_client)
        worker_label = (worker.get("labels") or {}).get("worker-name", worker["name"])
        model = _deploy_lifecycle_model(
            model_helper,
            e2e_config,
            lifecycle_models,
            worker_selector={"worker-name": worker_label},
        )
        initial = _running_instances(gpustack_client, model["id"])
        assert len(initial) == 1
        worker_id = initial[0]["worker_id"]
        claim = initial[0].get("computed_resource_claim") or {}
        vram = claim.get("vram") or {}
        attach_evidence(
            f"First replica running (model id={model['id']})",
            [
                "Outcome: exactly one running instance, pinned to worker "
                f"{worker_label!r} through the deploy's worker_selector.",
                f"instance id={initial[0]['id']} on worker_id={worker_id}; "
                f"computed VRAM claim: {vram} ({{gpu: bytes}}).",
            ],
            {
                "instance_id": initial[0]["id"],
                "worker_id": worker_id,
                "computed_resource_claim_vram": vram,
            },
        )
        if len(vram) != 1:
            attach_evidence(
                f"Skipped: unusable resource-claim shape (model id={model['id']})",
                [
                    "Skip reason: the replica's computed VRAM claim covers "
                    f"{len(vram)} GPU(s) instead of one; the fit check below "
                    "compares a single-GPU claim against one device's free "
                    "memory and cannot run on this shape.",
                ],
                {"computed_resource_claim_vram": vram},
            )
            pytest.skip("The replica does not expose a single-GPU resource claim")
        required_vram = next(iter(vram.values()))

        current_worker = gpustack_client.get_worker(worker_id)
        devices = []
        fits_second_replica = False
        for device in current_worker.get("status", {}).get("gpu_devices", []):
            memory = device.get("memory") or {}
            total = memory.get("total") or 0
            allocated = memory.get("allocated") or 0
            free = total - allocated
            devices.append(
                {
                    "name": device.get("name"),
                    "total": total,
                    "allocated": allocated,
                    "free": free,
                    "free_after_second_replica": free - required_vram,
                }
            )
            if total - allocated >= required_vram:
                fits_second_replica = True
        attach_evidence(
            f"Second-replica capacity check (worker id={worker_id})",
            [
                "Outcome: "
                + (
                    "at least one device on the worker has enough free VRAM "
                    "for a second replica of this model."
                    if fits_second_replica
                    else "no device on the worker can fit a second replica — "
                    "the test is skipped, this is an environment capacity "
                    "limit, not a scheduling defect."
                ),
                f"required per replica: {required_vram} bytes (from the "
                "computed claim); per device below, free = total - "
                "allocated, and free_after_second_replica is what remains "
                "once a second replica lands on that device.",
            ],
            {"required_vram_bytes": required_vram, "devices": devices},
        )
        if not fits_second_replica:
            pytest.skip("The worker cannot fit a second replica")

        with allure.step("Scale to two replicas on the same worker"):
            model_helper.scale_model(model["id"], replicas=2, wait=False)
            observed = {}

            def scaled() -> bool:
                current = gpustack_client.get_model(model["id"])
                running = _running_instances(gpustack_client, model["id"])
                observed["model"] = {
                    key: current.get(key) for key in ("replicas", "ready_replicas")
                }
                observed["running_instances"] = [
                    {"id": instance["id"], "worker_id": instance["worker_id"]}
                    for instance in running
                ]
                return (
                    current.get("ready_replicas") == 2
                    and len(running) == 2
                    and all(instance["worker_id"] == worker_id for instance in running)
                )

            wait_for_condition(
                scaled,
                timeout=e2e_config.models.deploy_timeout,
                interval=5,
                description="two replicas running on the same worker",
            )
            serving = wait_for_model_serving(
                gpustack_client,
                model["name"],
                timeout=180,
                interval=5,
                max_tokens=20,
            )
            attach_evidence(
                f"Two replicas converged on one worker (model id={model['id']})",
                [
                    "Outcome: both replicas run on worker_id="
                    f"{worker_id} and the model serves — the scheduler "
                    "co-located the second replica because the selector "
                    "pins the model to this worker.",
                    f"instances: {observed['running_instances']} — running "
                    "count 2 with ready_replicas="
                    f"{observed['model']['ready_replicas']} and both "
                    "worker_ids equal, as asserted by the wait above.",
                    "serving probe: POST /v1/chat/completions (max_tokens=20) "
                    "returned finish_reason="
                    f"{serving.get('choices', [{}])[0].get('finish_reason')!r}; "
                    "the full response is in the raw data.",
                ],
                {
                    "model": observed["model"],
                    "instances": observed["running_instances"],
                    "serving_response": serving,
                },
            )

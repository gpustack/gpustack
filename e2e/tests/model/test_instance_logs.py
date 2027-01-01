import logging
import re
import uuid

import allure
import pytest

from e2e.utils.attach import attach_evidence, attach_json
from e2e.utils.backends import resolve_backend_version
from e2e.utils.client import GPUStackClient
from e2e.utils.config import E2EConfig
from e2e.utils.models import ModelHelper, model_name
from e2e.utils.wait import wait_for_model_ready

pytestmark = [
    pytest.mark.regression,
    pytest.mark.vllm,
]

logger = logging.getLogger(__name__)


@allure.feature("Model instance logs")
class TestInstanceLogs:
    @allure.title("Discover and read a current log source")
    def test_discover_and_read_current_log_source(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        cleanup_models,
    ):
        with allure.step("Deploy an isolated model for log verification"):
            name = model_name(e2e_config, f"e2e-instance-logs-{uuid.uuid4().hex[:8]}")
            model = model_helper.deploy_model(
                repo_id=e2e_config.models.default_model,
                source=e2e_config.models.source,
                name=name,
                backend="vLLM",
                backend_version=resolve_backend_version(e2e_config, "vLLM"),
                replicas=1,
                wait=False,
            )
            cleanup_models.append(model["id"])
            model = wait_for_model_ready(
                gpustack_client,
                model["id"],
                timeout=e2e_config.models.deploy_timeout,
            )
            attach_evidence(
                f"Model deployed for log verification (model id={model['id']})",
                [
                    "Outcome: the isolated model became ready "
                    f"({model.get('ready_replicas')}/{model.get('replicas')} "
                    "replicas) — its instance's log options are probed next.",
                    f"deploy request: repo {e2e_config.models.default_model!r} "
                    "on backend vLLM "
                    f"{resolve_backend_version(e2e_config, 'vLLM')!r}.",
                ],
                {
                    "id": model["id"],
                    "name": name,
                    "replicas": model.get("replicas"),
                    "ready_replicas": model.get("ready_replicas"),
                },
            )

        with allure.step("Find a running instance"):
            instances = gpustack_client.list_model_instances(model_id=model["id"]).get(
                "items", []
            )
            instance = next(
                item for item in instances if item.get("state") == "running"
            )
            attach_evidence(
                f"Running instance selected (model id={model['id']})",
                [
                    f"Outcome: instance {instance['id']} "
                    f"({instance.get('name')}) is running on worker "
                    f"{instance.get('worker_id')} with restart_count="
                    f"{instance.get('restart_count', 0)} — the log options "
                    "below are discovered for this instance, and the "
                    "selected source must match this restart generation.",
                ],
                {
                    "id": instance["id"],
                    "name": instance.get("name"),
                    "state": instance.get("state"),
                    "worker_id": instance.get("worker_id"),
                    "restart_count": instance.get("restart_count", 0),
                },
            )

        with allure.step("Discover available sources in the current restart"):
            options = gpustack_client.get_model_instance_log_options(instance["id"])
            assert options["main_worker_id"] == instance["worker_id"]
            attach_json(options, f"Log options echo (instance {instance['id']})")
            candidates = []
            for worker in options.get("workers", []):
                for restart in worker.get("restarts", []):
                    if restart.get("previous"):
                        continue
                    for source in restart.get("sources", []):
                        if source.get("available"):
                            candidates.append((worker, source))

            assert candidates, "No available log source in the current restart"
            worker, source = next(
                (item for item in candidates if item[1].get("kind") == "workload"),
                candidates[0],
            )
            assert source["id"]
            assert source["kind"]
            assert source["label"]
            assert source["worker_id"] == worker["worker_id"]
            assert source["restart_count"] == instance.get("restart_count", 0)
            assert source["previous"] is False
            attach_evidence(
                f"Log source selected (instance {instance['id']})",
                [
                    f"Outcome: {len(candidates)} available source(s) in the "
                    f"current restart across {len(options.get('workers', []))} "
                    "worker section(s); the selected source passed every "
                    "identity check below.",
                    f"main_worker_id={options['main_worker_id']} equals the "
                    f"instance's worker_id={instance['worker_id']} — the "
                    "options belong to this instance's worker.",
                    f"selected: kind={source['kind']!r}, id={source['id']!r}, "
                    f"label={source['label']!r} on worker "
                    f"{worker['worker_id']} — a 'workload' source (the "
                    "engine container's own logs) is preferred; the first "
                    "available source is the fallback when none is a "
                    "workload.",
                    f"identity checks: worker_id={source['worker_id']} "
                    f"matches the section's worker, restart_count="
                    f"{source['restart_count']} equals the instance's "
                    f"({instance.get('restart_count', 0)}), "
                    f"previous={source['previous']} — the current restart, "
                    "not a terminated one; id, kind and label are present.",
                ],
                {
                    "candidates": [
                        {
                            "worker_id": w["worker_id"],
                            "kind": s.get("kind"),
                            "id": s.get("id"),
                            "label": s.get("label"),
                        }
                        for w, s in candidates
                    ],
                    "selected": {
                        "worker_id": source["worker_id"],
                        "kind": source["kind"],
                        "id": source["id"],
                        "label": source["label"],
                        "restart_count": source["restart_count"],
                        "previous": source["previous"],
                    },
                },
            )

        with allure.step("Read the selected log source"):
            request = {
                "instance_id": instance["id"],
                "worker_id": worker["worker_id"],
                "source": source["id"],
                "tail": 5,
            }
            logs = gpustack_client.get_model_instance_logs(
                instance["id"],
                worker_id=worker["worker_id"],
                source=source["id"],
                tail=5,
            )
            assert logs.strip()
            assert "Log source is unavailable" not in logs
            lines = logs.splitlines()
            attach_evidence(
                f"Logs read from the selected source (instance {instance['id']})",
                [
                    f"Outcome: GET /v2/model-instances/{instance['id']}/logs "
                    "with the "
                    "selected worker_id/source and tail=5 returned "
                    f"{len(lines)} non-empty log line(s) and the text does "
                    "not contain the 'Log source is unavailable' marker — "
                    "the source really streams the engine's logs.",
                    "The requested parameters are in the raw data; the log "
                    "text itself is attached separately so line breaks stay "
                    "readable.",
                ],
                request,
            )
            allure.attach(
                logs,
                name=f"Log tail (instance {instance['id']})",
                attachment_type=allure.attachment_type.TEXT,
            )

    @allure.title("Serve logs report the effective shm_size")
    def test_serve_logs_report_effective_shm_size(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        cleanup_models,
    ):
        """The engine's /dev/shm sizing is user-visible in serve logs.

        The worker sizes the shared-memory mount for the engine at deploy
        time (ref #6990); the effective value lands in the instance's
        serve log, which is where a user confirms the default (half of
        allocatable RAM / memory limit) or an explicit
        GPUSTACK_MODEL_RUNTIME_SHM_SIZE_GIB override was applied.
        """
        with allure.step("Deploy an isolated model to capture serve logs"):
            name = model_name(e2e_config, f"e2e-shm-size-{uuid.uuid4().hex[:8]}")
            model = model_helper.deploy_model(
                repo_id=e2e_config.models.default_model,
                source=e2e_config.models.source,
                name=name,
                backend="vLLM",
                backend_version=resolve_backend_version(e2e_config, "vLLM"),
                replicas=1,
                wait=True,
            )
            cleanup_models.append(model["id"])

            instances = gpustack_client.list_model_instances(model_id=model["id"]).get(
                "items", []
            )
            instance = next(
                item for item in instances if item.get("state") == "running"
            )

        with allure.step("Serve logs state the effective shm size"):
            logs = gpustack_client.get_model_instance_logs(instance["id"], tail=1000)
            attach_json(
                {"instance": instance["name"], "log_lines": len(logs.splitlines())},
                f"Serve log sampled for shm_size (instance {instance['id']})",
            )
            match = re.search(
                r"shm[ _-]?size[^\n]*?(\d+(?:\.\d+)?)\s*GiB", logs, re.IGNORECASE
            )
            assert match, (
                "No effective shm_size line found in the instance serve "
                f"logs of {instance['name']} — the sizing decision is not "
                "user-visible"
            )
            logger.info(
                f"Effective shm_size for {instance['name']}: {match.group(1)} GiB"
            )
            assert float(match.group(1)) > 0

    @allure.title("Log download matches the read endpoint byte for byte")
    def test_log_download_matches_read_endpoint(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        cleanup_models,
    ):
        """The download endpoint serves the same bytes the read endpoint shows.

        The serving log is append-only, so the download is bracketed by
        two full reads: it must contain the first read verbatim and be
        contained by the second — byte equality at a moment in time,
        tolerant of lines appended while the three requests run.
        """
        with allure.step("Deploy an isolated model for download verification"):
            name = model_name(e2e_config, f"e2e-log-dl-{uuid.uuid4().hex[:8]}")
            model = model_helper.deploy_model(
                repo_id=e2e_config.models.default_model,
                source=e2e_config.models.source,
                name=name,
                backend="vLLM",
                backend_version=resolve_backend_version(e2e_config, "vLLM"),
                replicas=1,
                wait=True,
            )
            cleanup_models.append(model["id"])
            instances = gpustack_client.list_model_instances(model_id=model["id"]).get(
                "items", []
            )
            instance = next(
                item for item in instances if item.get("state") == "running"
            )

        with allure.step("Whole-instance download answers a file shape"):
            response = gpustack_client.download_model_instance_logs(instance["id"])
            content_type = response.headers.get("content-type", "")
            assert content_type.startswith(("text/plain", "application/zip")), (
                f"Whole-instance download answered an unexpected "
                f"content type: {content_type}"
            )
            attach_json(
                {
                    "content_type": content_type,
                    "bytes": len(response.content),
                    "content_disposition": response.headers.get("content-disposition"),
                },
                f"Whole-instance download shape (instance {instance['id']})",
            )

        with allure.step("Select the workload log source"):
            options = gpustack_client.get_model_instance_log_options(instance["id"])
            candidates = []
            for worker in options.get("workers", []):
                for restart in worker.get("restarts", []):
                    if restart.get("previous"):
                        continue
                    for source in restart.get("sources", []):
                        if source.get("available"):
                            candidates.append((worker, source))
            assert candidates, "No available log source in the current restart"
            worker, source = next(
                (item for item in candidates if item[1].get("kind") == "workload"),
                candidates[0],
            )

        with allure.step("Download the source bracketed by two full reads"):
            read_before = gpustack_client.get_model_instance_logs(
                instance["id"],
                worker_id=worker["worker_id"],
                source=source["id"],
                tail=-1,
            )
            response = gpustack_client.download_model_instance_logs(
                instance["id"],
                worker_id=worker["worker_id"],
                source=source["id"],
            )
            content_type = response.headers.get("content-type", "")
            assert content_type.startswith("text/plain"), (
                f"A source-selected download must be one plain-text "
                f"stream, got: {content_type}"
            )
            downloaded = response.text
            read_after = gpustack_client.get_model_instance_logs(
                instance["id"],
                worker_id=worker["worker_id"],
                source=source["id"],
                tail=-1,
            )

        with allure.step("Downloaded bytes match the reads"):
            attach_json(
                {
                    "read_before_bytes": len(read_before),
                    "downloaded_bytes": len(downloaded),
                    "read_after_bytes": len(read_after),
                },
                f"Read/download sizes (instance {instance['id']})",
            )
            assert read_before, "The full read before the download is empty"
            assert downloaded.startswith(read_before), (
                "The download does not start with the bytes read just "
                "before it — the two endpoints disagree about the log "
                "content"
            )
            assert read_after.startswith(downloaded), (
                "The full read after the download does not start with the "
                "downloaded bytes — the download is not a consistent "
                "snapshot of the log"
            )

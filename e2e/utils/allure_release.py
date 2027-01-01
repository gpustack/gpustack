"""Allure summary output for runner release validation."""

import hashlib
import json
import time
import uuid

from allure_commons.logger import AllureFileLogger
from allure_commons.model2 import (
    Attachment,
    Label,
    Parameter,
    Status,
    StatusDetails,
    TestResult,
)

from .release_report import ReleaseStatus

_ALLURE_STATUSES = {
    ReleaseStatus.PASS.value: Status.PASSED,
    ReleaseStatus.FAIL.value: Status.FAILED,
    ReleaseStatus.UNSUPPORTED.value: Status.BROKEN,
    ReleaseStatus.NO_RUNNER.value: Status.BROKEN,
    ReleaseStatus.NO_HARDWARE.value: Status.BROKEN,
    ReleaseStatus.INCONCLUSIVE.value: Status.BROKEN,
}


def _history_id(target_id: str, manifest: dict) -> str:
    case_ids = sorted(target["case_id"] for target in manifest["selection"]["targets"])
    identity = json.dumps(
        {"target_id": target_id, "case_ids": case_ids},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def write_release_summary(alluredir: str, target_id: str, manifest: dict) -> None:
    summary = manifest["summary"]
    release_status = summary["status"]
    target = manifest["target"]
    run_id = target.get("run_id", "")
    reasons = summary.get("reasons") or summary.get("trust_errors") or []
    message = "; ".join(reasons) or f"Release validation {release_status}"
    history_id = _history_id(target_id, manifest)
    result_uuid = str(uuid.uuid4())
    attachment_source = f"{uuid.uuid4()}-attachment.json"
    timestamp = int(time.time() * 1000)

    logger = AllureFileLogger(alluredir)
    logger.report_attached_data(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        attachment_source,
    )
    result = TestResult(
        name=f"Runner Release Validation: {target_id}",
        status=_ALLURE_STATUSES[release_status],
        statusDetails=StatusDetails(message=message),
        stage="finished",
        description=f"Release validation summary for run {run_id}",
        attachments=[
            Attachment(
                name="run-manifest.json",
                source=attachment_source,
                type="application/json",
            )
        ],
        parameters=[
            Parameter(name="run_id", value=run_id),
            Parameter(name="target_id", value=target_id),
            Parameter(name="release_status", value=release_status),
            Parameter(name="trusted", value=str(summary["trusted"]).lower()),
        ],
        start=timestamp,
        stop=timestamp,
        uuid=result_uuid,
        historyId=history_id,
        testCaseId=history_id,
        fullName=f"e2e.release.{history_id}",
        labels=[
            Label(name="epic", value="GPUStack Release Regression"),
            Label(name="feature", value="Runner Release Validation"),
            Label(name="story", value="Release Validation Summary"),
        ],
    )
    logger.report_result(result)

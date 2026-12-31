"""Detector check: the soak observers report an injected hang and crash.

Test Case 28: stop and then kill the processes of a scratch replica and
check that the soak observer reports both, that the evidence collector
captures them and that the replica recovers
    -> TestDetectorCheck.test_injected_hang_and_crash_are_reported

The engine soak runs the same check first, as its verdict is read by
these detectors. It needs Docker on the host under test.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import allure
import pytest

from e2e.utils.backends import resolve_backend_version
from e2e.utils.config import E2EConfig
from e2e.utils.detector_check import run_detector_check
from e2e.utils.docker import DockerManager
from e2e.utils.models import ModelHelper, model_name

logger = logging.getLogger(__name__)


@pytest.mark.stability
@pytest.mark.slow
@pytest.mark.nvidia
@pytest.mark.vllm
@allure.feature("Stability")
@allure.story("Detector check")
class TestDetectorCheck:
    """Fault injection that shows whether the soak detectors report a
    fault."""

    @allure.title("Injected hang and crash are reported and recovered from")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_injected_hang_and_crash_are_reported(
        self,
        gpustack_client,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        soak_docker: Optional[DockerManager],
    ):
        """The observer reports a hung replica and a crashed one, the
        evidence of both is captured, and the replica serves again."""
        if e2e_config.soak.deployment.mode == "existing":
            pytest.skip("Fault injection needs a managed scratch deployment")
        if soak_docker is None:
            pytest.skip("Fault injection needs Docker on the host under test")
        version = resolve_backend_version(e2e_config, "vLLM")
        name = model_name(e2e_config, "e2e-detector-check")
        out_dir = Path(e2e_config.soak.report_dir) / (
            f"{datetime.now():%Y-%m-%d-%H%M%S}-detector-check-vLLM-"
            f"{version or 'default'}"
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Detector check report directory: {out_dir}")
        report = run_detector_check(
            gpustack_client,
            model_helper,
            e2e_config,
            e2e_config.soak,
            soak_docker,
            version,
            name,
            out_dir,
        )
        allure.attach(
            json.dumps(report, indent=2, default=str),
            name="Detector check",
            attachment_type=allure.attachment_type.JSON,
        )
        logger.info(
            f"Detector check passed: hang reported in "
            f"{report['hang']['reported_after_s']}s, crash in "
            f"{report['crash']['reported_after_s']}s (report: {out_dir})"
        )

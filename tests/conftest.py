"""
Ensure the local gpustack package is imported before any installed ones.
"""

import logging
import os
import sys
from unittest.mock import patch

import pytest

# Prepend the repository root to sys.path so that the local gpustack module is used
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

# The app registers a custom TRACE level at startup (gpustack.logging.setup_logging);
# tests don't run that, so ``logger.trace(...)`` calls on the ActiveRecord write path
# (e.g. delete_cache_by_key) would raise AttributeError. Register just the method here
# — it is a no-op at the default level, so it adds no log noise or other side effects.
from gpustack.logging import TRACE_LEVEL, trace  # noqa: E402

logging.addLevelName(TRACE_LEVEL, "TRACE")
if not hasattr(logging.Logger, "trace"):
    logging.Logger.trace = trace


@pytest.fixture
def read_backend_version_configs():
    """Decode stored values through the mapped column without a live database."""
    from sqlalchemy.dialects import sqlite

    from gpustack.schemas.inference_backend import InferenceBackend

    column = InferenceBackend.__table__.c.version_configs
    return column.type.result_processor(sqlite.dialect(), None)


@pytest.fixture(autouse=True)
def _isolate_runtime_deployer_probes():
    """Keep unit tests independent of host Docker, Podman, and kubeconfig state."""
    from gpustack.worker import port_reservations

    # Use a private MonkeyPatch context rather than requesting pytest's shared
    # `monkeypatch` fixture so autouse setup does not reorder `monkeypatch`
    # ahead of function-scoped fixtures in tests.
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv("KUBERNETES_SERVICE_HOST", raising=False)
        mp.setattr(port_reservations, "_kubernetes_deployer_active", False)
        mp.setattr(port_reservations, "_kubernetes_deployer_instance", None)
        mp.setattr(port_reservations.runtime_envs, "GPUSTACK_RUNTIME_DEPLOY", "auto")
        mp.setattr(
            port_reservations.DockerDeployer,
            "is_supported",
            staticmethod(lambda: False),
        )
        mp.setattr(
            port_reservations.KubernetesDeployer,
            "is_supported",
            staticmethod(lambda: False),
        )
        mp.setattr(
            port_reservations.KubernetesDeployer,
            "_get_client",
            staticmethod(lambda **kwargs: None),
        )
        mp.setattr(
            port_reservations.PodmanDeployer,
            "is_supported",
            staticmethod(lambda: False),
        )
        yield


@pytest.fixture(autouse=True)
def _disable_live_remote_safetensors_probes():
    """Prevent selector tests from making live HuggingFace/ModelScope HTTP calls."""
    from gpustack.schemas.models import SourceEnum
    from gpustack.utils.hub import read_local_safetensors_tensors

    def _local_only_read(
        model, marker=None, token=None, *, pattern=None, require_index=False
    ):
        if model.source == SourceEnum.LOCAL_PATH:
            return read_local_safetensors_tensors(
                model.local_path or "",
                marker=marker,
                pattern=pattern,
                require_index=require_index,
            )
        return None

    with patch(
        "gpustack.policies.lookup_table.read_safetensors_tensors",
        side_effect=_local_only_read,
    ):
        yield

import pytest

from gpustack.schemas.inference_backend import InferenceBackend, VersionConfigDict
from gpustack.schemas.models import BackendSourceEnum


def test_legacy_community_runtime_uses_latest_config_when_a_version_disappears(caplog):
    backend = InferenceBackend(
        backend_name="Community Engine",
        backend_source=BackendSourceEnum.COMMUNITY,
        default_version="1.0.0",
        version_configs=VersionConfigDict(
            root={
                "1.0.0": {"image_name": "example:1.0.0"},
                "2.0.0": {
                    "image_name": "example:2.0.0",
                    "run_command": "serve",
                    "entrypoint": "python -m engine",
                    "env": {"BACKEND_VERSION": "2.0.0"},
                },
            }
        ),
    )

    with caplog.at_level("WARNING"):
        assert backend.get_run_command("removed") == "serve"
        assert backend.get_image_name("removed") == ("example:2.0.0", "2.0.0")
        assert backend.get_container_entrypoint("removed") == ["python", "-m", "engine"]
        assert backend.get_backend_env("removed") == {"BACKEND_VERSION": "2.0.0"}

    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert warnings
    assert any(
        "Community Engine" in r.message
        and "removed" in r.message
        and "2.0.0" in r.message
        for r in warnings
    )
    assert backend.get_image_name("") == ("example:1.0.0", "1.0.0")
    with pytest.raises(KeyError, match="removed"):
        backend.get_version_config("removed")

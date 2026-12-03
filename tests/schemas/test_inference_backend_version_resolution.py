import pytest

from gpustack.schemas.inference_backend import InferenceBackend, VersionConfigDict
from gpustack.schemas.models import BackendSourceEnum


def test_legacy_community_runtime_uses_latest_config_when_a_version_disappears():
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

    assert backend.get_run_command("removed") == "serve"
    assert backend.get_image_name("removed") == ("example:2.0.0", "2.0.0")
    assert backend.get_container_entrypoint("removed") == ["python", "-m", "engine"]
    assert backend.get_backend_env("removed") == {"BACKEND_VERSION": "2.0.0"}
    assert backend.get_image_name("") == ("example:1.0.0", "1.0.0")
    with pytest.raises(KeyError, match="removed"):
        backend.get_version_config("removed")


@pytest.mark.parametrize(
    "role_config",
    [
        {"pd_router": {"compatible_with": "vLLM Router", "upstream_version": "0.1.18"}},
        {"kv_conductor": {"platform": "linux/arm64"}},
    ],
)
def test_role_backend_runtime_preserves_explicit_version_pins(role_config):
    backend = InferenceBackend(
        backend_name="Role Backend",
        default_env={"SHARED": "on"},
        version_configs=VersionConfigDict(
            root={
                "new": {
                    "image_name": "example:new",
                    "run_command": "serve",
                    "entrypoint": "python -m role",
                    "env": {"VERSION_ONLY": "new"},
                    **role_config,
                },
            }
        ),
    )

    with pytest.raises(KeyError, match="removed"):
        backend.get_run_command("removed")
    assert backend.get_image_name("removed") == ("", "")
    assert backend.get_container_entrypoint("removed") is None
    assert backend.get_backend_env("removed") == {"SHARED": "on"}

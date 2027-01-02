import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = REPO_ROOT / "pack" / "Dockerfile"


def test_the_image_excludes_mig_declarations_from_mirroring():
    # Mirrored deployment copies the worker container's env into every model
    # pod it deploys. NVIDIA_MIG_CONFIG_DEVICES and NVIDIA_MIG_MONITOR_DEVICES
    # (declared for the worker's MIG visibility) are only legal in a
    # privileged container: the NVIDIA runtime's CDI modifier rejects a
    # non-privileged model pod carrying them. The image must name both in the
    # mirrored-environment ignore list, with ";" — the separator the runtime
    # parses this variable with.
    content = DOCKERFILE.read_text(encoding="utf-8")
    match = re.search(
        r'GPUSTACK_RUNTIME_DEPLOY_MIRRORED_DEPLOYMENT_IGNORE_ENVIRONMENTS="([^"]*)"',
        content,
    )
    assert match is not None
    ignored = match.group(1).split(";")
    assert "NVIDIA_MIG_CONFIG_DEVICES" in ignored
    assert "NVIDIA_MIG_MONITOR_DEVICES" in ignored


def test_the_image_installs_the_locked_dependency_versions():
    # The wheel declares lower bounds only, and "uv pip install" does not read
    # uv.lock. Without the exported constraints the image gets the newest
    # releases at build time, which CI has never run against.
    content = DOCKERFILE.read_text(encoding="utf-8").replace("\\\n", " ")
    commands = [line.split() for line in content.splitlines()]
    exports = [c for c in commands if c[:2] == ["uv", "export"]]
    installs = [
        c
        for c in commands
        if c[:3] == ["uv", "pip", "install"] and "/workspace/gpustack/dist/*.whl" in c
    ]

    assert len(exports) == 1
    assert len(installs) == 1
    assert "--frozen" in exports[0]
    exported = exports[0][exports[0].index("--output-file") + 1]
    assert installs[0][installs[0].index("--constraint") + 1] == exported
    assert commands.index(exports[0]) < commands.index(installs[0])

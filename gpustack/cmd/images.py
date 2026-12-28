import argparse

from gpustack import __benchmark_runner_version__, __operator_version__

from gpustack_runtime.cmds import (
    CopyImagesSubCommand,
    ListImagesSubCommand,
    SaveImagesSubCommand,
    LoadImagesSubCommand,
    PlatformedImage,
    append_images,
)

from gpustack.config.config import get_image_name
from gpustack.extension import iter_plugin_classes, Plugin
from gpustack.utils.envs import get_gpustack_env

# The higress version should be sync with HIGRESS_VERSION in pack/Dockerfile.
higress_version = "2.2.8"

# Keep in sync with ALLOY_VERSION / TEMPO_VERSION in pack/Dockerfile and
# charts/gpustack-chart/templates/{alloy,tempo}.yaml.
alloy_version = "v1.22.0"
tempo_version = "2.10.10"

ssh_server_version = "v1.4.0"
kueue_version = "v0.18.11"
node_feature_discovery_version = "v0.19.0-gpustack1"
csi_nfs_driver_version = "v4.13.4"
csi_s3_driver_version = "v0.43.7"
csi_provisioner_version = "v6.3.0"
csi_resizer_version = "v2.2.0"
csi_snapshotter_version = "v8.6.0"
csi_livenessprobe_version = "v2.19.0"
csi_node_driver_registrar_version = "v2.17.0"
topograph_version = "v1.0.0"
mooncake_version = "0.3.14-cpu"
model_transfer_version = "v0.1.2"
modelexpress_server_version = "v0.9.0"
llm_router_version = "v0.6.4"
envoy_version = "distroless-v1.33.2"
llm_d_router_disagg_sidecar_version = "v1.1.0"
python_version = "3.12-alpine"

# Append images used by GPUStack here. The GPUStack image itself is appended
# from _append_self_image() instead, since it cannot be resolved at import time.
append_images(
    f"gpustack/benchmark-runner:{__benchmark_runner_version__}",
    f"gpustack/mirrored-higress-higress:{higress_version}",
    f"gpustack/mirrored-higress-pilot:{higress_version}",
    f"gpustack/mirrored-higress-gateway:{higress_version}",
    f"gpustack/mirrored-alloy:{alloy_version}",
    f"gpustack/mirrored-tempo:{tempo_version}",
    # GPUStack Operator and its workload dependencies.
    # Includes SSH instances, Kueue, node discovery, and CSI storage.
    # Optional workloads use Topograph, Mooncake, model delivery, routers,
    # and the Python downloader.
    f"gpustack/gpustack-operator:{__operator_version__}",
    f"gpustack/ssh-server:{ssh_server_version}",
    f"gpustack/mirrored-kueue:{kueue_version}",
    f"gpustack/mirrored-node-feature-discovery:{node_feature_discovery_version}",
    f"gpustack/mirrored-csi-nfs-driver:{csi_nfs_driver_version}",
    f"gpustack/mirrored-csi-s3-driver:{csi_s3_driver_version}",
    f"gpustack/mirrored-csi-provisioner:{csi_provisioner_version}",
    f"gpustack/mirrored-csi-resizer:{csi_resizer_version}",
    f"gpustack/mirrored-csi-snapshotter:{csi_snapshotter_version}",
    f"gpustack/mirrored-csi-livenessprobe:{csi_livenessprobe_version}",
    f"gpustack/mirrored-csi-node-driver-registrar:{csi_node_driver_registrar_version}",
    f"gpustack/mirrored-nvidia-topograph:{topograph_version}",
    f"gpustack/mirrored-mooncake:{mooncake_version}",
    f"gpustack/model-transfer:{model_transfer_version}-cuda12.9",
    f"gpustack/model-transfer:{model_transfer_version}-rocm7.2",
    f"gpustack/model-transfer:{model_transfer_version}-cann9.3-a5",
    f"gpustack/mirrored-modelexpress-server:{modelexpress_server_version}",
    f"gpustack/llm-router:{llm_router_version}",
    f"gpustack/mirrored-envoy:{envoy_version}",
    f"gpustack/mirrored-llm-d-router-disagg-sidecar:{llm_d_router_disagg_sidecar_version}",
    f"gpustack/mirrored-python:{python_version}",
)


def _append_self_image():
    # Resolved through get_image_name(), the helper that also names the image
    # workers pull: repository from GPUSTACK_IMAGE_REPO -- where the
    # --image-repo default comes from, and the only seam this command has,
    # running as its own process with no server config to read -- and version
    # from resolve_version_info(). Deferred until the images subcommand is
    # wired because plugins are loaded by then: a repackaged distribution
    # reports its own version and ships its own repository, and the baked-in
    # __version__ names an image that was never published for it.
    #
    # An image name override stays out: it is a full reference that may carry
    # its own registry, while save-images / copy-images prefix every listed
    # name with --source, which would build docker.io/quay.io/gpustack/...
    append_images(
        get_image_name(
            image_name_override=None,
            image_repo=get_gpustack_env("IMAGE_REPO") or "gpustack/gpustack",
        )
    )


def _append_plugin_images():
    # Deferred until the images subcommand is wired so a misbehaving plugin
    # can't crash unrelated CLI entry points (start, --help, version).
    for name, plugin_cls in iter_plugin_classes():
        if not (isinstance(plugin_cls, type) and issubclass(plugin_cls, Plugin)):
            continue
        try:
            append_images(*plugin_cls.extra_image_list())
        except Exception as e:
            raise RuntimeError(
                f"Failed to append images from plugin '{name}': {e}"
            ) from e


def _add_platformed_image(
    platforms_by_image: dict[str, list[str]], image: str, *platforms: str
) -> None:
    name = image.removeprefix("docker.io/")
    entry = platforms_by_image.setdefault(name, [])
    for platform in platforms:
        if platform not in entry:
            entry.append(platform)


def _pd_router_images() -> list[PlatformedImage]:
    """Collect PD CPU router images without requiring database initialization."""
    from gpustack.schemas.role_images import embedded_role_images
    from gpustack.utils.motor_kv_conductor import MOTOR_IMAGE, MOTOR_IMAGE_PLATFORM
    from gpustack.utils.pd_router_launch import (
        LEGACY_NATIVE_VLLM_ROUTER_IMAGE,
        NATIVE_VLLM_ROUTER_AMD64_IMAGE,
    )

    platforms_by_image: dict[str, list[str]] = {}
    catalog = embedded_role_images()
    if catalog is not None:
        active = [img for img in catalog.images if not img.deprecated]
        for role_image in active:
            _add_platformed_image(
                platforms_by_image, role_image.image, role_image.platform
            )
        motor_programs = {"MindIE-Motor", "KV Conductor"}
        if not any(
            program.name in motor_programs for img in active for program in img.programs
        ):
            _add_platformed_image(platforms_by_image, MOTOR_IMAGE, MOTOR_IMAGE_PLATFORM)
    else:
        _add_platformed_image(
            platforms_by_image, NATIVE_VLLM_ROUTER_AMD64_IMAGE, "linux/amd64"
        )
        _add_platformed_image(
            platforms_by_image,
            LEGACY_NATIVE_VLLM_ROUTER_IMAGE,
            "linux/amd64",
            "linux/arm64",
        )
        _add_platformed_image(platforms_by_image, MOTOR_IMAGE, MOTOR_IMAGE_PLATFORM)

    return [
        PlatformedImage(name=name, platforms=platforms)
        for name, platforms in platforms_by_image.items()
    ]


def _append_pd_router_images():
    append_images(*_pd_router_images())


def setup_images_cmd(subparsers: argparse._SubParsersAction):
    _append_self_image()
    _append_pd_router_images()
    _append_plugin_images()
    ListImagesSubCommand.register(subparsers)
    SaveImagesSubCommand.register(subparsers)
    CopyImagesSubCommand.register(subparsers)
    LoadImagesSubCommand.register(subparsers)

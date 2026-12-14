"""Motor release artifact and KV Conductor bindings."""

from ipaddress import IPv4Address, ip_address
from typing import Iterable, Optional

from gpustack.schemas.models import RoleResources
from gpustack.schemas.pd_mode_resolution import PDResolvedRole
from gpustack.schemas.role_images import RoleImageSelection

MOTOR_REPOSITORY = 'gpustack/mirrored-mindie-motor'
UPSTREAM_MOTOR_REPOSITORY = 'swr.cn-south-1.myhuaweicloud.com/ascendhub/mindie-motor'
MOTOR_IMAGE_TAG = '3.3.0b1-vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12'
MOTOR_IMAGE = f'{MOTOR_REPOSITORY}:{MOTOR_IMAGE_TAG}'
UPSTREAM_MOTOR_IMAGE = f'{UPSTREAM_MOTOR_REPOSITORY}:{MOTOR_IMAGE_TAG}'
MOTOR_PROGRAM_VERSION = '3.3.0'
MOTOR_IMAGE_PLATFORM = 'linux/arm64'
MOTOR_ENTRYPOINT = ('python3', '-m', 'motor.coordinator.main')

KV_CONDUCTOR_ROLE = 'kv-conductor'
KV_CONDUCTOR_PROGRAM = 'KV Conductor'
KV_CONDUCTOR_PLATFORM = MOTOR_IMAGE_PLATFORM
KV_CONDUCTOR_CPU = 1
KV_CONDUCTOR_MEMORY = 512 << 20
KV_CONDUCTOR_CPU_ENV = {
    'HOME': '/tmp',
    'TMPDIR': '/tmp',
    'PYTHONDONTWRITEBYTECODE': '1',
    'TORCH_DEVICE_BACKEND_AUTOLOAD': '0',
    'ASCEND_VISIBLE_DEVICES': 'void',
    'NVIDIA_VISIBLE_DEVICES': 'void',
}
KV_CONDUCTOR_BLOCK_SIZE = 128
KV_EVENTS_PORT = 'kv_events'


def is_known_motor_image(image: str) -> bool:
    """Return whether ``image`` names an official MindIE-Motor image tag."""
    return image.removeprefix('docker.io/') in (MOTOR_IMAGE, UPSTREAM_MOTOR_IMAGE)


def kv_conductor_role_plan(selection: RoleImageSelection) -> PDResolvedRole:
    """Use the selected catalogue artifact for the CPU Conductor."""
    image = selection.artifact()
    program = selection.program
    return PDResolvedRole(
        backend='MindIE-Motor',
        backend_version=program.version,
        image_name=image.image_name,
        artifact=image,
        command_source='recipe',
        image_source='role_catalog',
        entrypoint=program.entrypoint,
        health_check_path=program.health_path or '/health',
        resources=RoleResources(cpu=KV_CONDUCTOR_CPU, memory=KV_CONDUCTOR_MEMORY),
        capabilities=list(dict.fromkeys(['kv_index', *(program.capabilities or [])])),
    )


def kv_conductor_host(address: Optional[str]) -> Optional[IPv4Address]:
    """Motor uses a routable IPv4 Worker address for the Conductor."""
    try:
        host = ip_address(address)
    except ValueError:
        return None
    if (
        isinstance(host, IPv4Address)
        and not host.is_unspecified
        and not host.is_loopback
    ):
        return host
    return None


def ready_kv_conductor(instances: Iterable, group_id: Optional[str]):
    """Return the single ready member attached to exactly this generation."""
    if not group_id:
        return None
    ready = [
        member
        for member in instances
        if member.group_id == group_id
        and member.role == KV_CONDUCTOR_ROLE
        and member.state == 'running'
        and member.worker_id
        and type(member.port) is int
        and 0 < member.port <= 65535
        and kv_conductor_host(member.worker_ip)
        and getattr(member, 'draining_since', None) is None
        and getattr(member, 'deleted_at', None) is None
    ]
    return ready[0] if len(ready) == 1 else None


def motor_kv_event_port(instance) -> int:
    """Return the single-rank publisher port reserved for the Prefill."""
    band = (getattr(instance, 'named_ports', None) or {}).get(KV_EVENTS_PORT)
    port = getattr(band, 'base', None)
    if (
        instance.role != 'prefill'
        or type(port) is not int
        or not 0 < port <= 65535
        or band.count != 1
        or port == instance.port
    ):
        raise ValueError('Motor KV affinity requires a reserved Prefill event port')
    return port

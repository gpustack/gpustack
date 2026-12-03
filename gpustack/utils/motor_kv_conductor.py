"""Motor release artifact and KV Conductor bindings."""

from ipaddress import IPv4Address, ip_address
from typing import Iterable, Optional

from gpustack.schemas.models import RoleResources
from gpustack.schemas.pd_mode_resolution import PDImageArtifact, PDResolvedRole

KV_CONDUCTOR_ROLE = 'kv-conductor'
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

MOTOR_REPOSITORY = 'swr.cn-south-1.myhuaweicloud.com/ascendhub/mindie-motor'
MOTOR_IMAGE = f'{MOTOR_REPOSITORY}:3.3.0b1-vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12'
MOTOR_ARM64_MANIFEST = (
    'sha256:31c3153799f2324d58c2260f3e851a3bca95b0d360be518556d72c659d015f66'
)
MOTOR_MANIFEST_IMAGE = f'{MOTOR_REPOSITORY}@{MOTOR_ARM64_MANIFEST}'
MOTOR_IMAGE_INDEX = (
    'sha256:943edb125ff606fb7247d5ba9465740d5d5c1325aae4f6a15f66afdec1074bba'
)


def kv_conductor_role_plan(platform: str) -> PDResolvedRole:
    """Use the platform image with an observed native CPU Conductor."""
    if platform != 'linux/arm64':
        raise ValueError('Verified KV Conductor artifact requires a linux/arm64 Worker')
    image = PDImageArtifact(
        image_name=MOTOR_IMAGE,
        platform=platform,
        manifest_digest=MOTOR_ARM64_MANIFEST,
        index_digest=MOTOR_IMAGE_INDEX,
    )
    return PDResolvedRole(
        backend='KV Conductor',
        backend_version='0.1.0',
        image_name=image.image_name,
        artifact=image,
        command_source='recipe',
        image_source='backend_version',
        entrypoint=['python3', '-m', 'motor.kv_conductor'],
        health_check_path='/health',
        resources=RoleResources(cpu=KV_CONDUCTOR_CPU, memory=KV_CONDUCTOR_MEMORY),
        capabilities=['kv_index'],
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

"""Launch-fenced credentials and native Motor Coordinator settings."""

import hashlib
import hmac
import json
from typing import Optional

from gpustack.schemas.models import Model, PDModeEnum, RoleNameEnum
from gpustack.schemas.motor import MotorConductorEndpoint
from gpustack.utils.motor_kv_conductor import (  # noqa: F401
    MOTOR_ENTRYPOINT,
    MOTOR_IMAGE,
    MOTOR_IMAGE_PLATFORM,
    MOTOR_PROGRAM_VERSION,
)
from gpustack.utils.motor_parameters import MotorTuningArgs

MOTOR_RUN_DIR = "/run/gpustack-motor"
MOTOR_TOKENIZER_DIR = f"{MOTOR_RUN_DIR}/tokenizer"
MOTOR_KV_BLOCK_SIZE = 128
HYBRID_FALLBACK_FEATURE = "hybrid_fallback"


def motor_hybrid_fallback_enabled(model: Model) -> bool:
    """Check whether the model's Motor deployment opts into hybrid inference."""
    from gpustack.server.pd.mode_catalog import pd_mode_for_model

    disaggregation = getattr(model, "disaggregation", None)
    if disaggregation is None or HYBRID_FALLBACK_FEATURE not in (
        disaggregation.features or ()
    ):
        return False

    mode = pd_mode_for_model(model)
    if mode and mode.router and mode.router.adapter == "motor_v1":
        return True

    return (
        getattr(model, "_frozen_pd_mode", None) is None
        and disaggregation.mode == PDModeEnum.VLLM_ASCEND_MOONCAKE
        and disaggregation.topology != "epd"
        and any(
            role.name == RoleNameEnum.ROUTER and role.backend == "MindIE-Motor"
            for role in (model.roles or ())
        )
    )


def launch_fence(instance) -> dict:
    """Identify the sole instance launch and ports authorized for control."""
    return {
        "owner": instance.owner_principal_id,
        "model": instance.model_id,
        "revision": instance.pd_revision_id,
        "group": instance.group_id,
        "router": instance.id,
        "worker": instance.worker_id,
        "restart": instance.restart_count or 0,
        "restart_time": str(instance.last_restart_time),
        "spec": instance.spec_digest,
        "port": instance.port,
        "named_ports": {
            name: band.model_dump()
            for name, band in (instance.named_ports or {}).items()
        },
    }


def management_key(root: str, instance) -> str:
    """Derive the key from the persisted signing root and this launch."""
    if not root:
        raise ValueError("Motor requires the persisted server signing secret")
    message = json.dumps(launch_fence(instance), sort_keys=True, separators=(",", ":"))
    return hmac.new(
        root.encode(), b"motor-management-v1\x00" + message.encode(), hashlib.sha256
    ).hexdigest()


def coordinator_config(
    instance,
    *,
    conductor: Optional[MotorConductorEndpoint] = None,
    tuning: Optional[MotorTuningArgs] = None,
    hybrid_fallback: bool = False,
) -> dict:
    """Produce a non-secret configuration with separate business/control/metrics."""
    named = instance.named_ports or {}
    ports = [instance.port] + [
        getattr(named.get(name), "base", None) for name in ("management", "prometheus")
    ]
    if (
        any(type(port) is not int or not 0 < port <= 65535 for port in ports)
        or len(set(ports)) != 3
    ):
        raise ValueError("Motor requires three distinct platform-assigned ports")
    if any(named[name].count != 1 for name in ("management", "prometheus")):
        raise ValueError("Motor requires single management and prometheus ports")

    tuning = tuning or {}
    scheduler = {
        "prefill_scheduler_type": "kv_cache_affinity" if conductor else "load_balance",
        "decode_scheduler_type": "load_balance",
        "enable_pd_separation_fallback_to_hybrid": bool(hybrid_fallback),
        "kv_conductor_config": {"conductor_service": ""},
    }
    if conductor:
        scheduler["kv_conductor_config"].update(
            conductor_service=str(conductor.host),
            http_server_port=conductor.port,
            engine_type="vLLM",
            model_path=MOTOR_TOKENIZER_DIR,
            block_size=MOTOR_KV_BLOCK_SIZE,
            npu_endpoint="tcp://*:5557",
            query_encoding="msgpack",
            re_register_interval_sec=30,
        )
        if "kv_affinity_hit_rate_threshold" in tuning:
            scheduler["kv_affinity"] = {
                "hit_rate_threshold": tuning["kv_affinity_hit_rate_threshold"]
            }
    return {
        "motor_coordinator_config": {
            "api_config": {
                "coordinator_api_host": "0.0.0.0",
                "coordinator_api_infer_port": ports[0],
                "coordinator_api_mgmt_port": ports[1],
                "coordinator_obs_port": ports[2],
            },
            "inference_workers_config": {
                "num_workers": 1,
                "worker_metaserver_base_port": 0,
            },
            "exception_config": {
                "max_retry": 5,
                "transport_max_retry": 5,
                "retry_delay": 0.2,
                "first_token_timeout": 600,
                "decode_first_token_timeout": 480,
                "infer_timeout": 3600,
                "connect_timeout": 5.0,
                "upstream_error_body_max_bytes": 65536,
                "reschedule_config": {"enable": False},
            },
            "circuit_config": {
                "enable": True,
                "failure_threshold": 3,
                "base_timeout_s": 30.0,
                "max_timeout_s": 300.0,
            },
            "scheduler_config": scheduler,
            "render_config": {"enable": False},
            "standby_config": {"enable_master_standby": False},
            "mgmt_api_key_config": {
                "enable_api_key": True,
                "api_key_file": f"{MOTOR_RUN_DIR}/management.key",
            },
            "port_allocator_config": {"enable": False},
            "logging_config": {
                "log_level": tuning.get("log_level", "INFO"),
                "log_collector_enabled": False,
            },
        }
    }


def motor_mode_spec(mode):
    """Specialize existing Ascend Mooncake engines for native Motor control."""
    from gpustack.schemas.pd_modes import PDMode

    if mode.name != "vllm-ascend-mooncake":
        raise ValueError("The Motor adapter requires vllm-ascend-mooncake")
    router = {
        "protocol": "two_hop",
        "adapter": "motor_v1",
        "image": MOTOR_IMAGE,
        "entrypoint": list(MOTOR_ENTRYPOINT),
        "ports": [
            {"name": "management", "count": 1, "inject_to": "files"},
            {"name": "prometheus", "count": 1, "inject_to": "files"},
        ],
        "peers": {"style": "repeated_flag"},
        "membership_update": "dynamic",
        "membership_api": {
            "add": "POST /instances/refresh",
            "remove": "POST /instances/refresh",
            "probe": "GET /instances",
        },
        "capabilities": {"metrics": True, "models_endpoint": True},
        "health_path": "/v1/models",
        "tunable_args": [
            {
                "flag": "--log-level",
                "default": "INFO",
                "options": ["DEBUG", "INFO", "WARNING", "ERROR"],
            },
        ],
    }
    return PDMode.model_validate({**mode.model_dump(), "router": router})

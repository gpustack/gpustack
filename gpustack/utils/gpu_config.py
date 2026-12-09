"""Helpers for resolving and updating per-GPU control-plane configuration."""

from typing import Any, Dict, Mapping, Optional, Union

from gpustack.schemas.workers import (
    GPUDeviceConfig,
    GPUDeviceInfo,
    GPUMaintenance,
)


def validate_gpu_label_map(labels: Dict[str, str]) -> Dict[str, str]:
    """Validate GPU label keys and values.

    Keys must be non-empty strings without ``=`` so every label round-trips
    through ``key=value`` query filters.
    """
    for key, value in labels.items():
        if not isinstance(key, str) or not key or "=" in key:
            raise ValueError(
                "GPU label keys must be non-empty strings and cannot contain '='."
            )
        if not isinstance(value, str):
            raise ValueError("GPU label values must be strings.")
    return labels


def _gpu_attr(gpu: Any, name: str) -> Any:
    if isinstance(gpu, Mapping):
        return gpu.get(name)
    return getattr(gpu, name, None)


def gpu_uuid_key(uuid: Optional[str]) -> Optional[str]:
    normalized = (uuid or "").strip()
    return f"uuid:{normalized}" if normalized else None


def gpu_slot_key(gpu_type: Optional[str], gpu_index: Optional[int]) -> Optional[str]:
    if gpu_index is None:
        return None
    return f"slot:{gpu_type or ''}:{gpu_index}"


def gpu_primary_key(gpu: Any) -> Optional[str]:
    """Return the preferred stable storage key for a GPU device."""
    uuid_key = gpu_uuid_key(_gpu_attr(gpu, "uuid"))
    if uuid_key is not None:
        return uuid_key
    return gpu_slot_key(_gpu_attr(gpu, "type"), _gpu_attr(gpu, "index"))


def _coerce_config(raw: Any) -> Optional[GPUDeviceConfig]:
    if raw is None:
        return None
    if isinstance(raw, GPUDeviceConfig):
        return raw
    if isinstance(raw, Mapping):
        return GPUDeviceConfig.model_validate(raw)
    return None


def _is_empty_config(config: GPUDeviceConfig) -> bool:
    has_labels = bool(config.labels)
    maintenance = config.maintenance
    has_maintenance = maintenance is not None and (
        bool(maintenance.enabled) or bool(maintenance.message)
    )
    return not has_labels and not has_maintenance


def get_gpu_device_config(
    configs: Optional[Mapping[str, Any]], gpu: Any
) -> Optional[GPUDeviceConfig]:
    """Look up control-plane config for ``gpu`` using UUID first, then slot."""
    if not configs:
        return None

    uuid_val = (_gpu_attr(gpu, "uuid") or "").strip()
    if uuid_val:
        uk = f"uuid:{uuid_val}"
        if uk in configs:
            return _coerce_config(configs[uk])
        for entry in configs.values():
            cfg = _coerce_config(entry)
            if cfg is not None and (cfg.uuid or "").strip() == uuid_val:
                return cfg

    sk = gpu_slot_key(_gpu_attr(gpu, "type"), _gpu_attr(gpu, "index"))
    if sk is not None and sk in configs:
        return _coerce_config(configs[sk])

    return None


def get_worker_gpu_config(worker: Any, gpu: Any) -> Optional[GPUDeviceConfig]:
    """Look up a GPU's control-plane config on ``worker``."""
    return get_gpu_device_config(getattr(worker, "gpu_device_configs", None), gpu)


def get_gpu_labels(worker: Any, gpu: Any) -> Dict[str, str]:
    """Return a copy of the custom labels assigned to ``gpu`` on ``worker``."""
    cfg = get_worker_gpu_config(worker, gpu)
    if cfg is None or not cfg.labels:
        return {}
    return dict(cfg.labels)


def get_gpu_maintenance(worker: Any, gpu: Any) -> Optional[GPUMaintenance]:
    """Return the maintenance state assigned to ``gpu`` on ``worker``."""
    cfg = get_worker_gpu_config(worker, gpu)
    if cfg is None or cfg.maintenance is None:
        return None
    return cfg.maintenance.model_copy()


def is_gpu_in_maintenance(worker: Any, gpu: Any) -> bool:
    """Return whether ``gpu`` on ``worker`` is currently in maintenance mode."""
    maintenance = get_gpu_maintenance(worker, gpu)
    return bool(maintenance and maintenance.enabled)


def normalize_gpu_maintenance(
    maintenance: Optional[GPUMaintenance],
) -> Optional[GPUMaintenance]:
    """Normalize maintenance state, discarding any message when disabled."""
    if maintenance is None:
        return None
    if not maintenance.enabled:
        return GPUMaintenance(enabled=False, message=None)
    return GPUMaintenance(enabled=True, message=maintenance.message)


def update_gpu_device_configs(
    existing_configs: Optional[Mapping[str, Any]],
    gpu: Union[GPUDeviceInfo, Mapping[str, Any]],
    *,
    labels: Optional[Dict[str, str]] = None,
    labels_set: bool = False,
    maintenance: Optional[GPUMaintenance] = None,
    maintenance_set: bool = False,
) -> Dict[str, GPUDeviceConfig]:
    """Return a new ``gpu_device_configs`` map with ``gpu`` updated.

    When ``gpu`` carries a UUID and an earlier entry was keyed by slot, the
    entry is promoted to the UUID key so later index shifts keep matching it.
    """
    updated: Dict[str, GPUDeviceConfig] = {}
    for key, value in (existing_configs or {}).items():
        cfg = _coerce_config(value)
        if cfg is not None:
            updated[key] = cfg.model_copy(deep=True)

    current = get_gpu_device_config(updated, gpu)
    next_labels = (
        dict(labels or {})
        if labels_set
        else (dict(current.labels) if current is not None else {})
    )
    next_maintenance = (
        normalize_gpu_maintenance(maintenance)
        if maintenance_set
        else (
            current.maintenance.model_copy()
            if current is not None and current.maintenance is not None
            else None
        )
    )
    if next_maintenance is not None and not next_maintenance.enabled:
        next_maintenance = None

    uuid_val = (_gpu_attr(gpu, "uuid") or "").strip() or None
    gpu_type = _gpu_attr(gpu, "type") or None
    gpu_index = _gpu_attr(gpu, "index")

    primary_key = gpu_primary_key(gpu)
    if primary_key is None:
        return updated

    slot_key = gpu_slot_key(gpu_type, gpu_index)
    if uuid_val:
        if slot_key is not None and slot_key != primary_key:
            updated.pop(slot_key, None)
        for key in list(updated):
            if key != primary_key and (updated[key].uuid or "").strip() == uuid_val:
                updated.pop(key, None)

    next_cfg = GPUDeviceConfig(
        uuid=uuid_val,
        type=gpu_type,
        index=gpu_index,
        labels=next_labels,
        maintenance=next_maintenance,
    )
    if _is_empty_config(next_cfg):
        updated.pop(primary_key, None)
    else:
        updated[primary_key] = next_cfg

    return updated


def apply_gpu_configs_to_status_model(
    status: Any, configs: Optional[Mapping[str, Any]]
) -> None:
    """Inject ``labels`` and ``maintenance`` onto typed ``WorkerPublicStatus``."""
    if status is None:
        return
    for device in getattr(status, "gpu_devices", None) or []:
        cfg = get_gpu_device_config(configs, device)
        device.labels = dict(cfg.labels) if cfg and cfg.labels else {}
        device.maintenance = (
            cfg.maintenance.model_copy()
            if cfg and cfg.maintenance and cfg.maintenance.enabled
            else None
        )

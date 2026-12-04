import re


def router_recovery_workload_name(instance_id: int, generation: int) -> str:
    """Return the unique workload name for a Router recovery handoff."""
    return f"router-{instance_id}-{generation}-rr"


def is_router_recovery_workload_name(name: str) -> bool:
    """Recognize the namespace reserved for Server-owned Router workloads."""
    return re.fullmatch(r"router-[0-9]+-[0-9]+-rr", name) is not None


def metric_name(name: str) -> str:
    METRIC_PREFIX = "gpustack:"
    return f"{METRIC_PREFIX}{name}"

"""Track when a route's usage sources last changed identity or tier."""

from datetime import datetime, timezone
from typing import FrozenSet, Iterable, Optional, Tuple

from gpustack.schemas.model_routes import ModelRoute, ModelRouteTarget

ASSIGNMENT_KEY = "target_assignment_changed_at"
Assignments = FrozenSet[Tuple[int, Optional[int], Optional[int], Optional[str], bool]]


def assignments(targets: Iterable[ModelRouteTarget]) -> Assignments:
    """Snapshot live assignments before a writer mutates the target objects."""
    return frozenset(
        (
            t.id,
            t.model_id,
            t.provider_id,
            t.overridden_model_name,
            bool(t.fallback_status_codes),
        )
        for t in targets
        if t.deleted_at is None
    )


def mark_assignment_change(route: ModelRoute) -> None:
    """Stage the attribution boundary on the locked route in the writer's transaction."""
    route.meta = {
        **(route.meta or {}),
        ASSIGNMENT_KEY: datetime.now(timezone.utc).isoformat(),
    }

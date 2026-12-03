"""Portable lookups for instance bindings to physical NVIDIA cards."""

import json
from typing import Collection

from sqlalchemy import JSON, Text, cast, or_, type_coerce

from gpustack.schemas.models import ModelInstance


def physical_gpu_claim_matches(uuids: Collection[str]):
    """Match slice, whole-card and distributed bindings across Worker registrations."""
    claim = type_coerce(ModelInstance.computed_resource_claim, JSON)
    whole = cast(claim["docker_gpu_uuids"], Text)
    subordinates = cast(
        type_coerce(ModelInstance.distributed_servers, JSON)["subordinate_workers"],
        Text,
    )
    # Device indices are JSON object keys and can change when a GPU moves.
    # Match a complete string value in PG and MySQL, independent of its key.
    tokens = [json.dumps(uuid) for uuid in uuids]
    return or_(
        claim["docker_slice"]["gpu_uuid"].as_string().in_(uuids),
        *(whole.contains(token, autoescape=True) for token in tokens),
        *(subordinates.contains(token, autoescape=True) for token in tokens),
    )

import json

from fastapi.encoders import jsonable_encoder

from gpustack.server.coordinator.base import Event


def encode_watch_event(event: Event) -> str:
    """Serialize one public watch frame without receiver-local metadata."""
    payload = jsonable_encoder(event, exclude={"changes_unknown"})
    return json.dumps(payload, separators=(",", ":")) + "\n\n"

import json
import logging
from pathlib import Path

import requests
from typing import Any, Dict, Optional
from gpustack.schemas.models import (
    BackendEnum,
    ModelInstance,
    Model,
    RoleNameEnum,
    is_image_or_video_model,
    require_backend_family,
)

logger = logging.getLogger(__name__)

_MODEL_METADATA_SKIP_ROLES = frozenset((RoleNameEnum.ROUTER, RoleNameEnum.KV_CONDUCTOR))


def get_meta_from_running_instance(
    mi: ModelInstance,
    backend: str,
    model: Model,
    *,
    backend_family: Optional[str] = None,
    raise_on_transient_error: bool = False,
) -> Dict[str, Any]:
    """
    Get the meta information from the running instance (synchronous version).

    Args:
        mi: Target model instance.
        backend: Serving backend name.
        model: Model specification.
        backend_family: Optional resolved engine family.
        raise_on_transient_error: Re-raise transient transport errors (timeouts,
            connection failures) and 5xx HTTP responses so callers can schedule
            a retry; 4xx client errors (e.g. 404 on a custom backend without
            ``/v1/models``) still return ``{}``.
    """

    if mi is not None and mi.role in _MODEL_METADATA_SKIP_ROLES:
        return {}
    family = require_backend_family(
        backend, backend_family, role=getattr(mi, "role", None)
    )
    if family == BackendEnum.SGLANG and is_image_or_video_model(model):
        # Diffusion metadata is not parsed as language-model metadata.
        return {}

    meta_path = "/v1/models"
    if backend == BackendEnum.ASCEND_MINDIE:
        # Ref: https://www.hiascend.com/document/detail/zh/mindie/21RC2/mindieservice/servicedev/mindie_service0066.html
        meta_path = "/info"

    try:
        url = f"http://{mi.worker_ip}:{mi.port}{meta_path}"
        response = requests.get(url, timeout=1)
        response.raise_for_status()

        response_json = response.json()

        if backend == BackendEnum.ASCEND_MINDIE:
            model_meta = parse_tgi_info_meta(response_json)
        else:
            model_meta = parse_v1_models_meta(response_json)

        return model_meta
    except requests.HTTPError as e:
        status_code = getattr(getattr(e, "response", None), "status_code", None)
        logger.warning(f"Failed to get meta from running instance {mi.name}: {e}")
        if raise_on_transient_error and (status_code is None or status_code >= 500):
            raise
        return {}
    except requests.RequestException as e:
        logger.warning(f"Failed to get meta from running instance {mi.name}: {e}")
        if raise_on_transient_error:
            raise
        return {}
    except Exception as e:
        logger.warning(f"Failed to get meta from running instance {mi.name}: {e}")
        return {}


def takes_media(path: Optional[str]) -> bool:
    """Whether the model in a directory reads images, video or audio."""
    if not path:
        return False
    try:
        config = json.loads((Path(path) / "config.json").read_text())
    except (OSError, ValueError):
        return False
    return isinstance(config, dict) and any(
        config.get(key) for key in ("vision_config", "audio_config", "thinker_config")
    )


def parse_v1_models_meta(response_json: Dict[str, Any]) -> Dict[str, Any]:
    """
    Parse the meta information from the /v1/models response.
    """
    if "data" not in response_json or not response_json["data"]:
        return {}

    first_model = response_json["data"][0]
    meta_info = first_model.get("meta", {})

    # Optional keys from different backends
    optional_keys = [
        "voices",
        "max_model_len",
    ]
    for key in optional_keys:
        if key in first_model:
            meta_info[key] = first_model[key]

    return meta_info


def parse_tgi_info_meta(response_json: Dict[str, Any]) -> Dict[str, Any]:
    """
    Parse the meta information from the TGI-like /info response.

    Example:
    {
        "docker_label": null,
        "max_batch_total_tokens": 8192,
        "max_best_of": 1,
        "max_concurrent_requests": 200,
        "max_stop_sequences": null,
        "max_waiting_tokens": null,
        "sha": null,
        "validation_workers": null,
        "version": "1.0.0",
        "waiting_served_ratio": null,
        "models": [
            {
                "model_device_type": "npu",
                "model_dtype": "float16",
                "model_id": "deepseek",
                "model_pipeline_tag": "text-generation",
                "model_sha": null,
                "max_total_tokens": 2560
            }
        ],
        "max_input_length": 2048
    }
    """
    meta_info = {}

    if "models" in response_json and response_json["models"]:
        first_model = response_json["models"][0]
        meta_info.update(first_model)

    # Optional keys from TGI-like backends
    optional_keys = [
        "max_batch_total_tokens",
        "max_best_of",
        "max_concurrent_requests",
        "max_stop_sequences",
        "max_waiting_tokens",
        "max_input_length",
    ]
    for key in optional_keys:
        if key in response_json:
            meta_info[key] = response_json[key]

    return meta_info

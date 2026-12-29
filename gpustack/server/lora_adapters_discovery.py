"""List local LoRA adapters and discover remote adapters by base model id."""

import asyncio
import logging
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode

import httpx
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.tenant import TenantContext, tenant_list_conditions
from gpustack.schemas.model_files import ModelFile
from gpustack.schemas.models import SourceEnum
from gpustack.routes.proxy import hf_hub_api_headers, replace_hf_endpoint
from gpustack.server.cache import locked_cached
from gpustack.utils.network import use_proxy_env_for_url

logger = logging.getLogger(__name__)

HF_MODELS_API = "https://huggingface.co/api/models"
MODELSCOPE_LINEAGE_LIST = "https://www.modelscope.cn/api/v1/models/lineage/list"

_HTTP_TIMEOUT = httpx.Timeout(60.0, connect=5.0)

# Local LoRA results must not wait on slow/unreachable remotes (HF/ModelScope).
# When a poor network stalls the remote calls past this budget, degrade to local-only.
REMOTE_ADAPTER_DISCOVERY_BUDGET = 8.0  # seconds

_LOCAL_LORA_NAME_FIELD: Dict[str, str] = {
    SourceEnum.HUGGING_FACE.value: "huggingface_repo_id",
    SourceEnum.MODEL_SCOPE.value: "model_scope_model_id",
    SourceEnum.LOCAL_PATH.value: "local_path",
}


def _looks_like_hf_or_ms_repo_id(base: str) -> bool:
    s = (base or "").strip()
    return "/" in s and not s.startswith("/")


def _dedup_adapters(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    deduped: List[Dict[str, Any]] = []
    for item in items:
        key = (item["lora_repo_name"], item["source"])
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped


def _merge_adapters(
    local: List[Dict[str, Any]], *remote_buckets: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    # Local first; drop remote repos already present locally.
    merged = _dedup_adapters(local)
    local_names = {item["lora_repo_name"] for item in merged}
    seen = {(item["lora_repo_name"], item["source"]) for item in merged}
    for bucket in remote_buckets:
        for item in bucket:
            if item["lora_repo_name"] in local_names:
                continue
            key = (item["lora_repo_name"], item["source"])
            if key in seen:
                continue
            seen.add(key)
            merged.append(item)
    return merged


async def list_local_loras(
    session: AsyncSession, ctx: TenantContext, *, q: Optional[str] = None
) -> List[Dict[str, Any]]:
    stmt = select(ModelFile).where(
        ModelFile.is_lora.is_(True),  # noqa: E712
        *tenant_list_conditions(ctx, ModelFile),
    )
    files = (await session.exec(stmt)).all()
    out: List[Dict[str, Any]] = []
    for f in files:
        src = f.source.value if isinstance(f.source, SourceEnum) else f.source
        name_attr = _LOCAL_LORA_NAME_FIELD.get(src)
        if not name_attr:
            continue
        name = getattr(f, name_attr, None)
        if not name:
            continue
        out.append(
            {
                "lora_repo_name": name,
                "source": src,
                "is_local": True,
            }
        )
    if q and q.strip():
        keyword = q.strip().lower()
        out = [item for item in out if keyword in item["lora_repo_name"].lower()]
    return _dedup_adapters(out)


def _parse_hf_models_json(payload: Any) -> List[str]:
    if not isinstance(payload, list):
        return []
    ids: List[str] = []
    for m in payload:
        if not isinstance(m, dict):
            continue
        rid = m.get("id") or m.get("modelId")
        if rid and "/" in str(rid):
            ids.append(str(rid))
    return ids


async def list_huggingface_adapter_repos(
    base_model_id: str,
    *,
    q: Optional[str] = None,
    limit: int = 40,
) -> List[Dict[str, Any]]:
    """
    List adapter repos for a base model via GET /api/models (same filters as the Hub website).
    """
    if limit <= 0:
        return []
    base_model_id = (base_model_id or "").strip()
    if not base_model_id or not _looks_like_hf_or_ms_repo_id(base_model_id):
        return []

    params: Dict[str, str] = {
        "filter": f"base_model:{base_model_id}",
        "sort": "trendingScore",
        "limit": str(limit),
    }
    if q and q.strip():
        params["search"] = q.strip()

    url = f"{HF_MODELS_API}?{urlencode(params)}"
    url = replace_hf_endpoint(url)
    headers = hf_hub_api_headers(url)

    try:
        trust_env = use_proxy_env_for_url(url)
        async with httpx.AsyncClient(
            timeout=_HTTP_TIMEOUT, trust_env=trust_env
        ) as client:
            resp = await client.get(url, headers=headers)
    except Exception as e:
        logger.warning(
            "HuggingFace /api/models request failed for base=%s: %s", base_model_id, e
        )
        return []

    if resp.status_code != 200:
        logger.warning(
            "HuggingFace /api/models returned %s for base=%s",
            resp.status_code,
            base_model_id,
        )
        return []

    try:
        payload = resp.json()
    except Exception as e:
        logger.warning(
            "HuggingFace /api/models invalid JSON for base=%s: %s", base_model_id, e
        )
        return []

    out: List[Dict[str, Any]] = []
    for rid in _parse_hf_models_json(payload)[:limit]:
        out.append(
            {
                "lora_repo_name": rid,
                "source": SourceEnum.HUGGING_FACE.value,
                "is_local": False,
            }
        )
    return out


def _extract_modelscope_repo_id(model_info: Any) -> Optional[str]:
    if not isinstance(model_info, dict):
        return None
    # ModelScope repo id is "namespace/name": Path is the namespace/owner,
    # Name is the model name. Both are required to form a usable id.
    namespace = model_info.get("Path")
    name = model_info.get("Name")
    if not isinstance(namespace, str) or not isinstance(name, str):
        return None
    namespace = namespace.strip()
    name = name.strip()
    if not namespace or not name:
        return None
    return f"{namespace}/{name}"


def _parse_modelscope_lineage_adapter_page(data: Any) -> Tuple[List[str], int]:
    if not isinstance(data, dict):
        return [], 0
    model_lineage_list = data.get("ModelLineageList")
    if not isinstance(model_lineage_list, list):
        return [], 0
    repo_ids: List[str] = []
    raw_count = 0
    for block in model_lineage_list:
        if not isinstance(block, dict) or block.get("LineAgeType") != "Adapter":
            continue
        entries = block.get("ModelInfoList") or []
        if not isinstance(entries, list):
            continue
        raw_count += len(entries)
        for model_info in entries:
            repo_id = _extract_modelscope_repo_id(model_info)
            if repo_id:
                repo_ids.append(repo_id)
    return repo_ids, raw_count


def _parse_modelscope_lineage_adapter_repo_ids(data: Any) -> List[str]:
    repo_ids, _ = _parse_modelscope_lineage_adapter_page(data)
    return repo_ids


async def _modelscope_lineage_put(
    base_model_id: str, body: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    """Return Data payload on success, or None on failure."""
    try:
        trust_env = use_proxy_env_for_url(MODELSCOPE_LINEAGE_LIST)
        async with httpx.AsyncClient(
            timeout=_HTTP_TIMEOUT, trust_env=trust_env
        ) as client:
            resp = await client.put(
                MODELSCOPE_LINEAGE_LIST,
                json=body,
                headers={
                    "Accept": "application/json",
                    "Content-Type": "application/json",
                },
            )
    except Exception as e:
        logger.warning(
            "ModelScope lineage/list failed for base=%s: %s", base_model_id, e
        )
        return None

    if resp.status_code != 200:
        logger.warning(
            "ModelScope lineage/list returned %s for base=%s",
            resp.status_code,
            base_model_id,
        )
        return None

    try:
        root = resp.json()
    except Exception as e:
        logger.warning(
            "ModelScope lineage/list invalid JSON for base=%s: %s", base_model_id, e
        )
        return None

    if not isinstance(root, dict) or root.get("Code") != 200:
        msg = root.get("Message") if isinstance(root, dict) else None
        logger.warning(
            "ModelScope lineage/list error for base=%s: %s", base_model_id, msg
        )
        return None

    return root.get("Data") or {}


async def list_modelscope_adapter_repos(
    base_model_id: str,
    *,
    q: Optional[str] = None,
    limit: int = 40,
) -> List[Dict[str, Any]]:
    """
    List adapter repos under a base model via PUT .../models/lineage/list (ModelScope web parity).
    """
    if limit <= 0:
        return []
    base_model_id = (base_model_id or "").strip()
    if not base_model_id or not _looks_like_hf_or_ms_repo_id(base_model_id):
        return []

    out: List[Dict[str, Any]] = []
    seen: set[str] = set()
    page_number = 1
    max_page_size = 100
    page_size = min(max_page_size, limit)

    while len(out) < limit:
        body: Dict[str, Any] = {
            "BaseModel": base_model_id,
            "LineageType": "Adapters",
            "PageNumber": page_number,
            "PageSize": page_size,
        }
        if q and q.strip():
            body["Search"] = q.strip()

        data = await _modelscope_lineage_put(base_model_id, body)
        if data is None:
            return out

        page_repo_ids, raw_count = _parse_modelscope_lineage_adapter_page(data)
        added_on_page = 0
        for repo_id in page_repo_ids:
            if repo_id in seen:
                continue
            seen.add(repo_id)
            added_on_page += 1
            out.append(
                {
                    "lora_repo_name": repo_id,
                    "source": SourceEnum.MODEL_SCOPE.value,
                    "is_local": False,
                }
            )
            if len(out) >= limit:
                break
        if added_on_page == 0 or raw_count < page_size:
            break
        page_number += 1

    return out


def _discovery_cache_key(f, *args, **kwargs):
    """Cache key for standalone discovery functions (not class methods)."""
    return f"{f.__qualname__}:{args}:{sorted(kwargs.items())}"


@locked_cached(ttl=300, key=_discovery_cache_key)
async def _cached_hf_adapters(
    base_model_id: str, q: Optional[str], limit: int
) -> List[Dict[str, Any]]:
    return await list_huggingface_adapter_repos(base_model_id, q=q, limit=limit)


@locked_cached(ttl=300, key=_discovery_cache_key)
async def _cached_ms_adapters(
    base_model_id: str, q: Optional[str], limit: int
) -> List[Dict[str, Any]]:
    return await list_modelscope_adapter_repos(base_model_id, q=q, limit=limit)


async def list_adapters_for_base(
    session: AsyncSession,
    base_model_id: str,
    *,
    ctx: TenantContext,
    q: Optional[str] = None,
    limit: int = 40,
) -> Dict[str, Any]:
    """
    List visible local LoRAs and remote recommendations for a base model.

    Without ``q``: local ModelFile LoRAs only (remote skipped, returns immediately).
    With ``q``: local merged with Hugging Face + ModelScope.
    """
    base_model_id = (base_model_id or "").strip()

    # No search keyword: local only, never touch remote.
    if not (q and q.strip()):
        loc = await list_local_loras(session, ctx)
        return {"lora_list": loc}

    loc = await list_local_loras(session, ctx, q=q)

    hf, ms = [], []
    if _looks_like_hf_or_ms_repo_id(base_model_id):
        try:
            hf, ms = await asyncio.wait_for(
                asyncio.gather(
                    _cached_hf_adapters(base_model_id, q, limit),
                    _cached_ms_adapters(base_model_id, q, limit),
                ),
                timeout=REMOTE_ADAPTER_DISCOVERY_BUDGET,
            )
        except Exception as e:
            # CancelledError (BaseException in py3.8+) is not caught here, so a real
            # request cancellation still propagates. Any other failure/timeout from the
            # remote sources degrades to the already-computed local results.
            logger.warning(
                f"Remote LoRA adapter discovery degraded to local-only for base={base_model_id}: {e}"
            )
            hf, ms = [], []
    elif base_model_id:
        logger.debug(
            f"Skipping HF/ModelScope adapter discovery (expected org/name base id): {base_model_id}"
        )

    return {"lora_list": _merge_adapters(loc, hf, ms)}

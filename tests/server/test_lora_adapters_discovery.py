from typing import Any, Dict, List, Tuple

import httpx
import pytest

import gpustack.server.lora_adapters_discovery as discovery
from gpustack.schemas.models import SourceEnum


def _ms_lineage_payload(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "ModelLineageList": [
            {
                "LineAgeType": "Adapter",
                "ModelInfoList": entries,
            }
        ]
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [101, 150, 160, 200])
async def test_list_modelscope_adapter_repos_multi_page_keeps_fixed_page_size(
    monkeypatch, limit: int
):
    catalog = [{"Path": "org", "Name": f"adapter-{i:03d}"} for i in range(220)]
    calls: List[Tuple[int, int]] = []

    async def fake_put(base_model_id: str, body: Dict[str, Any]):
        assert base_model_id == "Qwen/Qwen3-8B"
        assert body["Search"] == "adapter"
        page_number = body["PageNumber"]
        page_size = body["PageSize"]
        calls.append((page_number, page_size))
        start = (page_number - 1) * page_size
        return _ms_lineage_payload(catalog[start : start + page_size])

    monkeypatch.setattr(discovery, "_modelscope_lineage_put", fake_put)

    result = await discovery.list_modelscope_adapter_repos(
        "Qwen/Qwen3-8B", q="adapter", limit=limit
    )

    assert [item["lora_repo_name"] for item in result] == [
        f"org/adapter-{i:03d}" for i in range(limit)
    ]
    assert all(
        item["source"] == SourceEnum.MODEL_SCOPE.value and item["is_local"] is False
        for item in result
    )
    assert calls == [(1, 100), (2, 100)]


@pytest.mark.asyncio
async def test_list_modelscope_adapter_repos_deduplicates_within_page_and_fetches_next_page(
    monkeypatch,
):
    page1_entries: List[Dict[str, Any]] = [
        {"Path": "org", "Name": f"adapter-{i:03d}"} for i in range(38)
    ]
    # Intra-page duplicate row + malformed row keep raw ModelInfoList at full PageSize (40),
    # while yielding 38 unique valid repo IDs on Page 1.
    page1_entries.append({"Path": "org", "Name": "adapter-000"})
    page1_entries.append({"Path": "", "Name": "missing-namespace"})
    assert len(page1_entries) == 40

    page2_entries: List[Dict[str, Any]] = [
        {"Path": "org", "Name": f"adapter-{i:03d}"} for i in range(38, 53)
    ]
    catalog = page1_entries + page2_entries
    calls: List[Tuple[int, int]] = []

    async def fake_put(base_model_id: str, body: Dict[str, Any]):
        page_number = body["PageNumber"]
        page_size = body["PageSize"]
        calls.append((page_number, page_size))
        start = (page_number - 1) * page_size
        return _ms_lineage_payload(catalog[start : start + page_size])

    monkeypatch.setattr(discovery, "_modelscope_lineage_put", fake_put)

    result = await discovery.list_modelscope_adapter_repos(
        "Qwen/Qwen3-8B", q="adapter", limit=40
    )

    assert [item["lora_repo_name"] for item in result] == [
        f"org/adapter-{i:03d}" for i in range(40)
    ]
    assert calls == [(1, 40), (2, 40)]


@pytest.mark.asyncio
async def test_list_modelscope_adapter_repos_stops_on_short_raw_page(monkeypatch):
    catalog = [{"Path": "org", "Name": f"adapter-{i:03d}"} for i in range(25)]
    calls: List[Tuple[int, int]] = []

    async def fake_put(base_model_id: str, body: Dict[str, Any]):
        page_number = body["PageNumber"]
        page_size = body["PageSize"]
        calls.append((page_number, page_size))
        start = (page_number - 1) * page_size
        return _ms_lineage_payload(catalog[start : start + page_size])

    monkeypatch.setattr(discovery, "_modelscope_lineage_put", fake_put)

    result = await discovery.list_modelscope_adapter_repos(
        "Qwen/Qwen3-8B", q="adapter", limit=40
    )

    assert len(result) == 25
    assert calls == [(1, 40)]


@pytest.mark.asyncio
async def test_list_modelscope_adapter_repos_terminates_when_full_page_repeats(
    monkeypatch,
):
    repeated_full_page = [
        {"Path": "org", "Name": f"adapter-{i:03d}"} for i in range(100)
    ]
    calls: List[Tuple[int, int]] = []

    async def fake_put(base_model_id: str, body: Dict[str, Any]):
        calls.append((body["PageNumber"], body["PageSize"]))
        return _ms_lineage_payload(repeated_full_page)

    monkeypatch.setattr(discovery, "_modelscope_lineage_put", fake_put)

    result = await discovery.list_modelscope_adapter_repos(
        "Qwen/Qwen3-8B", q="adapter", limit=150
    )

    assert len(result) == 100
    assert calls == [(1, 100), (2, 100)]


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [0, -1])
async def test_remote_adapter_discovery_non_positive_limit_skips_http(
    monkeypatch, limit: int
):
    http_calls = 0

    class ForbiddenAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            nonlocal http_calls
            http_calls += 1
            raise AssertionError("HTTP client should not be opened for limit <= 0")

        async def __aexit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(httpx, "AsyncClient", ForbiddenAsyncClient)

    assert (
        await discovery.list_huggingface_adapter_repos(
            "Qwen/Qwen3-8B", q="lora", limit=limit
        )
        == []
    )
    assert (
        await discovery.list_modelscope_adapter_repos(
            "Qwen/Qwen3-8B", q="lora", limit=limit
        )
        == []
    )
    assert http_calls == 0

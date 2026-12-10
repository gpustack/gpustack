import json
from threading import get_ident

import pytest

from gpustack.server import assistant_docs
from gpustack.server.assistant_docs import (
    read_doc,
    read_doc_async,
    search_docs,
    search_docs_async,
)


def _write_index(root, rows):
    index = root / "search" / "search_index.json"
    index.parent.mkdir(parents=True, exist_ok=True)
    index.write_text(
        json.dumps(
            {
                "config": {"lang": ["en"], "separator": r"[\s\-]+"},
                "docs": [
                    {"location": location, "title": title, "text": text}
                    for location, title, text in rows
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


@pytest.fixture
def help_dir(tmp_path):
    _write_index(
        tmp_path,
        [
            ("", "GPUStack", "Manage accelerator resources and run models."),
            (
                "performance-lab/qwen3-235b/",
                "Qwen3-235B Performance Tuning",
                "<p>Tested throughput on H100 clusters.</p>"
                + "Workload traffic varies across each test run. " * 20
                + "<code>--gpu-memory-utilization</code> controls KV cache capacity.",
            ),
            (
                "performance-lab/deepseek-r1/",
                "DeepSeek-R1 Performance",
                "H200 tests measure TTFT and TPOT using tensor parallelism.",
            ),
            (
                "user-guide/pd-disaggregation/",
                "<b>PD</b> Disaggregation",
                "Split prefill and decode workloads.",
            ),
            (
                "user-guide/pd-disaggregation/#prerequisites",
                "Prerequisites",
                "<p>Configure&nbsp;RDMA &amp; NIXL.</p><p>Verify router registration.</p>",
            ),
            (
                "user-guide/pd-disaggregation/#mooncake",
                "Mooncake",
                "Choose Mooncake to transfer KV cache between roles.",
            ),
            (
                "troubleshooting/context-length/",
                "Context Length Errors",
                "Set --max-model-len when requesting a shorter context window.",
            ),
            (
                "troubleshooting/compute-capability/",
                "CUDA Compatibility",
                "The compiled kernels require SM 8.9 or newer.",
            ),
            (
                "environment-variables/",
                "Environment Variables",
                "GPUSTACK_DATA_DIR controls where GPUStack stores its state.",
            ),
            (
                "integrations/claude-code/",
                "Claude Code",
                "Configure ANTHROPIC_BASE_URL to connect Claude Code.",
            ),
            ("integrations/dify/", "Dify", "Add GPUStack as a model provider in Dify."),
            (
                "user-guide/benchmarking/",
                "Benchmarking",
                "Compare request latencies and throughput under the same workload.",
            ),
            ("faq/", "FAQ", "Can I delete cached model weights from disk?"),
        ],
    )
    _write_index(
        tmp_path / "zh",
        [
            (
                "user-guide/pd-disaggregation/",
                "PD 分离",
                "分离预填充和解码阶段。",
            ),
            (
                "user-guide/pd-disaggregation/#prerequisites",
                "先决条件",
                "检查 RDMA 网卡和路由器注册。",
            ),
            (
                "environment-variables/",
                "环境变量",
                "配置 GPUSTACK_DATA_DIR 来设置数据目录。",
            ),
            ("integrations/dify/", "Dify 集成", "在 Dify 应用中添加模型供应商。"),
            (
                "user-guide/benchmarking/",
                "基准测试",
                "基准测\u200b试可以测量请求延迟和吞吐量。" * 320,
            ),
            ("faq/", "常见问题", "删除磁盘中的模型权重缓存。"),
        ],
    )
    return tmp_path


@pytest.mark.parametrize(
    "query, category, expected",
    [
        ("Qwen3-235B throughput", None, "/help/performance-lab/qwen3-235b/"),
        ("DeepSeek-R1 H200 TTFT", None, "/help/performance-lab/deepseek-r1/"),
        ("prefill decode workloads", None, "/help/user-guide/pd-disaggregation/"),
        (
            "NIXL prerequisites",
            None,
            "/help/user-guide/pd-disaggregation/#prerequisites",
        ),
        ("Mooncake transfer", None, "/help/user-guide/pd-disaggregation/#mooncake"),
        ("--max-model-len", None, "/help/troubleshooting/context-length/"),
        ("sm 8.9", None, "/help/troubleshooting/compute-capability/"),
        ("GPUSTACK_DATA_DIR", None, "/help/environment-variables/"),
        ("ANTHROPIC_BASE_URL", None, "/help/integrations/claude-code/"),
        ("Dify model provider", " INTEGRATIONS ", "/help/integrations/dify/"),
        ("benchmark latency", "user-guide", "/help/user-guide/benchmarking/"),
        ("deleting cached weights", "faq", "/help/faq/"),
        ("如何设置数据目录", None, "/help/zh/environment-variables/"),
        ("Dify 供应商", None, "/help/zh/integrations/dify/"),
        ("吞吐量和延迟", None, "/help/zh/user-guide/benchmarking/"),
        ("如何删除权重缓存", None, "/help/zh/faq/"),
        (
            "PD 先决条件 RDMA",
            None,
            "/help/zh/user-guide/pd-disaggregation/#prerequisites",
        ),
        ("Qwen3-235B 的吞吐量", None, "/help/performance-lab/qwen3-235b/"),
        ("延迟和 --gpu-memory-utilization", None, "/help/performance-lab/qwen3-235b/"),
    ],
)
def test_search_top_three_recall(help_dir, query, category, expected):
    result = search_docs(query, category=category, help_dir=help_dir)
    assert result["available"]
    assert expected in [hit["url"] for hit in result["results"][:3]]
    assert len(json.dumps(result, ensure_ascii=False).encode("utf-8")) <= 1024
    if category:
        assert {row["category"] for row in result["results"]} == {
            category.strip().lower()
        }


def test_search_snippet_is_centered_on_late_exact_term(help_dir):
    (hit,) = search_docs("--gpu-memory-utilization", limit=0, help_dir=help_dir)[
        "results"
    ]
    assert hit["title"] == "Qwen3-235B Performance Tuning"
    assert "run. --gpu-memory-utilization controls KV cache" in hit["snippet"]
    assert "Tested throughput" not in hit["snippet"]
    assert "<code>" not in hit["snippet"]


def test_search_deduplicates_fallback_locations_and_respects_limit(help_dir):
    result = search_docs(
        "GPUSTACK_DATA_DIR 与 --max-model-len",
        help_dir=help_dir,
        limit=1,
    )
    assert len(result["results"]) == 1
    result = search_docs(
        "GPUSTACK_DATA_DIR 与 --max-model-len", help_dir=help_dir, limit=9
    )
    locations = [hit["location"] for hit in result["results"]]
    assert len(locations) == len(set(locations))
    assert "environment-variables/" in locations
    assert "troubleshooting/context-length/" in locations
    assert len(locations) <= 5


def test_search_unknown_category_suggests_available_categories(help_dir):
    result = search_docs("Qwen3", category="missing", help_dir=help_dir)
    assert result["results"] == []
    assert {"performance-lab", "integrations"} <= set(result["available_categories"])


def test_read_section_with_parent_title_and_siblings(help_dir):
    result = read_doc(
        "/help/user-guide/pd-disaggregation/#prerequisites", help_dir=help_dir
    )
    assert result["location"] == "user-guide/pd-disaggregation/#prerequisites"
    assert result["title"] == "PD Disaggregation > Prerequisites"
    assert result["category"] == "user-guide"
    assert result["content"] == "Configure RDMA & NIXL. Verify router registration."
    assert not result["truncated"]
    assert result["next_sections"] == [
        {
            "location": "user-guide/pd-disaggregation/#mooncake",
            "title": "PD Disaggregation > Mooncake",
        }
    ]


@pytest.mark.parametrize("max_bytes", [3072, 6144, 6145])
def test_read_doc_limits_utf8_content(help_dir, max_bytes):
    result = read_doc(
        "/help/zh/user-guide/benchmarking/", max_bytes=max_bytes, help_dir=help_dir
    )
    assert result["truncated"]
    assert len(result["content"].encode("utf-8")) == max_bytes - max_bytes % 3
    assert "\u200b" not in result["content"]
    assert "\ufffd" not in result["content"]


@pytest.mark.parametrize(
    "location",
    [
        "../faq/",
        "/help/%2e%2e/faq/",
        "http://example.com/faq/",
        "//host/faq/",
        "faq/\0",
        "faq/\n",
    ],
)
def test_read_doc_rejects_invalid_location(help_dir, location):
    result = read_doc(location, help_dir=help_dir)
    assert result == {"available": False, "error": "Invalid documentation location."}


@pytest.mark.parametrize("empty_index", [False, True])
def test_missing_indexes_degrade_and_chinese_can_fall_back(tmp_path, empty_index):
    if empty_index:
        _write_index(tmp_path, [])
        _write_index(tmp_path / "zh", [])

    search = search_docs("缺少索引", help_dir=tmp_path)
    assert not search["available"]
    assert search["results"] == []
    assert "not installed" in search["message"]
    result = read_doc("faq/", help_dir=tmp_path)
    assert not result["available"]
    assert "not installed" in result["error"]

    _write_index(tmp_path, [("faq/", "Frequently asked questions", "Use Qwen3-235B.")])
    search = search_docs("怎么运行 Qwen3-235B", help_dir=tmp_path)
    assert search["results"][0]["url"] == "/help/faq/"


def test_search_refreshes_after_index_changes(tmp_path):
    _write_index(tmp_path, [("faq/", "FAQ", "Cached model options.")])
    assert search_docs("Qwen3-235B", help_dir=tmp_path)["results"] == []
    _write_index(tmp_path, [("faq/", "FAQ", "New Qwen3-235B launch options.")])
    assert (
        search_docs("Qwen3-235B", help_dir=tmp_path)["results"][0]["url"]
        == "/help/faq/"
    )


@pytest.mark.parametrize(
    "query, technical",
    [("显存", "vram"), ("链路", "tracing"), ("压测", "benchmark")],
)
def test_search_uses_only_supplied_terms(tmp_path, query, technical):
    _write_index(tmp_path, [("reference/", "Reference", technical)])
    _write_index(tmp_path / "zh", [("guide/", "指南", query)])
    result = search_docs(query, help_dir=tmp_path)
    assert [row["url"] for row in result["results"]] == ["/help/zh/guide/"]
    assert not search_docs(query, lang="en", help_dir=tmp_path)["results"]
    result = search_docs(technical, help_dir=tmp_path)
    assert result["results"][0]["url"] == "/help/reference/"


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["search", "read"])
async def test_async_docs_offload_cold_index_and_preserve_sync_results(
    help_dir, monkeypatch, operation
):
    loop_thread = get_ident()
    load_index = assistant_docs._load_index
    threads = []

    def checked_load(*args, **kwargs):
        thread = get_ident()
        assert thread != loop_thread
        threads.append(thread)
        return load_index(*args, **kwargs)

    assistant_docs._CACHE.clear()
    monkeypatch.setattr(assistant_docs, "_load_index", checked_load)
    if operation == "search":
        kwargs = dict(
            category="user-guide",
            lang="en",
            limit=1,
            max_response_bytes=600,
            help_dir=help_dir,
        )
        result = await search_docs_async("benchmark", **kwargs)
        sync = search_docs
        value = "benchmark"
    else:
        kwargs = dict(lang="zh", max_bytes=60, help_dir=help_dir)
        result = await read_doc_async("user-guide/benchmarking/", **kwargs)
        sync = read_doc
        value = "user-guide/benchmarking/"
    assert threads
    assert result["available"]
    monkeypatch.setattr(assistant_docs, "_load_index", load_index)
    assert result == sync(value, **kwargs)


@pytest.mark.asyncio
async def test_async_docs_preserve_missing_index_and_invalid_location(tmp_path):
    result = await search_docs_async("网关", help_dir=tmp_path)
    assert result == search_docs("网关", help_dir=tmp_path)
    assert not result["available"]
    result = await read_doc_async("../faq/", help_dir=tmp_path)
    assert result == {"available": False, "error": "Invalid documentation location."}

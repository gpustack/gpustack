import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
from transformers import PretrainedConfig
from urllib3.response import HTTPResponse
from gpustack.utils import hub, model_config
from gpustack.utils.hub import (
    FileEntry,
    get_hugging_face_model_min_gguf_path,
    get_model_scope_model_min_gguf_path,
    get_model_weight_size,
    match_hugging_face_files,
    match_model_scope_file_paths,
    read_repo_file_content,
    read_safetensors_tensors,
)
from gpustack.worker.downloaders import select_model_scope_file_info
from gpustack.schemas.model_files import ModelFile
from gpustack.schemas.models import (
    Model,
    SourceEnum,
)
from tests.utils.model import new_model


def test_get_hf_text_config_with_heterogeneous_attention_heads():
    config = PretrainedConfig(
        text_config={
            "num_hidden_layers": 2,
            "num_attention_heads": 64,
            "per_layer_config": {1: {"num_attention_heads": 96}},
        },
    )

    text_config = model_config.get_hf_text_config(config)

    assert text_config.per_layer_config[0].num_attention_heads == 64
    assert text_config.per_layer_config[1].num_attention_heads == 96
    assert not text_config.allow_global_per_layer_attribute_access


@pytest.mark.parametrize('status', [401, 403])
def test_hub_auth_errors_report_restricted_access(monkeypatch, status):
    from unittest.mock import MagicMock
    from huggingface_hub import hf_api
    from huggingface_hub.utils import httpx

    response = httpx.Response(
        status,
        request=httpx.Request(
            'GET', 'https://huggingface.co/api/models/test/model/auth-check'
        ),
    )
    session = MagicMock()
    session.get.return_value = response
    monkeypatch.setattr(hf_api, 'get_session', lambda: session)

    with pytest.raises(Exception, match='Access to the model is restricted'):
        hub.auth_check(
            Model(source=SourceEnum.HUGGING_FACE, huggingface_repo_id='test/model')
        )


@pytest.fixture(
    params=json.loads(
        (Path(__file__).parents[1] / "fixtures/hub/weight_metadata.json").read_text()
    ),
    ids=lambda metadata: metadata["name"],
)
def weight_metadata(request):
    return request.param


@pytest.mark.parametrize("source", [SourceEnum.HUGGING_FACE, SourceEnum.MODEL_SCOPE])
def test_get_hub_model_weight_size(monkeypatch, weight_metadata, source):
    repo_id = f"fixtures/{weight_metadata['name']}"

    def hf_files(self, path, recursive=False, refresh=False):
        assert path == repo_id
        assert recursive is False
        assert refresh is False
        return [
            {"name": f"{repo_id}/{file['path']}", "size": file["size"], "type": "file"}
            for file in weight_metadata["files"]
        ]

    def ms_files(self, model_id, recursive=True):
        assert model_id == repo_id
        assert recursive is False
        return [
            {"Path": file["path"], "Size": file["size"]}
            for file in weight_metadata["files"]
        ]

    monkeypatch.setattr(hub.HfFileSystem, "ls", hf_files)
    monkeypatch.setattr(hub.HubApi, "get_model_files", ms_files)
    monkeypatch.setattr(hub, "load_cache", lambda *args: (None, False))
    monkeypatch.setattr(hub, "save_cache", lambda *args: True)
    model_id_field = (
        "huggingface_repo_id"
        if source == SourceEnum.HUGGING_FACE
        else "model_scope_model_id"
    )
    model = Model(source=source, **{model_id_field: repo_id})

    assert get_model_weight_size(model) == weight_metadata["expected_size"]


def test_get_hf_min_gguf_file_skips_mmproj(monkeypatch):
    # mmproj files sort before the main weights alphabetically; the main
    # model must be selected regardless of ordering or quantization match.
    files = [
        "mmproj-vllm-d3-mini-Q8_0.gguf",
        "vllm-d3-mini-Q8_0.gguf",
    ]
    monkeypatch.setattr(
        'gpustack.utils.hub.HfApi.list_repo_files', lambda self, model_id: files
    )

    got = get_hugging_face_model_min_gguf_path('ggml-org/vllm-d3-mini-GGUF')
    assert got == "vllm-d3-mini-Q8_0.gguf"


@pytest.mark.parametrize(
    "path,expected",
    [
        ("mmproj-vllm-d3-mini-Q8_0.gguf", True),
        # Case-insensitive: fnmatch is case-sensitive on Linux.
        ("MMPROJ-vllm-d3-mini-Q8_0.GGUF", True),
        # File-name matching only: a cache directory whose name contains
        # "mmproj" must not disqualify main weights.
        ("/srv/mmproj-cache/huggingface/org/model/model-Q8_0.gguf", False),
        (
            "/var/lib/gpustack/cache/model_scope/ggml-org/m/vllm-d3-mini-Q8_0.gguf",
            False,
        ),
    ],
)
def test_is_mmproj_file(path, expected):
    assert hub.is_mmproj_file(path) is expected


@pytest.mark.parametrize(
    "path,expected",
    [
        # Repo-relative matching also catches a projector that lives in an
        # "mmproj/" subfolder with a plain file name.
        ("mmproj/vllm-d3-mini-Q8_0.gguf", True),
        ("MMProj/vllm-d3-mini-Q8_0.gguf", True),
        ("mmproj-vllm-d3-mini-Q8_0.gguf", True),
        ("vllm-d3-mini-Q8_0.gguf", False),
        ("subdir/vllm-d3-mini-Q8_0.gguf", False),
    ],
)
def test_is_mmproj_repo_path(path, expected):
    assert hub.is_mmproj_repo_path(path) is expected


def test_get_ms_min_gguf_file_skips_mmproj(monkeypatch):
    files = [
        "mmproj-vllm-d3-mini-Q8_0.gguf",
        "vllm-d3-mini-Q8_0.gguf",
    ]
    monkeypatch.setattr(
        'gpustack.utils.hub.HubApi.get_model_files',
        lambda self, model_id, recursive=True: [{"Path": f} for f in files],
    )

    got = get_model_scope_model_min_gguf_path('ggml-org/vllm-d3-mini-GGUF')
    assert got == "vllm-d3-mini-Q8_0.gguf"


def _ms_source(file_path):
    from gpustack.schemas.models import ModelSource, SourceEnum

    return ModelSource(
        source=SourceEnum.MODEL_SCOPE,
        model_scope_model_id='ggml-org/vllm-d3-mini-GGUF',
        model_scope_file_path=file_path,
    )


def test_select_model_scope_file_info_keeps_main_file_first():
    # The first entry feeds resolved_path; the projector must never sort
    # ahead of the main weights, even when the user pattern also matches it.
    files = [
        FileEntry('mmproj-vllm-d3-mini-Q8_0.gguf', 366894720),
        FileEntry('vllm-d3-mini-Q8_0.gguf', 5157835264),
    ]

    got = select_model_scope_file_info(files, _ms_source('*Q8_0.gguf'))
    assert [f.rfilename for f in got] == [
        'vllm-d3-mini-Q8_0.gguf',
        'mmproj-vllm-d3-mini-Q8_0.gguf',
    ]


def test_get_hf_min_gguf_file():
    model_to_gguf_file_path = [
        (
            "Qwen/Qwen2-0.5B-Instruct-GGUF",
            "qwen2-0_5b-instruct-q2_k.gguf",
        ),
        (
            "bartowski/Qwen2-VL-7B-Instruct-GGUF",
            "Qwen2-VL-7B-Instruct-IQ2_M.gguf",
        ),
        (
            "Qwen/Qwen2.5-72B-Instruct-GGUF",
            "qwen2.5-72b-instruct-q2_k-00001-of-00007.gguf",
        ),
        (
            "unsloth/Llama-3.3-70B-Instruct-GGUF",
            "Llama-3.3-70B-Instruct-UD-IQ1_M.gguf",
        ),
        (
            "unsloth/DeepSeek-R1-GGUF",
            "DeepSeek-R1-UD-IQ1_M/DeepSeek-R1-UD-IQ1_M-00001-of-00004.gguf",
        ),
    ]

    for model, expected_file_path in model_to_gguf_file_path:
        got = get_hugging_face_model_min_gguf_path(model)
        assert (
            got == expected_file_path
        ), f"min GGUF file path mismatch for huggingface model {model}, got: {got}, expected: {expected_file_path}"


def test_get_ms_min_gguf_file():
    model_to_gguf_file_path = [
        (
            "Qwen/Qwen2-0.5B-Instruct-GGUF",
            "qwen2-0_5b-instruct-q2_k.gguf",
        ),
        (
            "bartowski/Qwen2-VL-7B-Instruct-GGUF",
            "Qwen2-VL-7B-Instruct-IQ2_M.gguf",
        ),
        (
            "Qwen/Qwen2.5-72B-Instruct-GGUF",
            "qwen2.5-72b-instruct-q2_k-00001-of-00007.gguf",
        ),
        (
            "unsloth/Llama-3.3-70B-Instruct-GGUF",
            "Llama-3.3-70B-Instruct-UD-IQ1_M.gguf",
        ),
        (
            "unsloth/DeepSeek-R1-GGUF",
            "DeepSeek-R1-UD-IQ1_M/DeepSeek-R1-UD-IQ1_M-00001-of-00004.gguf",
        ),
    ]

    for model, expected_file_path in model_to_gguf_file_path:
        got = get_model_scope_model_min_gguf_path(model)
        assert (
            got == expected_file_path
        ), f"min GGUF file path mismatch for modelscope model {model}, got: {got}, expected: {expected_file_path}"


@pytest.mark.parametrize(
    "m, file, token, predicate",
    [
        (
            new_model(
                id=1,
                name="test_name",
                huggingface_repo_id="Qwen/Qwen3-0.6B",
            ),
            "config.json",
            None,
            lambda content: "Qwen3ForCausalLM" in content.get("architectures", []),
        ),
        (
            new_model(id=2, name="test_name2", model_scope_model_id="Qwen/Qwen3-0.6B"),
            "config.json",
            None,
            lambda content: "Qwen3ForCausalLM" in content.get("architectures", []),
        ),
    ],
)
def test_read_repo_file_content(m, file, token, predicate):
    config_dict = read_repo_file_content(m, file, token)
    assert predicate(config_dict)


def test_match_files_with_mmproj_at_root():
    repo_id = "unsloth/Qwen3.5-4B-GGUF"

    hf_matched = match_hugging_face_files(
        repo_id=repo_id,
        filename="Qwen3.5-4B-Q4_K_S.gguf",
        extra_filename="*mmproj*.gguf",
    )

    assert hf_matched == [
        "Qwen3.5-4B-Q4_K_S.gguf",
        "mmproj-F32.gguf",
    ]

    ms_matched = match_model_scope_file_paths(
        model_id=repo_id,
        file_path="Qwen3.5-4B-Q4_K_S.gguf",
        extra_file_path="*mmproj*.gguf",
    )

    assert ms_matched == [
        "Qwen3.5-4B-Q4_K_S.gguf",
        "mmproj-F32.gguf",
    ]


def test_modelscope_match_requires_main_file_before_mmproj(monkeypatch):
    class FakeHubApi:
        def get_model_files(self, *args, **kwargs):
            return [{"Path": "mmproj-F32.gguf"}]

    monkeypatch.setattr(hub, "HubApi", FakeHubApi)

    assert (
        match_model_scope_file_paths(
            model_id="test/model",
            file_path="missing.gguf",
            extra_file_path="*mmproj*.gguf",
        )
        == []
    )


def test_hugging_face_match_requires_main_file_before_mmproj(monkeypatch):
    class FakeHfFileSystem:
        def __init__(self, *args, **kwargs):
            pass

        def ls(self, *args, **kwargs):
            return [
                {"name": "test/model/model-Q8_0.gguf", "type": "file"},
                {"name": "test/model/mmproj-F32.gguf", "type": "file"},
            ]

    monkeypatch.setattr(hub, "HfFileSystem", FakeHfFileSystem)

    assert (
        match_hugging_face_files(
            repo_id="test/model",
            filename="*Q4_K_M*.gguf",
            extra_filename="*mmproj*.gguf",
        )
        == []
    )


def test_hugging_face_size_requires_main_file_before_mmproj():
    model_file = ModelFile(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="test/model",
        huggingface_filename="*Q4_K_M*.gguf",
    )
    files = [
        FileEntry("model-Q8_0.gguf", 8),
        FileEntry("mmproj-F32.gguf", 2),
    ]

    assert hub.match_file_and_calculate_size(files, model_file, "/cache") == (0, [])


def test_match_file_paths_in_subdir_and_mmproj_at_root():
    repo_id = "unsloth/Qwen3.5-397B-A17B-GGUF"

    expected = [
        "UD-Q6_K_XL/Qwen3.5-397B-A17B-UD-Q6_K_XL-00001-of-00009.gguf",
        "UD-Q6_K_XL/Qwen3.5-397B-A17B-UD-Q6_K_XL-00002-of-00009.gguf",
        "UD-Q6_K_XL/Qwen3.5-397B-A17B-UD-Q6_K_XL-00003-of-00009.gguf",
        "UD-Q6_K_XL/Qwen3.5-397B-A17B-UD-Q6_K_XL-00004-of-00009.gguf",
        "UD-Q6_K_XL/Qwen3.5-397B-A17B-UD-Q6_K_XL-00005-of-00009.gguf",
        "UD-Q6_K_XL/Qwen3.5-397B-A17B-UD-Q6_K_XL-00006-of-00009.gguf",
        "UD-Q6_K_XL/Qwen3.5-397B-A17B-UD-Q6_K_XL-00007-of-00009.gguf",
        "UD-Q6_K_XL/Qwen3.5-397B-A17B-UD-Q6_K_XL-00008-of-00009.gguf",
        "UD-Q6_K_XL/Qwen3.5-397B-A17B-UD-Q6_K_XL-00009-of-00009.gguf",
        "mmproj-F32.gguf",
    ]

    hf_matched = match_hugging_face_files(
        repo_id=repo_id,
        filename="UD-Q6_K_XL/*.gguf",
        extra_filename="*mmproj*.gguf",
    )
    assert hf_matched == expected

    ms_matched = match_model_scope_file_paths(
        model_id=repo_id,
        file_path="UD-Q6_K_XL/*.gguf",
        extra_file_path="*mmproj*.gguf",
    )
    assert ms_matched == expected


TABLE = {"dtype": "I8", "data_offsets": [0, 8]}
SHARDS = {
    "model-1.safetensors": {"model.layers.1.engram.embed.weight": TABLE},
    "model-2.safetensors": {"__metadata__": {}, "model.layers.2.mlp.weight": TABLE},
    "consolidated.safetensors": {"model.layers.3.engram.embed.weight": TABLE},
}
INDEX = {
    "weight_map": {
        "model.layers.1.engram.embed.weight": "model-1.safetensors",
        "model.layers.2.mlp.weight": "model-2.safetensors",
    }
}
ENGRAM = {"model.layers.1.engram.embed.weight": TABLE}


def safetensors_bytes(header, length=None):
    raw = json.dumps(header).encode()
    return (len(raw) if length is None else length).to_bytes(8, "little") + raw


def range_session(reads, files, status=206):
    class RangeSession(requests.Session):
        def get(self, url, headers=None, **_):
            start, end = map(int, headers["Range"].removeprefix("bytes=").split("-"))
            reads.append(url)
            response = requests.Response()
            response.status_code = status
            data = files[url.split("FilePath=")[1]]
            response.raw = HTTPResponse(
                io.BytesIO(data[start : end + 1]), preload_content=False
            )
            return response

    return RangeSession


def write_shards(path, shards):
    for name, data in shards.items():
        (path / name).write_bytes(data)


@pytest.mark.parametrize("indexed", [False, True], ids=["shards", "index"])
@pytest.mark.parametrize(
    "source",
    [SourceEnum.HUGGING_FACE, SourceEnum.MODEL_SCOPE, SourceEnum.LOCAL_PATH],
)
def test_read_safetensors_tensors(config, monkeypatch, tmp_path, source, indexed):
    """Root shard headers, pruned by the index, are read and cached by listing."""
    reads = []
    files = {name: safetensors_bytes(header) for name, header in SHARDS.items()}
    if indexed:
        files["model.safetensors.index.json"] = json.dumps(INDEX).encode()

    def parse_metadata(repo_id, name):
        reads.append(name)
        return SimpleNamespace(
            tensors={
                tensor: SimpleNamespace(**info)
                for tensor, info in SHARDS[name].items()
                if tensor != "__metadata__"
            }
        )

    monkeypatch.setattr(
        hub,
        "HfApi",
        lambda token: SimpleNamespace(parse_safetensors_file_metadata=parse_metadata),
    )
    monkeypatch.setattr(hub, "HubApi", lambda: SimpleNamespace(get_cookies=dict))
    monkeypatch.setattr(hub.requests, "Session", range_session(reads, files))
    monkeypatch.setattr(
        hub, "list_repo", lambda *_, **__: [{"name": n, "size": 1} for n in files]
    )
    monkeypatch.setattr(hub, "read_repo_file_content", lambda *_: INDEX)
    repo_id = f"org/{source}-{indexed}"
    if source == SourceEnum.LOCAL_PATH:
        write_shards(tmp_path, files)
        model = Model(source=source, local_path=str(tmp_path))
    elif source == SourceEnum.MODEL_SCOPE:
        model = Model(source=source, model_scope_model_id=repo_id)
    else:
        model = Model(source=source, huggingface_repo_id=repo_id)
    assert read_safetensors_tensors(model, ".engram.embed.") == ENGRAM
    # Local reads are not recorded; remote ones skip consolidated.safetensors.
    shard_reads = 0 if source == SourceEnum.LOCAL_PATH else 1 if indexed else 2
    assert len(reads) == shard_reads
    assert not any("consolidated" in read for read in reads)
    assert read_safetensors_tensors(model, ".engram.embed.") == ENGRAM
    assert len(reads) == shard_reads


@pytest.mark.parametrize(
    "data, error",
    [
        (safetensors_bytes(SHARDS["consolidated.safetensors"]), None),
        (safetensors_bytes({}, 0), "Invalid safetensors header"),
        (safetensors_bytes({}, 100 * 1024**2 + 1), "Invalid safetensors header"),
        (safetensors_bytes({}, 1000), "Short read"),
        (safetensors_bytes({"t": {"dtype": "I8"}}), "Invalid tensor"),
        (safetensors_bytes({"t": [0, 8]}), "Invalid tensor"),
    ],
    ids=["consolidated_only", "empty", "too_large", "short", "no_offsets", "entry"],
)
def test_read_safetensors_local_headers(tmp_path, data, error):
    """A lone consolidated file is read and malformed headers raise ValueError."""
    write_shards(tmp_path, {"consolidated.safetensors": data})
    model = Model(source=SourceEnum.LOCAL_PATH, local_path=str(tmp_path))
    if error is None:
        expected = {"model.layers.3.engram.embed.weight": TABLE}
        assert read_safetensors_tensors(model, ".engram.embed.") == expected
        return
    with pytest.raises(ValueError, match=error):
        read_safetensors_tensors(model, ".engram.embed.")


def test_read_safetensors_local_skips_directories(tmp_path):
    """Only files in the model directory are read as shards."""
    write_shards(tmp_path, {"model-1.safetensors": safetensors_bytes(ENGRAM)})
    (tmp_path / "nested.safetensors").mkdir()
    model = Model(source=SourceEnum.LOCAL_PATH, local_path=str(tmp_path))
    assert read_safetensors_tensors(model, ".engram.embed.") == ENGRAM


def test_read_safetensors_missing_indexed_shard(tmp_path):
    """Table shards listed in the index but absent fail instead of undercounting."""
    files = {
        "model-2.safetensors": safetensors_bytes(SHARDS["model-2.safetensors"]),
        "model.safetensors.index.json": json.dumps(INDEX).encode(),
    }
    write_shards(tmp_path, files)
    model = Model(source=SourceEnum.LOCAL_PATH, local_path=str(tmp_path))
    with pytest.raises(FileNotFoundError, match="model-1.safetensors"):
        read_safetensors_tensors(model, ".engram.embed.")


@pytest.mark.parametrize(
    "status, data, error",
    [
        (200, safetensors_bytes(ENGRAM), "Range requests are not supported"),
        (206, safetensors_bytes(ENGRAM, 1000), "Short read"),
    ],
    ids=["full_response", "short_read"],
)
def test_read_safetensors_model_scope_ranges(config, monkeypatch, status, data, error):
    """ModelScope header reads need partial responses that cover the header."""
    files = {"model-1.safetensors": data}
    monkeypatch.setattr(hub, "HubApi", lambda: SimpleNamespace(get_cookies=dict))
    monkeypatch.setattr(hub.requests, "Session", range_session([], files, status))
    monkeypatch.setattr(
        hub, "list_repo", lambda *_, **__: [{"name": n, "size": 1} for n in files]
    )
    model = Model(source=SourceEnum.MODEL_SCOPE, model_scope_model_id=f"org/{status}")
    with pytest.raises(ValueError, match=error):
        read_safetensors_tensors(model, ".engram.embed.")


def test_read_safetensors_local_regex_pattern_matches_vllm_tables(tmp_path):
    """Regex matching selects Engram, HYV4Flash, and sharded PLE tensors via index pruning."""
    from gpustack.policies.lookup_table import DEFAULT_LOOKUP_TABLE_TENSOR_PATTERN

    qwen_tensor = (
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
    )
    hyv4_weight = "model.layers.2.engram_layer.multi_head_embedding.embedding.weight"
    hyv4_scale = (
        "model.layers.2.engram_layer.multi_head_embedding.embedding.weight_scale_inv"
    )
    engram_weight = "model.layers.1.engram.embed.weight"
    other = "model.layers.0.self_attn.q_proj.weight"

    write_shards(
        tmp_path,
        {
            "model-1.safetensors": safetensors_bytes(
                {
                    qwen_tensor: {"dtype": "F8_E4M3", "data_offsets": [0, 100]},
                    hyv4_weight: {"dtype": "F8_E4M3", "data_offsets": [100, 250]},
                    hyv4_scale: {"dtype": "F32", "data_offsets": [250, 270]},
                    engram_weight: {"dtype": "F8_E4M3", "data_offsets": [270, 300]},
                }
            ),
            "model-2.safetensors": safetensors_bytes(
                {other: {"dtype": "BF16", "data_offsets": [0, 64]}}
            ),
            "model.safetensors.index.json": json.dumps(
                {
                    "weight_map": {
                        qwen_tensor: "model-1.safetensors",
                        hyv4_weight: "model-1.safetensors",
                        hyv4_scale: "model-1.safetensors",
                        engram_weight: "model-1.safetensors",
                        other: "model-2.safetensors",
                    }
                }
            ).encode(),
        },
    )
    model = Model(source=SourceEnum.LOCAL_PATH, local_path=str(tmp_path))
    matched = read_safetensors_tensors(
        model, pattern=DEFAULT_LOOKUP_TABLE_TENSOR_PATTERN
    )
    assert set(matched) == {qwen_tensor, hyv4_weight, hyv4_scale, engram_weight}

    with pytest.raises(ValueError, match="Invalid safetensors tensor pattern"):
        read_safetensors_tensors(model, pattern="[unclosed")


@pytest.mark.asyncio
async def test_worker_safetensors_route_accepts_pattern_and_validates(tmp_path):
    """Worker safetensors route supports regex patterns and rejects missing/invalid matchers."""
    from fastapi import HTTPException
    from gpustack.routes.worker.filesystem import (
        read_safetensors_tensors as worker_read_safetensors_tensors,
    )

    write_shards(tmp_path, {"model-1.safetensors": safetensors_bytes(ENGRAM)})
    result = await worker_read_safetensors_tensors(
        path=str(tmp_path), marker=None, pattern=r"engram\.embed\.weight$"
    )
    assert result == ENGRAM
    assert (
        await worker_read_safetensors_tensors(
            path=str(tmp_path),
            marker=None,
            pattern=r"engram\.embed\.weight$",
            require_index=True,
        )
        == {}
    )

    with pytest.raises(HTTPException) as missing_exc:
        await worker_read_safetensors_tensors(
            path=str(tmp_path), marker=None, pattern=None
        )
    assert missing_exc.value.status_code == 400

    with pytest.raises(HTTPException) as bad_regex_exc:
        await worker_read_safetensors_tensors(
            path=str(tmp_path), marker=None, pattern="[bad"
        )
    assert bad_regex_exc.value.status_code == 400

    with pytest.raises(HTTPException) as empty_path_exc:
        await worker_read_safetensors_tensors(
            path="   ", marker=".engram.", pattern=None
        )
    assert empty_path_exc.value.status_code == 400


def test_read_safetensors_uses_single_nonstandard_index_and_prefers_default(tmp_path):
    """A single *.safetensors.index.json narrows shard reads; model.safetensors.index.json wins."""
    # 1. Single Ascend-style quant_model_weights.safetensors.index.json prunes shard-2 (corrupt).
    dir_quant = tmp_path / "quant"
    dir_quant.mkdir()
    write_shards(
        dir_quant,
        {
            "quant_model_weights-engram-1.safetensors": safetensors_bytes(ENGRAM),
            "quant_model_weights-00001.safetensors": b"not-a-safetensors-file",
            "quant_model_weights.safetensors.index.json": json.dumps(
                {
                    "weight_map": {
                        "model.layers.1.engram.embed.weight": "quant_model_weights-engram-1.safetensors",
                        "model.layers.0.q_proj.weight": "quant_model_weights-00001.safetensors",
                    }
                }
            ).encode(),
        },
    )
    m_quant = Model(source=SourceEnum.LOCAL_PATH, local_path=str(dir_quant))
    assert read_safetensors_tensors(m_quant, ".engram.embed.") == ENGRAM

    # 2. Standard model.safetensors.index.json takes precedence when another index exists.
    dir_both = tmp_path / "both"
    dir_both.mkdir()
    write_shards(
        dir_both,
        {
            "model-1.safetensors": safetensors_bytes(ENGRAM),
            "model-2.safetensors": b"not-a-safetensors-file",
            "model.safetensors.index.json": json.dumps(
                {
                    "weight_map": {
                        "model.layers.1.engram.embed.weight": "model-1.safetensors",
                        "model.layers.0.q_proj.weight": "model-2.safetensors",
                    }
                }
            ).encode(),
            "quant_model_weights.safetensors.index.json": json.dumps(
                {
                    "weight_map": {
                        "model.layers.1.engram.embed.weight": "model-2.safetensors"
                    }
                }
            ).encode(),
        },
    )
    m_both = Model(source=SourceEnum.LOCAL_PATH, local_path=str(dir_both))
    assert read_safetensors_tensors(m_both, ".engram.embed.") == ENGRAM

    # 3. Multiple non-standard index files fall back to scanning all shards.
    dir_multi = tmp_path / "multi"
    dir_multi.mkdir()
    write_shards(
        dir_multi,
        {
            "shard-1.safetensors": safetensors_bytes(ENGRAM),
            "shard-2.safetensors": safetensors_bytes(
                {
                    "model.layers.0.q_proj.weight": {
                        "dtype": "BF16",
                        "data_offsets": [0, 8],
                    }
                }
            ),
            "a.safetensors.index.json": json.dumps(
                {"weight_map": {"model.layers.0.q_proj.weight": "shard-2.safetensors"}}
            ).encode(),
            "b.safetensors.index.json": json.dumps(
                {
                    "weight_map": {
                        "model.layers.1.engram.embed.weight": "shard-1.safetensors"
                    }
                }
            ).encode(),
        },
    )
    m_multi = Model(source=SourceEnum.LOCAL_PATH, local_path=str(dir_multi))
    assert read_safetensors_tensors(m_multi, ".engram.embed.") == ENGRAM


def test_read_safetensors_no_safetensors_files_raises_and_require_index_skips_unindexed(
    tmp_path,
):
    """Directories without .safetensors fail with FileNotFoundError; require_index skips unindexed shards."""
    bin_only = tmp_path / "bin_only"
    bin_only.mkdir()
    (bin_only / "pytorch_model.bin").write_bytes(b"weights")
    m_bin = Model(source=SourceEnum.LOCAL_PATH, local_path=str(bin_only))
    with pytest.raises(FileNotFoundError, match="No safetensors files found"):
        read_safetensors_tensors(m_bin, ".engram.embed.")

    unindexed = tmp_path / "unindexed"
    unindexed.mkdir()
    (unindexed / "model-1.safetensors").write_bytes(b"corrupt")
    m_unindexed = Model(source=SourceEnum.LOCAL_PATH, local_path=str(unindexed))
    assert (
        read_safetensors_tensors(m_unindexed, ".engram.embed.", require_index=True)
        == {}
    )


def test_read_safetensors_require_index_transient_error_not_cached(config, monkeypatch):
    """A transient index read error with require_index=True raises and does not poison cache."""
    files = {
        "model-1.safetensors": safetensors_bytes(SHARDS["model-1.safetensors"]),
        "model.safetensors.index.json": json.dumps(INDEX).encode(),
    }
    index_calls = 0

    def flaky_read_index(model, file_path, token=None, *, raise_on_error=False):
        nonlocal index_calls
        index_calls += 1
        assert raise_on_error is True
        if index_calls == 1:
            raise TimeoutError("transient index timeout")
        return INDEX

    def parse_metadata(repo_id, name):
        return SimpleNamespace(
            tensors={
                tensor: SimpleNamespace(**info)
                for tensor, info in SHARDS[name].items()
                if tensor != "__metadata__"
            }
        )

    monkeypatch.setattr(
        hub,
        "HfApi",
        lambda token: SimpleNamespace(parse_safetensors_file_metadata=parse_metadata),
    )
    monkeypatch.setattr(
        hub, "list_repo", lambda *_, **__: [{"name": n, "size": 1} for n in files]
    )
    monkeypatch.setattr(hub, "read_repo_file_content", flaky_read_index)
    m = Model(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/transient-require-index",
    )

    with pytest.raises(TimeoutError, match="transient index timeout"):
        read_safetensors_tensors(m, ".engram.embed.", require_index=True)
    assert index_calls == 1

    # Retry succeeds and populates the cache; a third call hits cache.
    assert read_safetensors_tensors(m, ".engram.embed.", require_index=True) == ENGRAM
    assert index_calls == 2
    assert read_safetensors_tensors(m, ".engram.embed.", require_index=True) == ENGRAM
    assert index_calls == 2


def test_read_repo_file_content_bounds_gzip_decompression(monkeypatch):
    """Gzip-encoded HF JSON files are decompressed up to the size cap and rejected above it."""
    import gzip

    small_gzip = gzip.compress(json.dumps({"architectures": ["Llama"]}).encode())
    oversized_gzip = gzip.compress(b"{" + b" " * 1024 + b"}")

    class _FakeFS:
        def __init__(self, payload: bytes):
            self._payload = payload

        def open(self, _path, _mode="rb"):
            return io.BytesIO(self._payload)

    model = Model(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/gzip-test",
    )

    monkeypatch.setattr(hub, "_MAX_REPO_JSON_BYTES", 256)
    monkeypatch.setattr(hub, "HfFileSystem", lambda token=None: _FakeFS(small_gzip))
    assert read_repo_file_content(model, "config.json") == {"architectures": ["Llama"]}

    monkeypatch.setattr(hub, "HfFileSystem", lambda token=None: _FakeFS(oversized_gzip))
    assert read_repo_file_content(model, "config.json") is None

    monkeypatch.setattr(
        hub,
        "HfApi",
        lambda token=None: SimpleNamespace(file_exists=lambda *_: True),
    )
    with pytest.raises(ValueError, match="exceeds maximum allowed size"):
        read_repo_file_content(model, "config.json", raise_on_error=True)

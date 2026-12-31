import datetime
import io
import json

import pytest
import yaml
from PIL import Image

from gpustack.schemas.recipes import RecipeHardware
from gpustack.server.recipes import gpu_matches
from hack import import_recipes as importer
from tests.fixtures.workers.fixtures import linux_nvidia_26_H200_141gx8

API = "https://recipes.test"
HF = importer.HF_ENDPOINT
TODAY = datetime.date(2026, 11, 24)

CONFIG = {
    "architectures": ["NewForCausalLM"],
    "model_type": "new",
    "hidden_size": 4096,
    "num_hidden_layers": 32,
}

STRATEGIES = {
    "single_node_tp": {
        "display_name": "Tensor Parallel",
        "orientation": "latency",
        "description": "Splits the model across all local GPUs.\n",
    },
    "single_node_dep": {
        "display_name": "Data + Expert Parallel",
        "orientation": "throughput",
    },
}


class FakeFetcher:
    def __init__(self, documents):
        self.documents = documents

    def get_json(self, url):
        return self.documents.get(url)

    def get_bytes(self, url):
        return self.documents.get(url)

    def put_json(self, url, payload):
        return self.documents.get(("PUT", url, payload.get("Name")))


def rendering(hardware, strategy, argv, env=None, image="vllm/vllm-openai:latest"):
    """An upstream launch; a multi-node one is the head node's command, on two
    nodes."""
    deploy_type = (
        strategy.split("_node")[0] + "_node" if "_node" in strategy else strategy
    )
    launch = {
        "hardware": hardware,
        "strategy": strategy,
        "variant": "default",
        "deploy_type": deploy_type,
        "docker_image": image,
        "env": env or {},
        "strategy_spec": STRATEGIES.get(strategy),
    }
    if deploy_type == "multi_node":
        launch.update(node_count=2, head_argv=argv)
    else:
        launch.update(node_count=1, argv=argv)
    return launch


def pd_rendering(hf_id, hardware="h200", connector="nixl", router="vllm", **roles):
    """An upstream prefill/decode launch: one node of eight cards per role,
    as data and expert parallel, with what upstream wires up by hand."""

    def role(name, kv_role, own):
        argv = ["vllm", "serve", hf_id, "--port", "8001"]
        argv += [
            "--kv-transfer-config",
            f'{{"kv_connector":"NixlConnector","kv_role":"{kv_role}"}}',
        ]
        argv += ["--data-parallel-size", "8", "--data-parallel-address", "$NODE"]
        argv += ["--enable-expert-parallel"] + own
        argv += ["--tool-call-parser", "new", "--enable-auto-tool-choice"]
        side = {
            "nodes": 1,
            "poolGpus": 8,
            "argv": argv,
            "env": {
                "VLLM_NIXL_SIDE_CHANNEL_HOST": "$NODE",
                "VLLM_NIXL_SIDE_CHANNEL_PORT": "5557",
                "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
            },
        }
        side.update(roles.get(name) or {})
        return side

    return {
        "hardware": hardware,
        "strategy": "pd_cluster",
        "variant": "default",
        "deploy_type": "pd_cluster",
        "docker_image": "vllm/vllm-openai:latest",
        "pd_connector": connector,
        "pd_router": router,
        "env": {},
        "prefill": role(
            "prefill", "kv_producer", ["--max-num-batched-tokens", "16384"]
        ),
        "decode": role("decode", "kv_consumer", ["--max-num-seqs", "64"]),
        "strategy_spec": {
            "display_name": "Prefill/Decode Disaggregation",
            "orientation": "production",
        },
    }


def upstream(hf_id="org/New-8B", created="2026-10-01", **overrides):
    """A one-recipe vLLM API: H200 rendered as TP with a DEP and a multi-node
    alternative, and a feature that is on by default."""
    base = f"/{hf_id}"
    recipe = {
        "hf_id": hf_id,
        "meta": {
            "title": "New-8B",
            "provider": "Org",
            "tasks": ["text"],
            "hardware": {"h200": "verified", "trillium": "verified"},
        },
        "model": {"min_vllm_version": "0.30.0"},
        "source": {"source": "vllm", "sha": "abc123"},
        "features": {
            "tool_calling": {
                "description": "tools",
                "args": ["--tool-call-parser", "new", "--enable-auto-tool-choice"],
            },
            "spec_decoding": {
                "description": "draft",
                "args": [
                    "--speculative-config",
                    '{"model":"org/New-Draft","method":"eagle3"}',
                ],
            },
        },
        "opt_in_features": ["spec_decoding"],
        "variants": {"default": {"precision": "bf16"}},
        "recommended_command": {"by_hardware": {"h200": f"{base}/hw/h200.json"}},
    }
    recipe.update(overrides)
    tool_args = ["--tool-call-parser", "new", "--enable-auto-tool-choice"]
    primary = rendering(
        "h200",
        "single_node_tp",
        ["vllm", "serve", hf_id, "--tensor-parallel-size", "8", "--port", "8000"]
        + tool_args,
        env={"NCCL_SOCKET_IFNAME": "$IFACE", "VLLM_X": "1"},
    )
    primary["alternatives"] = {
        "single_node_dep": f"{base}/strategies/single_node_dep.json",
        "multi_node_tp": f"{base}/strategies/multi_node_tp.json",
        "pd_cluster": f"{base}/strategies/pd_cluster.json",
    }
    return {
        f"{API}/models.json": [{"hf_id": hf_id, "json": f"{base}.json"}],
        f"{API}/taxonomy.json": {"hardware_profiles": {}},
        f"{API}/strategies.json": STRATEGIES,
        f"{API}{base}.json": recipe,
        f"{API}{base}/hw/h200.json": primary,
        f"{API}{base}/strategies/single_node_dep.json": rendering(
            "h200",
            "single_node_dep",
            ["vllm", "serve", hf_id, "--data-parallel-size", "8"]
            + ["--enable-expert-parallel"]
            + tool_args,
        ),
        f"{API}{base}/strategies/multi_node_tp.json": rendering(
            "h200",
            "multi_node_tp",
            ["vllm", "serve", hf_id, "--tensor-parallel-size", "16"]
            + ["--nnodes", "2", "--node-rank", "0", "--master-addr", "$HEAD_IP"]
            + tool_args,
            env={"NCCL_SOCKET_IFNAME": "$IFACE_NAME"},
        ),
        f"{API}{base}/strategies/pd_cluster.json": pd_rendering(hf_id),
        f"{HF}/api/models/{hf_id}": {"createdAt": f"{created}T00:00:00.000Z"},
        f"{HF}/{hf_id}/resolve/main/config.json": CONFIG,
    }


def run(documents, output, sglang=None, today=TODAY, catalog_repos=None, release=None):
    return importer.import_recipes(
        FakeFetcher(documents),
        output,
        sglang,
        today,
        90,
        vllm_api=API,
        catalog_repos=catalog_repos,
        sglang_release=release,
    )


def write(document, output):
    importer.write_document(document, output)


def test_quantization_lineage_survives_an_offline_rebuild():
    models = [
        {"repo_id": "org/Flash"},
        {"repo_id": "org/Flash-FP8"},
        {"repo_id": "other/Flash-NVFP4"},
        {"repo_id": "other/Tuned"},
        {"repo_id": "amd/gpt-oss-120b-w-mxfp4-a-fp8"},
        {"repo_id": "nvidia/Gemma-4-26B-A4B-NVFP4"},
    ]
    recipes = [{"models": models}]
    hub = {
        "other/flash-nvfp4": importer._hub_metadata(
            {"tags": ["base_model:quantized:org/Flash-1017"]}
        ),
        "other/tuned": importer._hub_metadata(
            {"tags": ["base_model:org/Flash"], "cardData": {"base_model": "org/Flash"}}
        ),
    }
    importer.attach_checkpoint_bases(recipes, hub)
    importer.attach_checkpoint_bases(recipes)
    assert [m.get("base_repo_id") for m in models] == [
        None,
        "org/Flash",
        "org/Flash-1017",
        None,
        "openai/gpt-oss-120b",
        "Google/gemma-4-26B-A4B-it",
    ]


def test_empty_overrides_and_invalid_hub_references_are_ignored(monkeypatch, tmp_path):
    monkeypatch.setattr(importer, "IMPORT_CONFIG", tmp_path)
    (tmp_path / "quantization-bases.yaml").write_text("# No overrides\n")
    model = {"repo_id": "org/Model"}
    info = importer._hub_metadata({"tags": ["base_model:quantized:org/a/b"]})
    importer.attach_checkpoint_bases([{"models": [model]}], {"org/model": info})
    assert "base_repo_id" not in model


def test_write_document_checks_final_utf8_bytes_before_replacing_file(
    tmp_path, monkeypatch
):
    output = tmp_path / "recipes.yaml"
    document = {"recipes": [{"name": "org/model", "title": "模型"}]}
    write(document, output)
    raw = output.read_bytes()
    assert raw.startswith(importer.HEADER.encode("utf-8"))

    monkeypatch.setattr(importer, "MAX_SOURCE_BYTES", len(raw))
    write(document, output)
    assert output.read_bytes() == raw

    document["recipes"][0]["title"] += "X"
    with pytest.raises(ValueError, match="source download limit"):
        write(document, output)
    assert output.read_bytes() == raw


def test_an_upstream_configuration_keeps_its_numbers_without_platform_flags(
    tmp_path,
):
    document, _ = run(upstream(), tmp_path / "recipes.yaml")
    (recipe,) = document["recipes"]
    variants = {v["strategy"]: v for v in recipe["variants"]}

    tp = variants["single_node_tp"]
    assert tp["backend_parameters"] == ["--tensor-parallel-size=8"]
    assert tp["env"] == {"VLLM_X": "1"}
    assert tp["hardware"]["gpu_count"] == 8
    assert tp["backend_version"] == ">=0.30.0"
    assert tp["verification"] == importer.VERIFIED
    assert tp["mode"] == "latency"
    assert variants["single_node_dep"]["backend_parameters"] == [
        "--data-parallel-size=8",
        "--enable-expert-parallel",
    ]
    assert recipe["models"] == [
        {
            "repo_id": "org/New-8B",
            "fingerprint": importer.model_fingerprint(CONFIG),
            "quantization_key": "none",
        }
    ]


def test_features_are_split_out_of_the_command_with_their_defaults(tmp_path):
    document, _ = run(upstream(), tmp_path / "recipes.yaml")
    (recipe,) = document["recipes"]
    features = {f["name"]: f for f in recipe["features"]}

    assert features["tool_calling"]["default"] is True
    assert features["spec_decoding"]["default"] is False
    assert features["spec_decoding"]["requires_hf_access"] is True
    for variant in recipe["variants"]:
        assert variant["default_features"] == ["tool_calling"]
        assert "--enable-auto-tool-choice" not in variant["backend_parameters"]


def test_the_rust_frontend_is_a_feature_on_where_upstream_serves_through_it(
    tmp_path,
):
    documents = upstream(
        model={"min_vllm_version": "0.30.0", "default_frontend": "rust"}
    )
    documents[f"{API}/taxonomy.json"]["frontends"] = {
        "rust": {"label": "Rust", "env": {"VLLM_USE_RUST_FRONTEND": "1"}},
        "python": {"label": "Python"},
    }
    documents[f"{API}/org/New-8B/hw/h200.json"]["env"]["VLLM_USE_RUST_FRONTEND"] = "1"
    document, _ = run(documents, tmp_path / "recipes.yaml")

    (recipe,) = document["recipes"]
    features = {f["name"]: f for f in recipe["features"]}
    assert features["rust_frontend"]["default"] is True
    by_strategy = {v["strategy"]: v for v in recipe["variants"]}
    tp = by_strategy["single_node_tp"]
    assert "rust_frontend" in tp["default_features"]
    assert "VLLM_USE_RUST_FRONTEND" not in tp["env"]
    # A rendering served through the Python frontend has it off.
    assert "rust_frontend" not in by_strategy["single_node_dep"]["default_features"]


def test_a_configuration_carries_what_the_picker_shows(tmp_path):
    documents = upstream(
        variants={"default": {"precision": "bf16", "vram_minimum_gb": 16}}
    )
    document, _ = run(documents, tmp_path / "recipes.yaml")

    (recipe,) = document["recipes"]
    tp = next(v for v in recipe["variants"] if v["strategy"] == "single_node_tp")
    assert tp["vram_gb"] == 16
    assert recipe["strategies"]["single_node_tp"] == (
        "Splits the model across all local GPUs."
    )
    assert tp["hardware"]["memory_gb"] == 141


def test_a_model_only_upstream_gets_what_a_catalog_card_shows(tmp_path):
    documents = upstream(
        model={
            "min_vllm_version": "0.30.0",
            "parameter_count": "35B",
            "active_parameters": "3B",
            "context_length": 262144,
        },
    )
    documents[f"{API}/org/New-8B.json"]["meta"]["tasks"] = ["text", "multimodal"]
    documents[f"{HF}/api/models/org/New-8B"].update(cardData={"license": "apache-2.0"})
    # Served as WebP whatever the URL says.
    documents[f"{API}/providers/org.png"] = b"RIFF fake WEBP"
    icons = importer.ProviderIcons(FakeFetcher(documents), {}, tmp_path / "icons", API)
    document, _ = importer.import_recipes(
        FakeFetcher(documents),
        tmp_path / "recipes.yaml",
        None,
        TODAY,
        90,
        vllm_api=API,
        icons=icons,
    )

    (recipe,) = document["recipes"]
    assert recipe["icon"] == "/static/catalog_icons/providers/org.webp"
    assert (tmp_path / "icons" / "providers" / "org.webp").exists()
    assert recipe["licenses"] == ["apache-2.0"]
    assert (recipe["size"], recipe["activated_size"], recipe["size_unit"]) == (
        35.0,
        3.0,
        None,
    )
    assert recipe["capabilities"] == ["context/256K", "vision"]


@pytest.mark.parametrize(
    "value, unit, expected",
    [(1600.0, "B", (1.6, "T")), (379.17, "B", (379, "B")), (8.55, "B", (8.6, "B"))],
)
def test_a_card_size_is_written_as_the_catalog_writes_it(value, unit, expected):
    assert importer.card_size(value, unit) == expected


@pytest.mark.parametrize(
    "catalog_icons, logo, expected",
    [
        # The catalog's own icon for the organization comes first.
        (
            {"org": "/static/catalog_icons/org.png"},
            b"\x89PNG",
            "/static/catalog_icons/org.png",
        ),
        # The site answers an unknown logo with its HTML page.
        ({}, b"<!doctype html><html>", None),
    ],
)
def test_a_card_icon_is_the_catalogs_or_an_image_from_upstream(
    tmp_path, catalog_icons, logo, expected
):
    fetcher = FakeFetcher({f"{API}/providers/Org.png": logo})
    icons = importer.ProviderIcons(fetcher, catalog_icons, tmp_path, API)
    assert icons.icon("Org") == expected


def _logo(mode, background, mark) -> bytes:
    image = Image.new(mode, (8, 8), background)
    image.paste(mark, (2, 2, 6, 6))
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def test_an_organization_vllm_recipes_has_no_logo_for_shows_its_hub_avatar(tmp_path):
    avatar = "https://cdn-avatars.test/org.png"
    fetcher = FakeFetcher(
        {
            f"{API}/providers/Org.png": b"<!doctype html><html>",
            f"{HF}/api/organizations/Org/avatar": {"avatarUrl": avatar},
            avatar: _logo("RGB", (0, 0, 0), (200, 0, 0)),
        }
    )
    icons = importer.ProviderIcons(fetcher, {}, tmp_path, API)
    assert icons.icon("Org") == "/static/catalog_icons/providers/Org.png"
    assert (tmp_path / "providers" / "Org.png").read_bytes() == fetcher.documents[
        avatar
    ]


def test_a_logo_named_by_hand_replaces_the_one_found(tmp_path):
    logos = tmp_path / "logos.yaml"
    logos.write_text("Org: https://github.com/Org.png\n")
    logo = _logo("RGB", (0, 0, 0), (200, 0, 0))
    saved = tmp_path / "providers" / "Org.webp"
    saved.parent.mkdir()
    saved.write_bytes(b"RIFF")
    fetcher = FakeFetcher({"https://github.com/Org.png": logo})

    icons = importer.ProviderIcons(fetcher, {}, tmp_path, API, logos=logos)

    assert icons.icon("Org") == "/static/catalog_icons/providers/Org.png"
    assert not saved.exists()


MS = importer.MODELSCOPE_ENDPOINT


def ms_model(repo_id):
    org, name = repo_id.split("/")
    return {"Code": 200, "Data": {"Path": org, "Name": name}}


def ms_search(name, *found):
    return {
        ("PUT", f"{MS}/api/v1/dolphin/models", name): {
            "Code": 200,
            "Data": {
                "Model": {
                    "Models": [
                        {
                            "Path": repo.split("/")[0],
                            "Name": repo.split("/")[1],
                            "Downloads": downloads,
                        }
                        for repo, downloads in found
                    ]
                }
            },
        }
    }


@pytest.mark.parametrize(
    "documents, mapping, expected",
    [
        # The same id, as ModelScope spells it.
        ({f"{MS}/api/v1/models/org/New-8B": ms_model("Org/New-8B")}, "", "Org/New-8B"),
        # Elsewhere, the organization the file aliases, however downloaded.
        (
            ms_search(
                "New-8B",
                ("Mirror/New-8B", 900),
                ("OrgCN/New-8B", 10),
                ("x/New-8B-FP8", 1),
            ),
            "organizations: {org: OrgCN}",
            "OrgCN/New-8B",
        ),
        # What the file maps is taken once ModelScope has it, null for no copy.
        (
            {f"{MS}/api/v1/models/Hand/New-8B": ms_model("Hand/New-8B")},
            "models: {org/new-8b: Hand/New-8B}",
            "Hand/New-8B",
        ),
        ({}, "models: {org/new-8b: null}", None),
    ],
)
def test_a_repository_s_modelscope_id_is_found_by_its_name(
    tmp_path, documents, mapping, expected
):
    path = tmp_path / "modelscope.yaml"
    path.write_text(mapping)
    ids = importer.ModelScopeIds(FakeFetcher(documents), path)
    assert ids.resolve_all(["org/New-8B"]) == {"org/New-8B": expected}
    assert ids.unresolved == []


@pytest.mark.parametrize(
    "variant, expected",
    [
        ({"env": {"VLLM_USE_MODELSCOPE": "True"}}, True),
        ({"env": {"SGLANG_USE_MODELSCOPE": "1"}}, True),
        ({"env": {"VLLM_USE_MODELSCOPE": "false"}}, False),
        ({"env": {}}, False),
        (
            {
                "env": {},
                "disaggregation": {"roles": [{"env": {"VLLM_USE_MODELSCOPE": "true"}}]},
            },
            True,
        ),
    ],
)
def test_a_variant_upstream_downloads_from_modelscope_is_told_by_its_env(
    variant, expected
):
    assert importer.deploys_from_modelscope(variant) is expected


def test_a_checkpoint_upstream_downloads_from_modelscope_is_deployed_from_there():
    draft = importer.RecipeDraft(name="org/New-8B", title="New-8B")
    draft.variants = [
        {"name": "nvidia", "repo_id": "org/New-8B", "env": {}},
        {
            "name": "ascend",
            "repo_id": "OrgCN/New-8B-w8a8",
            "label": "W8A8",
            "env": {"VLLM_USE_MODELSCOPE": "True"},
        },
    ]

    assert importer.mark_modelscope_checkpoints(draft) == {"orgcn/new-8b-w8a8"}
    assert draft.variants[0] == {"name": "nvidia", "repo_id": "org/New-8B", "env": {}}
    # Written beside the repository it says where to find.
    assert list(draft.variants[1]) == ["name", "repo_id", "source", "label", "env"]
    assert draft.variants[1]["source"] == "model_scope"


MS_FILES = f"{importer.MODELSCOPE_ENDPOINT}/models/OrgCN/New-8B-w8a8/resolve/master"
HF_FILES = f"{importer.HF_ENDPOINT}/OrgCN/New-8B-w8a8/resolve/main"
UNQUANTIZED_CONFIG = {"architectures": ["NewForCausalLM"], "hidden_size": 4096}
W8A8 = {"model_quant_type": "W8A8_DYNAMIC", "model.layers.0.mlp.weight": "W8A8_DYNAMIC"}


@pytest.mark.parametrize(
    "documents, on_modelscope, quantization",
    [
        # Only ModelScope serves it, and it is deployed from there.
        (
            {
                f"{MS_FILES}/config.json": UNQUANTIZED_CONFIG,
                f"{MS_FILES}/quant_model_description.json": W8A8,
            },
            True,
            "modelslim:w8a8_dynamic",
        ),
        # On Hugging Face, ModelSlim's description is read beside its config.
        (
            {
                f"{HF_FILES}/config.json": UNQUANTIZED_CONFIG,
                f"{HF_FILES}/quant_model_description.json": W8A8,
            },
            False,
            "modelslim:w8a8_dynamic",
        ),
        ({f"{HF_FILES}/config.json": UNQUANTIZED_CONFIG}, False, "none"),
    ],
)
def test_a_checkpoint_is_identified_by_its_files_where_it_is_deployed_from(
    documents, on_modelscope, quantization
):
    found = importer.fetch_hub_info(
        FakeFetcher(documents), "OrgCN/New-8B-w8a8", on_modelscope
    )

    assert found.fingerprint == importer.model_fingerprint(UNQUANTIZED_CONFIG)
    assert found.quantization_key == quantization


def test_a_checkpoint_deployed_from_hugging_face_is_not_read_on_modelscope():
    fetcher = FakeFetcher({f"{MS_FILES}/config.json": UNQUANTIZED_CONFIG})

    found = importer.fetch_hub_info(fetcher, "OrgCN/New-8B-w8a8")

    assert found.fingerprint is None


def test_an_organization_s_models_come_from_where_it_publishes_on_modelscope(
    tmp_path,
):
    documents = {
        **ms_search("New-8B", ("OrgMS/New-8B", 500), ("Mirror/New-8B", 900)),
        **ms_search("New-70B", ("OrgMS/New-70B", 800)),
        # Only a re-upload of this one has the name.
        **ms_search("New-1B", ("Mirror/New-1B", 50)),
    }
    ids = importer.ModelScopeIds(FakeFetcher(documents), tmp_path / "none.yaml")

    assert ids.resolve_all(["org/New-8B", "org/New-70B", "org/New-1B"]) == {
        "org/New-8B": "OrgMS/New-8B",
        "org/New-70B": "OrgMS/New-70B",
        "org/New-1B": None,
    }
    assert ids.unresolved == ["org/New-1B"]


def test_a_mapping_to_what_modelscope_lacks_is_left_unresolved(tmp_path):
    path = tmp_path / "modelscope.yaml"
    path.write_text("models: {org/New-8B: Made/Up}")
    ids = importer.ModelScopeIds(FakeFetcher({}), path)
    assert ids.resolve_all(["org/New-8B"]) == {"org/New-8B": None}
    assert ids.unresolved == ["org/New-8B"]


def test_a_name_modelscope_has_no_repository_of_is_left_unresolved(tmp_path):
    ids = importer.ModelScopeIds(FakeFetcher({}), tmp_path / "none.yaml")
    assert ids.resolve_all(["org/Gone-1B"]) == {"org/Gone-1B": None}
    assert ids.unresolved == ["org/Gone-1B"]


def test_a_recipe_records_the_modelscope_ids_of_what_it_downloads(tmp_path):
    documents = {
        **upstream(),
        f"{MS}/api/v1/models/org/New-8B": ms_model("org/New-8B"),
        f"{MS}/api/v1/models/org/New-Draft": ms_model("OrgCN/New-Draft"),
    }
    document, _ = importer.import_recipes(
        FakeFetcher(documents),
        tmp_path / "recipes.yaml",
        None,
        TODAY,
        90,
        vllm_api=API,
        modelscope=importer.ModelScopeIds(FakeFetcher(documents), tmp_path / "x"),
    )

    (recipe,) = document["recipes"]
    # The draft model of the spec-decoding feature is one.
    assert recipe["modelscope_ids"] == {
        "org/New-8B": "org/New-8B",
        "org/New-Draft": "OrgCN/New-Draft",
    }
    assert list(recipe).index("modelscope_ids") == list(recipe).index("models") + 1


@pytest.mark.parametrize(
    "logo, flipped",
    [
        (_logo("RGBA", (0, 0, 0, 0), (255, 255, 255, 255)), True),
        (_logo("RGBA", (0, 0, 0, 0), (20, 20, 20, 255)), False),
        (_logo("RGB", (0, 0, 0), (255, 255, 255)), False),
    ],
)
def test_a_light_mark_on_a_transparent_logo_is_saved_dark_on_white(
    tmp_path, logo, flipped
):
    fetcher = FakeFetcher({f"{API}/providers/Org.png": logo})
    icon = importer.ProviderIcons(fetcher, {}, tmp_path, API).icon("Org")
    assert icon == "/static/catalog_icons/providers/Org.png"

    saved = (tmp_path / "providers" / "Org.png").read_bytes()
    assert (saved != logo) == flipped
    if flipped:
        image = Image.open(io.BytesIO(saved))
        assert image.mode == "RGB"
        assert image.getpixel((0, 0)) == (255, 255, 255)
        assert image.getpixel((3, 3)) == (0, 0, 0)


def test_multi_node_strategies_for_a_model_one_node_holds_are_left_out(tmp_path):
    document, report = run(upstream(), tmp_path / "recipes.yaml")
    (recipe,) = document["recipes"]

    assert {v["strategy"] for v in recipe["variants"]} == {
        "single_node_tp",
        "single_node_dep",
        "pd_cluster",
    }
    assert {v["hardware"]["id"] for v in recipe["variants"]} == {"h200"}
    assert "multi-node strategy for a model that fits one node" in (
        report.skipped.values()
    )


def test_a_pd_launch_is_the_gpustack_mode_with_each_roles_own_parameters(tmp_path):
    documents = upstream(model={"min_vllm_version": "0.20.0"})
    document, _ = run(documents, tmp_path / "recipes.yaml")
    (recipe,) = document["recipes"]
    pd = next(v for v in recipe["variants"] if v["strategy"] == "pd_cluster")
    roles = {r["name"]: r for r in pd["disaggregation"]["roles"]}

    assert pd["disaggregation"]["mode"] == "vllm-nixl"
    # The connector, ports, side channel and cards are the mode's to set.
    assert pd["backend_parameters"] == [
        "--data-parallel-size=8",
        "--enable-expert-parallel",
    ]
    assert pd["env"] == {}
    assert pd["default_features"] == ["tool_calling"]
    assert roles["prefill"]["backend_parameters"] == ["--max-num-batched-tokens=16384"]
    assert roles["decode"]["backend_parameters"] == ["--max-num-seqs=64"]
    assert (roles["prefill"]["gpu_count"], roles["decode"]["gpu_count"]) == (8, 8)
    # One worker per role.
    assert (pd["hardware"]["gpu_count"], pd["hardware"]["worker_count"]) == (8, 2)
    # GPUStack's mode runs from vLLM 0.27.1, above what the recipe needs.
    assert pd["backend_version"] == ">=0.27.1"
    assert pd["mode"] == "production"


def test_pd_roles_sharing_one_node_split_its_cards(tmp_path):
    documents = upstream()
    documents[f"{API}/org/New-8B/strategies/pd_cluster.json"] = pd_rendering(
        "org/New-8B",
        prefill={
            "nodes": 0,
            "poolGpus": 4,
            "argv": ["vllm", "serve", "m", "--tensor-parallel-size", "4"],
        },
        decode={
            "nodes": 0,
            "poolGpus": 4,
            "argv": ["vllm", "serve", "m", "--tensor-parallel-size", "4"],
        },
    )
    document, _ = run(documents, tmp_path / "recipes.yaml")
    (recipe,) = document["recipes"]
    pd = next(v for v in recipe["variants"] if v["strategy"] == "pd_cluster")

    assert (pd["hardware"]["gpu_count"], pd["hardware"].get("worker_count", 1)) == (
        8,
        1,
    )
    assert [r["gpu_count"] for r in pd["disaggregation"]["roles"]] == [4, 4]


@pytest.mark.parametrize(
    "launch, reason",
    [
        (
            {"hardware": "mi300x"},
            "no GPUStack PD mode for nixl with the vllm router on amd",
        ),
        (
            {"connector": "mooncake_ascend", "router": "ascend"},
            "no GPUStack PD mode for mooncake_ascend with the ascend router on nvidia",
        ),
        (
            {"prefill": {"poolGpus": 4}},
            "PD prefill parallelism disagrees with its cards",
        ),
    ],
)
def test_a_pd_launch_gpustack_cannot_set_up_as_written_is_left_out(
    tmp_path, launch, reason
):
    documents = upstream()
    documents[f"{API}/org/New-8B/strategies/pd_cluster.json"] = pd_rendering(
        "org/New-8B", **launch
    )
    document, report = run(documents, tmp_path / "recipes.yaml")
    (recipe,) = document["recipes"]

    assert "pd_cluster" not in {v["strategy"] for v in recipe["variants"]}
    assert reason in report.skipped.values()


@pytest.mark.parametrize("spread", ["oversized", "recommended"])
def test_a_model_one_node_does_not_hold_spans_workers_with_the_heads_command(
    tmp_path, spread
):
    if spread == "oversized":
        # Beyond the 8 × 141 GB of the largest single-node launch on H200.
        documents = upstream(
            variants={"default": {"precision": "bf16", "vram_minimum_gb": 1500}}
        )
    else:
        documents = upstream()
        multi = documents[f"{API}/org/New-8B/strategies/multi_node_tp.json"]
        documents[f"{API}/org/New-8B/hw/h200.json"].update(
            {k: multi[k] for k in ("strategy", "deploy_type", "node_count", "env")},
            argv=None,
            head_argv=multi["head_argv"],
        )
    document, _ = run(documents, tmp_path / "recipes.yaml")
    (recipe,) = document["recipes"]
    spanning = next(v for v in recipe["variants"] if v["strategy"] == "multi_node_tp")

    assert spanning["hardware"]["gpu_count"] == 8
    assert spanning["hardware"]["worker_count"] == 2
    # GPUStack wires the nodes together; upstream's placeholders go with that.
    assert spanning["backend_parameters"] == ["--tensor-parallel-size=16"]
    assert spanning["env"] == {}
    assert spanning["default_features"] == ["tool_calling"]
    assert (
        "worker_count"
        not in next(
            v for v in recipe["variants"] if v["strategy"] == "single_node_dep"
        )["hardware"]
    )


def test_a_configuration_on_a_non_release_image_asks_for_the_release_named(
    tmp_path,
):
    documents = upstream()
    documents[f"{API}/org/New-8B/hw/h200.json"][
        "docker_image"
    ] = "vllm/vllm-openai:new-8b-preview"
    document, _ = run(documents, tmp_path / "recipes.yaml")

    (recipe,) = document["recipes"]
    tp = next(v for v in recipe["variants"] if v["strategy"] == "single_node_tp")
    assert tp["backend_version"] == ">=0.30.0"


def test_a_configuration_on_a_non_release_image_naming_no_release_is_left_out(
    tmp_path,
):
    documents = upstream()
    documents[f"{API}/org/New-8B.json"]["model"].pop("min_vllm_version")
    documents[f"{API}/org/New-8B/hw/h200.json"][
        "docker_image"
    ] = "vllm/vllm-openai:new-8b-preview"
    document, _ = run(documents, tmp_path / "recipes.yaml")

    (recipe,) = document["recipes"]
    # The PD launch has an image of its own.
    assert {v["strategy"] for v in recipe["variants"]} == {
        "single_node_dep",
        "pd_cluster",
    }


@pytest.mark.parametrize(
    "image, min_version, vendor, expected",
    [
        ("vllm/vllm-openai:v0.31.0", None, "nvidia", (True, "0.31.0")),
        ("vllm/vllm-openai:qwen38", "0.17.0", "nvidia", (True, None)),
        ("vllm/vllm-openai-rocm:nightly", "0.17.0", "amd", (True, None)),
        ("vllm/vllm-openai:qwen38", None, "nvidia", (False, None)),
        # vllm-ascend numbers its versions on a line of its own.
        (
            "quay.io/ascend/vllm-ascend:nightly-main-a5",
            "0.17.0",
            "ascend",
            (False, None),
        ),
    ],
)
def test_a_non_release_image_runs_on_the_release_its_recipe_names(
    image, min_version, vendor, expected
):
    assert importer.engine_image(image, min_version, vendor) == expected


def test_a_nightly_recipe_is_left_out(tmp_path):
    documents = upstream(model={"nightly_required": True})
    document, report = run(documents, tmp_path / "recipes.yaml")

    assert document["recipes"] == []
    assert report.skipped["org/New-8B"] == "needs a nightly build"


def test_a_new_model_outside_the_window_is_not_added(tmp_path):
    document, report = run(upstream(created="2026-01-01"), tmp_path / "recipes.yaml")

    assert document["recipes"] == []
    assert report.added == []


def test_a_model_the_catalog_names_is_added_whatever_its_age(tmp_path):
    document, report = run(
        upstream(created="2026-01-01"),
        tmp_path / "recipes.yaml",
        catalog_repos={"org/new-8b", "someone/else"},
    )

    assert [r["name"] for r in document["recipes"]] == ["org/New-8B"]
    assert report.added == ["org/New-8B"]


def test_catalog_checkpoints_are_read_from_both_hubs(tmp_path):
    catalog = tmp_path / "catalog.yaml"
    catalog.write_text(
        yaml.safe_dump(
            {
                "model_sets": [
                    {
                        "name": "New-8B",
                        "specs": [
                            {"huggingface_repo_id": "Org/New-8B"},
                            {"model_scope_model_id": "Org/New-8B-FP8"},
                        ],
                    }
                ]
            }
        )
    )
    assert importer.load_catalog_repos([catalog, tmp_path / "missing.yaml"]) == {
        "org/new-8b",
        "org/new-8b-fp8",
    }


def test_a_synced_model_keeps_updating_after_it_ages_out_of_the_window(tmp_path):
    output = tmp_path / "recipes.yaml"
    first, _ = run(upstream(created="2026-10-01"), output)
    write(first, output)

    later = TODAY + datetime.timedelta(days=365)
    documents = upstream(created="2026-10-01")
    documents[f"{API}/org/New-8B.json"]["model"]["min_vllm_version"] = "0.40.0"
    second, report = run(documents, output, today=later)

    (recipe,) = second["recipes"]
    assert report.updated == ["org/New-8B"]
    assert recipe["first_synced_at"] == TODAY.isoformat()
    assert {v["backend_version"] for v in recipe["variants"]} == {">=0.40.0"}


def test_a_recipe_upstream_dropped_is_kept_as_last_synced(tmp_path):
    output = tmp_path / "recipes.yaml"
    first, _ = run(upstream(), output)
    write(first, output)

    documents = upstream()
    documents[f"{API}/models.json"] = []
    second, report = run(documents, output)

    assert second["recipes"] == first["recipes"]
    assert report.kept == ["org/New-8B"]


def test_an_ascend_configuration_takes_its_version_from_the_image(tmp_path):
    documents = upstream()
    recipe = documents[f"{API}/org/New-8B.json"]
    recipe["meta"]["hardware"] = {"ascend_910c": "verified"}
    recipe["recommended_command"]["by_hardware"] = {
        "ascend_910c": "/org/New-8B/hw/ascend_910c.json"
    }
    documents[f"{API}/org/New-8B/hw/ascend_910c.json"] = rendering(
        "ascend_910c",
        "single_node_tp",
        ["vllm", "serve", "org/New-8B", "--tensor-parallel-size", "4"],
        image="quay.io/ascend/vllm-ascend:v0.32.0rc1-a3",
    )
    document, _ = run(documents, tmp_path / "recipes.yaml")

    (variant,) = document["recipes"][0]["variants"]
    assert variant["backend_version"] == ">=0.32.0rc1"
    assert variant["hardware"]["vendor_variant"] == "a3"


COOKBOOK_PAGE = "cookbook/autoregressive/Org/New"

COOKBOOK_CONFIG = """\
// Images by hardware.
export const config = {
  modelName: "New",
  dockerImages: {
    h200: "lmsysorg/sglang:v0.5.22-cu130", // a release build
    "b200": "lmsysorg/sglang:dev-new",
    'gb300': "lmsysorg/sglang:latest",
    "h100": (sel) => "lmsysorg/sglang:dev",
  },
  curl: `{ "messages": [{"role": "user"}] }`,
};
"""


def cookbook_entry(hw, mode, gpus, flags, env=None, verified="unverified", **sel):
    selection = {"hw": hw, "variant": "new", "quant": "fp8", "strategy": mode, **sel}
    env = env or {}
    command = "".join(f"{key}={value} \\\n" for key, value in env.items())
    command += "sglang serve \\\n  " + " \\\n  ".join(flags)
    return {
        "hw": hw,
        "mode": mode,
        "verified": verified,
        "gpus": gpus,
        "env": env,
        "url": f"https://docs.sglang.io/{COOKBOOK_PAGE}#"
        + "&".join(f"{k}={v}" for k, v in selection.items()),
        "command": command,
    }


def cookbook(tmp_path, commands):
    """An sglang checkout holding the cookbook's exported commands, by repository,
    and the page and config they come from."""
    checkout = tmp_path / "sglang"
    exported = checkout / importer.SGLANG_COMMANDS
    exported.mkdir(parents=True)
    for repo_id, entries in commands.items():
        (exported / f"{repo_id.replace('/', '--')}.json").write_text(
            json.dumps(entries)
        )
    page = checkout / "docs" / f"{COOKBOOK_PAGE}.mdx"
    page.parent.mkdir(parents=True)
    page.write_text(
        '---\ntitle: New\n---\n'
        'import { config } from "/src/snippets/configs/org/new.jsx";\n'
        "<Deployment config={config} />\n"
    )
    config = checkout / importer.SGLANG_CONFIGS / "org" / "new.jsx"
    config.parent.mkdir(parents=True)
    config.write_text(COOKBOOK_CONFIG)
    return checkout


@pytest.mark.parametrize("sources", ["both", "vllm", "none"])
def test_excluded_checkpoints_are_removed_from_imports_and_retained_sources(
    tmp_path, monkeypatch, sources
):
    output = tmp_path / "recipes.yaml"
    old, current = "org/New-8B", "org/New-8B-1017"
    documents = upstream(
        variants={
            "default": {"model_id": current, "precision": "fp8"},
            "launch": {"model_id": old, "precision": "fp8"},
        }
    )
    documents[f"{HF}/api/models/{current}"] = {"createdAt": "2026-10-17T00:00:00Z"}
    for repo in (current, current.lower()):
        documents[f"{HF}/{repo}/resolve/main/config.json"] = CONFIG
    entries = [cookbook_entry("h200", "low-latency", 8, ["--tp 8"])]
    checkout = cookbook(tmp_path, {old: entries, current: entries})
    first, _ = run(documents, output, sglang=checkout)
    (original,) = first["recipes"]
    original["modelscope_ids"] = {old: old, current: current}
    write(first, output)

    excluded = tmp_path / "excluded.yaml"
    excluded.write_text(f"- {old.lower()}\n")
    monkeypatch.setattr(importer, "EXCLUDED_CHECKPOINTS_FILE", excluded)
    if sources == "none":
        documents[f"{API}/models.json"] = []
    later = TODAY + datetime.timedelta(days=365)
    document, report = run(
        documents, output, sglang=checkout if sources == "both" else None, today=later
    )
    (recipe,) = document["recipes"]
    assert recipe["name"] == current
    assert recipe["title"] == "New-8B-1017"
    assert recipe["home"] == f"{HF}/{current}"
    assert recipe["first_synced_at"] == TODAY.isoformat()
    assert recipe["upstream"] == original["upstream"]
    assert [m["repo_id"] for m in recipe["models"]] == [current]
    assert {v["backend"] for v in recipe["variants"]} == {"vLLM", "SGLang"}
    assert recipe["variants"] == [
        v for v in original["variants"] if v["repo_id"] == current
    ]
    assert report.skipped[old] == "excluded checkpoint"
    if sources == "none":
        assert report.kept == [current]
        assert recipe["model_created_at"] is None
        assert recipe["modelscope_ids"] == {current: current}
    else:
        assert report.updated == [current]
        assert recipe["model_created_at"] == "2026-10-17"


def test_an_excluded_only_recipe_is_neither_imported_nor_kept(tmp_path, monkeypatch):
    output = tmp_path / "recipes.yaml"
    original, _ = run(upstream(), output)
    write(original, output)
    monkeypatch.setattr(importer, "load_excluded_checkpoints", lambda: {"org/new-8b"})
    document, report = run(upstream(), output)
    assert document["recipes"] == []
    assert not report.kept


def test_the_sglang_cookbook_contributes_variants_of_the_same_model(tmp_path):
    h200 = cookbook_entry(
        "h200",
        "high-throughput",
        8,
        [
            "--trust-remote-code",
            "--model-path org/New-8B-FP8",
            "--tp 8",
            "--dp 8",
            "--enable-dp-attention",
            "--engram-config '{\"placement\": \"cpu\"}'",
            "--tool-call-parser new",
            "--host 0.0.0.0",
            "--port 30000",
        ],
        env={"SGLANG_X": "1"},
        verified="verified",
    )
    checkout = cookbook(
        tmp_path,
        {
            "org/New-8B-FP8": [
                h200,
                cookbook_entry("b200", "high-throughput", 8, ["--tp 8"]),
                cookbook_entry("xeon", "high-throughput", 8, ["--tp 8"]),
            ]
        },
    )
    document, report = run(upstream(), tmp_path / "recipes.yaml", sglang=checkout)

    # The quantized checkpoint joins the recipe of the model it quantizes.
    (recipe,) = document["recipes"]
    (sglang,) = [v for v in recipe["variants"] if v["backend"] == "SGLang"]
    assert sglang["name"] == "sglang:new-8b-fp8:h200:high-throughput"
    assert sglang["backend_version"] == ">=0.5.22"
    assert sglang["repo_id"] == "org/New-8B-FP8"
    assert sglang["quantization"] == "fp8"
    assert sglang["label"] == "New-8B-FP8"
    assert (sglang["strategy"], sglang["mode"]) == ("high-throughput", "throughput")
    assert sglang["verification"] == importer.VERIFIED
    assert sglang["hardware"]["gpu_count"] == 8
    assert sglang["backend_parameters"] == [
        "--trust-remote-code",
        "--tp=8",
        "--dp=8",
        "--enable-dp-attention",
        '--engram-config={"placement": "cpu"}',
    ]
    assert sglang["env"] == {"SGLANG_X": "1"}
    assert sglang["default_features"] == ["tool_calling"]
    assert sglang["origin"]["url"] == h200["url"]
    assert "org/New-8B-FP8" in {m["repo_id"] for m in recipe["models"]}
    assert report.skipped["org/New-8B-FP8:b200:high-throughput"] == (
        "non-release image lmsysorg/sglang:dev-new"
    )
    assert report.skipped["org/New-8B-FP8:xeon:high-throughput"] == (
        "hardware not mapped"
    )


def test_a_model_only_the_cookbook_has_runs_on_the_newest_release_for_latest(
    tmp_path,
):
    checkout = cookbook(
        tmp_path,
        {
            "org/Only-1B": [
                cookbook_entry("gb300", "low-latency", 1, ["--model-path org/Only-1B"]),
                # No image named: the page runs it on the dev build.
                cookbook_entry("mi355x", "low-latency", 1, ["--tp 1"]),
            ]
        },
    )
    documents = {
        **upstream(),
        f"{HF}/api/models/org/Only-1B": {"createdAt": "2026-11-01T00:00:00.000Z"},
    }
    document, report = run(
        documents, tmp_path / "recipes.yaml", sglang=checkout, release="0.5.23"
    )

    recipe = next(r for r in document["recipes"] if r["name"] == "org/Only-1B")
    (variant,) = recipe["variants"]
    assert variant["backend_version"] == ">=0.5.23"
    assert variant["hardware"]["id"] == "gb300"
    assert recipe["upstream"] == [
        {
            "source": importer.SOURCE_SGLANG,
            "url": f"https://docs.sglang.io/{COOKBOOK_PAGE}",
        }
    ]
    assert report.skipped["org/Only-1B:mi355x:low-latency"] == (
        "non-release image lmsysorg/sglang:dev"
    )


def test_checkpoints_joining_one_recipe_share_a_feature_with_the_same_flag(tmp_path):
    def group(repo_id, parser):
        flags = ["--tp 8", f"--tool-call-parser {parser}"]
        return importer.SGLangGroup(
            name=repo_id,
            commands={repo_id: [cookbook_entry("h200", "low-latency", 8, flags)]},
        )

    sglang = importer.SGLangImporter(
        cookbook(tmp_path, {}), importer.load_hardware(), importer.Report(), "0.5.23"
    )
    draft = importer.RecipeDraft(name="org/New-8B", title="New-8B")
    sglang.build(group("org/New-8B-0901", "new"), draft)
    sglang.build(group("org/New-8B-1001", "new"), draft)
    sglang.build(group("org/New-8B-1101", "newer"), draft)

    assert [f["args"] for f in draft.features] == [["--tool-call-parser=new"]]
    params = {v["repo_id"]: v["backend_parameters"] for v in draft.variants}
    assert params == {
        "org/New-8B-0901": ["--tp=8"],
        "org/New-8B-1001": ["--tp=8"],
        # Another parser than the recipe's feature stays in its own command.
        "org/New-8B-1101": ["--tp=8", "--tool-call-parser=newer"],
    }


def test_an_upstream_s_configurations_are_kept_once_it_no_longer_carries_them(
    tmp_path,
):
    output = tmp_path / "recipes.yaml"
    checkout = cookbook(
        tmp_path,
        {"org/New-8B": [cookbook_entry("h200", "low-latency", 8, ["--tp 8"])]},
    )
    first, _ = run(upstream(), output, sglang=checkout)
    importer.write_document(first, output)
    (checkout / importer.SGLANG_COMMANDS / "org--New-8B.json").unlink()

    document, _ = run(upstream(), output, sglang=checkout)

    (before,) = first["recipes"]
    (recipe,) = document["recipes"]
    assert recipe["variants"] == before["variants"]
    assert recipe["upstream"] == before["upstream"]


def test_a_config_s_images_are_read_from_its_string_entries():
    assert importer.js_string_map(COOKBOOK_CONFIG, "dockerImages") == {
        "h200": "lmsysorg/sglang:v0.5.22-cu130",
        "b200": "lmsysorg/sglang:dev-new",
        "gb300": "lmsysorg/sglang:latest",
    }
    assert importer.js_string_map(COOKBOOK_CONFIG, "missing") == {}


@pytest.mark.parametrize(
    "hardware_id, name, expected",
    [
        ("h800", "NVIDIA H800", True),
        ("h800", "NVIDIA H800 PCIe", True),
        ("h20-3e", "NVIDIA H20-3e", True),
        # A pattern for the H20 must not take an H200 for one.
        ("h20-3e", "NVIDIA H200", False),
        ("h200", "NVIDIA H20-3e", False),
        ("l20", "NVIDIA L20", True),
        ("l20", "NVIDIA L40S", False),
    ],
)
def test_the_hardware_map_tells_cards_apart(hardware_id, name, expected):
    entry = importer.hardware_entry(importer.load_hardware(), hardware_id, 1)
    device = linux_nvidia_26_H200_141gx8().status.gpu_devices[0]
    device = device.model_copy(update={"name": name})
    assert gpu_matches(RecipeHardware(**entry), device) is expected


@pytest.mark.parametrize(
    "repo_id, stem",
    [
        ("org/New-8B", "new-8b"),
        ("org/New-8B-FP8", "new-8b"),
        ("nvidia/DeepSeek-V4-Flash-NVFP4", "deepseek-v4-flash"),
        ("amd/MiniMax-M3.1-Flash-Quark-MXFP4", "minimax-m3.1-flash"),
        ("inclusionAI/Ling-3.0-flash-VL-fp4", "ling-3.0-flash-vl"),
    ],
)
def test_a_quantized_checkpoint_shares_its_model_s_stem(repo_id, stem):
    assert importer.model_stem(repo_id) == stem


@pytest.mark.parametrize(
    "tokens, expected",
    [
        (["--tp", "8", "--trust-remote-code"], ["--tp=8", "--trust-remote-code"]),
        (["--max-model-len=4096"], ["--max-model-len=4096"]),
        (["--seed", "-1"], ["--seed=-1"]),
        (["--a", "--b", "x"], ["--a", "--b=x"]),
    ],
)
def test_flags_are_paired_with_their_values(tokens, expected):
    assert importer.normalize_params(tokens) == expected


@pytest.mark.parametrize(
    "image, release, version",
    [
        (None, True, None),
        ("vllm/vllm-openai:latest", True, None),
        ("vllm/vllm-openai:v0.31.0", True, "0.31.0"),
        ("vllm/vllm-openai-rocm:v0.31.0", True, "0.31.0"),
        ("quay.io/ascend/vllm-ascend:v0.23.0-a5", True, "0.23.0"),
        ("vllm/vllm-openai:nightly", False, None),
        ("vllm/vllm-openai-rocm:nightly-92044241", False, None),
        ("vllm/vllm-openai:qwen38", False, None),
        ("quay.io/ascend/vllm-ascend:nightly-main-a5", False, None),
        ("eugr/spark-vllm-b12x:latest", False, None),
    ],
)
def test_only_release_images_are_imported(image, release, version):
    assert importer.release_image_version(image) == (release, version)


OMNI_FLOORS = {"nvidia": "0.27.1", "amd": "0.29.0"}


@pytest.fixture
def omni_floors(monkeypatch):
    """The lowest vLLM version GPUStack's runner images ship vLLM-Omni in."""
    monkeypatch.setattr(importer, "omni_floors", lambda: dict(OMNI_FLOORS))


def omni_upstream(hf_id="org/Video-14B", hardware=None, tasks=None, **overrides):
    """A one-recipe vLLM API for a video model, which the site renders per
    hardware, variant and task on request."""
    tasks = tasks or [
        {"id": "t2v", "label": "Text to Video"},
        {"id": "i2v", "key": "first_frame", "label": "First Frame"},
    ]
    meta = {"title": "Video-14B", "provider": "Org", "tasks": ["omni"]}
    if hardware:
        meta["hardware"] = hardware
    recipe = {
        "hf_id": hf_id,
        "meta": meta,
        "model": {"min_vllm_version": "0.28.0"},
        "source": {"sha": "abc123"},
        "variants": {"default": {"precision": "bf16", "vram_minimum_gb": 40}},
        "omni": {"tasks": tasks},
    }
    recipe.update(overrides)
    return {
        f"{API}/models.json": [{"hf_id": hf_id, "json": f"/{hf_id}.json"}],
        f"{API}/taxonomy.json": {"hardware_profiles": {}},
        f"{API}/strategies.json": {},
        f"{API}/{hf_id}.json": recipe,
        f"{HF}/api/models/{hf_id}": {"createdAt": "2026-10-01T00:00:00.000Z"},
    }


def render_omni(documents, task, command, hardware=None, env=None, selected=None):
    """The site's rendering of one configuration; ``selected`` is what it
    rendered instead, where it falls back to its default."""
    hf_id = documents[f"{API}/models.json"][0]["hf_id"]
    query = {"variant": "default", "task": task}
    if hardware:
        query["hardware"] = hardware
    url = f"{API}/{hf_id}.json?{importer.urllib.parse.urlencode(query)}"
    documents[url] = {
        "command": command,
        "env": env or {},
        "selection": {**query, "hardware": hardware or "h200", **(selected or {})},
    }


def test_an_omni_model_takes_each_task_the_site_renders_on_its_hardware(
    tmp_path, omni_floors
):
    documents = omni_upstream(hardware={"h200": "verified"})
    render_omni(
        documents,
        "t2v",
        "vllm serve org/Video-14B \\\n  --host 0.0.0.0 \\\n  --vae-use-tiling"
        " \\\n  --port 8000 \\\n  --omni",
        hardware="h200",
        env={"VLLM_WORKER_MULTIPROC_METHOD": "spawn"},
    )
    render_omni(
        documents,
        "first_frame",
        "vllm serve /path/to/Video-14B --task-type fl2va --omni",
        hardware="h200",
    )
    document, _ = run(documents, tmp_path / "recipes.yaml")

    (recipe,) = document["recipes"]
    assert recipe["categories"] == ["video"]
    assert recipe["upstream"][0]["source"] == importer.SOURCE_VLLM_OMNI
    assert recipe["capabilities"] == ["T2V", "I2V"]
    variants = {v["strategy"]: v for v in recipe["variants"]}
    t2v = variants["t2v"]
    assert t2v["backend_parameters"] == ["--vae-use-tiling", "--omni"]
    assert t2v["env"] == {"VLLM_WORKER_MULTIPROC_METHOD": "spawn"}
    assert t2v["strategy_short"] == "Text to Video"
    assert t2v["hardware"]["id"] == "h200"
    assert t2v["verification"] == importer.VERIFIED
    # The recipe's own floor is above the first GPUStack image with vLLM-Omni.
    assert t2v["backend_version"] == ">=0.28.0"
    # A path left to the operator is the recipe's checkpoint.
    first_frame = variants["first_frame"]
    assert first_frame["repo_id"] == "org/Video-14B"
    assert first_frame["backend_parameters"] == ["--task-type=fl2va", "--omni"]


def test_tasks_one_command_serves_alike_are_one_configuration(tmp_path, omni_floors):
    documents = omni_upstream(hardware={"h200": "verified"})
    for task in ("t2v", "first_frame"):
        render_omni(documents, task, "vllm serve org/Video-14B --omni", "h200")
    document, _ = run(documents, tmp_path / "recipes.yaml")

    (recipe,) = document["recipes"]
    (variant,) = recipe["variants"]
    # Serving every task, it needs none named.
    assert variant["strategy"] is None
    assert "strategy_short" not in variant or not variant["strategy_short"]


def test_an_omni_model_declaring_no_hardware_takes_its_default_rendering_on_any(
    tmp_path, omni_floors
):
    documents = omni_upstream(tasks=["t2v"])
    render_omni(
        documents,
        "t2v",
        "vllm serve org/Video-14B --deploy-config vllm_omni/deploy/video.yaml --omni",
    )
    document, _ = run(documents, tmp_path / "recipes.yaml")

    (recipe,) = document["recipes"]
    (variant,) = recipe["variants"]
    assert variant["hardware"] is None
    assert variant["verification"] == importer.PROVIDED
    assert variant["vram_gb"] == 40
    # As recent as the vendor shipping vLLM-Omni latest needs.
    assert variant["backend_version"] == ">=0.29.0"
    # Named as vLLM-Omni finds it in its own package, wherever it runs from.
    assert variant["backend_parameters"] == ["--deploy-config=video.yaml", "--omni"]


@pytest.mark.parametrize(
    "command, overrides, selected, reason",
    [
        (
            "vllm serve org/Video-14B --omni",
            {},
            {"hardware": "b300"},
            "not rendered for this hardware",
        ),
        (
            "vllm serve org/Video-14B --omni",
            {"model": {"docker_image": {"nvidia": "vllm/vllm-omni:video-14b"}}},
            None,
            "non-release image vllm/vllm-omni:video-14b",
        ),
        (
            "vllm serve org/Video-14B --num-gpus 4 --usp 2 --cfg-parallel-size 2"
            " --omni",
            {},
            None,
            "4 GPUs that its parallelism flags do not multiply to",
        ),
        (
            "vllm serve org/Video-14B --lora /path/to/lora --omni",
            {},
            None,
            "parameter left to the operator",
        ),
    ],
)
def test_an_omni_configuration_gpustack_cannot_run_as_rendered_is_left_out(
    tmp_path, omni_floors, command, overrides, selected, reason
):
    documents = omni_upstream(hardware={"h200": "verified"}, tasks=["t2v"], **overrides)
    render_omni(documents, "t2v", command, "h200", selected=selected)
    document, report = run(documents, tmp_path / "recipes.yaml")

    assert all(not r["variants"] for r in document["recipes"])
    assert report.skipped["org/Video-14B:default:h200:t2v"] == reason


def test_an_omni_model_on_hardware_no_gpustack_image_serves_it_on_is_left_out(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(importer, "omni_floors", lambda: {"amd": "0.29.0"})
    documents = omni_upstream(hardware={"h200": "verified"}, tasks=["t2v"])
    render_omni(documents, "t2v", "vllm serve org/Video-14B --omni", "h200")
    _, report = run(documents, tmp_path / "recipes.yaml")

    assert report.skipped["org/Video-14B:default:h200:t2v"] == (
        "no GPUStack vLLM image with vLLM-Omni on nvidia"
    )


def test_a_speech_to_speech_model_is_left_out(tmp_path, omni_floors):
    documents = omni_upstream(tasks=[{"id": "a2a", "label": "Speech"}])
    document, report = run(documents, tmp_path / "recipes.yaml")

    assert document["recipes"] == []
    assert report.skipped["org/Video-14B"] == "no omni task GPUStack serves"


@pytest.mark.parametrize("omni_window_days, added", [(None, False), (365, True)])
def test_an_omni_model_may_be_given_a_window_of_its_own(
    tmp_path, omni_floors, omni_window_days, added
):
    documents = omni_upstream(tasks=["t2v"])
    render_omni(documents, "t2v", "vllm serve org/Video-14B --omni")
    documents[f"{HF}/api/models/org/Video-14B"] = {
        "createdAt": "2026-03-01T00:00:00.000Z"
    }

    document, _ = importer.import_recipes(
        FakeFetcher(documents),
        tmp_path / "recipes.yaml",
        None,
        TODAY,
        90,
        vllm_api=API,
        omni_window_days=omni_window_days,
    )

    assert bool(document["recipes"]) is added


# --- Hygon inference cookbook ------------------------------------------------


def _hygon_docker_images():
    base = "harbor.sourcefind.cn:5443/hcu/admin/base"
    rows = [
        (
            "vLLM",
            "0.18",
            "BW1100 / BW1000 / K100_AI",
            "mlx",
            f"`docker pull {base}/vllm:0.18.1-ubuntu22.04-dtk26.04-py3.10`",
        ),
        (
            "vLLM",
            "0.18-hotfix",
            "BW1100 / BW1000 / K100_AI",
            "mlx",
            f"`docker pull {base}/custom:vllm0.18.1-hotfix-ubuntu22.04-dtk2604-py3.10`",
        ),
        (
            "vLLM",
            "0.28.1",
            "BW1100 / BW1000 / BW100 / K100_AI",
            "mlx / shca",
            f"`docker pull {base}/vllm:0.28.1-ubuntu22.04-dtk2610-py3.12`",
        ),
        (
            "vLLM",
            "0.28.1",
            "BW1000",
            "shca(sf_b075)",
            f"`docker pull {base}/vllm:0.28.1-ubuntu22.04-dtk2610-py3.12-sf_b075`",
        ),
        (
            "SGLang",
            "0.5.18",
            "BW1100 / BW1000 / BW100 / K100_AI",
            "mlx",
            f"`docker pull {base}/sglang:0.5.18-ubuntu22.04-dtk26041-py3.10`",
        ),
    ]
    header = "| 框架 | 版本号 | 适用硬件 | 网卡类型 | 推荐镜像 |\n| --- | --- | --- | --- | --- |\n"
    return header + "".join(f"| {' | '.join(r)} |\n" for r in rows)


def _hygon_table(rows):
    header = (
        "| 模型 | 量化方式 | 框架版本 | 硬件型号 | 显存容量 | 卡数 | 部署方式 | 网卡型号 | 启动命令 |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
    )
    return header + "".join(f"| {' | '.join(r)} |\n" for r in rows)


def _ms_link(repo_id):
    return f"[{repo_id}](https://www.modelscope.cn/models/{repo_id})"


def _ver_link(ver, target="../docker_images.md"):
    return f"[{ver}]({target})"


def _cmd_link(anchor):
    return f"[**`>_`**](#{anchor})"


def write_hygon_checkout(root, vllm_docs=None, sglang_docs=None):
    docs = root / "docs" / "model-deployment"
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "docker_images.md").write_text(_hygon_docker_images(), encoding="utf-8")
    for subdir, mapping in (("vllm", vllm_docs or {}), ("sglang", sglang_docs or {})):
        if not mapping:
            continue
        target = docs / subdir
        target.mkdir(parents=True, exist_ok=True)
        for name, content in mapping.items():
            (target / name).write_text(content, encoding="utf-8")
    return root


def test_hygon_cookbook_merges_quantized_models_and_selects_latest_version(tmp_path):
    vllm_table = _hygon_table(
        [
            (
                _ms_link("org/New-8B"),
                "BF16",
                _ver_link("0.28.1"),
                "BW1100",
                "96G",
                "1",
                "TP1",
                "mlx",
                _cmd_link("new-8b-bf16-vllm-0281-bw1100-96g"),
            ),
            (
                "",
                "BF16",
                _ver_link("0.28.1"),
                "BW1100",
                "144G",
                "1",
                "TP1",
                "mlx",
                _cmd_link("new-8b-bf16-vllm-0281-bw1100-144g"),
            ),
            (
                "",
                "BF16",
                "0.18",
                "BW1100",
                "144G",
                "1",
                "TP1",
                "mlx",
                _cmd_link("new-8b-bf16-vllm-018-bw1100"),
            ),
            (
                "",
                "BF16",
                _ver_link("0.18-hotfix"),
                "BW1000",
                "64G",
                "1",
                "TP1",
                "mlx",
                _cmd_link("new-8b-bf16-vllm-018-bw1100"),
            ),
            (
                "",
                "BF16",
                _ver_link("0.28.1"),
                "BW1000",
                "64G",
                "1",
                "TP1",
                "shca(sf_b075)",
                _cmd_link("new-8b-bf16-vllm-0281-bw1100-96g"),
            ),
            (
                _ms_link("hygon/New-8B-Channel-INT8-w8a8"),
                "INT8 W8A8",
                _ver_link("0.28.1"),
                "K100_AI",
                "64G",
                "2",
                "TP2",
                "mlx",
                _cmd_link("new-8b-w8a8-k100"),
            ),
        ]
    )
    vllm_md = (
        "# New-8B on vLLM\n\n## 模型列表\n\n"
        + vllm_table
        + """
## 启动命令

### New-8B BF16 vLLM 0.28.1 BW1100 96G

```bash
export VLLM_KV_CACHE_LAYOUT=HND
export VLLM_USE_MODELSCOPE=1
export HIP_VISIBLE_DEVICES=0

vllm serve org/New-8B \\
  --trust-remote-code \\
  --tensor-parallel-size 1 \\
  --enable-auto-tool-choice \\
  --tool-call-parser new \\
  --host 0.0.0.0 \\
  --port 8000
```

### New-8B BF16 vLLM 0.28.1 BW1100 144G

```bash
export VLLM_KV_CACHE_LAYOUT=HND

vllm serve org/New-8B \\
  --trust-remote-code \\
  --tensor-parallel-size 1
```

### New-8B BF16 vLLM 0.18 BW1100

```bash
export VLLM_HCU_USE_FLASH_ATTN=1

vllm serve org/New-8B --tensor-parallel-size 1
```

### New-8B w8a8 K100

```bash
export VLLM_HCU_USE_CUSTOM_OPS=0

vllm serve hygon/New-8B-Channel-INT8-w8a8 \\
  --trust-remote-code \\
  --tensor-parallel-size 2 \\
  --enable-auto-tool-choice \\
  --tool-call-parser new
```
"""
    )
    sglang_table = _hygon_table(
        [
            (
                _ms_link("hygon/New-8B-Channel-INT8-w8a8"),
                "INT8 W8A8",
                _ver_link("0.5.18"),
                "BW100",
                "64G",
                "2",
                "TP2",
                "mlx",
                _cmd_link("new-8b-sglang-bw100"),
            )
        ]
    )
    sglang_md = (
        "# New-8B on SGLang\n\n## 模型列表\n\n"
        + sglang_table
        + """
## 启动命令

### New-8B SGLang BW100

```bash
export HIP_VISIBLE_DEVICES=0,1
export SGLANG_USE_LIGHTOP=1
export SGLANG_TORCH_PROFILER_DIR=/workspace/prof
export SGLANG_HOST_IP=$(hostname -I 2>/dev/null | awk '{print $1}')
sysctl -w kernel.numa_balancing=0
unset NCCL_TOPO_FILE

sglang serve \\
  --model-path hygon/New-8B-Channel-INT8-w8a8 \\
  --trust-remote-code \\
  --trust-remote-code \\
  --tp-size 2 \\
  --numa-node 3 1 \\
  --quantization w8a8_int8
```
"""
    )
    hygon_dir = write_hygon_checkout(
        tmp_path / "hygon",
        vllm_docs={"new-8b.md": vllm_md},
        sglang_docs={"new-8b.md": sglang_md},
    )
    documents = {
        **upstream(),
        f"{MS}/models/hygon/New-8B-Channel-INT8-w8a8/resolve/master/config.json": {
            **CONFIG,
            "quantization_config": {"quant_method": "w8a8_int8"},
        },
    }

    document, report = importer.import_recipes(
        FakeFetcher(documents),
        tmp_path / "recipes.yaml",
        None,
        TODAY,
        90,
        vllm_api=API,
        hygon_checkout=hygon_dir,
    )

    (recipe,) = document["recipes"]
    assert recipe["name"] == "org/New-8B"
    hygon_variants = [
        v for v in recipe["variants"] if v["origin"]["source"] == importer.SOURCE_HYGON
    ]
    assert len(hygon_variants) == 3

    by_hw = {(v["backend"], v["hardware"]["id"]): v for v in hygon_variants}
    bw1100 = by_hw[("vLLM", "bw1100")]
    assert bw1100["repo_id"] == "org/New-8B"
    assert "source" not in bw1100
    assert bw1100["backend_version"] == ">=0.28.1"
    assert bw1100["env"] == {"VLLM_KV_CACHE_LAYOUT": "HND"}
    assert "tool_calling" in bw1100["default_features"]
    assert "--host=0.0.0.0" not in bw1100["backend_parameters"]

    k100 = by_hw[("vLLM", "k100_ai")]
    assert k100["repo_id"] == "hygon/New-8B-Channel-INT8-w8a8"
    assert k100["source"] == "model_scope"
    assert k100["quantization"] == "int8"
    assert k100["hardware"]["gpu_count"] == 2

    bw100 = by_hw[("SGLang", "bw100")]
    assert bw100["backend_version"] == ">=0.5.18"
    assert bw100["source"] == "model_scope"
    assert bw100["env"] == {"SGLANG_USE_LIGHTOP": "1"}
    assert bw100["backend_parameters"] == [
        "--trust-remote-code",
        "--tp-size=2",
        "--quantization=w8a8_int8",
    ]
    assert importer.SOURCE_HYGON in document["sources"]
    assert "non-release version 0.18-hotfix" in report.skipped.values()
    assert "unsupported NIC variant" in report.skipped.values()


def test_hygon_cookbook_multi_node_and_skips(tmp_path):
    table = _hygon_table(
        [
            (
                _ms_link("org/New-8B"),
                "BF16",
                _ver_link("0.5.18"),
                "BW1000",
                "64G",
                "16",
                "PP2TP8",
                "mlx",
                _cmd_link("multi-node"),
            ),
            (
                "",
                "BF16",
                _ver_link("0.5.18"),
                "BW1000",
                "64G",
                "8",
                "TP8",
                "mlx",
                _cmd_link("local-cfg"),
            ),
            (
                "",
                "BF16",
                _ver_link("0.5.18"),
                "BW1000",
                "64G",
                "16",
                "TP8+TP8",
                "mlx",
                _cmd_link("pd-case"),
            ),
            (
                "",
                "BF16",
                _ver_link("0.5.18", "../sglang_custom_docker_images.md"),
                "BW1100",
                "144G",
                "8",
                "TP8",
                "mlx",
                _cmd_link("multi-node"),
            ),
            (
                "",
                "BF16",
                _ver_link("0.5.18"),
                "scaleX40-3G",
                "144G",
                "8",
                "TP8",
                "mlx",
                _cmd_link("multi-node"),
            ),
        ]
    )
    sglang_md = (
        "# Multi on SGLang\n\n## 模型列表\n\n"
        + table
        + """
## 启动命令

### Multi Node

#### Node 0

```bash
export GLOO_SOCKET_IFNAME=ens47f0np0
export SGLANG_USE_LIGHTOP=1

sglang serve \\
  --model-path org/New-8B \\
  --dist-init-addr '<node0_ip>:5000' \\
  --nnodes 2 \\
  --node-rank 0 \\
  --host '<node0_ip>' \\
  --tp-size 8 \\
  --pp-size 2
```

#### Node 1

```bash
sglang serve --model-path org/New-8B --nnodes 2 --node-rank 1 --tp-size 8 --pp-size 2
```

### Local Cfg

```bash
sglang serve --model-path org/New-8B --tp-size 8 --ep-config configs/ep.json
```

### PD Case

```bash
sglang serve --model-path org/New-8B --tp-size 8 --disaggregation-mode prefill
```
"""
    )
    hygon_dir = write_hygon_checkout(
        tmp_path / "hygon", sglang_docs={"multi.md": sglang_md}
    )
    document, report = importer.import_recipes(
        FakeFetcher(upstream()),
        tmp_path / "recipes.yaml",
        None,
        TODAY,
        90,
        vllm_api=API,
        hygon_checkout=hygon_dir,
    )

    (recipe,) = document["recipes"]
    hygon_variants = [
        v for v in recipe["variants"] if v["origin"]["source"] == importer.SOURCE_HYGON
    ]
    assert len(hygon_variants) == 1
    multi = hygon_variants[0]
    assert multi["hardware"]["gpu_count"] == 8
    assert multi["hardware"]["worker_count"] == 2
    assert multi["strategy"] == "multi_node_tp_pp"
    assert multi["strategy_label"] == "Multi-node Tensor Parallel + Pipeline Parallel"
    assert multi["env"] == {"SGLANG_USE_LIGHTOP": "1"}
    assert multi["backend_parameters"] == ["--tp-size=8", "--pp-size=2"]
    reasons = set(report.skipped.values())
    assert {
        "references local config file",
        "PD disaggregation not supported",
        "custom docker image",
        "hardware not mapped",
    } <= reasons


@pytest.mark.parametrize(
    "created_date, has_config, expected_added",
    [
        # Recent public ModelScope model within the 90-day window.
        ((2026, 11, 1), True, True),
        # Older than the 90-day window.
        ((2025, 1, 1), True, False),
        # Missing public config.json.
        ((2026, 11, 1), False, False),
    ],
)
def test_hygon_only_modelscope_model_follows_window_and_public_config_rules(
    tmp_path, created_date, has_config, expected_added
):
    created_ts = int(
        datetime.datetime(*created_date, tzinfo=datetime.timezone.utc).timestamp()
    )
    table = _hygon_table(
        [
            (
                _ms_link("hygon/HygonOnly-7B"),
                "BF16",
                _ver_link("0.28.1"),
                "BW1000",
                "64G",
                "1",
                "TP1",
                "mlx",
                _cmd_link("hygononly"),
            )
        ]
    )
    vllm_md = (
        "# HygonOnly on vLLM\n\n## 模型列表\n\n"
        + table
        + """
## 启动命令

### HygonOnly

```bash
vllm serve hygon/HygonOnly-7B --tensor-parallel-size 1
```
"""
    )
    hygon_dir = write_hygon_checkout(
        tmp_path / "hygon", vllm_docs={"hygononly.md": vllm_md}
    )
    documents = {
        f"{API}/models.json": [],
        f"{API}/taxonomy.json": {"hardware_profiles": {}},
        f"{API}/strategies.json": {},
        f"{MS}/api/v1/models/hygon/HygonOnly-7B": {
            "Code": 200,
            "Data": {
                "Path": "hygon",
                "Name": "HygonOnly-7B",
                "IsAccessible": 1,
                "CreatedTime": created_ts,
                "License": "Apache License 2.0",
            },
        },
    }
    if has_config:
        documents[f"{MS}/models/hygon/HygonOnly-7B/resolve/master/config.json"] = CONFIG

    document, _ = importer.import_recipes(
        FakeFetcher(documents),
        tmp_path / "recipes.yaml",
        None,
        TODAY,
        90,
        vllm_api=API,
        hygon_checkout=hygon_dir,
    )

    assert bool(document["recipes"]) is expected_added
    if expected_added:
        (recipe,) = document["recipes"]
        assert recipe["name"] == "hygon/HygonOnly-7B"
        assert recipe["home"] == f"{MS}/models/hygon/HygonOnly-7B"
        assert recipe["variants"][0]["source"] == "model_scope"


def test_hygon_modelscope_org_alias_canonicalizes_to_hf_org(tmp_path):
    table = _hygon_table(
        [
            (
                _ms_link("ZhipuAI/GLM-5"),
                "BF16",
                _ver_link("0.28.1"),
                "BW1100",
                "144G",
                "8",
                "TP8",
                "mlx",
                _cmd_link("glm5-bf16"),
            ),
            (
                _ms_link("hygon/GLM-5-Mixed-w4a8"),
                "INT4 W4A8",
                _ver_link("0.28.1"),
                "BW1000",
                "64G",
                "8",
                "TP8",
                "mlx",
                _cmd_link("glm5-w4a8"),
            ),
        ]
    )
    vllm_md = (
        "# GLM-5 on vLLM\n\n## 模型列表\n\n"
        + table
        + """
## 启动命令

### GLM5 BF16

```bash
vllm serve ZhipuAI/GLM-5 --tensor-parallel-size 8
```

### GLM5 W4A8

```bash
vllm serve hygon/GLM-5-Mixed-w4a8 --tensor-parallel-size 8
```
"""
    )
    hygon_dir = write_hygon_checkout(
        tmp_path / "hygon", vllm_docs={"glm-5.md": vllm_md}
    )
    documents = {
        f"{API}/models.json": [],
        f"{API}/taxonomy.json": {"hardware_profiles": {}},
        f"{API}/strategies.json": {},
        f"{HF}/api/models/zai-org/GLM-5": {"createdAt": "2026-10-01T00:00:00.000Z"},
        f"{HF}/zai-org/GLM-5/resolve/main/config.json": CONFIG,
        f"{MS}/models/hygon/GLM-5-Mixed-w4a8/resolve/master/config.json": {
            **CONFIG,
            "quantization_config": {"quant_method": "w4a8"},
        },
    }
    document, _ = importer.import_recipes(
        FakeFetcher(documents),
        tmp_path / "recipes.yaml",
        None,
        TODAY,
        90,
        vllm_api=API,
        hygon_checkout=hygon_dir,
    )

    (recipe,) = document["recipes"]
    assert recipe["name"] == "zai-org/GLM-5"
    assert recipe["home"] == f"{HF}/zai-org/GLM-5"
    by_repo = {v["repo_id"]: v for v in recipe["variants"]}
    assert "source" not in by_repo["zai-org/GLM-5"]
    assert by_repo["hygon/GLM-5-Mixed-w4a8"]["source"] == "model_scope"


def test_hygon_cookbook_rejects_host_path_env_and_strips_self_tokenizer(tmp_path):
    sglang_table = _hygon_table(
        [
            (
                _ms_link("hygon/New-8B-Channel-INT8-w8a8"),
                "INT8 W8A8",
                _ver_link("0.5.18"),
                "BW1100",
                "144G",
                "8",
                "TP8",
                "mlx",
                _cmd_link("host-path-env"),
            ),
            (
                "",
                "INT8 W8A8",
                _ver_link("0.5.18"),
                "BW1000",
                "64G",
                "8",
                "TP8",
                "mlx",
                _cmd_link("self-tokenizer"),
            ),
            (
                "",
                "INT8 W8A8",
                _ver_link("0.5.18"),
                "K100_AI",
                "64G",
                "8",
                "TP8",
                "mlx",
                _cmd_link("other-hygon-tokenizer"),
            ),
        ]
    )
    sglang_md = (
        "# New-8B on SGLang\n\n## 模型列表\n\n"
        + sglang_table
        + """
## 启动命令

### Host Path Env

```bash
export ROCSHMEM_TOPO_FILE_FORCE=/xxx/topo.config
export HIPBLASLT_TUNING_OVERRIDE_FILE=/xxxxx/ep16.config

sglang serve --model-path hygon/New-8B-Channel-INT8-w8a8 --tp-size 8
```

### Self Tokenizer

```bash
sglang serve \\
  --model-path hygon/New-8B-Channel-INT8-w8a8 \\
  --tokenizer-path hygon/New-8B-Channel-INT8-w8a8 \\
  --tp-size 8
```

### Other Hygon Tokenizer

```bash
sglang serve \\
  --model-path hygon/New-8B-Channel-INT8-w8a8 \\
  --tokenizer-path hygon/Other-Tokenizer \\
  --tp-size 8
```
"""
    )
    hygon_dir = write_hygon_checkout(
        tmp_path / "hygon", sglang_docs={"new-8b.md": sglang_md}
    )
    documents = {
        **upstream(),
        f"{MS}/models/hygon/New-8B-Channel-INT8-w8a8/resolve/master/config.json": CONFIG,
    }
    document, report = importer.import_recipes(
        FakeFetcher(documents),
        tmp_path / "recipes.yaml",
        None,
        TODAY,
        90,
        vllm_api=API,
        hygon_checkout=hygon_dir,
    )

    (recipe,) = document["recipes"]
    hygon_variants = [
        v for v in recipe["variants"] if v["origin"]["source"] == importer.SOURCE_HYGON
    ]
    assert len(hygon_variants) == 1
    kept = hygon_variants[0]
    assert kept["hardware"]["id"] == "bw1000"
    assert kept["backend_parameters"] == ["--tp-size=8"]
    reasons = set(report.skipped.values())
    assert {
        "references local config file",
        "references external ModelScope tokenizer",
    } <= reasons


def test_hygon_cookbook_parser_edge_cases(tmp_path):
    # Positional tokens after multi-value flags must not be deduplicated, and
    # --numa-node=<val> must not consume the following non-flag token.
    params, _, err = importer._clean_hygon_params(
        "SGLang",
        [
            "--tp-size",
            "8",
            "--numa-node=0",
            "--cuda-graph-bs-decode",
            "1",
            "2",
            "4",
            "--other-bs",
            "2",
            "4",
            "--trust-remote-code",
            "--trust-remote-code",
        ],
        "org/New-8B",
    )
    assert err is None
    assert params == [
        "--tp-size=8",
        "--cuda-graph-bs-decode=1",
        "2",
        "4",
        "--other-bs=2",
        "4",
        "--trust-remote-code",
    ]

    # Empty image column in docker_images.md and null org alias must not crash.
    docs = tmp_path / "hygon" / "docs" / "model-deployment"
    docs.mkdir(parents=True)
    (docs / "docker_images.md").write_text(
        _hygon_docker_images() + "| vLLM | 0.99 | BW1000 | mlx | `` |\n",
        encoding="utf-8",
    )
    # Table header and unlinked model cell reset current_repo instead of
    # attributing rows to the previous checkpoint.
    vllm_md = (
        "# Edge\n\n## 模型列表\n\n"
        + _hygon_table(
            [
                (
                    _ms_link("org/New-8B"),
                    "BF16",
                    _ver_link("0.28.1"),
                    "BW1000",
                    "64G",
                    "1",
                    "TP1",
                    "mlx",
                    _cmd_link("cmd1"),
                ),
                (
                    "UnlinkedModel",
                    "BF16",
                    _ver_link("0.28.1"),
                    "BW1100",
                    "96G",
                    "1",
                    "TP1",
                    "mlx",
                    _cmd_link("cmd1"),
                ),
            ]
        )
        + "\n## 第二个表\n\n"
        + _hygon_table(
            [
                (
                    "",
                    "BF16",
                    _ver_link("0.28.1"),
                    "K100_AI",
                    "64G",
                    "1",
                    "TP1",
                    "mlx",
                    _cmd_link("cmd1"),
                )
            ]
        )
        + "\n## 启动命令\n\n### cmd1\n\n```bash\n"
        + "vllm serve org/New-8B --tensor-parallel-size 1\n```\n"
    )
    (docs / "vllm").mkdir()
    (docs / "vllm" / "edge.md").write_text(vllm_md, encoding="utf-8")

    hygon = importer.HygonImporter(
        tmp_path / "hygon", importer.load_hardware(), importer.Report()
    )
    groups = hygon.groups(set())
    assert len(groups) == 1
    assert [entry["hardware_id"] for entry in groups[0].launches["org/New-8B"]] == [
        "bw1000"
    ]

    ms_yaml = tmp_path / "modelscope.yaml"
    ms_yaml.write_text("organizations:\n  org: null\n  zai-org: ZhipuAI\n")
    assert importer._reverse_modelscope_orgs(ms_yaml) == {"zhipuai": "zai-org"}

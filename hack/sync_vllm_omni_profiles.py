#!/usr/bin/env python3
"""Extract vLLM-Omni default stage memory/device profiles into gpustack/assets.

Extracts only the stable scheduling fields needed by GPUStack (``stage_id``,
``type``, ``devices``, ``gpu_memory_utilization``, platform overrides,
``base_config`` inheritance, and ``config_variants``), deliberately excluding
upstream parallel-config internals so the bundled snapshot stays compact and
resilient across vLLM-Omni releases.

Usage:
    python3 hack/sync_vllm_omni_profiles.py --ref v0.34.0
    python3 hack/sync_vllm_omni_profiles.py --source-dir /path/to/vllm-omni
"""

from __future__ import annotations

import argparse
import ast
import io
import os
from pathlib import Path
import tarfile
import tempfile
from typing import Any, Dict, List, Optional, Tuple
import urllib.request
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = REPO_ROOT / "gpustack" / "assets" / "vllm-omni-profiles.yaml"
DEFAULT_REF = "v0.34.0"
UPSTREAM_REPO = "vllm-project/vllm-omni"

_SUPPORTED_PLATFORMS = ("cuda", "npu", "rocm", "musa", "xpu")


def _download_tarball(ref: str, dest: Path) -> Path:
    url = f"https://github.com/{UPSTREAM_REPO}/archive/refs/tags/{ref}.tar.gz"
    req = urllib.request.Request(url, headers={"User-Agent": "gpustack-sync"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = resp.read()
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
        if hasattr(tarfile, "data_filter"):
            tar.extractall(dest, filter="data")
        else:
            tar.extractall(dest)
    subdirs = [p for p in dest.iterdir() if p.is_dir()]
    if not subdirs:
        raise RuntimeError(f"Empty archive downloaded from {url}")
    return subdirs[0]


def _module_to_path(src_root: Path, module: str) -> Optional[Path]:
    parts = module.split(".")
    candidate = src_root.joinpath(*parts).with_suffix(".py")
    if candidate.is_file():
        return candidate
    init_candidate = src_root.joinpath(*parts, "__init__.py")
    if init_candidate.is_file():
        return init_candidate
    return None


def _const_eval(node: ast.AST, env: Dict[str, Any]) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, (ast.Tuple, ast.List)):
        return [_const_eval(elt, env) for elt in node.elts]
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        val = _const_eval(node.operand, env)
        return -val if isinstance(val, (int, float)) else None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _const_eval(node.left, env)
        right = _const_eval(node.right, env)
        if isinstance(left, str) and isinstance(right, str):
            return left + right
        if isinstance(left, list) and isinstance(right, list):
            return left + right
    return None


def _call_name(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _stage_type_from_execution(exec_type: Any) -> str:
    if isinstance(exec_type, str) and "diffusion" in exec_type.lower():
        return "diffusion"
    return "llm"


def _parse_stage_call(call: ast.Call, env: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    kwargs = {kw.arg: kw.value for kw in call.keywords if kw.arg}
    stage_id = _const_eval(kwargs["stage_id"], env) if "stage_id" in kwargs else None
    if not isinstance(stage_id, int):
        return None
    exec_type = (
        _const_eval(kwargs["execution_type"], env)
        if "execution_type" in kwargs
        else (
            _const_eval(kwargs["stage_type"], env) if "stage_type" in kwargs else None
        )
    )
    return {
        "stage_id": stage_id,
        "type": _stage_type_from_execution(exec_type),
    }


def _resolve_stage_subscript(
    node: ast.AST, env: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    if not isinstance(node, ast.Subscript):
        return None
    if not isinstance(node.value, ast.Attribute) or node.value.attr != "stages":
        return None
    if not isinstance(node.value.value, ast.Name):
        return None
    base = env.get(node.value.value.id)
    idx = _const_eval(node.slice, env)
    if (
        isinstance(base, dict)
        and isinstance(base.get("stages"), list)
        and isinstance(idx, int)
        and -len(base["stages"]) <= idx < len(base["stages"])
    ):
        return dict(base["stages"][idx])
    return None


def _resolve_stage_element(
    elt: ast.AST, env: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    if isinstance(elt, ast.Call):
        fn = _call_name(elt.func)
        if fn == "replace" and elt.args:
            base_stage = _resolve_stage_element(elt.args[0], env)
            if base_stage is None:
                return None
            cloned = dict(base_stage)
            kw = {k.arg: k.value for k in elt.keywords if k.arg}
            if "stage_id" in kw:
                sid = _const_eval(kw["stage_id"], env)
                if isinstance(sid, int):
                    cloned["stage_id"] = sid
            if "execution_type" in kw:
                cloned["type"] = _stage_type_from_execution(
                    _const_eval(kw["execution_type"], env)
                )
            return cloned
        return _parse_stage_call(elt, env)
    if isinstance(elt, ast.Name) and elt.id in env:
        val = env[elt.id]
        if isinstance(val, dict) and "stage_id" in val:
            return dict(val)
    return _resolve_stage_subscript(elt, env)


def _collect_stages_from_expr(
    expr: ast.AST, env: Dict[str, Any]
) -> List[Dict[str, Any]]:
    stages: List[Dict[str, Any]] = []
    if isinstance(expr, ast.Name) and expr.id in env and isinstance(env[expr.id], list):
        return list(env[expr.id])
    if isinstance(expr, (ast.Tuple, ast.List)):
        for elt in expr.elts:
            parsed = _resolve_stage_element(elt, env)
            if parsed is not None:
                stages.append(parsed)
    elif isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        stages.extend(_collect_stages_from_expr(expr.left, env))
        stages.extend(_collect_stages_from_expr(expr.right, env))
    return stages


def _parse_pipeline_call(
    call: ast.Call, env: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    kwargs = {kw.arg: kw.value for kw in call.keywords if kw.arg}
    pipeline_model_type = (
        _const_eval(kwargs["model_type"], env) if "model_type" in kwargs else None
    )
    deploy_name = (
        _const_eval(kwargs["default_deploy_config_name"], env)
        if "default_deploy_config_name" in kwargs
        else None
    )
    if not isinstance(deploy_name, str) and isinstance(pipeline_model_type, str):
        deploy_name = f"{pipeline_model_type}.yaml"
    if not isinstance(deploy_name, str):
        return None

    hf_archs = (
        _const_eval(kwargs["hf_architectures"], env)
        if "hf_architectures" in kwargs
        else []
    )
    model_arch = (
        _const_eval(kwargs["model_arch"], env) if "model_arch" in kwargs else None
    )
    diffusers_class = (
        _const_eval(kwargs["diffusers_class_name"], env)
        if "diffusers_class_name" in kwargs
        else None
    )
    diffusers_aliases = (
        _const_eval(kwargs["diffusers_class_aliases"], env)
        if "diffusers_class_aliases" in kwargs
        else []
    )
    stages = (
        _collect_stages_from_expr(kwargs["stages"], env) if "stages" in kwargs else []
    )

    diffusers_classes: List[str] = []
    if isinstance(diffusers_class, str) and diffusers_class:
        diffusers_classes.append(diffusers_class)
    if isinstance(diffusers_aliases, list):
        for alias in diffusers_aliases:
            if isinstance(alias, str) and alias and alias not in diffusers_classes:
                diffusers_classes.append(alias)

    return {
        "deploy_config": deploy_name,
        "hf_architectures": [a for a in (hf_archs or []) if isinstance(a, str) and a],
        "model_arch": (
            model_arch if isinstance(model_arch, str) and model_arch else None
        ),
        "diffusers_classes": diffusers_classes,
        "stages": stages,
    }


def _extract_assignment(node: ast.AST) -> Tuple[Optional[str], Optional[ast.AST]]:
    if (
        isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
    ):
        return node.targets[0].id, node.value
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return node.target.id, node.value
    return None, None


def _parse_replace_call(
    call: ast.Call, env: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    if not call.args:
        return None
    base = _const_eval(call.args[0], env)
    if not isinstance(base, dict) or "deploy_config" not in base:
        return None
    cloned = dict(base)
    override = _parse_pipeline_call(call, env)
    if override is not None:
        cloned["deploy_config"] = override["deploy_config"]
    kw = {k.arg: k.value for k in call.keywords if k.arg}
    if "stages" in kw:
        cloned["stages"] = _collect_stages_from_expr(kw["stages"], env)
    if "hf_architectures" in kw:
        archs = _const_eval(kw["hf_architectures"], env) or []
        cloned["hf_architectures"] = [a for a in archs if isinstance(a, str) and a]
    return cloned


def _handle_assignment_value(
    target_name: str,
    value: ast.AST,
    env: Dict[str, Any],
    pipelines: Dict[str, Dict[str, Any]],
) -> None:
    if isinstance(value, ast.Call):
        fn = _call_name(value.func)
        if fn == "PipelineConfig":
            parsed = _parse_pipeline_call(value, env)
            if parsed is not None:
                pipelines[target_name] = parsed
                env[target_name] = parsed
            return
        if fn == "StagePipelineConfig":
            parsed = _parse_stage_call(value, env)
            if parsed is not None:
                env[target_name] = parsed
            return
        if fn == "replace":
            cloned = _parse_replace_call(value, env)
            if cloned is not None:
                pipelines[target_name] = cloned
                env[target_name] = cloned
            return
    if isinstance(value, (ast.Tuple, ast.List)):
        stage_list = _collect_stages_from_expr(value, env)
        if stage_list:
            env[target_name] = stage_list
            return
    const_val = _const_eval(value, env)
    if const_val is not None:
        env[target_name] = const_val


def _extract_return_pipeline(
    node: ast.AST, env: Dict[str, Any], pipelines: Dict[str, Dict[str, Any]]
) -> Optional[Dict[str, Any]]:
    if not isinstance(node, ast.Return) or node.value is None:
        return None
    if isinstance(node.value, ast.Name) and node.value.id in pipelines:
        return pipelines[node.value.id]
    if (
        isinstance(node.value, ast.Call)
        and _call_name(node.value.func) == "PipelineConfig"
    ):
        return _parse_pipeline_call(node.value, env)
    return None


def _parse_hf_config_bool_condition(
    test: ast.AST, param_name: str
) -> Optional[Tuple[str, bool]]:
    if (
        isinstance(test, ast.UnaryOp)
        and isinstance(test.op, ast.Not)
        and isinstance(test.operand, ast.Attribute)
        and isinstance(test.operand.value, ast.Name)
        and test.operand.value.id == param_name
    ):
        return test.operand.attr, False
    if (
        isinstance(test, ast.Attribute)
        and isinstance(test.value, ast.Name)
        and test.value.id == param_name
    ):
        return test.attr, True
    return None


def _extract_config_variants(
    fn_node: ast.FunctionDef,
    env: Dict[str, Any],
    pipelines: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    if not fn_node.args.args:
        return []
    param_name = fn_node.args.args[0].arg
    variants: List[Dict[str, Any]] = []
    for stmt in fn_node.body:
        if not isinstance(stmt, ast.If):
            continue
        cond = _parse_hf_config_bool_condition(stmt.test, param_name)
        if cond is None:
            continue
        attr_name, expected_val = cond
        for sub in stmt.body:
            target = _extract_return_pipeline(sub, env, pipelines)
            if target is not None:
                variants.append(
                    {
                        "when": {attr_name: expected_val},
                        "pipeline": target,
                    }
                )
                break
    return variants


def _resolve_resolver_function(
    fn_node: ast.FunctionDef,
    env: Dict[str, Any],
    pipelines: Dict[str, Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    direct = [
        p
        for stmt in fn_node.body
        if (p := _extract_return_pipeline(stmt, env, pipelines)) is not None
    ]
    base = direct[-1] if direct else None
    if base is None:
        nested = [
            p
            for sub in ast.walk(fn_node)
            if (p := _extract_return_pipeline(sub, env, pipelines)) is not None
        ]
        base = nested[-1] if nested else None
    if base is None:
        return None
    cloned = dict(base)
    variants = _extract_config_variants(fn_node, env, pipelines)
    if variants:
        cloned["config_variants"] = variants
    return cloned


def _parse_pipeline_module(path: Path) -> Dict[str, Dict[str, Any]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    env: Dict[str, Any] = {}
    pipelines: Dict[str, Dict[str, Any]] = {}

    for node in tree.body:
        target_name, value = _extract_assignment(node)
        if target_name is not None and value is not None:
            _handle_assignment_value(target_name, value, env, pipelines)

    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            resolved = _resolve_resolver_function(node, env, pipelines)
            if resolved is not None:
                pipelines[node.name] = resolved

    return pipelines


def _parse_registry(src_root: Path) -> Dict[str, Tuple[str, str]]:
    registry_path = src_root / "vllm_omni" / "config" / "pipeline_registry.py"
    tree = ast.parse(
        registry_path.read_text(encoding="utf-8"), filename=str(registry_path)
    )
    imports: Dict[str, Tuple[str, str]] = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                local_name = alias.asname or alias.name
                imports[local_name] = (node.module, alias.name)

    mapping: Dict[str, Tuple[str, str]] = {}
    for node in tree.body:
        value: Optional[ast.AST] = None
        if isinstance(node, ast.Assign):
            if any(
                isinstance(t, ast.Name) and t.id == "OMNI_PIPELINES"
                for t in node.targets
            ):
                value = node.value
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == "OMNI_PIPELINES":
                value = node.value
        if isinstance(value, ast.Dict):
            for k_node, v_node in zip(value.keys, value.values):
                if isinstance(k_node, ast.Constant) and isinstance(k_node.value, str):
                    if isinstance(v_node, ast.Name) and v_node.id in imports:
                        mapping[k_node.value] = imports[v_node.id]
    return mapping


def _normalize_devices(raw: Any) -> str:
    if raw is None:
        return "0"
    if isinstance(raw, int):
        return str(raw)
    if isinstance(raw, list):
        return ",".join(str(x) for x in raw)
    return str(raw).strip() or "0"


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _extract_gmu(
    raw: Any,
) -> Tuple[Optional[float], Dict[str, float]]:
    if _is_number(raw):
        return float(raw), {}
    if isinstance(raw, dict):
        default_val: Optional[float] = None
        if _is_number(raw.get("default")):
            default_val = float(raw["default"])
        elif _is_number(raw.get("cuda")):
            default_val = float(raw["cuda"])
        per_plat: Dict[str, float] = {}
        for k, v in raw.items():
            if k in _SUPPORTED_PLATFORMS and _is_number(v):
                per_plat[k] = float(v)
        return default_val, per_plat
    return None, {}


def _merge_platform_overrides(
    raw_platforms: Any,
    inline_platform_gmu: Dict[str, Dict[int, float]],
) -> Dict[str, List[Dict[str, Any]]]:
    platforms_out: Dict[str, List[Dict[str, Any]]] = {}
    all_plats = set(inline_platform_gmu.keys()) | (
        set(raw_platforms.keys()) if isinstance(raw_platforms, dict) else set()
    )
    for plat in sorted(all_plats):
        if plat not in _SUPPORTED_PLATFORMS:
            continue
        plat_overrides: Dict[int, Dict[str, Any]] = {
            sid: {"stage_id": sid, "gpu_memory_utilization": gmu}
            for sid, gmu in inline_platform_gmu.get(plat, {}).items()
        }
        plat_cfg = raw_platforms.get(plat) if isinstance(raw_platforms, dict) else None
        if isinstance(plat_cfg, dict):
            for p_stage in plat_cfg.get("stages") or []:
                if not isinstance(p_stage, dict) or "stage_id" not in p_stage:
                    continue
                sid = int(p_stage["stage_id"])
                ov = plat_overrides.setdefault(sid, {"stage_id": sid})
                if "devices" in p_stage and p_stage["devices"] is not None:
                    ov["devices"] = _normalize_devices(p_stage["devices"])
                if "gpu_memory_utilization" in p_stage:
                    gmu, _ = _extract_gmu(p_stage["gpu_memory_utilization"])
                    if gmu is not None:
                        ov["gpu_memory_utilization"] = gmu
        meaningful = [
            ov
            for _, ov in sorted(plat_overrides.items())
            if "devices" in ov or "gpu_memory_utilization" in ov
        ]
        if meaningful:
            platforms_out[plat] = meaningful
    return platforms_out


def _merge_stage_dict_lists(
    parent_stages: Any, child_stages: Any
) -> List[Dict[str, Any]]:
    by_id: Dict[int, Dict[str, Any]] = {}
    for s in parent_stages or []:
        if isinstance(s, dict) and "stage_id" in s:
            by_id[int(s["stage_id"])] = dict(s)
    for s in child_stages or []:
        if not isinstance(s, dict) or "stage_id" not in s:
            continue
        sid = int(s["stage_id"])
        merged = dict(by_id.get(sid, {}))
        merged.update(s)
        by_id[sid] = merged
    return [by_id[sid] for sid in sorted(by_id.keys())]


def _load_resolved_deploy_data(
    deploy_path: Path,
    _visited: Optional[set] = None,
    _root_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    visited = set(_visited or ())
    resolved = deploy_path.resolve()
    root_dir = _root_dir if _root_dir is not None else resolved.parent
    if resolved in visited:
        return {}
    visited.add(resolved)

    data = yaml.safe_load(deploy_path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        return {}

    base_ref = data.get("base_config")
    if not isinstance(base_ref, str) or not base_ref.strip():
        return data

    base_path = (deploy_path.parent / base_ref.strip()).resolve()
    try:
        base_path.relative_to(root_dir)
    except ValueError:
        return data
    if not base_path.is_file():
        return data

    parent = _load_resolved_deploy_data(base_path, _visited=visited, _root_dir=root_dir)
    merged = dict(parent)
    merged.update(data)
    merged["stages"] = _merge_stage_dict_lists(parent.get("stages"), data.get("stages"))

    parent_plats = parent.get("platforms")
    child_plats = data.get("platforms")
    merged_plats: Dict[str, Any] = {}
    if isinstance(parent_plats, dict):
        for k, v in parent_plats.items():
            merged_plats[k] = dict(v) if isinstance(v, dict) else v
    if isinstance(child_plats, dict):
        for k, v in child_plats.items():
            if isinstance(v, dict) and isinstance(merged_plats.get(k), dict):
                p_merged = dict(merged_plats[k])
                p_merged.update(v)
                p_merged["stages"] = _merge_stage_dict_lists(
                    merged_plats[k].get("stages"), v.get("stages")
                )
                merged_plats[k] = p_merged
            else:
                merged_plats[k] = v
    if merged_plats:
        merged["platforms"] = merged_plats
    return merged


def _merge_deploy_yaml(
    deploy_path: Path, pipeline_stages: Optional[List[Dict[str, Any]]] = None
) -> Tuple[List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    data = _load_resolved_deploy_data(deploy_path)
    stage_types = (
        {s["stage_id"]: s["type"] for s in pipeline_stages} if pipeline_stages else {}
    )

    stages_out: List[Dict[str, Any]] = []
    inline_platform_gmu: Dict[str, Dict[int, float]] = {}

    for raw_stage in data.get("stages") or []:
        if not isinstance(raw_stage, dict) or "stage_id" not in raw_stage:
            continue
        sid = int(raw_stage["stage_id"])
        gmu, per_plat = _extract_gmu(raw_stage.get("gpu_memory_utilization"))
        for plat, val in per_plat.items():
            inline_platform_gmu.setdefault(plat, {})[sid] = val

        entry: Dict[str, Any] = {
            "stage_id": sid,
            "devices": _normalize_devices(raw_stage.get("devices")),
        }
        if sid in stage_types:
            entry["type"] = stage_types[sid]
        elif pipeline_stages is not None:
            entry["type"] = "llm"
        if gmu is not None:
            entry["gpu_memory_utilization"] = gmu
        stages_out.append(entry)

    stages_out.sort(key=lambda s: s["stage_id"])
    platforms_out = _merge_platform_overrides(
        data.get("platforms") or {}, inline_platform_gmu
    )
    return stages_out, platforms_out


def _build_variant_entries(
    pipeline: Dict[str, Any],
    base_stages: List[Dict[str, Any]],
    base_platforms: Dict[str, List[Dict[str, Any]]],
    deploy_dir: Path,
) -> List[Dict[str, Any]]:
    raw_variants = pipeline.get("config_variants") or []
    result: List[Dict[str, Any]] = []
    for variant in raw_variants:
        v_pipe = variant["pipeline"]
        v_deploy = deploy_dir / v_pipe["deploy_config"]
        if v_deploy.is_file():
            v_stages, v_platforms = _merge_deploy_yaml(v_deploy, v_pipe["stages"])
        else:
            # Variant inherits matching stage definitions from the base deploy config.
            v_stage_ids = {s["stage_id"]: s["type"] for s in v_pipe["stages"]}
            v_stages = [
                {**s, "type": v_stage_ids[s["stage_id"]]}
                for s in base_stages
                if s["stage_id"] in v_stage_ids
            ]
            v_platforms = {}
            for plat, ovs in base_platforms.items():
                filtered = [dict(ov) for ov in ovs if ov["stage_id"] in v_stage_ids]
                if filtered:
                    v_platforms[plat] = filtered
        if not v_stages:
            continue
        v_entry: Dict[str, Any] = {
            "when": variant["when"],
            "stages": v_stages,
        }
        if v_platforms:
            v_entry["platforms"] = v_platforms
        result.append(v_entry)
    return result


def _extract_deploy_configs(deploy_dir: Path) -> Dict[str, Dict[str, Any]]:
    deploy_out: Dict[str, Dict[str, Any]] = {}
    for yaml_path in sorted(deploy_dir.glob("*.yaml")):
        stages, platforms = _merge_deploy_yaml(yaml_path, pipeline_stages=None)
        if not stages:
            continue
        entry: Dict[str, Any] = {"stages": stages}
        if platforms:
            entry["platforms"] = platforms
        deploy_out[yaml_path.stem] = entry
    return deploy_out


def extract_profiles(
    src_root: Path,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    registry = _parse_registry(src_root)
    deploy_dir = src_root / "vllm_omni" / "deploy"
    module_cache: Dict[Path, Dict[str, Dict[str, Any]]] = {}

    models_out: Dict[str, Dict[str, Any]] = {}
    skipped: List[str] = []

    for model_type in sorted(registry.keys()):
        mod_name, symbol = registry[model_type]
        mod_path = _module_to_path(src_root, mod_name)
        if mod_path is None:
            skipped.append(f"{model_type} (missing module {mod_name})")
            continue
        if mod_path not in module_cache:
            module_cache[mod_path] = _parse_pipeline_module(mod_path)
        pipeline = module_cache[mod_path].get(symbol)
        if pipeline is None:
            skipped.append(f"{model_type} (unresolved symbol {mod_name}.{symbol})")
            continue
        deploy_path = deploy_dir / pipeline["deploy_config"]
        if not deploy_path.is_file():
            skipped.append(f"{model_type} (missing deploy {pipeline['deploy_config']})")
            continue

        stages, platforms = _merge_deploy_yaml(deploy_path, pipeline["stages"])
        if not stages:
            skipped.append(f"{model_type} (no stages in {pipeline['deploy_config']})")
            continue

        entry: Dict[str, Any] = {
            "deploy_config": pipeline["deploy_config"],
            "stages": stages,
        }
        if pipeline["hf_architectures"]:
            entry["hf_architectures"] = pipeline["hf_architectures"]
        if pipeline.get("model_arch"):
            entry["model_arch"] = pipeline["model_arch"]
        if pipeline["diffusers_classes"]:
            entry["diffusers_classes"] = pipeline["diffusers_classes"]
        if platforms:
            entry["platforms"] = platforms
        variants = _build_variant_entries(pipeline, stages, platforms, deploy_dir)
        if variants:
            entry["config_variants"] = variants
        models_out[model_type] = entry

    if skipped:
        print(f"Skipped {len(skipped)} entries:")
        for item in skipped:
            print(f"  - {item}")

    deploy_configs = _extract_deploy_configs(deploy_dir)
    return models_out, deploy_configs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sync vLLM-Omni stage profiles into gpustack/assets."
    )
    parser.add_argument(
        "--ref",
        default=DEFAULT_REF,
        help=f"Git tag/ref of {UPSTREAM_REPO} to fetch (default: {DEFAULT_REF}).",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help="Optional local vllm-omni checkout directory (skips download).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output YAML path (default: {DEFAULT_OUTPUT}).",
    )
    args = parser.parse_args()

    if args.source_dir is not None:
        models, deploy_configs = extract_profiles(args.source_dir)
        source_ref = args.ref
    else:
        with tempfile.TemporaryDirectory() as tmp:
            src_root = _download_tarball(args.ref, Path(tmp))
            models, deploy_configs = extract_profiles(src_root)
            source_ref = args.ref

    payload = {
        "source": f"https://github.com/{UPSTREAM_REPO}",
        "ref": source_ref,
        "models": models,
        "deploy_configs": deploy_configs,
    }

    header = (
        "# Auto-generated by hack/sync_vllm_omni_profiles.py — do not hand-edit.\n"
        f"# Source: https://github.com/{UPSTREAM_REPO} @ {source_ref}\n"
    )
    rendered = yaml.safe_dump(
        payload, sort_keys=False, allow_unicode=True, default_flow_style=False
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(header + rendered, encoding="utf-8")
    print(
        f"Wrote {len(models)} omni profiles and {len(deploy_configs)} deploy configs "
        f"to {os.path.relpath(args.output, REPO_ROOT)}"
    )


if __name__ == "__main__":
    main()

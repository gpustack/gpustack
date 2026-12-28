"""Validate an exported recipe from a GitHub issue and stage it for review."""

import json
import os
import re
import sys
import unicodedata
from pathlib import Path

import yaml

from gpustack.schemas.custom_recipes import CustomRecipeIn, model_key
from gpustack.server.custom_recipes import validate_custom_recipe
from gpustack.server.recipes import _with_features
from gpustack.utils.recipes import encoder_parameters
from gpustack.utils.redaction import redact_text
from hack.recipe_tuning import explicit_gpu_count, private_text, setting_errors

# Only the original submission can supply YAML, evidence, credit and consent.
_TRANSLATION_DIVIDER = (
    "\n<!--This is a translation content dividing line, the content below is generated "
    "by machine, please do not modify the content below-->\n---\n"
)
_CONSENT = "I have reviewed the submission and agree to share it publicly for inclusion in GPUStack."
_EXPORT = "Paste the complete file from **Recipes → Export YAML**, including `schema_version: 1` and a nonempty `recipes` list."
_PRIVACY = "Remove credentials, internal addresses, private model references and local paths before sharing."
_REPO = re.compile(r"[\w-][\w.-]*/[\w-][\w.-]*")
_REASONS = {
    "credential": "Remove credentials from launch arguments and environment variables.",
    "network": "Remove network addresses and host-specific network settings.",
    "path": "Remove local paths and file references from launch settings.",
    "runtime": "Remove settings injected by the deployment runtime.",
    "unsupported": "Check launch argument syntax and environment variable names.",
}


class SubmissionError(ValueError):
    """A message safe to publish. Never include text supplied by the issue author."""


class _Loader(yaml.SafeLoader):
    """Require explicit, unique keys and a bounded tree without aliases."""

    def compose_node(self, parent, index):
        if self.peek_event().anchor is not None:
            raise SubmissionError("Expand YAML anchors and aliases before submitting.")
        return super().compose_node(parent, index)

    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep)
        if len(result) != len(node.value):
            raise SubmissionError("Remove duplicate YAML keys.")
        return result


def _document(section: str) -> dict:
    block = re.fullmatch(r"(`{3,})(?:ya?ml)?[ \t]*\n(.*)\n\1", section, re.S)
    try:
        document = yaml.load(block[2] if block else section, Loader=_Loader)
    except (yaml.YAMLError, TypeError, RecursionError, OverflowError) as exc:
        raise SubmissionError("Check YAML syntax and indentation. " + _EXPORT) from exc
    if (
        not isinstance(document, dict)
        or set(document) != {"schema_version", "recipes"}
        or type(document["schema_version"]) is not int
        or document["schema_version"] != 1
        or not isinstance(document["recipes"], list)
        or not document["recipes"]
    ):
        raise SubmissionError(_EXPORT)
    return document


def _check_settings(node: dict) -> None:
    params = node.get("backend_parameters", node.get("args", []))
    env = node.get("env", {})
    if not isinstance(params, list) or not isinstance(env, dict):
        raise SubmissionError("Use a list of launch arguments and a mapping for env.")
    if not all(isinstance(v, str) for v in [*params, *env, *env.values()]):
        raise SubmissionError(
            "Quote all launch arguments and environment values as strings."
        )
    errors = setting_errors(params, env)
    if errors:
        raise SubmissionError(_REASONS[errors[0]])


def _check_suppressions(value) -> None:
    # Suppressions list optional setting names. They carry no environment values.
    if not isinstance(value, dict) or set(value) - {"env", "backend_parameters"}:
        raise SubmissionError(_PRIVACY)
    for names in value.values():
        if not isinstance(names, list) or not all(
            isinstance(name, str)
            and re.fullmatch(r"(?:--)?[\w.][\w.-]*", name)
            and redact_text(name) == name
            for name in names
        ):
            raise SubmissionError(_PRIVACY)


def _check_public(value, depth: int = 0) -> None:
    """Check every variant, role and feature, including nested feature modes."""
    if depth > 32:
        raise SubmissionError("Reduce YAML nesting.")
    if isinstance(value, list):
        for item in value:
            _check_public(item, depth + 1)
    elif isinstance(value, dict):
        if {"backend_parameters", "args", "env"} & value.keys():
            _check_settings(value)
        for key, item in value.items():
            if key == "default_suppressions" and item is not None:
                _check_suppressions(item)
                continue
            if key in ("origin", "verification", "contributor", "contribution_url"):
                raise SubmissionError(
                    "Remove attribution and verification fields. Use the issue's credit option."
                )
            if key == "local_path" or (key == "source" and item == "local_path"):
                raise SubmissionError(
                    "Replace local checkpoints with public model repositories."
                )
            if (
                key in ("repo_id", "name")
                and isinstance(item, str)
                and item.startswith(("/", ".", "~"))
            ):
                raise SubmissionError(_PRIVACY)
            if not isinstance(key, str) or redact_text(key) != key:
                raise SubmissionError(_PRIVACY)
            _check_public(item, depth + 1)
    elif isinstance(value, str) and (
        redact_text(value) != value or "PRIVATE KEY" in value
    ):
        raise SubmissionError(_PRIVACY)


def _check_repositories(recipe: CustomRecipeIn) -> None:
    if recipe.name == "*":
        if (
            recipe.models
            or recipe.modelscope_ids
            or recipe.features
            or any(
                v.repo_id or v.features or v.default_features or v.default_modes
                for v in recipe.variants
            )
        ):
            raise SubmissionError(
                "Any-model recipes need empty repo_id values and no models, "
                "repository mappings or model features."
            )
        return

    repos = [v.repo_id for v in recipe.variants]
    repos.extend(m.repo_id for m in recipe.models)
    repos.extend(m.base_repo_id for m in recipe.models if m.base_repo_id is not None)
    repos.extend(recipe.modelscope_ids)
    repos.extend(recipe.modelscope_ids.values())
    if any(not _REPO.fullmatch(repo) for repo in repos):
        raise SubmissionError(
            "Use public `owner/model` IDs for all checkpoints and repository mappings."
        )


def _check_parallelism(recipe: CustomRecipeIn) -> None:
    """A replica spans its own workers. Router and conductor use no GPUs."""
    for index, variant in enumerate(recipe.variants, 1):
        shared, _, _ = _with_features(recipe, variant, {})
        if pd := variant.disaggregation:
            launches = [
                (
                    role.name,
                    role,
                    (encoder_parameters(shared) if role.name == "encoder" else shared)
                    + role.backend_parameters,
                )
                for role in pd.members
            ]
        else:
            launches = [("engine", variant.hardware, shared)]
        for name, layout, params in launches:
            where = f"Configuration {index} ({name})"
            try:
                required = explicit_gpu_count(variant.backend, params)
            except ValueError as exc:
                raise SubmissionError(
                    f"{where} has invalid launch arguments. {exc}"
                ) from exc
            if required is None or not layout:
                continue
            available = layout.worker_count * layout.gpu_count
            if required != available:
                raise SubmissionError(
                    f"{where} needs {required} GPUs per replica for the specified "
                    f"parallelism, but the layout provides {available} "
                    f"({layout.worker_count} × {layout.gpu_count}). "
                    "Check the parallelism flags, gpu_count and worker_count."
                )


def _validate_recipe(entry: dict) -> str:
    _check_public(entry)
    try:
        recipe = CustomRecipeIn.model_validate(entry, extra="forbid")
        validate_custom_recipe(recipe)
    except (ValueError, TypeError, AttributeError) as exc:
        raise SubmissionError(
            "Check the recipe name, title and variants. Each configuration needs a unique "
            "name, backend and valid hardware, feature and role settings."
        ) from exc
    _check_repositories(recipe)
    _check_parallelism(recipe)
    return model_key(recipe.name)


_PLACEHOLDERS = {
    "noresponse",
    "na",
    "none",
    "nil",
    "tbd",
    "todo",
    "null",
    "test",
    "notapplicable",
    "notavailable",
    "无",
    "暂无",
    "待补充",
}


def _excerpt(section: str) -> str:
    """Keep bounded public observations, excluding attachments and pasted logs."""
    section = unicodedata.normalize("NFKC", section)
    if "PRIVATE KEY" in section.upper():
        return ""
    lines = []
    fenced = False
    for raw in section.splitlines():
        line = raw.replace("\t", " ").strip()
        if line.startswith(('```', '~~~')):
            fenced = not fenced
            continue
        if fenced or not line.isprintable() or private_text(line):
            continue
        words = re.sub(r"[\W_]+", "", line.casefold())
        if words and words not in _PLACEHOLDERS:
            lines.append(line)
    return "\n".join(lines)[:1000]


def parse_submission(body: str) -> dict:
    """Separate the export from optional evidence for the AI reviewer."""
    if not body or len(body) > 65536:
        raise SubmissionError("Submit a smaller selection of recipes.")
    original = body.replace("\r\n", "\n").partition(_TRANSLATION_DIVIDER)[0]
    parts = re.split(r"^### (.+?)[ \t]*$", original, flags=re.M)
    sections = {key: value.strip() for key, value in zip(parts[1::2], parts[2::2])}
    if len(sections) != len(parts) // 2:
        raise SubmissionError("Keep each issue form heading only once.")
    consent = sections.get("Public contribution", "")
    if not re.fullmatch(r"- \[[xX]\] " + re.escape(_CONSENT), consent):
        raise SubmissionError(
            "Review the public contribution terms and check the consent box."
        )
    document = _document(sections.get("Recipe YAML", ""))
    names = set()
    for index, entry in enumerate(document["recipes"], 1):
        try:
            name = _validate_recipe(entry)
        except SubmissionError as exc:
            raise SubmissionError(f"Recipe {index}: {exc}") from exc
        if name in names:
            raise SubmissionError(
                "Combine configurations for the same model in one recipe."
            )
        names.add(name)
    return {
        "document": document,
        "evidence": {
            "results": _excerpt(sections.get("Validation Results", "")),
            "notes": _excerpt(sections.get("Additional Notes", "")),
        },
        "credit": sections.get("Credit in GPUStack", "").lower() == "yes",
    }


def _reject(message: str) -> int:
    # Only curated validation messages may reach the issue, never parser diagnostics.
    if output := os.environ.get("GITHUB_OUTPUT"):
        with open(output, "a", encoding="utf-8") as stream:
            print(f"feedback={message}", file=stream)
    print(message, file=sys.stderr)
    return 1


def main() -> int:
    issue = json.load(sys.stdin)
    try:
        data = parse_submission(issue.get("body") or "")
        evidence = data.pop("evidence")
        data["issue"] = int(issue["number"])
        if data["credit"]:
            data["contributor"] = issue["user"]["login"]
        content = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    except SubmissionError as exc:
        return _reject(str(exc))
    except (ValueError, TypeError, RecursionError, OverflowError):
        return _reject(_EXPORT)
    path = Path("recipes/staging") / f"issue-{data['issue']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        file.write(content)
    # Do not put contributor text in the staged document or Actions step outputs.
    if temp := os.environ.get("RUNNER_TEMP"):
        (Path(temp) / "recipe-evidence.json").write_text(json.dumps(evidence))
    return 0


if __name__ == "__main__":
    sys.exit(main())

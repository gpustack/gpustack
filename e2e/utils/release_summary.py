"""GitHub Actions summary rendering from a release run manifest."""

import json
import sys
from pathlib import Path
from typing import Optional


def find_manifest(artifacts_dir) -> Optional[Path]:
    """The run manifest under an artifacts directory, None when absent."""
    directory = Path(artifacts_dir)
    if not directory.is_dir():
        return None
    manifests = sorted(directory.rglob("run-manifest.json"))
    return manifests[0] if manifests else None


def _row(cells) -> str:
    return "| " + " | ".join(str(cell) for cell in cells) + " |"


def _section_provenance(manifest: dict) -> list:
    provenance = manifest.get("provenance") or {}
    lines = ["## Provenance", ""]
    fields = (
        "run_id",
        "run_url",
        "triggered_by",
        "gpustack_git_sha",
        "server_image",
        "server_image_id",
        "server_image_digest",
        "selection_expression",
        "selected_test_count",
    )
    lines.append(_row(("Field", "Value")))
    lines.append(_row(("---", "---")))
    for name in fields:
        lines.append(_row((f"`{name}`", provenance.get(name) or "")))
    catalog = provenance.get("catalog")
    if catalog:
        lines.append("")
        lines.append("## Runner catalog")
        lines.append("")
        lines.append(_row(("Field", "Value")))
        lines.append(_row(("---", "---")))
        for key in (
            "delivery",
            "package_version",
            "expected_sha256",
            "server_sha256",
            "entry_count",
        ):
            lines.append(_row((f"`{key}`", catalog.get(key, ""))))
    return lines


def _section_models(manifest: dict) -> list:
    models = manifest.get("models") or []
    if not models:
        return []
    lines = ["## Models and instances", ""]
    lines.append(_row(("Model", "Backend", "Version", "Trusted", "Error")))
    lines.append(_row(("---", "---", "---", "---", "---")))
    instance_rows = []
    for model in models:
        lines.append(
            _row(
                (
                    model.get("model_name"),
                    model.get("backend"),
                    model.get("backend_version"),
                    model.get("trusted"),
                    model.get("error") or "",
                )
            )
        )
        for instance in model.get("instances") or []:
            instance_rows.append(
                _row(
                    (
                        instance.get("instance_name"),
                        instance.get("role") or "",
                        (instance.get("runtime_versions") or {}),
                        instance.get("engine_check", ""),
                        instance.get("image_digest") or "",
                    )
                )
            )
    if instance_rows:
        lines.append("")
        lines.append("### Instances")
        lines.append("")
        lines.append(
            _row(
                (
                    "Instance",
                    "Role",
                    "Runtime versions",
                    "Engine check",
                    "Image digest",
                )
            )
        )
        lines.append(_row(("---", "---", "---", "---", "---")))
        lines.extend(instance_rows)
    return lines


def render_summary(manifest: dict) -> str:
    """Markdown summary for $GITHUB_STEP_SUMMARY from a manifest."""
    summary = manifest.get("summary") or {}
    status = summary.get("status") or "UNKNOWN"
    lines = [
        f"# Runner release validation: {status}",
        "",
        f"- trusted: **{summary.get('trusted')}**",
        f"- tests run: {summary.get('tests_run', 0)}, "
        f"skipped: {summary.get('tests_skipped', 0)}",
        f"- validated models: {summary.get('validated_models', 0)}",
        "",
    ]
    reasons = summary.get("reasons") or []
    if reasons:
        lines.append("## Reasons")
        lines.append("")
        lines.extend(f"- {reason}" for reason in reasons)
        lines.append("")
    target = manifest.get("target") or {}
    if target:
        lines.append(
            f"Target: `{target.get('engine')}-{target.get('engine_version')}-"
            f"{target.get('accelerator')}{target.get('accelerator_version')}-"
            f"{target.get('platform')}`"
        )
        lines.append("")
    junit = manifest.get("junit")
    if junit and junit.get("problem"):
        lines.append(f"JUnit reconciliation: {junit['problem']}")
        lines.append("")
    lines.extend(_section_provenance(manifest))
    lines.append("")
    lines.extend(_section_models(manifest))
    return "\n".join(lines)


def render_no_verdict(artifacts_dir) -> str:
    """Summary for a run that never produced a manifest."""
    return (
        "# Runner release validation: NO VERDICT\n\n"
        f"No run-manifest.json under `{artifacts_dir}`. The run failed "
        "before the release reporter could write a verdict; inspect the "
        "job log and the uploaded diagnostics."
    )


def main(argv: Optional[list] = None) -> int:
    """Print the summary for an artifacts directory to stdout."""
    args = list(argv if argv is not None else sys.argv[1:])
    if len(args) != 1:
        print("usage: release_summary.py <artifacts_dir>", file=sys.stderr)
        return 2
    manifest_path = find_manifest(args[0])
    if manifest_path is None:
        print(render_no_verdict(args[0]))
        return 1
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    print(render_summary(manifest))
    status = (manifest.get("summary") or {}).get("status")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

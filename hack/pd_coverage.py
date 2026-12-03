"""Report static PD coverage for matched Runner/Server release inputs.

Run from the Server root after installing the locked dependencies:
    uv run --no-sync python -m hack.pd_coverage --output pd-coverage.json

The report reads the installed Runner package by default, as branch and PR
CI do after `make ci`. Pass `--runner-metadata` to evaluate a separate Runner
checkout or build artifact. The QA file summarizes scoped runs whose evidence
does not satisfy an exact released verification record.

Each row considers one Runner platform image for all engine roles, and one
Router program version. The report treats deployment features, model inputs,
topology placement and runtime availability as separate checks. A verification
record can only cover its own recorded model and hardware scope. Gaps,
uncertainty and overlaps are diagnostic and do not fail the build.
"""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from importlib.metadata import version as package_version
from importlib.resources import files
from pathlib import Path

import yaml

from gpustack.schemas.inference_backend import built_in_backend_names_by_service
from gpustack.schemas.pd_mode_resolution import PDBundleArtifact
from gpustack.server.pd_mode_catalog import load_pd_mode_catalog, pd_catalog_lock
from gpustack.server.pd_role_resolution import (
    _entrypoint_matches,
    _ROUTER_DEPENDENCIES,
    _SGLANG_NATIVE_ROUTER_FLAGS,
    _standalone_router_artifact,
)
from gpustack.utils.pd_router_launch import NATIVE_VLLM_ROUTER_IMAGE
from gpustack.utils.version import is_valid_version_str, version_in_range
from gpustack.validation.pd.effective import argument_groups

# The current published managed modes at this level target these accelerators.
# Unknown frameworks are reported separately rather than assigned a vendor.
FRAMEWORK_VENDORS = {"cuda": "nvidia", "cann": "ascend", "rocm": "amd"}
DIGEST = re.compile(r"sha256:[0-9a-f]{64}")


def runner_rows(metadata):
    """Read flat release rows or a service-grouped Runner CLI export."""
    for item in metadata:
        if "platform" in item:
            yield item
            continue
        for engine in item["versions"]:
            for framework in engine["backends"]:
                for runtime in framework["versions"]:
                    for variant in runtime["variants"]:
                        for platform in variant["platforms"]:
                            yield {
                                **platform,
                                "service": item["service"],
                                "service_version": engine["version"],
                                "backend": framework["backend"],
                                "backend_version": runtime["version"],
                                "backend_variant": variant.get("variant"),
                                "deprecated": variant.get("deprecated", False),
                            }


def router_reference(router):
    if router.vllm_kv_events:
        return NATIVE_VLLM_ROUTER_IMAGE
    return router.image if router.image and "{{" not in router.image else None


def router_versions(catalog, runners, backend_configs):
    versions = {router: set() for router in _ROUTER_DEPENDENCIES}
    for name, package in _ROUTER_DEPENDENCIES.items():
        for runner in runners:
            observed = (runner.get("dependencies") or {}).get(package)
            if observed:
                versions[name].add(observed)
            versions[name].update(
                item["version"]
                for item in runner.get("bundles") or []
                if item["name"] == package
            )
        for version, config in backend_configs.get(name, {}).items():
            compatibility = config.get("pd_router") or {}
            versions[name].add(str(compatibility.get("upstream_version") or version))

    platforms = {runner["platform"] for runner in runners}
    for recipes in catalog.recipes.values():
        for recipe in recipes:
            for revision in recipe.revisions:
                # An exact requirement identifies a candidate to report. The
                # image/bundle below still decides whether the Runner has it.
                required = revision.requires.get("router")
                if required and is_valid_version_str(required):
                    versions[recipe.router].add(required)
                image = router_reference(revision.mode_spec.router)
                if not image:
                    continue
                for platform in platforms:
                    artifact = _standalone_router_artifact(image, platform)
                    versions[recipe.router].update(
                        bundle.version for bundle in artifact.bundles or []
                    )
    return versions


def bundle_status(runner, router, package, version):
    """A legacy dependency map can establish a version, but not an entrypoint."""
    bundles = runner.get("bundles")
    if bundles is None:
        declared = (runner.get("dependencies") or {}).get(package)
        if declared:
            return (
                "declared" if declared == version else "runner_does_not_bundle_version"
            )
        probe = runner.get("dependency_probe") or {}
        digest = runner.get("image_manifest_digest")
        if (
            digest
            and probe.get("status") == "complete"
            and probe.get("image_manifest_digest") == digest
            and probe.get("platform") == runner["platform"]
            and package in probe.get("checked", [])
        ):
            return "runner_does_not_bundle_version"
        return "bundle_unknown"

    if not router.entrypoint:
        return "bundle_unknown"
    executable, *prefix = router.entrypoint
    required_flags = set(router.membership_api.requires_args)
    if package == "sgl-router":
        required_flags |= _SGLANG_NATIVE_ROUTER_FLAGS
        required_flags.update(
            flag for flag, _ in argument_groups(router.connection_args) if flag
        )
    available = [
        PDBundleArtifact.model_validate(item)
        for item in bundles
        if item["name"] == package and item["version"] == version
    ]
    if not available:
        return "runner_does_not_bundle_version"
    matches = [
        item
        for item in available
        if _entrypoint_matches(executable, item)
        and prefix == item.args
        and (item.cli_flags is None or required_flags <= set(item.cli_flags))
    ]
    if len(matches) != 1:
        return (
            "router_entrypoint_ambiguous" if matches else "router_entrypoint_mismatch"
        )
    if package == "sgl-router" and (
        not runner.get("image_manifest_digest")
        or matches[0].launch_mode != "native_binary"
        or not matches[0].cli_flags
    ):
        return "bundle_unknown"
    return "observed" if matches[0].cli_flags is not None else "declared"


def revision_match(revision, recipe, runner, router_version):
    engine_roles = ["prefill", "decode"]
    if recipe.topology == "epd":
        engine_roles.insert(0, "encoder")
    versions = {"router": router_version}
    versions.update(dict.fromkeys(engine_roles, runner["service_version"]))
    constraints = {
        role: revision.requires.get(role) or revision.mode_spec.backend_versions
        for role in engine_roles
    }
    constraints["router"] = revision.requires.get("router")
    checks = {
        role: version_in_range(versions[role], constraint)
        for role, constraint in constraints.items()
        if constraint
    }
    router = revision.mode_spec.router
    image = router_reference(router)
    result = {
        "revision": revision.revision,
        "auto_select": revision.auto_select,
        "source": "standalone" if image else "runner",
        "router_image_manifest": None if image else runner.get("image_manifest_digest"),
    }
    failed = sorted(role for role, matches in checks.items() if matches is False)
    if failed:
        return {
            **result,
            "status": "mismatch",
            "reason": "version_range",
            "roles": failed,
        }
    if router_version is None or any(value is None for value in checks.values()):
        return {**result, "status": "unknown", "reason": "version_unconfirmed"}

    package = _ROUTER_DEPENDENCIES[recipe.router]
    if image:
        artifact = _standalone_router_artifact(image, runner["platform"])
        result["router_image_manifest"] = artifact.manifest_digest
    mismatched = sorted(
        role
        for role, manifest in revision.required_manifests.items()
        if manifest
        != (
            result["router_image_manifest"]
            if role == "router"
            else runner.get("image_manifest_digest")
        )
    )
    if mismatched:
        return {
            **result,
            "status": "mismatch",
            "reason": "required_image_manifest_mismatch",
            "roles": mismatched,
        }
    if image:
        if not artifact.bundles:
            return {
                **result,
                "status": "unknown",
                "reason": "standalone_platform_unconfirmed",
            }
        fact = (
            "observed"
            if any(
                bundle.name == package and bundle.version == router_version
                for bundle in artifact.bundles
            )
            else "standalone_version_unavailable"
        )
    else:
        fact = bundle_status(runner, router, package, router_version)
    status = {
        "observed": "match",
        "declared": "match",
        "bundle_unknown": "unknown",
    }.get(fact, "mismatch")
    return {**result, "status": status, "reason": fact}


def complete_verification(
    proof, lock, identity, mode, engine, versions, images, platform
):
    """Check release identities and the completeness of the record's scope."""
    scope = proof.get("verification_scope") or {}
    model = scope.get("model") or {}
    roles = scope.get("roles") or {}
    revision_digest = proof.get("revision_digest")
    mode_digest = scope.get("mode_scope_digest")
    key = "{mode}/{topology}/{router}@{revision}".format(**identity)
    return (
        isinstance(revision_digest, str)
        and DIGEST.fullmatch(revision_digest)
        and revision_digest.removeprefix("sha256:") == lock["revision_digests"][key]
        and isinstance(mode_digest, str)
        and DIGEST.fullmatch(mode_digest)
        and mode_digest.removeprefix("sha256:") == lock["mode_scope_digests"][mode.name]
        and DIGEST.fullmatch(scope.get("effective_config_digest") or "")
        and model.get("artifact")
        and model.get("revision")
        and scope.get("hardware")
        and scope.get("features") == []
        and scope.get("transport") == mode.transport
        and roles.keys() == versions.keys()
        and all(
            roles[role].get("backend")
            == (identity["router"] if role == "router" else engine)
            and str(roles[role].get("version")) == version
            and roles[role].get("platform") == platform
            and roles[role].get("image_digest") == images[role]
            and DIGEST.fullmatch(images[role] or "")
            and type(roles[role].get("replicas")) is int
            and roles[role]["replicas"] > 0
            for role, version in versions.items()
        )
    )


def verification_evidence(
    proofs, lock, mode, recipe, engine, runner, router_version, revision
):
    identity = {
        "mode": mode.name,
        "topology": recipe.topology,
        "router": recipe.router,
        "revision": revision["revision"],
    }
    roles = ["prefill", "decode"]
    if recipe.topology == "epd":
        roles.insert(0, "encoder")
    versions = dict.fromkeys(roles, runner["service_version"])
    images = dict.fromkeys(roles, runner.get("image_manifest_digest"))
    versions["router"] = router_version
    images["router"] = revision["router_image_manifest"]
    evidence = []
    for proof in proofs.get("records", []):
        recorded_recipe = {"revision": None, **(proof.get("recipe") or {})}
        recorded_revision = recorded_recipe["revision"]
        if (
            recorded_recipe
            != (
                identity
                if recorded_revision is not None
                else {**identity, "revision": None}
            )
            or proof.get("release_scope") == "follow_up"
            or proof.get("platform", runner["platform"]) != runner["platform"]
        ):
            continue
        if any(
            str(version) != versions.get(role)
            for role, version in proof.get("versions", {}).items()
            if role in versions
        ):
            continue
        outcome = proof.get("outcome", "passed")
        exact = (
            outcome == "passed"
            and recorded_revision is not None
            and revision["status"] == "match"
            and not proofs.get("illustration_only")
            and complete_verification(
                proof,
                lock,
                identity,
                mode,
                engine,
                versions,
                images,
                runner["platform"],
            )
        )
        evidence.append(
            {
                "status": "verified_for_recorded_scope" if exact else "related",
                "outcome": outcome,
                "reference": proof.get("evidence") or proof.get("source"),
                "scope": (
                    proof.get("verification_scope") if exact else proof.get("scope")
                ),
            }
        )
    return sorted(evidence, key=lambda entry: json.dumps(entry, sort_keys=True))


def generate_report(catalog, runner_metadata, backend_configs, proofs):
    engine_names = built_in_backend_names_by_service()
    runners = list(runner_rows(runner_metadata))
    all_versions = router_versions(catalog, runners, backend_configs)
    lock = pd_catalog_lock(catalog)
    rows = []
    for mode in catalog.modes:
        for recipe in catalog.recipes[mode.name]:
            if recipe.router not in all_versions:
                continue
            for runner in runners:
                engine = engine_names.get(runner["service"])
                vendor = FRAMEWORK_VENDORS.get(runner["backend"])
                if engine not in mode.backends or (
                    mode.gpu_filters and vendor not in (mode.gpu_filters.vendor or [])
                ):
                    continue
                for version in sorted(all_versions[recipe.router]) or [None]:
                    attempts = [
                        revision_match(revision, recipe, runner, version)
                        for revision in recipe.revisions
                        if revision.status == "active"
                    ]
                    eligible = [item for item in attempts if item["status"] == "match"]
                    for candidate in attempts:
                        candidate["evidence"] = verification_evidence(
                            proofs,
                            lock,
                            mode,
                            recipe,
                            engine,
                            runner,
                            version,
                            candidate,
                        )
                    matches = sorted(candidate["revision"] for candidate in eligible)
                    result = {
                        "mode": mode.name,
                        "topology": recipe.topology,
                        "router": recipe.router,
                        "router_version": version,
                        "vendor": vendor,
                        "engine": engine,
                        "engine_version": runner["service_version"],
                        "framework": runner["backend"],
                        "framework_version": runner["backend_version"],
                        "framework_variant": runner.get("backend_variant"),
                        "platform": runner["platform"],
                        "runner_image": runner["docker_image"],
                        "runner_image_manifest": runner.get("image_manifest_digest"),
                        "runner_deprecated": runner.get("deprecated", False),
                        "matching_revisions": matches,
                        "highest_match": max(
                            (
                                item["revision"]
                                for item in eligible
                                if item["auto_select"]
                            ),
                            default=None,
                        ),
                        "revisions": sorted(
                            attempts, key=lambda attempt: attempt["revision"]
                        ),
                        "status": "match" if matches else "gap",
                    }
                    if len(matches) > 1:
                        result["status"] = "overlap"
                    elif not matches and any(
                        item["status"] == "unknown" for item in attempts
                    ):
                        result["status"] = "unknown"
                    rows.append(result)
    rows.sort(key=lambda entry: json.dumps(entry, sort_keys=True))
    return {
        "schema_version": 1,
        "summary": dict(sorted(Counter(row["status"] for row in rows).items())),
        "unmapped_frameworks": sorted(
            {
                runner["backend"]
                for runner in runners
                if runner["service"] in engine_names
                and runner["backend"] not in FRAMEWORK_VENDORS
            }
        ),
        "coverage": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runner-metadata",
        type=Path,
        help="Runner JSON to evaluate (defaults to the locked installed package)",
    )
    parser.add_argument(
        "--verified",
        type=Path,
        help="PD verification records (defaults to the packaged records)",
    )
    parser.add_argument(
        "--output", type=Path, help="JSON destination (stdout if omitted)"
    )
    args = parser.parse_args()
    metadata_file = args.runner_metadata or files("gpustack_runner").joinpath(
        "runner.py.json"
    )
    metadata_bytes = metadata_file.read_bytes()
    runner_metadata = json.loads(metadata_bytes)
    assets = files("gpustack.assets")
    configs = yaml.safe_load(
        assets.joinpath("community-inference-backends.yaml").read_text()
    )
    backend_configs = {
        backend["backend_name"]: backend.get("version_configs") or {}
        for backend in configs
        if backend["backend_name"] in _ROUTER_DEPENDENCIES
    }
    asset_proof = assets.joinpath("pd-verified.json")
    input_proof = args.verified or (asset_proof if asset_proof.is_file() else None)
    proofs = (
        yaml.safe_load(input_proof.read_text(encoding="utf-8")) if input_proof else {}
    ) or {}
    report = generate_report(
        load_pd_mode_catalog(), runner_metadata, backend_configs, proofs
    )
    report["runner_metadata"] = {
        "sha256": hashlib.sha256(metadata_bytes).hexdigest(),
        "package_version": (
            package_version("gpustack-runner") if args.runner_metadata is None else None
        ),
    }
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()

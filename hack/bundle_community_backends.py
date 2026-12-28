"""Build the catalog from data files without executing community repository code."""

import base64
from pathlib import Path

import yaml


# MySQL and OceanBase store the entire data URI in a TEXT column.
_ICON_PREFIX = "data:image/png;base64,"
_MAX_LOGO_BYTES = (65_535 - len(_ICON_PREFIX)) // 4 * 3


def _remove_empty(value):
    # Match the community catalog format, retaining false and zero.
    if isinstance(value, dict):
        return {
            key: _remove_empty(item)
            for key, item in value.items()
            if item not in (None, "", [], {})
        }
    if isinstance(value, list):
        return [_remove_empty(item) for item in value if item not in (None, "", [], {})]
    return value


def _read_backend(directory: Path) -> dict:
    source = directory / "spec.yaml"
    logo = directory / "logo.png"
    for path in (source, logo):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected a regular file: {path}")

    spec = yaml.safe_load(source.read_text(encoding="utf-8"))
    name = spec.get("backend_name") if isinstance(spec, dict) else None
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Invalid backend_name in {source}")
    versions = spec.get("version_configs")
    if not isinstance(versions, dict) or not versions:
        raise ValueError(f"Missing version_configs in {source}")
    for config in versions.values():
        image = config.get("image_name") if isinstance(config, dict) else None
        if not isinstance(image, str) or not image.strip():
            raise ValueError(f"Missing image_name in {source}")
    default = spec.get("default_version")
    if default not in (None, "") and default not in versions:
        raise ValueError(f"Unknown default_version in {source}")
    if not 0 < logo.stat().st_size <= _MAX_LOGO_BYTES:
        raise ValueError(f"Expected 1 to {_MAX_LOGO_BYTES} bytes: {logo}")

    backend = _remove_empty(spec)
    backend["icon"] = _ICON_PREFIX + base64.b64encode(logo.read_bytes()).decode("ascii")
    return backend


def main() -> None:
    """Require every backend directory to contribute exactly one catalog entry."""
    entries = []
    names = set()
    for directory in sorted(Path("community").iterdir()):
        if directory.name.startswith(".") or directory.name in {
            "scripts",
            "dist",
            "__pycache__",
        }:
            continue
        if directory.is_symlink():
            raise ValueError(f"Unexpected symbolic link: {directory}")
        if not directory.is_dir():
            continue
        backend = _read_backend(directory)
        name = backend["backend_name"]
        if name in names:
            raise ValueError(f"Duplicate backend_name in {directory}/spec.yaml")
        names.add(name)
        entries.append(backend)

    if not entries:
        raise ValueError("No community backends found")
    output = Path("dist/community-inference-backends.yaml")
    output.parent.mkdir(exist_ok=True)
    output.write_text(
        yaml.safe_dump(entries, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )


if __name__ == "__main__":
    main()

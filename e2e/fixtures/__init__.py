"""Test fixtures and static test assets."""

from pathlib import Path

FIXTURES_DIR = Path(__file__).resolve().parent
ASSETS_DIR = FIXTURES_DIR / "assets"
IMAGES_DIR = ASSETS_DIR / "images"
AUDIO_DIR = ASSETS_DIR / "audio"


def asset_path(*parts: str) -> Path:
    """Return the absolute path to a file under ``fixtures/assets/``.

    Args:
        *parts: Path segments relative to the assets directory,
            e.g. ``asset_path("images", "cat.png")``.

    Returns:
        The resolved absolute path.
    """
    return ASSETS_DIR.joinpath(*parts).resolve()

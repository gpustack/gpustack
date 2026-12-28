from pathlib import Path

from gpustack.utils import cache


def test_failed_save_leaves_no_temp_file(config, monkeypatch):
    """A failed cache write keeps the old value and removes its temporary file."""
    assert cache.save_cache("atomic", "key", "old")

    def fail(*args):
        raise OSError("replace failed")

    monkeypatch.setattr(cache.os, "replace", fail)
    assert not cache.save_cache("atomic", "key", "new")
    assert [p.name for p in (Path(config.cache_dir) / "atomic").iterdir()] == ["key"]
    assert cache.load_cache("atomic", "key") == ("old", True)

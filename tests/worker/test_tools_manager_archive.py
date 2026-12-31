"""save_archive writes the archive where the caller asked for it.

make_archive always appends its own suffix to the name it is given, so the
command used to leave "tools.tar" at "tools.tar.gz" and log the name it was
given. A following load-archive with the same path then found nothing.
"""

import tarfile

from gpustack.worker.tools_manager import ToolsManager


def _manager(bin_dir):
    manager = object.__new__(ToolsManager)
    manager.third_party_bin_path = bin_dir
    return manager


def _bin_dir(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "gguf-parser").write_text("binary")
    return bin_dir


def test_save_archive_writes_the_exact_path_it_was_given(tmp_path):
    target = tmp_path / "out" / "tools.tar"

    _manager(_bin_dir(tmp_path)).save_archive(str(target))

    assert target.is_file()
    assert not (tmp_path / "out" / "tools.tar.gz").exists()
    with tarfile.open(target, "r:gz") as tar:
        assert any(name.endswith("gguf-parser") for name in tar.getnames())


def test_save_archive_does_not_double_the_suffix(tmp_path):
    target = tmp_path / "tools.tar.gz"

    _manager(_bin_dir(tmp_path)).save_archive(str(target))

    assert target.is_file()
    assert not (tmp_path / "tools.tar.gz.tar.gz").exists()


def test_save_archive_creates_the_directory(tmp_path):
    target = tmp_path / "deep" / "nested" / "tools.tar.gz"

    _manager(_bin_dir(tmp_path)).save_archive(str(target))

    assert target.is_file()

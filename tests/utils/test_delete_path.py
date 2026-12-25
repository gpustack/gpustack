from gpustack.utils.file import delete_path


def test_delete_path_confines_regular_files_and_base_dir(tmp_path):
    base_dir = tmp_path / "cache"
    base_dir.mkdir()
    inside = base_dir / "model.bin"
    inside.write_bytes(b"ok")
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"keep")

    delete_path(str(outside), allowed_base_dir=str(base_dir))
    assert outside.exists()

    delete_path(str(base_dir / ".." / "outside.bin"), allowed_base_dir=str(base_dir))
    assert outside.exists()

    delete_path(str(base_dir), allowed_base_dir=str(base_dir))
    assert base_dir.exists()
    assert inside.exists()

    delete_path(str(inside), allowed_base_dir=str(base_dir))
    assert not inside.exists()
    assert base_dir.exists()


def test_delete_path_symlink_boundaries(tmp_path):
    base_dir = tmp_path / "cache"
    base_dir.mkdir()
    outside_file = tmp_path / "secret.txt"
    outside_file.write_text("keep")
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    outside_dir_child = outside_dir / "data.txt"
    outside_dir_child.write_text("keep")

    in_cache_blob = base_dir / "blob.bin"
    in_cache_blob.write_bytes(b"blob")
    in_cache_link = base_dir / "snapshot.bin"
    in_cache_link.symlink_to(in_cache_blob)

    escaping_file_link = base_dir / "link_to_outside_file"
    escaping_file_link.symlink_to(outside_file)
    escaping_dir_link = base_dir / "link_to_outside_dir"
    escaping_dir_link.symlink_to(outside_dir)

    delete_path(str(in_cache_link), allowed_base_dir=str(base_dir))
    assert not in_cache_link.exists()
    assert not in_cache_blob.exists()

    delete_path(str(escaping_file_link), allowed_base_dir=str(base_dir))
    assert not escaping_file_link.is_symlink()
    assert outside_file.exists()

    delete_path(str(escaping_dir_link), allowed_base_dir=str(base_dir))
    assert not escaping_dir_link.is_symlink()
    assert outside_dir_child.exists()


def test_delete_path_handles_symlink_loop_within_base(tmp_path):
    base_dir = tmp_path / "cache"
    base_dir.mkdir()
    link_a = base_dir / "a"
    link_b = base_dir / "b"
    link_a.symlink_to(link_b)
    link_b.symlink_to(link_a)

    delete_path(str(link_a), allowed_base_dir=str(base_dir))
    assert not link_a.is_symlink()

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


def test_delete_path_rejects_relative_paths_against_cwd(tmp_path, monkeypatch):
    base_dir = tmp_path / "cache"
    base_dir.mkdir()
    cwd_dir = tmp_path / "cwd"
    cwd_dir.mkdir()
    outside_data = cwd_dir / "data"
    outside_data.mkdir()
    canary = outside_data / "keep.txt"
    canary.write_text("keep")

    monkeypatch.chdir(cwd_dir)
    delete_path("data", allowed_base_dir=str(base_dir))
    delete_path("data/keep.txt", allowed_base_dir=str(base_dir))

    assert outside_data.exists()
    assert canary.exists()


def test_delete_path_supports_multiple_bases_without_unlinking_base_symlink(tmp_path):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    volume_hf = tmp_path / "volume_hf"
    volume_hf.mkdir()
    hf_link = cache_dir / "huggingface"
    hf_link.symlink_to(volume_hf)

    model_file = volume_hf / "weights.bin"
    model_file.write_bytes(b"weights")
    outside_file = tmp_path / "outside.txt"
    outside_file.write_text("keep")
    escaping_link = volume_hf / "escape.bin"
    escaping_link.symlink_to(outside_file)

    allowed = [str(cache_dir), str(volume_hf)]
    # Neither the symlinked source cache root nor its target directory may be deleted.
    delete_path(str(hf_link), allowed_base_dir=allowed)
    delete_path(str(volume_hf), allowed_base_dir=allowed)
    assert hf_link.is_symlink()
    assert volume_hf.exists()

    delete_path(str(hf_link / "weights.bin"), allowed_base_dir=allowed)
    assert not model_file.exists()

    delete_path(str(hf_link / "escape.bin"), allowed_base_dir=allowed)
    assert not escaping_link.is_symlink()
    assert outside_file.exists()


def test_delete_path_preserves_protected_entries_inside_deleted_dir(tmp_path):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    volume_hf = tmp_path / "volume_hf"
    volume_hf.mkdir()
    parent_dir = cache_dir / "nested"
    parent_dir.mkdir()
    removable = parent_dir / "temp.bin"
    removable.write_bytes(b"tmp")
    protected_link = parent_dir / "hf_mount"
    protected_link.symlink_to(volume_hf)

    allowed = [str(cache_dir), str(volume_hf)]
    delete_path(str(parent_dir), allowed_base_dir=allowed)

    assert not removable.exists()
    assert protected_link.is_symlink()
    assert parent_dir.exists()
    assert volume_hf.exists()

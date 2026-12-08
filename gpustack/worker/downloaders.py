import fnmatch
import hashlib
import logging
import modelscope
import os
from pathlib import Path, PurePosixPath
from posixpath import commonpath
import re
import shutil
import stat
from tempfile import TemporaryDirectory
from typing import Callable, List, Optional, Union
from packaging.version import Version
from tqdm.contrib.concurrent import thread_map

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import tqdm as hf_tqdm
from modelscope.hub.api import HubApi
from modelscope.hub.file_download import model_file_download
from modelscope.hub.snapshot_download import (
    snapshot_download as modelscope_snapshot_download,
)
from modelscope.hub.utils.utils import model_id_to_group_owner_name
from modelscope.utils.constant import DEFAULT_MODEL_REVISION

from gpustack.schemas.model_files import (
    TOKENIZER_ONLY_SOURCE_INDEX_PREFIX,
    ModelFile,
)
from gpustack.schemas.models import Model, ModelSource, SourceEnum, get_mmproj_filename
from gpustack.utils import file
from gpustack.utils.hub import (
    is_mmproj_repo_path,
    match_hugging_face_files,
    match_model_scope_file_paths,
    select_most_suitable_extra_file,
    FileEntry,
)
from gpustack.utils.locks import HeartbeatSoftFileLock
from gpustack.utils.model_tokenizer import (
    MAX_TOKENIZER_BYTES,
    REQUIRED_TOKENIZER_FILES,
    TOKENIZER_CACHE_SUBDIR,
    TOKENIZER_FILES,
    TokenizerAssetError,
    read_tokenizer_files,
)

logger = logging.getLogger(__name__)


class HfDownloadProgress(hf_tqdm):
    """Identify file progress separately from Xet network transfer progress."""

    def __init__(self, *args, **kwargs):
        self._gpustack_track_download = not (kwargs.get('name') or '').endswith(
            '.transfer'
        )
        self._gpustack_xet_download = (kwargs.get('name') or '').startswith(
            'huggingface_hub.xet_get'
        )
        super().__init__(*args, **kwargs)


def download_model(
    model: ModelSource,
    local_dir: Optional[str] = None,
    cache_dir: Optional[str] = None,
    huggingface_token: Optional[str] = None,
    model_scope_files: Optional[List[str]] = None,
    huggingface_progress: Optional[Callable[[str, int], None]] = None,
    huggingface_cancel_check: Optional[Callable[[], None]] = None,
) -> List[str]:
    if model.source == SourceEnum.HUGGING_FACE:
        return HfDownloader.download(
            repo_id=model.huggingface_repo_id,
            filename=model.huggingface_filename,
            extra_filename=get_mmproj_filename(model),
            token=huggingface_token,
            local_dir=local_dir,
            cache_dir=os.path.join(cache_dir, "huggingface"),
            owner_worker_id=getattr(model, "worker_id", None),
            progress_callback=huggingface_progress,
            cancel_check=huggingface_cancel_check,
        )
    elif model.source == SourceEnum.MODEL_SCOPE:
        return ModelScopeDownloader.download(
            model_id=model.model_scope_model_id,
            file_path=model.model_scope_file_path,
            extra_file_path=get_mmproj_filename(model),
            local_dir=local_dir,
            cache_dir=os.path.join(cache_dir, "model_scope"),
            owner_worker_id=getattr(model, "worker_id", None),
            matching_files=model_scope_files,
        )
    elif model.source == SourceEnum.LOCAL_PATH:
        return file.get_sharded_file_paths(model.local_path)


def _tokenizer_cache_path(model: ModelFile, cache_dir: str) -> Path:
    key = (model.source_index or '').removeprefix(TOKENIZER_ONLY_SOURCE_INDEX_PREFIX)
    if (
        model.id is None
        or not model.tokenizer_only
        or not re.fullmatch(r'[0-9a-f]{64}', key)
    ):
        raise TokenizerAssetError('Invalid Router tokenizer cache key')
    root = Path(cache_dir) / TOKENIZER_CACHE_SUBDIR
    if root.is_symlink():
        raise TokenizerAssetError(
            'Router tokenizer cache directory cannot be a symlink'
        )
    # A delayed delete must only remove the files owned by the deleted record.
    return root / f'{key}-{model.id}'


def _tokenizer_cache_lock(path: Path, model: ModelFile) -> HeartbeatSoftFileLock:
    return HeartbeatSoftFileLock(
        str(path.with_name(f'.{path.name}.lock')), owner_worker_id=model.worker_id
    )


def _remove_tokenizer_cache(path: Path) -> None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    if stat.S_ISDIR(info.st_mode):
        path.chmod(0o700)
        shutil.rmtree(path)
    else:
        path.unlink()


def _tokenizer_staging_prefix(path: Path) -> str:
    return f'.{path.name}.staging-'


def _clean_tokenizer_staging(path: Path) -> None:
    for directory in path.parent.glob(f'{_tokenizer_staging_prefix(path)}*'):
        _remove_tokenizer_cache(directory)


def delete_tokenizer_cache(model: ModelFile, cache_dir: str) -> None:
    """Remove only this ModelFile's private cache and never follow a symlink."""
    path = _tokenizer_cache_path(model, cache_dir)
    if path.parent.exists():
        with _tokenizer_cache_lock(path, model):
            _remove_tokenizer_cache(path)
            _clean_tokenizer_staging(path)


def _repo_file_path(name: Optional[str]) -> Optional[PurePosixPath]:
    if not isinstance(name, str) or not name or '\\' in name or '\0' in name:
        return None
    if any(part in ('', '.', '..') or ':' in part for part in name.split('/')):
        return None
    return PurePosixPath(name)


def _select_tokenizer_files(
    files: List[FileEntry], model_filename: Optional[str]
) -> tuple[PurePosixPath, dict[PurePosixPath, FileEntry]]:
    entries = {
        path: entry
        for entry in files
        if (entry.file_type or '').lower() not in ('directory', 'dir', 'tree')
        if (path := _repo_file_path(entry.rfilename)) is not None
    }
    directory = PurePosixPath('.')
    if model_filename:
        parents = [
            path.parent
            for path in entries
            if fnmatch.fnmatchcase(path.as_posix(), model_filename)
        ]
        if not parents:
            raise TokenizerAssetError('No repository file matches the model filename')
        directory = PurePosixPath(commonpath(parents))

    for candidate in (directory, *directory.parents):
        if all(candidate / name in entries for name in REQUIRED_TOKENIZER_FILES):
            selected = {
                candidate / name: entries[candidate / name]
                for name in TOKENIZER_FILES
                if candidate / name in entries
            }
            if (
                sum(entry.size for entry in selected.values() if entry.size is not None)
                > MAX_TOKENIZER_BYTES
            ):
                raise TokenizerAssetError(
                    'Router tokenizer assets exceed the supported file limits'
                )
            return candidate, selected
    raise TokenizerAssetError(
        'The model repository must contain tokenizer.json and tokenizer_config.json'
    )


def _matches_tokenizer_entry(content: bytes, entry: FileEntry) -> bool:
    if entry.size is not None and len(content) != entry.size:
        return False
    if (
        entry.sha256
        and hashlib.sha256(content).hexdigest().lower() != entry.sha256.lower()
    ):
        return False
    return True


def _fetch_remote_tokenizer(
    model: ModelFile,
    target: Path,
    token: Optional[str],
    cancel_check: Callable[[], None],
) -> dict[str, bytes]:
    if model.source == SourceEnum.HUGGING_FACE:
        repo_id = model.huggingface_repo_id
        info = HfApi(token=token).repo_info(repo_id, files_metadata=True)
        files = [FileEntry(item.rfilename, item.size) for item in (info.siblings or [])]
        directory, selected = _select_tokenizer_files(files, model.huggingface_filename)

        def fetch(name: str):
            return hf_hub_download(
                repo_id=repo_id,
                filename=name,
                revision=info.sha,
                token=token,
                local_dir=target,
            )

    elif model.source == SourceEnum.MODEL_SCOPE:
        files = ModelScopeDownloader.get_model_file_info(model)
        directory, selected = _select_tokenizer_files(
            files, model.model_scope_file_path
        )

        def fetch(name: str):
            return model_file_download(
                model_id=model.model_scope_model_id,
                file_path=name,
                revision=DEFAULT_MODEL_REVISION,
                local_dir=str(target),
            )

    else:
        raise TokenizerAssetError(
            'Tokenizer-only downloads require a remote model source'
        )

    target.mkdir(mode=0o700)
    expected_target = target.resolve()
    expected_directory = expected_target / directory
    for path in selected:
        cancel_check()
        fetched = fetch(path.as_posix())
        if (
            fetched is None
            or Path(fetched).name != path.name
            or Path(fetched).resolve() != expected_target / path
        ):
            raise TokenizerAssetError(
                'The tokenizer asset was not downloaded into staging'
            )
    source = target / directory
    if source.resolve() != expected_directory:
        raise TokenizerAssetError(
            'The tokenizer directory was not downloaded into staging'
        )
    contents = read_tokenizer_files(source, router='Router')
    if any(
        path.name not in contents
        or not _matches_tokenizer_entry(contents[path.name], entry)
        for path, entry in selected.items()
    ):
        raise TokenizerAssetError(
            'A downloaded tokenizer asset differs from its repository metadata'
        )
    return {path.name: contents[path.name] for path in selected}


def download_tokenizer(
    model: ModelFile,
    cache_dir: str,
    huggingface_token: Optional[str],
    cancel_check: Callable[[], None],
) -> tuple[Path, int]:
    """Download a bounded tokenizer snapshot and publish it with one atomic rename."""
    path = _tokenizer_cache_path(model, cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with _tokenizer_cache_lock(path, model):
        cancel_check()
        _clean_tokenizer_staging(path)
        if path.is_dir() and not path.is_symlink():
            try:
                contents = read_tokenizer_files(path, router='Router')
            except TokenizerAssetError:
                pass
            else:
                if {item.name for item in path.iterdir()} == contents.keys():
                    # Reseal a reused snapshot; the Router reads it as UID 1000.
                    for name in contents:
                        (path / name).chmod(0o444)
                    path.chmod(0o555)
                    return path, sum(map(len, contents.values()))
        _remove_tokenizer_cache(path)
        with TemporaryDirectory(
            prefix=_tokenizer_staging_prefix(path), dir=path.parent
        ) as work_dir:
            staging = Path(work_dir)
            contents = _fetch_remote_tokenizer(
                model, staging / 'download', huggingface_token, cancel_check
            )
        # A sibling rename keeps the read-only directory sealed during publish.
        with TemporaryDirectory(
            prefix=_tokenizer_staging_prefix(path), dir=path.parent
        ) as ready_dir:
            ready = Path(ready_dir)
            for name, content in contents.items():
                asset = ready / name
                asset.write_bytes(content)
                asset.chmod(0o444)
            cancel_check()
            ready.chmod(0o555)
            ready.rename(path)
        return path, sum(map(len, contents.values()))


def get_model_file_info(
    model: Model,
    huggingface_token: Optional[str] = None,
    cache_dir: Optional[str] = None,
) -> List[FileEntry]:
    if model.source == SourceEnum.HUGGING_FACE:
        return HfDownloader.get_model_file_info(
            model=model,
            token=huggingface_token,
        )
    elif model.source == SourceEnum.MODEL_SCOPE:
        return ModelScopeDownloader.get_model_file_info(
            model=model,
        )
    elif model.source == SourceEnum.LOCAL_PATH:
        sharded_or_original_file_paths = file.get_sharded_file_paths(model.local_path)
        file_list = [
            FileEntry(f, file.getsize(f)) for f in sharded_or_original_file_paths
        ]
        return file_list

    raise ValueError(f"Unsupported model source: {model.source}")


def select_model_scope_file_info(
    files: List[FileEntry], model: ModelSource
) -> List[FileEntry]:
    """Select the ModelScope files used for size, progress, and download.

    Main files come first and the mmproj extra file is appended last, so
    downstream consumers that take the first entry (e.g. resolved_path)
    always see a main-model file."""
    by_path = {
        file.rfilename: file
        for file in files
        if file.rfilename and file.file_type != 'tree'
    }
    if not model.model_scope_file_path:
        main_paths = [p for p in sorted(by_path) if not is_mmproj_repo_path(p)]
        extra_paths = [p for p in sorted(by_path) if is_mmproj_repo_path(p)]
        return [by_path[p] for p in main_paths + extra_paths]

    selected = {
        path for path in by_path if fnmatch.fnmatch(path, model.model_scope_file_path)
    }
    if not selected:
        return []

    def _partition(paths: List[str]) -> List[str]:
        return sorted(p for p in paths if not is_mmproj_repo_path(p)) + sorted(
            p for p in paths if is_mmproj_repo_path(p)
        )

    extra_pattern = get_mmproj_filename(model)
    if extra_pattern:
        extra = select_most_suitable_extra_file(
            [path for path in by_path if fnmatch.fnmatch(path, extra_pattern)]
        )
        if extra:
            selected.discard(extra)
            return [by_path[p] for p in _partition(list(selected))] + [by_path[extra]]
    return [by_path[p] for p in _partition(list(selected))]


class HfDownloader:
    _registry_url = "https://huggingface.co"

    @classmethod
    def get_model_file_info(cls, model: Model, token: Optional[str]) -> List[FileEntry]:

        api = HfApi(token=token)
        repo_info = api.repo_info(model.huggingface_repo_id, files_metadata=True)
        file_list = [FileEntry(f.rfilename, f.size) for f in (repo_info.siblings or [])]
        return file_list

    @classmethod
    def download(
        cls,
        repo_id: str,
        filename: Optional[str],
        extra_filename: Optional[str],
        token: Optional[str] = None,
        local_dir: Optional[Union[str, os.PathLike[str]]] = None,
        cache_dir: Optional[Union[str, os.PathLike[str]]] = None,
        max_workers: int = 8,
        owner_worker_id: Optional[int] = None,
        progress_callback: Optional[Callable[[str, int], None]] = None,
        cancel_check: Optional[Callable[[], None]] = None,
    ) -> List[str]:
        """Download a model from the Hugging Face Hub.

        Args:
            repo_id:
                The model repo id.
            filename:
                A filename or glob pattern to match the model file in the repo.
            token:
                The Hugging Face API token.
            local_dir:
                The local directory to save the model to.
            max_workers (`int`, *optional*):
                Number of concurrent threads to download files (1 thread = 1 file download).
                Defaults to 8.
            progress_callback:
                Report each repo-relative file's current valid byte count.
            cancel_check:
                Raise when the download has been cancelled.

        Returns:
            The paths to the downloaded model files.
        """

        group_or_owner, name = model_id_to_group_owner_name(repo_id)
        lock_filename = os.path.join(cache_dir, group_or_owner, f"{name}.lock")

        if local_dir is None:
            local_dir = os.path.join(cache_dir, group_or_owner, name)

        logger.info(f"Retrieving file lock: {lock_filename}")
        with HeartbeatSoftFileLock(lock_filename, owner_worker_id=owner_worker_id):
            if filename:
                return cls.download_file(
                    repo_id=repo_id,
                    filename=filename,
                    token=token,
                    local_dir=local_dir,
                    extra_filename=extra_filename,
                    progress_callback=progress_callback,
                    cancel_check=cancel_check,
                )

            # huggingface_hub>=1.0 snapshot_download aggregates per-file progress
            # through a non-tqdm wrapper. Reuse download_file with "*" so each
            # file still gets its own tqdm.
            cls.download_file(
                repo_id=repo_id,
                filename="*",
                extra_filename=None,
                token=token,
                local_dir=local_dir,
                max_workers=max_workers,
                progress_callback=progress_callback,
                cancel_check=cancel_check,
            )
            return [local_dir]

    @classmethod
    def download_file(
        cls,
        repo_id: str,
        filename: Optional[str],
        token: Optional[str] = None,
        local_dir: Optional[Union[str, os.PathLike[str]]] = None,
        max_workers: int = 8,
        extra_filename: Optional[str] = None,
        progress_callback: Optional[Callable[[str, int], None]] = None,
        cancel_check: Optional[Callable[[], None]] = None,
    ) -> List[str]:
        """Download a model from the Hugging Face Hub.
        Args:
            repo_id: The model repo id.
            filename: A filename or glob pattern to match the model file in the repo.
            token: The Hugging Face API token.
            local_dir: The local directory to save the model to.
            progress_callback: Report each file's current valid byte count.
            cancel_check: Raise when the download has been cancelled.
        Returns:
            The path to the downloaded model.
        """

        if cancel_check is not None:
            cancel_check()
        matching_files = match_hugging_face_files(
            repo_id, filename, extra_filename, token
        )

        if len(matching_files) == 0:
            raise ValueError(f"No file found in {repo_id} that match {filename}")

        logger.info(f"Downloading model {repo_id}/{filename}")

        # Pass full repo-relative paths so files from mixed directories
        # (e.g. weights in a subfolder + mmproj at repo root) all download.
        def _inner_hf_hub_download(repo_file: str) -> str:
            if cancel_check is not None:
                cancel_check()

            def report(downloaded: int):
                if progress_callback is not None:
                    progress_callback(repo_file, downloaded)

            class FileProgress(HfDownloadProgress):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    if cancel_check is not None:
                        cancel_check()
                    if self._gpustack_track_download:
                        report(self.n)

                def update(self, n=1):
                    result = super().update(n)
                    if self._gpustack_track_download:
                        report(self.n)
                    return result

            try:
                path = hf_hub_download(
                    repo_id=repo_id,
                    filename=repo_file,
                    token=token,
                    local_dir=local_dir,
                    tqdm_class=FileProgress,
                )
                if cancel_check is not None:
                    cancel_check()
                downloaded = os.path.getsize(path)
            except BaseException:
                # The SDK removes failed temporary files before propagating
                # the error. Their bytes no longer contribute to completion.
                report(0)
                raise
            # Cache hits need no tqdm bar, but still contribute valid bytes.
            report(downloaded)
            return path

        downloaded_files = thread_map(
            _inner_hf_hub_download,
            matching_files,
            desc=f"Fetching {len(matching_files)} files",
            max_workers=max_workers,
        )

        logger.info(f"Downloaded model {repo_id}/{filename}")
        # thread_map preserves the matching_files order. Keep main weights
        # ahead of mmproj files so downstream first-entry consumers
        # (resolved_path) always see a main-model file, even when the user
        # pattern matched the projector too.
        paths_by_file = dict(zip(matching_files, downloaded_files))
        ordered_files = [f for f in matching_files if not is_mmproj_repo_path(f)] + [
            f for f in matching_files if is_mmproj_repo_path(f)
        ]
        return [paths_by_file[f] for f in ordered_files]

    def __call__(self):
        return self.download()


class ModelScopeDownloader:

    @classmethod
    def get_model_file_info(cls, model: Model) -> List[FileEntry]:
        # Both SDK paths must retain Type for directory filtering and Sha256
        # for cached-file progress. ModelScope <1.38 returns them from
        # get_model_files; 1.38+ drops them there, so use the raw listing
        # consumed by snapshot_download instead.
        if Version(modelscope.__version__) >= Version('1.38.0'):
            from modelscope_hub import HubApi as ModelScopeHubApi

            repo_files = ModelScopeHubApi().legacy.list_repo_files(
                model.model_scope_model_id, 'model', recursive=True
            )
        else:
            repo_files = HubApi().get_model_files(
                model.model_scope_model_id, recursive=True
            )
        file_list = [
            FileEntry(
                f.get('Path'),
                f.get('Size'),
                file_type=f.get('Type') or f.get('type'),
                sha256=f.get('Sha256') or f.get('sha256'),
            )
            for f in repo_files
        ]
        return file_list

    @classmethod
    def download(
        cls,
        model_id: str,
        file_path: Optional[str],
        extra_file_path: Optional[str],
        local_dir: Optional[Union[str, os.PathLike[str]]] = None,
        cache_dir: Optional[Union[str, os.PathLike[str]]] = None,
        owner_worker_id: Optional[int] = None,
        matching_files: Optional[List[str]] = None,
    ) -> List[str]:
        """Download a model from Model Scope.

        Args:
            model_id:
                The model id.
            file_path:
                A filename or glob pattern to match the model file in the repo.
            cache_dir:
                The cache directory to save the model to.

        Returns:
            The path to the downloaded model.
        """

        group_or_owner, name = model_id_to_group_owner_name(model_id)
        lock_filename = os.path.join(cache_dir, group_or_owner, f"{name}.lock")

        if local_dir is None:
            local_dir = os.path.join(cache_dir, group_or_owner, name)

        logger.info(f"Retrieving file lock: {lock_filename}")
        with HeartbeatSoftFileLock(lock_filename, owner_worker_id=owner_worker_id):
            if file_path:
                if matching_files is None:
                    matching_files = match_model_scope_file_paths(
                        model_id, file_path, extra_file_path
                    )
                if len(matching_files) == 0:
                    raise ValueError(
                        f"No file found in {model_id} that match {file_path}"
                    )

                model_dir = modelscope_snapshot_download(
                    model_id=model_id,
                    local_dir=local_dir,
                    allow_patterns=matching_files,
                )
                return [os.path.join(model_dir, file) for file in matching_files]

            modelscope_snapshot_download(
                model_id=model_id,
                local_dir=local_dir,
                allow_patterns=matching_files,
            )
            return [local_dir]

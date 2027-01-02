import asyncio
import json
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
import glob
import hashlib
import logging
import os
from pathlib import Path
import platform
import re
import time
import threading
from typing import Dict, List, Optional, Sequence, Tuple, Union

from filelock import Timeout
import modelscope
import setproctitle
from modelscope.hub.constants import TEMPORARY_FOLDER_NAME, API_FILE_DOWNLOAD_CHUNK_SIZE
from multiprocessing import cpu_count, get_context
from multiprocessing.managers import SyncManager
from packaging.version import Version
from huggingface_hub._local_folder import get_local_download_paths
from huggingface_hub.file_download import get_hf_file_metadata, hf_hub_url
import huggingface_hub.constants
from huggingface_hub.utils import build_hf_headers

from gpustack.api.exceptions import NotFoundException
from gpustack.config.config import Config
from gpustack.logging import setup_logging
from gpustack.schemas.model_files import ModelFile, ModelFileUpdate, ModelFileStateEnum
from gpustack.client import ClientSet
from gpustack.schemas.models import SourceEnum
from gpustack.server.bus import Event, EventType
from gpustack.utils import hub
from gpustack.utils.file import delete_path, get_local_file_size_in_byte
from gpustack.utils.path_security import PathSecurityError, resolve_safe_path
from gpustack.utils.task import (
    PLACEMENT_RECONNECT_MAX_SECONDS,
    watch_reconnect_delay,
)
from gpustack.worker import downloaders
from gpustack.config.registration import read_worker_token
from gpustack.utils.locks import read_lock_info, get_lock_path

logger = logging.getLogger(__name__)

max_concurrent_downloads = 5


def _glob_base_within_dir(
    pattern: str,
    base_dir: Union[str, os.PathLike, Sequence[Union[str, os.PathLike]]],
) -> bool:
    """Return whether the non-wildcard prefix of an absolute ``pattern`` resolves within ``base_dir``."""
    if not pattern or "\x00" in pattern or not os.path.isabs(pattern):
        return False
    candidate = Path(pattern)
    while any(glob.has_magic(part) for part in candidate.parts):
        parent = candidate.parent
        if parent == candidate:
            return False
        candidate = parent
    base_dirs = (
        [base_dir] if isinstance(base_dir, (str, os.PathLike)) else list(base_dir)
    )
    for allowed_base in base_dirs:
        try:
            resolve_safe_path(candidate, base_dir=allowed_base, allow_base_itself=True)
            return True
        except PathSecurityError:
            continue
    return False


def _cleanup_allowed_dirs(cache_dir: str, source: SourceEnum) -> List[str]:
    """Return the allowed cleanup root directories for ``source``.

    Includes ``cache_dir`` and, when present, the resolved source-specific cache
    subdirectory (such as a symlinked ``<cache_dir>/huggingface`` volume mount)
    so files inside it can still be cleaned up without widening cleanup to an
    ancestor of ``cache_dir`` or the filesystem root.
    """
    allowed = [cache_dir]
    subdir_name = {
        SourceEnum.HUGGING_FACE: "huggingface",
        SourceEnum.MODEL_SCOPE: "model_scope",
    }.get(source)
    if not subdir_name:
        return allowed
    try:
        resolved_cache = resolve_safe_path(cache_dir)
        subdir = Path(cache_dir) / subdir_name
        if not subdir.exists():
            return allowed
        resolved_subdir = resolve_safe_path(subdir)
    except PathSecurityError:
        return allowed
    if resolved_subdir == resolved_subdir.parent:
        return allowed
    if resolved_cache.is_relative_to(resolved_subdir):
        return allowed
    resolved_str = str(resolved_subdir)
    if resolved_str not in allowed:
        allowed.append(resolved_str)
    return allowed


def _cleanup_download_log(config_log_dir, model_file_id):
    """
    Clean up the download log file
    """
    try:
        log_dir = Path(config_log_dir) / "serve"
        download_log_file_path = log_dir / f"model_file_{model_file_id}.download.log"

        if not download_log_file_path.exists():
            return

        download_log_file_path.unlink()
        logger.debug(f"Cleaned up download log file: {download_log_file_path}")
    except Exception as e:
        logger.warning(
            f"Failed to clean up download log file for model file {model_file_id}: {e}"
        )


class ModelFileManager:
    def __init__(
        self,
        worker_id: int,
        clientset: ClientSet,
        cfg: Config,
    ):
        self._worker_id = worker_id
        self._config = cfg
        self._clientset = clientset
        self._active_downloads: Dict[int, Tuple] = {}
        self._mp_manager = None
        self._download_pool = None
        self._background_tasks: set = set()

    def _spawn_background_task(self, coro) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._background_tasks.add(task)

        def _on_done(t: asyncio.Task):
            self._background_tasks.discard(t)
            if not t.cancelled() and t.exception() is not None:
                logger.error(f"Background model file task failed: {t.exception()}")

        task.add_done_callback(_on_done)
        return task

    async def watch_model_files(self):
        self._prerun()
        while True:
            try:
                logger.debug("Started watching model files.")
                await self._clientset.model_files.awatch(
                    callback=self._handle_model_file_event,
                    params={
                        "worker_id": self._worker_id,
                        "include_tokenizer_only": True,
                    },
                )
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Failed to watch model files: {e}")
                await asyncio.sleep(
                    watch_reconnect_delay(max_seconds=PLACEMENT_RECONNECT_MAX_SECONDS)
                )

    def _prerun(self):
        # Download-related children (the shared manager and the pool workers)
        # must not inherit the parent's pooled sockets: a forked child keeps
        # half-closed fds alive even after the parent closes its own copies.
        spawn = get_context("spawn")
        self._start_mp_manager(spawn)
        self._start_download_pool(spawn)

    def _start_mp_manager(self, spawn=None):
        if spawn is None:
            spawn = get_context("spawn")
        old_manager = self._mp_manager
        self._mp_manager = None
        if old_manager is not None:
            try:
                old_manager.shutdown()
            except Exception as e:
                logger.debug(f"Error shutting down old SyncManager: {e}")
        self._mp_manager = SyncManager(ctx=spawn)
        self._mp_manager.start(
            initializer=setproctitle.setproctitle,
            initargs=('gpustack_model_file_manager',),
        )

    def _start_download_pool(self, spawn=None):
        if spawn is None:
            spawn = get_context("spawn")
        self._download_pool = ProcessPoolExecutor(
            max_workers=min(max_concurrent_downloads, cpu_count()),
            mp_context=spawn,
            initializer=setproctitle.setproctitle,
            initargs=('gpustack_model_file_download',),
        )

    def _recreate_download_pool(self, broken_pool):
        """Replace ``broken_pool`` unless another download already did.

        Every download in flight on a pool fails when it breaks, so each of them
        asks for a replacement. Only the first may act: the pool in place by then
        is healthy and may already run other downloads.
        """
        if self._download_pool is not broken_pool:
            return
        old_pool = self._download_pool
        self._download_pool = None
        if old_pool is not None:
            try:
                old_pool.shutdown(wait=False, cancel_futures=False)
            except Exception as e:
                logger.debug(f"Error shutting down broken download pool: {e}")
        self._start_download_pool()

    def _handle_model_file_event(self, event: Event):
        mf = ModelFile.model_validate(event.data)

        if mf.worker_id != self._worker_id:
            # Ignore model files that are not assigned to this worker.
            return

        logger.trace(f"Received model file event: {event.type} {mf.id} {mf.state}")

        if event.type == EventType.DELETED:
            self._spawn_background_task(self._handle_deletion(mf))
        elif event.type in {EventType.CREATED, EventType.UPDATED}:
            if mf.state != ModelFileStateEnum.DOWNLOADING:
                return
            self._create_download_task(mf)

    def _update_model_file(self, id: int, **kwargs):
        model_file_public = self._clientset.model_files.get(id=id)

        model_file_update = ModelFileUpdate(**model_file_public.model_dump())
        for key, value in kwargs.items():
            setattr(model_file_update, key, value)

        self._clientset.model_files.update(id=id, model_update=model_file_update)

    async def _update_model_file_async(self, id: int, **kwargs) -> None:
        try:
            await asyncio.to_thread(self._update_model_file, id, **kwargs)
        except Exception as e:
            logger.error(f"Failed to update model file {id} state: {e}")

    async def _handle_deletion(self, model_file: ModelFile):
        entry = self._active_downloads.pop(model_file.id, None)
        if entry:
            future, cancel_flag = entry
            cancel_flag.set()
            future.cancel()
            try:
                await asyncio.wrap_future(future)
            except (asyncio.CancelledError, NotFoundException):
                pass
            except Exception as e:
                logger.error(
                    f"Error while cancelling download for {model_file.readable_source}(id: {model_file.id}): {e}"
                )
            finally:
                logger.info(
                    f"Cancelled download for deleted model: {model_file.readable_source}(id: {model_file.id})"
                )

        if model_file.cleanup_on_delete:
            await self._delete_model_file(model_file)

    async def get_hf_file_metadata(self, model_file: ModelFile, filename: str):
        token = self._config.huggingface_token
        url = hf_hub_url(model_file.huggingface_repo_id, filename)
        headers = build_hf_headers(token=token)

        metadata = await asyncio.to_thread(
            get_hf_file_metadata,
            url=url,
            timeout=huggingface_hub.constants.DEFAULT_ETAG_TIMEOUT,
            headers=headers,
            token=token,
        )
        return metadata

    async def _get_incomplete_model_files(  # noqa: C901
        self, model_file: ModelFile
    ) -> set:
        """
        Finds cached files of models being downloaded.
        1.For models from Hugging Face, their .incomplete filenames are encoded. The process requires:
        [filename_pattern → model_name → etag → incomplete_pattern → .incomplete_filename] to ultimately confirm the file.
        2.For models from ModelScope, the incomplete files are stored in a temporary folder,
        or beside the target file since ModelScope 1.38,
        we just need to find them by the filename pattern.
        """
        paths_to_delete = set()
        allowed_dirs = _cleanup_allowed_dirs(self._config.cache_dir, model_file.source)

        try:
            if model_file.source == SourceEnum.HUGGING_FACE:
                if not model_file.huggingface_filename:
                    # The resolved_paths in vLLM model points to entire dir of cache, delete it directly
                    paths_to_delete.update(model_file.resolved_paths)
                    return paths_to_delete

                for path in model_file.resolved_paths:
                    path_obj = Path(str(path))
                    filename_pattern = path_obj.name
                    local_dir = path_obj.parent
                    download_paths = get_local_download_paths(
                        local_dir, filename_pattern
                    )
                    cache_dir = download_paths.lock_path.parent
                    filename = ""

                    # Get actual filename by pattern
                    cache_pattern = str(cache_dir / filename_pattern) + "*"
                    if not _glob_base_within_dir(cache_pattern, allowed_dirs):
                        continue
                    for cache_file in await asyncio.to_thread(glob.glob, cache_pattern):
                        # cut off the path and useless extension
                        filename = cache_file.rsplit("/", 1)[-1]
                        filename = filename.rsplit(".", 1)[0]
                        break

                    metadata = await self.get_hf_file_metadata(model_file, filename)

                    # Collect lock files and incomplete files
                    paths_to_delete.add(str(cache_dir / (filename + ".lock")))
                    paths_to_delete.add(str(cache_dir / (filename + ".metadata")))
                    incomplete_pattern = str(
                        cache_dir / f"*.{metadata.etag}.incomplete"
                    )
                    if _glob_base_within_dir(incomplete_pattern, allowed_dirs):
                        for item_path_str in await asyncio.to_thread(
                            glob.glob, incomplete_pattern
                        ):
                            paths_to_delete.add(item_path_str)

            elif model_file.source == SourceEnum.MODEL_SCOPE:
                if not model_file.model_scope_file_path:
                    # The resolved_paths in vLLM model points to entire dir of cache, delete it directly
                    paths_to_delete.update(model_file.resolved_paths)
                    return paths_to_delete

                for path in model_file.resolved_paths:
                    path_obj = Path(str(path))
                    filename_pattern = path_obj.name
                    local_dir = path_obj.parent
                    temp_pattern = str(
                        local_dir / f"{TEMPORARY_FOLDER_NAME}/{filename_pattern}"
                    )
                    if not _glob_base_within_dir(temp_pattern, allowed_dirs):
                        continue
                    for delete_file in await asyncio.to_thread(glob.glob, temp_pattern):
                        paths_to_delete.add(delete_file)
                    paths_to_delete.update(
                        await asyncio.to_thread(
                            self._find_modelscope_partial_files, path_obj
                        )
                    )

        except Exception as e:
            logger.error(
                f"Error deleting incomplete Download files for "
                f"file '{model_file.readable_source}': {e}"
            )

        return paths_to_delete

    @staticmethod
    def _find_modelscope_partial_files(path: Path) -> set:
        """
        ModelScope 1.38+ keeps partial data beside the target. The names are
        compared literally, because the matches are deleted.
        """
        partial_name = re.compile(
            re.escape(path.name) + r"(\.incomplete|\.parallel_tmp|_[0-9]+_[0-9]+)"
        )
        return {
            str(item)
            for item in path.parent.glob("*")
            if partial_name.fullmatch(item.name) and item.is_file()
        }

    async def _delete_incomplete_model_files(self, model_file: ModelFile):
        if model_file.source == SourceEnum.LOCAL_PATH or bool(
            (model_file.local_dir or "").strip()
        ):
            return
        allowed_dirs = _cleanup_allowed_dirs(self._config.cache_dir, model_file.source)
        paths_to_delete = await self._get_incomplete_model_files(model_file)

        for delete_file in paths_to_delete:
            logger.info(f"Attempting to delete incomplete file: {delete_file}")
            await asyncio.to_thread(
                delete_path, delete_file, allowed_base_dir=allowed_dirs
            )

    async def _delete_model_file(self, model_file: ModelFile):
        try:
            if model_file.tokenizer_only:
                await asyncio.to_thread(
                    downloaders.delete_tokenizer_cache,
                    model_file,
                    self._config.cache_dir,
                )
            else:
                await self._delete_model_file_paths(model_file)

            # Clean up download log file when deleting model file
            await asyncio.to_thread(
                _cleanup_download_log, self._config.log_dir, model_file.id
            )

            logger.info(
                f"Deleted model file {model_file.readable_source}(id: {model_file.id}) from disk"
            )
        except Exception as e:
            logger.error(
                f"Failed to delete {model_file.readable_source}(id: {model_file.id}: {e}"
            )
            await self._update_model_file_async(
                model_file.id,
                state=ModelFileStateEnum.ERROR,
                state_message=f"Deletion failed: {str(e)}",
            )

    async def _delete_model_file_paths(self, model_file: ModelFile):
        if model_file.source == SourceEnum.LOCAL_PATH or bool(
            (model_file.local_dir or "").strip()
        ):
            logger.info(
                "Skipping disk cleanup for external-path model file %s(id: %s)",
                model_file.readable_source,
                model_file.id,
            )
            return
        allowed_dirs = _cleanup_allowed_dirs(self._config.cache_dir, model_file.source)
        for resolved_path in model_file.resolved_paths or []:
            if '*' in resolved_path:
                if not _glob_base_within_dir(resolved_path, allowed_dirs):
                    logger.warning(
                        "Skipping cleanup glob outside cache directories %s: %s",
                        allowed_dirs,
                        resolved_path,
                    )
                    continue
                paths = await asyncio.to_thread(glob.glob, resolved_path)
            else:
                paths = [resolved_path]
            for path in paths:
                await asyncio.to_thread(
                    delete_path, path, allowed_base_dir=allowed_dirs
                )
        await self._delete_incomplete_model_files(model_file)

    def _create_download_task(self, model_file: ModelFile):
        if model_file.id in self._active_downloads:
            return

        try:
            if self._mp_manager is None:
                self._start_mp_manager()
            try:
                cancel_flag = self._mp_manager.Event()
            except (EOFError, OSError):
                logger.warning("Download SyncManager unavailable, recreating manager.")
                self._start_mp_manager()
                cancel_flag = self._mp_manager.Event()

            if self._download_pool is None:
                self._start_download_pool()

            download_task = ModelFileDownloadTask(model_file, self._config, cancel_flag)
            pool = self._download_pool
            try:
                future = pool.submit(download_task.run)
            except (BrokenProcessPool, RuntimeError):
                logger.warning(
                    "Download process pool unavailable before submit, recreating pool."
                )
                self._recreate_download_pool(pool)
                pool = self._download_pool
                future = pool.submit(download_task.run)
        except Exception as e:
            logger.error(f"Failed to submit model file download task: {e}")
            self._spawn_background_task(
                self._update_model_file_async(
                    model_file.id,
                    state=ModelFileStateEnum.ERROR,
                    state_message=str(e),
                )
            )
            return

        self._active_downloads[model_file.id] = (future, cancel_flag)

        logger.debug(f"Created download task for {model_file.readable_source}")

        async def _check_completion():
            try:
                await asyncio.wrap_future(future)
            except NotFoundException:
                logger.info(
                    f"Model file {model_file.readable_source} not found. Maybe it was cancelled."
                )
            except Exception as e:
                logger.error(f"Failed to download model file: {e}")
                if isinstance(e, BrokenProcessPool):
                    logger.warning(
                        "Download process pool terminated abruptly, recreating pool."
                    )
                    self._recreate_download_pool(pool)
                await self._update_model_file_async(
                    model_file.id,
                    state=ModelFileStateEnum.ERROR,
                    state_message=str(e),
                )
            finally:
                self._active_downloads.pop(model_file.id, None)

            logger.debug(f"Download completed for {model_file.readable_source}")

        self._spawn_background_task(_check_completion())


class ModelFileDownloadTask:

    def __init__(self, model_file: ModelFile, cfg: Config, cancel_flag):
        self._model_file = model_file
        self._config = cfg
        self._cancel_flag = cancel_flag
        # Store download log file paths for related model instances
        self._instance_download_log_file = None
        self._download_completed = False
        # One-shot guard for the finalize note.
        self._finalizing_logged = False
        # Time control for log updates
        self._last_log_update_time = 0
        self._log_update_interval = 2.0  # 2 seconds interval
        # Multi-file progress tracking with ANSI cursor control
        # Counter for generating unique tqdm IDs
        self._tqdm_counter = 0
        # Dict[tqdm_id, line_number] - tracks which line each file occupies
        self._file_line_mapping = {}
        # Dict[tqdm_id, {'last_update_time': float, 'last_progress': float}]
        self._file_progress_tracking = {}
        self._tqdm_file_basename = {}
        self._huggingface_file_progress = {}
        self._modelscope_manifest = {}
        self._modelscope_selected_files = None
        self._modelscope_invalid_final_stats = {}
        # ModelScope 1.38+ writes suffix-based temporary files beside the target.
        self._modelscope_uses_legacy_temp = Version(modelscope.__version__) < Version(
            '1.38.0'
        )
        # Number of header lines in the log file
        self._log_header_lines = 1
        self._resume_threshold = 0
        if self._model_file.source == SourceEnum.MODEL_SCOPE:
            self._resume_threshold = API_FILE_DOWNLOAD_CHUNK_SIZE
        elif self._model_file.source == SourceEnum.HUGGING_FACE:
            self._resume_threshold = huggingface_hub.constants.DOWNLOAD_CHUNK_SIZE

    def prerun(self):
        setup_logging(self._config.debug)
        client_options = dict(
            base_url=self._config.get_server_url(),
            api_key=read_worker_token(self._config.data_dir),
        )
        self._clientset = ClientSet(**client_options)
        if self._model_file.tokenizer_only:
            self._setup_instance_log_files()
            return
        if self._model_file.source == SourceEnum.HUGGING_FACE:
            # Progress is best-effort. Bound its requests so cancellation can
            # join callbacks and reporters without waiting for the API default.
            self._progress_clientset = ClientSet(**client_options, timeout=2.0)
        self._download_start_time = time.time()
        self._ensure_model_file_size_and_paths()

        self._speed_lock = threading.Lock()
        self._huggingface_progress_event = threading.Event()
        # Create thread locks in the child process so download tasks stay picklable.
        self._progress_lock = threading.Lock()
        self._last_reported_progress = -1.0
        # Lock for _model_downloaded_size/_last_download_update_time/_last_downloaded_size to avoid race condition
        self._model_downloaded_size = 0
        self._last_download_update_time = 0
        self._last_downloaded_size = 0

        self._setup_instance_log_files()

        logger.debug(f"Initializing task for {self._model_file.readable_source}")
        self._model_file_size = self._model_file.size
        self.hijack_tqdm_progress()

    def _setup_instance_log_files(self):
        try:
            log_dir = Path(self._config.log_dir) / "serve"

            # Use model file ID for shared download log across all instances using the same model file
            download_log_file_path = (
                log_dir / f"model_file_{self._model_file.id}.download.log"
            )
            # Delete existing download log file to avoid reading previous download logs
            # when redeploying the same model after deleting model_instance but keeping model_file
            if download_log_file_path.exists():
                try:
                    download_log_file_path.unlink()
                    logger.debug(
                        f"Deleted existing download log file: {download_log_file_path}"
                    )
                except Exception as e:
                    logger.warning(
                        f"Failed to delete existing download log file {download_log_file_path}: {e}"
                    )

            self._instance_download_log_file = str(download_log_file_path)

            logger.debug(f"Setup shared download log file: {download_log_file_path}")

        except Exception as e:
            logger.warning(f"Failed to setup instance download log files: {e}")

    def _write_log_with_windows_lock(self, log_file_path: str, log_message: str):
        """
        Write log message to file using Windows msvcrt file locking
        """
        try:
            import msvcrt
        except ImportError:
            # msvcrt not available, fallback to basic write
            self._write_log_without_lock(log_file_path, log_message)
            return

        with open(log_file_path, 'a', encoding='utf-8') as f:
            try:
                # Acquire exclusive lock on the file
                # Lock a single byte at the beginning of the file for coordination
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
                f.seek(0, 2)  # Move to end of file for appending
                f.write(log_message)
                f.flush()  # Ensure immediate write to disk
            except OSError:
                # If locking fails, fallback to basic write
                f.seek(0, 2)  # Move to end of file for appending
                f.write(log_message)
                f.flush()
            finally:
                try:
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass  # Ignore unlock errors

    def _write_log_with_unix_lock(self, log_file_path: str, log_message: str):
        """
        Write log message to file using Unix/Linux fcntl file locking
        """
        try:
            import fcntl
        except ImportError:
            # fcntl not available, fallback to basic write
            self._write_log_without_lock(log_file_path, log_message)
            return

        with open(log_file_path, 'a', encoding='utf-8') as f:
            try:
                # Acquire exclusive lock on the file
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                f.write(log_message)
                f.flush()  # Ensure immediate write to disk
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)

    def _write_log_without_lock(self, log_file_path: str, log_message: str):
        """
        Write log message to file without file locking (fallback method)
        """
        try:
            with open(log_file_path, 'a', encoding='utf-8') as f:
                f.write(log_message)
                f.flush()  # Ensure immediate write to disk
        except Exception as e:
            logger.warning(
                f"Failed to write to instance download log {log_file_path}: {e}"
            )

    def _write_to_instance_download_logs(
        self, message: str, is_error=False, use_tqdm_format=False
    ):
        """
        Write download log message to all associated model instance download log files
        Skip writing if download is completed to avoid unnecessary logs
        """
        if not self._instance_download_log_file:
            return

        if use_tqdm_format:
            # For tqdm-style progress with ANSI control sequences
            if message.startswith('\033[') or message.startswith('\r\033['):
                # This is an ANSI control message, write it directly without additional formatting
                log_message = message
            else:
                # Regular tqdm message without timestamp
                log_message = f"{message}\n"
        else:
            timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
            log_level = "ERROR" if is_error else "INFO"
            log_message = f"[{timestamp}] [{log_level}] {message}\n"
            # Increment header lines counter for non-tqdm messages
            self._log_header_lines += 1

        # Determine file locking mechanism based on platform
        is_windows = platform.system() == 'Windows'

        # Ensure log directory exists
        Path(self._instance_download_log_file).parent.mkdir(parents=True, exist_ok=True)

        # Use appropriate locking method based on platform
        if is_windows:
            self._write_log_with_windows_lock(
                self._instance_download_log_file, log_message
            )
        else:
            self._write_log_with_unix_lock(
                self._instance_download_log_file, log_message
            )

    def run(self):
        try:
            try:
                self.prerun()
                self._write_to_instance_download_logs(
                    f"Model file download task started: {self._model_file.readable_source}"
                )
                self._download_model_file()
                self._write_to_instance_download_logs(
                    f"Model file download task completed successfully: {self._model_file.readable_source}"
                )
            except asyncio.CancelledError:
                self._write_to_instance_download_logs(
                    f"Download task cancelled: {self._model_file.readable_source}"
                )
            except Timeout:
                lock_path = get_lock_path(self._config.cache_dir, self._model_file)

                info = read_lock_info(lock_path) if lock_path else None
                owner_id = info.get("worker_id") if info else None
                current_worker_id = self._model_file.worker_id

                if owner_id is None or owner_id != current_worker_id:
                    logger.warning(
                        f"Download model {self._model_file.readable_source} timed out: "
                        f"lock held by other worker, please try again later."
                    )
                    return

                logger.warning(
                    f"Download model {self._model_file.readable_source} timed out waiting to acquire the lock. "
                    f"There might be another download task currently downloading the same model to the same disk directory."
                )
            except Exception as e:
                self._write_to_instance_download_logs(
                    f"Download task failed: {self._model_file.readable_source} - {str(e)}",
                    is_error=True,
                )
                self._update_model_file(
                    self._model_file.id,
                    state=ModelFileStateEnum.ERROR,
                    state_message=str(e),
                )
        finally:
            self._close_clientsets()

    def _close_clientsets(self):
        """Release this task's ClientSets so their pooled connections close.

        httpcore only evicts dead pooled connections once a later request
        touches the pool, so an unclosed ClientSet strands its keep-alive
        socket until the worker process exits.
        """
        for clientset in (
            getattr(self, "_progress_clientset", None),
            getattr(self, "_clientset", None),
        ):
            if clientset is None:
                continue
            try:
                clientset.http_client.close()
            except Exception as e:
                logger.warning(
                    f"Failed to close clientset for "
                    f"{self._model_file.readable_source}: {e}"
                )

    def _read_lora_adapter_config(self, model_paths) -> Optional[dict]:
        """Return parsed adapter_config.json as a dict, or None when the file is absent.

        Presence of adapter_config.json is the authoritative marker of a PEFT LoRA
        (the only LoRA form vLLM/SGLang/Ascend MindIE serve). Raises ValueError when the
        file is present but cannot be parsed into a JSON object.
        """
        if not model_paths:
            return None
        cfg_path = Path(model_paths[0]) / "adapter_config.json"
        if not cfg_path.is_file():
            return None
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception as e:
            raise ValueError(f"Invalid adapter_config.json: {e}") from e
        if not isinstance(data, dict):
            raise ValueError("adapter_config.json is not a JSON object")
        return data

    def _fail_lora_resolution(self, message: str) -> None:
        """Mark the model file ERROR for a LoRA problem and signal the caller to abort."""
        self._update_model_file(
            self._model_file.id,
            state=ModelFileStateEnum.ERROR,
            state_message=message,
        )
        self._write_to_instance_download_logs(
            f"LoRA adapter validation failed: {message}",
            is_error=True,
        )
        return None

    def _resolve_lora_state(self, model_paths) -> Optional[dict]:
        """Resolve is_lora for the downloaded artifact and return READY-update extras.

        Returns the extra kwargs to merge into the READY update (``{}`` when not a LoRA),
        or ``None`` when an ERROR state was already reported, in which case the caller
        must abort.

        is_lora is an objective property of the artifact (presence of adapter_config.json),
        so backend detection is authoritative. The user-provided is_lora is kept only as an
        override hint for detection false-negatives: final = detected or user_hint.
        """
        user_hint_lora = self._model_file.is_lora
        try:
            cfg = self._read_lora_adapter_config(model_paths)
        except ValueError as e:
            return self._fail_lora_resolution(str(e))
        detected_lora = cfg is not None
        self._model_file.is_lora = detected_lora or user_hint_lora

        if not self._model_file.is_lora:
            return {}

        if detected_lora:
            if not self._model_file.base_model:
                self._model_file.base_model = cfg.get(
                    "base_model_name_or_path"
                ) or cfg.get("base_model_name")
        else:
            # User override with no adapter_config.json at the probe path: trust the
            # user hint when artifact detection cannot identify the adapter.
            logger.info(
                f"is_lora forced by user input for {self._model_file.readable_source}; "
                "adapter_config.json not detected at resolved path."
            )

        return {"is_lora": True, "base_model": self._model_file.base_model}

    def _check_cancelled(self):
        if self._cancel_flag.is_set():
            raise asyncio.CancelledError('Download cancelled')

    def _download_model_file(self):
        self._check_cancelled()
        self._write_to_instance_download_logs(
            f"Downloading model file: {self._model_file.readable_source}"
        )

        if self._model_file.tokenizer_only:
            self._download_tokenizer_file()
            return

        is_modelscope = self._model_file.source == SourceEnum.MODEL_SCOPE
        is_huggingface = self._model_file.source == SourceEnum.HUGGING_FACE
        stop_progress = threading.Event()
        monitors = []
        pollers = []
        if is_modelscope:
            pollers.append(self._poll_modelscope_progress)
        elif is_huggingface:
            pollers.extend(
                [self._poll_huggingface_progress, self._watch_huggingface_cancellation]
            )
        for poll_progress in pollers:
            monitor = threading.Thread(
                target=poll_progress,
                args=(stop_progress,),
                daemon=True,
            )
            monitor.start()
            monitors.append(monitor)
        try:
            model_paths = downloaders.download_model(
                self._model_file,
                local_dir=self._model_file.local_dir,
                cache_dir=self._config.cache_dir,
                huggingface_token=self._config.huggingface_token,
                model_scope_files=self._modelscope_selected_files,
                huggingface_progress=self._report_huggingface_progress,
                huggingface_cancel_check=self._check_cancelled,
            )
        except (Exception, KeyboardInterrupt):
            self._check_cancelled()
            raise
        finally:
            stop_progress.set()
            if is_huggingface:
                self._huggingface_progress_event.set()
            for monitor in monitors:
                monitor.join()
            if is_huggingface:
                self._progress_clientset.http_client.close()

        self._check_cancelled()
        if is_modelscope:
            try:
                self._report_modelscope_progress()
            except Exception as e:
                logger.warning(
                    f"Failed to report ModelScope download progress: {e}",
                    exc_info=True,
                )
            self._verify_modelscope_download()
        self._download_completed = True

        extra = self._resolve_lora_state(model_paths)
        if extra is None:
            # Validation failed; ERROR state already reported by _resolve_lora_state.
            return

        self._update_model_file(
            self._model_file.id,
            state=ModelFileStateEnum.READY,
            download_progress=100,
            resolved_paths=model_paths,
            **extra,
        )
        self._write_to_instance_download_logs(
            f"Successfully downloaded {self._model_file.readable_source}"
        )

    def _download_tokenizer_file(self):
        path, size = downloaders.download_tokenizer(
            self._model_file,
            self._config.cache_dir,
            self._config.huggingface_token,
            self._check_cancelled,
        )
        self._check_cancelled()
        self._download_completed = True
        self._update_model_file(
            self._model_file.id,
            state=ModelFileStateEnum.READY,
            download_progress=100,
            resolved_paths=[str(path)],
            size=size,
        )
        self._write_to_instance_download_logs(
            f"Successfully downloaded {self._model_file.readable_source}"
        )

    def hijack_tqdm_progress(task_self):
        """
        Monkey patch the tqdm progress bar to update the model instance download progress.
        tqdm is used by hf_hub_download under the hood.
        """
        from tqdm import tqdm

        _original_init = (
            tqdm._original_init if hasattr(tqdm, "_original_init") else tqdm.__init__
        )
        _original_update = (
            tqdm._original_update if hasattr(tqdm, "_original_update") else tqdm.update
        )

        def _new_init(self: tqdm, *args, **kwargs):
            task_self._handle_tqdm_init(self, _original_init, *args, **kwargs)

        def _new_update(self: tqdm, n=1):
            return task_self._handle_tqdm_update(self, _original_update, n)

        tqdm.__init__ = _new_init
        tqdm.update = _new_update
        tqdm._original_init = _original_init
        tqdm._original_update = _original_update

    def _handle_tqdm_init(self, tqdm_instance, original_init, *args, **kwargs):
        kwargs["disable"] = False  # enable the progress bar anyway
        original_init(tqdm_instance, *args, **kwargs)

        # Only track byte-unit tqdm bars; skip counters like "Fetching N files".
        if getattr(tqdm_instance, 'unit', None) != 'B':
            return

        # Xet network bytes and reconstructed file bytes describe the same file.
        # Only count the file progress bars supplied by HfDownloader.
        if self._model_file.source == SourceEnum.HUGGING_FACE and not getattr(
            tqdm_instance, '_gpustack_track_download', False
        ):
            return

        # Assign unique ID, line number, and progress tracking under a lock so
        # concurrent thread_map workers don't collide on _tqdm_counter.
        with self._speed_lock:
            tqdm_id = self._tqdm_counter
            self._tqdm_counter += 1
            line_number = tqdm_id
            self._file_line_mapping[tqdm_id] = line_number
            self._file_progress_tracking[tqdm_id] = {
                'last_update_time': 0,
                'last_progress': 0.0,
            }
        tqdm_instance._gpustack_id = tqdm_id

        # Write initial progress line for this file using ANSI cursor positioning
        file_desc = getattr(tqdm_instance, 'desc', None) or f"File {tqdm_id}"
        self._assign_file_basename(tqdm_id, file_desc)
        self._write_progress_with_cursor_positioning(
            line_number, f"{file_desc}: Initializing...", tqdm_id
        )

    def _handle_tqdm_update(self, tqdm_instance, original_update, n=1):
        # Get the tqdm ID and line number for this instance
        tqdm_id = getattr(tqdm_instance, '_gpustack_id', None)
        is_tracked = (
            tqdm_id in self._file_line_mapping
            and getattr(tqdm_instance, 'unit', None) == 'B'
        )
        if is_tracked and self._resume_threshold and n > self._resume_threshold:
            # https://github.com/modelscope/modelscope/blob/609442d271bd7ed106a0933b1937289be7c1ad01/modelscope/hub/file_download.py#L417-L422
            # During download reconnection events, the progress bar may recalculate based on the current downloaded size.
            # We need to intercept this behavior and read the actual cached file size to correct the progress display.
            n = self._adjust_downloaded_by_cache_size(tqdm_instance, n)
        result = original_update(tqdm_instance, n)

        if self._cancel_flag.is_set():
            if getattr(tqdm_instance, '_gpustack_xet_download', False):
                # Xet prints callback exceptions and continues its native work.
                # The monitor cancels the native session outside the callback.
                return result
            raise asyncio.CancelledError("Download cancelled")

        if not is_tracked:
            return result

        line_number = self._file_line_mapping[tqdm_id]

        try:
            # Update individual file progress using ANSI cursor positioning
            current_time = time.time()

            # Get file-specific progress tracking info
            file_tracking = self._file_progress_tracking.get(
                tqdm_id, {'last_update_time': 0, 'last_progress': 0.0}
            )

            # Calculate individual file progress percentage
            if tqdm_instance.total and tqdm_instance.total > 0:
                file_progress = (tqdm_instance.n / tqdm_instance.total) * 100
            else:
                file_progress = 0.0

            # Check if we should log based on time (2 seconds) or progress change (1%)
            time_elapsed = current_time - file_tracking['last_update_time']

            should_log = (
                time_elapsed >= self._log_update_interval  # 2 seconds elapsed
                or file_progress >= 100.0  # Always log when complete
                or (
                    tqdm_instance.total is not None
                    and tqdm_instance.n >= tqdm_instance.total
                )  # Always log when download completes
            )

            if should_log:
                # Format progress message using tqdm's string representation
                progress_str = str(tqdm_instance)
                self._write_progress_with_cursor_positioning(
                    line_number, progress_str, tqdm_id
                )

                # Update file-specific tracking info
                self._file_progress_tracking[tqdm_id] = {
                    'last_update_time': current_time,
                    'last_progress': file_progress,
                }

                # Keep global update time for backward compatibility
                self._last_log_update_time = current_time
                if file_progress >= 100.0:
                    self._recover_cursor_to_end()

        except Exception as e:
            error_msg = f"Failed to update model file: {e}"
            self._write_to_instance_download_logs(
                f"Download error: {error_msg}", is_error=True
            )
            raise Exception(error_msg)

    def _adjust_downloaded_by_cache_size(self, tqdm_instance, n: int) -> int:
        try:
            actual_size = self._get_cache_file_actual_size(tqdm_instance)
            if actual_size is None:
                return n
            base = tqdm_instance.n or 0
            delta = actual_size - base
            logger.debug(f"_adjust_downloaded_by_cache_size success, delta = {n}")
            return delta if delta > 0 else 0
        except Exception:
            return n

    def _get_cache_file_actual_size(self, tqdm_instance) -> int | None:
        try:
            source = self._model_file.source
            paths = self._model_file.resolved_paths or []
            if not paths:
                return None
            target_basename = None
            tid = getattr(tqdm_instance, '_gpustack_id', None)
            if tid is not None:
                target_basename = self._tqdm_file_basename.get(tid)

            if source == SourceEnum.MODEL_SCOPE:
                if not self._modelscope_uses_legacy_temp:
                    return None
                for path in paths:
                    p = Path(str(path))
                    if p.is_dir():
                        size = self._get_incomplete_size_from_dir(
                            p, target_basename, tqdm_instance
                        )
                        if size is not None:
                            return size
                        continue

                    filename_pattern = p.name
                    local_dir = p.parent
                    if target_basename and target_basename != filename_pattern:
                        continue
                    incomplete_path = (
                        local_dir / TEMPORARY_FOLDER_NAME / filename_pattern
                    )
                    if incomplete_path.exists():
                        return get_local_file_size_in_byte(str(incomplete_path))

            return None
        except Exception:
            return None

    def _get_incomplete_size_from_dir(
        self, local_dir: Path, target_basename, tqdm_instance
    ) -> int | None:
        try:
            tb = target_basename
            if tb is None:
                desc = getattr(tqdm_instance, 'desc', None)
                temp_dir = local_dir / TEMPORARY_FOLDER_NAME
                if desc and temp_dir.exists():
                    for f in temp_dir.iterdir():
                        name = f.name
                        if name and name in desc:
                            tb = name
                            break
            if tb:
                incomplete_path = local_dir / TEMPORARY_FOLDER_NAME / tb
                if incomplete_path.exists():
                    return get_local_file_size_in_byte(str(incomplete_path))
            return None
        except Exception:
            return None

    def _assign_file_basename(self, tqdm_id: int, desc: str | None):
        try:
            if not desc:
                return
            paths = self._model_file.resolved_paths or []
            for path in paths:
                b = Path(str(path)).name
                if b and b in desc:
                    self._tqdm_file_basename[tqdm_id] = b
                    return
        except Exception:
            return

    def _write_progress_with_cursor_positioning(
        self, line_number: int, message: str, tqdm_id: int
    ):
        """Write progress message to a specific line using ANSI cursor positioning"""
        if not self._instance_download_log_file:
            return

        try:
            # Calculate the actual line position in the file
            actual_line = line_number + self._log_header_lines

            # Create ANSI escape sequence to position cursor at specific line, column 1
            cursor_position = f"\033[{actual_line};1H"

            # Clear the entire line to remove any residual characters
            clear_line = "\033[2K"

            # Add timestamp and tqdm_id prefix to the message
            timestamp = time.strftime('%H:%M:%S')
            formatted_message = (
                f"[{timestamp}] [{tqdm_id}]" if tqdm_id > 0 else f"[{timestamp}]"
            )
            formatted_message = f"{formatted_message} {message}"
            # Combine cursor positioning, line clearing, and new content
            ansi_message = f"{cursor_position}{clear_line}{formatted_message}\n"

            # Write to log file using the existing infrastructure
            self._write_to_instance_download_logs(ansi_message, use_tqdm_format=True)

        except Exception as e:
            logger.warning(
                f"Failed to write progress with cursor positioning to line {line_number}: {e}"
            )

    def _recover_cursor_to_end(self):
        """Recover cursor to end of log file"""
        max_line_number = (
            max(self._file_line_mapping.values()) if self._file_line_mapping else 0
        )
        line_num = max_line_number + self._log_header_lines + 1
        self._write_to_instance_download_logs(
            f"\033[{line_num};1H", use_tqdm_format=True  # Move cursor to end of file
        )

    def _write_finalize_note(self, message: str):
        """Write a one-line note on the line below the per-file progress block.

        Uses absolute cursor positioning like the per-file writers, so it does
        not touch _log_header_lines or clobber the ANSI-rendered file lines.
        """
        if not self._instance_download_log_file:
            return
        max_line_number = (
            max(self._file_line_mapping.values()) if self._file_line_mapping else 0
        )
        line_num = max_line_number + self._log_header_lines + 1
        timestamp = time.strftime('%H:%M:%S')
        ansi_message = f"\033[{line_num};1H\033[2K[{timestamp}] {message}\n"
        self._write_to_instance_download_logs(ansi_message, use_tqdm_format=True)

    def _report_huggingface_progress(self, filename: str, downloaded: int):
        """Record valid file bytes without blocking SDK callbacks on the API."""
        if self._cancel_flag.is_set():
            return
        with self._speed_lock:
            self._huggingface_file_progress[filename] = max(0, downloaded)
            self._model_downloaded_size = sum(self._huggingface_file_progress.values())
        self._huggingface_progress_event.set()

    def _flush_huggingface_progress(self, force: bool = False):
        """Send the latest snapshot from the single progress reporting thread."""
        if self._cancel_flag.is_set():
            return
        try:
            # Only copy counters under the lock shared with SDK callbacks and
            # progress-bar initialization. HTTP requests must not hold it.
            with self._speed_lock:
                if not self._huggingface_file_progress or not self._model_file_size:
                    return
                downloaded = self._model_downloaded_size
            current_time = time.time()
            progress = min(round(downloaded / self._model_file_size * 100, 2), 99.0)
            decreased = progress < self._last_reported_progress
            reached_full = downloaded >= self._model_file_size
            if (
                not force
                and not decreased
                and not reached_full
                and current_time - self._last_download_update_time
                < self._log_update_interval
            ):
                return
            self._update_model_file_progress(
                self._model_file.id, progress, allow_decrease=True
            )
            self._last_download_update_time = current_time
            if reached_full and not self._finalizing_logged:
                self._finalizing_logged = True
                self._write_finalize_note(
                    "All files downloaded. Finalizing (assembling/verifying)... "
                    "progress holds at 99% until finalization completes."
                )
        except asyncio.CancelledError:
            return
        except Exception as e:
            if not self._cancel_flag.is_set():
                logger.warning(
                    f"Failed to report Hugging Face download progress: {e}",
                    exc_info=True,
                )

    def _poll_huggingface_progress(self, stop: threading.Event):
        # Wake on callbacks and periodically retry pending/throttled reports.
        # Drain the final snapshot before READY or ERROR can be reported.
        while not self._cancel_flag.is_set():
            self._huggingface_progress_event.wait(1)
            self._huggingface_progress_event.clear()
            stopping = stop.is_set()
            self._flush_huggingface_progress(force=stopping)
            if stopping:
                return

    def _watch_huggingface_cancellation(self, stop: threading.Event):
        # Never wait on progress locks or HTTP requests before aborting native IO.
        while not stop.wait(1):
            if self._cancel_flag.is_set():
                from huggingface_hub.utils._xet import abort_xet_session

                # A pool worker runs one model task at a time, so every native
                # download in this process belongs to the cancelled model.
                abort_xet_session()
                return

    def _poll_modelscope_progress(self, stop: threading.Event):
        report_failed = False
        while not stop.is_set() and not self._cancel_flag.is_set():
            try:
                self._report_modelscope_progress()
            except asyncio.CancelledError:
                return
            except Exception as e:
                if not report_failed:
                    logger.warning(
                        f"Failed to report ModelScope download progress: {e}",
                        exc_info=True,
                    )
                report_failed = True
            else:
                report_failed = False
            stop.wait(self._log_update_interval)

    @staticmethod
    def _existing_file_size(path: Path) -> int:
        try:
            return path.stat().st_size if path.is_file() else 0
        except FileNotFoundError:
            return 0

    def _modelscope_parallel_size(
        self, path: Path, assembled_path: Optional[Path] = None
    ) -> int:
        assembled = self._existing_file_size(
            assembled_path or path.with_suffix(path.suffix + '.parallel_tmp')
        )
        downloaded = assembled
        prefix = f'{path.name}_'
        for part in path.parent.glob(f'{path.name}_*_*'):
            suffix = part.name.removeprefix(prefix)
            bounds = suffix.split('_')
            if len(bounds) != 2 or not all(bound.isdigit() for bound in bounds):
                continue
            start, end = map(int, bounds)
            if end < start:
                continue
            part_size = min(self._existing_file_size(part), end - start + 1)
            # Merged bytes can still exist in a part file until it is removed.
            downloaded += max(0, start + part_size - max(start, assembled))
        return downloaded

    def _modelscope_downloaded_size(self, path: Path, expected_size: int) -> int:
        final_size = self._existing_file_size(path)
        invalid_stat = self._modelscope_invalid_final_stats.get(path)
        if invalid_stat and self._modelscope_file_stat(path) == invalid_stat:
            final_size = 0
        incomplete_size = self._existing_file_size(
            path.with_suffix(path.suffix + '.incomplete')
        )
        if self._modelscope_uses_legacy_temp:
            base_dir = Path(
                self._model_file.local_dir
                or Path(self._config.cache_dir)
                / 'model_scope'
                / self._model_file.model_scope_model_id
            )
            legacy_path = base_dir / TEMPORARY_FOLDER_NAME / path.relative_to(base_dir)
            temporary_size = self._modelscope_parallel_size(legacy_path, legacy_path)
        else:
            temporary_size = max(incomplete_size, self._modelscope_parallel_size(path))
        return min(expected_size, max(final_size, temporary_size))

    def _report_modelscope_progress(self):
        if not self._modelscope_manifest or not self._model_file_size:
            return
        downloaded = sum(
            self._modelscope_downloaded_size(path, size)
            for path, size in self._modelscope_manifest.items()
        )
        progress = min(round(downloaded / self._model_file_size * 100, 2), 99.0)
        self._update_model_file_progress(
            self._model_file.id, progress, allow_decrease=True
        )

    def _verify_modelscope_download(self):
        invalid = []
        for path, expected_size in self._modelscope_manifest.items():
            if not path.is_file():
                invalid.append(f'{path}: missing')
                continue
            actual_size = path.stat().st_size
            if expected_size is not None and actual_size != expected_size:
                invalid.append(
                    f'{path}: expected {expected_size} bytes, got {actual_size}'
                )
        if invalid:
            details = '; '.join(invalid[:3])
            raise ValueError(
                f'ModelScope download incomplete ({len(invalid)} file(s)): {details}'
            )

    @staticmethod
    def _modelscope_file_stat(path: Path) -> Optional[Tuple[int, int, int, int]]:
        try:
            stat = path.stat() if path.is_file() else None
        except FileNotFoundError:
            return None
        if stat is None:
            return None
        return (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size)

    def _prepare_modelscope_cached_files(self, selected, base_dir: Path):
        self._modelscope_invalid_final_stats = {}
        for file in selected:
            path = base_dir / file.rfilename
            file_stat = self._modelscope_file_stat(path)
            if file_stat is None:
                continue
            if file.size == file_stat[3] and file.sha256:
                digest = hashlib.sha256()
                with path.open('rb') as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                        digest.update(chunk)
                if (
                    digest.hexdigest() == file.sha256
                    and self._modelscope_file_stat(path) == file_stat
                ):
                    continue
            # A pre-existing target is only progress when its metadata verifies it.
            self._modelscope_invalid_final_stats[path] = file_stat

    def _ensure_model_file_size_and_paths(self):
        if (
            self._model_file.source != SourceEnum.MODEL_SCOPE
            and self._model_file.size is not None
        ):
            return

        repo_file_list = downloaders.get_model_file_info(
            self._model_file,
            huggingface_token=self._config.huggingface_token,
            cache_dir=self._config.cache_dir,
        )

        if self._model_file.source == SourceEnum.MODEL_SCOPE:
            selected = downloaders.select_model_scope_file_info(
                repo_file_list, self._model_file
            )
            if not selected:
                raise ValueError('No ModelScope files match the requested model')
            base_dir = Path(
                self._model_file.local_dir
                or Path(self._config.cache_dir)
                / 'model_scope'
                / self._model_file.model_scope_model_id
            )
            self._modelscope_manifest = {
                base_dir / file.rfilename: file.size for file in selected
            }
            self._prepare_modelscope_cached_files(selected, base_dir)
            self._modelscope_selected_files = [file.rfilename for file in selected]
            size = (
                sum(file.size for file in selected)
                if all(file.size is not None for file in selected)
                else None
            )
            file_paths = (
                [str(path) for path in self._modelscope_manifest]
                if self._model_file.model_scope_file_path
                else [str(base_dir)]
            )
        else:
            size, file_paths = hub.match_file_and_calculate_size(
                files=repo_file_list,
                model=self._model_file,
                cache_dir=self._config.cache_dir,
            )

        changes = {}
        if (
            size != self._model_file.size
            or file_paths != self._model_file.resolved_paths
        ):
            changes.update(size=size, resolved_paths=file_paths)
        if (
            self._model_file.source == SourceEnum.MODEL_SCOPE
            and size is None
            and self._model_file.download_progress is not None
        ):
            changes['download_progress'] = None
        if changes:
            self._update_model_file(self._model_file.id, **changes)
        self._model_file.size = size
        self._model_file.resolved_paths = file_paths
        if size is None and self._model_file.source == SourceEnum.MODEL_SCOPE:
            self._model_file.download_progress = None

    def _update_model_file_progress(
        self, model_file_id: int, progress: float, allow_decrease: bool = False
    ):
        # Serialize requests as well as the check so older reports cannot finish
        # after newer ones and overwrite their progress.
        with self._progress_lock:
            if progress == self._last_reported_progress or (
                not allow_decrease and progress < self._last_reported_progress
            ):
                return
            clientset = (
                self._progress_clientset
                if self._model_file.source == SourceEnum.HUGGING_FACE
                else self._clientset
            )
            self._update_model_file(
                model_file_id, clientset=clientset, download_progress=progress
            )
            self._last_reported_progress = progress

    def _update_model_file(
        self, id: int, clientset: Optional[ClientSet] = None, **kwargs
    ):
        self._check_cancelled()
        clientset = clientset or self._clientset
        try:
            model_file_public = clientset.model_files.get(id=id)

            model_file_update = ModelFileUpdate(**model_file_public.model_dump())
            for key, value in kwargs.items():
                setattr(model_file_update, key, value)

            self._check_cancelled()
            clientset.model_files.update(id=id, model_update=model_file_update)
        except NotFoundException:
            self._cancel_flag.set()
            raise asyncio.CancelledError(f'Model file {id} was deleted') from None

import hashlib
import io
import json
import logging
import gzip
import os
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, Iterable, List, Optional, Any, Tuple
from pathlib import Path
import fnmatch
from threading import Lock, local
from weakref import WeakValueDictionary
from functools import cache
from cachetools import TTLCache
from huggingface_hub import HfFileSystem
from huggingface_hub.utils import validate_repo_id

from modelscope.hub.api import HubApi
from modelscope.hub.file_download import get_file_download_url
from modelscope.hub.snapshot_download import (
    snapshot_download as modelscope_snapshot_download,
)
from transformers import PretrainedConfig
from huggingface_hub import HfApi
from huggingface_hub.utils import GatedRepoError, HfHubHTTPError
import requests
from requests.exceptions import HTTPError

from gpustack.config.config import get_global_config
from gpustack.schemas import ModelFile
from gpustack.schemas.models import (
    is_image_or_video_model,
    Model,
    SourceEnum,
    get_mmproj_filename,
)
from gpustack.schemas.models import MMPROJ_GGUF_PATTERN
from gpustack.utils.cache import is_cached, load_cache, save_cache
from gpustack.utils import model_config
from gpustack.utils.diffusion import normalize_diffusers_model_index

logger = logging.getLogger(__name__)

LIST_REPO_CACHE_DIR = "repo-skeleton"
# Only a successful hub listing can confirm a miss. Limit retries for that
# pattern while allowing other uploads in the same repo to be discovered.
_repo_listing_misses = TTLCache(maxsize=1024, ttl=120)
_repo_listing_state_lock = Lock()
# Keep locks alive only while callers are refreshing or waiting for a listing.
_repo_listing_locks: WeakValueDictionary[str, Lock] = WeakValueDictionary()
SAFETENSORS_TENSORS_CACHE_DIR = "safetensors-tensors"
SAFETENSORS_INDEX = "model.safetensors.index.json"
# The first range covers most headers, as huggingface_hub does.
SAFETENSORS_HEADER_PREFETCH = 100 * 1024
MAX_SAFETENSORS_PATTERN_LENGTH = 1024
_safetensors_tensors_locks: Dict[str, Lock] = {}
_safetensors_tensors_locks_lock = Lock()


# Configuration inspection only downloads JSON metadata, including versioned configs.
MODELSCOPE_CONFIG_ALLOW_FILE_PATTERN = [
    "config.json",
    "config.*.json",
]


@cache
def get_model_lock(model_id: str) -> Lock:
    """Get or create a lock for the given model_id. The model_id is used as the key to store Lock in cache."""
    return Lock()


class FileEntry:
    def __init__(
        self,
        rfilename: str,
        size: Optional[int] = None,
        file_type: Optional[str] = None,
        sha256: Optional[str] = None,
    ):
        self.rfilename = rfilename
        self.size = size
        self.file_type = file_type
        self.sha256 = sha256


def get_model_path_and_name(model: ModelFile) -> (str, str):
    if model.source == SourceEnum.HUGGING_FACE:
        return model.huggingface_repo_id, model.huggingface_filename
    elif model.source == SourceEnum.MODEL_SCOPE:
        return model.model_scope_model_id, model.model_scope_file_path
    elif model.source == SourceEnum.LOCAL_PATH:
        return model.local_path, ""
    else:
        return "", ""


def match_file_and_calculate_size(
    files: List[FileEntry],
    model: ModelFile,
    cache_dir: str,
) -> (int, List[str]):
    """
    Match the files and calculate the total size.
    Also return the selected files.
    """

    selected_files = []
    match_files = []
    extra_files = []

    file_path, filename = get_model_path_and_name(model)
    extra_filename = get_mmproj_filename(model)

    if file_path and not filename:
        base_dir = model.local_dir or f"{cache_dir}/{model.source.value}/{file_path}"
        return (
            sum(f.size for f in files if getattr(f, 'size', None) is not None),
            [base_dir],
        )

    for sibling in files:
        if sibling.size is None:
            continue

        rfilename = sibling.rfilename

        if filename and fnmatch.fnmatch(rfilename, filename):
            selected_files.append(rfilename)
            match_files.append(sibling)
        elif extra_filename and fnmatch.fnmatch(rfilename, extra_filename):
            extra_files.append(rfilename)
            match_files.append(sibling)

    # Only add the mmproj file next to matched main files; on its own it
    # would be reported as the model file.
    best_extra = select_most_suitable_extra_file(extra_files)
    if best_extra and selected_files:
        selected_files.append(best_extra)

    sum_size = sum(
        f.size
        for f in match_files
        if getattr(f, 'rfilename', '') in selected_files
        and getattr(f, 'size', None) is not None
    )

    if selected_files and model.source in [
        SourceEnum.HUGGING_FACE,
        SourceEnum.MODEL_SCOPE,
    ]:
        base_dir = model.local_dir or f"{cache_dir}/{model.source.value}/{file_path}"
        selected_files = [os.path.join(base_dir, f) for f in selected_files]

    return sum_size, selected_files


def select_most_suitable_extra_file(file_list: List[str]) -> str:
    """
    Select the most suitable extra file from the list of files.
    For example, when matches f16 and f32 mmproj files, prefer f32 over f16
    """
    if not file_list or len(file_list) == 0:
        return ""
    _file_list = sorted(file_list, reverse=True)
    return _file_list[0]


def match_hugging_face_files(
    repo_id: str,
    filename: str,
    extra_filename: Optional[str] = None,
    token: Optional[str] = None,
) -> List[str]:
    validate_repo_id(repo_id)

    hffs = HfFileSystem(token=token)

    files = [
        file["name"] if isinstance(file, dict) else file
        for file in hffs.ls(repo_id, recursive=True)
        if not isinstance(file, dict) or file.get("type") == "file"
    ]

    file_list: List[str] = []
    for file in files:
        rel_path = Path(file).relative_to(repo_id)
        file_list.append(rel_path.as_posix())

    matching_files = [file for file in file_list if fnmatch.fnmatch(file, filename)]  # type: ignore
    matching_files = sorted(matching_files)

    # An mmproj file on its own is not a model: without a main-file match the
    # caller must see no match, as match_model_scope_file_paths reports.
    if extra_filename is None or not matching_files:
        return matching_files

    extra_matching_files = [
        file for file in file_list if fnmatch.fnmatch(file, extra_filename)
    ]
    extra_file = select_most_suitable_extra_file(extra_matching_files)
    if extra_file:
        matching_files.append(extra_file)

    return matching_files


def _list_repo_cache_key(repo_id: str, source: str, root_dir_only: bool) -> str:
    return f"{source}:{repo_id}:{root_dir_only}"


def is_repo_cached(repo_id: str, source: str) -> bool:
    if not repo_id or not source:
        return False
    # list_repo keeps one entry per listing depth, and either one proves that the
    # repository was reachable.
    return any(
        is_cached(
            LIST_REPO_CACHE_DIR, _list_repo_cache_key(repo_id, source, root_dir_only)
        )
        for root_dir_only in (False, True)
    )


def _listing_matches(files: List[Dict[str, Any]], pattern: Optional[str]) -> bool:
    return not pattern or any(
        fnmatch.fnmatch(f.get("name", ""), pattern) for f in files
    )


def _cached_repo_listing(
    cache_key: str, cache_expiration: Optional[int], required_filename: Optional[str]
) -> Optional[List[Dict[str, Any]]]:
    cached, ok = load_cache(LIST_REPO_CACHE_DIR, cache_key, cache_expiration)
    if not ok:
        return None

    files = json.loads(cached)
    if not isinstance(files, list):
        return None
    if _listing_matches(files, required_filename):
        return files
    with _repo_listing_state_lock:
        if (cache_key, required_filename) in _repo_listing_misses:
            return files
    return None


def list_repo(
    repo_id: str,
    source: str,
    token: Optional[str] = None,
    cache_expiration: Optional[int] = None,
    root_dir_only: bool = False,
    *,
    required_filename: Optional[str] = None,
) -> List[Dict[str, Any]]:
    cache_key = _list_repo_cache_key(repo_id, source, root_dir_only)
    cached = _cached_repo_listing(cache_key, cache_expiration, required_filename)
    if cached is not None:
        return cached

    with _repo_listing_state_lock:
        refresh_lock = _repo_listing_locks.setdefault(cache_key, Lock())
    with refresh_lock:
        # Another caller may have refreshed the listing or confirmed a miss.
        cached = _cached_repo_listing(cache_key, cache_expiration, required_filename)
        if cached is not None:
            return cached

        files = _fetch_repo_listing(
            repo_id, source, token, root_dir_only, required_filename
        )
        if not save_cache(LIST_REPO_CACHE_DIR, cache_key, json.dumps(files)):
            logger.info(f"Saved cache {LIST_REPO_CACHE_DIR} {cache_key} fail")

        if not _listing_matches(files, required_filename):
            with _repo_listing_state_lock:
                _repo_listing_misses[(cache_key, required_filename)] = True
        return files


def _fetch_repo_listing(
    repo_id: str,
    source: str,
    token: Optional[str],
    root_dir_only: bool,
    required_filename: Optional[str],
) -> List[Dict[str, Any]]:
    if source == SourceEnum.HUGGING_FACE:
        validate_repo_id(repo_id)
        hffs = HfFileSystem(token=token)
        file_info = []
        # HfFileSystem can reuse its own directory cache across lookups. A
        # required filename must be checked against a fresh listing on a miss.
        for file in hffs.ls(
            repo_id, recursive=not root_dir_only, refresh=bool(required_filename)
        ):
            if not isinstance(file, dict):
                continue
            relative_path = Path(file["name"]).relative_to(repo_id).as_posix()
            # If root_only is True, skip files in subdirectories
            if root_dir_only and "/" in relative_path:
                continue
            file_info.append(
                {
                    "name": relative_path,
                    "size": file["size"],
                }
            )
    elif source == SourceEnum.MODEL_SCOPE:
        msapi = HubApi()
        files = msapi.get_model_files(repo_id, recursive=not root_dir_only)
        file_info = []
        for file in files:
            file_path = file["Path"]
            # If root_only is True, skip files in subdirectories
            if root_dir_only and "/" in file_path:
                continue
            file_info.append(
                {
                    "name": file_path,
                    "size": file["Size"],
                }
            )
    else:
        raise ValueError(f"Invalid source: {source}")

    return file_info


def filter_filename(file_path: str, file_paths: List[str]):
    matching_paths = [p for p in file_paths if fnmatch.fnmatch(p, file_path)]
    matching_paths = sorted(matching_paths)

    return matching_paths


def match_model_scope_file_paths(
    model_id: str, file_path: str, extra_file_path: Optional[str] = None
) -> List[str]:
    api = HubApi()

    if extra_file_path is None:
        # Fast path: scope listing to the main file's directory.
        if '/' in file_path:
            root, _ = file_path.rsplit('/', 1)
        else:
            root = None
        files = api.get_model_files(model_id, root=root, recursive=True)
        file_paths = [f["Path"] for f in files]
        return sorted(p for p in file_paths if fnmatch.fnmatch(p, file_path))

    # List the whole repo so a root-level mmproj is reachable when the
    # main weights live in a subfolder.
    files = api.get_model_files(model_id, recursive=True)
    file_paths = [f["Path"] for f in files]
    matching_paths = sorted(p for p in file_paths if fnmatch.fnmatch(p, file_path))
    if not matching_paths:
        return []

    extra_matching_paths = [
        p for p in file_paths if fnmatch.fnmatch(p, extra_file_path)
    ]
    extra_file = select_most_suitable_extra_file(extra_matching_paths)
    if extra_file:
        matching_paths.append(extra_file)

    return matching_paths


_MAX_REPO_JSON_BYTES = 32 * 1024 * 1024  # 32 MiB


def _read_stream_bounded(stream: Any, max_bytes: int) -> bytes:
    """Read binary stream up to max_bytes, raising ValueError if larger."""
    chunks: List[bytes] = []
    remaining = max_bytes + 1
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    data = b"".join(chunks)
    if len(data) > max_bytes:
        raise ValueError(f"Content exceeds maximum allowed size of {max_bytes} bytes")
    return data


def _decompress_gzip_bounded(data: bytes, max_bytes: int) -> bytes:
    """Decompress gzip payload while enforcing a maximum uncompressed byte size."""
    with gzip.GzipFile(fileobj=io.BytesIO(data)) as gz:
        return _read_stream_bounded(gz, max_bytes)


def read_repo_file_content(  # noqa: C901
    model: Model,
    file_path: str,
    token: Optional[str] = None,
    *,
    raise_on_error: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    Read a JSON config file from the model's source.

    - Hugging Face: uses HfFileSystem to open `{repo_id}/{file_path}`.
    - ModelScope: downloads a snapshot matching `file_path` and cleaned automatically after reading locally.
    - Local Path: reads from the local directory only (no worker broadcast).

    Returns None if the file cannot be found or read. With raise_on_error,
    unavailable repositories and read failures raise instead of returning None.
    """
    try:
        if model.source == SourceEnum.HUGGING_FACE:
            if raise_on_error:
                api = HfApi(token=token)
                if not api.file_exists(model.huggingface_repo_id, file_path):
                    # A missing or inaccessible repository is not a negative file check.
                    api.repo_info(model.huggingface_repo_id)
                    return None
            hffs = HfFileSystem(token=token)
            repo_path = f"{model.huggingface_repo_id}/{file_path}"
            with hffs.open(repo_path, "rb") as f:
                content = _read_stream_bounded(f, _MAX_REPO_JSON_BYTES)
                if (
                    content
                    and content.startswith(b"\x1f\x8b")
                    and not file_path.endswith(".gz")
                ):
                    try:
                        content = _decompress_gzip_bounded(
                            content, _MAX_REPO_JSON_BYTES
                        )
                    except ValueError:
                        raise
                    except Exception as e:
                        logger.warning(
                            f"Failed to decompress gzip content for {file_path}: {e}"
                        )
                return json.loads(content)

        elif model.source == SourceEnum.MODEL_SCOPE:
            _cfg = get_global_config()
            base_tmp = os.path.join(
                (_cfg.cache_dir if _cfg and _cfg.cache_dir else "/tmp"),
                "modelscope",
                "tempfile",
            )
            os.makedirs(base_tmp, exist_ok=True)
            safe_id = (model.model_scope_model_id or "").replace("/", "__")
            with tempfile.TemporaryDirectory(
                dir=base_tmp, prefix=f"{safe_id}__"
            ) as tmp_dir:
                model_dir = modelscope_snapshot_download(
                    model_id=model.model_scope_model_id,
                    local_dir=tmp_dir,
                    allow_patterns=[file_path],
                )

                candidate = os.path.join(model_dir, file_path)
                fp = candidate if os.path.exists(candidate) else None
                if not fp:
                    # Search recursively by base filename for robustness
                    base_name = os.path.basename(file_path)
                    for root, _dirs, files in os.walk(model_dir):
                        if base_name in files:
                            fp = os.path.join(root, base_name)
                            break
                if not fp:
                    return None
                with open(fp, "r", encoding="utf-8") as f:
                    return json.load(f)

        elif model.source == SourceEnum.LOCAL_PATH:
            local_path = model.local_path or ""
            if not local_path or not os.path.isdir(local_path):
                return None
            fp = os.path.join(local_path, file_path)
            if raise_on_error:
                try:
                    with open(fp, "r", encoding="utf-8") as f:
                        return json.load(f)
                except FileNotFoundError:
                    return None
            if os.path.exists(fp):
                with open(fp, "r", encoding="utf-8") as f:
                    return json.load(f)

            return None
        else:
            return None
    except Exception as e:
        if raise_on_error:
            raise
        source_key = (
            model.huggingface_repo_id
            or model.model_scope_model_id
            or model.local_path
            or "<unknown>"
        )
        logger.error(f"Failed to read '{file_path}' for source '{source_key}': {e}")
        return None


# Files the transformers Trainer saves beside the weights to resume training.
# https://github.com/huggingface/transformers/blob/main/src/transformers/trainer.py
_TRAINING_STATE_FILE_PATTERN = re.compile(
    r"training_args\.bin|optimizer\.(pt|bin)|(scheduler|scaler)\.pt|rng_state(_\d+)?\.pth"
)


def sum_weight_file_sizes(files: Iterable[Tuple[str, int]]) -> int:
    """
    Sum the sizes of the weight files that hold one copy of the model weights.

    A repository can ship the same weights in several forms, and engines load only
    one of them, so summing by extension alone counts the model more than once:
    - vLLM and SGLang load *.safetensors when any exist and fall back to *.bin
      otherwise. Example: https://huggingface.co/mistralai/Mistral-7B-v0.1
    - consolidated.safetensors duplicates the other *.safetensors files when there
      are any, and is the only copy in Mistral-format repositories. Examples:
      https://huggingface.co/mistralai/Voxtral-Small-24B-2507 (duplicate),
      https://huggingface.co/mistralai/Pixtral-12B-2409 (only copy)
    - optimizer.pt and the other files a training checkpoint keeps for resuming are
      not weights. Engines skip them, and optimizer.pt alone is often larger than
      the model.

    Args:
        files: The (file name, size) pairs of one directory.
    Returns:
        int: The size of the model weights
    """
    sizes = {
        name: size
        for name, size in files
        if name.endswith((".safetensors", ".bin", ".pt", ".pth"))
        and not _TRAINING_STATE_FILE_PATTERN.fullmatch(name)
    }
    has_other_safetensors = any(
        name.endswith(".safetensors") and name != "consolidated.safetensors"
        for name in sizes
    )
    if has_other_safetensors:
        sizes.pop("consolidated.safetensors", None)
    has_safetensors = any(name.endswith(".safetensors") for name in sizes)
    return sum(
        size
        for name, size in sizes.items()
        if not (has_safetensors and name.endswith(".bin"))
    )


_SHARD_SUFFIX_PATTERN = re.compile(r"-\d+-of-\d+")


def _diffusers_weight_variant(name: str) -> Optional[str]:
    """
    Get the diffusers variant of a weight file name, e.g. "fp16" for
    diffusion_pytorch_model.fp16.safetensors, model.fp16-00001-of-00002.safetensors
    and model-00001-of-00002.fp16.safetensors, or None for the default weights.
    """
    stem = _SHARD_SUFFIX_PATTERN.sub("", os.path.splitext(name)[0])
    parts = stem.split(".", 1)
    return parts[1] if len(parts) == 2 else None


def sum_diffusion_component_weight_sizes(files: Iterable[Tuple[str, int]]) -> int:
    """
    Sum the sizes of the weight files that a diffusers pipeline loads for one
    component, such as unet or text_encoder.

    A component directory often ships the same weights several times, and diffusers
    loads only one copy:
    - variants such as *.fp16.safetensors or *.non_ema.bin are loaded only when the
      variant is requested, so the default weights count when there are any, and the
      largest variant otherwise.
    - openvino_*.bin and the files in nested directories such as onnx/ or
      openvino/ are exports for other runtimes.
    - optimizer.pt and the other training state files are not weights, see
      sum_weight_file_sizes. They must not pass for the default weights here.
    - safetensors win over bin, see sum_weight_file_sizes.
    Example: https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0

    Args:
        files: The (file path relative to the component directory, size) pairs.
    Returns:
        int: The size of the component weights
    """
    variants: Dict[Optional[str], List[Tuple[str, int]]] = {}
    for name, size in files:
        if (
            "/" in name
            or name.startswith("openvino_")
            or _TRAINING_STATE_FILE_PATTERN.fullmatch(name)
            or not name.endswith((".safetensors", ".bin", ".pt", ".pth"))
        ):
            continue
        variants.setdefault(_diffusers_weight_variant(name), []).append((name, size))

    if None in variants:
        return sum_weight_file_sizes(variants[None])
    return max((sum_weight_file_sizes(group) for group in variants.values()), default=0)


def _compile_tensor_matcher(
    marker: Optional[str] = None, pattern: Optional[str] = None
) -> Tuple[Tuple[str, str], Callable[[str], bool]]:
    """Build a tensor-name predicate and cache discriminator from marker or regex."""
    if pattern is not None:
        if not pattern or len(pattern) > MAX_SAFETENSORS_PATTERN_LENGTH:
            raise ValueError("Invalid safetensors tensor pattern length")
        try:
            compiled = re.compile(pattern)
        except re.error as exc:
            raise ValueError(f"Invalid safetensors tensor pattern: {exc}") from exc
        return ("pattern", pattern), lambda tensor: compiled.search(tensor) is not None
    if marker is not None:
        if not marker:
            raise ValueError("Empty safetensors tensor marker")
        return ("marker", marker), lambda tensor: marker in f".{tensor}"
    raise ValueError("Either marker or pattern must be specified")


def _match_safetensors_tensors(
    header: Dict[str, Any], name: str, matches: Callable[[str], bool]
) -> Dict[str, Dict[str, Any]]:
    tensors = {}
    for tensor, info in header.items():
        if tensor == "__metadata__":
            continue
        if not isinstance(info, dict) or not isinstance(info.get("dtype"), str):
            raise ValueError(f"Invalid tensor {tensor} in {name}")
        offsets = info.get("data_offsets")
        if (
            not isinstance(offsets, (list, tuple))
            or len(offsets) != 2
            or not all(type(offset) is int for offset in offsets)
        ):
            raise ValueError(f"Invalid tensor {tensor} in {name}")
        if matches(tensor):
            tensors[tensor] = {"dtype": info["dtype"], "data_offsets": list(offsets)}
    return tensors


def _parse_safetensors_header(
    read: Callable[[int, int], bytes], name: str, matches: Callable[[str], bool]
) -> Dict[str, Dict[str, Any]]:
    """
    Parse a safetensors header from read(start, end), which may return fewer
    bytes at the end of the file.
    """
    # A little-endian u64 header length precedes the JSON header.
    # https://github.com/huggingface/safetensors#format
    data = read(0, SAFETENSORS_HEADER_PREFETCH)
    if len(data) < 8:
        raise ValueError(f"Short read of {name}")
    length = int.from_bytes(data[:8], "little")
    if not 0 < length <= 100 * 1024**2:
        raise ValueError(f"Invalid safetensors header in {name}")
    if len(data) < 8 + length:
        data += read(len(data), 8 + length)
    if len(data) < 8 + length:
        raise ValueError(f"Short read of {name}")
    header = json.loads(data[8 : 8 + length])
    if not isinstance(header, dict):
        raise ValueError(f"Invalid safetensors header in {name}")
    return _match_safetensors_tensors(header, name, matches)


def _read_model_scope_range(
    session: requests.Session, url: str, name: str, start: int, end: int
) -> bytes:
    with session.get(
        url, headers={"Range": f"bytes={start}-{end - 1}"}, timeout=15, stream=True
    ) as response:
        response.raise_for_status()
        # A full response would download the whole weight file.
        if response.status_code != 206:
            raise ValueError(f"Range requests are not supported for {name}")
        data = b""
        for chunk in response.iter_content(chunk_size=64 * 1024):
            data += chunk
            if len(data) >= end - start:
                break
        return data[: end - start]


def _read_safetensors_shards(
    names: Iterable[str],
    read_index: Callable[[], Any],
    read_header: Callable[[str], Dict[str, Dict[str, Any]]],
    matches: Callable[[str], bool],
    *,
    require_index: bool = False,
) -> Dict[str, Dict[str, Any]]:
    names = sorted(name for name in names if name.endswith(".safetensors"))
    if not names:
        raise FileNotFoundError("No safetensors files found")
    if any(name != "consolidated.safetensors" for name in names):
        names = [name for name in names if name != "consolidated.safetensors"]
    index = read_index()
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    valid_index = False
    if isinstance(weight_map, dict):
        shards = {s for s in weight_map.values() if isinstance(s, str)}
        # Only a valid index that lists root shards narrows the reads.
        if shards & set(names):
            valid_index = True
            matched = {
                shard
                for tensor, shard in weight_map.items()
                if isinstance(tensor, str)
                and isinstance(shard, str)
                and matches(tensor)
            }
            # A partial set of table shards would understate the tables.
            missing = matched - set(names)
            if missing:
                raise FileNotFoundError(
                    f"Indexed safetensors shards not found: {sorted(missing)}"
                )
            names = [name for name in names if name in matched]
    if require_index and not valid_index:
        return {}
    if not names:
        return {}
    tensors = {}
    with ThreadPoolExecutor(max_workers=16) as executor:
        for result in executor.map(read_header, names):
            tensors.update(result)
    return tensors


def _find_safetensors_index(names: Iterable[str]) -> Optional[str]:
    """Select the root safetensors index file when unambiguous.

    Prefers ``model.safetensors.index.json`` and falls back to a single
    ``*.safetensors.index.json`` file (such as Ascend ModelSlim's
    ``quant_model_weights.safetensors.index.json``). Multiple non-standard
    index files return None so all shards are scanned instead of missing one.
    """
    name_set = set(names)
    if SAFETENSORS_INDEX in name_set:
        return SAFETENSORS_INDEX
    candidates = sorted(
        name for name in name_set if name.endswith(".safetensors.index.json")
    )
    return candidates[0] if len(candidates) == 1 else None


def read_local_safetensors_tensors(
    path: str,
    marker: Optional[str] = None,
    *,
    pattern: Optional[str] = None,
    require_index: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """
    Read the dtype and data_offsets of tensors in the safetensors files of a
    local directory, see read_safetensors_tensors.
    """
    _, matches = _compile_tensor_matcher(marker=marker, pattern=pattern)
    # isfile follows symlinks, as in Hugging Face cache snapshots.
    names = [
        name for name in os.listdir(path) if os.path.isfile(os.path.join(path, name))
    ]

    def read_index() -> Any:
        index_name = _find_safetensors_index(names)
        if index_name is None:
            return None
        try:
            with open(os.path.join(path, index_name), "rb") as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    def read_header(name: str) -> Dict[str, Dict[str, Any]]:
        with open(os.path.join(path, name), "rb") as f:

            def read(start: int, end: int) -> bytes:
                f.seek(start)
                return f.read(end - start)

            return _parse_safetensors_header(read, name, matches)

    return _read_safetensors_shards(
        names, read_index, read_header, matches, require_index=require_index
    )


def _safetensors_tensors_lock(key: str) -> Lock:
    with _safetensors_tensors_locks_lock:
        return _safetensors_tensors_locks.setdefault(key, Lock())


def read_safetensors_tensors(
    model: Model,
    marker: Optional[str] = None,
    token: Optional[str] = None,
    *,
    pattern: Optional[str] = None,
    require_index: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """
    Read the dtype and data_offsets of root weight tensors matching either a
    regular expression (`pattern`) or a dot-prefixed substring (`marker`). Only
    safetensors headers are read, concurrently, see sum_weight_file_sizes for
    which files count, and only of the shards that a root safetensors index
    maps matching tensors to when it is valid. When `require_index` is True,
    repositories without a valid root index return an empty mapping without
    scanning unindexed shards. Remote results are cached by the file listing,
    and concurrent reads of the same listing wait for one read. Raises if no
    safetensors files exist or a header is unreadable.
    """
    matcher_key, matches = _compile_tensor_matcher(marker=marker, pattern=pattern)
    if model.source == SourceEnum.LOCAL_PATH:
        return read_local_safetensors_tensors(
            model.local_path or "",
            marker=marker,
            pattern=pattern,
            require_index=require_index,
        )
    repo_id = model.huggingface_repo_id or model.model_scope_model_id
    files = [
        (file.get("name", ""), file.get("size", 0))
        for file in list_repo(repo_id, model.source, token, root_dir_only=True)
    ]
    names = [name for name, _ in files]
    cache_key = hashlib.sha256(
        json.dumps(
            [model.source, repo_id, matcher_key, require_index, sorted(files)]
        ).encode()
    ).hexdigest()
    with _safetensors_tensors_lock(cache_key):
        cached, is_succ = load_cache(SAFETENSORS_TENSORS_CACHE_DIR, cache_key)
        if is_succ:
            return json.loads(cached)

        def read_index() -> Any:
            index_name = _find_safetensors_index(names)
            if index_name is None:
                return None
            if require_index:
                return read_repo_file_content(
                    model, index_name, token, raise_on_error=True
                )
            return read_repo_file_content(model, index_name, token)

        sessions: List[requests.Session] = []
        try:
            if model.source == SourceEnum.HUGGING_FACE:
                api = HfApi(token=token)

                def read_header(name: str) -> Dict[str, Dict[str, Any]]:
                    metadata = api.parse_safetensors_file_metadata(repo_id, name)
                    header = {
                        tensor: {"dtype": info.dtype, "data_offsets": info.data_offsets}
                        for tensor, info in metadata.tensors.items()
                    }
                    return _match_safetensors_tensors(header, name, matches)

            else:
                cookies = HubApi().get_cookies() or {}
                # requests.Session is not thread-safe, so each reader thread has one.
                thread_local = local()

                def get_session() -> requests.Session:
                    if not hasattr(thread_local, "session"):
                        thread_local.session = requests.Session()
                        thread_local.session.cookies.update(cookies)
                        sessions.append(thread_local.session)
                    return thread_local.session

                def read_header(name: str) -> Dict[str, Dict[str, Any]]:
                    url = get_file_download_url(repo_id, name, "master")
                    session = get_session()
                    return _parse_safetensors_header(
                        lambda start, end: _read_model_scope_range(
                            session, url, name, start, end
                        ),
                        name,
                        matches,
                    )

            tensors = _read_safetensors_shards(
                names, read_index, read_header, matches, require_index=require_index
            )
        finally:
            for session in sessions:
                session.close()
        save_cache(SAFETENSORS_TENSORS_CACHE_DIR, cache_key, json.dumps(tensors))
    return tensors


def get_model_weight_size(model: Model, token: Optional[str] = None) -> int:
    """
    Get the size of the model weights in the root directory only, see
    sum_weight_file_sizes for which files count.
    Args:
        model: Model to get the weight size for
        token: Optional Hugging Face API token
    Returns:
        int: The size of the model weights
    """
    if model.source == SourceEnum.HUGGING_FACE:
        repo_id = model.huggingface_repo_id
    elif model.source == SourceEnum.MODEL_SCOPE:
        repo_id = model.model_scope_model_id
    else:
        raise ValueError(f"Unknown source {model.source}")
    repo_file_infos = list_repo(repo_id, model.source, token=token, root_dir_only=True)
    return sum_weight_file_sizes(
        (file.get("name", ""), file.get("size", 0)) for file in repo_file_infos
    )


def get_diffusion_model_weight_size(model: Model, token: Optional[str] = None) -> int:
    """
    Get the size of the diffusion model weights.
    This is the sum of the weights the pipeline loads for each component specified in the model_index,
    see sum_diffusion_component_weight_sizes for which files count.
    Args:
        model: Model to get the weight size for
        token: Optional Hugging Face API token
    Returns:
        int: The size of the model weights
    """
    if model.source == SourceEnum.HUGGING_FACE:
        repo_id = model.huggingface_repo_id
    elif model.source == SourceEnum.MODEL_SCOPE:
        repo_id = model.model_scope_model_id
    else:
        raise ValueError(f"Unknown source {model.source}")
    if not is_image_or_video_model(model):
        raise ValueError("Model is not an image or video generation model")

    # In different repositories, model files may be stored in different dir.
    # However, during runtime, the diffusers loads components from corresponding dir according to the pipeline defined in model_index.json.
    # We can follow the definition in model_index.json to determine which file weights should be included in the calculation.
    pipeline_data = read_repo_file_content(model, "model_index.json", token=token)
    if pipeline_data is None:
        raise ValueError(f"No model_index.json in repo {repo_id}")
    if isinstance(pipeline_data, list) and len(pipeline_data) > 0:
        pipeline_data = pipeline_data[0]

    component_files: Dict[str, List[Tuple[str, int]]] = {}
    repo_file_infos = list_repo(repo_id, model.source, token=token, root_dir_only=False)
    for file_info in repo_file_infos:
        name_split = file_info.get("name", "").split("/", 1)
        if len(name_split) <= 1 or pipeline_data.get(name_split[0], None) is None:
            continue
        component_files.setdefault(name_split[0], []).append(
            (name_split[1], file_info.get("size", 0))
        )

    return sum(
        sum_diffusion_component_weight_sizes(files)
        for files in component_files.values()
    )


def get_pretrained_config(model: Model, **kwargs):
    """
    Read model metadata without importing repository Python.
    Args:
        model: Model to get the pretrained config for.
        kwargs: Legacy options, ignored. Backend trust flags only apply to inference.
    """

    global_config = get_global_config()
    if model.source == SourceEnum.HUGGING_FACE:
        config_dict, _ = PretrainedConfig.get_config_dict(
            model.huggingface_repo_id,
            token=global_config.huggingface_token,
            cache_dir=os.path.join(global_config.cache_dir, "huggingface"),
        )
    elif model.source == SourceEnum.MODEL_SCOPE:
        model_scope_cache_dir = os.path.join(global_config.cache_dir, "model_scope")
        repo_cache_dir = os.path.join(
            model_scope_cache_dir, *model.model_scope_model_id.split('/')
        )
        ms_config_json = os.path.join(repo_cache_dir, "config.json")
        # Require config.json (not merely an existing dir) so empty directories still fetch.
        if not os.path.isfile(ms_config_json):
            logger.info(
                f"Downloading ModelScope files required for config to {repo_cache_dir} "
                f"(model_id={model.model_scope_model_id})"
            )
            with get_model_lock(model.model_scope_model_id):
                if not os.path.isfile(ms_config_json):
                    modelscope_snapshot_download(
                        model_id=model.model_scope_model_id,
                        local_dir=repo_cache_dir,
                        allow_file_pattern=MODELSCOPE_CONFIG_ALLOW_FILE_PATTERN,
                    )
        else:
            logger.info(f"Repo cache dir: {repo_cache_dir}")

        logger.info(
            f"Loading pretrained config for ModelScope model {model.model_scope_model_id} "
            f"from {repo_cache_dir}"
        )
        config_dict, _ = PretrainedConfig.get_config_dict(
            repo_cache_dir,
            local_files_only=True,
        )
        logger.info(
            f"Successfully loaded pretrained config for ModelScope model {model.model_scope_model_id}"
        )
    elif model.source == SourceEnum.LOCAL_PATH:
        if not os.path.exists(model.local_path):
            logger.warning(
                f"Local Path: {model.readable_source} is not local to the server node and may reside on a worker node."
            )
            # Return an empty dict here to facilitate special handling by upstream methods.
            return {}

        config_dict, _ = PretrainedConfig.get_config_dict(
            model.local_path,
            local_files_only=True,
        )

    else:
        raise ValueError(f"Unsupported model source: {model.source}")

    return model_config.safe_pretrained_config_from_dict(config_dict)


quantization_list = [
    "-IQ1_",
    "-IQ2_",
    "-IQ3_",
    "-IQ4_",
    "-Q2_",
    "-Q3_",
    "-Q4_",
    "-Q5_",
    "-Q6_",
    "-Q8_",
]


def is_mmproj_file(file_path: str) -> bool:
    """Multimodal projector files are CLIP weights that can only be loaded
    via --mmproj, never as the main model. Matched case-insensitively
    (fnmatch is case-sensitive on Linux) against the file name only, so this
    is safe for absolute local paths where a cache directory (e.g.
    ".../mmproj-cache/org/model/model-Q8_0.gguf") must not disqualify the
    main weights."""
    return fnmatch.fnmatch(Path(file_path).name.lower(), MMPROJ_GGUF_PATTERN.lower())


def is_mmproj_repo_path(repo_path: str) -> bool:
    """Same projector detection for repository-relative paths, where the
    full path is significant: a projector may live in an "mmproj/" subfolder
    with an otherwise plain file name, and the extra-file matcher identifies
    it by the full repo path. Repository paths carry no cache prefix, so
    matching the whole string cannot produce false positives."""
    return is_mmproj_file(repo_path) or fnmatch.fnmatch(
        Path(repo_path).as_posix().lower(), MMPROJ_GGUF_PATTERN.lower()
    )


def get_hugging_face_model_min_gguf_path(
    model_id: str,
    token: Optional[str] = None,
) -> Optional[str]:
    api = HfApi(token=token)
    files = api.list_repo_files(model_id)

    gguf_files = sorted(
        [f for f in files if f.endswith(".gguf") and not is_mmproj_repo_path(f)]
    )
    if not gguf_files:
        return None

    for quantization in quantization_list:
        for gguf_file in gguf_files:
            if quantization in gguf_file.upper():
                return gguf_file

    return gguf_files[0]


def auth_check(
    model: Model,
    huggingface_token: Optional[str] = None,
):
    if model.source == SourceEnum.HUGGING_FACE:
        api = HfApi(token=huggingface_token)
        try:
            api.auth_check(model.huggingface_repo_id)
        except GatedRepoError:
            raise Exception(
                "Access to the model is restricted. Please set a valid Huggingface token with proper permissions in the GPUStack server configuration."
            )
        except HfHubHTTPError as e:
            if e.response.status_code in [401, 403]:
                raise Exception(
                    "Access to the model is restricted. Please set a valid Huggingface token with proper permissions in the GPUStack server configuration."
                )
    if model.source == SourceEnum.MODEL_SCOPE:
        api = HubApi()
        try:
            api.get_model_files(model.model_scope_model_id)
        except HTTPError as e:
            if e.response.status_code in [401, 403, 404]:
                raise Exception("Access to the model is restricted.")


def get_model_scope_model_min_gguf_path(
    model_id: str,
) -> Optional[str]:
    api = HubApi()
    files = api.get_model_files(model_id, recursive=True)
    file_paths: List[str] = [file["Path"] for file in files]

    gguf_files = sorted(
        [f for f in file_paths if f.endswith(".gguf") and not is_mmproj_repo_path(f)]
    )
    if not gguf_files:
        return None

    for quantization in quantization_list:
        for gguf_file in gguf_files:
            if quantization in gguf_file.upper():
                return gguf_file

    return gguf_files[0]


def get_diffusers_model_index(
    model: Model, token: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """Read Diffusers metadata without discarding the pipeline identity."""
    return normalize_diffusers_model_index(
        read_repo_file_content(
            model, "model_index.json", token=token, raise_on_error=True
        )
    )

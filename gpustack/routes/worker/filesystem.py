import asyncio
import json
import logging
import os
from pathlib import Path
import subprocess
import traceback
from typing import List, Optional, Sequence

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from gpustack import envs
from gpustack.api.auth import worker_auth
from gpustack.config.config import Config
from gpustack.schemas.filesystem import (
    FileExistsResponse,
    GGUFParseRequest,
    GGUFParseResponse,
)
from gpustack.schemas.models import Model, SourceEnum
from gpustack.scheduler.calculator import (
    _gguf_parser_command,
    _gguf_parser_env,
    GPUOffloadEnum,
    calculate_local_model_weight_size,
)
from gpustack.utils.hub import read_local_safetensors_tensors
from gpustack.utils.path_security import (
    PathSecurityError,
    PathTraversalError,
    resolve_safe_path,
)

router = APIRouter(dependencies=[Depends(worker_auth)])

logger = logging.getLogger(__name__)

ALLOWED_CONFIG_FILES = {
    "config.json",
    "model_index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "generation_config.json",
    "adapter_config.json",
    "preprocessor_config.json",
}

MAX_MODEL_CONFIG_BYTES = 64 * 1024 * 1024


def is_config_file(filename: str) -> bool:
    """Check if a file is a model config file."""
    return filename in ALLOWED_CONFIG_FILES


def _get_worker_config(http_request: Optional[Request]) -> Optional[Config]:
    if http_request is None:
        return None
    return getattr(http_request.app.state, "config", None)


def _get_worker_data_dir(worker_cfg: Optional[Config]) -> Optional[Path]:
    data_dir = getattr(worker_cfg, "data_dir", None) if worker_cfg is not None else None
    if not data_dir:
        return None
    try:
        return resolve_safe_path(data_dir)
    except PathSecurityError:
        return None


def _get_worker_cache_dir(worker_cfg: Optional[Config]) -> Optional[Path]:
    if worker_cfg is None:
        return None
    cache_dir = getattr(worker_cfg, "cache_dir", None)
    if cache_dir:
        try:
            return resolve_safe_path(cache_dir)
        except PathSecurityError:
            return None
    data_dir = _get_worker_data_dir(worker_cfg)
    if data_dir is None:
        return None
    try:
        return resolve_safe_path(data_dir / "cache")
    except PathSecurityError:
        return None


def _resolve_allowed_roots(
    allowed_paths: Sequence[str],
    worker_cfg: Optional[Config],
) -> Optional[List[Path]]:
    """Return canonicalized allowed roots when an allowlist is configured, else None."""
    configured = [
        entry.strip()
        for entry in allowed_paths
        if isinstance(entry, str) and entry.strip()
    ]
    if not configured:
        return None

    roots: List[Path] = []
    for raw_root in configured:
        if not Path(raw_root).is_absolute():
            logger.warning(
                "Ignoring non-absolute path %r in GPUSTACK_WORKER_ALLOWED_MODEL_PATHS",
                raw_root,
            )
            continue
        try:
            resolved_root = resolve_safe_path(raw_root, reject_dotdot_segments=True)
        except PathSecurityError as e:
            logger.warning("Ignoring invalid allowed model path %r: %s", raw_root, e)
            continue
        if resolved_root.parent == resolved_root:
            logger.warning(
                "Ignoring filesystem root %r in GPUSTACK_WORKER_ALLOWED_MODEL_PATHS",
                raw_root,
            )
            continue
        roots.append(resolved_root)

    cache_dir = _get_worker_cache_dir(worker_cfg)
    if cache_dir is not None and cache_dir.parent != cache_dir:
        roots.append(cache_dir)
    return roots


def _assert_outside_worker_data_dir(
    resolved: Path, worker_cfg: Optional[Config]
) -> None:
    """Block access to worker state under data_dir outside cache_dir."""
    data_dir = _get_worker_data_dir(worker_cfg)
    if data_dir is None or not resolved.is_relative_to(data_dir):
        return
    cache_dir = _get_worker_cache_dir(worker_cfg)
    if (
        cache_dir is not None
        and not data_dir.is_relative_to(cache_dir)
        and resolved.is_relative_to(cache_dir)
    ):
        return
    raise HTTPException(
        status_code=403,
        detail="Access denied: Path is outside allowed directory",
    )


def validate_path_security(
    path: str,
    base_path: Optional[str] = None,
    *,
    worker_cfg: Optional[Config] = None,
    allowed_paths: Optional[Sequence[str]] = None,
) -> str:
    """Validate and canonicalize a worker filesystem path.

    Enforces:
    - Non-empty, NUL-free strings without ``..`` path segments
    - Symlink resolution via :func:`resolve_safe_path`
    - Strict ``base_path`` confinement when ``base_path`` is supplied
    - Absolute non-root paths when ``base_path`` is omitted
    - Exclusion of worker runtime state under ``data_dir`` outside ``cache_dir``
    - Strict confinement to ``allowed_paths`` (or ``GPUSTACK_WORKER_ALLOWED_MODEL_PATHS``)
      plus ``cache_dir`` whenever an allowlist is configured

    Args:
        path: Candidate path to validate.
        base_path: Optional single base directory to confine ``path`` within.
        worker_cfg: Optional worker configuration supplying ``data_dir`` and
            ``cache_dir``.
        allowed_paths: Optional override for ``envs.WORKER_ALLOWED_MODEL_PATHS``.

    Returns:
        The resolved absolute path string.

    Raises:
        HTTPException: 400 on malformed paths, 403 on policy or boundary violations.
    """
    try:
        resolved = resolve_safe_path(
            path,
            base_dir=base_path,
            reject_dotdot_segments=True,
        )
    except PathTraversalError:
        raise HTTPException(
            status_code=403,
            detail="Access denied: Path is outside allowed directory",
        )
    except PathSecurityError as e:
        logger.error("Error validating path %s: %s", path, e)
        raise HTTPException(status_code=400, detail=f"Invalid path: {str(e)}")

    if base_path is not None:
        return str(resolved)

    if not Path(path).is_absolute():
        raise HTTPException(
            status_code=400,
            detail="Invalid path: Path must be an absolute path",
        )

    if resolved.parent == resolved:
        raise HTTPException(
            status_code=403,
            detail="Access denied: Path is outside allowed directory",
        )

    _assert_outside_worker_data_dir(resolved, worker_cfg)

    effective_allowed = (
        envs.WORKER_ALLOWED_MODEL_PATHS if allowed_paths is None else allowed_paths
    )
    allowed_roots = _resolve_allowed_roots(effective_allowed, worker_cfg)
    if allowed_roots is not None and not any(
        resolved.is_relative_to(root) for root in allowed_roots
    ):
        raise HTTPException(
            status_code=403,
            detail="Access denied: Path is outside allowed directory",
        )

    return str(resolved)


def _validate_request_path(http_request: Optional[Request], path: str) -> str:
    return validate_path_security(path, worker_cfg=_get_worker_config(http_request))


@router.get("/files/model-config")
async def read_model_config(
    path: str = Query(..., description="File path to read"),
    http_request: Request = None,
):
    """
    Read and parse a whitelisted model config JSON file.

    Security:
    - Enforces node-specific worker_auth and validate_path_security boundaries
    - Only allows reading of whitelisted model config filenames
    - Caps file size to MAX_MODEL_CONFIG_BYTES
    """
    try:
        validated_path = _validate_request_path(http_request, path)

        filename = os.path.basename(validated_path)
        if not is_config_file(filename):
            raise HTTPException(
                status_code=403,
                detail="Access denied: Only model config files are allowed to be read",
            )

        if not os.path.exists(validated_path):
            raise HTTPException(status_code=404, detail=f"File not found: {path}")

        if not os.path.isfile(validated_path):
            raise HTTPException(status_code=400, detail=f"Path is not a file: {path}")

        try:
            with open(validated_path, "rb") as f:
                raw = f.read(MAX_MODEL_CONFIG_BYTES + 1)
            if len(raw) > MAX_MODEL_CONFIG_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=(
                        f"Config file exceeds maximum allowed size of "
                        f"{MAX_MODEL_CONFIG_BYTES} bytes"
                    ),
                )
            config_data = json.loads(raw.decode("utf-8"))
        except HTTPException:
            raise
        except PermissionError:
            raise HTTPException(status_code=403, detail=f"Permission denied: {path}")
        except UnicodeDecodeError as e:
            raise HTTPException(status_code=400, detail=f"Invalid UTF-8 file: {str(e)}")
        except json.JSONDecodeError as e:
            raise HTTPException(status_code=400, detail=f"Invalid JSON file: {str(e)}")
        except OSError as e:
            raise HTTPException(
                status_code=500, detail=f"Failed to read file: {str(e)}"
            )

        return config_data

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error reading file {path}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to read file: {str(e)}")


@router.get("/files/file-exists", response_model=FileExistsResponse)
async def file_exists(
    path: str = Query(..., description="Path to check"),
    http_request: Request = None,
):
    """
    Check if a path exists on the worker.

    Security:
    - Enforces node-specific worker_auth and validate_path_security boundaries
    - Returns the normalized requested path without revealing symlink targets
    """
    try:
        validated_path = _validate_request_path(http_request, path)

        exists = os.path.exists(validated_path)
        is_file = os.path.isfile(validated_path) if exists else False
        is_dir = os.path.isdir(validated_path) if exists else False

        return FileExistsResponse(
            exists=exists,
            path=os.path.normpath(path),
            is_file=is_file,
            is_dir=is_dir,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error checking path {path}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to check path: {str(e)}")


def is_diffusion_model(path: str) -> bool:
    """
    Check if a path is a diffusion model by looking for model_index.json file.

    Args:
        path: Directory path to check

    Returns:
        True if model_index.json exists in the directory, False otherwise
    """
    model_index_path = os.path.join(path, "model_index.json")
    try:
        return os.path.isfile(model_index_path)
    except OSError:
        return False


@router.get("/files/model-weight-size")
async def get_model_weight_size(
    path: str = Query(..., description="Directory path to scan"),
    http_request: Request = None,
):
    """
    Calculate the total size of model weight files in a directory.

    Security:
    - Enforces node-specific worker_auth and validate_path_security boundaries
    - Only scans the specified directory (not recursive for LLM, component dirs for diffusion)
    """
    try:
        validated_path = _validate_request_path(http_request, path)

        if not os.path.exists(validated_path):
            raise HTTPException(status_code=404, detail=f"Directory not found: {path}")

        if not os.path.isdir(validated_path):
            raise HTTPException(
                status_code=400, detail=f"Path is not a directory: {path}"
            )

        is_diffusion = is_diffusion_model(validated_path)
        if is_diffusion:
            _validate_request_path(
                http_request, os.path.join(validated_path, "model_index.json")
            )

        # Calculate size using utility function
        try:
            total_size = calculate_local_model_weight_size(validated_path, is_diffusion)
        except FileNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except NotADirectoryError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except PermissionError as e:
            raise HTTPException(status_code=403, detail=str(e))
        except json.JSONDecodeError as e:
            raise HTTPException(
                status_code=400, detail=f"Invalid model_index.json: {str(e)}"
            )

        return {"size": total_size}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error calculating model weight size for {path}: {e}")
        raise HTTPException(
            status_code=500, detail=f"Failed to calculate size: {str(e)}"
        )


@router.get("/files/safetensors-tensors")
async def read_safetensors_tensors(
    path: str = Query(..., description="Model directory path"),
    marker: Optional[str] = Query(
        default=None,
        min_length=1,
        description="Substring of dot-prefixed tensor names",
    ),
    pattern: Optional[str] = Query(
        default=None,
        min_length=1,
        max_length=1024,
        description="Regular expression matching tensor names",
    ),
    require_index: bool = Query(
        default=False,
        description="Only read shards mapped by a valid root safetensors index",
    ),
    http_request: Request = None,
):
    """
    Read the dtype and data_offsets of matching tensors from the safetensors
    headers in a model directory.

    Security:
    - Enforces node-specific worker_auth and validate_path_security boundaries
    - Only reads the headers of safetensors files listed in the directory
    """
    if not path or not path.strip():
        raise HTTPException(status_code=400, detail="Path cannot be empty")
    if marker is None and pattern is None:
        raise HTTPException(
            status_code=400, detail="Either marker or pattern must be specified"
        )
    validated_path = _validate_request_path(http_request, path)
    if not os.path.isdir(validated_path):
        raise HTTPException(status_code=404, detail=f"Directory not found: {path}")
    try:
        return await asyncio.to_thread(
            read_local_safetensors_tensors,
            validated_path,
            marker=marker,
            pattern=pattern,
            require_index=require_index is True,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error reading safetensors headers for {path}: {e}")
        raise HTTPException(
            status_code=500, detail=f"Failed to read safetensors headers: {str(e)}"
        )


@router.post("/files/parse-gguf", response_model=GGUFParseResponse)
async def parse_gguf_file(http_request: Request, body: GGUFParseRequest):
    """
    Parse a GGUF file using gguf-parser binary on the worker.

    Security:
    - Enforces node-specific worker_auth and validate_path_security boundaries
    - Enforces model.source == SourceEnum.LOCAL_PATH to prevent remote fetching
    - Only allows parsing of existing regular files
    - 60 second timeout to prevent long-running processes
    """
    try:
        # 1. Deserialize Model object and enforce LOCAL_PATH source
        model = Model.model_validate(body.model_dict)
        if model.source != SourceEnum.LOCAL_PATH:
            raise HTTPException(
                status_code=400,
                detail="Only LOCAL_PATH model source is permitted on /files/parse-gguf",
            )

        # 2. Path validation
        validated_path = _validate_request_path(http_request, model.local_path)

        # Check if file exists
        if not os.path.exists(validated_path):
            raise HTTPException(
                status_code=404, detail=f"File not found: {model.local_path}"
            )

        # Check if path is a file
        if not os.path.isfile(validated_path):
            raise HTTPException(
                status_code=400, detail=f"Path is not a file: {model.local_path}"
            )

        # Update model.local_path to use validated path
        model.local_path = validated_path

        # 3. Build offload enum
        offload_enum = GPUOffloadEnum(body.offload)

        # 4. Prepare kwargs (override parameters)
        kwargs = {}
        if body.tensor_split:
            kwargs["tensor_split"] = body.tensor_split
        if body.rpc:
            kwargs["rpc"] = body.rpc

        # cache_dir from this worker's app.state.config (Worker._serve_apis), not from body.
        worker_cfg: Optional[Config] = getattr(http_request.app.state, "config", None)
        if worker_cfg is not None:
            kwargs["cache_dir"] = worker_cfg.cache_dir

        # 5. Reuse _gguf_parser_command to build command
        command = await _gguf_parser_command(model, offload_enum, **kwargs)
        env = _gguf_parser_env(model)

        # 6. Execute command
        logger.debug(f"Executing gguf-parser command: {' '.join(map(str, command))}")

        # Use subprocess.run in a thread to avoid asyncio event loop issues
        # This is more reliable than asyncio.create_subprocess_exec in worker threads
        def run_command():
            """Run command synchronously in a thread."""
            try:
                result = subprocess.run(
                    command,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=60,
                )
                return result.returncode, result.stdout, result.stderr
            except subprocess.TimeoutExpired:
                return -1, b"", b"Parsing timed out after 60 seconds"

        # Run in thread pool to avoid blocking
        returncode, stdout, stderr = await asyncio.to_thread(run_command)
        logger.debug("Process completed, processing output")

        if returncode == -1:
            # Timeout
            logger.error(f"GGUF parsing timed out for {model.local_path}")
            return GGUFParseResponse(success=False, error=stderr.decode())

        if returncode != 0:
            error_msg = stderr.decode() if stderr else "Unknown error"
            logger.error(f"GGUF parsing failed for {model.local_path}: {error_msg}")
            return GGUFParseResponse(success=False, error=error_msg)

        output_str = stdout.decode()
        logger.debug(f"GGUF parsing succeeded for {model.local_path}")
        return GGUFParseResponse(success=True, output=output_str)

    except HTTPException:
        raise
    except Exception as e:
        error_detail = traceback.format_exc()
        logger.error(f"Error parsing GGUF file: {e}\nTraceback:\n{error_detail}")
        return GGUFParseResponse(success=False, error=f"{type(e).__name__}: {str(e)}")

import asyncio
import logging
import threading
from collections import defaultdict
from contextlib import aclosing
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import APIRouter, Request, Query
from fastapi.responses import StreamingResponse


from gpustack.api.exceptions import BadRequestException, NotFoundException
from gpustack.schemas.models import (
    ModelInstanceLogRestartEntry,
    ServeLogOptionsResponse,
)
from gpustack.worker.logs import (
    LOG_RESTART_HEADER,
    LogOptions,
    LogOptionsDep,
    LogRestartCount,
    line_window_generator,
    log_generator,
    log_round_unavailable,
    plan_line_window,
    plan_source_window,
    select_log_restart,
    source_window_generator,
    tail_log_generator,
)
from gpustack.worker.log_sources import (
    ContainerLogSource,
    DownloadLogSource,
    LogSource,
    MainLogSource,
    extract_restart_count,
    get_all_log_files,
    group_container_names_by_restart,
    instance_log_files,
    monitor_container_content,
    resolve_restart_count,
    list_log_sources,
    resolve_log_source,
    select_log_files,
    stream_log_files,
)

router = APIRouter()

logger = logging.getLogger(__name__)


def _path_started_at_utc(path: Path) -> datetime:
    st = path.stat()
    ts = getattr(st, "st_birthtime", None)
    if ts is None or ts <= 0:
        ts = st.st_mtime
    return datetime.fromtimestamp(ts, tz=timezone.utc)


async def serve_log_paths(
    log_dir: Path,
    model_instance_id: int,
    restart_count: Optional[int],
    container_name: Optional[str] = None,
) -> List[Path]:
    """One restart's logs as a single ordered list of files.

    The order a line number is counted against: the restart's main logs, then
    its container logs. The follow path merges sources concurrently, which is
    what a live tail wants and what a page number cannot have -- the same
    offset has to name the same line on every request.

    Args:
        log_dir: Directory containing serve logs.
        model_instance_id: Model instance ID.
        restart_count: The restart to read, None for every one of them.
        container_name: A sidecar's name to read only its logs; "default" or
            None for the main and workload container logs.

    Returns:
        The files, in reading order.
    """
    entries = await asyncio.to_thread(instance_log_files, log_dir, model_instance_id)
    return stream_log_files(entries, restart_count, container_name)


def restart_entries_from_main_log_files(
    files: List[Path],
    sidecar_names_by_restart: Optional[Dict[int, List[str]]] = None,
) -> List[ModelInstanceLogRestartEntry]:
    """Build restart entries from main log paths; one entry per restart_count.

    Entries are ordered by restart_count descending (newest first).
    The highest restart_count maps to ``previous=False`` (current);
    the second highest maps to ``previous=True``.

    When several files share a restart_count -- a pre-v2.2.0 {id}.log next to a
    migrated main.log -- take the earliest timestamp, not a representative by
    name.

    Args:
        files: Main log file paths.
        sidecar_names_by_restart: Mapping from restart_count to sidecar
            container names found on disk for that restart.
    """
    by_count: Dict[int, List[Path]] = defaultdict(list)
    for f in files:
        by_count[extract_restart_count(f)].append(f)

    sorted_counts = sorted(by_count.keys(), reverse=True)
    entries: List[ModelInstanceLogRestartEntry] = []
    for i, rc in enumerate(sorted_counts):
        timestamps = []
        for path in by_count[rc]:
            try:
                timestamps.append(_path_started_at_utc(path))
            except OSError:
                continue
        started_at = min(timestamps, default=None)
        containers = (
            sidecar_names_by_restart.get(rc, []) if sidecar_names_by_restart else []
        )
        entries.append(
            ModelInstanceLogRestartEntry(
                restart_count=rc,
                previous=i > 0,
                started_at=started_at,
                containers=containers,
            )
        )
    return entries


async def historical_log_generator(
    log_dir: Path,
    model_instance_id: int,
    options: LogOptions,
    stop_event: Optional[asyncio.Event] = None,
    container: bool = False,
    restart_count: Optional[int] = None,
    container_name: Optional[str] = None,
):
    """Generate logs from historical log files.

    Args:
        log_dir: Directory containing log files
        model_instance_id: Model instance ID
        options: Log options (tail, follow)
        stop_event: Event to signal stopping
        container: If True, read container logs; if False, read main logs
        restart_count: Resolved restart count to filter log files
        container_name: If specified with container=True, read sidecar container logs.

    Yields:
        Log lines from log files
    """
    log_files = await get_all_log_files(
        log_dir,
        model_instance_id,
        container=container,
        restart_count=restart_count,
        container_name=container_name,
    )

    if not log_files:
        if container:
            logger.debug(
                f"No container log files found for model instance "
                f"{model_instance_id}"
            )
        return

    if options.tail > 0:
        tail_options = LogOptions(
            tail=options.tail, follow=options.follow, stop_event=stop_event
        )
        async for line in tail_log_generator(log_files, tail_options):
            if stop_event and stop_event.is_set():
                logger.debug("Historical log generator stopping due to stop event 1")
                return
            yield line
    else:
        # Read all logs in order
        for i, log_file in enumerate(log_files):
            # For all files except the last one, don't follow
            is_last_file = i == len(log_files) - 1
            file_options = LogOptions(
                tail=-1,
                follow=options.follow if is_last_file else False,
                stop_event=stop_event,
            )
            async for line in log_generator(str(log_file), file_options):
                if stop_event and stop_event.is_set():
                    logger.debug(
                        "Historical log generator stopping due to stop event 2"
                    )
                    return
                yield line


async def _group_log_generator(paths: List[str], options: LogOptions):
    """Every line of one source's files in order, following only the last."""
    for index, log_path in enumerate(paths):
        is_last = index == len(paths) - 1
        file_options = replace(options, tail=-1, follow=options.follow and is_last)
        async with aclosing(log_generator(log_path, file_options)) as lines:
            async for line in lines:
                yield line


async def merged_log_generator(
    log_path_groups: List[List[str]],
    options: LogOptions,
    stop_event: Optional[asyncio.Event] = None,
    *,
    container_source: Optional[ContainerLogSource] = None,
    pending_source: Optional[LogSource] = None,
):
    """Merge ordered file groups, following only the last file of each group.

    The container monitor can add one missing preparation group. Keep one
    outstanding read per group so a slow client cannot queue an entire log.
    """
    stop_event = stop_event or options.stop_event or asyncio.Event()
    options = replace(
        options,
        stop_event=stop_event,
        drain_on_stop=container_source is not None and options.follow,
    )
    # A finite replay has no monitor that could introduce another group.
    # Let the consumer drive reads instead of scheduling a task per line.
    if len(log_path_groups) == 1 and not options.follow and options.tail <= 0:
        async with aclosing(_group_log_generator(log_path_groups[0], options)) as lines:
            while True:
                try:
                    chunk = await anext(lines)
                except StopAsyncIteration:
                    return
                except Exception as exc:
                    logger.error(f"Error reading logs: {exc}")
                    return
                yield chunk
                # A batch of short lines may otherwise run without suspending.
                await asyncio.sleep(0)

    async with aclosing(
        _interleave_log_groups(
            log_path_groups, options, container_source, pending_source
        )
    ) as merged:
        async for chunk in merged:
            yield chunk


async def _interleave_log_groups(
    log_path_groups: List[List[str]],
    options: LogOptions,
    container_source: Optional[ContainerLogSource],
    pending_source: Optional[LogSource],
):
    stop_event = options.stop_event
    reads = {}

    def start_reader(paths):
        if options.tail > 0:
            lines = tail_log_generator([Path(p) for p in paths], options)
        else:
            lines = _group_log_generator(paths, options)
        reads[asyncio.create_task(anext(lines))] = lines

    for paths in log_path_groups:
        start_reader(paths)

    monitor = None
    if container_source is not None and options.follow:
        monitor = asyncio.create_task(
            monitor_container_content(
                container_source, stop_event, pending_source=pending_source
            )
        )
    try:
        while reads:
            tasks = list(reads)
            if monitor is not None:
                tasks.append(monitor)
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            if monitor in done:
                done.remove(monitor)
                files = monitor.result()
                monitor = None
                if files:
                    start_reader([str(path) for path in files])
                    if not stop_event.is_set():
                        monitor = asyncio.create_task(
                            monitor_container_content(container_source, stop_event)
                        )
            for task in done:
                lines = reads.pop(task)
                try:
                    chunk = task.result()
                except StopAsyncIteration:
                    continue
                except Exception as exc:
                    logger.error(f"Error reading logs: {exc}")
                    continue
                reads[asyncio.create_task(anext(lines))] = lines
                yield chunk
    finally:
        tasks = list(reads)
        if monitor is not None:
            tasks.append(monitor)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await asyncio.gather(*(lines.aclose() for lines in reads.values()))


# TODO: Use a shared workload lifecycle signal to end follow when deployment
# terminates without producing container output.
async def combined_log_generator(
    log_dir: Path | str,
    model_instance_id: int,
    download_log_path: str,
    options: LogOptionsDep,
    model_instance_name: str,
    container_name: Optional[str] = None,
    restart_count: Optional[int] = None,
):
    """Merge eligible download and startup logs, then read the selected container.

    A live request can discover a late preparation file until the container
    starts producing output. Named sidecars read only their own archive.

    Args:
        log_dir: Directory containing log files (Path or str)
        model_instance_id: Model instance ID
        download_log_path: Path to download log file
        options: Log options (tail, follow)
        model_instance_name: Model instance name (unused, kept for API compatibility)
        container_name: If specified, stream only this sidecar container's logs.
        restart_count: Fixed round supplied by the Server, or resolved locally.
    """
    log_dir = Path(log_dir)

    if restart_count is None:
        restart_count = await resolve_restart_count(
            log_dir, model_instance_id, options.previous
        )
    # A selected round can start immediately with either preparation stream.
    wait_for_files = options.follow and restart_count is None

    # When a specific sidecar container is requested, stream only its logs.
    # "default" means the main container — fall through to the normal path.
    if container_name and container_name != "default":
        async for line in historical_log_generator(
            log_dir,
            model_instance_id,
            options,
            container=True,
            restart_count=restart_count,
            container_name=container_name,
        ):
            yield line
        return

    download_source = DownloadLogSource(download_log_path)
    main_source = MainLogSource(log_dir, model_instance_id, restart_count)
    container_source = ContainerLogSource(log_dir, model_instance_id, restart_count)

    has_any_logs = False
    log_path_groups = []

    # Download log
    download_files = await download_source.wait_for_files_if_needed(
        follow=wait_for_files
    )
    if download_files:
        log_path_groups.append([str(download_files[0])])
        has_any_logs = True

    # Main logs
    main_log_files = await main_source.wait_for_files_if_needed(follow=wait_for_files)
    if main_log_files:
        log_path_groups.append([str(f) for f in main_log_files])
        has_any_logs = True

    # Stream download + main logs (merged)
    if log_path_groups:
        live = options.follow and not await container_source.has_content()
        pending_source = None
        if live and restart_count is not None:
            if not main_log_files:
                pending_source = main_source
            elif download_log_path and not download_files:
                pending_source = download_source

        async with aclosing(
            merged_log_generator(
                log_path_groups,
                options if live else LogOptions(),
                container_source=container_source,
                pending_source=pending_source,
            )
        ) as merged:
            async for line in merged:
                yield line

    # Container logs
    container_log_files = await container_source.wait_for_files_if_needed(
        follow=options.follow,
        main_log_files=main_log_files,
    )
    if container_log_files:
        has_any_logs = True
        async for line in historical_log_generator(
            log_dir,
            model_instance_id,
            options,
            container=True,
            restart_count=restart_count,
        ):
            yield line

    if not has_any_logs:
        raise NotFoundException(message="Log file not found")


def _source_restart_start_times(sources):
    started = {}
    for source in sources:
        restart = source.descriptor.restart_count
        for path in source.paths:
            try:
                timestamp = _path_started_at_utc(path)
            except OSError:
                continue
            started[restart] = min(started.get(restart, timestamp), timestamp)
    return started


@router.get("/serveLogOptions/{id}", response_model=ServeLogOptionsResponse)
async def get_serve_log_options(
    request: Request, id: int, current_restart_count: LogRestartCount = None
):
    """List current and previous sources, or local startup logs for legacy callers."""
    log_dir = request.app.state.config.log_dir
    serve_log_dir = Path(log_dir) / "serve"
    if current_restart_count is not None:
        worker_id = request.app.state.serve_manager._worker_id
        sources = await asyncio.to_thread(
            list_log_sources, serve_log_dir, id, worker_id, current_restart_count
        )
        started_by_restart = await asyncio.to_thread(
            _source_restart_start_times, sources
        )
        restarts = []
        for previous in (False, True):
            selected = [
                source.descriptor
                for source in sources
                if source.descriptor.previous == previous
            ]
            if selected:
                restarts.append(
                    ModelInstanceLogRestartEntry(
                        restart_count=current_restart_count - int(previous),
                        previous=previous,
                        started_at=started_by_restart.get(
                            current_restart_count - int(previous)
                        ),
                        sources=selected,
                        containers=list(
                            dict.fromkeys(
                                s.container_name for s in selected if s.container_name
                            )
                        ),
                    )
                )
    else:
        entries = await asyncio.to_thread(instance_log_files, serve_log_dir, id)
        files = select_log_files(entries)
        container_names_by_restart = group_container_names_by_restart(entries)
        restarts = await asyncio.to_thread(
            restart_entries_from_main_log_files, files, container_names_by_restart
        )
    return ServeLogOptionsResponse(
        current_restart_count=current_restart_count, restarts=restarts
    )


def _check_log_files(paths: List[Path], historical: bool, check_readiness: bool):
    """Check the selected stream, including all of its shards and eligible inputs."""
    for path in paths:
        try:
            size = path.stat().st_size
        except FileNotFoundError:
            continue
        if size or historical or not check_readiness:
            return
    raise log_round_unavailable(historical)


@router.get("/serveLogs/{id}")
async def get_serve_logs(
    request: Request,
    id: int,
    log_options: LogOptionsDep,
    model_instance_name: str = Query(default=""),
    model_file_id: Optional[int] = None,
    container_name: Optional[str] = None,
    source: Optional[str] = None,
    current_restart_count: LogRestartCount = None,
    restart_count: LogRestartCount = None,
    check_log_readiness: bool = False,
):
    log_dir = request.app.state.config.log_dir
    serve_log_dir = Path(log_dir) / "serve"

    target = select_log_restart(
        current_restart_count, restart_count, log_options.previous, source
    )
    if source is not None:
        if current_restart_count is None:
            raise BadRequestException(message="source requires current_restart_count")
        if container_name or log_options.previous:
            raise BadRequestException(
                message="A source cannot be combined with container or previous"
            )
        return await _serve_source(
            request,
            serve_log_dir,
            id,
            source,
            current_restart_count,
            log_options,
            model_file_id,
            check_log_readiness=check_log_readiness,
        )
    download_log_path = ""
    # Use model file ID for shared download logs if provided
    historical = log_options.previous or target != current_restart_count
    if (
        model_file_id is not None
        and not historical
        and container_name in (None, "default")
    ):
        download_log_path = str(
            serve_log_dir / f"model_file_{model_file_id}.download.log"
        )

    if target is None and log_options.previous:
        target = await resolve_restart_count(serve_log_dir, id, True)
        if target is None:
            raise log_round_unavailable(True, "Previous logs are unavailable")

    if log_options.offset is not None:
        response = await serve_log_line_range(
            serve_log_dir,
            id,
            download_log_path,
            log_options,
            container_name,
            restart_count=target,
            current_restart_count=current_restart_count,
            check_log_readiness=check_log_readiness,
        )
    else:
        if target is not None:
            paths = await serve_log_paths(serve_log_dir, id, target, container_name)
            if download_log_path:
                paths.append(Path(download_log_path))
            await asyncio.to_thread(
                _check_log_files, paths, historical, check_log_readiness
            )
        # Both a relative previous selection and a pinned past round are finite.
        if historical and log_options.follow:
            log_options = replace(log_options, follow=False)
        response = StreamingResponse(
            combined_log_generator(
                serve_log_dir,
                id,
                download_log_path,
                log_options,
                model_instance_name,
                container_name=container_name,
                restart_count=target,
            ),
            media_type="application/octet-stream",
        )
    if restart_count is not None:
        response.headers[LOG_RESTART_HEADER] = str(target)
    return response


async def serve_log_line_range(
    serve_log_dir: Path,
    model_instance_id: int,
    download_log_path: str,
    options: LogOptions,
    container_name: Optional[str] = None,
    restart_count: Optional[int] = None,
    current_restart_count: Optional[int] = None,
    check_log_readiness: bool = False,
) -> StreamingResponse:
    """Serve one page of a restart's log, addressed by line number.

    Args:
        serve_log_dir: Directory containing serve logs.
        model_instance_id: Model instance ID.
        download_log_path: Path to the download log, empty when there is none.
        options: Log options carrying offset and limit.
        container_name: A sidecar's name, or "default"/None for the workload.

    Returns:
        The page as plain text, with the range and the stream's total on
        X-Log-Offset, X-Log-Line-Count and X-Log-Total-Lines, and for a range
        covering the whole stream, while the cap has dropped none of it, its
        exact length on X-Log-Total-Bytes.

    Raises:
        BadRequestException: tail or follow was asked for alongside a range.
    """
    if options.follow or options.tail > 0:
        raise BadRequestException(
            message="offset cannot be combined with tail or follow"
        )

    if restart_count is None:
        restart_count = await resolve_restart_count(
            serve_log_dir, model_instance_id, options.previous
        )
    paths = await serve_log_paths(
        serve_log_dir, model_instance_id, restart_count, container_name
    )
    if download_log_path and (not container_name or container_name == "default"):
        download = Path(download_log_path)
        if await asyncio.to_thread(download.exists):
            paths.insert(0, download)

    window = await asyncio.to_thread(
        plan_line_window,
        paths,
        options.offset,
        options.limit,
    )
    # Indexing tolerates disappearing files. Distinguish a removed stream from
    # an existing empty archive without treating a cursor at EOF as missing.
    if current_restart_count is not None and not window.total_lines:
        await asyncio.to_thread(
            _check_log_files,
            paths,
            restart_count != current_restart_count,
            check_log_readiness,
        )
    headers = {
        "X-Log-Offset": str(window.offset),
        "X-Log-Line-Count": str(window.line_count),
        "X-Log-Total-Lines": str(window.total_lines),
    }
    # Measured on the same look at the files the reads are pinned to, so a
    # download can promise it.
    if window.byte_count is not None:
        headers["X-Log-Total-Bytes"] = str(window.byte_count)
    return StreamingResponse(
        line_window_generator(window, fail_on_error=True),
        media_type="application/octet-stream",
        headers=headers,
    )


@router.get("/cacheServiceInstanceLogs/{instance_id}")
async def get_cache_service_instance_logs(
    request: Request,
    instance_id: int,
    log_options: LogOptionsDep,
    cache_service_id: int = Query(),
):
    """Read the cache instance's bounded startup and container archives."""
    log_dir = request.app.state.config.log_dir
    if log_options.offset is not None:
        return await serve_log_line_range(
            Path(log_dir) / "cache_services", instance_id, "", log_options
        )
    return StreamingResponse(
        combined_log_generator(
            Path(log_dir) / "cache_services", instance_id, "", log_options, ""
        ),
        media_type="application/octet-stream",
    )


@router.get("/benchmark_logs/{id}")
async def get_benchmark_logs(
    request: Request,
    id: int,
    log_options: LogOptionsDep,
    benchmark_name: str = Query(default=""),
):
    log_dir = request.app.state.config.log_dir
    benchmark_log_path = Path(log_dir) / "benchmarks" / f"{id}.log"

    return StreamingResponse(
        log_generator(str(benchmark_log_path), log_options),
        media_type="application/octet-stream",
    )


async def _serve_source(
    request,
    directory,
    instance_id,
    selector,
    restart,
    options,
    model_file_id=None,
    *,
    check_log_readiness=False,
):
    """Resolve the same source for window planning, streaming and downloads."""
    worker_id = request.app.state.serve_manager._worker_id

    def refresh():
        return resolve_log_source(
            directory, instance_id, worker_id, restart, selector, model_file_id
        )

    try:
        resolved = await asyncio.to_thread(refresh)
    except ValueError as exc:
        # A manifest can identify a stream even when its archive has no files.
        sources = await asyncio.to_thread(
            list_log_sources, directory, instance_id, worker_id, restart
        )
        for source in sources:
            if source.descriptor.id == selector:
                raise log_round_unavailable(
                    source.descriptor.previous, "Log source is unavailable"
                ) from exc
        raise NotFoundException(message="Log source is unavailable") from exc
    if options.offset is not None and (options.follow or options.tail > 0):
        raise BadRequestException(
            message="offset cannot be combined with tail or follow"
        )
    cancelled = threading.Event()
    try:
        window = await asyncio.to_thread(
            plan_source_window,
            resolved,
            options.offset or 0,
            options.limit if options.offset is not None else 2**63 - 1,
            max(0, options.tail),
            cancelled,
        )
    except OSError as exc:
        cancelled.set()
        raise log_round_unavailable(
            resolved.descriptor.previous,
            message="Log source expired while reading; refresh and retry",
        ) from exc
    except BaseException:
        cancelled.set()
        raise
    if (
        check_log_readiness
        and not resolved.descriptor.previous
        and not window.byte_count
    ):
        raise log_round_unavailable(historical=False)
    headers = {
        "X-Log-Offset": str(window.offset),
        "X-Log-Line-Count": str(
            min(max(0, window.total_lines - window.offset), window.limit)
        ),
        "X-Log-Total-Lines": str(window.total_lines),
    }
    if window.offset == 0 and window.limit >= window.total_lines:
        headers["X-Log-Total-Bytes"] = str(window.byte_count)
    return StreamingResponse(
        source_window_generator(window, options, refresh),
        media_type="application/octet-stream",
        headers=headers,
    )

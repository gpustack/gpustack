import asyncio
import json
import sys
import textwrap
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, Optional

import pytest
from pydantic import BaseModel, Field

from gpustack.server import assistant_source as source

SOURCE = '''
"""GPU scheduling utilities."""
NIXL_SIDE_CHANNEL_ENV = "NIXL_SIDE_CHANNEL_ENV"

class GPUMatchingFilter:
    """Match worker GPUs to model requirements."""
    label = "worker-label"

    async def filter(self, model, reason):
        """Filter by GPU memory and device selection."""
        flag = "--gpu-memory-utilization"
        raise ValueError(f"Failed to schedule {model.name}: {reason}")

    def other(self):
        raise ValueError("Failed to schedule")

def recover(reason):
    logger.error("Cannot recover instance: %s", reason)
    logger.warning("Worker heartbeat is overdue")
    logger.exception(f"Container start failed: {reason!r}")
    logger.critical("Disk capacity exhausted")
    state_message = f"Image download failed for {reason}"
    instance.state_message = "Model initialization rejected"
    raise BadRequestException(message="Invalid GPU selection")

def update():
    instance.update(state_message="Worker registration denied")

def outer():
    def inner():
        raise RuntimeError("Nested execution failed")
    return inner()

@decorate
def decorated():
    """Preserve the decorator in snippets."""
    return "Decorated result"
'''


def _write(root, relative, text):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text).lstrip("\n"), encoding="utf-8")
    return path


def _line(text):
    return next(
        number
        for number, line in enumerate(SOURCE.lstrip("\n").splitlines(), 1)
        if text in line
    )


@pytest.fixture(autouse=True)
def fresh_indexes(monkeypatch):
    monkeypatch.setattr(source, "_INDEX_TASKS", {})
    monkeypatch.setattr(source, "_CATALOG_LOCK", asyncio.Lock())
    monkeypatch.setattr(source, "_SOURCE_LOCK", asyncio.Lock())


@pytest.fixture
def package(tmp_path, monkeypatch):
    root = tmp_path / "gpustack"
    _write(root, "policies/filter.py", SOURCE)
    _write(
        root,
        "config/config.py",
        '''
        class WorkerConfig:
            worker_port: int = 10150

        class Config(WorkerConfig):
            """Configuration.

            Attributes:
                port: Port to bind the server to.
                mode: Backend mode.
                    Select the deployment mode.
                dynamic: Runtime generated default.
            """
            port: int = Field(default=1234, ge=1, le=65535)
            mode: Optional[Literal["auto", "external"]] = None
            required_name: str
            dynamic: int = Field(default_factory=read_live_environment)
            bootstrap_password: str = "static-secret"
            database_url: str = "postgresql://user:secret@host/db"
            nested: dict = {"password": "nested-secret", "port": 80}
    ''',
    )
    _write(
        root,
        "schemas/config.py",
        '''
        class PredefinedConfig:
            cache_dir: Optional[str] = None
    ''',
    )
    _write(
        root,
        "cmd/start.py",
        '''
        raise RuntimeError("CLI code must never execute")
        parser.add_argument("-p", "--port", help="Listener socket.")
        parser.add_argument("--deployment-mode", dest="mode", help="Operating mode.")
        parser.add_argument("--worker-port", help="Worker listener.")
    ''',
    )
    _write(
        root,
        "envs/__init__.py",
        '''
        import os
        # TLS validation escape hatch.
        # Only for trusted private networks.
        INSECURE_TLS_ENV = "GPUSTACK_INSECURE_TLS"
        INSECURE_TLS = os.getenv(INSECURE_TLS_ENV, "false").lower() == "true"
        # The pool size bounds database connections.
        DB_POOL_SIZE = int(os.getenv("GPUSTACK_DB_POOL_SIZE", 30))
        WINDOW = int(os.getenv("GPUSTACK_WINDOW", 8 * 3600))
        API_TOKEN = os.getenv("GPUSTACK_API_TOKEN", "static-env-secret")
        IGNORED = os.getenv("OTHER_APPLICATION_SETTING", "not cataloged")
    ''',
    )
    monkeypatch.setattr(source.gpustack, "__file__", str(root / "__init__.py"))

    def forbidden_factory():
        pytest.fail("A runtime default factory was executed")

    class Metadata(BaseModel):
        port: int = Field(default=1234, ge=1, le=65535)
        mode: Optional[Literal["auto", "external"]] = None
        required_name: str
        dynamic: int = Field(default_factory=forbidden_factory)
        bootstrap_password: str = "static-secret"
        database_url: str = "postgresql://user:secret@host/db"
        nested: dict = {"password": "nested-secret", "port": 80}

    monkeypatch.setitem(
        sys.modules, "gpustack.config.config", SimpleNamespace(Config=Metadata)
    )
    return root


@pytest.mark.asyncio
@pytest.mark.parametrize("query", ["port", "--port", "GPUSTACK_PORT"])
async def test_config_fields_are_static_and_rank_exact_matches(package, query):
    result = await source.lookup_runtime_config(query)
    row = result["items"][0]
    assert row["name"] == "port"
    assert row["default"] == 1234
    assert row["required"] is False
    assert row["constraints"] == {"ge": 1, "le": 65535}
    assert "int" in row["type"]
    assert row["cli_flag"] == "--port"
    assert row["env_var"] == "GPUSTACK_PORT"
    assert "Port to bind" in row["description"]
    assert "Listener socket" in row["description"]
    assert row["source"].startswith("gpustack/config/config.py:")


@pytest.mark.asyncio
async def test_config_required_literal_and_runtime_defaults(package):
    required = (await source.lookup_runtime_config("required_name"))["items"][0]
    assert required["required"] is True
    assert required["default"] is None
    mode = (await source.lookup_runtime_config("mode", kind="cli"))["items"][0]
    assert mode["constraints"]["choices"] == ["auto", "external"]
    assert mode["cli_flag"] == "--deployment-mode"
    assert "Select the deployment mode." in mode["description"]
    dynamic = (await source.lookup_runtime_config("dynamic"))["items"][0]
    assert dynamic["default"] == "<runtime default>"
    assert dynamic["required"] is False
    inherited = (await source.lookup_runtime_config("cache_dir"))["items"][0]
    assert inherited["source"].startswith("gpustack/schemas/config.py:")


@pytest.mark.asyncio
async def test_env_constants_comments_and_static_expressions(package, monkeypatch):
    monkeypatch.setenv("GPUSTACK_DB_POOL_SIZE", "999999")
    monkeypatch.setenv("GPUSTACK_API_TOKEN", "live-secret-must-not-appear")
    result = await source.lookup_runtime_config("GPUSTACK_INSECURE_TLS", kind="env")
    row = result["items"][0]
    assert row["module_variable"] == "INSECURE_TLS"
    assert row["default"] == "false"
    assert "trusted private networks" in row["description"]
    pool = (await source.lookup_runtime_config("database connections", kind="env"))[
        "items"
    ][0]
    assert pool["name"] == "GPUSTACK_DB_POOL_SIZE"
    assert pool["default"] == 30
    window = (await source.lookup_runtime_config("GPUSTACK_WINDOW"))["items"][0]
    assert window["default"] == "8 * 3600"
    assert (await source.lookup_runtime_config("OTHER_APPLICATION_SETTING"))[
        "items"
    ] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query", ["bootstrap_password", "database_url", "GPUSTACK_API_TOKEN", "nested"]
)
async def test_defaults_are_redacted(package, query):
    result = await source.lookup_runtime_config(query)
    encoded = json.dumps(result)
    assert "static-secret" not in encoded
    assert "static-env-secret" not in encoded
    assert "nested-secret" not in encoded
    assert "user:secret" not in encoded
    assert "[redacted]" in encoded


@pytest.mark.asyncio
async def test_no_environment_reads_config_instances_or_cli_execution(
    package, monkeypatch
):
    def forbidden(*args, **kwargs):
        pytest.fail("Live configuration must not be accessed")

    monkeypatch.setattr(source.os, "getenv", forbidden)
    assert (await source.lookup_runtime_config("port"))["items"]
    source._INDEX_TASKS.pop("config")
    monkeypatch.delitem(sys.modules, "gpustack.config.config")
    assert (await source.lookup_runtime_config("port"))["items"][0]["default"] == 1234
    assert "gpustack.config.config" not in sys.modules


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", [None, "all", "config", "env", "cli"])
async def test_config_kinds_and_limits(package, kind):
    result = await source.lookup_runtime_config("port", kind=kind, limit=1)
    assert result["kind"] == (kind or "all")
    assert len(result["items"]) <= 1
    if kind in ("config", "env"):
        assert all(row["kind"] == kind for row in result["items"])
    if kind == "cli":
        assert all(row["cli_flag"] for row in result["items"])
    assert result["truncated"] == (result["total_matches"] > 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "location",
    [
        "gpustack/policies/filter.py:{line}",
        "policies/filter.py:{line}",
        "/usr/local/lib/python3.11/dist-packages/gpustack/policies/filter.py:{line}",
        "/opt/python/site-packages/gpustack/policies/filter.py:{line}",
        "gpustack.policies.filter:GPUMatchingFilter.filter",
        "policies/filter.py:filter",
    ],
)
async def test_location_formats_extract_tightest_function(package, location):
    result = await source.inspect_gpustack_source(
        mode="location", location=location.format(line=_line("Failed to schedule {"))
    )
    assert result["available"] is True
    row = result["items"][0]
    assert row["symbol"] == "GPUMatchingFilter.filter"
    assert "async def filter" in row["snippet"]
    assert "def other" not in row["snippet"]
    assert row["file"] == "gpustack/policies/filter.py"
    assert str(package) not in json.dumps(result)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "target, expected",
    [
        ("GPUMatchingFilter", "GPUMatchingFilter"),
        (str(_line('label =')), "GPUMatchingFilter"),
        ("outer.inner", "outer.inner"),
        (str(_line('Nested execution')), "outer.inner"),
        (str(_line('NIXL_SIDE_CHANNEL_ENV')), "<module>"),
        ("decorated", "decorated"),
    ],
)
async def test_class_nested_module_and_decorated_scopes(package, target, expected):
    result = await source.inspect_gpustack_source(
        mode="location", location=f"{package}/policies/filter.py:{target}"
    )
    assert result["items"][0]["symbol"] == expected
    if target == "decorated":
        assert "@decorate" in result["items"][0]["snippet"]


@pytest.mark.asyncio
async def test_long_function_centers_line_window(package):
    _write(
        package,
        "utils/long.py",
        "def long_function():\n"
        + "".join(f"    value = {number}\n" for number in range(100)),
    )
    result = await source.inspect_gpustack_source(
        mode="location", location="utils/long.py:50", max_lines=5
    )
    lines = result["items"][0]["snippet"].splitlines()
    assert len(lines) == 5
    assert lines[0].startswith("48:")
    assert lines[-1].startswith("52:")
    assert result["truncated"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "location",
    [
        "../config/config.py:1",
        "policies/../config/config.py:1",
        "/tmp/private.py:1",
        "/tmp/gpustack/policies/filter.py:1",
        "gpustack/server/assistant.py:1",
        "cmd/start.py:1",
        "policies/filter.txt:1",
        "policies/filter.py",
        "policies/filter.py:0",
        "policies/filter.py:10000",
        "policies/filter.py:missing",
        "policies/missing.py:1",
        "policies/filter.py\x00:1",
        "policies\\filter.py:1",
        "policies/%2e%2e/config/config.py:1",
        "gpustack..policies.filter:1",
    ],
)
async def test_invalid_paths_return_clean_errors(package, location):
    result = await source.inspect_gpustack_source(mode="location", location=location)
    assert result["available"] is False
    assert "error" in result
    assert str(package) not in json.dumps(result)
    assert "/tmp/" not in json.dumps(result)


@pytest.mark.asyncio
async def test_escape_symlinks_and_nonallowlisted_targets_are_never_read(
    package, tmp_path, monkeypatch
):
    outside = _write(tmp_path, "private.py", 'raise ValueError("outside-secret")')
    (package / "policies/escape.py").symlink_to(outside)
    (package / "policies/cli.py").symlink_to(package / "cmd/start.py")
    (package / "gateway").symlink_to(tmp_path, target_is_directory=True)
    (package / "source_error_index.json").symlink_to(outside)
    open_source = source.tokenize.open

    def guarded_open(path):
        assert Path(path).is_relative_to(package)
        assert Path(path).name != "start.py"
        return open_source(path)

    monkeypatch.setattr(source.tokenize, "open", guarded_open)
    for name in ("escape", "cli"):
        result = await source.inspect_gpustack_source(
            mode="location", location=f"policies/{name}.py:1"
        )
        assert result["available"] is False
    result = await source.inspect_gpustack_source(error_text="outside-secret")
    assert result["items"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message, template",
    [
        ("Failed to schedule my-model: no GPU", "Failed to schedule <expr>: <expr>"),
        ("Cannot recover instance: crashed", "Cannot recover instance: <expr>"),
        ("Worker heartbeat is overdue", "Worker heartbeat is overdue"),
        ("Container start failed: 'reason'", "Container start failed: <expr>"),
        ("Disk capacity exhausted", "Disk capacity exhausted"),
        ("Image download failed for model", "Image download failed for <expr>"),
        ("Model initialization rejected", "Model initialization rejected"),
        ("Invalid GPU selection", "Invalid GPU selection"),
        ("Worker registration denied", "Worker registration denied"),
    ],
)
async def test_error_templates_and_specificity(package, message, template):
    result = await source.inspect_gpustack_source(error_text=message, limit=2)
    row = result["items"][0]
    assert row["template"] == template
    assert row["score"] > 0
    assert row["snippet"]
    assert all("snippet" not in other for other in result["items"][1:])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "keyword, symbol",
    [
        ("GPUMatchingFilter", "GPUMatchingFilter"),
        ("--gpu-memory-utilization", "GPUMatchingFilter.filter"),
        ("device selection", "GPUMatchingFilter.filter"),
        ("NIXL_SIDE_CHANNEL_ENV", "<module>"),
        ("recover", "recover"),
    ],
)
async def test_keyword_symbols_docstrings_and_technical_literals(
    package, keyword, symbol
):
    result = await source.inspect_gpustack_source(mode="keyword", keyword=keyword)
    assert result["items"][0]["symbol"] == symbol
    assert all(row["snippet"] for row in result["items"])
    assert len(result["items"]) <= 3


@pytest.mark.asyncio
async def test_no_matches_are_distinct_from_unavailable_source(package):
    result = await source.inspect_gpustack_source(error_text="xyzzynotpresent")
    assert result == {
        "available": True,
        "mode": "error_text",
        "total_matches": 0,
        "items": [],
        "truncated": False,
    }


@pytest.mark.asyncio
async def test_prebuilt_error_index_is_validated(package):
    rows = [
        {
            "file": "gpustack/policies/filter.py",
            "line": _line("Invalid GPU selection"),
            "template": "Prebuilt error <expr>",
            "symbol": "untrusted-symbol",
        },
        {"file": "/tmp/private.py", "line": 1, "template": "forbidden"},
        {"file": "gpustack/policies/filter.py", "line": -1, "template": "forbidden"},
        {"file": "gpustack/policies/filter.py", "line": 1, "template": {}},
        [],
    ]
    _write(
        package, "source_error_index.json", json.dumps({"version": 1, "errors": rows})
    )
    result = await source.inspect_gpustack_source(error_text="Prebuilt error 123")
    assert result["items"][0]["template"] == "Prebuilt error <expr>"
    assert result["items"][0]["symbol"] == "recover"
    assert (await source.inspect_gpustack_source(error_text="forbidden"))["items"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload", ["{broken", "[]", '{"version": 999}', '{"version": 1, "errors": {}}']
)
async def test_invalid_prebuilt_index_falls_back_to_source(package, payload):
    _write(package, "source_error_index.json", payload)
    result = await source.inspect_gpustack_source(error_text="Invalid GPU selection")
    assert result["items"][0]["template"] == "Invalid GPU selection"


@pytest.mark.asyncio
@pytest.mark.parametrize("budget", [128, 256, 512, 1024])
async def test_response_byte_and_line_limits(package, budget):
    _write(
        package,
        "utils/unicode.py",
        'def unicode_error():\n    raise ValueError("调度失败" * 100)\n',
    )
    results = [
        await source.lookup_runtime_config("port " + "配置" * 100, max_bytes=budget),
        await source.inspect_gpustack_source(
            mode="location",
            location="policies/filter.py:1",
            max_bytes=budget,
            max_lines=5,
        ),
        await source.inspect_gpustack_source(
            error_text="Failed", max_bytes=budget, max_lines=3
        ),
        await source.inspect_gpustack_source(
            mode="keyword", keyword="GPU", max_bytes=budget, max_lines=3
        ),
    ]
    for result in results:
        assert len(json.dumps(result).encode("utf-8")) <= budget
        assert len(json.dumps(result, ensure_ascii=False).encode("utf-8")) <= budget
        assert result["truncated"] is True
        assert all(
            len(row.get("snippet", "").splitlines()) <= 5 for row in result["items"]
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "function, arguments",
    [
        (source.lookup_runtime_config, {"query": ""}),
        (source.lookup_runtime_config, {"query": None}),
        (source.lookup_runtime_config, {"query": "x", "kind": "invalid"}),
        (source.lookup_runtime_config, {"query": "x", "limit": 0}),
        (source.lookup_runtime_config, {"query": "x", "max_bytes": 12}),
        (source.lookup_runtime_config, {"query": "x", "max_bytes": "4096"}),
        (source.inspect_gpustack_source, {"mode": "invalid"}),
        (source.inspect_gpustack_source, {"mode": "location"}),
        (source.inspect_gpustack_source, {"mode": "keyword", "keyword": ""}),
        (source.inspect_gpustack_source, {"error_text": None}),
        (source.inspect_gpustack_source, {"error_text": "x", "max_lines": 0}),
    ],
)
async def test_invalid_inputs_do_not_initialize_indexes(
    monkeypatch, function, arguments
):
    def forbidden():
        pytest.fail("Invalid requests must not build indexes")

    monkeypatch.setattr(source, "_build_catalog", forbidden)
    monkeypatch.setattr(source, "_build_source_index", forbidden)
    result = await function(**arguments)
    assert result["available"] is False
    assert result["error"]


@pytest.mark.asyncio
async def test_all_io_ast_and_tokenization_run_off_event_loop(package, monkeypatch):
    event_thread = threading.get_ident()
    called = set()

    def wrap(original, name):
        def checked(*args, **kwargs):
            assert threading.get_ident() != event_thread, name
            called.add(name)
            return original(*args, **kwargs)

        return checked

    for owner, name in [
        (source, "_package_root"),
        (source.ast, "parse"),
        (source.tokenize, "open"),
        (source.tokenize, "generate_tokens"),
        (source.os, "walk"),
        (Path, "resolve"),
        (Path, "read_text"),
    ]:
        monkeypatch.setattr(owner, name, wrap(getattr(owner, name), name))
    await source.lookup_runtime_config("port")
    await source.inspect_gpustack_source(error_text="Failed to schedule test: none")
    assert called == {
        "_package_root",
        "parse",
        "open",
        "generate_tokens",
        "walk",
        "resolve",
        "read_text",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "builder, function, arguments",
    [
        ("_build_catalog", source.lookup_runtime_config, {"query": "port"}),
        (
            "_build_source_index",
            source.inspect_gpustack_source,
            {"error_text": "Invalid GPU selection"},
        ),
    ],
)
async def test_concurrent_build_is_single_and_event_loop_keeps_running(
    package, monkeypatch, builder, function, arguments
):
    entered = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    original = getattr(source, builder)
    count = 0

    def blocked_builder():
        nonlocal count
        count += 1
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(timeout=2)
        return original()

    monkeypatch.setattr(source, builder, blocked_builder)
    requests = [asyncio.create_task(function(**arguments)) for _ in range(12)]
    try:
        await asyncio.wait_for(entered.wait(), timeout=1)
        await asyncio.sleep(0)
        assert not any(request.done() for request in requests)
    finally:
        release.set()
    results = await asyncio.gather(*requests)
    assert count == 1
    assert all(result == results[0] for result in results)

    def forbidden(*args, **kwargs):
        pytest.fail("Cached queries must not access files or rebuild indexes")

    monkeypatch.setattr(source, "run_in_threadpool", forbidden)
    monkeypatch.setattr(source, "_package_root", forbidden)
    monkeypatch.setattr(source.ast, "parse", forbidden)
    monkeypatch.setattr(source.tokenize, "open", forbidden)
    assert await function(**arguments) == results[0]


@pytest.mark.asyncio
async def test_transient_index_failure_can_be_retried(package, monkeypatch):
    build = source._build_catalog
    attempts = 0

    def transient_failure():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError("Temporary read failure")
        return build()

    monkeypatch.setattr(source, "_build_catalog", transient_failure)
    assert not (await source.lookup_runtime_config("port"))["available"]
    assert (await source.lookup_runtime_config("port"))["items"]
    assert (await source.lookup_runtime_config("port"))["items"]
    assert attempts == 2


@pytest.mark.asyncio
async def test_bad_python_file_is_skipped_and_empty_installation_is_unavailable(
    package, monkeypatch, tmp_path
):
    _write(package, "utils/broken.py", "def syntax error")
    assert (await source.inspect_gpustack_source(error_text="Invalid GPU selection"))[
        "items"
    ]
    source._INDEX_TASKS.pop("source")
    monkeypatch.setattr(
        source.gpustack, "__file__", str(tmp_path / "missing/__init__.py")
    )
    assert (await source.inspect_gpustack_source(error_text="anything"))[
        "available"
    ] is False
    assert (await source.lookup_runtime_config("port"))["available"] is False


@pytest.mark.asyncio
async def test_installed_config_and_source_smoke():
    config = await source.lookup_runtime_config("--worker-port", kind="cli")
    assert config["items"][0]["name"] == "worker_port"
    assert config["items"][0]["default"] == 10150
    env = await source.lookup_runtime_config("GPUSTACK_DB_POOL_SIZE", kind="env")
    assert env["items"][0]["default"] == 30
    result = await source.inspect_gpustack_source(
        mode="location",
        location="gpustack.policies.worker_filters.gpu_matching_filter:GPUMatchingFilter",
    )
    assert result["available"] is True
    assert result["items"][0]["symbol"] == "GPUMatchingFilter"


@pytest.mark.asyncio
async def test_response_mutation_cannot_change_cached_defaults(package):
    result = await source.lookup_runtime_config("nested")
    result["items"][0]["default"]["port"] = 9999
    again = await source.lookup_runtime_config("nested")
    assert again["items"][0]["default"]["port"] == 80


@pytest.mark.asyncio
async def test_symbolic_env_inside_function_is_not_executed(package):
    with (package / "envs/__init__.py").open("a", encoding="utf-8") as stream:
        stream.write(
            '\ndef late_value():\n    return os.getenv("GPUSTACK_LATE_VALUE", "static")\n'
        )
    result = await source.lookup_runtime_config("GPUSTACK_LATE_VALUE", kind="env")
    assert result["items"][0]["name"] == "GPUSTACK_LATE_VALUE"
    assert result["items"][0]["default"] == "static"


@pytest.mark.asyncio
async def test_cancellation_does_not_duplicate_source_build(package, monkeypatch):
    entered = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    original = source._build_source_index
    count = 0

    def blocked_builder():
        nonlocal count
        count += 1
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(timeout=2)
        return original()

    monkeypatch.setattr(source, "_build_source_index", blocked_builder)
    first = asyncio.create_task(
        source.inspect_gpustack_source(error_text="Invalid GPU selection")
    )
    try:
        await asyncio.wait_for(entered.wait(), timeout=1)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        second = asyncio.create_task(
            source.inspect_gpustack_source(error_text="Invalid GPU selection")
        )
        await asyncio.sleep(0)
    finally:
        release.set()
    result = await second
    assert result["items"]
    assert count == 1


@pytest.mark.asyncio
async def test_literal_constraints_without_loaded_config(package, monkeypatch):
    monkeypatch.delitem(sys.modules, "gpustack.config.config")
    row = (await source.lookup_runtime_config("mode"))["items"][0]
    assert row["constraints"]["choices"] == ["auto", "external"]


@pytest.mark.asyncio
async def test_cli_alias_and_environment_mapping(package):
    with (package / "cmd/start.py").open("a", encoding="utf-8") as stream:
        stream.write(
            'parser.add_argument("--other-port", "--listener-port", dest="port", '
            'default=os.getenv("CUSTOM_PORT"), help="Custom listener.")\n'
        )
    result = await source.lookup_runtime_config("--listener-port", kind="cli")
    assert result["items"][0]["name"] == "port"
    assert result["items"][0]["env_var"] == "CUSTOM_PORT"


@pytest.mark.asyncio
async def test_installed_numeric_constraint_values_and_token_lifetime():
    row = (await source.lookup_runtime_config("jwt_token_expire_minutes"))["items"][0]
    assert isinstance(row["default"], int)
    assert row["constraints"]["le"] == 365 * 24 * 60


@pytest.mark.asyncio
async def test_symlink_loop_is_unavailable_without_host_path(package):
    (package / "policies/loop.py").symlink_to(package / "policies/loop.py")
    (package / "gateway").symlink_to(package / "gateway")
    result = await source.inspect_gpustack_source(
        mode="location", location="policies/loop.py:1"
    )
    assert result["available"] is False
    assert str(package) not in json.dumps(result)


@pytest.mark.asyncio
async def test_byte_truncation_keeps_target_line(package):
    lines = ["def lengthy():"] + ["    " + "# padding " * 12 for _ in range(100)]
    lines[50] = '    raise ValueError("Target failure")'
    _write(package, "utils/lengthy.py", "\n".join(lines))
    result = await source.inspect_gpustack_source(
        error_text="Target failure", max_bytes=512
    )
    assert "51:     raise ValueError" in result["items"][0]["snippet"]
    assert len(json.dumps(result).encode("utf-8")) <= 512


@pytest.mark.asyncio
async def test_source_snippets_omit_secret_defaults(package):
    result = await source.inspect_gpustack_source(
        mode="location", location="config/config.py:Config"
    )
    snippet = result["items"][0]["snippet"]
    assert "static-secret" not in snippet
    assert "nested-secret" not in snippet
    assert "user:secret" not in snippet
    assert "[redacted]" in snippet


@pytest.mark.asyncio
async def test_allowlisted_single_module_controllers_is_indexed_while_siblings_stay_denied():
    located = await source.inspect_gpustack_source(
        mode="location", location="gpustack/server/controllers.py:1"
    )
    assert located["available"] is True
    assert located["items"][0]["file"] == "gpustack/server/controllers.py"

    matched = await source.inspect_gpustack_source(
        mode="keyword", keyword="ModelController"
    )
    assert matched["available"] is True
    assert any(
        item["file"] == "gpustack/server/controllers.py" for item in matched["items"]
    )

    denied = await source.inspect_gpustack_source(
        mode="location", location="gpustack/server/db.py:1"
    )
    assert denied["available"] is False

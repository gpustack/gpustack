import gzip
import importlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
import pytest_asyncio
import yaml
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.catalog_source import (
    CatalogModelEntry,
    CatalogSource,
    normalize_catalog_yaml,
    reconcile_catalog,
)
from gpustack.schemas.custom_recipes import CustomRecipe
from gpustack.schemas.inference_backend_source import (
    InferenceBackendSource,
    normalize_backend_yaml,
)
from gpustack.schemas.role_images import active_role_images
from gpustack.schemas.router_source import (
    RouterImageSource,
    RouterOverrideEntry,
    reconcile_router_overrides,
    role_images_from_router_json,
)
from gpustack.schemas.runner_source import (
    InferenceRunnerSource,
    RunnerOverrideEntry,
)
from gpustack.server import catalog
from gpustack.server.catalog_recipes import catalog_source_contents
from gpustack.server.sources import probe
from gpustack.server.sources import routes as sources_routes
from gpustack.schemas.source import SourceContent, SourceTypeEnum
from gpustack.server.sources.core import OFFICIAL_SOURCE_NAME, sha256_of
from gpustack.server.sources.probe import OFFICIAL_DEFAULT_HOURS, refresh_sources

_REAL_ASYNC_CLIENT = httpx.AsyncClient

# Files the OFFICIAL kinds read from the mirror (catalog is monkeypatched to this
# variant, the others are fixed on the descriptor).
_CATALOG_FILE = "model-catalog.yaml"
_BACKEND_FILE = "community-inference-backends.yaml"
_RUNNER_FILE = "runner.py.json"
_ROUTER_FILE = "router.py.json"

# Stands in for the real mirror, so the tests don't ride on its URL. The path
# segment is deliberately not the real one (a mirror of your own may live at any
# path), and the trailing slash is deliberate too (a configured URL often has one).
_MIRROR_URL = "https://mirror.example.com/mirrored/"
_INDEX_URL = "https://mirror.example.com/mirrored/index.yaml"

_T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
_HOUR = timedelta(hours=1)


def _catalog(*names, source="huggingface") -> str:
    key = "huggingface_repo_id" if source == "huggingface" else "model_scope_model_id"
    return yaml.safe_dump(
        {
            "model_sets": [
                {
                    "name": name,
                    "specs": [
                        {
                            "source": source,
                            key: f"org/{name}",
                            "mode": "standard",
                        }
                    ],
                }
                for name in names
            ]
        }
    )


def _backends(version="v1") -> str:
    # Not a built-in engine name: those are reserved, so a community document
    # naming one is rejected outright.
    return yaml.safe_dump(
        [
            {
                "backend_name": "llama.cpp",
                "version_configs": {version: {"image_name": "img"}},
            }
        ]
    )


def _runners(*versions) -> str:
    return json.dumps(
        [
            {
                "backend": "cuda",
                "service": "vllm",
                "service_version": version,
                "platform": "linux/amd64",
                "docker_image": f"img:{version}",
            }
            for version in versions
        ]
    )


def _router_entry(version: str) -> dict:
    return {
        "service": "vllm-router",
        "service_version": version,
        "variant": "",
        "platform": "linux/amd64",
        "docker_image": f"vllm/vllm-router:v{version}",
        "image_manifest_digest": "sha256:" + "a" * 64,
        "role_image": {
            "programs": [
                {
                    "name": "vLLM Router",
                    "version": version,
                    "entrypoint": ["vllm-router"],
                }
            ],
        },
    }


class FakeMirror:
    """A stand-in for the official content mirror: ``index.yaml`` publishes a ref
    and a sha256 per file, and every other path serves a file by name. The
    published sha256 drives the download decision; the file bytes drive whether a
    download is then written. Requests are counted so a no-op round can be
    asserted to download nothing.

    ``refs`` is keyed by source repo purely for convenience (one assignment moves
    every file published from it); ``pinned`` holds the files published off
    ``main`` instead, which is what the index reports per file.
    """

    def __init__(self):
        self.refs = {"gpustack/gpustack": "v1", "gpustack/runner": "v1"}
        self.repos = {
            _CATALOG_FILE: "gpustack/gpustack",
            _BACKEND_FILE: "gpustack/gpustack",
            _RUNNER_FILE: "gpustack/runner",
        }
        self.files = {
            _CATALOG_FILE: _catalog("Official"),
            _BACKEND_FILE: _backends(),
            _RUNNER_FILE: _runners("0.12.0"),
        }
        # Files whose published sha256 is made to disagree with what is served,
        # standing in for a mirror caught mid-sync.
        self.mid_sync = set()
        # file name → the commit it is pinned to on main.
        self.pinned = {}
        self.index_requests = []
        self.file_requests = []

    def _index(self) -> str:
        return yaml.safe_dump(
            {
                "version": 1,
                "files": {
                    name: {
                        "ref": self.pinned.get(name) or self.refs[repo],
                        "ref_kind": "main" if name in self.pinned else "release",
                        "sha256": (
                            "0" * 64
                            if name in self.mid_sync
                            else sha256_of(self.files[name])
                        ),
                    }
                    for name, repo in self.repos.items()
                },
            }
        )

    def handle(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        name = url.rsplit("/", 1)[-1]
        if name == "index.yaml":
            # The whole URL, so a mis-assembled one (a doubled slash) is visible.
            self.index_requests.append(url)
            return httpx.Response(200, text=self._index())
        self.file_requests.append(name)
        text = self.files.get(name)
        return (
            httpx.Response(200, text=text) if text is not None else httpx.Response(404)
        )


def _forget_process_memos():
    for state in (probe._applied_ref, probe._last_refresh_attempt):
        state.clear()
    probe._revalidated_since_start = False
    # The resolved catalog variant is memoized for the life of the process, and
    # resolving it costs two real HTTP probes. Anything that touched the OFFICIAL
    # catalog path earlier in the session — a routes test, say — leaves that memo
    # primed off the network this machine happened to have, which the ``mirror``
    # fixture's stand-in then cannot displace. Drop it too, so the stand-in is
    # what answers and no round rides on reachability.
    probe._packaged_catalog_filename.cache_clear()


@pytest.fixture(autouse=True)
def forget_refresh_state():
    """The applied-ref memo, the due tracker, the "revalidated yet" flag and the
    resolved catalog variant stand in for a process lifetime; no test may inherit
    another's."""
    _forget_process_memos()
    yield
    _forget_process_memos()


@pytest.fixture(autouse=True)
def release_build(monkeypatch):
    """This tree is versioned as a development build; the defaults these tests
    describe are a release's, and the development ones are pinned where tested."""
    monkeypatch.setattr(probe, "is_dev_version", lambda: False)


@pytest.fixture
def bootstrap_env():
    """Set a source environment variable to a raw value (``None``
    unsets it) and re-parse ``envs``, restored for the next test.

    Its own context, so restoring the variable before the final re-parse does
    not reach the patches every other fixture in this module owns."""

    with pytest.MonkeyPatch.context() as mp:

        def set_raw(raw, name="GPUSTACK_BOOTSTRAP_WITH_EMBEDDED_SOURCES"):
            if raw is None:
                mp.delenv(name, raising=False)
            else:
                mp.setenv(name, raw)
            importlib.reload(probe.envs)

        yield set_raw
    importlib.reload(probe.envs)


@pytest.fixture
def mirror(monkeypatch):
    """Route every OFFICIAL request to a fake mirror, and pin the catalog variant
    so it never does a real network probe."""
    fake = FakeMirror()

    def make_client(**kwargs):
        return _REAL_ASYNC_CLIENT(transport=httpx.MockTransport(fake.handle), **kwargs)

    async def resolve_nothing(request: httpx.Request) -> None:
        pass

    monkeypatch.setattr(probe, "OTA_SERVER_URL", _MIRROR_URL)
    monkeypatch.setattr(probe.httpx, "AsyncClient", make_client)
    monkeypatch.setattr(probe, "reject_a_forbidden_address", resolve_nothing)
    monkeypatch.setattr(
        probe, "get_builtin_model_catalog_file", lambda: "model-catalog.yaml"
    )
    return fake


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source, expected",
    [
        ("huggingface", "model-catalog.yaml"),
        (" ModelScope ", "model-catalog-modelscope.yaml"),
        ("model_scope", "model-catalog-modelscope.yaml"),
    ],
)
async def test_catalog_source_selects_packaged_and_official_files_without_probes(
    monkeypatch, bootstrap_env, source, expected
):
    bootstrap_env(source, "GPUSTACK_MODEL_CATALOG_SOURCE")
    check = Mock(return_value=False)
    monkeypatch.setattr(catalog, "can_access", check)
    path = Path(catalog.get_builtin_model_catalog_file())
    assert path.is_file() and path.name == expected
    kind = next(kind for kind in probe.OFFICIAL_KINDS if kind.name == "catalog")
    assert await probe.official_filename(kind) == expected
    check.assert_not_called()


@pytest.mark.parametrize(
    "source, reachable, expected",
    [
        ("auto", [True], "model-catalog.yaml"),
        ("", [False, True], "model-catalog-modelscope.yaml"),
        (None, [False, False], "model-catalog.yaml"),
        ("invalid", [False, True], "model-catalog-modelscope.yaml"),
    ],
)
def test_automatic_catalog_source(
    monkeypatch, bootstrap_env, caplog, source, reachable, expected
):
    bootstrap_env(source, "GPUSTACK_MODEL_CATALOG_SOURCE")
    check = Mock(side_effect=reachable)
    monkeypatch.setattr(catalog, "can_access", check)
    assert Path(catalog.get_builtin_model_catalog_file()).name == expected
    assert check.call_count == len(reachable)
    assert ("GPUSTACK_MODEL_CATALOG_SOURCE" in caplog.text) == (source == "invalid")


def test_explicit_catalog_file_takes_precedence(bootstrap_env, tmp_path):
    bootstrap_env("modelscope", "GPUSTACK_MODEL_CATALOG_SOURCE")
    path = tmp_path / "catalog.yaml"
    path.write_text(_catalog("custom"))
    assert catalog.read_builtin_catalog_text(str(path)) == path.read_text()


@pytest_asyncio.fixture
async def session():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(
            SQLModel.metadata.create_all,
            tables=[
                CatalogSource.__table__,
                CatalogModelEntry.__table__,
                CustomRecipe.__table__,
                InferenceBackendSource.__table__,
                InferenceRunnerSource.__table__,
                RunnerOverrideEntry.__table__,
                RouterImageSource.__table__,
                RouterOverrideEntry.__table__,
            ],
        )
    async with AsyncSession(engine, expire_on_commit=False) as open_session:
        yield open_session
    await engine.dispose()


async def _official(session, source_cls):
    return await source_cls.one_by_field(session, "name", OFFICIAL_SOURCE_NAME)


def _kind(name):
    return next(kind for kind in probe.OFFICIAL_KINDS if kind.name == name)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "initial, selected",
    [("huggingface", "model_scope"), ("model_scope", "huggingface")],
)
async def test_cached_official_catalog_respects_a_hub_switch(
    session, mirror, monkeypatch, bootstrap_env, initial, selected
):
    async def served():
        contents = await catalog_source_contents(await CatalogSource.all(session))
        await reconcile_catalog(session, contents)
        (card,) = await catalog.get_model_sets(session)
        (spec,) = await catalog.get_model_set_specs(session, card.id)
        return card.source_type, spec.source

    monkeypatch.setattr(
        probe, "get_builtin_model_catalog_file", catalog.get_builtin_model_catalog_file
    )
    bootstrap_env(initial, "GPUSTACK_MODEL_CATALOG_SOURCE")
    filename = Path(catalog.get_builtin_model_catalog_file()).name
    mirror.repos.pop(_CATALOG_FILE)
    mirror.repos[filename] = "gpustack/gpustack"
    mirror.files[filename] = _catalog("Model", source=initial)
    await refresh_sources(session, now=_T0)
    assert await served() == (SourceTypeEnum.OFFICIAL, initial)
    official = await _official(session, CatalogSource)
    await official.update(session, {"auto_update_hours": 3})
    cached = official.content

    # The leader restarts with a new packaged catalog before the mirror has it.
    _forget_process_memos()
    bootstrap_env(selected, "GPUSTACK_MODEL_CATALOG_SOURCE")
    await CatalogSource.create(
        session,
        CatalogSource(
            name="builtin",
            source_type=SourceTypeEnum.BUILTIN,
            content=normalize_catalog_yaml(_catalog("Model", source=selected)),
        ),
    )
    result = await refresh_sources(session, now=_T0 + _HOUR)
    assert "catalog" in result.errors
    assert await served() == (SourceTypeEnum.BUILTIN, selected)
    assert official.enabled and official.auto_update_hours == 3
    assert official.content == cached

    filename = Path(catalog.get_builtin_model_catalog_file()).name
    mirror.repos[filename] = "gpustack/gpustack"
    mirror.files[filename] = _catalog("Updated", source=selected)
    result = await refresh_sources(session, now=_T0 + 4 * _HOUR)
    assert result.changed["catalog"]
    assert await served() == (SourceTypeEnum.OFFICIAL, selected)


@pytest.mark.asyncio
async def test_only_an_explicit_hub_filters_the_platform_layer(bootstrap_env):
    builtin = CatalogSource(
        name="builtin",
        source_type=SourceTypeEnum.BUILTIN,
        enabled=False,
        content=normalize_catalog_yaml(_catalog("B", source="model_scope")),
    )
    official = CatalogSource(
        name="official",
        source_type=SourceTypeEnum.OFFICIAL,
        enabled=False,
        content=normalize_catalog_yaml(_catalog("O")),
    )
    custom = CatalogSource(
        name="custom",
        source_type=SourceTypeEnum.FILE,
        content=normalize_catalog_yaml(
            "include_platform_entries: true\n" + _catalog("C")
        ),
    )

    async def merged(source):
        bootstrap_env(source, "GPUSTACK_MODEL_CATALOG_SOURCE")
        layers = await catalog_source_contents([builtin, official, custom])
        return [layer.name for layer in layers]

    assert await merged("auto") == ["official", "custom"]
    assert await merged("modelscope") == ["builtin", "custom"]
    assert await merged("huggingface") == ["official", "custom"]


@pytest.mark.asyncio
async def test_router_document_refreshes_independently_from_runner(session, mirror):
    mirror.repos[_ROUTER_FILE] = "gpustack/runner"
    mirror.files[_ROUTER_FILE] = json.dumps([_router_entry("0.1.17")])

    result = await refresh_sources(session, now=_T0)
    assert result.changed["built-in-backend"] is True
    assert result.changed["router"] is True
    assert result.errors == {}

    stored = await _official(session, RouterImageSource)
    assert stored is not None
    await reconcile_router_overrides(
        session, [SourceContent(stored.name, stored.source_type, stored.content)]
    )
    catalog = await active_role_images(session)
    selection = catalog.select("vLLM Router", version="0.1.17")
    assert selection is not None
    assert selection.image.platform == "linux/amd64"
    assert selection.image.image == "vllm/vllm-router:v0.1.17"

    # A custom built-in-backend source masks runner only, NOT official router.
    await InferenceRunnerSource.create(
        session,
        InferenceRunnerSource(
            name="custom",
            source_type=SourceTypeEnum.URL,
            url="https://intranet.example.com/runner.py.json",
            content=_runners("0.15.0"),
            enabled=True,
        ),
    )
    mirror.file_requests.clear()
    mirror.files[_ROUTER_FILE] = json.dumps([_router_entry("0.1.18")])
    result = await refresh_sources(session, now=_T0 + 13 * _HOUR)
    assert "built-in-backend" not in result.changed
    assert result.changed["router"] is True
    assert mirror.file_requests == [_ROUTER_FILE]

    mirror.file_requests.clear()
    result = await refresh_sources(session, now=_T0 + 26 * _HOUR)
    assert result.changed["router"] is False
    assert mirror.file_requests == []


@pytest.mark.asyncio
async def test_optional_router_absent_from_older_ota_mirror_skips_cleanly(
    session, mirror
):
    """An older self-hosted OTA mirror whose index.yaml does not list
    router.py.json must not fail the scheduled round, block runner.py.json, or
    leave an error on router; an explicit manual reload reports the absence."""
    assert _ROUTER_FILE not in mirror.repos

    result = await refresh_sources(session, now=_T0)
    assert result.errors == {}
    assert result.changed == {
        "catalog": True,
        "community-backend": True,
        "built-in-backend": True,
    }
    assert "router" not in result.refs
    assert _ROUTER_FILE not in mirror.file_requests

    router_official = await _official(session, RouterImageSource)
    assert router_official is not None
    assert router_official.content is None
    assert probe.applied_official_ref(_kind("router")) is None

    refresher = probe.SourceRefresher(ota_server_url=_MIRROR_URL)
    refresher.last_round = probe.RefreshRound(errors={"router": "stale error"})
    with pytest.raises(ValueError, match="does not publish router.py.json"):
        await refresher.refresh_kind_now(session, _kind("router"))
    assert "does not publish router.py.json" in refresher.last_round.errors["router"]


@pytest.mark.asyncio
async def test_unreadable_router_row_does_not_hold_back_valid_router_updates(
    session, mirror
):
    mirror.repos[_ROUTER_FILE] = "gpustack/runner"
    mirror.files[_ROUTER_FILE] = json.dumps([_router_entry("0.1.17")])
    await refresh_sources(session, now=_T0)
    stored = await _official(session, RouterImageSource)

    valid_new = _router_entry("0.1.18")
    malformed = dict(valid_new, image_manifest_digest="a" * 64)
    unknown_service = {
        "service": "future-router",
        "service_version": "1.0.0",
        "platform": "linux/amd64",
        "docker_image": "example/future-router:v1.0.0",
    }
    mirror.files[_ROUTER_FILE] = json.dumps(
        [_router_entry("0.1.17"), malformed, unknown_service]
    )
    result = await refresh_sources(session, now=_T0 + 13 * _HOUR)
    assert result.errors == {}
    assert {
        image.release for image in role_images_from_router_json(stored.content).images
    } == {"0.1.17"}
    previous = stored.content

    mirror.files[_ROUTER_FILE] = "[]"
    result = await refresh_sources(session, now=_T0 + 26 * _HOUR)
    assert "empty catalog" in result.errors["router"]
    assert stored.content == previous

    mirror.files[_ROUTER_FILE] = json.dumps([_router_entry("0.1.17"), valid_new])
    result = await refresh_sources(session, now=_T0 + 39 * _HOUR)
    assert result.errors == {}
    assert result.changed["router"] is True
    assert {
        image.release for image in role_images_from_router_json(stored.content).images
    } == {
        "0.1.17",
        "0.1.18",
    }


@pytest.mark.asyncio
async def test_a_round_applies_each_slot_then_returns_early_at_two_levels(
    session, mirror
):
    """One index fetch serves every kind. The two fast returns: a published
    checksum matching the stored one skips a kind with zero downloads — even when
    the release ref moved, since the decision is per file — and a document that
    normalizes to the stored text is downloaded and then not written.
    """
    catalog = yaml.safe_load(_catalog("Official"))
    catalog["model_sets"][0]["experimental"] = True
    document = yaml.safe_dump(catalog)
    mirror.files[_CATALOG_FILE] = document
    result = await refresh_sources(session, now=_T0)
    assert result.changed == {
        "catalog": True,
        "community-backend": True,
        "built-in-backend": True,
    }
    assert result.errors == {}
    # One index serves all three kinds, at the configured URL
    # (whose trailing slash must not double up).
    assert mirror.index_requests == [_INDEX_URL]
    assert len(mirror.file_requests) == 3

    stored = await _official(session, CatalogSource)
    assert stored.source_type == SourceTypeEnum.OFFICIAL
    assert stored.enabled is True
    assert stored.auto_update_hours == probe.OFFICIAL_DEFAULT_HOURS
    assert yaml.safe_load(stored.content)["model_sets"][0]["experimental"] is True
    assert stored.content == normalize_catalog_yaml(document)
    assert stored.remote_hash == sha256_of(document)
    first_updated_at = stored.updated_at

    # Level 1: nothing moved — the index is read, nothing is downloaded.
    mirror.index_requests.clear()
    mirror.file_requests.clear()
    result = await refresh_sources(session, now=_T0 + 13 * _HOUR)
    assert result.changed == {
        "catalog": False,
        "community-backend": False,
        "built-in-backend": False,
    }
    assert mirror.file_requests == []
    assert len(mirror.index_requests) == 1

    # A release that left these files alone still costs no download, and the
    # reported ref follows it.
    mirror.refs["gpustack/gpustack"] = "v2"
    result = await refresh_sources(session, now=_T0 + 26 * _HOUR)
    assert result.changed["catalog"] is False
    assert mirror.file_requests == []
    assert probe.applied_official_ref(_kind("catalog")).ref == "v2"

    # Level 2: the catalog moved (a comment) but normalizes to the same text — it
    # is downloaded and then not written.
    mirror.files[_CATALOG_FILE] = document + "\n# regenerated\n"
    result = await refresh_sources(session, now=_T0 + 39 * _HOUR)
    assert result.changed["catalog"] is False
    assert mirror.file_requests == [_CATALOG_FILE]
    stored = await _official(session, CatalogSource)
    assert stored.updated_at == first_updated_at
    assert stored.remote_hash == sha256_of(document)


@pytest.mark.asyncio
async def test_a_rejected_document_costs_its_own_kind_and_is_retried(session, mirror):
    """A kind is rejected either because its content is invalid, or because the
    document doesn't match the sha256 the index publishes — the index and
    the document are two fetches, so a mirror caught mid-sync can serve one the
    other doesn't describe, and storing it would make the reported ref lie about
    what is stored. Either way the stored content stays, the other kinds land, and
    the applied ref is not advanced, so the next due round re-reads and retries.
    """
    await refresh_sources(session, now=_T0)
    good_catalog = (await _official(session, CatalogSource)).content

    # A release whose catalog is invalid; its same-repo sibling still lands.
    mirror.refs["gpustack/gpustack"] = "v2"
    mirror.files[_CATALOG_FILE] = "model_sets: not-a-list"
    mirror.files[_BACKEND_FILE] = _backends("v2")
    result = await refresh_sources(session, now=_T0 + 13 * _HOUR)
    assert "catalog" in result.errors
    assert result.changed["community-backend"] is True
    assert (await _official(session, CatalogSource)).content == good_catalog
    assert probe.applied_official_ref(_kind("catalog")).ref == "v1"

    # The content is fixed, but the mirror is mid-sync and its index doesn't
    # describe what it serves — refused too.
    mirror.files[_CATALOG_FILE] = _catalog("Fixed")
    mirror.mid_sync.add(_CATALOG_FILE)
    result = await refresh_sources(session, now=_T0 + 26 * _HOUR)
    assert "sha256" in result.errors["catalog"]
    assert (await _official(session, CatalogSource)).content == good_catalog
    assert probe.applied_official_ref(_kind("catalog")).ref == "v1"

    # The mirror finishes syncing and the fixed document lands.
    mirror.mid_sync.clear()
    result = await refresh_sources(session, now=_T0 + 39 * _HOUR)
    assert result.errors == {}
    assert result.changed["catalog"] is True
    assert (await _official(session, CatalogSource)).content == normalize_catalog_yaml(
        _catalog("Fixed")
    )


@pytest.mark.asyncio
async def test_the_index_reports_which_line_each_document_came_from(session, mirror):
    """``ref`` is any ref string, so a document pinned to main reports that
    commit and a ``ref_kind`` of "main" while its same-repo sibling stays on the
    release line. An index that omits ``ref_kind`` still applies — it is display
    metadata, not what the round is trusted on.
    """
    await refresh_sources(session, now=_T0)
    assert probe.applied_official_ref(_kind("catalog")).ref_kind == "release"

    mirror.pinned[_CATALOG_FILE] = "9f8e7d6"
    mirror.files[_CATALOG_FILE] = _catalog("FromMain")
    result = await refresh_sources(session, now=_T0 + 13 * _HOUR)

    assert result.refs["catalog"].ref == "9f8e7d6"
    assert result.refs["catalog"].ref_kind == "main"
    assert result.refs["community-backend"].ref == "v1"
    assert result.refs["community-backend"].ref_kind == "release"
    assert probe.applied_official_ref(_kind("catalog")).ref == "9f8e7d6"

    # An index without ``ref_kind`` reads as the release line.
    mirror.pinned.clear()
    mirror.refs["gpustack/gpustack"] = "v2"
    mirror.files[_CATALOG_FILE] = _catalog("BackOnRelease")
    monkeypatched = mirror._index

    def index_without_ref_kind() -> str:
        parsed = yaml.safe_load(monkeypatched())
        for entry in parsed["files"].values():
            entry.pop("ref_kind")
        return yaml.safe_dump(parsed)

    mirror._index = index_without_ref_kind
    result = await refresh_sources(session, now=_T0 + 26 * _HOUR)
    assert result.refs["catalog"].ref == "v2"
    assert result.refs["catalog"].ref_kind == "release"


@pytest.mark.asyncio
async def test_the_first_round_after_a_start_re_reads_stored_content(
    session, mirror, monkeypatch
):
    """A restart may carry a new normalizer. The hashes say the document hasn't
    moved — true but beside the point, since the stored text came from the old
    normalizer — so the first round after a start re-reads it.
    """
    await refresh_sources(session, now=_T0)
    first_updated_at = (await _official(session, CatalogSource)).updated_at

    # A restart whose normalizer now emits something else, the document unchanged.
    def new_normalizer(raw: str) -> str:
        return normalize_catalog_yaml(raw) + "\n# emitted by the new normalizer\n"

    monkeypatch.setattr(
        probe,
        "OFFICIAL_KINDS",
        (
            probe.OfficialKind(
                "catalog",
                CatalogSource,
                new_normalizer,
                "gpustack/gpustack",
                _CATALOG_FILE,
            ),
        ),
    )
    probe._revalidated_since_start = False

    mirror.file_requests.clear()
    result = await refresh_sources(session, now=_T0 + _HOUR)
    assert mirror.file_requests == [_CATALOG_FILE]
    assert result.changed["catalog"] is True
    stored = await _official(session, CatalogSource)
    assert stored.content.endswith("# emitted by the new normalizer\n")
    assert stored.updated_at != first_updated_at


@pytest.mark.asyncio
async def test_a_source_refreshes_only_once_its_cadence_is_due(
    session, mirror, monkeypatch
):
    """``auto_update_hours`` gates a round: after the first (forced) round, a
    source is skipped until its cadence has elapsed. An explicit trigger passes
    ``force``, which skips the cadence — but not the opt-in, and not the checksum.
    """
    await refresh_sources(session, now=_T0)

    # Well within 12h: nothing is due, so not even the index is read.
    mirror.index_requests.clear()
    mirror.file_requests.clear()
    result = await refresh_sources(session, now=_T0 + 5 * _HOUR)
    assert result.changed == {}
    assert mirror.index_requests == []

    # Past 12h: due again (checksums unchanged, so still nothing downloaded).
    result = await refresh_sources(session, now=_T0 + 13 * _HOUR)
    assert mirror.index_requests
    assert mirror.file_requests == []

    # A URL source that never opted in, plus a fetch that fails the test if the
    # forced round reaches for it anyway (``_refresh_user_urls`` records the
    # failure rather than raising, so it surfaces in ``errors``).
    await InferenceRunnerSource.create(
        session,
        InferenceRunnerSource(
            name="custom",
            source_type=SourceTypeEnum.URL,
            url="https://intranet.example.com/runner.json",
            enabled=True,
            auto_update_hours=0,
        ),
    )

    async def must_not_fetch(url: str) -> str:
        raise AssertionError(f"an opted-out source must not be fetched: {url}")

    monkeypatch.setattr(probe, "fetch_source_text", must_not_fetch)

    # Forced inside the cadence: it really checks, downloads nothing (no checksum
    # moved) and leaves the opted-out source alone.
    mirror.index_requests.clear()
    result = await refresh_sources(session, now=_T0 + 14 * _HOUR, force=True)
    assert result.changed["catalog"] is False
    assert mirror.index_requests
    assert mirror.file_requests == []
    assert "inference_runner_sources:custom" not in result.errors


@pytest.mark.asyncio
async def test_a_masked_official_catalog_keeps_refreshing_and_a_user_url_refreshes(
    session, mirror, monkeypatch
):
    """A user URL source masks its OFFICIAL slot (created disabled) and refreshes
    itself when opted in, while the unmasked kinds land as usual. The masked
    catalog slot is still fetched: an admin's catalog can draw on it — beneath
    one including the platform's entries, or for its recipes.
    """
    stale = normalize_catalog_yaml(_catalog("Stale"))
    await CatalogSource.create(
        session,
        CatalogSource(
            name="custom",
            source_type=SourceTypeEnum.URL,
            url="https://intranet.example.com/catalog.yaml",
            content=stale,
            content_hash=sha256_of(stale),
            remote_hash=sha256_of(_catalog("Stale")),
            enabled=True,
            auto_update_hours=2,
        ),
    )

    async def fake_fetch(url: str) -> str:
        return _catalog("Intranet")

    monkeypatch.setattr(probe, "fetch_source_text", fake_fetch)

    # The user URL refreshes; the masked kind's slot is created disabled and
    # fetched all the same, as the unmasked kinds' slots are.
    result = await refresh_sources(session, now=_T0)
    assert result.changed["catalog_sources:custom"] is True
    custom = await CatalogSource.one_by_field(session, "name", "custom")
    assert custom.content == normalize_catalog_yaml(_catalog("Intranet"))

    masked = await _official(session, CatalogSource)
    assert masked.enabled is False
    assert masked.content == normalize_catalog_yaml(_catalog("Official"))
    assert result.changed["catalog"] is True
    assert result.changed["built-in-backend"] is True
    assert (await _official(session, InferenceRunnerSource)).enabled is True


@pytest.mark.asyncio
async def test_an_official_catalog_a_custom_one_replaces_whole_is_not_fetched(
    session, mirror
):
    """A catalog of an admin's own listing recipes of its own, without the
    platform's entries, never serves the official one: it is not fetched."""
    own = yaml.safe_load(_catalog("Intranet"))
    own["recipes"] = [{"name": "org/Intranet", "title": "Intranet"}]
    content = normalize_catalog_yaml(yaml.safe_dump(own))
    await CatalogSource.create(
        session,
        CatalogSource(
            name="custom",
            source_type=SourceTypeEnum.FILE,
            content=content,
            content_hash=sha256_of(content),
            recipe_content=_recipes("Intranet"),
            recipe_content_hash=sha256_of(_recipes("Intranet")),
            enabled=True,
        ),
    )

    result = await refresh_sources(session, now=_T0)

    assert "catalog" not in result.changed
    assert "catalog" not in result.errors
    assert (await _official(session, CatalogSource)).content is None
    assert result.changed["built-in-backend"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw, dev_build",
    [
        pytest.param("true", False, id="configured"),
        pytest.param(None, True, id="development-build-by-default"),
        pytest.param("", True, id="empty-counts-as-unset"),
    ],
)
async def test_an_installation_can_come_up_on_its_embedded_content(
    session, mirror, monkeypatch, bootstrap_env, raw, dev_build
):
    """Configured that way — or left unset on a development build, an empty value
    included — every slot is created out of service and nothing is fetched: what
    the build ships serves. A cluster that cannot reach the OTA server, one pinned
    to its build, and a development tree whose packaged content is ahead of the
    published document all want this.

    The starting point only: a slot put in service afterwards refreshes like
    any other, and a later round leaves it there.
    """
    bootstrap_env(raw)
    monkeypatch.setattr(probe, "is_dev_version", lambda: dev_build)

    result = await refresh_sources(session, now=_T0)

    assert not result.changed, "no slot should have been written"
    assert not mirror.file_requests, "not even the index should be fetched"
    for source_cls in (
        CatalogSource,
        InferenceBackendSource,
        InferenceRunnerSource,
        RouterImageSource,
    ):
        assert (await _official(session, source_cls)).enabled is False

    catalog = await _official(session, CatalogSource)
    await catalog.update(session, {"enabled": True})
    result = await refresh_sources(session, now=_T0 + 13 * _HOUR)

    assert result.changed["catalog"] is True
    assert (await _official(session, CatalogSource)).enabled is True


@pytest.mark.asyncio
async def test_a_development_build_configured_off_starts_in_service(
    session, mirror, monkeypatch, bootstrap_env
):
    """``false`` outranks the development-build default: every slot comes up in
    service, reading the same OTA server a release does."""
    bootstrap_env("false")
    monkeypatch.setattr(probe, "is_dev_version", lambda: True)

    result = await refresh_sources(session, now=_T0)

    assert result.errors == {}
    assert mirror.index_requests == [_INDEX_URL]
    for source_cls in (
        CatalogSource,
        InferenceBackendSource,
        InferenceRunnerSource,
        RouterImageSource,
    ):
        assert (await _official(session, source_cls)).enabled is True


@pytest.mark.asyncio
async def test_a_kind_that_opted_out_is_skipped_while_the_others_refresh(
    session, mirror
):
    """There is no global switch left: a kind stops refreshing by setting its own
    OFFICIAL row's ``auto_update_hours`` to 0. That is an opt-out, so even a
    forced round leaves it alone — and the other kinds are unaffected.
    """
    await refresh_sources(session, now=_T0)
    catalog_official = await _official(session, CatalogSource)
    await catalog_official.update(session, {"auto_update_hours": 0})

    mirror.files[_CATALOG_FILE] = _catalog("Moved")
    mirror.files[_BACKEND_FILE] = _backends("v9")
    mirror.file_requests.clear()
    result = await refresh_sources(session, now=_T0 + 13 * _HOUR, force=True)

    assert "catalog" not in result.changed
    assert result.changed["community-backend"] is True
    assert _CATALOG_FILE not in mirror.file_requests
    assert (await _official(session, CatalogSource)).content == normalize_catalog_yaml(
        _catalog("Official")
    )


@pytest.mark.asyncio
async def test_configuring_a_url_source_starts_its_cadence(
    session, mirror, monkeypatch
):
    """The config API fetches the document itself (PUT and reload), so the
    schedule must count ``auto_update_hours`` from that fetch. Otherwise the very
    next tick sees no attempt on record, treats the source as due and refetches
    at once — the stored content moves hours before the cadence says it may.

    Real ``now`` here on purpose: the config API stamps its own fetch, so the
    round it races with has to be on the same clock.
    """
    served = {"text": _catalog("Intranet")}

    async def fake_fetch(url: str) -> str:
        return served["text"]

    monkeypatch.setattr(sources_routes, "fetch_source_text", fake_fetch)
    monkeypatch.setattr(probe, "fetch_source_text", fake_fetch)

    spec = sources_routes.SourceConfigSpec(
        source_cls=CatalogSource,
        normalize=normalize_catalog_yaml,
        custom_name="custom",
        builtin_name="builtin",
    )

    # Get the forced first round out of the way: this process is now past it.
    await refresh_sources(session)

    await sources_routes.update_source_config(
        session,
        spec,
        sources_routes.SourceConfigUpsert(
            custom=sources_routes.CustomSourceUpsert(
                source_type=SourceTypeEnum.URL,
                url="https://intranet.example.com/catalog.yaml",
                auto_update_hours=1,
            ),
            official=sources_routes.OfficialSourceUpsert(
                auto_update_hours=OFFICIAL_DEFAULT_HOURS
            ),
        ),
    )
    intranet = normalize_catalog_yaml(_catalog("Intranet"))
    assert (
        await CatalogSource.one_by_field(session, "name", "custom")
    ).content == intranet

    # The remote moves right after the write. A round now is well inside the 1h
    # cadence, so it must leave the source alone.
    served["text"] = _catalog("Moved")
    result = await refresh_sources(session)
    assert "catalog_sources:custom" not in result.changed
    assert (
        await CatalogSource.one_by_field(session, "name", "custom")
    ).content == intranet

    # A manual reload takes the moved document and re-stamps the cadence, so the
    # following round leaves it alone too.
    reload_result = await sources_routes.reload_source_config(session, spec, None)
    assert reload_result.changed is True
    moved = normalize_catalog_yaml(_catalog("Moved"))
    served["text"] = _catalog("MovedAgain")
    result = await refresh_sources(session)
    assert "catalog_sources:custom" not in result.changed
    assert (
        await CatalogSource.one_by_field(session, "name", "custom")
    ).content == moved


@pytest.mark.asyncio
async def test_a_slot_the_admin_took_out_of_service_is_left_alone(session, mirror):
    """An OFFICIAL row's ``enabled`` is also the admin's escape hatch back to the
    packaged baseline, so a round must neither fetch for it nor turn it back on:
    the re-assertion above only ever masks. With every kind out of service a round
    makes no request at all, not even for the index.
    """
    await refresh_sources(session, now=_T0)
    for source_cls in (
        CatalogSource,
        InferenceBackendSource,
        InferenceRunnerSource,
        RouterImageSource,
    ):
        await (await _official(session, source_cls)).update(session, {"enabled": False})

    mirror.index_requests.clear()
    mirror.file_requests.clear()
    mirror.files[_CATALOG_FILE] = _catalog("Moved")
    mirror.refs["gpustack/gpustack"] = "v2"

    result = await refresh_sources(session, now=_T0 + 13 * _HOUR)
    assert mirror.index_requests == []
    assert mirror.file_requests == []
    assert result.changed == {}
    parked = await _official(session, CatalogSource)
    assert parked.enabled is False
    assert parked.content == normalize_catalog_yaml(_catalog("Official"))

    # Back in service: that kind is picked up again from where the mirror now is,
    # and the two still out of service stay out.
    await parked.update(session, {"enabled": True})
    result = await refresh_sources(session, now=_T0 + 26 * _HOUR)
    assert result.changed == {"catalog": True}
    assert (await _official(session, CatalogSource)).content == normalize_catalog_yaml(
        _catalog("Moved")
    )


@pytest.mark.asyncio
async def test_unmasking_a_kind_refetches_it_even_when_its_sibling_stayed_current(
    session, mirror
):
    """The download decision is per kind (its own row's checksum), not per repo:
    masking community-backend while its same-repo sibling (catalog) refreshes
    must not starve community-backend once it is unmasked and the release has
    not moved (S1 regression).
    """
    custom_text = normalize_backend_yaml(_backends("custom"))
    custom = await InferenceBackendSource.create(
        session,
        InferenceBackendSource(
            name="custom",
            source_type=SourceTypeEnum.URL,
            url="https://intranet.example.com/backends.yaml",
            content=custom_text,
            content_hash=sha256_of(custom_text),
            remote_hash=sha256_of(_backends("custom")),
            enabled=True,
        ),
    )

    # Round 1: community-backend masked (never fetched); catalog (same repo) is
    # fetched, marking the release applied — but only for catalog.
    result = await refresh_sources(session, now=_T0)
    assert "community-backend" not in result.changed
    assert result.changed["catalog"] is True
    assert (await _official(session, InferenceBackendSource)).content is None

    # Unmask by dropping the custom source through the config API, which is what
    # unmasks: a round only ever masks, so that it can never overrule an admin
    # who took the official slot out of service.
    await sources_routes.delete_source_config(
        session,
        sources_routes.SourceConfigSpec(
            source_cls=InferenceBackendSource,
            normalize=normalize_backend_yaml,
            custom_name=custom.name,
            builtin_name="builtin",
        ),
    )
    # The OFFICIAL community backends are still empty and the release has not
    # moved.
    result = await refresh_sources(session, now=_T0 + 13 * _HOUR)

    official = await _official(session, InferenceBackendSource)
    assert official.enabled is True
    assert result.changed["community-backend"] is True  # not starved by the sibling
    assert official.content == normalize_backend_yaml(_backends())


_RECIPES_FILE = "model-recipes.yaml"


@pytest.mark.asyncio
async def test_ota_limit_applies_after_http_decompression():
    raw = b"x" * (probe.MAX_SOURCE_BYTES + 1)
    compressed = gzip.compress(raw, compresslevel=1)

    def respond(request):
        return httpx.Response(
            200,
            headers={"Content-Encoding": "gzip"},
            stream=httpx.ByteStream(compressed),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        with pytest.raises(ValueError, match="16 MiB limit"):
            await probe._fetch_raw(client, _MIRROR_URL + _RECIPES_FILE)


def _recipes(*names) -> str:
    return yaml.safe_dump(
        {"recipes": [{"name": f"org/{name}", "title": name} for name in names]}
    )


@pytest.mark.asyncio
async def test_the_recipes_published_beside_the_official_catalog_move_on_their_own(
    session, mirror
):
    """The OTA server publishes the recipe document beside the catalog, with a
    checksum of its own: when only the recipes move, only they are downloaded."""
    mirror.repos[_RECIPES_FILE] = "gpustack/gpustack"
    mirror.files[_RECIPES_FILE] = _recipes("A")

    await refresh_sources(session, now=_T0)
    official = await _official(session, CatalogSource)
    assert official.recipe_content == _recipes("A")

    mirror.files[_RECIPES_FILE] = _recipes("A", "B")
    mirror.file_requests.clear()
    result = await refresh_sources(session, now=_T0 + OFFICIAL_DEFAULT_HOURS * _HOUR)

    official = await _official(session, CatalogSource)
    assert official.recipe_content == _recipes("A", "B")
    assert result.changed["catalog"] is True
    assert mirror.file_requests == [_RECIPES_FILE]


@pytest.mark.asyncio
async def test_an_ota_server_publishing_no_recipes_leaves_the_packaged_ones(
    session, mirror
):
    await refresh_sources(session, now=_T0)
    official = await _official(session, CatalogSource)
    assert official.content is not None
    assert official.recipe_content is None


@pytest.mark.asyncio
async def test_recipes_the_ota_server_serves_mid_sync_leave_the_catalog_refreshed(
    session, mirror
):
    mirror.repos[_RECIPES_FILE] = "gpustack/gpustack"
    mirror.files[_RECIPES_FILE] = _recipes("A")
    mirror.mid_sync.add(_RECIPES_FILE)

    result = await refresh_sources(session, now=_T0)

    official = await _official(session, CatalogSource)
    assert result.changed["catalog"] is True
    assert "catalog" not in result.errors
    assert official.content is not None
    assert official.recipe_content is None
    assert result.refs["catalog"].ref == "v1"

    # Once the mirror is whole, the recipes follow on the next round.
    mirror.mid_sync.clear()
    await refresh_sources(session, now=_T0 + OFFICIAL_DEFAULT_HOURS * _HOUR)
    official = await _official(session, CatalogSource)
    assert official.recipe_content == _recipes("A")


@pytest.mark.asyncio
async def test_a_url_catalog_and_the_recipes_it_lists_are_written_together(
    session, mirror, monkeypatch
):
    stale = normalize_catalog_yaml(_catalog("Stale"))
    await CatalogSource.create(
        session,
        CatalogSource(
            name="custom",
            source_type=SourceTypeEnum.URL,
            url="https://intranet.example.com/catalog.yaml",
            content=stale,
            content_hash=sha256_of(stale),
            enabled=True,
            auto_update_hours=2,
        ),
    )
    document = yaml.safe_load(_catalog("Intranet"))
    document["recipes"] = [{"name": "org/A", "title": "A"}]

    async def fake_fetch(url: str) -> str:
        return yaml.safe_dump(document)

    monkeypatch.setattr(probe, "fetch_source_text", fake_fetch)
    update = CatalogSource.update
    written = []

    async def counted(self, session, fields=None, **kwargs):
        if self.name == "custom":
            written.append(set(fields))
        return await update(self, session, fields, **kwargs)

    monkeypatch.setattr(CatalogSource, "update", counted)

    await refresh_sources(session, now=_T0)

    # One write, so one reconcile, never content without its recipes.
    assert len(written) == 1
    assert {"content", "recipe_content"} <= written[0]

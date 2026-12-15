"""Focused route tests for benchmark env validation and export sanitization."""

from unittest.mock import AsyncMock

import pytest
import yaml

from gpustack.api.exceptions import InvalidException
from gpustack.api.tenant import TenantContext
from gpustack.routes import benchmarks as route
from gpustack.schemas.benchmark import Benchmark, BenchmarkCreate, BenchmarkSnapshot
from gpustack.schemas.models import (
    Model,
    ModelInstance,
    ModelInstanceStateEnum,
    SourceEnum,
)


def _create(**fields) -> BenchmarkCreate:
    return BenchmarkCreate(
        name="bm-env-route",
        model_instance_name="mi-1",
        dataset_name="Random",
        dataset_input_tokens=128,
        dataset_output_tokens=128,
        **fields,
    )


def _stub_resolution(monkeypatch):
    model = Model(
        id=1,
        name="qwen3",
        cluster_id=1,
        replicas=1,
        owner_principal_id=1,
        source=SourceEnum.HUGGING_FACE.value,
        huggingface_repo_id="org/qwen3",
    )
    instance = ModelInstance(
        id=2,
        name="mi-1",
        model_id=1,
        model_name="qwen3",
        cluster_id=1,
        worker_id=10,
        owner_principal_id=1,
        resolved_path="/cache/qwen3",
        state=ModelInstanceStateEnum.RUNNING,
    )
    monkeypatch.setattr(route, "_resolve_target_model", AsyncMock(return_value=model))
    monkeypatch.setattr(
        route, "_resolve_target_endpoint", AsyncMock(return_value=instance)
    )
    monkeypatch.setattr(route, "_resolve_placement", AsyncMock(return_value=instance))
    monkeypatch.setattr(
        route, "get_benchmark_snapshot", AsyncMock(return_value=BenchmarkSnapshot())
    )
    monkeypatch.setattr(route, "assert_resource_visible", lambda *a, **kw: None)


class TestBenchmarkEnvRouteValidation:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "bad_key",
        [
            "",
            " ",
            "FOO=BAR",
            "1ABC",
            "A B",
            "FOO\x00BAR",
            "GPUSTACK_TOKEN",
            "SSL_CERT_FILE",
            "REQUESTS_CA_BUNDLE",
            "CURL_CA_BUNDLE",
        ],
    )
    async def test_validate_and_mutate_rejects_invalid_env_key(self, bad_key):
        with pytest.raises(InvalidException):
            await route.validate_and_mutate_benchmark_in(
                session=None,
                benchmark_in=_create(env={bad_key: "val"}),
                ctx=None,
                request=None,
            )

    @pytest.mark.asyncio
    async def test_validate_and_mutate_rejects_nul_in_env_value(self):
        with pytest.raises(InvalidException):
            await route.validate_and_mutate_benchmark_in(
                session=None,
                benchmark_in=_create(env={"PYPI_PACKAGES_INSTALL": "pkg\x00name"}),
                ctx=None,
                request=None,
            )

    @pytest.mark.asyncio
    async def test_validate_and_mutate_preserves_valid_env_and_normalizes_empty(
        self, monkeypatch
    ):
        _stub_resolution(monkeypatch)
        ctx = TenantContext(
            user=None,
            is_platform_admin=True,
            current_principal_id=1,
            org_role=None,
        )

        mutated_valid = await route.validate_and_mutate_benchmark_in(
            session=None,
            benchmark_in=_create(
                env={
                    "A_1": "ok",
                    "_FOO": "bar",
                    "PYPI_PACKAGES_INSTALL": "transformers==4.51.0",
                }
            ),
            ctx=ctx,
            request=None,
        )
        assert mutated_valid.env == {
            "A_1": "ok",
            "_FOO": "bar",
            "PYPI_PACKAGES_INSTALL": "transformers==4.51.0",
        }

        mutated_empty = await route.validate_and_mutate_benchmark_in(
            session=None,
            benchmark_in=_create(env={}),
            ctx=ctx,
            request=None,
        )
        assert mutated_empty.env is None


class TestExportBenchmarksEnvSanitization:
    @pytest.mark.asyncio
    async def test_export_sanitizes_secret_keys_and_url_credentials(self, monkeypatch):
        original_env = {
            "HF_TOKEN": "hf_super_secret",
            "API_KEY": "sk-secret",
            "DB_SECRET": "top-secret",
            "PROXY_PASSWORD": "pw",
            "BASIC_PASS": "p",
            "GPUSTACK_TOKEN": "worker-token",
            "PIP_INDEX_URL": "https://user:pass@private.pypi.local/simple",
            "PIP_EXTRA_INDEX_URL": "https://token@extra.pypi.local/simple",
            "PYPI_PACKAGES_INSTALL": (
                "--index-url https://u:p@repo.local/simple transformers==4.51.0"
            ),
            "GUIDELLM__REQUEST_TIMEOUT": "120",
            "PUBLIC_URL": "https://pypi.org/simple",
        }
        b1 = Benchmark(
            id=1,
            name="bm-with-secrets",
            model_instance_name="mi-1",
            env=dict(original_env),
        )
        b2 = Benchmark(
            id=2,
            name="bm-only-secrets",
            model_instance_name="mi-1",
            env={"HF_TOKEN": "hf_only_secret", "MY_KEY": "k"},
        )
        b3 = Benchmark(
            id=3,
            name="bm-no-env",
            model_instance_name="mi-1",
            env=None,
        )
        monkeypatch.setattr(
            route.Benchmark,
            "all_by_fields",
            AsyncMock(return_value=[b1, b2, b3]),
        )
        monkeypatch.setattr(route, "tenant_list_conditions", lambda ctx, model: [])

        resp = await route.export_benchmarks(
            session=None,
            ctx=TenantContext(
                user=None,
                is_platform_admin=True,
                current_principal_id=1,
                org_role=None,
            ),
            ids=[1, 2, 3],
        )

        payload = yaml.safe_load(resp.body.decode())
        by_name = {item["name"]: item for item in payload["benchmarks"]}

        assert by_name["bm-with-secrets"]["env"] == {
            "PIP_INDEX_URL": "https://***@private.pypi.local/simple",
            "PIP_EXTRA_INDEX_URL": "https://***@extra.pypi.local/simple",
            "PYPI_PACKAGES_INSTALL": (
                "--index-url https://***@repo.local/simple transformers==4.51.0"
            ),
            "GUIDELLM__REQUEST_TIMEOUT": "120",
            "PUBLIC_URL": "https://pypi.org/simple",
        }
        assert "hf_super_secret" not in resp.body.decode()
        assert "user:pass" not in resp.body.decode()
        assert "u:p" not in resp.body.decode()
        assert by_name["bm-only-secrets"]["env"] is None
        assert by_name["bm-no-env"]["env"] is None
        # Original model env dict must not be mutated.
        assert b1.env == original_env

import time

import pytest
from pydantic import ValidationError

from gpustack.schemas.pd_modes import PDMode, iter_placeholders


@pytest.mark.parametrize("default", [None, "", "unknown"])
def test_connector_variants_require_a_declared_default(default):
    with pytest.raises(ValidationError, match="default_connector_variant"):
        PDMode(
            name="example",
            connector_variants={"standard": "Standard", "hybrid": "Hybrid"},
            default_connector_variant=default,
        )


@pytest.mark.parametrize("default", ["standard", "hybrid"])
def test_connector_variants_accept_a_declared_default(default):
    mode = PDMode(
        name="example",
        connector_variants={"standard": "Standard", "hybrid": "Hybrid"},
        default_connector_variant=default,
    )
    assert mode.connector_variants[mode.default_connector_variant]


@pytest.mark.parametrize(
    "declared,provider,role,reason",
    [
        (None, "Other", "decode", None),
        ([], "LMCache", "prefill", "does not support cache provider 'LMCache'"),
        (["LMCache"], "LMCache", "prefill", None),
        (["LMCache"], "LMCache", None, None),
        (["LMCache"], "LMCache", "decode", "does not support LMCache on role 'decode'"),
        (["LMCache"], "Other", "prefill", "does not support cache provider 'Other'"),
    ],
)
def test_cache_provider_and_role_eligibility(declared, provider, role, reason):
    mode = PDMode(
        name="example",
        roles={"prefill": {}, "decode": {}},
        cache_services=(
            [
                {"provider": name, "roles": {"prefill": {"kv_role": "kv_both"}}}
                for name in declared
            ]
            if declared is not None
            else None
        ),
    )

    actual = mode.cache_service_reason(provider, role)
    assert actual == (f"PD mode 'example' {reason}" if reason else None)


@pytest.mark.parametrize(
    "provider,role,kv_role",
    [
        ("LMCache", "prefill", "kv_both"),
        ("LMCache", "decode", None),
        ("LMCache", None, None),
        ("Other", "prefill", None),
    ],
)
def test_store_connector_settings_are_role_specific(provider, role, kv_role):
    mode = PDMode(
        name="example",
        roles={"prefill": {}, "decode": {}},
        cache_services=[
            {"provider": "LMCache", "roles": {"prefill": {"kv_role": "kv_both"}}}
        ],
    )

    settings = mode.cache_service_role(provider, role)
    assert (settings.kv_role if settings else None) == kv_role


def test_iter_placeholders_extracts_valid_and_malformed_runs_in_linear_time():
    assert list(
        iter_placeholders(
            {
                "ok": "{{worker.ip}}:{{worker.port}}",
                "single_brace": "{{a}b}}",
                "nested_open": "{{prefix{{worker_ip}}",
                "multiline": "{{a\n{{b}}",
                "unclosed": "{{no_end",
                "nested": ["prefix-{{foo}}-suffix"],
            }
        )
    ) == [
        "{{worker.ip}}",
        "{{worker.port}}",
        "{{a}b}}",
        "{{prefix{{worker_ip}}",
        "{{b}}",
        "{{foo}}",
    ]

    # Repeated unclosed opening braces (single-line and multi-line) scan in linear time.
    for unclosed in ("{{" * 25_000, "{{a\n" * 25_000 + "}}"):
        start = time.monotonic()
        assert list(iter_placeholders(unclosed)) == []
        assert time.monotonic() - start < 1.0

    # Malformed nested opening delimiters must still be rejected by PDMode validation.
    with pytest.raises(ValidationError, match="malformed placeholder"):
        PDMode(
            name="example",
            roles={"prefill": {"env": {"HOST": "{{prefix{{worker_ip}}"}}},
        )

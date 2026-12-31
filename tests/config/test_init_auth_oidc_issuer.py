"""Startup validation for OIDC issuer configuration."""

from unittest import mock

import pytest

from gpustack.config import config as config_module
from gpustack.config.config import Config


@pytest.mark.parametrize(
    "configured_issuer",
    [
        "https://login.microsoftonline.com/{tenantid}/v2.0",
        "https://login.microsoftonline.com/{TenantId}/v2.0",
    ],
)
def test_init_auth_rejects_templated_configured_oidc_issuer(
    tmp_path, configured_issuer
):
    with mock.patch.object(config_module, "get_openid_configuration") as fetch:
        with pytest.raises(ValueError, match=r"\{tenantid\}"):
            Config(
                data_dir=str(tmp_path / "data"),
                oidc_issuer=configured_issuer,
            )

    fetch.assert_not_called()


@pytest.mark.parametrize(
    "configured_issuer, discovered_issuer",
    [
        (
            "https://login.microsoftonline.com/common/v2.0",
            "https://login.microsoftonline.com/{tenantid}/v2.0",
        ),
        (
            "https://login.microsoftonline.com/organizations/v2.0",
            "https://login.microsoftonline.com/{tenantid}/v2.0",
        ),
        (
            "https://login.microsoftonline.com/common",
            "https://sts.windows.net/{tenantid}/",
        ),
    ],
)
def test_init_auth_rejects_templated_discovered_oidc_issuer(
    tmp_path, configured_issuer, discovered_issuer
):
    with mock.patch.object(
        config_module,
        "get_openid_configuration",
        return_value={"issuer": discovered_issuer},
    ):
        with pytest.raises(ValueError, match=r"\{tenantid\}"):
            Config(
                data_dir=str(tmp_path / "data"),
                oidc_issuer=configured_issuer,
            )


def test_init_auth_accepts_concrete_tenant_oidc_issuer(tmp_path):
    tenant_issuer = "https://login.microsoftonline.com/tenant-1/v2.0"
    with mock.patch.object(
        config_module,
        "get_openid_configuration",
        return_value={"issuer": tenant_issuer},
    ):
        cfg = Config(
            data_dir=str(tmp_path / "data"),
            oidc_issuer=tenant_issuer,
        )

    assert cfg.openid_configuration["issuer"] == tenant_issuer

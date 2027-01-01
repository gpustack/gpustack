"""Online SSO settings and the request-local view consumed by the auth routes."""

import json
import re
import ssl
from datetime import datetime, timezone
from typing import Literal, Optional

import httpx
from cryptography import x509
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from onelogin.saml2.settings import OneLogin_Saml2_Settings
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_serializer
from sqlmodel import select

from gpustack.api.exceptions import (
    ClientFacingValidationError,
    ConflictException,
    InvalidException,
)
from gpustack.config.config import Config
from gpustack.schemas.principals import PrincipalType
from gpustack.schemas.users import AuthProviderEnum, User
from gpustack.server.settings import SettingSpec
from gpustack.ssl_context import resolve_ca_bundle
from gpustack.utils.url_security import (
    make_ssrf_request_hook,
    validate_http_url,
    extract_effective_ips,
    validate_resolved_addresses,
)


class Authentication(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, str_max_length=16384, hide_input_in_errors=True
    )

    enabled: bool = False
    provider: Optional[Literal["oidc", "saml", "cas"]] = None
    external_auth_provider_name: Optional[str] = None
    external_auth_default_inactive: bool = False
    external_auth_name: Optional[str] = None
    external_auth_full_name: Optional[str] = None
    external_auth_avatar_url: Optional[str] = None

    oidc_issuer: Optional[str] = None
    oidc_client_id: Optional[str] = None
    oidc_client_secret: Optional[str] = Field(default=None, repr=False)
    oidc_redirect_uri: Optional[str] = None
    oidc_pkce: bool = False
    oidc_skip_userinfo: bool = False

    saml_idp_entity_id: Optional[str] = None
    saml_idp_server_url: Optional[str] = None
    saml_idp_logout_url: Optional[str] = None
    saml_idp_x509_cert: Optional[str] = None
    saml_sp_entity_id: Optional[str] = None
    saml_sp_acs_url: Optional[str] = None
    saml_sp_slo_url: Optional[str] = None
    saml_sp_x509_cert: Optional[str] = None
    saml_sp_private_key: Optional[str] = Field(default=None, repr=False)
    saml_sp_attribute_prefix: Optional[str] = None

    cas_server_url: Optional[str] = None
    cas_callback_url: Optional[str] = None
    cas_validate_endpoint: str = "/p3/serviceValidate"
    cas_username_attribute: Optional[str] = None
    cas_full_name_attribute: Optional[str] = None
    cas_avatar_attribute: Optional[str] = None

    @field_validator("oidc_client_secret", "saml_sp_private_key")
    @classmethod
    def empty_credential(cls, value: Optional[str]) -> Optional[str]:
        return value or None

    @model_serializer(mode="wrap")
    def _active_fields(self, handler):
        fields = _fields(self.provider)
        return {k: v for k, v in handler(self).items() if k in fields}


_COMMON = {
    "enabled",
    "provider",
    "external_auth_provider_name",
    "external_auth_default_inactive",
}
_MAPPINGS = {
    "external_auth_name",
    "external_auth_full_name",
    "external_auth_avatar_url",
}
_DEPLOYMENT = tuple(
    k for k in Authentication.model_fields if k not in ("provider", "enabled")
)
# Changes to the username lookup can reassign an existing principal just as
# changing the issuer can. Display attributes and rotated keys are independent.
_IDENTITY = {
    "oidc": (
        "oidc_issuer",
        "oidc_client_id",
        "external_auth_name",
        "oidc_skip_userinfo",
    ),
    "saml": (
        "saml_idp_entity_id",
        "saml_idp_server_url",
        "saml_sp_entity_id",
        "saml_sp_attribute_prefix",
        "external_auth_name",
    ),
    "cas": ("cas_server_url", "cas_validate_endpoint", "cas_username_attribute"),
}
_REQUIRED = {
    "oidc": (
        "oidc_issuer",
        "oidc_client_id",
        "oidc_client_secret",
        "oidc_redirect_uri",
    ),
    "saml": (
        "saml_idp_entity_id",
        "saml_idp_server_url",
        "saml_idp_x509_cert",
        "saml_sp_entity_id",
        "saml_sp_acs_url",
    ),
    "cas": ("cas_server_url",),
}
_URL_FIELDS = (
    "oidc_issuer",
    "oidc_redirect_uri",
    "saml_idp_server_url",
    "saml_idp_logout_url",
    "saml_sp_acs_url",
    "saml_sp_slo_url",
    "cas_server_url",
    "cas_callback_url",
)
_CHECK_TARGET = make_ssrf_request_hook(allowed_schemes=("https",), block_loopback=True)


def _fields(provider: Optional[str]) -> set[str]:
    fields = _COMMON.copy()
    if provider in ("oidc", "saml"):
        fields.update(_MAPPINGS)
    if provider:
        fields.update(k for k in _DEPLOYMENT if k.startswith(f"{provider}_"))
    return fields


def _from_config(cfg: Config) -> dict:
    provider = (cfg.external_auth_type or "").lower()
    if provider not in _IDENTITY:
        return {"enabled": False}
    fields = _fields(provider) - {"enabled", "provider"}
    values = {k: getattr(cfg, k) for k in fields}
    # Deployment URLs may contain credentials or signed query strings.
    # Only filter the read-only form, leaving the login configuration intact.
    for field in _URL_FIELDS:
        if values.get(field):
            try:
                validate_http_url(
                    values[field], allow_query=False, allow_fragment=False
                )
            except ValueError:
                values[field] = None
    return {"enabled": True, "provider": provider, **values}


def _cas_endpoint(path: str) -> str:
    if not re.fullmatch(r"/?[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*", path):
        raise ValueError("Invalid ticket validation path")
    return "/" + path.lstrip("/")


def _normalize_identity(identity: dict) -> dict:
    # Empty attribute names use the same login defaults as omitted mappings.
    # Keep boolean options such as oidc_skip_userinfo=False intact.
    return {k: None if v == "" else v for k, v in identity.items()}


def _identity(values: dict) -> dict:
    keys = _IDENTITY[values["provider"]]
    return _normalize_identity({k: values.get(k) for k in keys})


def _recorded_bindings(values: dict, key: str) -> dict:
    return {
        provider: _normalize_identity(identity) if identity is not None else None
        for provider, identity in values.get(key, {}).items()
    }


def deployment_binding_conflicts(values: dict, binding: dict) -> bool:
    """A read-only Server cannot replace a suspended provider's recorded identity."""
    recorded = _recorded_bindings(values, "_deployment_bindings")
    return any(
        recorded.get(provider) is not None and recorded[provider] != identity
        for provider, identity in binding.items()
    )


def deployment_binding(cfg: Config) -> dict:
    """Record only the active provider's identity, never its credentials."""
    values = _from_config(cfg)
    provider = values.get("provider")
    if not provider:
        return {}
    try:
        if provider == "oidc":
            # Match ID token validation without trusting unvalidated discovery URLs.
            discovery = cfg.openid_configuration or {}
            issuer = discovery.get("issuer") or values["oidc_issuer"]
            _validate_url(issuer)
            values["oidc_issuer"] = issuer
        elif provider == "cas":
            values["cas_validate_endpoint"] = _cas_endpoint(
                values["cas_validate_endpoint"] or "/p3/serviceValidate"
            )
    except ValueError:
        # Never persist a sensitive URL or leave an earlier identity trusted.
        return {provider: None}
    return {provider: _identity(values)}


def _same_discovery_url(left: str, right: str) -> bool:
    return left.removesuffix("/") == right.removesuffix("/")


def _merge(*, current: dict, changes: dict) -> dict:
    provider = changes.get("provider", current.get("provider"))
    if not changes.keys() <= _fields(provider):
        raise InvalidException(message="Unexpected fields for this SSO provider")
    keep = _COMMON if current.get("provider") != provider else _fields(provider)
    merged = {**{k: v for k, v in current.items() if k in keep}, **changes}
    issuer = changes.get("oidc_issuer")
    previous = current.get("oidc_issuer")
    # Retain the bound credential when only the discovery URL spelling changes.
    if previous and isinstance(issuer, str) and _same_discovery_url(previous, issuer):
        merged["oidc_issuer"] = previous
    return merged


def _validate_url(url: str) -> None:
    parsed = validate_http_url(
        url, allowed_schemes=("https",), allow_query=False, allow_fragment=False
    )
    if (
        "\\" in url
        or "%" in parsed.netloc
        or parsed.netloc.endswith(":")
        or parsed.hostname.rstrip(".").split(".")[-1] == "localhost"
    ):
        raise ValueError("Invalid URL")
    try:
        extract_effective_ips(parsed.hostname)
    except ValueError:
        return
    validate_resolved_addresses(parsed.hostname, [parsed.hostname], block_loopback=True)


class SSOClient:
    """Small bounded HTTPS client shared by discovery, probes and ticket exchange.

    Send directly through the transport so the HTTP client's INFO log cannot
    include a CAS ticket. No redirects, cookie jar or proxy environment.
    """

    def __init__(self):
        self.transport = httpx.AsyncHTTPTransport(
            verify=ssl.create_default_context(cafile=resolve_ca_bundle()),
            trust_env=False,
        )

    async def __aenter__(self):
        await self.transport.__aenter__()
        return self

    async def __aexit__(self, *args):
        await self.transport.__aexit__(*args)

    async def get(self, url: str, **kwargs) -> httpx.Response:
        return await self.request("GET", url, **kwargs)

    async def _send(self, request: httpx.Request) -> httpx.Response:
        request.headers["Accept-Encoding"] = "identity"
        request.extensions["timeout"] = httpx.Timeout(10).as_dict()
        await _CHECK_TARGET(request)
        response = await self.transport.handle_async_request(request)
        response.request = request
        return response

    async def probe_login(self, url: str) -> bool:
        # Some CAS login pages only support GET or redirect to a sign-in form.
        # Inspect just the response headers and never follow the redirect.
        response = await self._send(httpx.Request("GET", url))
        try:
            return response.is_success or response.has_redirect_location
        finally:
            await response.aclose()

    async def request(self, method: str, url: str, **kwargs) -> httpx.Response:
        response = await self._send(httpx.Request(method, url, **kwargs))
        try:
            response.raise_for_status()
            if response.headers.get("content-encoding", "identity") != "identity":
                raise ValueError("Unsupported SSO response encoding")
            body = bytearray()
            async for chunk in response.aiter_bytes():
                if len(body) + len(chunk) > 2 * 1024 * 1024:
                    raise ValueError("SSO response too large")
                body.extend(chunk)
            return httpx.Response(
                response.status_code, request=response.request, content=bytes(body)
            )
        finally:
            await response.aclose()


async def _discover(values: dict, current: dict) -> dict:
    issuer = values["oidc_issuer"]
    async with SSOClient() as client:
        response = await client.get(
            f"{issuer.rstrip('/')}/.well-known/openid-configuration"
        )
        doc = response.json()
    published = doc["issuer"]
    _validate_url(published)
    if not _same_discovery_url(published, issuer):
        raise ValueError("OIDC issuer mismatch")
    required = {"authorization_endpoint", "token_endpoint", "jwks_uri"}
    if not values.get("oidc_skip_userinfo"):
        required.add("userinfo_endpoint")
    endpoints = {"issuer": published}
    for key in required | {"userinfo_endpoint", "end_session_endpoint"}:
        if key not in required and not doc.get(key):
            continue
        url = doc[key]
        _validate_url(url)
        await _CHECK_TARGET(httpx.Request("GET", url))
        endpoints[key] = url
    previous = current.get("_openid_configuration", {}).get("token_endpoint")
    if (
        previous
        and previous != endpoints["token_endpoint"]
        and current.get("oidc_client_secret") == values.get("oidc_client_secret")
    ):
        raise ClientFacingValidationError(
            "Replace the client secret for a new token endpoint"
        )
    return endpoints


def _certificate(pem: str, *, check_dates: bool = True) -> x509.Certificate:
    # Only a single public PEM block may go into a readable setting.
    if not re.fullmatch(
        r"-----BEGIN CERTIFICATE-----[A-Za-z0-9+/=\s]+-----END CERTIFICATE-----",
        pem.strip(),
    ):
        raise ValueError("Invalid certificate")
    cert = x509.load_pem_x509_certificate(pem.encode())
    now = datetime.now(timezone.utc)
    if check_dates and not cert.not_valid_before_utc <= now <= cert.not_valid_after_utc:
        raise ValueError("Certificate outside validity period")
    return cert


def _validate_saml(cfg: Config) -> None:
    from gpustack.routes.auth import _saml_settings

    _certificate(cfg.saml_idp_x509_cert)
    if cfg.saml_sp_x509_cert or cfg.saml_sp_private_key:
        cert = _certificate(cfg.saml_sp_x509_cert)
        key = serialization.load_pem_private_key(
            cfg.saml_sp_private_key.encode(), password=None
        )
        if (
            not isinstance(key, rsa.RSAPrivateKey)
            or cert.public_key() != key.public_key()
        ):
            raise ValueError("Invalid SP signing key")
    OneLogin_Saml2_Settings(_saml_settings(cfg))


def _online_config(cfg: Config, values: dict) -> Config:
    # Avoid re-running Config's startup validators or mutating the deployment.
    provider = values.get("provider")
    fields = {k: values[k] for k in _DEPLOYMENT if k in values}
    if provider == "saml":
        # OneLogin formats optional SP material with string operations.
        for key in ("saml_sp_private_key", "saml_sp_x509_cert"):
            fields[key] = fields.get(key) or ""
    return cfg.model_copy(
        update={
            **fields,
            "external_auth_type": (
                AuthProviderEnum(provider.upper()) if values["enabled"] else None
            ),
            "openid_configuration": values.get("_openid_configuration"),
            "saml_security": (
                json.dumps({"authnRequestsSigned": True, "logoutRequestSigned": True})
                if fields.get("saml_sp_private_key")
                else "{}"
            ),
            "external_auth_insecure_skip_tls_verify": False,
            "external_auth_group_sync": False,
        }
    )


async def _check_binding(session, values: dict) -> None:
    from gpustack.server.settings.service import lock_revision

    provider = values["provider"]
    identity = _identity(values)
    bindings = values["_bindings"]
    if bindings.get(provider) == identity:
        return
    # Serialize a first login with changing the source. Both reads must be
    # locking reads, including under MySQL's REPEATABLE READ isolation.
    await lock_revision(session, "authentication")
    result = await session.exec(
        select(User.id)
        .where(
            User.kind == PrincipalType.USER,
            User.source == AuthProviderEnum(provider.upper()),
        )
        .limit(1)
        .with_for_update()
    )
    if result.first() is not None:
        raise ConflictException(
            message="Existing accounts require the same SSO provider and username mapping"
        )
    if values["enabled"]:
        bindings[provider] = identity


def _prepare_disabled(current: dict, values: dict) -> None:
    # Disabling must work with an expired certificate or an unreachable IdP.
    for key in ("saml_idp_x509_cert", "saml_sp_x509_cert"):
        if values.get(key):
            _certificate(values[key], check_dates=False)

    # Reuse the recorded issuer without running discovery for a disabled draft.
    issuer = values.get("oidc_issuer")
    recorded = (values["_bindings"].get("oidc") or {}).get("oidc_issuer")
    if issuer and recorded and _same_discovery_url(issuer, recorded):
        values["oidc_issuer"] = recorded

    # Keep the known token destination while the credential is retained.
    if (
        values.get("oidc_client_secret")
        and current.get("_openid_configuration")
        and values["oidc_client_secret"] == current.get("oidc_client_secret")
    ):
        values["_openid_configuration"] = current["_openid_configuration"]


async def _prepare(*, session, cfg: Config, current: dict, candidate: dict) -> dict:
    provider = candidate.get("provider")
    values = candidate.copy()
    # A suspended online identity alone cannot attest to the deployment's IdP.
    key = "_deployment_bindings" if current.get("_suspended") else "_bindings"
    values["_bindings"] = _recorded_bindings(current, key)
    try:
        for field in _URL_FIELDS:
            if values.get(field):
                _validate_url(values[field])
        if provider == "cas":
            values["cas_validate_endpoint"] = _cas_endpoint(
                values["cas_validate_endpoint"]
            )
        if not values["enabled"]:
            _prepare_disabled(current, values)
        elif not provider or any(
            not (values.get(k) or "").strip() for k in _REQUIRED[provider]
        ):
            raise ValueError("Missing SSO configuration")
        elif provider == "oidc":
            cfg._validate_oidc_issuer_config(values["oidc_issuer"])
            values["_openid_configuration"] = await _discover(values, current)
            values["oidc_issuer"] = values["_openid_configuration"]["issuer"]
        elif provider == "saml":
            _validate_saml(_online_config(cfg, values))
        else:
            if not values.get("cas_callback_url"):
                if not cfg.server_external_url:
                    raise ClientFacingValidationError(
                        "Configure an HTTPS CAS callback or external Server URL"
                    )
                _validate_url(
                    cfg.server_external_url.rstrip("/") + "/auth/cas/callback"
                )
            await _CHECK_TARGET(httpx.Request("GET", values["cas_server_url"]))
    except (ClientFacingValidationError, InvalidException):
        raise
    except Exception:
        raise InvalidException(
            message="Invalid SSO configuration or unavailable identity provider"
        ) from None
    if values["enabled"] or provider in values["_bindings"]:
        await _check_binding(session, values)
    return values


async def _test(*, session, cfg: Config, current: dict, candidate: dict) -> dict:
    if not candidate["enabled"]:
        return {"ok": False, "message": "Enable the draft to check SSO"}
    if candidate["provider"] == "cas":
        try:
            async with SSOClient() as client:
                url = candidate["cas_server_url"].rstrip("/") + "/login"
                reachable = await client.probe_login(url)
        except Exception:
            reachable = False
        if not reachable:
            return {"ok": False, "message": "CAS endpoint check failed"}
    return {
        "ok": True,
        "message": {
            "oidc": "Discovery verified. Sign in to verify credentials, redirect and claims.",
            "saml": "SAML settings verified. Sign in to verify the assertion and attributes.",
            "cas": "CAS endpoint reachable. Sign in to verify tickets and attributes.",
        }[candidate["provider"]],
    }


AUTHENTICATION = SettingSpec(
    key="authentication",
    schema=Authentication,
    deployment_fields=_DEPLOYMENT
    + (
        "external_auth_type",
        "external_auth_insecure_skip_tls_verify",
        "external_auth_post_logout_redirect_key",
        "external_auth_groups",
        "external_auth_group_sync",
        "saml_security",
        "oidc_use_userinfo",
    ),
    from_config=_from_config,
    secret_fields=("oidc_client_secret", "saml_sp_private_key"),
    binding_fields=(
        "provider",
        "oidc_issuer",
        "oidc_client_id",
        "saml_idp_entity_id",
        "saml_idp_server_url",
        "saml_sp_entity_id",
    ),
    merge=_merge,
    prepare=_prepare,
    test=_test,
)


async def resolve_authentication(session, cfg: Config) -> tuple[Optional[int], Config]:
    """Resolve the provider and its prevalidated metadata once per request."""
    from gpustack.server.settings.service import read_online

    record = await read_online(session, cfg, "authentication")
    if record is None:
        return None, cfg
    revision, values = record
    if values["enabled"]:
        provider = values["provider"]
        if _recorded_bindings(values, "_bindings").get(provider) != _identity(values):
            raise InvalidException(message="SSO identity binding unavailable")
        if provider == "oidc" and not values.get("_openid_configuration"):
            raise InvalidException(message="SSO discovery unavailable")
    return revision, _online_config(cfg, values)

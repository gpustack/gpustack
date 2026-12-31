import base64
import functools
import hashlib
import hmac
import json
import os
import secrets
import shlex
import time
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
import httpx
import logging
import jwt
from jwt.algorithms import RSAAlgorithm
from gpustack.config.config import Config
from typing import Annotated, Callable, Dict, List, Optional, Tuple
from fastapi import APIRouter, Depends, Form, HTTPException, Request, Response
from gpustack.api.exceptions import (
    ConflictException,
    ErrorResponse,
    InternalServerErrorException,
    InvalidException,
    ServiceUnavailableException,
    UnauthorizedException,
    BadRequestException,
)
from gpustack.schemas.users import UpdatePassword
from gpustack.schemas.principals import PrincipalType
from gpustack.schemas.request_priority_classes import default_request_priority_class
from gpustack.schemas.users import User, AuthProviderEnum
from gpustack.security import (
    JWTManager,
    parse_session_jwt_claims,
    session_revocation_key,
)
from gpustack.api.auth import (
    SESSION_COOKIE_NAME,
    OIDC_ID_TOKEN_COOKIE_NAME,
    OIDC_STATE_COOKIE_NAME,
    SSO_LOGIN_COOKIE_NAME,
    authenticate_user,
    authorize_login,
    is_policy_rejection,
)
from gpustack.server.deps import CurrentUserDep, SessionDep
from gpustack.server.passwords import change_password, is_password_change_required
from gpustack.server.services import (
    RevokedSessionService,
    delete_accessible_model_cache,
    sync_user_group_memberships,
)
from gpustack.server.settings.authentication import SSOClient, resolve_authentication
from onelogin.saml2.auth import OneLogin_Saml2_Auth
from onelogin.saml2.constants import OneLogin_Saml2_Constants
from onelogin.saml2.xml_utils import OneLogin_Saml2_XML
from fastapi.responses import JSONResponse, RedirectResponse
from lxml import etree
from gpustack.utils.convert import safe_b64decode, inflate_data
from urllib.parse import quote, urlencode, urlparse

from gpustack.ssl_context import make_ssl_context
from gpustack.utils.network import use_proxy_env_for_url

router = APIRouter()
timeout = httpx.Timeout(connect=15.0, read=60.0, write=60.0, pool=10.0)
logger = logging.getLogger(__name__)


def _first_choice_key(jwks: Dict, kid: Optional[str]) -> List[Dict]:
    """
    Select the one key a token is verified with before any wider search.

    That is the first JWKS key when the token has no ``kid``, and otherwise
    the first key with the token's ``kid``, searched only up to the first key
    without a ``kid``. Existing deployments depend on this choice: trying it
    before ``_rsa_signing_keys`` keeps each login whose tokens verify this way
    reading its claims from the same token, so the key's ``use`` is not
    checked. Only an RSA key can verify an RS256 signature, so any other key
    type yields no candidate.

    Args:
        jwks: The provider's JSON Web Key Set
        kid: Key ID from the token header, if any
    Returns:
        A list with the selected key, or an empty list if there is none
    """
    for key in jwks.get("keys", []):
        if not isinstance(key, dict) or (kid and "kid" not in key):
            break
        if not kid or key["kid"] == kid:
            return [key] if key.get("kty") == "RSA" else []
    return []


def _rsa_signing_keys(jwks: Dict, kid: Optional[str]) -> List[Dict]:
    """
    Select the JWKS keys that may have signed a token.

    A JWKS may hold keys without a ``kid`` and keys meant for encryption
    (RFC 7517), so only RSA signing keys are candidates, narrowed to the
    token's ``kid`` when its header names one.

    Args:
        jwks: The provider's JSON Web Key Set
        kid: Key ID from the token header, if any
    Returns:
        Candidate JWKs in JWKS order
    """
    keys = [
        key
        for key in jwks.get("keys", [])
        if isinstance(key, dict)
        and key.get("kty") == "RSA"
        and key.get("use", "sig") == "sig"
    ]
    if kid:
        keys = [key for key in keys if key.get("kid") == kid]
    return keys


_KeySelector = Callable[[Dict, Optional[str]], List[Dict]]


class _UnverifiedTokenError(jwt.InvalidTokenError):
    """
    No candidate key in the JWKS verified the token's signature, or the token
    failed before its signature was checked, for example because it is
    malformed or not signed with RS256.
    """


def _verify_token(
    token: str,
    jwks: Dict,
    select_keys: _KeySelector,
    audience: Optional[str] = None,
    required_claims: Optional[List[str]] = None,
) -> Tuple[Dict, Dict]:
    """
    Verify the RS256 signature and time claims of a JWT from the OIDC provider.

    Time claims such as ``exp`` are checked only when present, unless they are
    listed in ``required_claims``.

    Args:
        token: JWT from the OIDC token response
        jwks: The provider's JSON Web Key Set
        select_keys: Selects the candidate keys for the token's ``kid``
        audience: Client ID the ``aud`` claim must contain; unchecked when unset
        required_claims: Claims the token must contain
    Returns:
        The verified claims and the JWK that verified the signature
    Raises:
        _UnverifiedTokenError: The token is malformed, or no candidate key
            verified its RS256 signature
        jwt.InvalidTokenError: The signature verified but the payload or one
            of its claims is invalid
    """
    try:
        kid = jwt.get_unverified_header(token).get("kid")
    except jwt.InvalidTokenError as e:
        raise _UnverifiedTokenError(f"Token is malformed: {e}") from e
    # Without a ``kid`` any of the provider's signing keys may have been used,
    # so a malformed key must not stop the others from being tried.
    error = None
    for key in select_keys(jwks, kid):
        try:
            public_key = RSAAlgorithm.from_jwk(json.dumps(key))
        except (jwt.InvalidKeyError, TypeError, ValueError) as e:
            logger.warning(
                f"Skipping JWKS key {key.get('kid')!r} that cannot be loaded: {e}"
            )
            continue
        # The signature is verified on its own first, because a failure before
        # it verifies, such as an algorithm other than RS256, says nothing
        # about whether the provider issued the token.
        try:
            jwt.PyJWS().decode(token, public_key, algorithms=['RS256'])
        except jwt.PyJWTError as e:
            error = e
            continue
        claims = jwt.decode(
            token,
            public_key,
            algorithms=['RS256'],
            audience=audience,
            options={
                "verify_aud": audience is not None,
                "verify_iss": False,  # nosec: validated in _validate_issuer
                "require": required_claims or [],
            },
        )
        return claims, key
    if error is None:
        raise _UnverifiedTokenError(
            f"JWKS has no loadable RSA signing key with kid {kid!r}"
            if kid
            else "JWKS has no loadable RSA signing key"
        )
    raise _UnverifiedTokenError(
        f"No JWKS key with kid {kid!r} verified the token: {error}"
        if kid
        else f"No JWKS key verified the token: {error}"
    ) from error


# Google documents both its issuer URL and the bare host as the ``iss`` of its
# ID tokens, while its discovery document advertises only the URL.
_GOOGLE_ISSUER = "https://accounts.google.com"
_GOOGLE_ISSUER_HOST = "accounts.google.com"


def _is_templated_oidc_issuer(issuer: Optional[str]) -> bool:
    """Return True if an OIDC issuer uses a multi-tenant ``{tenantid}`` template."""
    return isinstance(issuer, str) and "{tenantid}" in issuer.lower()


def _validate_issuer(claims: Dict, issuer: str, key: Dict) -> None:
    """
    Check that ``iss`` equals the expected issuer exactly, as OpenID Connect
    Core 1.0 section 3.1.3.7 requires, apart from Google's bare host
    ``accounts.google.com`` for its issuer URL.

    Templated multi-tenant issuers containing ``{tenantid}`` are rejected so
    tokens from arbitrary external tenants cannot be accepted. When the
    signing JWK specifies its own ``issuer``, ``iss`` must match it as well.

    Args:
        claims: Verified claims of the ID token
        issuer: Issuer from the provider's discovery document
        key: The JWK that verified the token's signature
    Raises:
        jwt.InvalidIssuerError: ``iss`` does not match or the issuer is templated
    """
    if _is_templated_oidc_issuer(issuer):
        raise jwt.InvalidIssuerError(
            "Multi-tenant OIDC issuer templates containing '{tenantid}' "
            "are not supported"
        )
    iss = claims.get("iss")
    accepted = {issuer}
    if issuer == _GOOGLE_ISSUER:
        accepted.add(_GOOGLE_ISSUER_HOST)
    if not isinstance(iss, str) or iss not in accepted:
        raise jwt.InvalidIssuerError(f"Issuer {iss!r} does not match {issuer!r}")
    key_issuer = key.get("issuer")
    if isinstance(key_issuer, str):
        expected_key_issuer = key_issuer
        tenant_id = claims.get("tid")
        if "{tenantid}" in expected_key_issuer and isinstance(tenant_id, str):
            expected_key_issuer = expected_key_issuer.replace("{tenantid}", tenant_id)
        if expected_key_issuer != iss:
            raise jwt.InvalidIssuerError(
                f"Issuer {iss!r} does not match {key_issuer!r} of its signing key"
            )


def _decode_id_token(
    token: str, jwks: Dict, select_keys: _KeySelector, config: Config
) -> Dict:
    """
    Validate an ID token as OpenID Connect Core 1.0 section 3.1.3.7 requires:
    signed by the provider, unexpired, issued by the configured issuer and for
    this client. An ID token without ``exp`` is rejected, because OIDC
    requires the claim.

    Args:
        token: ID token from the OIDC token response
        jwks: The provider's JSON Web Key Set
        select_keys: Selects the candidate keys for the token's ``kid``
        config: Application configuration
    Returns:
        Dictionary containing the verified claims
    Raises:
        _UnverifiedTokenError: The token is malformed, or no candidate key
            verified its RS256 signature
        jwt.InvalidTokenError: The signature verified but the token fails
            validation, or the issuer or client ID is not configured
    """
    issuer = config.openid_configuration.get("issuer") or config.oidc_issuer
    if not issuer or not config.oidc_client_id:
        raise jwt.InvalidTokenError(
            "OIDC issuer and client ID are required to validate the ID token"
        )
    claims, key = _verify_token(
        token,
        jwks,
        select_keys,
        audience=config.oidc_client_id,
        required_claims=["exp"],
    )
    _validate_issuer(claims, issuer, key)
    return claims


async def _get_user_data_from_tokens(
    client: httpx.AsyncClient, token_res: Dict, config: Config
) -> Optional[Dict]:
    """
    Read user claims from the tokens of the authorization code exchange.

    When the access token is a JWT signed by the provider, its claims are used
    alone, as the usernames of existing users are derived from them. Only its
    signature and time claims are checked because its ``aud``, and on some
    providers such as AD FS its ``iss``, describe the resource server rather
    than this client. Otherwise the ID token claims are used, and the ID token
    must then pass OIDC validation or the login is rejected.

    Both tokens are first verified with the key from ``_first_choice_key``.
    Only if neither verifies that way are they verified with every RSA signing
    key, so a wider search cannot move a login from the ID token's claims to
    the access token's.

    Args:
        client: HTTP client for making requests
        token_res: The token response from OIDC provider
        config: Application configuration
    Returns:
        Dictionary containing user data, or None if no token could be verified
    """
    jwks_res = await client.get(config.openid_configuration["jwks_uri"])
    jwks = jwks_res.json()
    access_token = token_res.get("access_token")
    id_token = token_res.get("id_token")

    id_token_error = None
    for select_keys in (_first_choice_key, _rsa_signing_keys):
        if access_token:
            try:
                access_claims, _ = _verify_token(access_token, jwks, select_keys)
                if access_claims:
                    return access_claims
            except Exception as e:
                logger.debug("OIDC access token did not verify: %s", e)
        if id_token:
            try:
                return _decode_id_token(id_token, jwks, select_keys, config)
            except _UnverifiedTokenError as e:
                id_token_error = e
            except Exception as e:
                # The ID token is signed by the provider but invalid, or the
                # issuer or client ID needed to validate it is not configured.
                id_token_error = e
                break

    if id_token_error is not None:
        logger.warning(f"OIDC ID token validation failed: {id_token_error}")
        raise UnauthorizedException(message="Invalid OIDC ID token") from id_token_error
    return None


async def get_oidc_user_data(
    client: httpx.AsyncClient, token_res, config: Config
) -> Dict:
    """
    Retrieve user data from OIDC token or userinfo endpoint.

    By default, it uses the userinfo endpoint (standard OIDC).
    If `oidc_skip_userinfo` is set to True in config, it retrieves data from the
    claims of a signed JWT access token, or else of the validated ID token.

    Args:
        client: HTTP client for making requests
        token_res: The token response from OIDC provider
        config: Application configuration

    Returns:
        Dictionary containing user data
    """
    user_data = None
    if not isinstance(token_res, Dict):
        raise InvalidException(message="Invalid token response")

    openid_config = getattr(config, "openid_configuration", None)
    discovered_issuer = (
        openid_config.get("issuer") if isinstance(openid_config, dict) else None
    )
    if _is_templated_oidc_issuer(
        getattr(config, "oidc_issuer", None)
    ) or _is_templated_oidc_issuer(discovered_issuer):
        raise UnauthorizedException(
            message=(
                "Multi-tenant OIDC issuer templates containing '{tenantid}' "
                "are not supported"
            )
        )

    if config.oidc_skip_userinfo:
        user_data = await _get_user_data_from_tokens(client, token_res, config)
    else:
        token = token_res.get("access_token", "")
        userinfo_endpoint = config.openid_configuration["userinfo_endpoint"]
        headers = {'Authorization': f'Bearer {token}'}
        userinfo_res = await client.get(userinfo_endpoint, headers=headers)
        if userinfo_res.status_code == 200:
            user_data = userinfo_res.json()
        else:
            raise UnauthorizedException(
                message="Failed to fetch user info from userinfo endpoint"
            )
    if not user_data:
        raise UnauthorizedException(message="Failed to retrieve valid user data")
    return user_data


# Browser-facing SSO callbacks (CAS / OIDC / SAML) are reached via a
# full-page IdP redirect: a JSON exception raised inside them would
# land the user on a raw error page rather than the login form.
# Failures are surfaced via ``/login?error=<code>`` instead, so the
# login UI can read the code and render an actionable toast.
#
# Two codes are recognised today:
#   * ``source_conflict`` — same username collides with a different
#     auth source; user needs an admin to link or convert.
#   * ``auth_failed`` — anything else (bad ticket, expired state,
#     IdP unreachable, malformed response, …). Generic by design:
#     the underlying detail goes to ``logger`` for diagnosis rather
#     than into a URL exposed to an unauthenticated caller.
SOURCE_CONFLICT_LOGIN_URL = "/login?error=source_conflict"
AUTH_FAILED_LOGIN_URL = "/login?error=auth_failed"


# ``303 See Other`` so a browser arriving via POST (SAML's POST
# binding) switches to GET on the login page; ``302`` would
# technically allow the browser to re-POST.
def _source_conflict_redirect() -> RedirectResponse:
    return RedirectResponse(url=SOURCE_CONFLICT_LOGIN_URL, status_code=303)


def _auth_failed_redirect() -> RedirectResponse:
    return RedirectResponse(url=AUTH_FAILED_LOGIN_URL, status_code=303)


class _SAMLCallbackError(UnauthorizedException):
    """Fixed, log-safe category for an online SAML failure. Never include IdP data."""


def _sso_callback_errors_to_redirect(fn):
    """Decorator: turn auth failures inside an SSO callback into a
    redirect to ``/login?error=<code>``.

    Account source conflicts map to ``source_conflict``. All other
    errors, including a policy hook raising ``ConflictException``, are
    logged with a stack trace and map to ``auth_failed`` to keep the
    original message out of the browser.
    """

    @functools.wraps(fn)
    async def wrapper(*args, **kwargs):
        try:
            return await fn(*args, **kwargs)
        except Exception as exc:
            if isinstance(exc, ConflictException) and not is_policy_rejection(exc):
                return _source_conflict_redirect()

            snapshot = kwargs.get("snapshot")
            if snapshot and snapshot[0] is not None:
                logger.warning(
                    "SSO callback %s failed: %s",
                    fn.__name__,
                    (
                        exc.message
                        if isinstance(exc, _SAMLCallbackError)
                        else type(exc).__name__
                    ),
                )
                return _auth_failed_redirect()

            # ``HTTPException`` subclasses store the description on
            # ``.message`` and don't pass it to ``Exception.__init__``,
            # so ``str(exc)`` (and thus the traceback's tail line) is
            # empty. Pull the descriptive text out explicitly so
            # operators reading logs see e.g. "The Assertion of the
            # Response is not signed and the SP requires it" instead
            # of a bare exception type.
            detail = getattr(exc, "message", None) or str(exc) or type(exc).__name__
            logger.exception("SSO callback %s failed: %s", fn.__name__, detail)
            return _auth_failed_redirect()

    return wrapper


async def _resolve_external_user(
    session, username: str, expected_source: AuthProviderEnum
) -> Optional[User]:
    """Find an existing USER principal by ``name`` for an SSO login and
    enforce that it originated from the expected provider.

    The lookup is scoped to ``kind=USER`` so a same-named ORG / GROUP
    row can't be mistaken for the calling user. Returning ``None`` lets
    the caller fall through to provisioning a fresh row.

    The ``source`` match is a security check, not a convenience one:
    without it, an attacker who controls ``username`` on *any* enabled
    IdP could hand themselves the session of an existing local-admin
    / OIDC / SAML user with the same name. The mismatch message
    stays silent about *which* provider owns the name so it doesn't
    leak that to an unauthenticated caller.
    """
    user = await User.first_by_fields(
        session=session, fields={"name": username, "kind": PrincipalType.USER}
    )
    if user and user.source != expected_source:
        raise ConflictException(
            message=(
                "An account with this username already exists from a different "
                "authentication source. Please contact an administrator to "
                "link or convert it."
            )
        )
    return user


async def _resolve_or_provision_external_user(
    session,
    username: str,
    expected_source: AuthProviderEnum,
    *,
    display_name: str = "",
    avatar_url: Optional[str] = None,
    is_active: bool = True,
    revision: Optional[int] = None,
):
    """Resolve an SSO-callback user, provisioning a new principal row
    when the username is new.

    :class:`ConflictException` from :func:`_resolve_external_user`
    propagates unchanged; the SSO callback wrapper
    :func:`_sso_callback_errors_to_redirect` converts it into a
    browser-friendly redirect. The three callbacks share this helper
    so the resolve-or-create idiom (and the source-mismatch check
    inside it) stays identical across providers.
    """
    if not isinstance(username, str) or not username.strip():
        raise UnauthorizedException(message="Missing SSO username")
    if revision is not None:
        from gpustack.server.settings.service import lock_revision

        # Keep the current-read lock through lookup and User.create's commit.
        if await lock_revision(session, "authentication") != revision:
            raise UnauthorizedException(message="SSO configuration changed")
    user = await _resolve_external_user(session, username, expected_source)
    if user is not None:
        return user
    # Provisioned rather than created by an administrator, so the class a
    # new user is given has to be named here too: the default.
    default_class = await default_request_priority_class(session)
    user_info = User(
        kind=PrincipalType.USER,
        name=username,
        display_name=display_name or username,
        avatar_url=avatar_url,
        is_admin=False,
        is_active=is_active,
        source=expected_source,
        request_priority_class_id=default_class.id if default_class else None,
    )
    return await User.create(session, user_info)


def _saml_response_signature_kinds(xml_bytes: bytes) -> "tuple[bool, bool]":
    """Report which SAML signature elements are present on the raw
    response — as ``(response_signed, assertion_signed)``.

    Presence-only inspection: does *not* validate the signature, only
    checks the DOM shape. The toolkit does the actual crypto check
    once the corresponding ``wantMessagesSigned`` / ``wantAssertionsSigned``
    flag is set, and rejects a faked ``<ds:Signature>`` element there.

    The toolkit's two ``wantX`` knobs are directional — "reject if
    this position is unsigned" — so there's no direct way to express
    "either position signed is fine". Different IdPs sign different
    combinations, so the callback flips the flag matching whichever
    signature is actually present.

    XXE-safe parser: this is the callback's first read of attacker-
    controlled bytes, and needs the same hardening the toolkit applies
    internally.
    """
    parser = etree.XMLParser(resolve_entities=False, no_network=True, load_dtd=False)
    try:
        root = etree.fromstring(xml_bytes, parser=parser)
    except etree.XMLSyntaxError:
        return (False, False)
    ns = {
        "ds": "http://www.w3.org/2000/09/xmldsig#",
        "saml": "urn:oasis:names:tc:SAML:2.0:assertion",
    }
    response_signed = root.find("ds:Signature", ns) is not None
    assertion_signed = root.find(".//saml:Assertion/ds:Signature", ns) is not None
    return (response_signed, assertion_signed)


def _saml_unsigned_escape_hatch(config: Config) -> bool:
    """Whether the operator has explicitly opted the callback out of
    signature verification via ``--saml-security``.

    Only the exact combination of *both* ``wantAssertionsSigned`` and
    ``wantMessagesSigned`` set to ``False`` counts — a missing key or
    a half-opt-out doesn't. Intended purely for local IdP-integration
    testing (e.g. Keycloak with all three signing switches off) where
    turning on signing is inconvenient; enabling this mode makes the
    /auth/saml/callback endpoint accept forged SAMLResponses from any
    client.
    """
    try:
        operator_security = json.loads(config.saml_security)
    except (TypeError, ValueError):
        return False
    return (
        operator_security.get("wantAssertionsSigned") is False
        and operator_security.get("wantMessagesSigned") is False
    )


def _extract_saml_attributes_unsigned(xml_bytes: bytes) -> Dict:
    """Pull NameID + attributes out of the assertion without any
    signature check. Used by the testing escape hatch — see
    :func:`_saml_unsigned_escape_hatch`.

    XXE-safe parser so "signature off" doesn't double as an XXE hole.

    Output shape matches what the toolkit's ``get_attributes()``
    yields after we collapse single-item lists, so the callback code
    downstream doesn't need to branch: bare string for single-valued
    attributes, list for multi-valued.
    """
    parser = etree.XMLParser(resolve_entities=False, no_network=True, load_dtd=False)
    root = etree.fromstring(xml_bytes, parser=parser)
    ns = {"saml": "urn:oasis:names:tc:SAML:2.0:assertion"}

    nameid_elem = root.find(".//saml:NameID", ns)
    nameid = nameid_elem.text if nameid_elem is not None else ""

    attributes: Dict = {"name_id": nameid}
    for attr in root.iterfind(".//saml:Attribute", ns):
        attr_name = attr.get("Name")
        if not attr_name:
            continue
        values = [
            v.text
            for v in attr.iterfind("saml:AttributeValue", ns)
            if v.text is not None
        ]
        # Multiple ``<Attribute Name="X">`` elements with the same
        # Name are valid multi-valued SAML — merge values into one
        # list rather than overwriting.
        existing = attributes.get(attr_name)
        if existing is None:
            attributes[attr_name] = values[0] if len(values) == 1 else values
        else:
            merged = existing if isinstance(existing, list) else [existing]
            merged.extend(values)
            attributes[attr_name] = merged
    return attributes


def _saml_settings(config: Config, *, xml_bytes: Optional[bytes] = None) -> Dict:
    """Assemble the OneLogin toolkit's SP+IdP settings dict.

    The toolkit ships with both ``wantAssertionsSigned`` and
    ``wantMessagesSigned`` defaulted to ``False``, and ``strict=True``
    on its own doesn't enforce either — so an unsigned (i.e. forged)
    assertion would pass. Two-step policy on those flags:

    * **Adaptive detection** (callback path only, when ``xml_bytes``
      is given): flip ``wantMessagesSigned`` / ``wantAssertionsSigned``
      to match whichever ``<ds:Signature>`` is actually present. Lets
      IdPs that sign only the outer ``<Response>`` and IdPs that sign
      only the inner ``<Assertion>`` both work without any operator
      config. An operator's explicit setting always wins — a strict
      deployment can require Assertion signing regardless.

    * **Floor** (applied last): if neither ends up True, force
      ``wantAssertionsSigned=True``. Layered strictness (encrypted
      NameID, both-signed, …) is available via ``--saml-security``.
    """
    operator_security = json.loads(config.saml_security)
    security = dict(operator_security)
    if xml_bytes is not None:
        response_signed, assertion_signed = _saml_response_signature_kinds(xml_bytes)
        if "wantMessagesSigned" not in operator_security and response_signed:
            security["wantMessagesSigned"] = True
        if "wantAssertionsSigned" not in operator_security and assertion_signed:
            security["wantAssertionsSigned"] = True
    # Floor: if neither ``wantX`` ends up True, force
    # ``wantAssertionsSigned=True`` so an unsigned response is refused.
    if not security.get("wantAssertionsSigned") and not security.get(
        "wantMessagesSigned"
    ):
        security["wantAssertionsSigned"] = True
    # Default-tolerate duplicate ``<Attribute Name="X">`` elements in
    # the assertion (values are merged into one list). SAML allows
    # multi-valued attributes as either repeated ``<AttributeValue>``
    # or repeated ``<Attribute>`` — Keycloak's default mappers emit
    # the latter (role list + role name mappers both write ``Role``),
    # and the toolkit's out-of-box behaviour is to reject that.
    # Rejecting isn't a security control, it's a compatibility knob:
    # operators can still opt into strict mode via ``--saml-security``.
    security.setdefault("allowRepeatAttributeName", True)
    return {
        "strict": True,
        "sp": {
            "entityId": config.saml_sp_entity_id,
            "assertionConsumerService": {
                "url": config.saml_sp_acs_url,
                "binding": "urn:oasis:names:tc:SAML:2.0:bindings:HTTP-Redirect",
            },
            "singleLogoutService": {
                "url": config.saml_sp_slo_url,
                "binding": "urn:oasis:names:tc:SAML:2.0:bindings:HTTP-Redirect",
            },
            "x509cert": config.saml_sp_x509_cert,
            "privateKey": config.saml_sp_private_key,
        },
        "idp": {
            "entityId": config.saml_idp_entity_id,
            "singleSignOnService": {
                "url": config.saml_idp_server_url,
                "binding": "urn:oasis:names:tc:SAML:2.0:bindings:HTTP-Redirect",
            },
            "singleLogoutService": {
                "url": config.saml_idp_logout_url,
                "binding": "urn:oasis:names:tc:SAML:2.0:bindings:HTTP-Redirect",
            },
            "x509cert": config.saml_idp_x509_cert,
        },
        "security": security,
    }


async def _auth_snapshot(
    request: Request, session: SessionDep
) -> Tuple[Optional[int], Config]:
    try:
        revision, config = await resolve_authentication(
            session, request.app.state.server_config
        )
        if revision is not None:
            # Release the read transaction before contacting the IdP. Callbacks
            # lock and recheck this revision before looking up the account.
            await session.rollback()
        return revision, config
    except Exception as exc:
        # A broken online record must never reactivate another provider.
        # Driver and validation messages may contain credentials.
        logger.error("Failed to resolve SSO settings (%s)", type(exc).__name__)
        raise ServiceUnavailableException(
            message="SSO configuration unavailable"
        ) from None


# FastAPI caches this dependency for both the sub-router gate and its handler.
AuthDep = Annotated[Tuple[Optional[int], Config], Depends(_auth_snapshot)]


def _provider_gate(provider: AuthProviderEnum):
    """Allow only the active provider. Redirect superseded callbacks to login.

    Attached at the sub-router level (see ``oidc_router`` / ``saml_router``
    / ``cas_router``) so every current *and future* route under it is
    gated without the handler having to remember — the check can't be
    accidentally dropped when a new SSO route is added.

    ``Config.init_auth`` resolves ``external_auth_type`` to at most one
    provider (OIDC → SAML → CAS precedence), so gating each route group
    on its own provider closes it on every other deployment. This
    matters because the callbacks parse attacker-supplied IdP payloads
    (a SAML ``SAMLResponse``, an OIDC token exchange, a CAS service
    ticket) — leaving them live where the provider was never enabled is
    needless attack surface.
    """

    def _dependency(request: Request, snapshot: AuthDep) -> None:
        revision, config = snapshot
        if config.external_auth_type != provider:
            if revision is not None and request.url.path.endswith("/callback"):
                raise HTTPException(
                    status_code=303, headers={"Location": AUTH_FAILED_LOGIN_URL}
                )
            raise BadRequestException(message=f"{provider.value} is not configured")

    return _dependency


# One sub-router per external provider, each gated by ``_provider_gate``
# so the whole provider's route group is closed unless that provider is
# the configured active one. Included into ``router`` at the bottom of
# the module.
oidc_router = APIRouter(dependencies=[Depends(_provider_gate(AuthProviderEnum.OIDC))])
saml_router = APIRouter(dependencies=[Depends(_provider_gate(AuthProviderEnum.SAML))])
cas_router = APIRouter(dependencies=[Depends(_provider_gate(AuthProviderEnum.CAS))])


# Upper bound for a SAML message received through the HTTP-Redirect binding,
# both as base64 text and once inflated to XML. Real IdP messages stay in the
# KiB range, and even responses carrying large group lists remain well below
# 1 MiB. The bound keeps a DEFLATE bomb (about 1000:1) sent by an
# unauthenticated caller from expanding into gigabytes before any signature
# is checked.
SAML_REDIRECT_MESSAGE_MAX_BYTES = 2 * 1024 * 1024


def _check_saml_redirect_message_length(value: str) -> None:
    if len(value) > SAML_REDIRECT_MESSAGE_MAX_BYTES:
        raise BadRequestException(message="SAML message is too large")


def _inflate_saml_redirect_message(value: str) -> bytes:
    """Decode an HTTP-Redirect binding SAML message (base64 of raw DEFLATE)
    into XML bytes, refusing oversized input or output.

    Raises:
        BadRequestException: The encoded message exceeds the size limit.
        ValueError: The inflated message exceeds the size limit.
        zlib.error: The decoded bytes are not a complete DEFLATE stream.
    """
    _check_saml_redirect_message_length(value)
    return inflate_data(safe_b64decode(value), max_size=SAML_REDIRECT_MESSAGE_MAX_BYTES)


def _check_saml_slo_message_size(query_params) -> None:
    """Refuse an oversized or repeated HTTP-Redirect Single Logout message
    before python3-saml sees it.

    ``process_slo`` inflates ``SAMLRequest`` / ``SAMLResponse`` from the
    query string with an unbounded ``zlib.decompress`` before checking any
    signature, so the same message is decoded the way the toolkit does it
    (plain ``base64.b64decode``) and inflated with a bound first. The
    toolkit only reads the last value of each parameter, so a repeated
    parameter is refused before any value is inflated.

    Raises:
        BadRequestException: A message parameter is repeated, or an encoded
            message exceeds the size limit.
        ValueError: An inflated message exceeds the size limit.
    """
    keys = ("SAMLRequest", "SAMLResponse")
    for key in keys:
        if len(query_params.getlist(key)) > 1:
            raise BadRequestException(message=f"Duplicate {key} parameter")
    for key in keys:
        value = query_params.get(key)
        if value is None:
            continue
        _check_saml_redirect_message_length(value)
        try:
            decoded = base64.b64decode(value)
        except ValueError:
            # The toolkit cannot decode it either, so never inflates it.
            continue
        try:
            inflate_data(decoded, max_size=SAML_REDIRECT_MESSAGE_MAX_BYTES)
        except zlib.error:
            # Not a DEFLATE stream: the toolkit falls back to the decoded
            # bytes, which the length check already bounds.
            continue


async def init_saml_auth(request: Request, config: Config):
    """
    Initialize SAML authentication configuration.
    """
    form_data = await request.form()
    req = {
        "http_host": request.client.host,
        "script_name": request.url.path,
        "get_data": dict(request.query_params),
        "post_data": dict(form_data),
    }
    return OneLogin_Saml2_Auth(req, _saml_settings(config))


_SAML_FLOW = "gpustack_saml_state"
_CAS_FLOW = "gpustack_cas_state"


def _session_marker(revision: Optional[int]) -> str:
    return "true" if revision is None else f"settings.{revision}"


def _sign_flow(
    config: Config, revision: int, nonce: str, issued: Optional[int] = None
) -> str:
    # Shared signing key lets a different replica finish the same login.
    payload = f"settings.{issued or int(time.time())}.{nonce}"
    message = f"sso-flow:{config.external_auth_type}:{revision}:{payload}"
    signature = hmac.digest(config.jwt_secret_key.encode(), message.encode(), "sha256")
    return f"{payload}.{signature.hex()}"


def _verify_flow(config: Config, revision: int, flow: Optional[str]) -> str:
    parts = (flow or "").split(".")
    if len(parts) == 4 and parts[1].isdigit() and parts[2]:
        issued = int(parts[1])
        expected = _sign_flow(config, revision, parts[2], issued)
        # A different replica may be slightly behind the issuing Server.
        if -30 <= time.time() - issued <= 600 and hmac.compare_digest(flow, expected):
            return parts[2]
    raise UnauthorizedException(message="Invalid or expired SSO state")


def _sso_client(config: Config, revision: Optional[int], url: str):
    if revision is not None:
        return SSOClient()
    verify = (
        False if config.external_auth_insecure_skip_tls_verify else make_ssl_context()
    )
    return httpx.AsyncClient(
        timeout=timeout, verify=verify, trust_env=use_proxy_env_for_url(url)
    )


# SAML login and callback endpoints


@saml_router.get("/saml/login")
async def saml_login(request: Request, snapshot: AuthDep):
    revision, config = snapshot
    auth = await init_saml_auth(request, config)
    response = RedirectResponse(url=auth.login())
    if revision is not None:
        flow = _sign_flow(config, revision, auth.get_last_request_id())
        response.set_cookie(
            _SAML_FLOW, flow, httponly=True, secure=True, samesite="none", max_age=600
        )
    return response


def _saml_request_bound(
    auth: OneLogin_Saml2_Auth, request_id: str, response_signed: bool
) -> bool:
    if auth.get_last_response_in_response_to() != request_id:
        return False
    if response_signed:
        return True

    # Only the assertion is signed. Use the toolkit's validated, decrypted
    # assertion and require the binding on every eligible bearer confirmation,
    # since the toolkit does not expose which one passed its other checks.
    root = OneLogin_Saml2_XML.to_etree(auth.get_last_response_xml())
    ns = OneLogin_Saml2_Constants.NSMAP
    assertion = root.find("saml:Assertion", ns)
    if (
        assertion is None
        or not assertion.get("ID")
        or assertion.get("ID") != auth.get_last_assertion_id()
    ):
        return False
    confirmations = [
        data
        for node in assertion.findall("saml:Subject/saml:SubjectConfirmation", ns)
        if not node.get("Method")
        or node.get("Method") == OneLogin_Saml2_Constants.CM_BEARER
        for data in node.findall("saml:SubjectConfirmationData", ns)
    ]
    return bool(confirmations) and all(
        data.get("InResponseTo") == request_id for data in confirmations
    )


def _process_saml_response(
    auth: OneLogin_Saml2_Auth, request_id: Optional[str], response_signed: bool
) -> None:
    auth.process_response(request_id=request_id)
    errors = auth.get_errors()
    if errors:
        if request_id:
            raise _SAMLCallbackError("SAML response validation failed")
        raise UnauthorizedException(
            message="SAML response validation failed: "
            + (auth.get_last_error_reason() or ", ".join(errors))
        )
    if not auth.is_authenticated():
        raise _SAMLCallbackError("SAML response is not authenticated")
    if request_id and not _saml_request_bound(auth, request_id, response_signed):
        raise _SAMLCallbackError("Invalid SAML response binding")


async def _saml_response_attributes(
    request: Request, config: Config, revision: Optional[int]
) -> Dict:
    request_id = None
    if revision is not None:
        request_id = _verify_flow(config, revision, request.cookies.get(_SAML_FLOW))
    elif _SAML_FLOW in request.cookies:
        raise UnauthorizedException(message="SSO configuration changed")

    # Normalise the SAMLResponse to plain base64 (HTTP-POST binding
    # shape) so the OneLogin toolkit can consume it via
    # ``request_data['post_data']``. The HTTP-Redirect binding (GET)
    # additionally DEFLATE-compresses the assertion, which the
    # toolkit doesn't unwrap on its own — inflate here and re-encode.
    if request.method == "GET":
        raw = request.query_params.get("SAMLResponse", "")
        xml_bytes = _inflate_saml_redirect_message(raw)
        saml_response = base64.b64encode(xml_bytes).decode("ascii")
    else:
        form_data = await request.form()
        saml_response = form_data.get("SAMLResponse", "")
        xml_bytes = safe_b64decode(saml_response) if saml_response else b""

    if _saml_unsigned_escape_hatch(config):
        # ``OneLogin_Saml2_Auth`` has a hard-coded "at least one
        # signature element must be present" check (``response.py``
        # ``No Signature found``) that fires regardless of the ``wantX``
        # flags, so the escape hatch has to bypass the toolkit
        # entirely rather than adjust its settings.
        logger.warning(
            "SAML signature verification is disabled via --saml-security "
            "(both wantAssertionsSigned and wantMessagesSigned set to false). "
            "Any client can log in as any user by posting a forged "
            "SAMLResponse. Do NOT use in production."
        )
        attributes = _extract_saml_attributes_unsigned(xml_bytes)
    else:
        # ``current_url`` (used by the toolkit for the ``Destination`` /
        # ``Recipient`` checks) is derived from the operator's
        # configured ``saml_sp_acs_url`` rather than from ``request.url``:
        # behind a reverse proxy or UI dev-server the request the
        # callback sees often has its host/port/scheme rewritten and
        # no longer matches what the IdP signed the assertion for. The
        # ACS URL is what the SP publicly claims to be, so anchoring
        # the check to it is both more reliable and no weaker —
        # Destination binding still prevents a response signed for
        # this SP from being replayed against a *different* SP.
        acs = urlparse(config.saml_sp_acs_url or "")
        req = {
            "http_host": acs.hostname or "",
            "server_port": str(
                acs.port
                if acs.port is not None
                else (443 if acs.scheme == "https" else 80)
            ),
            "https": "on" if acs.scheme == "https" else "off",
            "script_name": acs.path,
            "get_data": dict(request.query_params),
            "post_data": {"SAMLResponse": saml_response},
        }
        settings = _saml_settings(config, xml_bytes=xml_bytes)
        saml_auth = OneLogin_Saml2_Auth(req, settings)
        _process_saml_response(
            saml_auth, request_id, settings["security"].get("wantMessagesSigned", False)
        )

        # Collapse ``dict[str, list[str]]`` (what the toolkit returns)
        # into "bare string for single-valued, list for multi-valued"
        # so downstream code doesn't need to branch on arity — matches
        # the shape ``_extract_saml_attributes_unsigned`` produces.
        attrs_raw = saml_auth.get_attributes()
        attributes = {
            k: (v[0] if isinstance(v, list) and len(v) == 1 else v)
            for k, v in attrs_raw.items()
        }
        attributes["name_id"] = saml_auth.get_nameid()

    return attributes


@saml_router.api_route("/saml/callback", methods=["GET", "POST"])
@_sso_callback_errors_to_redirect
async def saml_callback(
    request: Request, session: SessionDep, snapshot: AuthDep = None
):
    logger.debug("Invoke saml callback.")
    revision, config = snapshot or (None, request.app.state.server_config)

    attributes = await _saml_response_attributes(request, config, revision)
    if config.external_auth_name:
        # If external_auth_name is set, use it as username.
        username = get_saml_attributes(config, attributes, config.external_auth_name)
        if not username:
            # Operator pointed us at a specific attribute, but it
            # isn't present on this assertion. Bail with a clear
            # message instead of letting ``None`` flow into the
            # resolve / create path.
            raise UnauthorizedException(
                message=(
                    f"Username attribute "
                    f"'{config.external_auth_name}' not found in SAML "
                    f"attributes"
                )
            )
    else:
        # Try email or name_id for username if external_auth_name is not set.
        for key in ["email", "emailaddress", "name_id", "nameidentifier"]:
            username = get_saml_attributes(config, attributes, key)
            if username:
                break
        else:
            raise UnauthorizedException(
                message="No valid username found in saml attributes"
            )

    if config.external_auth_full_name and '+' not in config.external_auth_full_name:
        # If external_auth_full_name is set, use it as user's full name.
        full_name = get_saml_attributes(
            config, attributes, config.external_auth_full_name
        )
    elif config.external_auth_full_name:
        # external_auth_full_name is set with concat symbol '+'.
        full_name = ' '.join(
            part
            for field in config.external_auth_full_name.split('+')
            if (part := get_saml_attributes(config, attributes, field.strip()))
        )
    else:
        full_name = ""
        # Try common claims. These are not guaranteed to be present.
        for key in ["displayName", "name"]:
            full_name = get_saml_attributes(config, attributes, key)
            if full_name:
                break

    avatar_url = None
    if config.external_auth_avatar_url:
        avatar_url = get_saml_attributes(
            config, attributes, config.external_auth_avatar_url
        )

    user = await _resolve_or_provision_external_user(
        session,
        username,
        AuthProviderEnum.SAML,
        display_name=full_name or username,
        avatar_url=avatar_url,
        is_active=not config.external_auth_default_inactive,
        revision=revision,
    )

    await authorize_login(request, session, user)
    await _sync_saml_groups_if_enabled(session, user, attributes, config)

    jwt_manager: JWTManager = request.app.state.jwt_manager
    access_token = jwt_manager.create_jwt_token(
        username=user.name,
        user_id=user.id,
    )
    response = RedirectResponse(url='/', status_code=303)
    if revision is not None:
        response.delete_cookie(_SAML_FLOW)
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=access_token,
        httponly=True,
        max_age=jwt_manager.expires_in_seconds,
        expires=jwt_manager.expires_in_seconds,
        samesite="lax",
        secure=request.url.scheme == "https",
    )
    response.set_cookie(
        key=SSO_LOGIN_COOKIE_NAME,
        value=_session_marker(revision),
        httponly=True,
        max_age=jwt_manager.expires_in_seconds,
        expires=jwt_manager.expires_in_seconds,
        samesite="lax",
        secure=request.url.scheme == "https",
    )

    return response


@saml_router.api_route("/saml/logout/callback", methods=["GET", "POST"])
async def saml_logout_callback(request: Request, snapshot: AuthDep = None):
    _, config = snapshot or (None, request.app.state.server_config)
    try:
        await _revoke_session_cookie(request)
    except Exception:
        logger.exception("Failed to revoke session during SAML logout callback")
    try:
        _check_saml_slo_message_size(request.query_params)
        auth = await init_saml_auth(request, config)
        auth.process_slo(False)
    except Exception:
        pass
    response = RedirectResponse(url="/")
    _delete_session_cookies(response, request, include_oidc=False)
    return response


def get_saml_attributes(
    config: Config, attributes: Dict[str, str], name: str
) -> Optional[str]:
    search_keys = []

    if config.saml_sp_attribute_prefix:
        search_keys.append(config.saml_sp_attribute_prefix + name)

    search_keys.extend(
        [
            f"http://schemas.xmlsoap.org/ws/2005/05/identity/claims/{name}",
            name,
        ]
    )

    for key in search_keys:
        if key in attributes:
            return attributes[key]
    return None


def _group_sync_enabled(config: Config) -> bool:
    """Sync runs only when both ``external_auth_group_sync`` is true
    *and* ``external_auth_groups`` is set. The second check prevents
    the silent footgun where the toggle is flipped but the claim
    name was forgotten — every lookup returns ``None`` → empty list
    → sync authoritatively clears the user's provider-sourced
    memberships. Better to skip-with-log than to delete.
    """
    if not config.external_auth_group_sync:
        return False
    if not config.external_auth_groups:
        logger.warning(
            "external_auth_group_sync is on but external_auth_groups "
            "is unset; skipping group sync."
        )
        return False
    return True


async def _sync_oidc_groups_if_enabled(
    session, user, user_data, config: Config
) -> None:
    """OIDC group-sync wrapper. Extracted out of the callback so the
    callback's cyclomatic complexity doesn't push past flake8's
    ceiling — the sync logic itself is one straight-line block but
    the surrounding callback already has 15+ branches handling
    token exchange, error mapping, claim fallbacks, and user
    provisioning.
    """
    if not _group_sync_enabled(config):
        return
    group_names = _coerce_group_claim(user_data.get(config.external_auth_groups))
    await sync_user_group_memberships(
        session, user.id, AuthProviderEnum.OIDC, group_names
    )
    await session.commit()
    # The sync may have added or removed groups, and with them routes the
    # user can reach; the cached accessible-model set no longer holds.
    await delete_accessible_model_cache(user.id)


async def _sync_saml_groups_if_enabled(
    session, user, attributes: Dict[str, str], config: Config
) -> None:
    """SAML counterpart of ``_sync_oidc_groups_if_enabled``. Same
    rationale: keep the callback's complexity below flake8's
    threshold by lifting the sync wrap into its own function."""
    if not _group_sync_enabled(config):
        return
    raw = get_saml_attributes(config, attributes, config.external_auth_groups)
    group_names = _coerce_group_claim(raw)
    await sync_user_group_memberships(
        session, user.id, AuthProviderEnum.SAML, group_names
    )
    await session.commit()
    # The sync may have added or removed groups, and with them routes the
    # user can reach; the cached accessible-model set no longer holds.
    await delete_accessible_model_cache(user.id)


def _coerce_group_claim(raw) -> List[str]:
    """Normalise an OIDC claim / SAML attribute into a list[str].

    IdPs return groups in three shapes:
    - missing key → ``None`` here; we return ``[]`` (user has no groups
      in this provider). In sync mode this clears any existing
      provider-sourced memberships, which is correct for an
      authoritative IdP.
    - single string → wrap to ``[value]``; if the string contains
      commas it's split (some IdPs concatenate this way).
    - list of strings → trimmed copy.

    Non-string entries are dropped, both at the top level and inside
    a list — Group identifiers are strings, numeric group ids
    shouldn't be silently coerced. Empty / whitespace-only entries
    are also dropped; values are trimmed so accidental surrounding
    whitespace from XML / CSV marshalling can't produce two
    "different" Groups for what the admin sees as the same name.
    We do not lower-case or normalise further — case is significant.
    """
    if raw is None:
        return []
    if isinstance(raw, str):
        candidates = raw.split(",") if "," in raw else [raw]
    elif isinstance(raw, (list, tuple, set)):
        candidates = list(raw)
    else:
        # Non-string scalar (int, bool, ...) — reject; same rule we
        # apply to list members below.
        return []
    out: List[str] = []
    for v in candidates:
        if not isinstance(v, str):
            continue
        s = v.strip()
        if s:
            out.append(s)
    return out


# OIDC login and callback endpoints


def _oidc_code_verifier(config: Config, state: str) -> str:
    # Any replica can recover the verifier from the fresh state. Domain
    # separation keeps this use of the shared key distinct from session JWTs.
    if not config.jwt_secret_key:
        raise ValueError("OIDC PKCE requires a nonempty server signing key")
    return hmac.new(
        config.jwt_secret_key.encode(),
        b"oidc-pkce\x00" + state.encode(),
        hashlib.sha256,
    ).hexdigest()


@oidc_router.get("/oidc/login")
async def oidc_login(request: Request, snapshot: AuthDep = None):
    revision, config = snapshot or (None, request.app.state.server_config)
    authorization_endpoint = config.openid_configuration["authorization_endpoint"]
    state = secrets.token_urlsafe(32)
    if revision is not None:
        state = _sign_flow(config, revision, state)
    params = {
        "response_type": "code",
        "client_id": config.oidc_client_id,
        "redirect_uri": config.oidc_redirect_uri,
        "scope": "openid profile email",
        "state": state,
    }
    if config.oidc_pkce:
        verifier = _oidc_code_verifier(config, state)
        digest = hashlib.sha256(verifier.encode("ascii")).digest()
        params["code_challenge"] = base64.urlsafe_b64encode(digest).decode().rstrip("=")
        params["code_challenge_method"] = "S256"
    authUrl = f'{authorization_endpoint}?{urlencode(params)}'

    response = RedirectResponse(url=authUrl)
    response.set_cookie(
        key=OIDC_STATE_COOKIE_NAME,
        value=state,
        httponly=True,
        max_age=600,
        samesite="lax",
        secure=request.url.scheme == "https",
    )
    return response


async def _exchange_oidc_code(
    client: httpx.AsyncClient, token_endpoint: str, data: Dict
) -> Dict:
    # The provider may echo sensitive form fields in its error description.
    try:
        token_res = await client.request("POST", token_endpoint, data=data)
    except httpx.HTTPError as exc:
        raise UnauthorizedException(
            message=f"OIDC token exchange failed ({type(exc).__name__})"
        ) from None
    if token_res.status_code != 200:
        raise UnauthorizedException(
            message=f"OIDC token exchange failed (HTTP {token_res.status_code})"
        )
    return json.loads(token_res.text)


def _is_verified_email_claim(value) -> bool:
    """Return True when an OIDC ``email_verified`` claim explicitly confirms verification."""
    if value is True:
        return True
    return isinstance(value, str) and value.strip().lower() == "true"


def _is_verified_entra_email_claim(value) -> bool:
    """Return True when a Microsoft Entra ``xms_edov`` claim explicitly confirms verification."""
    if value is True:
        return True
    if type(value) is int and value == 1:
        return True
    return isinstance(value, str) and value.strip().lower() in ("true", "1")


def _validate_oidc_email_verification(user_data: Dict) -> None:
    """Reject explicitly unverified OIDC email claims.

    When ``email`` is used to identify an account, an explicitly unverified
    ``email_verified`` or Entra ``xms_edov`` claim must not bind to an existing
    user. Omitted claims remain accepted for single-tenant IdPs that do not
    emit them.
    """
    if "email_verified" in user_data and not _is_verified_email_claim(
        user_data["email_verified"]
    ):
        raise UnauthorizedException(message="OIDC email claim is not verified")
    if "xms_edov" in user_data and not _is_verified_entra_email_claim(
        user_data["xms_edov"]
    ):
        raise UnauthorizedException(message="OIDC email claim is not verified")


def _extract_jwt_payload_claims(token: Optional[str]) -> Optional[Dict]:
    """Decode the payload JSON of a compact JWS returned by the token endpoint.

    Used strictly as an additional deny check for unverified email claims on
    the back-channel ``id_token`` without requiring JWKS verification in
    default ``userinfo_endpoint`` mode. Returns ``None`` for missing,
    malformed, or encrypted (JWE) tokens.
    """
    if not isinstance(token, str):
        return None
    parts = token.split(".")
    if len(parts) != 3 or not parts[1]:
        return None
    try:
        padded = parts[1] + "=" * (-len(parts[1]) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded))
    except (ValueError, TypeError):
        return None
    return payload if isinstance(payload, dict) else None


def _extract_oidc_username(
    user_data: Dict, config: Config, id_token: Optional[str] = None
) -> str:
    """Resolve the GPUStack username from OIDC claims."""
    if config.external_auth_name:
        claim_name = config.external_auth_name
        username = user_data.get(claim_name)
    else:
        # Try common OIDC fields for username if external_auth_name is not set.
        # Ref: https://openid.net/specs/openid-connect-core-1_0.html#rfc.section.18.1.1
        for claim_name in ("email", "sub"):
            candidate = user_data.get(claim_name)
            if isinstance(candidate, str) and candidate.strip():
                username = candidate
                break
        else:
            raise UnauthorizedException(message="No valid username found in user data")

    if not isinstance(username, str) or not username.strip():
        raise UnauthorizedException(message="No valid username found in user data")

    if claim_name == "email":
        _validate_oidc_email_verification(user_data)
        id_token_claims = _extract_jwt_payload_claims(id_token)
        if id_token_claims is not None:
            _validate_oidc_email_verification(id_token_claims)

    return username


def _oidc_state(request: Request, config: Config, revision: Optional[int]) -> str:
    expected_state = request.cookies.get(OIDC_STATE_COOKIE_NAME)
    received_state = request.query_params.get("state")
    if (
        not expected_state
        or not received_state
        or not hmac.compare_digest(expected_state, received_state)
    ):
        raise UnauthorizedException(message="Invalid OIDC state")

    if revision is not None:
        _verify_flow(config, revision, expected_state)
    elif expected_state.startswith("settings."):
        raise UnauthorizedException(message="SSO configuration changed")

    return expected_state


@oidc_router.get("/oidc/callback")
@_sso_callback_errors_to_redirect
async def oidc_callback(
    request: Request, session: SessionDep, snapshot: AuthDep = None
):
    logger.debug("Invoke oidc callback.")
    revision, config = snapshot or (None, request.app.state.server_config)
    query = dict(request.query_params)

    expected_state = _oidc_state(request, config, revision)
    code = query['code']
    data = {
        "grant_type": "authorization_code",
        "code": code,
        "client_id": config.oidc_client_id,
        "client_secret": config.oidc_client_secret,
        "redirect_uri": config.oidc_redirect_uri,
    }
    if config.oidc_pkce:
        data["code_verifier"] = _oidc_code_verifier(config, expected_state)
    token_endpoint = config.openid_configuration["token_endpoint"]
    async with _sso_client(config, revision, token_endpoint) as client:
        res_data = await _exchange_oidc_code(client, token_endpoint, data)
        try:
            # Get user data from token or userinfo endpoint
            user_data = await get_oidc_user_data(client, res_data, config)
            username = _extract_oidc_username(
                user_data, config, id_token=res_data.get("id_token")
            )

            if (
                config.external_auth_full_name
                and '+' not in config.external_auth_full_name
            ):
                full_name = user_data.get(config.external_auth_full_name)
            elif config.external_auth_full_name:
                full_name = ' '.join(
                    [
                        user_data.get(v.strip())
                        for v in config.external_auth_full_name.split('+')
                    ]
                )
            else:
                full_name = user_data.get("name", "")

            if config.external_auth_avatar_url:
                avatar_url = user_data.get(config.external_auth_avatar_url)
            else:
                avatar_url = user_data.get("picture", None)
        except UnauthorizedException:
            raise
        except Exception as exc:
            logger.warning("OIDC user lookup failed (%s)", type(exc).__name__)
            raise UnauthorizedException(message="OIDC user lookup failed") from None
    user = await _resolve_or_provision_external_user(
        session,
        username,
        AuthProviderEnum.OIDC,
        display_name=full_name or username,
        avatar_url=avatar_url,
        is_active=not config.external_auth_default_inactive,
        revision=revision,
    )

    await authorize_login(request, session, user)
    await _sync_oidc_groups_if_enabled(session, user, user_data, config)

    jwt_manager: JWTManager = request.app.state.jwt_manager
    access_token = jwt_manager.create_jwt_token(
        username=user.name,
        user_id=user.id,
    )
    response = RedirectResponse(url='/')
    response.delete_cookie(key=OIDC_STATE_COOKIE_NAME)
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=access_token,
        httponly=True,
        max_age=jwt_manager.expires_in_seconds,
        expires=jwt_manager.expires_in_seconds,
        samesite="lax",
        secure=request.url.scheme == "https",
    )
    try:
        id_token = res_data.get("id_token")
        if id_token:
            response.set_cookie(
                key=OIDC_ID_TOKEN_COOKIE_NAME,
                value=id_token,
                httponly=True,
                max_age=jwt_manager.expires_in_seconds,
                expires=jwt_manager.expires_in_seconds,
                samesite="lax",
                secure=request.url.scheme == "https",
            )
            response.set_cookie(
                key=SSO_LOGIN_COOKIE_NAME,
                value=_session_marker(revision),
                httponly=True,
                max_age=jwt_manager.expires_in_seconds,
                expires=jwt_manager.expires_in_seconds,
                samesite="lax",
                secure=request.url.scheme == "https",
            )
    except Exception:
        logger.warning("Failed to set id_token cookie")
    return response


# CAS (Central Authentication Service) — protocol 2.0 / 3.0
#
# Login flow is a browser redirect to ``{cas_server_url}/login?service=…``;
# the CAS server hands the browser back to ``/auth/cas/callback?ticket=…``,
# we exchange the ticket via ``serviceValidate``, parse the XML response,
# and provision / sign in the user. CAS validation responses come back
# with or without the ``cas:`` XML namespace depending on server version
# — we try both.

_CAS_NS = {"cas": "http://www.yale.edu/tp/cas"}


def _cas_find(elem: etree._Element, local_name: str) -> Optional[etree._Element]:
    """Look up a CAS XML child by local name, namespace-or-not."""
    found = elem.find(f"cas:{local_name}", _CAS_NS)
    if found is None:
        found = elem.find(local_name)
    return found


def _add_cas_attribute(
    target: Dict[str, "str | List[str]"], name: str, value: str
) -> None:
    """Record ``value`` under ``name`` in ``target``. CAS 3.0 emits
    repeated XML elements for multi-valued attributes (``groups``,
    ``roles``, …) — lift the dict entry to a list on the second value
    so we preserve the whole set instead of silently overwriting."""
    existing = target.get(name)
    if existing is None:
        target[name] = value
    elif isinstance(existing, list):
        existing.append(value)
    else:
        target[name] = [existing, value]


def _cas_flow_service(service: str, flow: str) -> str:
    # The ticket is bound to this exact service, including the login nonce.
    from gpustack.utils.url_security import validate_http_url

    try:
        validate_http_url(
            service, allowed_schemes=("https",), allow_query=False, allow_fragment=False
        )
    except ValueError:
        raise BadRequestException(message="Invalid CAS callback URL") from None
    return f"{service}?{_CAS_FLOW}={flow}"


def _cas_service_url(request: Request, config: Config) -> str:
    """Build the ``service`` URL sent to the CAS server. The exact
    value must match between ``/login`` and ``serviceValidate``, so
    derive it from one source.

    The value comes strictly from operator configuration: explicit
    ``cas_callback_url`` override first, otherwise
    ``{server_external_url}/<callback path>``. Request headers such as
    ``Host`` or ``X-Forwarded-Host`` are never consulted, so a caller
    cannot validate a CAS ticket bound to another host against this
    server.
    """
    cas_callback_url = (config.cas_callback_url or "").strip()
    if cas_callback_url:
        return cas_callback_url
    server_external_url = (config.server_external_url or "").strip()
    if server_external_url:
        callback_path = request.app.url_path_for("cas_callback")
        return f"{server_external_url.rstrip('/')}{callback_path}"
    raise InternalServerErrorException(
        message=(
            "CAS authentication requires either 'cas_callback_url' or "
            "'server_external_url' to be configured."
        )
    )


def _cas_logout_url(config: Config) -> str:
    """Build the CAS Single Sign-Out URL using only operator-configured
    URLs so request headers cannot redirect logout to an untrusted host.
    """
    base = config.cas_server_url.rstrip("/")
    redirect_uri = (config.server_external_url or "").strip()
    if not redirect_uri:
        cas_callback_url = (config.cas_callback_url or "").strip()
        if cas_callback_url:
            parsed = urlparse(cas_callback_url)
            if parsed.scheme and parsed.netloc:
                redirect_uri = f"{parsed.scheme}://{parsed.netloc}/"
    if redirect_uri:
        return f"{base}/logout?service={quote(redirect_uri, safe='')}"
    return f"{base}/logout"


async def validate_cas_ticket(
    client: httpx.AsyncClient,
    ticket: str,
    service: str,
    config: Config,
) -> Dict[str, "str | List[str]"]:
    """Exchange a CAS service ticket for the authenticated user's
    attributes. Raises ``UnauthorizedException`` on any failure mode
    (network, malformed XML, ``authenticationFailure`` element, missing
    ``cas:user``).
    """
    validate_endpoint = config.cas_validate_endpoint or "/p3/serviceValidate"
    # Tolerate operators omitting the leading slash on the configured
    # endpoint — otherwise ``{base}{endpoint}`` glues ``/cas`` and
    # ``p3/serviceValidate`` into ``/casp3/serviceValidate``.
    if not validate_endpoint.startswith("/"):
        validate_endpoint = "/" + validate_endpoint
    base = config.cas_server_url.rstrip("/")
    # ``safe=''`` so slashes in the service URL are percent-encoded —
    # strict CAS servers / reverse proxies can reject raw ``/`` inside
    # a query-parameter value.
    validate_url = (
        f"{base}{validate_endpoint}"
        f"?ticket={quote(ticket, safe='')}"
        f"&service={quote(service, safe='')}"
    )
    logger.debug("Validating CAS service ticket")

    try:
        response = await client.get(validate_url)
        response.raise_for_status()
    except httpx.HTTPStatusError as e:
        raise UnauthorizedException(
            message=f"CAS validation HTTP error: {e.response.status_code}"
        ) from None
    except httpx.HTTPError as e:
        raise UnauthorizedException(
            message=f"CAS validation request failed: {type(e).__name__}"
        ) from None

    try:
        # Parse the raw bytes so the XML declaration's ``encoding=``
        # is respected (httpx-decoded ``.text`` may use the HTTP
        # Content-Type charset or chardet, which can disagree with
        # what the document declares).
        #
        # ``lxml`` resolves entities and loads external DTDs by
        # default — neither is needed for CAS responses, and both
        # widen the XXE attack surface. Disable explicitly.
        parser = etree.XMLParser(
            resolve_entities=False, no_network=True, load_dtd=False
        )
        root = etree.fromstring(response.content, parser=parser)
    except etree.XMLSyntaxError as e:
        line, column = e.position
        raise UnauthorizedException(
            message=f"Failed to parse CAS response at line {line}, column {column}"
        ) from None

    success_elem = _cas_find(root, "authenticationSuccess")
    if success_elem is None:
        failure_elem = _cas_find(root, "authenticationFailure")
        if failure_elem is not None:
            code = failure_elem.get("code")
            known_codes = {
                "INVALID_REQUEST",
                "INVALID_TICKET",
                "INVALID_SERVICE",
                "INTERNAL_ERROR",
            }
            # The CAS server's free-form error message can echo the ticket.
            safe_code = code if code in known_codes else "UNKNOWN"
            raise UnauthorizedException(
                message=f"CAS authentication failed: {safe_code}"
            )
        raise UnauthorizedException(
            message="CAS authentication failed: invalid response"
        )

    user_data: Dict[str, "str | List[str]"] = {}
    user_elem = _cas_find(success_elem, "user")
    if user_elem is not None and user_elem.text:
        user_data["username"] = user_elem.text.strip()

    attributes_elem = _cas_find(success_elem, "attributes")
    if attributes_elem is not None:
        for child in attributes_elem:
            # ``lxml`` exposes XML comments / processing instructions
            # via a non-string ``tag`` (the ``etree.Comment`` factory
            # itself). Skip those so we don't ``AttributeError`` on
            # ``.split`` and crash the whole login flow.
            if not isinstance(child.tag, str):
                continue
            if not child.text:
                continue
            # Strip ``{namespace}`` prefix from the tag if present so
            # callers can address attributes by their unqualified name.
            local_name = child.tag.split("}", 1)[-1]
            _add_cas_attribute(user_data, local_name, child.text.strip())

    if not user_data.get("username"):
        raise UnauthorizedException(message="No username found in CAS response")

    return user_data


@cas_router.get("/cas/login")
async def cas_login(request: Request, snapshot: AuthDep = None):
    revision, config = snapshot or (None, request.app.state.server_config)
    service = _cas_service_url(request, config)
    base = config.cas_server_url.rstrip("/")
    if revision is not None:
        flow = _sign_flow(config, revision, secrets.token_urlsafe(32))
        service = _cas_flow_service(service, flow)
    response = RedirectResponse(url=f"{base}/login?service={quote(service, safe='')}")
    if revision is not None:
        response.set_cookie(_CAS_FLOW, flow, httponly=True, secure=True, max_age=600)
    return response


@cas_router.get("/cas/callback")
@_sso_callback_errors_to_redirect
async def cas_callback(request: Request, session: SessionDep, snapshot: AuthDep = None):
    logger.debug("Invoke CAS callback.")
    revision, config = snapshot or (None, request.app.state.server_config)

    ticket = request.query_params.get("ticket")
    if not ticket:
        raise BadRequestException(message="Missing CAS ticket parameter")

    service = _cas_service_url(request, config)
    flow = request.query_params.get(_CAS_FLOW)
    if revision is not None:
        _verify_flow(config, revision, flow)
        if not hmac.compare_digest(request.cookies.get(_CAS_FLOW, ""), flow):
            raise UnauthorizedException(message="Invalid CAS state")
        service = _cas_flow_service(service, flow)
    elif flow:
        raise UnauthorizedException(message="SSO configuration changed")
    async with _sso_client(config, revision, config.cas_server_url) as client:
        user_data = await validate_cas_ticket(client, ticket, service, config)

    def _first(value):
        """Pick the first entry when an attribute came back as a list
        (CAS 3.0 multi-valued attributes), otherwise return as-is.
        Username / full name / avatar URL all have single-valued
        semantics — silently collapsing extras is the right call here;
        future group sync will want the full list and read raw."""
        if isinstance(value, list):
            return value[0] if value else None
        return value

    username_attr = config.cas_username_attribute
    username = _first(
        user_data.get(username_attr) if username_attr else user_data.get("username")
    )
    if not username:
        raise UnauthorizedException(
            message="Failed to extract username from CAS response"
        )

    full_name = ""
    if config.cas_full_name_attribute:
        full_name = _first(user_data.get(config.cas_full_name_attribute, "")) or ""
    elif "displayName" in user_data:
        full_name = _first(user_data.get("displayName", "")) or ""

    avatar_url: Optional[str] = None
    if config.cas_avatar_attribute:
        avatar_url = _first(user_data.get(config.cas_avatar_attribute))

    user = await _resolve_or_provision_external_user(
        session,
        username,
        AuthProviderEnum.CAS,
        display_name=full_name or username,
        avatar_url=avatar_url,
        is_active=not config.external_auth_default_inactive,
        revision=revision,
    )

    await authorize_login(request, session, user)
    jwt_manager: JWTManager = request.app.state.jwt_manager
    access_token = jwt_manager.create_jwt_token(
        username=user.name,
        user_id=user.id,
    )
    response = RedirectResponse(url="/")
    if revision is not None:
        response.delete_cookie(_CAS_FLOW)
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=access_token,
        httponly=True,
        max_age=jwt_manager.expires_in_seconds,
        expires=jwt_manager.expires_in_seconds,
        samesite="lax",
        secure=request.url.scheme == "https",
    )
    response.set_cookie(
        key=SSO_LOGIN_COOKIE_NAME,
        value=_session_marker(revision),
        httponly=True,
        max_age=jwt_manager.expires_in_seconds,
        expires=jwt_manager.expires_in_seconds,
        samesite="lax",
        secure=request.url.scheme == "https",
    )
    return response


# Local authentication endpoints


@router.post("/login")
async def login(
    request: Request,
    response: Response,
    session: SessionDep,
    username: Annotated[str, Form()] = "",
    password: Annotated[str, Form()] = "",
):
    user = await authenticate_user(session, username, password)
    await authorize_login(request, session, user)
    jwt_manager: JWTManager = request.app.state.jwt_manager
    access_token = jwt_manager.create_jwt_token(
        username=user.name,
        user_id=user.id,
    )
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=access_token,
        httponly=True,
        max_age=jwt_manager.expires_in_seconds,
        expires=jwt_manager.expires_in_seconds,
        samesite="lax",
        secure=request.url.scheme == "https",
    )


_REVOCATION_EXPIRY_MARGIN = timedelta(minutes=5)


async def _revoke_session_cookie(request: Request) -> None:
    """Record a valid, non-expired session cookie in the revocation table.

    Invalid, malformed, or already-expired cookies are ignored without writing
    to the database. Retention extends past ``max(token_exp, now + expires_delta)``
    with a small margin so in-flight renewals and cross-node clock skew do not
    outlive the revocation record before cleanup runs.
    """
    token = request.cookies.get(SESSION_COOKIE_NAME)
    if not isinstance(token, str) or not token:
        return
    app = getattr(request, "app", None)
    jwt_manager = getattr(getattr(app, "state", None), "jwt_manager", None)
    if not isinstance(jwt_manager, JWTManager):
        return
    try:
        payload = jwt_manager.decode_jwt_token(token)
    except Exception:
        return
    if parse_session_jwt_claims(payload) is None:
        return

    now = datetime.now(timezone.utc)
    exp = payload.get("exp")
    if isinstance(exp, (int, float)):
        token_exp = datetime.fromtimestamp(exp, tz=timezone.utc)
    else:
        token_exp = now
    revoke_until = (
        max(token_exp, now + jwt_manager.expires_delta) + _REVOCATION_EXPIRY_MARGIN
    )
    revocation_key = session_revocation_key(payload, token)
    await RevokedSessionService().revoke(revocation_key, revoke_until)


def _delete_session_cookies(
    response: Response, request: Request, *, include_oidc: bool = True
) -> None:
    secure = getattr(getattr(request, "url", None), "scheme", None) == "https"
    cookie_names = [SESSION_COOKIE_NAME]
    if include_oidc:
        cookie_names.append(OIDC_ID_TOKEN_COOKIE_NAME)
    cookie_names.append(SSO_LOGIN_COOKIE_NAME)
    for name in cookie_names:
        response.delete_cookie(
            key=name,
            httponly=True,
            samesite="lax",
            secure=secure,
        )


@router.post("/logout")
async def logout(request: Request, session: SessionDep):
    try:
        await _revoke_session_cookie(request)
    except Exception:
        logger.exception("Failed to revoke session on logout")
        resp = JSONResponse(
            status_code=500,
            content=ErrorResponse(
                code=500,
                reason="InternalServerError",
                message="Failed to terminate session",
            ).model_dump(),
        )
        _delete_session_cookies(resp, request, include_oidc=True)
        return resp

    sso_login = request.cookies.get(SSO_LOGIN_COOKIE_NAME)
    external_logout_url = None
    if sso_login:
        try:
            revision, config = await _auth_snapshot(request, session)
            if sso_login == _session_marker(revision):
                external_logout_url = await _external_logout(request, config)
        except ServiceUnavailableException:
            # Always clear local session cookies, even if the IdP is unavailable.
            pass
    content = json.dumps({"logout_url": external_logout_url}) if sso_login else ""
    resp = Response(content=content, media_type="application/json")
    _delete_session_cookies(resp, request, include_oidc=True)
    return resp


async def _external_logout(request: Request, config: Config) -> Optional[str]:
    external_logout_url = None
    if (
        config.external_auth_type == AuthProviderEnum.OIDC
        and config.openid_configuration
    ):
        end_session_endpoint = config.openid_configuration.get("end_session_endpoint")
        if end_session_endpoint:
            redirect_uri = str(config.server_external_url or request.base_url)
            params = {
                "client_id": config.oidc_client_id,
                "post_logout_redirect_uri": redirect_uri,
                "id_token_hint": request.cookies.get(OIDC_ID_TOKEN_COOKIE_NAME),
            }
            if config.external_auth_post_logout_redirect_key:
                params[config.external_auth_post_logout_redirect_key] = redirect_uri
            query = urlencode({k: v for k, v in params.items() if v})
            external_logout_url = (
                end_session_endpoint if not query else f"{end_session_endpoint}?{query}"
            )
    elif config.external_auth_type == AuthProviderEnum.SAML:
        try:
            auth = await init_saml_auth(request, config)
            redirect_uri = str(config.server_external_url or request.base_url)
            params = {}
            if config.external_auth_post_logout_redirect_key:
                params[config.external_auth_post_logout_redirect_key] = redirect_uri
            external_logout_url = auth.logout(return_to=redirect_uri)
            query = urlencode({k: v for k, v in params.items() if v})
            if query:
                external_logout_url += f"&{query}"
        except Exception:
            logger.error("Failed to get SAML logout url")
            external_logout_url = None
    elif config.external_auth_type == AuthProviderEnum.CAS and config.cas_server_url:
        # CAS Single Sign-Out: the browser hits ``{cas}/logout?service=…``
        # which terminates the CAS session and bounces back to ``service``.
        external_logout_url = _cas_logout_url(config)
    return external_logout_url


@router.post("/update-password")
async def update_password(
    request: Request,
    session: SessionDep,
    user: CurrentUserDep,
    update_in: UpdatePassword,
):
    ok = await change_password(
        session, user.id, update_in.current_password, update_in.new_password
    )
    if not ok:
        raise InvalidException(message="Incorrect current password")

    remove_initial_password_file_if_exists(request.app.state.server_config)


# Public auth providers, in :meth:`Config.init_auth` precedence order.
# Drives ``/auth/config`` so a new provider only needs an entry here and
# a matching ``/auth/<type>/login`` route — the UI renders the SSO
# button from the response without any per-provider conditionals.
_EXTERNAL_AUTH_PROVIDERS = (
    AuthProviderEnum.OIDC,
    AuthProviderEnum.SAML,
    AuthProviderEnum.CAS,
)


@router.get("/config")
async def get_auth_config(
    request: Request, session: SessionDep, snapshot: AuthDep = None
):
    revision, config = snapshot or (None, request.app.state.server_config)

    external_auth = None
    auth_type = config.external_auth_type
    if auth_type in _EXTERNAL_AUTH_PROVIDERS:
        external_auth = {
            "type": auth_type,
            "login_url": f"/auth/{auth_type.lower()}/login",
            # Operator-provided IdP name for the SSO button. Stays
            # ``None`` when unset so the UI renders its own localized
            # "Log in with <protocol>" wording from ``type`` rather than
            # a server-side string no translation can reach. Blank values
            # count as unset — an env var or Helm value that ends up as
            # "" / "   " would otherwise render a nameless button.
            "display_name": (config.external_auth_provider_name or "").strip() or None,
        }
        # Check the browser's scheme in the console. A TLS-terminating proxy
        # may connect to the Server over HTTP even for a secure login.
        if revision is not None and auth_type in (
            AuthProviderEnum.SAML,
            AuthProviderEnum.CAS,
        ):
            external_auth["requires_https"] = True

    req_dict = {
        "external_auth": external_auth,
        "scheduler_validation": getattr(config, "scheduler_validation", None),
        # Deprecated: per-provider booleans kept for UI bundles that
        # pre-date the data-driven ``external_auth`` field. Only the
        # providers that were already public are exposed here — newer
        # providers (e.g. CAS) are advertised solely via
        # ``external_auth``. Remove these once we no longer ship UI
        # builds that read them.
        "is_oidc": auth_type == AuthProviderEnum.OIDC,
        "is_saml": auth_type == AuthProviderEnum.SAML,
    }

    # First-login state is keyed off the shared DB ``require_password_change``
    # flag on the bootstrap admin, so every replica reports it consistently
    # behind a load balancer — a file check would not, since the password file
    # only exists on replicas where it was written / mounted. The retrieval
    # command is only advertised while that password file is still present.
    #
    # Scope the lookup to the default ``admin`` account that bootstrap creates,
    # not any admin: extra admins added later must not resurface the guide, and
    # once the default admin is renamed (only possible after logging in) the
    # first-login window is over.
    #
    # FastAPI always injects a session for real requests; direct (non-FastAPI)
    # callers that only need the external-auth config pass ``session=None`` and
    # skip the first-login lookup.
    if session is None:
        return req_dict

    admin = await User.first_by_fields(
        session=session,
        fields={
            "name": "admin",
            "is_admin": True,
            "kind": PrincipalType.USER,
            "is_active": True,
        },
    )
    if admin and await is_password_change_required(session, admin.id):
        command = _get_initial_password_command(config)
        if command:
            req_dict["first_time_setup"] = True
            req_dict["get_initial_password_command"] = command

    return req_dict


def _get_initial_password_command(config: Config) -> Optional[str]:
    """Command an operator runs to retrieve the machine-generated initial admin
    password, or ``None`` when the password file is no longer present.

    In HA the Helm chart mounts a shared Secret at this path on every replica;
    single-node installs write it there when generating the password.
    """
    initial_password_file = Path(config.data_dir) / "initial_admin_password"
    if not initial_password_file.exists():
        return None
    if os.getenv("KUBERNETES_SERVICE_HOST") is not None:
        pod_name = os.getenv("HOSTNAME", "<pod_name>")
        namespace_file = Path("/var/run/secrets/kubernetes.io/serviceaccount/namespace")
        namespace = (
            namespace_file.read_text().strip()
            if namespace_file.exists()
            else "<namespace>"
        )
        return f"kubectl exec {pod_name} -n {namespace} -- cat {initial_password_file}"
    elif Path("/.dockerenv").exists():
        # Use the Compose service's container name. Docker does not expose
        # the name to the container and its hostname can be an internal ID.
        return shlex.join(
            ["docker", "exec", "gpustack-server", "cat", str(initial_password_file)]
        )
    return f"cat {initial_password_file}"


def remove_initial_password_file_if_exists(config: Config) -> None:
    """Remove the initial admin password file if it exists.

    A shared/read-only mount (e.g. the HA password mounted into every replica)
    may be un-removable; that is fine and not treated as an error. The
    first-login guide hides via the DB ``require_password_change`` flag, not the
    file's presence, so leaving the file in place is harmless.
    """
    initial_password_file = Path(config.data_dir) / "initial_admin_password"
    try:
        initial_password_file.unlink(missing_ok=True)
    except OSError as e:
        logger.debug(f"Left initial password file in place: {e}")


# Mount the per-provider sub-routers. Each carries a ``_provider_gate``
# dependency, so their routes stay closed unless that provider is the
# configured active one.
router.include_router(oidc_router)
router.include_router(saml_router)
router.include_router(cas_router)

"""User claims read from OIDC tokens when ``oidc_skip_userinfo`` is enabled.

Tokens are verified against the provider's JWKS: first with the single key
chosen from the token's ``kid`` or the JWKS order, and only if neither token
verifies that way with every RSA signing key. The ID token must also carry an
expiry, be issued by the configured issuer and be addressed to this client.
Claims of a signed access token are used alone; otherwise the ID token claims
are used, and only then must the ID token pass validation.
"""

import time
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm

from gpustack.api.exceptions import UnauthorizedException
from gpustack.config.config import Config
from gpustack.routes import auth
from gpustack.routes.auth import get_oidc_user_data

ISSUER = "https://idp.example.com/realms/gpustack"
ENTRA_ISSUER = "https://login.microsoftonline.com/{tenantid}/v2.0"
ENTRA_TENANT_ISSUER = "https://login.microsoftonline.com/t1/v2.0"
CLIENT_ID = "gpustack"
CLIENT_SECRET = "gpustack-test-client-secret-0123456789"


@pytest.fixture(scope="module")
def keys():
    return {
        name: rsa.generate_private_key(public_exponent=65537, key_size=2048)
        for name in ("signer", "other")
    }


def _jwk(private_key, **fields) -> dict:
    """Build a public RSA JWK; a field set to None is left out."""
    jwk = RSAAlgorithm.to_jwk(private_key.public_key(), as_dict=True)
    jwk.update(fields)
    return {name: value for name, value in jwk.items() if value is not None}


def _token(key, kid="k1", algorithm="RS256", **claims) -> str:
    """Sign an ID-token-shaped JWT; a claim set to None is left out."""
    now = int(time.time())
    payload = {
        "iss": ISSUER,
        "aud": CLIENT_ID,
        "sub": "alice-id",
        "iat": now,
        "exp": now + 300,
        **claims,
    }
    payload = {name: value for name, value in payload.items() if value is not None}
    headers = {"kid": kid} if kid else None
    return jwt.encode(payload, key, algorithm=algorithm, headers=headers)


def _client(jwks: dict):
    return SimpleNamespace(
        get=AsyncMock(return_value=SimpleNamespace(json=lambda: jwks))
    )


def _config(issuer: str = ISSUER):
    return SimpleNamespace(
        oidc_skip_userinfo=True,
        oidc_client_id=CLIENT_ID,
        oidc_issuer=issuer,
        openid_configuration={
            "jwks_uri": "https://idp.example.com/jwks",
            "issuer": issuer,
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "token_kid, jwks_keys",
    [
        pytest.param(
            "k1",
            [("other", {"use": "enc"}), ("signer", {"kid": "k1"})],
            id="kid-match-beside-key-without-kid",
        ),
        pytest.param(
            None,
            [("other", {"kid": "enc", "use": "enc"}), ("signer", {})],
            id="no-kid-skips-encryption-key",
        ),
        pytest.param(
            None,
            [("other", {"kid": "old"}), ("signer", {"kid": "new"})],
            id="no-kid-tries-each-signing-key",
        ),
        pytest.param(
            None,
            [("other", {"kid": "broken", "n": None}), ("signer", {"kid": "new"})],
            id="no-kid-skips-malformed-key",
        ),
    ],
)
async def test_id_token_is_verified_with_its_signing_key(keys, token_kid, jwks_keys):
    jwks = {"keys": [_jwk(keys[name], **fields) for name, fields in jwks_keys]}

    user_data = await get_oidc_user_data(
        _client(jwks),
        {"id_token": _token(keys["signer"], kid=token_kid)},
        _config(),
    )

    assert user_data["sub"] == "alice-id"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "jwk_fields",
    [
        pytest.param({"kid": "k1", "n": None}, id="key-cannot-be-loaded"),
        pytest.param({"kid": "k2"}, id="no-key-with-token-kid"),
    ],
)
async def test_token_is_rejected_when_no_signing_key_can_be_loaded(
    keys, caplog, jwk_fields
):
    jwks = {"keys": [_jwk(keys["signer"], **jwk_fields)]}

    with pytest.raises(UnauthorizedException):
        await get_oidc_user_data(
            _client(jwks), {"id_token": _token(keys["signer"])}, _config()
        )

    assert "no loadable RSA signing key with kid 'k1'" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "jwks_keys, access_kid, access_claims, id_key, id_kid",
    [
        pytest.param(
            [("other", {"kid": "old"}), ("signer", {"kid": "current"})],
            None,
            {"sub": "user-123"},
            "signer",
            "current",
            id="access-token-without-kid-or-email",
        ),
        pytest.param(
            [("other", {"kid": "old"}), ("signer", {"kid": "current"})],
            None,
            {"sub": "user-123", "email": "alice@example.org"},
            "signer",
            "current",
            id="access-token-without-kid-or-groups",
        ),
        pytest.param(
            [
                ("other", {"kid": "id-key"}),
                ("signer", {"use": "enc"}),
                ("signer", {"kid": "k1"}),
            ],
            "k1",
            {"sub": "user-123"},
            "other",
            "id-key",
            id="access-token-key-after-key-without-kid",
        ),
    ],
)
async def test_id_token_claims_are_used_when_it_verifies_with_its_first_choice_key(
    keys, jwks_keys, access_kid, access_claims, id_key, id_kid
):
    # The access token verifies only after its first-choice key: the first
    # JWKS key when it has no kid, or the key with its kid when no key without
    # a kid comes first. The ID token verifies with its first-choice key, so
    # its claims, including email and groups, identify the user.
    jwks = {"keys": [_jwk(keys[name], **fields) for name, fields in jwks_keys]}
    token_res = {
        "access_token": _token(
            keys["signer"], kid=access_kid, aud="api://resource", **access_claims
        ),
        "id_token": _token(
            keys[id_key], kid=id_kid, email="alice@example.org", groups=["ml"]
        ),
    }

    user_data = await get_oidc_user_data(_client(jwks), token_res, _config())

    assert user_data["sub"] == "alice-id"
    assert user_data["email"] == "alice@example.org"
    assert user_data["groups"] == ["ml"]


@pytest.mark.asyncio
async def test_invalid_id_token_is_rejected_when_it_verifies_with_its_first_choice_key(
    keys,
):
    signer = keys["signer"]
    jwks = {"keys": [_jwk(keys["other"], kid="old"), _jwk(signer, kid="current")]}
    token_res = {
        "access_token": _token(signer, kid=None, aud="api://resource"),
        "id_token": _token(signer, kid="current", aud="another-client"),
    }

    with pytest.raises(UnauthorizedException):
        await get_oidc_user_data(_client(jwks), token_res, _config())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "id_token_args",
    [
        pytest.param({"kid": None, "algorithm": "HS256"}, id="hs256-id-token"),
        pytest.param({"kid": "current", "algorithm": "PS256"}, id="ps256-id-token"),
        pytest.param(None, id="malformed-id-token"),
    ],
)
async def test_id_token_rejected_before_its_signature_is_checked_keeps_key_search(
    keys, id_token_args
):
    # The kid-less access token verifies only with the second JWKS key. An ID
    # token that fails before any signature check says nothing about the
    # provider, so the wider search still verifies the access token.
    signer = keys["signer"]
    jwks = {"keys": [_jwk(keys["other"], kid="old"), _jwk(signer, kid="current")]}
    if id_token_args is None:
        id_token = "not-a-jwt"
    else:
        id_key = CLIENT_SECRET if id_token_args["algorithm"] == "HS256" else signer
        id_token = _token(id_key, **id_token_args)
    token_res = {
        "access_token": _token(
            signer, kid=None, aud="api://resource", sub="alice-login"
        ),
        "id_token": id_token,
    }

    user_data = await get_oidc_user_data(_client(jwks), token_res, _config())

    assert user_data["sub"] == "alice-login"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "token_kid, jwks_keys",
    [
        pytest.param(
            "k1",
            [("other", {"use": "enc"}), ("signer", {"kid": "k1"})],
            id="kid-match-after-key-without-kid",
        ),
        pytest.param(
            None,
            [("other", {"kid": "old"}), ("signer", {"kid": "current"})],
            id="no-kid-signed-by-later-key",
        ),
    ],
)
async def test_access_token_claims_are_used_when_no_first_choice_key_verifies(
    keys, token_kid, jwks_keys
):
    signer = keys["signer"]
    jwks = {"keys": [_jwk(keys[name], **fields) for name, fields in jwks_keys]}
    token_res = {
        "access_token": _token(
            signer, kid=token_kid, aud="api://resource", sub="alice-login"
        ),
        "id_token": _token(signer, kid=token_kid),
    }

    user_data = await get_oidc_user_data(_client(jwks), token_res, _config())

    assert user_data["sub"] == "alice-login"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "access_claims, expected",
    [
        pytest.param(
            {"aud": "api://resource", "sub": "alice-login", "groups": ["ml"]},
            {"sub": "alice-login", "groups": ["ml"], "name": None},
            id="signed-access-token-claims-used-alone",
        ),
        pytest.param(
            None,
            {"sub": "alice-id", "groups": None, "name": "Alice"},
            id="opaque-access-token-falls-back-to-id-token",
        ),
    ],
)
async def test_claims_come_from_signed_access_token_else_id_token(
    keys, access_claims, expected
):
    signer = keys["signer"]
    access_token = (
        "opaque-access-token"
        if access_claims is None
        else _token(signer, **access_claims)
    )
    token_res = {
        "access_token": access_token,
        "id_token": _token(signer, name="Alice"),
    }

    user_data = await get_oidc_user_data(
        _client({"keys": [_jwk(signer, kid="k1")]}), token_res, _config()
    )

    assert {claim: user_data.get(claim) for claim in expected} == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "id_token_args",
    [
        pytest.param(
            {"kid": None, "algorithm": "HS256"},
            id="hs256-id-token-signed-with-client-secret",
        ),
        pytest.param({"aud": "another-client"}, id="id-token-wrong-audience"),
    ],
)
async def test_id_token_is_not_validated_when_access_token_claims_are_used(
    keys, id_token_args
):
    signer = keys["signer"]
    id_key = CLIENT_SECRET if id_token_args.get("algorithm") == "HS256" else signer
    token_res = {
        "access_token": _token(signer, aud="api://resource", sub="alice-login"),
        "id_token": _token(id_key, **id_token_args),
    }

    user_data = await get_oidc_user_data(
        _client({"keys": [_jwk(signer, kid="k1")]}), token_res, _config()
    )

    assert user_data["sub"] == "alice-login"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claims",
    [
        pytest.param({"aud": "another-client"}, id="wrong-audience"),
        pytest.param({"iss": "https://other-idp.example.com"}, id="wrong-issuer"),
        pytest.param({"iss": None}, id="missing-issuer"),
        pytest.param(
            {"iss": "idp.example.com/realms/gpustack"}, id="issuer-without-scheme"
        ),
        pytest.param({"iss": ISSUER + "/"}, id="issuer-with-extra-trailing-slash"),
        pytest.param({"exp": None}, id="missing-expiry"),
    ],
)
async def test_id_token_for_another_client_or_issuer_is_rejected(keys, claims):
    signer = keys["signer"]
    token_res = {
        "access_token": "opaque-access-token",
        "id_token": _token(signer, **claims),
    }

    with pytest.raises(UnauthorizedException):
        await get_oidc_user_data(
            _client({"keys": [_jwk(signer, kid="k1")]}), token_res, _config()
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "issuer, claims",
    [
        pytest.param(
            "https://idp.example.com/",
            {"iss": "https://idp.example.com/"},
            id="issuer-ending-in-slash",
        ),
        pytest.param(
            ENTRA_TENANT_ISSUER,
            {"iss": ENTRA_TENANT_ISSUER, "tid": "t1"},
            id="entra-single-tenant",
        ),
        pytest.param(
            "https://accounts.google.com",
            {"iss": "accounts.google.com"},
            id="google-issuer-host",
        ),
    ],
)
async def test_id_token_issuer_matches_discovered_issuer(keys, issuer, claims):
    signer = keys["signer"]

    user_data = await get_oidc_user_data(
        _client({"keys": [_jwk(signer, kid="k1")]}),
        {"id_token": _token(signer, **claims)},
        _config(issuer),
    )

    assert user_data["sub"] == "alice-id"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "skip_userinfo", [True, False], ids=["skip-userinfo", "userinfo"]
)
async def test_templated_multi_tenant_issuer_is_rejected(keys, skip_userinfo):
    signer = keys["signer"]
    id_token = _token(signer, iss=ENTRA_TENANT_ISSUER, tid="t1")
    config = SimpleNamespace(
        oidc_skip_userinfo=skip_userinfo,
        oidc_client_id=CLIENT_ID,
        oidc_issuer="https://login.microsoftonline.com/common/v2.0",
        openid_configuration={
            "jwks_uri": "https://idp.example.com/jwks",
            "userinfo_endpoint": "https://idp.example.com/userinfo",
            "issuer": ENTRA_ISSUER,
        },
    )
    client = _client({"keys": [_jwk(signer, kid="k1")]})

    with pytest.raises(UnauthorizedException):
        await get_oidc_user_data(
            client,
            {"access_token": "opaque-token", "id_token": id_token},
            config,
        )

    client.get.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key_issuer, expectation",
    [
        pytest.param(ENTRA_ISSUER, nullcontext(), id="templated-key"),
        pytest.param(
            ENTRA_TENANT_ISSUER,
            nullcontext(),
            id="key-for-token-tenant",
        ),
        pytest.param(
            "https://login.microsoftonline.com/t2/v2.0",
            pytest.raises(UnauthorizedException),
            id="key-for-another-tenant",
        ),
    ],
)
async def test_entra_id_token_issuer_must_match_its_signing_key_issuer(
    keys, key_issuer, expectation
):
    signer = keys["signer"]
    id_token = _token(signer, iss=ENTRA_TENANT_ISSUER, tid="t1")

    with expectation:
        user_data = await get_oidc_user_data(
            _client({"keys": [_jwk(signer, kid="k1", issuer=key_issuer)]}),
            {"id_token": id_token},
            _config(ENTRA_TENANT_ISSUER),
        )
        assert user_data["sub"] == "alice-id"


@pytest.mark.asyncio
async def test_signed_access_token_is_used_without_id_token(keys):
    signer = keys["signer"]
    access_token = _token(
        signer,
        iss="http://idp.example.com/adfs/services/trust",
        aud="api://resource",
        email="alice@example.com",
    )

    user_data = await get_oidc_user_data(
        _client({"keys": [_jwk(signer, kid="k1")]}),
        {"access_token": access_token},
        _config(),
    )

    assert user_data["email"] == "alice@example.com"


def _callback_request(**config_overrides):
    config = Config.model_construct(
        jwt_secret_key="shared-test-key",
        oidc_issuer=ISSUER,
        oidc_client_id=CLIENT_ID,
        oidc_client_secret=CLIENT_SECRET,
        oidc_redirect_uri="https://server.example/auth/oidc/callback",
        openid_configuration={
            "authorization_endpoint": "https://idp.example.com/authorize",
            "token_endpoint": "https://idp.example.com/token",
            "userinfo_endpoint": "https://idp.example.com/userinfo",
            "jwks_uri": "https://idp.example.com/jwks",
            "issuer": ISSUER,
        },
        **config_overrides,
    )
    state = SimpleNamespace(
        server_config=config,
        jwt_manager=SimpleNamespace(
            create_jwt_token=lambda username, user_id=None: "session",
            expires_in_seconds=60,
        ),
    )
    return SimpleNamespace(
        app=SimpleNamespace(state=state),
        url=SimpleNamespace(scheme="https"),
        cookies={auth.OIDC_STATE_COOKIE_NAME: "state-token"},
        query_params={"state": "state-token", "code": "auth-code"},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "user_data, external_auth_name",
    [
        pytest.param(
            {"email": "alice@corp.com", "email_verified": False, "sub": "evil-1"},
            None,
            id="email-verified-false-default",
        ),
        pytest.param(
            {"email": "alice@corp.com", "email_verified": "false", "sub": "evil-1"},
            None,
            id="email-verified-string-false",
        ),
        pytest.param(
            {"email": "alice@corp.com", "email_verified": 0, "sub": "evil-1"},
            None,
            id="email-verified-zero",
        ),
        pytest.param(
            {"email": "alice@corp.com", "email_verified": None, "sub": "evil-1"},
            None,
            id="email-verified-none",
        ),
        pytest.param(
            {"email": "alice@corp.com", "email_verified": False},
            "email",
            id="email-verified-false-explicit-email-claim",
        ),
        pytest.param(
            {"email": "alice@corp.com", "xms_edov": False, "sub": "evil-1"},
            None,
            id="entra-xms-edov-false",
        ),
        pytest.param(
            {"email": "alice@corp.com", "xms_edov": 0, "sub": "evil-1"},
            None,
            id="entra-xms-edov-zero",
        ),
        pytest.param(
            {"email": "alice@corp.com", "xms_edov": "0", "sub": "evil-1"},
            None,
            id="entra-xms-edov-string-zero",
        ),
        pytest.param(
            {
                "email": "alice@corp.com",
                "email_verified": True,
                "xms_edov": False,
                "sub": "evil-1",
            },
            None,
            id="entra-xms-edov-false-overrides-email-verified",
        ),
    ],
)
async def test_oidc_callback_rejects_unverified_email_claim(
    monkeypatch, caplog, user_data, external_auth_name
):
    exchange = AsyncMock(return_value=httpx.Response(200, json={"access_token": "t"}))
    resolve_user = AsyncMock()
    monkeypatch.setattr(httpx.AsyncClient, "request", exchange)
    monkeypatch.setattr(auth, "get_oidc_user_data", AsyncMock(return_value=user_data))
    monkeypatch.setattr(auth, "_resolve_or_provision_external_user", resolve_user)

    request = _callback_request(external_auth_name=external_auth_name)
    response = await auth.oidc_callback(request, session=object())

    assert response.headers["location"] == auth.AUTH_FAILED_LOGIN_URL
    resolve_user.assert_not_awaited()
    assert "OIDC email claim is not verified" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "user_data, external_auth_name, expected_username",
    [
        pytest.param(
            {"email": "alice@corp.com", "email_verified": True, "sub": "alice-sub"},
            None,
            "alice@corp.com",
            id="email-verified-true",
        ),
        pytest.param(
            {"email": "alice@corp.com", "email_verified": "true", "sub": "alice-sub"},
            None,
            "alice@corp.com",
            id="email-verified-string-true",
        ),
        pytest.param(
            {"email": "alice@corp.com", "sub": "alice-sub"},
            None,
            "alice@corp.com",
            id="email-verified-omitted-single-tenant",
        ),
        pytest.param(
            {"email": "alice@corp.com", "xms_edov": True, "sub": "alice-sub"},
            None,
            "alice@corp.com",
            id="entra-xms-edov-true",
        ),
        pytest.param(
            {"email": "alice@corp.com", "xms_edov": 1, "sub": "alice-sub"},
            None,
            "alice@corp.com",
            id="entra-xms-edov-int-one",
        ),
        pytest.param(
            {"email": "alice@corp.com", "xms_edov": "1", "sub": "alice-sub"},
            None,
            "alice@corp.com",
            id="entra-xms-edov-string-one",
        ),
        pytest.param(
            {"email": "   ", "sub": "alice-sub"},
            None,
            "alice-sub",
            id="whitespace-email-falls-back-to-sub",
        ),
        pytest.param(
            {"email": "alice@corp.com", "email_verified": False, "sub": "alice-sub"},
            "sub",
            "alice-sub",
            id="unverified-email-ignored-when-using-sub",
        ),
    ],
)
async def test_oidc_callback_accepts_verified_or_non_email_claims(
    monkeypatch, user_data, external_auth_name, expected_username
):
    exchange = AsyncMock(return_value=httpx.Response(200, json={"access_token": "t"}))
    resolve_user = AsyncMock(
        return_value=SimpleNamespace(id=1, name=expected_username, is_active=True)
    )
    monkeypatch.setattr(httpx.AsyncClient, "request", exchange)
    monkeypatch.setattr(auth, "get_oidc_user_data", AsyncMock(return_value=user_data))
    monkeypatch.setattr(auth, "_resolve_or_provision_external_user", resolve_user)

    request = _callback_request(external_auth_name=external_auth_name)
    response = await auth.oidc_callback(request, session=object())

    assert response.headers["location"] == "/"
    resolve_user.assert_awaited_once()
    assert resolve_user.await_args.args[1] == expected_username


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "user_data, external_auth_name",
    [
        pytest.param({"email": "   "}, None, id="whitespace-email-no-sub"),
        pytest.param(
            {"email": "   ", "sub": "alice-sub"},
            "email",
            id="whitespace-explicit-claim",
        ),
    ],
)
async def test_oidc_callback_rejects_whitespace_only_username(
    monkeypatch, caplog, user_data, external_auth_name
):
    exchange = AsyncMock(return_value=httpx.Response(200, json={"access_token": "t"}))
    resolve_user = AsyncMock()
    monkeypatch.setattr(httpx.AsyncClient, "request", exchange)
    monkeypatch.setattr(auth, "get_oidc_user_data", AsyncMock(return_value=user_data))
    monkeypatch.setattr(auth, "_resolve_or_provision_external_user", resolve_user)

    request = _callback_request(external_auth_name=external_auth_name)
    response = await auth.oidc_callback(request, session=object())

    assert response.headers["location"] == auth.AUTH_FAILED_LOGIN_URL
    resolve_user.assert_not_awaited()
    assert "No valid username found in user data" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "skip_userinfo, id_token_claims",
    [
        pytest.param(
            False,
            {"email": "alice@corp.com", "xms_edov": False},
            id="userinfo-mode-id-token-xms-edov-false",
        ),
        pytest.param(
            False,
            {"email": "alice@corp.com", "email_verified": False},
            id="userinfo-mode-id-token-email-verified-false",
        ),
        pytest.param(
            True,
            {"email": "alice@corp.com", "xms_edov": False},
            id="jwt-access-token-mode-id-token-xms-edov-false",
        ),
        pytest.param(
            True,
            {"email": "alice@corp.com", "email_verified": False},
            id="jwt-access-token-mode-id-token-email-verified-false",
        ),
    ],
)
async def test_oidc_callback_rejects_unverified_email_in_id_token(
    keys, monkeypatch, caplog, skip_userinfo, id_token_claims
):
    signer = keys["signer"]
    jwks = {"keys": [_jwk(signer, kid="k1")]}
    access_token = (
        _token(signer, aud="api://resource", email="alice@corp.com")
        if skip_userinfo
        else "opaque-access-token"
    )
    id_token = _token(signer, **id_token_claims)
    token_response = httpx.Response(
        200, json={"access_token": access_token, "id_token": id_token}
    )

    async def fake_get(self, url, headers=None):
        if url == "https://idp.example.com/jwks":
            return httpx.Response(200, json=jwks)
        assert url == "https://idp.example.com/userinfo"
        return httpx.Response(200, json={"email": "alice@corp.com", "sub": "evil-sub"})

    resolve_user = AsyncMock()
    monkeypatch.setattr(
        httpx.AsyncClient, "request", AsyncMock(return_value=token_response)
    )
    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)
    monkeypatch.setattr(auth, "_resolve_or_provision_external_user", resolve_user)

    request = _callback_request(oidc_skip_userinfo=skip_userinfo)
    response = await auth.oidc_callback(request, session=object())

    assert response.headers["location"] == auth.AUTH_FAILED_LOGIN_URL
    resolve_user.assert_not_awaited()
    assert "OIDC email claim is not verified" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "id_token_factory",
    [
        pytest.param(
            lambda keys: _token(keys["signer"], email="alice@corp.com", xms_edov=1),
            id="verified-entra-id-token",
        ),
        pytest.param(
            lambda keys: _token(
                CLIENT_SECRET,
                kid=None,
                algorithm="HS256",
                email="alice@corp.com",
                email_verified=True,
            ),
            id="hs256-id-token-in-userinfo-mode",
        ),
        pytest.param(
            lambda keys: "hdr.key.iv.cipher.tag",
            id="encrypted-jwe-id-token-in-userinfo-mode",
        ),
    ],
)
async def test_oidc_callback_userinfo_mode_allows_compatible_id_tokens(
    keys, monkeypatch, id_token_factory
):
    token_response = httpx.Response(
        200,
        json={"access_token": "opaque-token", "id_token": id_token_factory(keys)},
    )
    userinfo_response = httpx.Response(
        200, json={"email": "alice@corp.com", "sub": "alice-sub"}
    )
    resolve_user = AsyncMock(
        return_value=SimpleNamespace(id=1, name="alice@corp.com", is_active=True)
    )
    monkeypatch.setattr(
        httpx.AsyncClient, "request", AsyncMock(return_value=token_response)
    )
    monkeypatch.setattr(
        httpx.AsyncClient, "get", AsyncMock(return_value=userinfo_response)
    )
    monkeypatch.setattr(auth, "_resolve_or_provision_external_user", resolve_user)

    request = _callback_request(oidc_skip_userinfo=False)
    response = await auth.oidc_callback(request, session=object())

    assert response.headers["location"] == "/"
    resolve_user.assert_awaited_once()
    assert resolve_user.await_args.args[1] == "alice@corp.com"

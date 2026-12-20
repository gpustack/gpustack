"""User claims read from OIDC tokens when ``oidc_skip_userinfo`` is enabled.

Tokens are verified against the signing keys in the provider's JWKS. The ID
token must also carry an expiry, be issued by the configured issuer and be
addressed to this client. Claims of a signed access token are used alone;
otherwise the ID token claims are used, and only then must the ID token pass
validation.
"""

import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm

from gpustack.api.exceptions import UnauthorizedException
from gpustack.routes.auth import decode_and_validate_token, get_oidc_user_data

ISSUER = "https://idp.example.com/realms/gpustack"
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


def test_token_is_rejected_when_no_signing_key_can_be_loaded(keys):
    jwks = {"keys": [_jwk(keys["signer"], kid="k1", n=None)]}

    with pytest.raises(jwt.InvalidTokenError):
        decode_and_validate_token(_token(keys["signer"]), jwks)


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
        pytest.param(ISSUER + "/", {}, id="trailing-slash"),
        pytest.param(
            "https://login.microsoftonline.com/{tenantid}/v2.0",
            {"iss": "https://login.microsoftonline.com/t1/v2.0", "tid": "t1"},
            id="entra-multi-tenant",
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

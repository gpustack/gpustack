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

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm

from gpustack.api.exceptions import UnauthorizedException
from gpustack.routes.auth import get_oidc_user_data

ISSUER = "https://idp.example.com/realms/gpustack"
ENTRA_ISSUER = "https://login.microsoftonline.com/{tenantid}/v2.0"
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
            ENTRA_ISSUER,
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
@pytest.mark.parametrize(
    "key_issuer, expectation",
    [
        pytest.param(ENTRA_ISSUER, nullcontext(), id="templated-key"),
        pytest.param(
            "https://login.microsoftonline.com/t1/v2.0",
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
    id_token = _token(signer, iss="https://login.microsoftonline.com/t1/v2.0", tid="t1")

    with expectation:
        user_data = await get_oidc_user_data(
            _client({"keys": [_jwk(signer, kid="k1", issuer=key_issuer)]}),
            {"id_token": id_token},
            _config(ENTRA_ISSUER),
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

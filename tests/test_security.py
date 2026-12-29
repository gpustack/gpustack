import hashlib

import base64
from datetime import timedelta

import jwt
import pytest

from gpustack import envs, security
from gpustack.security import (
    GENERATED_SECRET_KEY_BYTES,
    JWTManager,
    LEGACY_TOKEN_ACCESS_KEY,
    LOCAL_ADMIN_JWT_PURPOSE,
    SECRET_KEY_DIGEST_ALGORITHM,
    SESSION_ID_MAX_LENGTH,
    extract_jwt_user_id,
    gateway_digest,
    generate_access_key,
    generate_secret_key,
    new_secret_key_digest,
    parse_session_jwt_claims,
    secret_key_digest_eligible,
    secret_key_digest_usable,
    session_revocation_key,
    verify_hashed_secret,
    verify_secret_key_digest,
)


@pytest.mark.parametrize("payload", [{"worker_id": 1}, {"sub": "alice"}])
def test_jwt_data_round_trip(payload):
    manager = JWTManager(secret_key=generate_secret_key())

    assert manager.decode_jwt_data(manager.create_token(payload)) == payload


def test_jwt_session_round_trip():
    manager = JWTManager(secret_key=generate_secret_key())

    claims = manager.decode_jwt_token(manager.create_jwt_token("alice", user_id=7))

    assert claims["sub"] == "alice"
    assert claims["uid"] == 7
    assert "purpose" not in claims
    assert isinstance(claims["sid"], str) and len(claims["sid"]) == 32
    assert "exp" in claims


def test_jwt_session_preserves_explicit_sid():
    manager = JWTManager(secret_key=generate_secret_key())

    token = manager.create_jwt_token(
        "alice",
        expires_delta=timedelta(minutes=10),
        sid="explicit-session-id",
        user_id=12,
    )
    claims = manager.decode_jwt_token(token)

    assert claims["sub"] == "alice"
    assert claims["uid"] == 12
    assert claims["sid"] == "explicit-session-id"


@pytest.mark.parametrize("invalid_uid", [0, -1, True, False, "7"])
def test_jwt_create_rejects_invalid_user_id(invalid_uid):
    manager = JWTManager(secret_key=generate_secret_key())

    with pytest.raises(ValueError, match="user_id must be a positive integer"):
        manager.create_jwt_token("alice", user_id=invalid_uid)


def test_jwt_create_requires_user_id_for_standard_sessions():
    manager = JWTManager(secret_key=generate_secret_key())

    with pytest.raises(ValueError, match="user_id is required for session JWTs"):
        manager.create_jwt_token("alice")


def test_jwt_create_rejects_unsupported_purpose():
    manager = JWTManager(secret_key=generate_secret_key())

    with pytest.raises(ValueError, match="Unsupported JWT purpose"):
        manager.create_jwt_token("alice", user_id=1, purpose="other")


def test_jwt_local_admin_purpose_claim():
    manager = JWTManager(secret_key=generate_secret_key())

    token = manager.create_jwt_token("admin", purpose=LOCAL_ADMIN_JWT_PURPOSE)
    claims = manager.decode_jwt_token(token)

    assert claims["sub"] == "admin"
    assert claims["purpose"] == LOCAL_ADMIN_JWT_PURPOSE
    assert "uid" not in claims


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"sub": "alice", "uid": 5}, ("alice", 5, None)),
        (
            {"sub": "admin", "purpose": LOCAL_ADMIN_JWT_PURPOSE},
            ("admin", None, LOCAL_ADMIN_JWT_PURPOSE),
        ),
        (
            {"sub": "admin", "uid": 1, "purpose": LOCAL_ADMIN_JWT_PURPOSE},
            ("admin", 1, LOCAL_ADMIN_JWT_PURPOSE),
        ),
        ({"sub": "alice"}, None),
        ({"sub": "alice", "uid": True}, None),
        ({"sub": "alice", "uid": 0}, None),
        ({"sub": "alice", "uid": -3}, None),
        ({"sub": "alice", "uid": "5"}, None),
        (
            {"sub": "admin", "uid": "bad", "purpose": LOCAL_ADMIN_JWT_PURPOSE},
            None,
        ),
        ({"sub": "alice", "uid": 5, "purpose": "unknown"}, None),
        ({"sub": "", "uid": 5}, None),
        ({"uid": 5}, None),
        ("not-a-dict", None),
    ],
)
def test_parse_session_jwt_claims(payload, expected):
    assert parse_session_jwt_claims(payload) == expected


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"uid": 1}, 1),
        ({"uid": 0}, None),
        ({"uid": -1}, None),
        ({"uid": True}, None),
        ({"uid": False}, None),
        ({"uid": "1"}, None),
        ({}, None),
    ],
)
def test_extract_jwt_user_id(payload, expected):
    assert extract_jwt_user_id(payload) == expected


def test_session_revocation_key_uses_sid_or_bounded_legacy_digest():
    assert session_revocation_key({"sid": "abc123"}, "raw-token") == "abc123"

    fallback = session_revocation_key({"sub": "alice"}, "raw-token")
    expected_prefix = "legacy:" + hashlib.sha256(b"raw-token").hexdigest()[:48]
    assert fallback == expected_prefix
    assert len(fallback) <= SESSION_ID_MAX_LENGTH

    oversized = session_revocation_key(
        {"sid": "x" * (SESSION_ID_MAX_LENGTH + 1)}, "raw"
    )
    assert oversized.startswith("legacy:")
    assert len(oversized) <= SESSION_ID_MAX_LENGTH


def test_jwt_rejects_expired_token():
    manager = JWTManager(secret_key=generate_secret_key())
    token = manager.create_token({"worker_id": 1}, timedelta(seconds=-60))

    with pytest.raises(jwt.ExpiredSignatureError):
        manager.decode_jwt_data(token)


def test_jwt_rejects_token_signed_with_another_key():
    issuer = JWTManager(secret_key=generate_secret_key())
    verifier = JWTManager(secret_key=generate_secret_key())

    with pytest.raises(jwt.InvalidSignatureError):
        verifier.decode_jwt_token(issuer.create_jwt_token("alice", user_id=1))


@pytest.mark.parametrize("algorithm", ["none", "HS384"])
def test_jwt_rejects_unconfigured_algorithm(algorithm):
    manager = JWTManager(secret_key=generate_secret_key() + generate_secret_key())
    key = "" if algorithm == "none" else manager.secret_key
    token = jwt.encode({"sub": "alice"}, key, algorithm=algorithm)

    with pytest.raises(jwt.InvalidAlgorithmError):
        manager.decode_jwt_token(token)


def test_jwt_rejects_header_recursion_as_invalid_token(monkeypatch):
    manager = JWTManager(secret_key=generate_secret_key())
    token = manager.create_jwt_token("alice", user_id=1)
    parse_error = RecursionError("JSON nesting exceeds the decoder limit")

    def decode_header(data):
        raise parse_error

    # JSON decoder nesting limits vary between Python versions.
    monkeypatch.setattr(jwt.api_jws.json, "loads", decode_header)

    with pytest.raises(jwt.DecodeError) as exc_info:
        manager.decode_jwt_token(token)

    assert exc_info.value.__cause__ is parse_error


def test_generated_secret_key_shape():
    assert len(generate_secret_key()) == GENERATED_SECRET_KEY_BYTES * 2
    assert len(generate_access_key()) == 16


def test_digest_round_trip():
    secret = generate_secret_key()
    access_key = generate_access_key()
    digest = new_secret_key_digest(
        secret_key=secret, is_custom=False, access_key=access_key
    )

    algorithm, salt, _ = digest.split("$")
    assert algorithm == SECRET_KEY_DIGEST_ALGORITHM
    assert salt  # inlined so the stored value is self-describing
    assert verify_secret_key_digest(digest, secret)
    assert not verify_secret_key_digest(digest, generate_secret_key())


def test_both_verifiers_accept_the_same_plaintext():
    """The unit-level half of the downgrade guarantee: a key carrying a digest
    still verifies through argon2 alone, which is all an older version has.

    The end-to-end version — create on this version, let the backfill run, then
    start an older one against the same database — needs two builds and stays a
    manual check.
    """
    secret = generate_secret_key()
    hashed = security.get_secret_hash(secret)
    digest = new_secret_key_digest(
        secret_key=secret, is_custom=False, access_key=generate_access_key()
    )

    assert verify_secret_key_digest(digest, secret)
    assert verify_hashed_secret(hashed, secret)  # the only path an old build has


def test_digest_is_salted_per_key():
    """Two keys that happen to share a secret must not share a digest."""
    secret = generate_secret_key()
    first = new_secret_key_digest(
        secret_key=secret, is_custom=False, access_key=generate_access_key()
    )
    second = new_secret_key_digest(
        secret_key=secret, is_custom=False, access_key=generate_access_key()
    )

    assert first != second
    assert verify_secret_key_digest(first, secret)
    assert verify_secret_key_digest(second, secret)


@pytest.mark.parametrize(
    "digest",
    [
        None,
        "",
        "sha256$onlytwo",
        "sha256$$abc",
        "sha256$deadbeef$",
        "$argon2id$v=19$m=65536,t=3,p=4$c2FsdA$aGFzaA",
        "blake2b$deadbeef$abc",
    ],
)
def test_malformed_or_unknown_digest_never_verifies(digest):
    """Anything unparseable must not pass and must not raise."""
    assert not verify_secret_key_digest(digest, generate_secret_key())


@pytest.mark.parametrize(
    "digest",
    [
        None,
        "",
        "sha256$onlytwo",
        "sha256$$abc",
        "sha256$deadbeef$",
        "$argon2id$v=19$m=65536,t=3,p=4$c2FsdA$aGFzaA",
        "blake2b$deadbeef$abc",
    ],
)
def test_unusable_digest_is_reported_as_such(digest):
    """A value this build cannot check says nothing about the secret, so it must
    be distinguishable from a genuine mismatch -- otherwise bad column data would
    lock out a key whose argon2 hash is still perfectly good.
    """
    assert not secret_key_digest_usable(digest)


def test_a_real_digest_is_usable_whether_or_not_it_matches():
    digest = new_secret_key_digest(
        secret_key=generate_secret_key(),
        is_custom=False,
        access_key=generate_access_key(),
    )
    assert secret_key_digest_usable(digest)
    # Usable but not matching: an authoritative rejection, unlike the cases above.
    assert not verify_secret_key_digest(digest, generate_secret_key())


# --- Eligibility: getting this wrong stores a weak secret behind a fast hash ---


@pytest.mark.parametrize("allowed", [True, False])
def test_a_custom_key_follows_the_deployment_switch(monkeypatch, allowed):
    """``ApiKeyCreate.custom`` has no entropy requirement, so ``custom: "123456"``
    is a key that can exist and nothing here can tell it from a strong one. The
    decision is therefore the operator's, and this is where it takes effect --
    inside the eligibility test, so no call site can reach past it.
    """
    monkeypatch.setattr(envs, "GATEWAY_AUTH_ALLOW_CUSTOM_KEYS", allowed)

    digest = new_secret_key_digest(
        secret_key="123456", is_custom=True, access_key=generate_access_key()
    )

    assert (digest is not None) is allowed
    if allowed:
        assert verify_secret_key_digest(digest, "123456")


def test_the_shape_test_does_not_apply_to_a_custom_key(monkeypatch):
    """A custom secret is whatever the user typed, so there is nothing to check
    it against -- requiring the generated shape would refuse most real ones while
    admitting an md5 of a dictionary word, which is exactly 32 hex characters.
    """
    monkeypatch.setattr(envs, "GATEWAY_AUTH_ALLOW_CUSTOM_KEYS", True)

    assert (
        new_secret_key_digest(
            secret_key="sk-not-hex-at-all",
            is_custom=True,
            access_key=generate_access_key(),
        )
        is not None
    )


def test_a_generated_key_still_has_to_look_generated(monkeypatch):
    """The switch is about custom keys only. A secret claiming not to be custom
    must still match what this server produces, whatever the switch says.
    """
    monkeypatch.setattr(envs, "GATEWAY_AUTH_ALLOW_CUSTOM_KEYS", True)
    md5_of_weak_word = hashlib.md5(b"123456").hexdigest()
    assert len(md5_of_weak_word) == GENERATED_SECRET_KEY_BYTES * 2

    assert secret_key_digest_eligible(
        secret_key=md5_of_weak_word, is_custom=False, access_key=generate_access_key()
    )
    assert not secret_key_digest_eligible(
        secret_key="short", is_custom=False, access_key=generate_access_key()
    )


@pytest.mark.parametrize("access_key", ["", LEGACY_TOKEN_ACCESS_KEY])
@pytest.mark.parametrize("is_custom", [False, True])
@pytest.mark.parametrize("allow_custom", [False, True])
def test_deployment_token_never_gets_a_digest(
    monkeypatch, access_key, is_custom, allow_custom
):
    """Deployment-token markers exclude even hex-shaped secrets from fast hashes."""
    monkeypatch.setattr(envs, "GATEWAY_AUTH_ALLOW_CUSTOM_KEYS", allow_custom)
    for secret in (generate_secret_key(), "123456"):
        assert (
            new_secret_key_digest(
                secret_key=secret, is_custom=is_custom, access_key=access_key
            )
            is None
        )


@pytest.mark.parametrize(
    "secret_key",
    [
        "",
        "short",
        "gpustack_3192253c1f4a9b7e_c11c75ed6334ea9505da4ad9",
        "3192253c1f4a9b7e-c11c75ed6334ea95",  # right length, not hex
        "C11C75ED6334EA9505DA4AD9C11C75ED",  # uppercase hex is not our output
        "c11c75ed6334ea9505da4ad9c11c75e",  # one char short
        "c11c75ed6334ea9505da4ad9c11c75ed9",  # one char long
    ],
)
def test_secret_not_shaped_like_our_output_is_refused(secret_key):
    assert not secret_key_digest_eligible(
        secret_key=secret_key, is_custom=False, access_key=generate_access_key()
    )


def test_generated_secret_is_eligible():
    assert secret_key_digest_eligible(
        secret_key=generate_secret_key(),
        is_custom=False,
        access_key=generate_access_key(),
    )


# --- The argon2 fallback path keeps its memo ---


def test_repeated_argon2_verify_is_served_from_the_memo():
    """Custom keys and the legacy cluster token have no digest, so this path
    stays hot for them and a second verify must not recompute argon2.
    """
    secret = "a-custom-secret-that-stays-on-argon2"
    hashed = security.get_secret_hash(secret)
    verify_hashed_secret.cache_clear()

    assert verify_hashed_secret(hashed, secret)
    before = verify_hashed_secret.cache_info().hits
    assert verify_hashed_secret(hashed, secret)
    assert verify_hashed_secret.cache_info().hits == before + 1
    assert not verify_hashed_secret(hashed, "wrong-secret")


def test_verify_memo_is_bounded(monkeypatch):
    # A rejected argon2 verify costs as much as an accepted one, so stub the
    # hasher: this test is about the bound, not about argon2. ``PasswordHasher``
    # uses slots, so replace the instance rather than its method.
    class _StubHasher:
        def verify(self, hashed, plain):
            return False

    monkeypatch.setattr(security, "ph", _StubHasher())
    verify_hashed_secret.cache_clear()
    try:
        maxsize = verify_hashed_secret.cache_info().maxsize
        for index in range(maxsize + 5):
            verify_hashed_secret("stored-hash", f"secret-{index}")
        assert verify_hashed_secret.cache_info().currsize <= maxsize
    finally:
        # The memo is process-wide; leaving thousands of stubbed entries behind
        # would follow later tests around.
        verify_hashed_secret.cache_clear()


# Shared with the gateway plugin's credential_test.go: either side changing its
# construction breaks this rather than breaking authentication in production,
# which is the only cheap way to keep two implementations in two repositories
# agreeing on a hash.
_VECTOR_SECRET = "c11c75ed6334ea9505da4ad9c11c75ed"
_VECTOR_STORED = (
    "sha256$4f3c2a1b9e8d7c6b5a4938271605f4e3"
    "$7ca1547a67b46a04ee5dc4ff669ae460680a8f82e1714a679c086cc401b5748f"
)
_VECTOR_GATEWAY = "s128$4f3c2a1b9e8d7c6b5a4938271605f4e3$fKFUeme0agTuXcT_ZprkYA"


def test_gateway_digest_matches_the_shared_vector():
    assert gateway_digest(_VECTOR_STORED) == _VECTOR_GATEWAY


def test_gateway_digest_is_derived_not_recomputed():
    """The salt is carried through untouched and the hash is a prefix of the
    stored one. That is what lets an existing key shrink: recomputing would
    need the plaintext, and the plaintext stops reaching this server once the
    key authenticates at the gateway."""
    digest = new_secret_key_digest(
        secret_key=generate_secret_key(),
        is_custom=False,
        access_key=generate_access_key(),
    )
    _, stored_salt, stored_hash = digest.split("$")

    algorithm, salt, truncated = gateway_digest(digest).split("$")

    assert algorithm == "s128"
    assert salt == stored_salt
    assert base64.urlsafe_b64decode(truncated + "==") == bytes.fromhex(stored_hash)[:16]


def test_gateway_digest_is_shorter_by_the_amount_the_budget_counts_on():
    """The reconciler sizes the key table from a byte budget, so this length is
    load-bearing rather than cosmetic: the CR lives in etcd under a ~1.5 MiB
    object limit."""
    digest = new_secret_key_digest(
        secret_key=generate_secret_key(),
        is_custom=False,
        access_key=generate_access_key(),
    )

    assert len(digest) == 104
    assert len(gateway_digest(digest)) == 60
    # base64url without padding: '=' would cost bytes and '+' / '/' are not
    # safe in every context this value travels through.
    assert not set("=+/") & set(gateway_digest(digest))


def test_the_algorithm_name_changes_with_the_encoding():
    """A rollback has to fail safe. An older gateway that cannot name ``s128``
    falls through to the server; one that still read ``sha256`` and compared a
    truncated hash against a full one would reject the request outright."""
    assert gateway_digest(_VECTOR_STORED).split("$")[0] != SECRET_KEY_DIGEST_ALGORITHM


@pytest.mark.parametrize(
    "digest",
    [None, "", "sha256$onlytwo", "blake2b$deadbeef$abc", "sha256$salt$nothex"],
)
def test_an_underivable_digest_yields_nothing(digest):
    """Publishing a value the plugin cannot parse would make the key fail its
    tier-1 check; returning None keeps it out of the table, so it falls through
    to the server instead."""
    assert gateway_digest(digest) is None


@pytest.mark.parametrize(
    "token, expected",
    [
        (
            "gpustack_3192253c1f4a9b7e_c11c75ed6334ea9505da4ad9c11c75ed",
            ("3192253c1f4a9b7e", "c11c75ed6334ea9505da4ad9c11c75ed"),
        ),
        # A UUID in the access position is the legacy worker presentation;
        # authentication remaps it to the reserved access key.
        (
            "gpustack_3192253c-c11c-75ed-6334-ea9505da4ad9_opaque-secret",
            (LEGACY_TOKEN_ACCESS_KEY, "opaque-secret"),
        ),
        # One underscore short of the standard shape: an opaque secret whose
        # whole string is the credential.
        (
            "gpustack_c11c75ed6334ea9505da4ad9c11c75ed",
            (LEGACY_TOKEN_ACCESS_KEY, "gpustack_c11c75ed6334ea9505da4ad9c11c75ed"),
        ),
        (
            "deployment-supplied-secret",
            (LEGACY_TOKEN_ACCESS_KEY, "deployment-supplied-secret"),
        ),
        ("123456", (LEGACY_TOKEN_ACCESS_KEY, "123456")),
        ("gpustack__secret", (LEGACY_TOKEN_ACCESS_KEY, "gpustack__secret")),
    ],
)
def test_migrated_token_key_pair(token, expected):
    """A deployment-supplied cluster token is stored under the pair
    authentication resolves it to. A token in the standard shape is a
    registration token some GPUStack database minted, so it gets its own
    access key and secret portion like any key that database issued;
    opaque secrets use the whole string under the reserved access key."""
    assert security.migrated_token_key_pair(token) == expected


def test_migrated_standard_token_qualifies_for_the_fast_digest():
    """The standard-shape pair is a generated secret under a real access key,
    so the migrated row takes the digest fast path; the opaque pair never
    does (see secret_key_digest_eligible)."""
    access_key = generate_access_key()
    secret_key = generate_secret_key()
    stored_access, stored_secret = security.migrated_token_key_pair(
        f"gpustack_{access_key}_{secret_key}"
    )

    assert stored_access == access_key
    assert (
        new_secret_key_digest(
            secret_key=stored_secret, is_custom=False, access_key=stored_access
        )
        is not None
    )
    assert (
        new_secret_key_digest(secret_key="opaque", is_custom=False, access_key="")
        is None
    )

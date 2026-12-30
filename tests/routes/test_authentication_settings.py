"""SSO from the settings service through the public auth router, with no real IdP."""

import base64
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from cryptography import x509
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI
from onelogin.saml2.utils import OneLogin_Saml2_Utils

from gpustack.api.exceptions import (
    ConflictException,
    InvalidException,
    UnauthorizedException,
    register_handlers,
)
from gpustack.config.config import Config
from gpustack.routes import auth
from gpustack.schemas.system_settings import SettingUpdate
from gpustack.schemas.users import AuthProviderEnum, User
from gpustack.server.db import get_session
from gpustack.server.settings import authentication as sso
from gpustack.server.settings import service, storage
from gpustack.utils import url_security

BASE = "https://console.example"
ISSUER = "https://identity.example"
OIDC = dict(
    enabled=True,
    provider="oidc",
    oidc_issuer=ISSUER,
    oidc_client_id="console",
    oidc_client_secret="client-secret",
    oidc_redirect_uri=BASE + "/auth/oidc/callback",
    oidc_pkce=True,
    external_auth_name="login",
    external_auth_full_name="given+family",
    external_auth_avatar_url="image",
)
CAS = dict(
    enabled=True,
    provider="cas",
    cas_server_url=ISSUER + "/cas",
    cas_username_attribute="login",
    cas_full_name_attribute="label",
    cas_avatar_attribute="image",
)
DISCOVERY = dict(
    issuer=ISSUER,
    authorization_endpoint=ISSUER + "/authorize",
    token_endpoint=ISSUER + "/token",
    userinfo_endpoint=ISSUER + "/info",
    jwks_uri=ISSUER + "/keys",
    end_session_endpoint=ISSUER + "/logout",
)
CLAIMS = dict(login="ada", given="Ada", family="Lovelace", image=BASE + "/ada.png")


def _pair():
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "identity.example")])
    now = datetime.now(timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .issuer_name(name)
        .subject_name(name)
        .serial_number(1)
        .public_key(key.public_key())
        .not_valid_before(now - timedelta(days=1))
        .not_valid_after(now + timedelta(days=1))
        .sign(key, hashes.SHA256())
    )
    return (
        cert.public_bytes(serialization.Encoding.PEM).decode(),
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ).decode(),
    )


@pytest.fixture(scope="module")
def saml():
    cert, key = _pair()
    return dict(
        enabled=True,
        provider="saml",
        saml_idp_server_url=ISSUER + "/saml",
        saml_idp_entity_id="urn:identity",
        saml_sp_entity_id="urn:console",
        saml_sp_acs_url=BASE + "/auth/saml/callback",
        saml_idp_logout_url=ISSUER + "/logout",
        saml_sp_slo_url=BASE + "/auth/saml/logout/callback",
        saml_idp_x509_cert=cert,
        saml_sp_x509_cert=cert,
        saml_sp_private_key=key,
        saml_sp_attribute_prefix="urn:attr:",
        external_auth_name="login",
        external_auth_full_name="given+family",
        external_auth_avatar_url="image",
    )


class Session:
    """Stub only the SQL boundary, retaining the real settings codec and validation."""

    row = None
    account = None

    def __init__(self):
        self.events = []

    async def get(self, *args, **kwargs):
        self.events.append("read")
        return self.row

    def add(self, row):
        self.row = row

    async def flush(self):
        self.events.append("flush")

    async def commit(self):
        self.events.append("commit")

    async def rollback(self):
        self.events.append("rollback")

    async def exec(self, statement):
        assert "FOR UPDATE" in str(statement)
        if "system_settings" in str(statement):
            self.events.append("lock")
            return SimpleNamespace(
                one_or_none=lambda: self.row.revision if self.row else 0
            )
        self.events.append("accounts")
        provider = statement.compile().params["source_1"]
        return SimpleNamespace(first=lambda: 1 if self.account == provider else None)

    async def execute(self, statement):
        params = statement.compile().params
        if params.get("suspended"):
            if self.row and not self.row.suspended:
                self.row.suspended = True
                self.row.revision += 1
            return
        for attr in ("revision", "value", "encrypted_secrets", "suspended"):
            setattr(self.row, attr, params[attr])
        return SimpleNamespace(rowcount=1)

    async def save(self, **changes):
        return await service.update_setting(
            self, self.cfg, "authentication", self.body(changes), 1
        )

    def body(self, changes):
        return SettingUpdate(
            expected_revision=self.row.revision if self.row else 0, changes=changes
        )


@pytest.fixture
def db(monkeypatch):
    session = Session()
    session.cfg = Config.model_construct(
        jwt_secret_key="server-test-key", server_external_url=BASE
    )
    monkeypatch.setattr(storage, "_deployment_key", Fernet.generate_key().decode())
    monkeypatch.setattr(service, "_read_only", lambda: False)
    session.outbound = []
    session.discovery = DISCOVERY.copy()

    async def handle(transport, request):
        session.outbound.append(request)
        session.events.append(request.url.path)
        if request.url.path == "/.well-known/openid-configuration":
            return httpx.Response(200, json=session.discovery)
        if request.url.path == "/token":
            return httpx.Response(
                200, json={"access_token": "access", "id_token": "id-token"}
            )
        if request.url.path == "/info":
            return httpx.Response(200, json=CLAIMS)
        if request.url.path == "/cas/login" and request.method == "GET":
            return httpx.Response(200)
        if request.url.path == "/cas/p3/serviceValidate":
            return httpx.Response(
                200,
                content=b"""<serviceResponse><authenticationSuccess>
              <user>original</user><attributes><login>ada</login><label>Ada Lovelace</label>
              <image>https://console.example/ada.png</image></attributes>
              </authenticationSuccess></serviceResponse>""",
            )
        raise AssertionError("Unexpected request")

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    monkeypatch.setattr(url_security, "async_check_host_addresses", AsyncMock())
    return session


def _client(db, monkeypatch):
    app = FastAPI()
    app.include_router(auth.router, prefix="/auth")
    register_handlers(app)
    app.state.server_config = db.cfg

    def session_token(username, user_id):
        assert user_id == 1
        return "session-" + username

    app.state.jwt_manager = SimpleNamespace(
        create_jwt_token=session_token, expires_in_seconds=300
    )
    app.dependency_overrides[get_session] = lambda: db
    monkeypatch.setattr(User, "first_by_fields", AsyncMock(return_value=None))
    monkeypatch.setattr(
        auth, "default_request_priority_class", AsyncMock(return_value=None)
    )

    async def create(session, user):
        assert session.events[-1] == "lock"
        user.id = 1
        session.account = user.source
        session.user = user
        return user

    monkeypatch.setattr(User, "create", create)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE)


def _draft(provider, saml):
    return {"oidc": OIDC, "saml": saml, "cas": CAS}[provider]


def _deployment(db, monkeypatch, draft):
    cfg = db.cfg.model_copy()
    fields = {k: v for k, v in draft.items() if k not in ("enabled", "provider")}
    for key, value in fields.items():
        setattr(cfg, key, value)
    cfg._deployment_fields = frozenset(fields)
    monkeypatch.setattr(
        "gpustack.config.config.get_openid_configuration", lambda *a, **kw: db.discovery
    )
    cfg.init_auth()
    return cfg


@pytest.mark.asyncio
@pytest.mark.parametrize("sign_response", [True, False])
async def test_online_saml_accepts_bound_response_or_assertion_signature(
    db, monkeypatch, saml, sign_response
):
    await db.save(**saml)
    async with _client(db, monkeypatch) as client:
        await client.get("/auth/saml/login")
        request_id = client.cookies[auth._SAML_FLOW].split(".")[2]
        acs = saml["saml_sp_acs_url"]
        key, cert = saml["saml_sp_private_key"], saml["saml_idp_x509_cert"]
        now = datetime.now(timezone.utc)
        issued = now.strftime("%Y-%m-%dT%H:%M:%SZ")
        expires = (now + timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
        assertion = f"""
        <saml:Assertion xmlns:saml="urn:oasis:names:tc:SAML:2.0:assertion"
            ID="_assertion" Version="2.0" IssueInstant="{issued}">
          <saml:Issuer>urn:identity</saml:Issuer>
          <saml:Subject>
            <saml:NameID>ada</saml:NameID>
            <saml:SubjectConfirmation Method="urn:oasis:names:tc:SAML:2.0:cm:bearer">
              <saml:SubjectConfirmationData Recipient="{acs}" NotOnOrAfter="{expires}"
                  InResponseTo="{request_id}"/>
            </saml:SubjectConfirmation>
          </saml:Subject>
          <saml:Conditions NotOnOrAfter="{expires}">
            <saml:AudienceRestriction>
              <saml:Audience>urn:console</saml:Audience>
            </saml:AudienceRestriction>
          </saml:Conditions>
          <saml:AuthnStatement AuthnInstant="{issued}">
            <saml:AuthnContext>
              <saml:AuthnContextClassRef>urn:test</saml:AuthnContextClassRef>
            </saml:AuthnContext>
          </saml:AuthnStatement>
          <saml:AttributeStatement>
            <saml:Attribute Name="urn:attr:login">
              <saml:AttributeValue>ada</saml:AttributeValue>
            </saml:Attribute>
          </saml:AttributeStatement>
        </saml:Assertion>"""
        if not sign_response:
            assertion = OneLogin_Saml2_Utils.add_sign(assertion, key, cert).decode()
        message = f"""
        <samlp:Response xmlns:samlp="urn:oasis:names:tc:SAML:2.0:protocol"
            xmlns:saml="urn:oasis:names:tc:SAML:2.0:assertion" ID="_response"
            Version="2.0" IssueInstant="{issued}"
            InResponseTo="{request_id}" Destination="{acs}">
          <saml:Issuer>urn:identity</saml:Issuer>
          <samlp:Status>
            <samlp:StatusCode Value="urn:oasis:names:tc:SAML:2.0:status:Success"/>
          </samlp:Status>
          {assertion}
        </samlp:Response>""".encode()
        if sign_response:
            message = OneLogin_Saml2_Utils.add_sign(message, key, cert)
        response = await client.post(
            "/auth/saml/callback",
            data={"SAMLResponse": base64.b64encode(message).decode()},
        )
        assert response.headers["location"] == "/"
        assert db.user.name == "ada"
        assert db.user.display_name == "ada"


def _validated_assertion(*bindings):
    confirmations = "".join(
        '<SubjectConfirmation Method="urn:oasis:names:tc:SAML:2.0:cm:bearer">'
        '<SubjectConfirmationData'
        + (f' InResponseTo="{binding}"' if binding else "")
        + '/></SubjectConfirmation>'
        for binding in bindings
    )
    return (
        '<Response><Assertion xmlns="urn:oasis:names:tc:SAML:2.0:assertion" ID="A">'
        f'<Subject>{confirmations}</Subject></Assertion></Response>'
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure", ["missing", "wrong", "ambiguous", "identity", "invalid"]
)
async def test_saml_callback_requires_verified_request_binding(
    db, monkeypatch, saml, caplog, failure
):
    await db.save(**saml)
    async with _client(db, monkeypatch) as client:
        await client.get("/auth/saml/login")
        request_id = client.cookies[auth._SAML_FLOW].split(".")[2]
        verified = MagicMock()
        verified.get_errors.return_value = (
            ["invalid_response"] if failure == "invalid" else []
        )
        verified.get_last_error_reason.return_value = "private-idp-data"
        verified.get_last_response_in_response_to.return_value = request_id
        verified.get_last_assertion_id.return_value = (
            "B" if failure == "identity" else "A"
        )
        bindings = {
            "missing": [None],
            "wrong": ["other"],
            "ambiguous": [None, request_id],
        }
        verified.get_last_response_xml.return_value = _validated_assertion(
            *bindings.get(failure, [request_id])
        )
        monkeypatch.setattr(
            auth, "OneLogin_Saml2_Auth", MagicMock(return_value=verified)
        )
        response = await client.post(
            "/auth/saml/callback",
            data={"SAMLResponse": base64.b64encode(b"<Response/>").decode()},
        )
    assert response.headers["location"] == auth.AUTH_FAILED_LOGIN_URL
    verified.get_attributes.assert_not_called()
    assert db.account is None and "private-idp-data" not in caplog.text
    if failure == "invalid":
        verified.get_last_response_in_response_to.assert_not_called()
        assert "SAML response validation failed" in caplog.text
    else:
        assert "Invalid SAML response binding" in caplog.text


@pytest.mark.parametrize(
    "age, valid", [(-31, False), (-30, True), (600, True), (601, False)]
)
def test_flow_allows_bounded_clock_skew_without_extending_expiry(
    db, monkeypatch, age, valid
):
    flow = auth._sign_flow(db.cfg, 1, "nonce", issued=1000)
    monkeypatch.setattr(auth.time, "time", lambda: 1000 + age)
    if valid:
        assert auth._verify_flow(db.cfg, 1, flow) == "nonce"
    else:
        with pytest.raises(UnauthorizedException):
            auth._verify_flow(db.cfg, 1, flow)
    with pytest.raises(UnauthorizedException):
        auth._verify_flow(db.cfg, 2, flow)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,ok", [(200, True), (302, True), (403, False), (500, False)]
)
async def test_cas_probe_checks_only_login_entry(db, monkeypatch, status, ok):
    response = httpx.Response(
        status, headers={"Location": "https://next.example/login"}
    )
    send = AsyncMock(return_value=response)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)
    result = await service.test_setting(db, db.cfg, "authentication", db.body(CAS))
    assert result.ok is ok and db.row is None
    send.assert_awaited_once()
    request = send.await_args.args[0]
    assert request.method == "GET" and str(request.url) == ISSUER + "/cas/login"
    assert response.is_closed


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["oidc", "saml", "cas"])
async def test_draft_save_login_mapping_logout_and_disable(
    db, monkeypatch, provider, saml, caplog
):
    draft = _draft(provider, saml)
    probe = await service.test_setting(db, db.cfg, "authentication", db.body(draft))
    assert probe.ok
    assert db.row is None and "commit" not in db.events
    assert [r.method for r in db.outbound] == {
        "oidc": ["GET"],
        "saml": [],
        "cas": ["GET"],
    }[provider]
    saved = await db.save(
        **draft,
        external_auth_provider_name="Company",
        external_auth_default_inactive=True,
    )
    assert saved.value["provider"] == provider
    assert db.events[-3:] == ["lock", "accounts", "commit"]
    assert set(saved.value) <= sso._fields(provider)
    assert set(saved.secrets_set) == set(draft).intersection(
        sso.AUTHENTICATION.secret_fields
    )
    assert "_bindings" not in saved.model_dump_json()
    assert "_openid_configuration" not in saved.model_dump_json()
    for field in saved.secrets_set:
        assert field not in saved.value
        assert draft[field] not in str(db.row.value)
        assert draft[field] not in db.row.encrypted_secrets
    db.outbound.clear()
    async with _client(db, monkeypatch) as client:
        public = (await client.get("/auth/config")).json()
        assert public["external_auth"] == {
            "type": provider.upper(),
            "login_url": f"/auth/{provider}/login",
            "display_name": "Company",
            **({"requires_https": True} if provider in ("saml", "cas") else {}),
        }
        assert set(public) == {
            "is_oidc",
            "is_saml",
            "external_auth",
            "scheduler_validation",
        }
        assert db.cfg.external_auth_type is None
        db.events.clear()
        login = await client.get(public["external_auth"]["login_url"])
        assert login.status_code == 307
        assert db.events == ["read", "rollback"] and not db.outbound
        db.events.clear()
        params = parse_qs(urlsplit(login.headers["location"]).query)
        if provider == "oidc":
            assert "code_challenge" in params and "client-secret" not in str(
                login.headers
            )
            response = await client.get(
                "/auth/oidc/callback",
                params={"code": "code", "state": params["state"][0]},
            )
            assert [r.url.path for r in db.outbound] == ["/token", "/info"]
            assert parse_qs(db.outbound[0].content.decode())["client_secret"] == [
                "client-secret"
            ]
        elif provider == "cas":
            service_url = params["service"][0]
            assert service_url.startswith(
                BASE + "/auth/cas/callback?gpustack_cas_state="
            )
            response = await client.get(service_url + "&ticket=ST-private")
            assert db.outbound[-1].url.params["service"] == service_url
        else:
            assert params["SAMLRequest"] and "Signature" in params
            request_id = client.cookies[auth._SAML_FLOW].split(".")[2]
            validated = MagicMock()
            validated.get_errors.return_value = []
            validated.get_last_response_in_response_to.return_value = request_id
            validated.get_last_assertion_id.return_value = "A"
            validated.get_last_response_xml.return_value = _validated_assertion(
                request_id
            )
            validated.get_attributes.return_value = {
                "urn:attr:" + k: [v] for k, v in CLAIMS.items()
            }
            with monkeypatch.context() as patch:
                patch.setattr(
                    auth, "OneLogin_Saml2_Auth", MagicMock(return_value=validated)
                )
                response = await client.post(
                    "/auth/saml/callback",
                    data={"SAMLResponse": base64.b64encode(b"<Response/>").decode()},
                )
            validated.process_response.assert_called_once_with(request_id=request_id)
        assert db.events == [
            "read",
            "rollback",
            *(r.url.path for r in db.outbound),
            "lock",
        ]
        assert response.headers["location"] == "/"
        assert client.cookies[auth.SESSION_COOKIE_NAME] == "session-ada"
        assert (
            db.user.display_name == "Ada Lovelace"
            and db.user.avatar_url == CLAIMS["image"]
        )
        assert (
            db.user.source == provider.upper()
            and db.user.is_active is False
            and not db.user.is_admin
        )
        logout = await client.post("/auth/logout")
        assert logout.json()["logout_url"].startswith(ISSUER)
        assert auth.SESSION_COOKIE_NAME not in client.cookies
        await db.save(enabled=False)
        assert (await client.get("/auth/config")).json()["external_auth"] is None
        assert (await client.get(f"/auth/{provider}/login")).status_code == 400
        stale = await client.get(f"/auth/{provider}/callback")
        assert (
            stale.status_code == 303
            and stale.headers["location"] == auth.AUTH_FAILED_LOGIN_URL
        )
        await db.save(enabled=True)
        assert (await client.get(f"/auth/{provider}/login")).status_code == 307
    assert not any(
        s in caplog.text for s in ("client-secret", "ST-private", "BEGIN PRIVATE KEY")
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["oidc", "saml", "cas"])
async def test_unknown_source_and_switch_away_cannot_rebind_accounts(
    db, provider, saml
):
    draft = _draft(provider, saml)
    db.account = provider.upper()
    with pytest.raises(ConflictException) as conflict:
        await db.save(**draft)
    assert conflict.value.details == {"code": "settings_validation_conflict"}
    assert db.row is None
    db.account = None
    await db.save(**draft)
    db.account = provider.upper()
    await db.save(enabled=False)
    alternate = CAS if provider != "cas" else OIDC
    await db.save(**alternate)
    assert not set(db.row.value).intersection(set(draft) - set(alternate) - sso._COMMON)
    assert set(db.row.value["_bindings"]) == {provider, alternate["provider"]}
    change = {
        "oidc": {"oidc_client_id": "other"},
        "saml": {"saml_idp_entity_id": "urn:other"},
        "cas": {"cas_server_url": ISSUER + "/other"},
    }[provider]
    mapping = "cas_username_attribute" if provider == "cas" else "external_auth_name"
    for modified in (change, {mapping: "another"}):
        with pytest.raises(ConflictException):
            await db.save(**{**draft, **modified})
    await db.save(**draft)
    await db.save(external_auth_provider_name="New name")
    with pytest.raises(InvalidException):
        await db.save(
            **(
                {"oidc_client_id": "other"}
                if provider == "cas"
                else {"cas_callback_url": BASE}
            )
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["oidc", "saml", "cas"])
async def test_stale_flow_stops_before_exchange(db, monkeypatch, provider, saml):
    await db.save(**_draft(provider, saml))
    async with _client(db, monkeypatch) as client:
        login = await client.get(f"/auth/{provider}/login")
        params = parse_qs(urlsplit(login.headers["location"]).query)
        change = {
            "oidc": {"oidc_client_secret": "rotated"},
            "saml": {"saml_sp_attribute_prefix": "other:"},
            "cas": {"cas_username_attribute": "other"},
        }[provider]
        await db.save(**change)
        db.outbound.clear()
        if provider == "oidc":
            response = await client.get(
                "/auth/oidc/callback",
                params={"state": params["state"][0], "code": "code"},
            )
        elif provider == "cas":
            response = await client.get(params["service"][0] + "&ticket=ST-private")
        else:
            response = await client.post(
                "/auth/saml/callback", data={"SAMLResponse": "invalid"}
            )
        assert response.headers["location"] == auth.AUTH_FAILED_LOGIN_URL
        assert (
            not db.outbound
            and db.account is None
            and auth.SESSION_COOKIE_NAME not in client.cookies
        )


@pytest.mark.asyncio
async def test_settings_win_race_before_callback_provisions(db, monkeypatch):
    await db.save(**CAS)
    lookup = AsyncMock()
    monkeypatch.setattr(auth, "_resolve_external_user", lookup)
    await db.save(cas_server_url=ISSUER + "/changed")
    with pytest.raises(UnauthorizedException):
        await auth._resolve_or_provision_external_user(
            db, "ada", AuthProviderEnum.CAS, revision=1
        )
    lookup.assert_not_awaited()
    assert db.events[-1] == "lock"


@pytest.mark.asyncio
async def test_first_login_wins_race_before_settings_commit(db, monkeypatch):
    await db.save(**CAS)
    async with _client(db, monkeypatch) as client:
        login = await client.get("/auth/cas/login")
        service_url = parse_qs(urlsplit(login.headers["location"]).query)["service"][0]

        async def complete_login(*args, **kwargs):
            result = await client.get(service_url + "&ticket=ST-private")
            assert result.headers["location"] == "/"

        original = sso._CHECK_TARGET

        async def validate(request):
            if request.url.path == "/new":
                await complete_login()
            await original(request)

        monkeypatch.setattr(sso, "_CHECK_TARGET", validate)
        with pytest.raises(ConflictException):
            await db.save(cas_server_url=ISSUER + "/new")
        assert db.events[-2:] == ["lock", "accounts"]
        assert db.row.revision == 1


@pytest.mark.asyncio
async def test_oidc_template_issuer_is_rejected_before_discovery(db):
    with pytest.raises(InvalidException):
        await db.save(**{**OIDC, "oidc_issuer": ISSUER + "/{tenantid}"})
    assert not db.outbound and db.row is None


@pytest.mark.asyncio
async def test_oidc_discovery_binding_and_credentials(db):
    await db.save(**OIDC)
    db.account = "OIDC"
    with pytest.raises(InvalidException):
        await db.save(oidc_issuer=ISSUER + "/different")
    await db.save(external_auth_full_name="name")
    assert (await sso.resolve_authentication(db, db.cfg))[
        1
    ].oidc_client_secret == "client-secret"
    db.discovery["token_endpoint"] = ISSUER + "/new-token"
    with pytest.raises(InvalidException) as error:
        await db.save(oidc_pkce=False)
    assert error.value.message == "Replace the client secret for a new token endpoint"
    await db.save(enabled=False)
    with pytest.raises(InvalidException):
        await db.save(enabled=True)
    await db.save(enabled=True, oidc_client_secret="rotated")
    assert (await sso.resolve_authentication(db, db.cfg))[
        1
    ].oidc_client_secret == "rotated"
    with pytest.raises(InvalidException):
        await db.save(oidc_client_secret=None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "override",
    [
        {"issuer": "https://other.example"},
        {"issuer": ISSUER + "/other"},
        {"issuer": ISSUER + "//"},
        {"token_endpoint": "https://[::ffff:169.254.169.254]/token"},
        {"authorization_endpoint": "https://user:secret@identity.example/authorize"},
        {"jwks_uri": "http://identity.example/keys"},
        {"userinfo_endpoint": None},
        {"end_session_endpoint": "https://127.0.0.1/path"},
    ],
)
async def test_discovery_rejects_invalid_issuer_and_endpoints(db, override):
    db.discovery.update(override)
    with pytest.raises(InvalidException):
        await db.save(**OIDC)
    assert db.row is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider,field", [("oidc", "oidc_client_secret"), ("saml", "saml_sp_private_key")]
)
async def test_empty_credentials_do_not_require_encryption(
    db, monkeypatch, provider, field
):
    monkeypatch.setattr(storage, "_deployment_key", None)
    result = await db.save(provider=provider, **{field: ""})
    assert not result.secrets_set and db.row.encrypted_secrets is None
    assert field not in db.row.value


@pytest.mark.asyncio
async def test_saml_key_pair_and_signed_settings(db, saml):
    await db.save(**saml)
    db.account = "SAML"
    cert, private = _pair()
    with pytest.raises(InvalidException):
        await db.save(saml_sp_x509_cert=cert)
    with pytest.raises(InvalidException):
        await db.save(saml_idp_server_url=ISSUER + "/new")
    with pytest.raises(InvalidException):
        await db.save(saml_idp_x509_cert=cert + private)
    await db.save(
        saml_idp_x509_cert=cert, saml_sp_x509_cert=cert, saml_sp_private_key=private
    )
    _, cfg = await sso.resolve_authentication(db, db.cfg)
    assert cfg.saml_sp_private_key == private
    assert auth._saml_settings(cfg)["security"]["wantAssertionsSigned"]
    assert not auth._saml_unsigned_escape_hatch(cfg)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "endpoint",
    ["//other.example", "https://other.example", "../other", "/check?extra=1"],
)
async def test_cas_endpoint_must_be_relative_path(db, endpoint):
    with pytest.raises(InvalidException):
        await db.save(**CAS, cas_validate_endpoint=endpoint)


@pytest.mark.asyncio
async def test_old_deployment_and_local_login_survive_unavailable_settings(
    db, monkeypatch, caplog
):
    db.cfg.cas_server_url = ISSUER + "/cas"
    db.cfg._deployment_fields = frozenset({"cas_server_url"})
    db.cfg.init_auth()
    async with _client(db, monkeypatch) as client:
        assert (
            "requires_https"
            not in (await client.get("/auth/config")).json()["external_auth"]
        )
        result = await client.get("/auth/cas/login")
        assert parse_qs(urlsplit(result.headers["location"]).query)["service"] == [
            BASE + "/auth/cas/callback"
        ]
        assert db.events == []
        assert not (await service.get_setting(db, db.cfg, "authentication")).editable
        with pytest.raises(ConflictException):
            await db.save(**OIDC)
        monkeypatch.setattr(
            service, "read_online", AsyncMock(side_effect=RuntimeError("private"))
        )
        assert (await client.get("/auth/cas/login")).status_code == 503
        assert "Failed to resolve SSO settings (RuntimeError)" in caplog.text
        assert "private" not in caplog.text
        monkeypatch.setattr(
            auth,
            "authenticate_user",
            AsyncMock(return_value=SimpleNamespace(name="admin", id=1)),
        )
        result = await client.post(
            "/auth/login", data={"username": "admin", "password": "local"}
        )
        assert result.cookies[auth.SESSION_COOKIE_NAME] == "session-admin"
        assert (await client.post("/auth/logout")).status_code == 200


@pytest.mark.asyncio
async def test_saml_can_clear_optional_sp_material_without_disabling_verification(
    db, saml
):
    await db.save(**saml)
    saved = await db.save(saml_sp_private_key=None, saml_sp_x509_cert=None)
    assert saved.secrets_set == []
    _, config = await sso.resolve_authentication(db, db.cfg)
    settings = auth._saml_settings(config)
    assert not settings["sp"]["privateKey"]
    assert settings["security"]["wantAssertionsSigned"]
    assert not settings["security"].get("authnRequestsSigned")


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["oidc", "saml", "cas"])
async def test_adopt_deployment_identity_with_existing_accounts(
    db, provider, saml, monkeypatch
):
    draft = _draft(provider, saml)
    deployed = draft.copy()
    if provider == "cas":
        deployed["cas_validate_endpoint"] = "p3/serviceValidate"
    cfg = _deployment(db, monkeypatch, deployed)
    db.account = provider.upper()
    with monkeypatch.context() as patch:
        patch.setattr(storage, "_deployment_key", None)
        await service.suspend_deployment_settings(db, cfg)
    assert not (await service.get_setting(db, cfg, "authentication")).editable
    assert await sso.resolve_authentication(db, cfg) == (None, cfg)
    assert await sso.resolve_authentication(db, db.cfg) == (None, db.cfg)
    assert db.row.suspended and db.row.encrypted_secrets is None
    assert not set(db.row.value).intersection(draft)
    assert "client-secret" not in str(db.row.value)
    assert "PRIVATE KEY" not in str(db.row.value)
    assert set(db.row.value["_deployment_bindings"][provider]) == set(
        sso._IDENTITY[provider]
    )
    mapping = "cas_username_attribute" if provider == "cas" else "external_auth_name"
    with pytest.raises(ConflictException):
        await db.save(**{**draft, mapping: "different"})
    if provider == "oidc":
        with monkeypatch.context() as patch:
            patch.setitem(db.discovery, "issuer", "https://another.example")
            with pytest.raises(ConflictException):
                await db.save(**{**draft, "oidc_issuer": db.discovery["issuer"]})
    view = await db.save(**draft)
    assert "_bindings" not in view.model_dump_json()
    assert "_deployment_bindings" not in db.row.value
    revision, active = await sso.resolve_authentication(db, db.cfg)
    assert revision == view.revision
    assert active.external_auth_type == db.account


@pytest.mark.asyncio
@pytest.mark.parametrize("published, entered", [("/", ""), ("/", "/"), ("", "/")])
@pytest.mark.parametrize("enabled", [True, False])
async def test_adopt_published_oidc_issuer(
    db, monkeypatch, published, entered, enabled
):
    db.discovery["issuer"] = ISSUER + published
    cfg = _deployment(db, monkeypatch, OIDC)
    db.account = "OIDC"
    await service.suspend_deployment_settings(db, cfg)
    assert not db.outbound
    assert cfg.oidc_issuer == ISSUER
    view = await db.save(
        **{**OIDC, "oidc_issuer": ISSUER + entered, "enabled": enabled}
    )
    assert view.value["oidc_issuer"] == db.discovery["issuer"]
    assert db.row.value["oidc_issuer"] == db.discovery["issuer"]
    assert db.row.value["_bindings"]["oidc"]["oidc_issuer"] == db.discovery["issuer"]
    if not enabled:
        assert not db.outbound and not view.value["enabled"]
        assert "_openid_configuration" not in db.row.value
        await db.save(enabled=True)
    _, active = await sso.resolve_authentication(db, db.cfg)
    assert (
        active.oidc_issuer
        == active.openid_configuration["issuer"]
        == db.discovery["issuer"]
    )
    # Re-entering the same provider URL must not require replacing its secret.
    await db.save(oidc_issuer=ISSUER + entered)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change", [{"oidc_issuer": ISSUER + "/tenant"}, {"external_auth_name": "other"}]
)
async def test_disabled_oidc_draft_rejects_identity_changes(db, monkeypatch, change):
    db.discovery["issuer"] = ISSUER + "/"
    cfg = _deployment(db, monkeypatch, OIDC)
    db.account = "OIDC"
    await service.suspend_deployment_settings(db, cfg)
    with pytest.raises(ConflictException):
        await db.save(**{**OIDC, "enabled": False, **change})
    assert not db.outbound and db.row.suspended


@pytest.mark.asyncio
async def test_unusable_published_issuer_does_not_leave_a_trusted_binding(
    db, monkeypatch
):
    cfg = _deployment(db, monkeypatch, OIDC)
    db.account = "OIDC"
    await service.suspend_deployment_settings(db, cfg)
    cfg.openid_configuration = {"issuer": ISSUER + "?secret=private"}
    await service.suspend_deployment_settings(db, cfg)
    assert "private" not in str(db.row.value)
    with pytest.raises(ConflictException):
        await db.save(**OIDC)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider, field",
    [
        ("oidc", "external_auth_name"),
        ("saml", "external_auth_name"),
        ("saml", "saml_sp_attribute_prefix"),
        ("cas", "cas_username_attribute"),
    ],
)
async def test_empty_identity_mapping_is_unset(db, monkeypatch, saml, provider, field):
    draft = _draft(provider, saml)
    cfg = _deployment(db, monkeypatch, {**draft, field: ""})
    db.account = provider.upper()
    await service.suspend_deployment_settings(db, cfg)
    assert db.row.value["_deployment_bindings"][provider][field] is None
    await db.save(**{**draft, field: None})
    # Existing records may contain an empty string on either side of the check.
    db.row.value["_bindings"][provider][field] = ""
    await sso.resolve_authentication(db, db.cfg)
    await db.save(**{field: None})
    with pytest.raises(ConflictException):
        await db.save(**{field: "different"})


@pytest.mark.asyncio
async def test_frozen_deployment_rejects_changed_identity_without_writes(
    db, monkeypatch
):
    db.discovery["issuer"] = ISSUER + "/"
    cfg = _deployment(db, monkeypatch, {**OIDC, "external_auth_name": ""})
    await service.suspend_deployment_settings(db, cfg)
    monkeypatch.setattr(service, "_read_only", lambda: True)
    db.events.clear()
    cfg.oidc_issuer = db.discovery["issuer"]
    cfg.external_auth_name = None
    await service.suspend_deployment_settings(db, cfg)
    cfg.external_auth_name = "private-mapping"
    with pytest.raises(RuntimeError, match="authentication") as error:
        await service.suspend_deployment_settings(db, cfg)
    assert "private-mapping" not in str(error.value)
    assert db.events == ["read", "read"]


@pytest.mark.asyncio
@pytest.mark.parametrize("changed", [False, True])
async def test_reenable_after_deployment_uses_last_identity(db, monkeypatch, changed):
    await db.save(**OIDC)
    db.account = "OIDC"
    token = db.row.encrypted_secrets
    deployed = _deployment(db, monkeypatch, {**OIDC, "oidc_client_secret": "rotated"})
    await service.suspend_deployment_settings(db, deployed)
    assert db.row.suspended and db.row.revision == 2
    if changed:
        deployed.external_auth_name = "other"
    await service.suspend_deployment_settings(db, deployed)
    assert db.row.encrypted_secrets == token
    assert await sso.resolve_authentication(db, db.cfg) == (None, db.cfg)
    detail = await service.get_setting(db, db.cfg, "authentication")
    assert detail.hint == "review_required" and not detail.value["enabled"]
    if changed:
        with pytest.raises(ConflictException):
            await db.save(enabled=True)
        await db.save(enabled=True, external_auth_name="other")
    else:
        assert db.row.revision == 2
        await db.save(enabled=True)
    _, active = await sso.resolve_authentication(db, db.cfg)
    assert active.external_auth_name == deployed.external_auth_name
    assert active.oidc_client_secret == OIDC["oidc_client_secret"]


@pytest.mark.asyncio
async def test_unsafe_deployment_url_cannot_reuse_an_earlier_binding(db, monkeypatch):
    cfg = _deployment(db, monkeypatch, CAS)
    db.account = "CAS"
    await service.suspend_deployment_settings(db, cfg)
    cfg.cas_server_url = "https://user:private@identity.example/cas"
    await service.suspend_deployment_settings(db, cfg)
    assert "private" not in str(db.row.value)
    with pytest.raises(ConflictException):
        await db.save(**CAS)


@pytest.mark.asyncio
async def test_suspension_without_a_recorded_deployment_identity_fails_closed(db):
    await db.save(**CAS)
    db.row.suspended = True
    db.row.revision += 1
    db.account = "CAS"
    assert await sso.resolve_authentication(db, db.cfg) == (None, db.cfg)
    with pytest.raises(ConflictException):
        await db.save(enabled=True)
    await db.save(enabled=False)
    assert db.row.value["_bindings"] == {}
    assert "_suspended" not in db.row.value
    with pytest.raises(ConflictException):
        await db.save(enabled=True)


@pytest.mark.asyncio
async def test_logout_never_sends_old_token_to_new_endpoint(db, monkeypatch):
    await db.save(**OIDC)
    async with _client(db, monkeypatch) as client:
        client.cookies.set(auth.SSO_LOGIN_COOKIE_NAME, "settings.1")
        client.cookies.set(auth.OIDC_ID_TOKEN_COOKIE_NAME, "private-id-token")
        db.discovery["end_session_endpoint"] = "https://changed.example/logout"
        await db.save(oidc_client_secret="rotated")
        response = await client.post("/auth/logout")
        assert response.json() == {"logout_url": None}
        assert "private-id-token" not in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["oidc", "saml", "cas"])
async def test_deployment_summary_is_read_only_and_does_not_return_secrets(
    db, provider, saml, monkeypatch
):
    draft = _draft(provider, saml)
    db.cfg = _deployment(db, monkeypatch, draft)
    assert (await sso.resolve_authentication(db, db.cfg)) == (None, db.cfg)
    view = await service.get_setting(db, db.cfg, "authentication")
    assert (
        view.source == "deployment"
        and view.value["provider"] == provider
        and not view.editable
    )
    assert set(view.secrets_set) == set(sso.AUTHENTICATION.secret_fields).intersection(
        draft
    )
    assert not set(view.value).intersection(sso.AUTHENTICATION.secret_fields)
    assert db.events == []


@pytest.mark.asyncio
async def test_deployment_summary_hides_credentials_in_legacy_urls(db):
    db.cfg.cas_server_url = "https://user:private@identity.example/cas"
    db.cfg.cas_callback_url = "https://console.example/cas?token=private"
    db.cfg._deployment_fields = frozenset({"cas_server_url"})
    db.cfg.init_auth()

    view = await service.get_setting(db, db.cfg, "authentication")
    assert view.source == "deployment" and not view.editable
    assert "private" not in view.model_dump_json()
    assert db.cfg.cas_server_url == "https://user:private@identity.example/cas"
    assert db.cfg.cas_callback_url == "https://console.example/cas?token=private"
    db.cfg.cas_server_url = "http://identity.example/cas"
    view = await service.get_setting(db, db.cfg, "authentication")
    assert view.value["cas_server_url"] == db.cfg.cas_server_url


@pytest.mark.asyncio
@pytest.mark.parametrize("oversize", [True, False])
async def test_discovery_rejects_oversize_or_redirect_without_following(
    db, monkeypatch, oversize
):
    response = (
        httpx.Response(200, content=b"x" * (2 * 1024 * 1024 + 1))
        if oversize
        else httpx.Response(
            302, headers={"Location": "https://169.254.169.254/metadata"}
        )
    )
    transport = AsyncMock(return_value=response)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", transport)
    with pytest.raises(InvalidException):
        await db.save(**OIDC)
    transport.assert_awaited_once()
    assert db.row is None


@pytest.mark.asyncio
@pytest.mark.parametrize("deployment", [True, False])
async def test_oidc_lookup_logs_only_exception_type(
    db, deployment, monkeypatch, caplog
):
    if deployment:
        db.cfg = _deployment(db, monkeypatch, OIDC)
    else:
        await db.save(**OIDC)
    monkeypatch.setattr(
        auth, "get_oidc_user_data", AsyncMock(side_effect=ValueError("private-claim"))
    )
    async with _client(db, monkeypatch) as client:
        login = await client.get("/auth/oidc/login")
        state = parse_qs(urlsplit(login.headers["location"]).query)["state"][0]
        response = await client.get(
            "/auth/oidc/callback", params={"state": state, "code": "test"}
        )
    assert response.headers["location"] == auth.AUTH_FAILED_LOGIN_URL
    assert "OIDC user lookup failed (ValueError)" in caplog.text
    assert "private-claim" not in caplog.text + response.text


@pytest.mark.asyncio
async def test_failed_login_and_draft_do_not_log_credentials(db, monkeypatch, caplog):
    await db.save(**OIDC)
    async with _client(db, monkeypatch) as client:
        login = await client.get("/auth/oidc/login")
        params = parse_qs(urlsplit(login.headers["location"]).query)
        monkeypatch.setattr(
            sso.SSOClient,
            "request",
            AsyncMock(side_effect=RuntimeError("client-secret")),
        )
        failure = await client.get(
            "/auth/oidc/callback", params={"state": params["state"][0], "code": "test"}
        )
        assert failure.headers["location"] == auth.AUTH_FAILED_LOGIN_URL
        with pytest.raises(InvalidException) as exc:
            await service.test_setting(db, db.cfg, "authentication", db.body({}))
    assert "client-secret" not in exc.value.message + caplog.text
    assert db.row.revision == 1


@pytest.mark.asyncio
async def test_disabled_settings_do_not_accept_new_username_mapping(db):
    await db.save(**CAS)
    db.account = "CAS"
    with pytest.raises(ConflictException):
        await db.save(enabled=False, cas_username_attribute="different")
    assert db.row.revision == 1
    await db.save(enabled=False)
    with pytest.raises(ConflictException):
        await db.save(cas_username_attribute="different")


@pytest.mark.asyncio
async def test_online_oidc_flow_crosses_replicas_only_with_valid_state(db, monkeypatch):
    await db.save(**OIDC)
    async with _client(db, monkeypatch) as first:
        login = await first.get("/auth/oidc/login")
        state = parse_qs(urlsplit(login.headers["location"]).query)["state"][0]
    db.cfg = db.cfg.model_copy()
    async with _client(db, monkeypatch) as second:
        for invalid in (state + "forged", sso_state_expired(db.cfg)):
            second.cookies.set(auth.OIDC_STATE_COOKIE_NAME, invalid)
            response = await second.get(
                "/auth/oidc/callback", params={"state": invalid, "code": "test"}
            )
            assert response.headers["location"] == auth.AUTH_FAILED_LOGIN_URL
        assert db.account is None
        second.cookies.set(auth.OIDC_STATE_COOKIE_NAME, state)
        response = await second.get(
            "/auth/oidc/callback", params={"state": state, "code": "test"}
        )
        assert response.headers["location"] == "/"
        assert db.user.name == "ada"


def sso_state_expired(cfg):
    config = cfg.model_copy(update={"external_auth_type": AuthProviderEnum.OIDC})
    return auth._sign_flow(config, 1, "nonce", 1)


@pytest.mark.asyncio
async def test_incomplete_internal_record_never_falls_back_to_startup_config(
    db, monkeypatch
):
    await db.save(**OIDC)
    db.cfg.external_auth_type = AuthProviderEnum.CAS
    db.row.value.pop("_bindings")
    async with _client(db, monkeypatch) as client:
        for path in ("/auth/config", "/auth/cas/login", "/auth/oidc/login"):
            result = await client.get(path)
            assert result.status_code == 503
            assert "client-secret" not in result.text

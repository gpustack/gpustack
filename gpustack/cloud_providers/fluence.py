"""
Async client and cloud provider adapter for the Fluence GPU cloud API (v3).

Fluence authenticates with a long-lived API key sent in the ``X-API-KEY``
header. A failure is a JSON body ``{"code", "error", "details"}`` and this
client raises :class:`FluenceAPIError` for it; a success is the resource
itself, not wrapped in an envelope.

Creation is asynchronous: ``POST /v3/gpu/instances`` returns as soon as the
request is accepted, and the caller polls ``GET /v3/gpu/instances/{id}`` until
the instance is ``running`` or ``isTerminal``.

Two differences from the other providers shape the adapter:

* Instances are rented from an *offer* (GPU model, count, location, price), so
  ``CloudInstanceCreate.type`` carries an offer id from ``GET /v3/gpu/offers``
  and the location comes with it.
* A VM's first-boot script is a plain shell script that starts with ``#!``, not
  cloud-init. The worker's cloud-config is rendered into such a script by
  :class:`FluenceUserDataTemplate`.
"""

import asyncio
from dataclasses import dataclass
import hashlib
import logging
import re
import shlex
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

import httpx
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from gpustack_runtime.detector import ManufacturerEnum

from gpustack.config.config import get_global_config
from gpustack.schemas.clusters import Volume
from gpustack.cloud_providers.user_data import UserDataTemplate
from .abstract import (
    CloudInstance,
    CloudInstanceCreate,
    InstanceProvisioningFailed,
    InstanceState,
    ProviderClientBase,
)

logger = logging.getLogger(__name__)

API_PREFIX = "/v3/gpu"

DEFAULT_TIMEOUT = 30
# Each offer states its own cap in ``capabilities.startupScriptMaxBytes``; every
# VM offer observed so far says 16 KiB, which stands in when it is absent.
DEFAULT_STARTUP_SCRIPT_MAX_BYTES = 16384
# The Idempotency-Key header: 1 to 128 ASCII letters, digits and . _ : -
IDEMPOTENCY_KEY_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
# Instance names are 1 to 25 of a-z, 0-9 and '-'.
MAX_INSTANCE_NAME_SIZE = 25
DEFAULT_INSTANCE_NAME = "gpustack-worker"
# At most 16 labels: keys 1 to 63 of a-z 0-9 . _ - starting with a letter or
# digit, values 1 to 63 of A-Z a-z 0-9 . _ -
MAX_LABELS = 16
LABEL_MAX_SIZE = 63
# Credential.external_id is a String(255).
MAX_SSH_KEY_ID_SIZE = 255
# Pauses between looks for an instance whose create outcome is not known: a
# create still in flight, a 429 or a dropped connection can all hide an instance
# that exists. A longer Retry-After from the API takes precedence.
RECOVERY_DELAYS = (2.0, 5.0, 10.0)
# Distributions the worker bootstrap can set up (it installs with apt).
SUPPORTED_DISTRIBUTIONS = ("ubuntu", "debian")


# Statuses the API documents: pending, provisioning, running, updating,
# terminating, ended, failed. A value it does not list is newer than the
# document, so the mapping falls back on ``isTerminal`` for those.
status_mapping = {
    "pending": InstanceState.CREATED,
    "provisioning": InstanceState.CREATED,
    "running": InstanceState.RUNNING,
    # A running machine whose container or ports are being changed.
    "updating": InstanceState.RUNNING,
    "terminating": InstanceState.STOPPING,
    "ended": InstanceState.TERMINATED,
    "failed": InstanceState.FAILED,
}

# Headers that carry the caller's own credentials in a proxied request.
CALLER_CREDENTIAL_HEADERS = (
    "authorization",
    "proxy-authorization",
    "cookie",
    "x-api-key",
)

# States an instance can no longer leave for ``running``.
TERMINAL_STATES = (InstanceState.FAILED, InstanceState.TERMINATED)


def to_instance_state(status: Optional[str], is_terminal: bool) -> InstanceState:
    """``isTerminal`` outranks the status text: an instance the API calls terminal
    never becomes a live state, whatever else the status says. ``failed`` stays
    ``FAILED`` so that the reason is not lost."""
    mapped = status_mapping.get(status or "")
    if is_terminal:
        return mapped if mapped in TERMINAL_STATES else InstanceState.TERMINATED
    if mapped is not None:
        return mapped
    return InstanceState.UNKNOWN


class _Model(BaseModel):
    """Responses are read leniently: unknown fields are dropped, not refused."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")


class Gpu(_Model):
    vendor: Optional[str] = None
    model: Optional[str] = None
    count: Optional[int] = None
    display_name: Optional[str] = Field(default=None, alias="displayName")


class Hardware(_Model):
    gpu: Optional[Gpu] = None
    vcpu: Optional[int] = None
    memory_gib: Optional[float] = Field(default=None, alias="memoryGib")


class Capabilities(_Model):
    startup_script: Optional[bool] = Field(default=None, alias="startupScript")
    startup_script_max_bytes: Optional[int] = Field(
        default=None, alias="startupScriptMaxBytes"
    )


class Offer(_Model):
    """A rentable machine configuration: GPU, location, price and what it takes."""

    id: str
    workload: Optional[str] = None
    hardware: Optional[Hardware] = None
    os_images: List[str] = Field(default_factory=list, alias="osImages")
    capabilities: Optional[Capabilities] = None


class Connection(_Model):
    kind: Optional[str] = None
    host: Optional[str] = None
    port: Optional[int] = None
    user: Optional[str] = None


class Failure(_Model):
    code: Optional[str] = None
    reason: Optional[str] = None


class Instance(_Model):
    id: str
    name: Optional[str] = None
    # Kept a plain string: a status newer than the API document must not turn
    # into a parse error for the instance (or the page of them) it appears on.
    status: Optional[str] = None
    is_terminal: bool = Field(default=False, alias="isTerminal")
    status_detail: Optional[str] = Field(default=None, alias="statusDetail")
    labels: Dict[str, str] = Field(default_factory=dict)
    connection: Optional[Connection] = None
    failure: Optional[Failure] = None


# ``unusable_response`` is raised by this client, for a success it cannot read.
OUTCOME_UNKNOWN_CODES = (
    "operation_outcome_unknown",
    "request_in_progress",
    "unusable_response",
)


class FluenceAPIError(Exception):
    """Raised when the API answers with an error or cannot be reached."""

    def __init__(
        self,
        message: str,
        status_code: Optional[int] = None,
        code: Optional[str] = None,
        retry_after: Optional[str] = None,
    ):
        # The response body is not kept: it is server-controlled text that can
        # echo the request, API key included, and ``Exception.args`` is what
        # repr() and any serialization of the error would carry.
        super().__init__(message, status_code, code, retry_after)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.retry_after = retry_after

    def __str__(self) -> str:
        return (
            f"Fluence API error (status={self.status_code}, code={self.code}): "
            f"{self.message}"
        )

    @property
    def outcome_unknown(self) -> bool:
        """Whether a create that raised this may still have been accepted.

        A transport failure, a server error and an in-flight replay all leave
        the request's fate open, so the caller has to look the instance up by
        its idempotency key before deciding anything.
        """
        return (
            self.status_code is None
            or self.status_code >= 500
            or self.code in OUTCOME_UNKNOWN_CODES
        )


class FluenceClient:
    """Async client for the parts of the Fluence GPU API a worker's lifecycle uses."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        timeout: float = DEFAULT_TIMEOUT,
        client: Optional[httpx.AsyncClient] = None,
    ):
        """``client`` lets the caller inject a shared or mocked ``AsyncClient``; it
        is not closed by this class and every request carries an absolute URL."""
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout)

    async def __aenter__(self) -> "FluenceClient":
        return self

    async def __aexit__(self, *_exc_info):
        await self.aclose()

    async def aclose(self):
        if self._owns_client:
            await self._client.aclose()

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> Any:
        url = f"{self._base_url}{API_PREFIX}{path}"
        request_headers = {"X-API-KEY": self._api_key, "Accept": "application/json"}
        if headers:
            request_headers.update(headers)
        failure: Optional[str] = None
        try:
            response = await self._client.request(
                method, url, json=json, headers=request_headers
            )
        except httpx.HTTPError as e:
            # The exception text can quote the rejected header bytes, API key
            # included (a key with a stray newline does this), so only its type
            # is kept. The raise sits outside this block so that the original
            # exception is not chained to the new one.
            failure = type(e).__name__
        if failure is not None:
            raise FluenceAPIError(f"Request to {method} {url} failed: {failure}")

        try:
            body = response.json()
        except ValueError:
            body = None

        if response.is_error:
            message = response.text
            code = None
            if isinstance(body, dict):
                code = body.get("code")
                message = body.get("error") or message
            raise FluenceAPIError(
                self._redact(str(message)),
                status_code=response.status_code,
                code=self._redact(str(code)) if code is not None else None,
                retry_after=response.headers.get("Retry-After"),
            )
        if method == "DELETE" and not response.content:
            # A delete may answer 204 with nothing to parse.
            return {}
        if not isinstance(body, dict):
            # A success the client cannot read says nothing about what the
            # server did, so a create that gets here has to be looked up by key.
            raise FluenceAPIError(
                f"Unexpected response body from {method} {url}",
                status_code=response.status_code,
                code="unusable_response",
            )
        return body

    def _redact(self, text: str) -> str:
        """Drop the API key from text that came back from the server, in case an
        error body echoes the request."""
        key = self._api_key.strip()
        return text.replace(key, "***") if key else text

    async def get_offer(self, offer_id: str) -> Offer:
        return Offer(**await self._request("GET", f"/offers/{offer_id}"))

    async def create_instance(
        self,
        offer: Offer,
        idempotency_key: str,
        ssh_key: str,
        startup_script: str,
        name: Optional[str] = None,
        os_image: Optional[str] = None,
        labels: Optional[Dict[str, str]] = None,
    ) -> Instance:
        """Rent a VM from ``offer``.

        The same ``idempotency_key`` with the same body returns the instance the
        first request made, with 200 instead of 201. The key stays bound to that
        instance for good, even if it later fails, so a new attempt after a
        failure needs a new key.
        """
        gpu = offer.hardware.gpu if offer.hardware else None
        if gpu is None or not (gpu.vendor and gpu.model and gpu.count):
            raise ValueError(f"Fluence offer {offer.id} does not describe its GPU")
        vm: Dict[str, Any] = {"sshKey": ssh_key, "startupScript": startup_script}
        if os_image:
            vm["osImage"] = os_image
        body: Dict[str, Any] = {
            "requirements": {
                "workload": "vm",
                "offerId": offer.id,
                "gpu": {
                    "vendor": gpu.vendor,
                    "model": gpu.model,
                    "count": gpu.count,
                },
            },
            "vm": vm,
        }
        if name:
            body["name"] = name
        if labels:
            body["labels"] = labels
        logger.info(f"Creating Fluence VM from offer {offer.id}")
        data = await self._request(
            "POST",
            "/instances",
            json=body,
            headers={"Idempotency-Key": idempotency_key},
        )
        try:
            return Instance(**data)
        except (ValidationError, TypeError) as e:
            raise FluenceAPIError(
                "Fluence accepted the create but the instance in the response "
                f"could not be read ({type(e).__name__})",
                status_code=200,
                code="unusable_response",
            ) from None

    async def get_instance(self, instance_id: str) -> Instance:
        return Instance(**await self._request("GET", f"/instances/{instance_id}"))

    async def get_instance_by_idempotency_key(
        self, idempotency_key: str
    ) -> Optional[Instance]:
        """The instance a creation made, or None when none was accepted."""
        try:
            data = await self._request(
                "GET",
                "/instances/by-idempotency-key",
                headers={"Idempotency-Key": idempotency_key},
            )
        except FluenceAPIError as e:
            if e.status_code == 404:
                return None
            raise
        try:
            return Instance(**data)
        except (ValidationError, TypeError) as e:
            raise FluenceAPIError(
                "The instance in the lookup response could not be read "
                f"({type(e).__name__})",
                status_code=200,
                code="unusable_response",
            ) from None

    async def delete_instance(self, instance_id: str) -> None:
        """End an instance and stop its billing. Repeats are harmless: an
        instance that already ended answers with its current state."""
        logger.info(f"Deleting Fluence instance {instance_id}")
        await self._request("DELETE", f"/instances/{instance_id}")


def get_endpoint() -> str:
    """Base URL of the Fluence API, from the server's ``fluence_api_base_url``.

    That setting carries a default, so this always resolves to a host. Paths
    are sent under ``/v3/gpu`` by this client and as given by the credential
    proxy, so the base carries no prefix.
    """
    return get_global_config().fluence_api_base_url.rstrip("/")


def _cloud_config_to_shell(config: Dict[str, Any]) -> str:
    """Render a cloud-config document as the shell script Fluence runs on first boot.

    Covers the sections GPUStack's worker template uses: ``write_files``, the
    apt ones (``package_update``, ``package_upgrade``, ``packages``), ``runcmd``
    and ``power_state`` for a reboot. Like cloud-init, a failing command does not
    stop the ones after it.
    """
    lines = [
        "#!/bin/bash",
        "# First-boot setup for a GPUStack worker.",
        "exec >>/var/log/gpustack-bootstrap.log 2>&1",
        "",
    ]
    for entry in config.get("write_files") or []:
        lines.extend(_write_file_lines(entry))
    packages = list(dict.fromkeys(config.get("packages") or []))
    if config.get("package_update") or packages:
        lines.append("apt-get update")
    if config.get("package_upgrade"):
        lines.append("DEBIAN_FRONTEND=noninteractive apt-get -y upgrade")
    if packages:
        lines.append(
            "DEBIAN_FRONTEND=noninteractive apt-get install -y "
            + " ".join(shlex.quote(p) for p in packages)
        )
    for command in config.get("runcmd") or []:
        if isinstance(command, str):
            lines.append(command)
        else:
            lines.append(shlex.join(str(part) for part in command))
    if (config.get("power_state") or {}).get("mode") == "reboot":
        lines.append("nohup sh -c 'sleep 30; reboot' >/dev/null 2>&1 &")
    return "\n".join(lines) + "\n"


def _write_file_lines(entry: Dict[str, Any]) -> List[str]:
    path = entry["path"]
    content = str(entry.get("content", ""))
    permissions = str(entry.get("permissions") or "0644")
    quoted_path = shlex.quote(path)
    # The file exists with its final mode before any content lands in it, so a
    # secret (the registration token) is never readable, even briefly.
    delimiter = "GPUSTACK_EOF_" + hashlib.sha256(content.encode()).hexdigest()[:12]
    while delimiter in content:
        delimiter += "_"
    if not content.endswith("\n"):
        content += "\n"
    return [
        f"install -D -m {shlex.quote(permissions)} /dev/null {quoted_path}",
        f"cat > {quoted_path} <<'{delimiter}'",
        content + delimiter,
        "",
    ]


class FluenceUserDataTemplate(UserDataTemplate):
    """The worker's first-boot document, rendered as a shell script."""

    # An image that ships Docker must not also get ``docker.io``, which
    # conflicts with the Docker packages already on it.
    image_has_docker: bool = False

    def format(self) -> str:
        config = yaml.safe_load(super().format())
        if self.image_has_docker:
            config["packages"] = [
                p for p in config.get("packages") or [] if p != "docker.io"
            ]
        return _cloud_config_to_shell(config)


@dataclass(frozen=True)
class BootstrapProfile:
    """What an OS image already has, and so what first boot must still do."""

    distribution: str
    driver_shipped: bool
    docker_shipped: bool


def _bootstrap_profile(os_image: Optional[str]) -> BootstrapProfile:
    """Read an OS image slug (``ubuntu-24.04-cuda12.8-docker``) for what it ships.

    No image means the API's default, which is taken to be a CUDA-ready Ubuntu.
    An image the bootstrap cannot set up is refused here, before a VM is rented
    for it.
    """
    slug = (os_image or "").strip().lower()
    if not slug:
        return BootstrapProfile("ubuntu", driver_shipped=True, docker_shipped=True)
    match = re.match(r"[a-z]+", slug)
    distribution = match.group(0) if match else ""
    if distribution not in SUPPORTED_DISTRIBUTIONS:
        raise ValueError(
            f"Fluence OS image {os_image!r} is not supported: the worker setup "
            f"installs with apt, so pick an {' or '.join(SUPPORTED_DISTRIBUTIONS)} "
            "image"
        )
    parts = slug.split("-")
    return BootstrapProfile(
        distribution,
        driver_shipped=any(part.startswith("cuda") for part in parts),
        docker_shipped="docker" in parts,
    )


class FluenceProviderClient(ProviderClientBase):
    """Adapts :class:`FluenceClient` to the cloud provider lifecycle.

    * ``CloudInstanceCreate.type`` is the offer id (a UUID from
      ``GET /v3/gpu/offers``) and ``image`` one of that offer's ``osImages``
      (blank for the default). ``region`` is ignored: the offer fixes the
      location.
    * The create request takes the SSH public key by value and there is no
      key registry to attach from, so ``create_ssh_key`` returns the public key
      itself as the "id". That is what ``Credential.external_id`` then holds and
      what ``ssh_key_id`` carries into ``create_instance``; ``delete_ssh_key``
      has nothing upstream to remove.
    * Block storage is not wired in yet, so volumes are rejected rather than
      silently dropped.
    """

    def __init__(self, api_key: str, base_url: Optional[str] = None):
        self._api_key = api_key
        self._base_url = base_url or get_endpoint()

    @asynccontextmanager
    async def _api(self) -> AsyncGenerator[FluenceClient, None]:
        """One short-lived HTTP client per call: provider clients are rebuilt on
        every reconcile, so a pool held on the instance would leak sockets."""
        client = FluenceClient(api_key=self._api_key, base_url=self._base_url)
        try:
            yield client
        finally:
            await client.aclose()

    async def create_instance(self, instance: CloudInstanceCreate) -> str:
        if not _is_uuid(instance.type):
            raise ValueError(
                f"Fluence instance type must be an offer id (UUID), got {instance.type!r}"
            )
        if not instance.ssh_key_id:
            raise ValueError(
                "Fluence requires the worker's SSH public key to create a VM"
            )
        if not instance.user_data:
            raise ValueError("Fluence requires user_data to bootstrap the worker")
        idempotency_key = _idempotency_key(instance)
        if not IDEMPOTENCY_KEY_PATTERN.match(idempotency_key):
            raise ValueError(
                "Fluence idempotency key must be 1 to 128 of letters, digits and . _ : -"
            )
        async with self._api() as client:
            offer = await client.get_offer(instance.type)
            _check_offer(offer, instance.user_data)
            try:
                created = await client.create_instance(
                    offer,
                    idempotency_key=idempotency_key,
                    ssh_key=instance.ssh_key_id,
                    startup_script=instance.user_data,
                    name=_instance_name(instance.name),
                    os_image=instance.image or None,
                    labels=_labels(instance.labels),
                )
            except FluenceAPIError as e:
                if not e.outcome_unknown:
                    raise
                # The create may have gone through. Asking by key is the only
                # safe way to find out: a new attempt would be a new key, and
                # with it a second, billed instance.
                created = await _recover_by_key(client, idempotency_key, e)
        if to_instance_state(created.status, created.is_terminal) in TERMINAL_STATES:
            # Replaying the key of an instance that already ended hands that same
            # instance back; only a new key can start over, so there is nothing to
            # wait for.
            raise InstanceProvisioningFailed(
                f"Fluence answered the create for {instance.name} with instance "
                f"{created.id} already {created.status}; recreate the worker to "
                "retry under a new idempotency key"
            )
        return created.id

    async def delete_instance(self, external_id: str):
        if not _is_uuid(external_id):
            # Nothing to delete, and raising would block the worker's deletion on
            # an id that can never resolve to an instance.
            logger.warning(f"Ignoring malformed Fluence instance id {external_id!r}")
            return
        async with self._api() as client:
            try:
                await client.delete_instance(external_id)
            except FluenceAPIError as e:
                if e.status_code == 404:
                    logger.info(
                        f"Fluence instance {external_id} no longer exists, skipping delete: {e}"
                    )
                    return
                raise

    async def get_instance(self, external_id: str) -> Optional[CloudInstance]:
        if not _is_uuid(external_id):
            logger.warning(f"Ignoring malformed Fluence instance id {external_id!r}")
            return None
        async with self._api() as client:
            try:
                instance = await client.get_instance(external_id)
            except FluenceAPIError as e:
                if e.status_code == 404:
                    return None
                raise
        if instance.is_terminal and instance.failure:
            logger.warning(
                f"Fluence instance {external_id} is {instance.status}: "
                f"{instance.failure.code} {instance.failure.reason or ''}".rstrip()
            )
        return _to_cloud_instance(instance)

    async def wait_for_started(
        self, external_id: str, backoff: int = 10, limit: int = 36
    ) -> CloudInstance:
        for _ in range(limit):
            instance = await self.get_instance(external_id)
            _raise_if_terminal(external_id, instance)
            if instance and instance.status == InstanceState.RUNNING:
                return instance
            await asyncio.sleep(backoff)
        raise TimeoutError(
            f"Fluence instance {external_id} did not start within {limit} retries"
        )

    async def wait_for_public_ip(
        self, external_id: str, backoff: int = 10, limit: int = 36
    ) -> CloudInstance:
        for _ in range(limit):
            instance = await self.get_instance(external_id)
            _raise_if_terminal(external_id, instance)
            if instance and instance.ip_address:
                return instance
            await asyncio.sleep(backoff)
        raise TimeoutError(
            f"Fluence instance {external_id} did not acquire an address within {limit} retries"
        )

    async def create_ssh_key(self, worker_name: str, public_key: str) -> Optional[str]:
        """The create request takes the key by value, so the public key is the id."""
        key = public_key.strip()
        if len(key) > MAX_SSH_KEY_ID_SIZE:
            raise ValueError(
                f"SSH public key is {len(key)} characters, over the "
                f"{MAX_SSH_KEY_ID_SIZE} a credential can record"
            )
        return key

    async def delete_ssh_key(self, id: str):
        """Nothing is registered upstream, so there is nothing to delete."""
        return

    async def create_volumes_and_attach(
        self, worker_id: int, external_id: str, region: str, *volumes: Volume
    ) -> List[str]:
        if volumes:
            raise NotImplementedError(
                "Fluence volumes are not supported yet; remove the worker pool's volumes"
            )
        return []

    async def construct_user_data(
        self,
        server_url,
        token,
        image_name,
        os_image,
        worker_name,
        secret_configs: Optional[Dict[str, Any]] = None,
        ssh_public_key: Optional[str] = None,
        *,
        trace_otlp_endpoint: Optional[str] = None,
    ) -> UserDataTemplate:
        profile = _bootstrap_profile(os_image)
        user_data = FluenceUserDataTemplate(
            server_url=server_url,
            token=token,
            image_name=image_name,
            secret_configs=secret_configs or {},
            worker_name=worker_name,
            trace_otlp_endpoint=trace_otlp_endpoint,
        )
        # The SSH key rides on the create request, so it is not written into
        # the script. CUDA images ship the NVIDIA driver, so setup only has to
        # point Docker at the runtime; any other image gets the driver installed
        # first (which reboots into it).
        user_data.distribution = profile.distribution
        user_data.setup_driver = ManufacturerEnum.NVIDIA
        user_data.install_driver = (
            None if profile.driver_shipped else ManufacturerEnum.NVIDIA
        )
        user_data.image_has_docker = profile.docker_shipped
        user_data.insert_runcmd("mkdir -p /var/lib/gpustack")
        return user_data

    @classmethod
    def get_api_endpoint(cls) -> str:
        return get_endpoint()

    @classmethod
    def process_header(cls, ak: str, sk: str, options: dict, headers: dict) -> dict:
        # The caller authenticated to GPUStack, not to Fluence, so none of its
        # credentials go upstream; only the provider key does.
        for name in list(headers):
            if name.lower() in CALLER_CREDENTIAL_HEADERS:
                del headers[name]
        headers["X-API-KEY"] = sk
        return headers


def _is_uuid(value: Optional[str]) -> bool:
    try:
        uuid.UUID(str(value))
    except (TypeError, ValueError):
        return False
    return True


def _check_offer(offer: Offer, user_data: str) -> None:
    """Refuse an offer the worker cannot be bootstrapped on, before renting it."""
    if offer.workload != "vm":
        raise ValueError(
            f"Fluence offer {offer.id} is a {offer.workload} offer, not a VM"
        )
    capabilities = offer.capabilities
    if capabilities is None or not capabilities.startup_script:
        raise ValueError(f"Fluence offer {offer.id} does not accept a startup script")
    limit = capabilities.startup_script_max_bytes or DEFAULT_STARTUP_SCRIPT_MAX_BYTES
    size = len(user_data.encode())
    # The script carries the registration token, so a script the API would cut
    # short is refused here rather than sent.
    if size > limit:
        raise ValueError(
            f"user_data is {size} bytes, over the {limit} bytes this Fluence offer allows"
        )


async def _recover_by_key(
    client: FluenceClient, idempotency_key: str, error: FluenceAPIError
) -> Instance:
    """Find the instance a create of unknown outcome made, if it made one.

    One look is not enough: a create still in flight is not found yet, and a
    429 or a dropped connection on the lookup says nothing either way. So the
    lookup is repeated a few times. If it never settles, the original error is
    raised and the key is logged, because an instance may exist under it.
    """
    lookup_error: Optional[FluenceAPIError] = None
    for attempt, delay in enumerate((0.0, *RECOVERY_DELAYS)):
        if attempt:
            if lookup_error is not None and lookup_error.retry_after:
                try:
                    delay = max(delay, min(float(lookup_error.retry_after), 30.0))
                except ValueError:
                    pass
            await asyncio.sleep(delay)
        try:
            found = await client.get_instance_by_idempotency_key(idempotency_key)
        except FluenceAPIError as e:
            lookup_error = e
            continue
        lookup_error = None
        if found is not None:
            logger.info(f"Fluence instance {found.id} was created despite: {error}")
            return found
    logger.warning(
        "Could not tell whether Fluence created an instance under idempotency "
        f"key {idempotency_key}: the create failed with {error}"
        + (f" and the lookup with {lookup_error}" if lookup_error else "")
    )
    if lookup_error is not None:
        raise error from lookup_error
    raise error


def _idempotency_key(instance: CloudInstanceCreate) -> str:
    """The replay-guard token to send, which Fluence requires on every create.

    Normally supplied by ``construct_cloud_instance``, which anchors it to the
    worker row so that it stays put across retries of one attempt and turns over
    for the next. The fallback only covers a hand-built ``CloudInstanceCreate``:
    it is stable, but has no notion of attempts.
    """
    if instance.idempotency_key:
        return instance.idempotency_key
    labels = instance.labels or {}
    identity = "/".join(str(labels.get(key, "")) for key in ("cluster_id", "worker_id"))
    digest = hashlib.sha256(f"{identity}/{instance.name}".encode()).hexdigest()
    return f"gpustack-{digest[:32]}"


def _instance_name(name: Optional[str]) -> str:
    """A name Fluence takes: 1 to 25 of a-z, 0-9 and '-'.

    A longer one keeps its head and gains a hash of the whole name, so two long
    names that share a prefix stay apart.
    """
    cleaned = re.sub(r"[^a-z0-9-]+", "-", (name or "").lower()).strip("-")
    if not cleaned:
        return DEFAULT_INSTANCE_NAME
    if len(cleaned) <= MAX_INSTANCE_NAME_SIZE:
        return cleaned
    digest = hashlib.sha256((name or "").encode()).hexdigest()[:8]
    head = cleaned[: MAX_INSTANCE_NAME_SIZE - len(digest) - 1].strip("-")
    return f"{head}-{digest}" if head else digest


def _labels(labels: Optional[Dict[str, Any]]) -> Dict[str, str]:
    """Labels Fluence takes: at most 16, with its key and value alphabets.

    ``cluster_id`` and ``worker_id`` come first in ``construct_cloud_instance``,
    so they survive the cap.
    """
    result: Dict[str, str] = {}
    for key, value in (labels or {}).items():
        clean_key = re.sub(r"[^a-z0-9._-]+", "_", str(key).lower())[:LABEL_MAX_SIZE]
        clean_value = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value))[:LABEL_MAX_SIZE]
        if not clean_key or not clean_key[0].isalnum() or not clean_value:
            continue
        result[clean_key] = clean_value
        if len(result) == MAX_LABELS:
            break
    return result


def _raise_if_terminal(external_id: str, instance: Optional[CloudInstance]) -> None:
    """Give up on an instance that can no longer start, instead of polling it.

    Replaying the key of an instance that already ended hands back that same
    instance rather than creating one, so without this the wait spins to its
    timeout and the next reconcile starts the same wait over again.
    """
    if instance and instance.status in TERMINAL_STATES:
        raise InstanceProvisioningFailed(
            f"Fluence instance {external_id} is {instance.status.value} and will "
            "not start; recreate the worker to retry under a new idempotency key"
        )


def _ssh_endpoint(connection: Optional[Connection]) -> Optional[Tuple[str, int]]:
    """``(host, port)`` SSH answers on, port 22 included.

    The endpoint is what carries the SSH user into the worker's connection
    metadata, so a direct ``host:22`` connection reports one too.
    """
    if connection is None or not connection.host or not connection.port:
        return None
    return connection.host, connection.port


def _to_cloud_instance(instance: Instance) -> CloudInstance:
    connection = instance.connection
    return CloudInstance(
        external_id=instance.id,
        name=instance.name or "",
        image="",
        type="",
        region="",
        ssh_endpoint=_ssh_endpoint(connection),
        ssh_user=(connection.user if connection else None) or None,
        ssh_key_id=None,
        volume_ids=[],
        user_data=None,
        status=to_instance_state(instance.status, instance.is_terminal),
        ip_address=(connection.host if connection else None) or None,
    )

from decimal import Decimal, ROUND_DOWN
from datetime import datetime, timedelta, timezone
import ipaddress
import logging
import os
from pathlib import Path
import re
import ssl
from typing import Optional

import aiohttp
import yaml
from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from gpustack import envs
from gpustack.config.config import Config
from gpustack.utils.atomic_file import write_text_atomically

logger = logging.getLogger(__name__)

_TEMPO_DURATION_PART = re.compile(
    r"([0-9]+(?:\.[0-9]*)?|\.[0-9]+)(ns|us|µs|μs|ms|s|m|h)"
)
_TEMPO_DURATION_UNITS = {
    "ns": 1,
    "us": 1_000,
    "µs": 1_000,
    "μs": 1_000,
    "ms": 1_000_000,
    "s": 1_000_000_000,
    "m": 60_000_000_000,
    "h": 3_600_000_000_000,
}


def tempo_http_client(directory: Optional[str] = None) -> aiohttp.ClientSession:
    context: ssl.SSLContext | bool = True
    if directory:
        path = Path(directory)
        context = ssl.create_default_context(cafile=str(path / "ca.crt"))
        context.load_cert_chain(path / "client.crt", path / "client.key")
    return aiohttp.ClientSession(connector=aiohttp.TCPConnector(ssl=context))


def _valid_tempo_retention(retention: str) -> bool:
    # Go durations support compound units and truncate each part to nanoseconds.
    duration = retention.removeprefix("+")
    parts = list(_TEMPO_DURATION_PART.finditer(duration))
    if "".join(part[0] for part in parts) != duration:
        return False
    nanoseconds = sum(
        (Decimal(part[1]) * _TEMPO_DURATION_UNITS[part[2]]).to_integral_value(
            rounding=ROUND_DOWN
        )
        for part in parts
    )
    return 0 < nanoseconds < 2**63


def prepare_builtin_tempo(cfg: Config) -> bool:
    """Write the configuration consumed by the supervised Tempo service."""
    if not cfg.use_builtin_tempo():
        return False

    path = Path(os.getenv("GPUSTACK_RUN_DIR") or "/run/gpustack") / "tempo/config.yaml"
    data = Path(cfg.data_dir) / "tempo"
    retention_env = "GPUSTACK_BUILTIN_TEMPO_RETENTION"
    default_retention = envs.BUILTIN_TEMPO_RETENTION_DEFAULT
    retention = envs.BUILTIN_TEMPO_RETENTION
    if not _valid_tempo_retention(retention):
        retention = default_retention
        logger.warning(
            "Invalid %s. Using %s for embedded Tempo retention.",
            retention_env,
            retention,
        )
    loopback = "127.0.0.1"
    listen_address = cfg.builtin_tempo_otlp_listen_address
    otlp_host = f"[{listen_address}]" if ":" in listen_address else listen_address
    tls = Path(cfg.get_trace_tls_dir())
    prepare_tempo_credentials(tls, listen_address)
    receiver_tls = {
        "cert_file": str(tls / "server.crt"),
        "key_file": str(tls / "server.key"),
        "client_ca_file": str(tls / "ca.crt"),
    }
    server = {
        "http_listen_address": loopback,
        "http_listen_port": cfg.builtin_tempo_http_port,
        "http_tls_config": {
            **receiver_tls,
            "client_auth_type": "RequireAndVerifyClientCert",
        },
        "grpc_listen_address": loopback,
        "grpc_listen_port": cfg.builtin_tempo_grpc_port,
        "grpc_tls_config": {
            **receiver_tls,
            "client_auth_type": "RequireAndVerifyClientCert",
        },
    }
    internal_client = {
        "tls_enabled": True,
        "tls_cert_path": str(tls / "client.crt"),
        "tls_key_path": str(tls / "client.key"),
        "tls_ca_path": str(tls / "ca.crt"),
        "tls_server_name": "localhost",
    }
    config = {
        "target": "all",
        "server": server,
        "ingester_client": {"grpc_client_config": internal_client},
        "querier": {"frontend_worker": {"grpc_client_config": internal_client}},
        "distributor": {
            "receivers": {
                "otlp": {
                    "protocols": {
                        "grpc": {
                            "endpoint": f"{otlp_host}:{cfg.builtin_tempo_otlp_port}",
                            "tls": receiver_tls,
                        },
                        "http": {
                            "endpoint": f"{loopback}:{cfg.builtin_tempo_otlp_http_port}",
                            "tls": receiver_tls,
                        },
                    },
                },
            },
        },
        "ingester": {
            "lifecycler": {"address": loopback},
            "flush_all_on_shutdown": True,
        },
        "memberlist": {"bind_addr": [loopback], "bind_port": 0},
        "storage": {
            "trace": {
                "backend": "local",
                "blocklist_poll": "1m",
                "wal": {"path": str(data / "wal")},
                "local": {"path": str(data / "blocks")},
            },
        },
        "compactor": {
            "compaction": {
                "block_retention": retention,
            }
        },
        "usage_report": {"reporting_enabled": False},
    }
    write_text_atomically(path, yaml.safe_dump(config, sort_keys=False))
    return True


def prepare_tempo_credentials(directory: Path, listen_address: str) -> None:
    """Persist platform-only certificates across container restarts."""
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    directory.chmod(0o700)
    now = datetime.now(timezone.utc)
    if _tempo_credentials_reusable(directory, listen_address, now):
        return
    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "GPUStack Tempo")])
    builder = (
        x509.CertificateBuilder()
        .issuer_name(ca_name)
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=3650))
    )
    ca = (
        builder.subject_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .sign(ca_key, hashes.SHA256())
    )
    for role, usage in (
        ("server", ExtendedKeyUsageOID.SERVER_AUTH),
        ("client", ExtendedKeyUsageOID.CLIENT_AUTH),
    ):
        key = ec.generate_private_key(ec.SECP256R1())
        leaf = (
            builder.subject_name(
                x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, role)])
            )
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .add_extension(
                x509.BasicConstraints(ca=False, path_length=None), critical=True
            )
            .add_extension(x509.ExtendedKeyUsage([usage]), critical=False)
        )
        if role == "server":
            addresses = {
                ipaddress.ip_address(address)
                for address in ("127.0.0.1", "::1", listen_address)
            }
            leaf = leaf.add_extension(
                x509.SubjectAlternativeName(
                    [
                        x509.DNSName("localhost"),
                        *(
                            x509.IPAddress(address)
                            for address in sorted(addresses, key=str)
                        ),
                    ]
                ),
                critical=False,
            )
        cert = leaf.sign(ca_key, hashes.SHA256())
        write_text_atomically(
            directory / f"{role}.key",
            key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            ).decode(),
        )
        write_text_atomically(
            directory / f"{role}.crt",
            cert.public_bytes(serialization.Encoding.PEM).decode(),
        )
    write_text_atomically(
        directory / "ca.crt", ca.public_bytes(serialization.Encoding.PEM).decode()
    )


def _tempo_credentials_reusable(
    directory: Path, listen_address: str, now: datetime
) -> bool:
    names = ("ca.crt", "server.crt", "server.key", "client.crt", "client.key")
    if not all((directory / name).is_file() for name in names):
        return False
    try:
        ca = x509.load_pem_x509_certificate((directory / "ca.crt").read_bytes())
        if ca.not_valid_after_utc <= now + timedelta(days=30):
            return False
        for role in ("client", "server"):
            certificate = x509.load_pem_x509_certificate(
                (directory / f"{role}.crt").read_bytes()
            )
            certificate.verify_directly_issued_by(ca)
            key = serialization.load_pem_private_key(
                (directory / f"{role}.key").read_bytes(), password=None
            )
            encoding, format = (
                serialization.Encoding.DER,
                serialization.PublicFormat.SubjectPublicKeyInfo,
            )
            if key.public_key().public_bytes(
                encoding, format
            ) != certificate.public_key().public_bytes(encoding, format):
                return False
            if certificate.not_valid_after_utc <= now + timedelta(days=30):
                return False
        addresses = certificate.extensions.get_extension_for_class(
            x509.SubjectAlternativeName
        ).value
        return ipaddress.ip_address(listen_address) in addresses.get_values_for_type(
            x509.IPAddress
        )
    except (ValueError, TypeError, InvalidSignature, x509.ExtensionNotFound):
        logger.warning("Regenerating invalid built-in Tempo credentials")
        return False

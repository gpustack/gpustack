"""Schema serialization security invariants for Public and Response models."""

from collections.abc import Mapping, Sequence, Set as AbstractSet
import importlib
import inspect
import pkgutil
import re
import types
from typing import (
    Annotated,
    Any,
    Dict,
    FrozenSet,
    List,
    Optional,
    Tuple,
    Union,
    get_args,
    get_origin,
)

from pydantic import BaseModel, SecretStr
import pytest

import gpustack.schemas
from gpustack.schemas.model_provider import MaskedAPIToken


SECRET_FIELD_RE = re.compile(
    r"(secret|password|passwd|private_key|api_key|token|signature|credential|helm_values)",
    re.IGNORECASE,
)

# LLM token-count and latency metric fields are unrelated to authentication
# tokens and are excluded from credential-name matching.
LLM_TOKEN_METRIC_RE = re.compile(
    r"(^|_)(input_tokens|output_tokens|tokens_per_second|time_to_first_token|time_per_output_token|inter_token_latency)(_|$)",
    re.IGNORECASE,
)

# Auditable allowlist of Public/Response fields whose names match
# SECRET_FIELD_RE and are not typed directly with SecretStr or MaskedAPIToken.
# Adding a new secret-like field to a response schema requires either masking
# its type or explicitly auditing and documenting it here.
AUDITED_PUBLIC_SECRET_LIKE_FIELDS: FrozenSet[Tuple[str, str]] = frozenset(
    {
        # Foreign-key integer identifier referencing CloudCredential.
        ("gpustack.schemas.clusters.ClusterPublic", "credential_id"),
        # Dedicated one-time cluster registration token response.
        ("gpustack.schemas.clusters.ClusterRegistrationTokenPublic", "token"),
        # Container for ImageCredentialPublic (whose password field is SecretStr).
        ("gpustack.schemas.clusters.K8sOptionsPublic", "image_credentials"),
        # Helm values map on Cluster k8s_options (stripped for non-managers by cluster projection).
        ("gpustack.schemas.clusters.K8sOptionsPublic", "helm_values"),
        # S3 PV-type public model secret_key (redacted by route/model projection).
        (
            "gpustack.schemas.gpu_instance_persistent_volume_types."
            "GPUInstancePersistentVolumeS3Public",
            "secret_key",
        ),
        # Usage-details metadata summary list of API key IDs and names (no secrets).
        ("gpustack.schemas.usage_details.UsageDetailsMetaResponse", "api_keys"),
        # Settings exposes only the names of configured credential fields.
        ("gpustack.schemas.system_settings.SettingPublic", "secrets_set"),
        # Boolean flag indicating whether the user must rotate their password.
        ("gpustack.schemas.users.UserPublic", "require_password_change"),
        # Dedicated worker registration credential response.
        ("gpustack.schemas.workers.WorkerRegistrationPublic", "token"),
    }
)


def _uses_masked_secret_type(annotation: Any) -> bool:
    """Return True only when every possible value in annotation is masked."""
    if annotation in (SecretStr, MaskedAPIToken):
        return True
    origin = get_origin(annotation)
    if origin is None:
        return False
    args = get_args(annotation)
    if origin is Annotated:
        return bool(args) and _uses_masked_secret_type(args[0])
    if origin in (Union, types.UnionType):
        non_none = [arg for arg in args if arg is not type(None)]
        return bool(non_none) and all(_uses_masked_secret_type(arg) for arg in non_none)
    if isinstance(origin, type) and issubclass(origin, Mapping):
        return len(args) == 2 and _uses_masked_secret_type(args[1])
    if origin is tuple:
        if not args:
            return False
        if len(args) == 2 and args[1] is Ellipsis:
            return _uses_masked_secret_type(args[0])
        return all(_uses_masked_secret_type(arg) for arg in args)
    if isinstance(origin, type) and issubclass(
        origin, (list, set, frozenset, Sequence, AbstractSet)
    ):
        return len(args) == 1 and _uses_masked_secret_type(args[0])
    return False


@pytest.mark.parametrize(
    "annotation,expected",
    [
        (SecretStr, True),
        (MaskedAPIToken, True),
        (Optional[SecretStr], True),
        (SecretStr | None, True),
        (List[MaskedAPIToken], True),
        (Optional[List[SecretStr]], True),
        (Dict[str, SecretStr], True),
        (Tuple[SecretStr, ...], True),
        (Annotated[SecretStr, "meta"], True),
        (Union[SecretStr, str], False),
        (SecretStr | str, False),
        (Dict[SecretStr, str], False),
        (Tuple[SecretStr, str], False),
        (List[Union[SecretStr, str]], False),
        (str, False),
    ],
)
def test_uses_masked_secret_type(annotation, expected):
    assert _uses_masked_secret_type(annotation) is expected


def test_public_and_response_models_audit_secret_like_fields():
    unmasked_discovered = set()

    for modinfo in pkgutil.walk_packages(
        gpustack.schemas.__path__, gpustack.schemas.__name__ + "."
    ):
        mod = importlib.import_module(modinfo.name)
        for name, obj in inspect.getmembers(mod, inspect.isclass):
            if obj.__module__ != mod.__name__:
                continue
            if not (
                issubclass(obj, BaseModel)
                and (name.endswith("Public") or name.endswith("Response"))
            ):
                continue
            qualname = f"{obj.__module__}.{name}"
            for field_name, field_info in obj.model_fields.items():
                if not SECRET_FIELD_RE.search(field_name):
                    continue
                if LLM_TOKEN_METRIC_RE.search(field_name):
                    continue
                if _uses_masked_secret_type(field_info.annotation):
                    continue
                unmasked_discovered.add((qualname, field_name))

    unexpected = sorted(unmasked_discovered - AUDITED_PUBLIC_SECRET_LIKE_FIELDS)
    assert not unexpected, (
        "Public/Response schema(s) declare unmasked secret-like field(s): "
        f"{unexpected}. Mask with SecretStr/MaskedAPIToken, omit from the "
        "response model, or—if non-secret or explicitly redacted—audit and "
        "document it in AUDITED_PUBLIC_SECRET_LIKE_FIELDS."
    )

    stale = sorted(AUDITED_PUBLIC_SECRET_LIKE_FIELDS - unmasked_discovered)
    assert not stale, (
        "Remove stale entries from AUDITED_PUBLIC_SECRET_LIKE_FIELDS: " f"{stale}"
    )

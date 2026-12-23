import pytest

from gpustack.utils.redaction import mask_env_values

_MASK = "••••••"


@pytest.mark.parametrize(
    "key,value,expected",
    [
        ("VLLM_NIXL_SIDE_CHANNEL_HOST", "10.0.0.5", "10.0.0.5"),
        ("UCX_NET_DEVICES", "mlx5_0:1", "mlx5_0:1"),
        ("NVIDIA_DISABLE_REQUIRE", "1", "1"),
        # Credential-named variables, whatever the value looks like.
        ("LMCACHE_RESP_PASSWORD", "hunter2", _MASK),
        ("AWS_SECRET_ACCESS_KEY", "abc", _MASK),
        ("HF_TOKEN", "hf_x", _MASK),
        # Suffixes the export sanitizer already treats as credentials.
        ("REDIS_PASS", "opaque", _MASK),
        ("db_pass", "opaque", _MASK),
        ("SERVICE_KEY", "opaque", _MASK),
        # Neutral names known to carry the Worker's credentials.
        ("OTEL_EXPORTER_OTLP_HEADERS", "authorization=Bearer abc", _MASK),
        ("OTEL_EXPORTER_OTLP_TRACES_HEADERS", "x=y", _MASK),
        ("GPUSTACK_INTERNAL", "value", _MASK),
        # Credentials embedded in an otherwise visible value.
        (
            "LMCACHE_REMOTE_URL",
            "redis://user:pw@cache:6379",
            "[redacted]",
        ),
        ("UPSTREAM", "https://user:pw@host/path", "https://***@host/path"),
        # A bare `auth` or `key` field inside an otherwise neutral value.
        ("VLLM_EXTRA_CONFIG", '{"auth": "opaque-secret"}', _MASK),
        ("SERVICE_URL", "https://host/?key=opaque-secret", _MASK),
        # A word merely containing "key" is not a field.
        ("KV_CONNECTOR", "monkey-patch", "monkey-patch"),
    ],
)
def test_mask_env_values_keeps_names_and_hides_credentials(key, value, expected):
    assert mask_env_values({key: value}) == {key: expected}


def test_mask_env_values_is_idempotent():
    env = {"AWS_SECRET_ACCESS_KEY": "abc", "UCX_NET_DEVICES": "eth0"}
    assert mask_env_values(mask_env_values(env)) == mask_env_values(env)

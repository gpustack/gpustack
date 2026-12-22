"""Unit tests for deterministic AST security guardrails in hack/check_security.py."""

import pytest

from hack import check_security


@pytest.mark.parametrize(
    "rel_path,source,expected_rule",
    [
        (
            "gpustack/routes/auth.py",
            "import jwt\njwt.decode(tok, key, options={'verify_signature': False})\n",
            "SEC-001",
        ),
        (
            "gpustack/routes/auth.py",
            "import jwt\njwt.decode(tok, key, algorithms=['none'])\n",
            "SEC-001",
        ),
        (
            "gpustack/worker/runner.py",
            "import subprocess\nsubprocess.run('ls', shell=True)\n",
            "SEC-002",
        ),
        (
            "gpustack/worker/runner.py",
            "import asyncio\nasyncio.create_subprocess_shell('ls')\n",
            "SEC-002",
        ),
        (
            "gpustack/config/loader.py",
            "import yaml\nyaml.load(raw)\n",
            "SEC-002",
        ),
        (
            "gpustack/config/loader.py",
            "import yaml\nyaml.load_all(raw)\n",
            "SEC-002",
        ),
        (
            "gpustack/config/loader.py",
            "import yaml\nyaml.unsafe_load(raw)\n",
            "SEC-002",
        ),
        (
            "gpustack/config/loader.py",
            "import yaml\nyaml.unsafe_load_all(raw)\n",
            "SEC-002",
        ),
        (
            "gpustack/utils/hub.py",
            "AutoConfig.from_pretrained(repo, trust_remote_code=True)\n",
            "SEC-003",
        ),
        (
            "gpustack/routes/upload.py",
            "from fastapi import UploadFile\n"
            "async def upload(file: UploadFile):\n"
            "    return await file.read()\n",
            "SEC-004",
        ),
        (
            "gpustack/routes/upload.py",
            "from fastapi import UploadFile\n"
            "async def upload(file: UploadFile):\n"
            "    return await file.read(-1)\n",
            "SEC-004",
        ),
        (
            "gpustack/routes/upload.py",
            "from fastapi import UploadFile\n"
            "async def upload(file: UploadFile):\n"
            "    return await file.read(size=None)\n",
            "SEC-004",
        ),
        (
            "gpustack/routes/saml.py",
            "import zlib\nzlib.decompress(payload)\n",
            "SEC-005",
        ),
        (
            "gpustack/routes/saml.py",
            "from zlib import decompress as zdec\nzdec(payload)\n",
            "SEC-005",
        ),
    ],
)
def test_check_security_flags_prohibited_patterns(rel_path, source, expected_rule):
    errors = check_security.check_source(rel_path, source)
    assert any(expected_rule in err for err in errors), errors


def test_check_security_jwt_nosec_is_scoped_per_option_line():
    source = (
        "import jwt\n"
        "jwt.decode(  # nosec: broad comment on call line must not suppress options\n"
        "    tok,\n"
        "    key,\n"
        "    algorithms=['RS256'],\n"
        "    options={\n"
        "        'verify_iss': False,  # nosec: validated in _validate_issuer\n"
        "        'verify_signature': False,\n"
        "    },\n"
        ")\n"
    )
    errors = check_security.check_source("gpustack/routes/auth.py", source)
    assert len(errors) == 1
    assert "'verify_signature'" in errors[0]


def test_check_security_allows_safe_patterns_and_custom_safe_yaml_loaders():
    safe_sources = [
        (
            "gpustack/routes/auth.py",
            "import jwt\n"
            "jwt.decode(\n"
            "    tok,\n"
            "    key,\n"
            "    algorithms=['RS256'],\n"
            "    options={\n"
            "        'verify_iss': False,  # nosec: validated in _validate_issuer\n"
            "    },\n"
            ")\n",
        ),
        (
            "gpustack/config/loader.py",
            "import yaml\n"
            "class _UniqueLoader(yaml.SafeLoader):\n"
            "    pass\n"
            "_LOADER = getattr(yaml, 'CSafeLoader', yaml.SafeLoader)\n"
            "yaml.load(raw, Loader=_UniqueLoader)\n"
            "yaml.load(raw, Loader=_LOADER)\n",
        ),
        (
            "gpustack/routes/upload.py",
            "from fastapi import UploadFile\n"
            "async def upload(file: UploadFile):\n"
            "    def helper(file: bytes):\n"
            "        return file.read()\n"
            "    return await file.read(1024)\n",
        ),
        (
            "gpustack/routes/saml.py",
            "def decompress(x):\n    return x\ndecompress(b'ok')\n",
        ),
        (
            "gpustack/routes/saml.py",
            "from .gzip import decompress\ndecompress(b'ok')\n",
        ),
    ]
    for rel_path, source in safe_sources:
        assert check_security.check_source(rel_path, source) == []


def test_check_security_keyword_nosec_and_colon_in_path():
    multiline_shell = (
        "import subprocess\n"
        "subprocess.run(\n"
        "    'ls',\n"
        "    shell=True,  # nosec: intentional test exemption\n"
        ")\n"
    )
    assert (
        check_security.check_source("gpustack/worker/runner.py", multiline_shell) == []
    )

    multiline_trust = (
        "AutoConfig.from_pretrained(\n"
        "    repo,\n"
        "    trust_remote_code=True,  # nosec: intentional test exemption\n"
        ")\n"
    )
    assert check_security.check_source("gpustack/utils/hub.py", multiline_trust) == []

    # A path containing ':' (e.g. Windows drive letter) still honors # nosec.
    colon_path_src = "import zlib\nzlib.decompress(raw)  # nosec: bounded upstream\n"
    assert check_security.check_source("C:\\repo\\gpustack\\a.py", colon_path_src) == []

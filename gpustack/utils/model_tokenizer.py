"""The files a CPU Router needs to tokenize requests."""

import json
import os
from pathlib import Path
import stat
from typing import Dict, Optional

TOKENIZER_FILES = (
    'tokenizer.json',
    'tokenizer_config.json',
    'config.json',
    'special_tokens_map.json',
    'added_tokens.json',
    'vocab.json',
    'merges.txt',
    'chat_template.jinja',
)
REQUIRED_TOKENIZER_FILES = frozenset(('tokenizer.json', 'tokenizer_config.json'))
TOKENIZER_CACHE_SUBDIR = '_tokenizers'
MAX_TOKENIZER_BYTES = 64 << 20
TOKENIZER_TEMPLATE = '{{model_path}}/tokenizer.json'


class TokenizerAssetError(ValueError):
    """A tokenizer validation failure safe to report in deployment status."""


def _read_asset(
    directory_fd: int, name: str, remaining: int, router: str
) -> Optional[bytes]:
    try:
        fd = os.open(
            name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory_fd
        )
    except FileNotFoundError:
        return None
    except OSError:
        raise TokenizerAssetError(f'{router} could not open {name}') from None
    with os.fdopen(fd, 'rb') as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > remaining:
            raise TokenizerAssetError(
                f'{router} tokenizer assets exceed the supported file limits'
            )
        data = stream.read(remaining + 1)
        if len(data) > remaining:
            raise TokenizerAssetError(
                f'{router} tokenizer assets exceed the supported file limits'
            )
        return data


def read_tokenizer_files(
    directory: Path, *, router: str, follow_directory_link: bool = True
) -> Dict[str, bytes]:
    """Read bounded regular files and reject invalid JSON or custom tokenizer code."""
    missing = (
        f'{router} requires tokenizer.json and tokenizer_config.json in the '
        'Router Worker model directory'
    )
    try:
        flags = os.O_RDONLY | os.O_DIRECTORY
        if not follow_directory_link:
            flags |= os.O_NOFOLLOW
        directory_fd = os.open(directory, flags)
    except (FileNotFoundError, NotADirectoryError):
        raise TokenizerAssetError(missing) from None
    except OSError:
        raise TokenizerAssetError(
            f'{router} could not open the tokenizer directory'
        ) from None

    files = {}
    remaining = MAX_TOKENIZER_BYTES
    try:
        for name in TOKENIZER_FILES:
            data = _read_asset(directory_fd, name, remaining, router)
            if data is not None:
                files[name] = data
                remaining -= len(data)
    finally:
        os.close(directory_fd)
    if not REQUIRED_TOKENIZER_FILES <= files.keys():
        raise TokenizerAssetError(missing)
    for name in ('tokenizer.json', 'tokenizer_config.json', 'config.json'):
        if name not in files:
            continue
        try:
            configuration = json.loads(files[name])
            if not isinstance(configuration, dict):
                raise ValueError('expected a JSON object')
        except (ValueError, RecursionError):
            raise TokenizerAssetError(
                f'{router} requires valid tokenizer JSON in {name}'
            ) from None
        if name != 'tokenizer.json' and configuration.get('auto_map'):
            raise TokenizerAssetError(f'{router} does not allow custom tokenizer code')
    return files

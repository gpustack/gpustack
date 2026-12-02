"""Safe extraction of local tokenizer assets for isolated CPU routers."""

import json
import os
import stat
from pathlib import Path
from typing import Dict, Tuple

_TOKENIZER_FILES = (
    'tokenizer.json',
    'tokenizer_config.json',
    'config.json',
    'special_tokens_map.json',
    'added_tokens.json',
    'vocab.json',
    'merges.txt',
    'chat_template.jinja',
)
_MAX_TOKENIZER_BYTES = 64 << 20


def read_tokenizer_files(
    directory: Path, *, router: str, additional_files: Tuple[str, ...] = ()
) -> Dict[str, bytes]:
    """Read bounded regular files and reject tokenizer Python code references."""
    files = {}
    limit = _MAX_TOKENIZER_BYTES
    for name in (*_TOKENIZER_FILES, *additional_files):
        try:
            fd = os.open(directory / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            continue
        except OSError:
            raise ValueError(f'{router} could not open a tokenizer asset') from None
        with os.fdopen(fd, 'rb') as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
                raise ValueError(
                    f'{router} tokenizer assets exceed the supported file limits'
                )
            content = stream.read(limit + 1)
            if len(content) > limit:
                raise ValueError(
                    f'{router} tokenizer assets exceed the supported file limits'
                )
            files[name] = content
            limit -= len(content)
    if not {'tokenizer.json', 'tokenizer_config.json'} <= files.keys():
        raise ValueError(f'{router} requires tokenizer.json and tokenizer_config.json')
    for name in ('tokenizer_config.json', 'config.json'):
        try:
            config = json.loads(files.get(name, b'{}'))
        except ValueError:
            raise ValueError(
                f'{router} requires valid tokenizer configuration'
            ) from None
        if not isinstance(config, dict) or config.get('auto_map'):
            raise ValueError(f'{router} does not allow custom tokenizer code')
    return files

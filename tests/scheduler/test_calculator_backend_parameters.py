from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.scheduler import calculator
from gpustack.scheduler.calculator import (
    GGUFParserCommandMutableParameters,
    GPUOffloadEnum,
)
from gpustack.schemas.models import SourceEnum


def _parse(backend_parameters):
    params = GGUFParserCommandMutableParameters()
    params.from_args(backend_parameters)
    return params


@pytest.mark.parametrize(
    'backend_parameters,expected_ctx_size,expected_flash_attention,expected_parallel_size',
    [
        # The llama.cpp spelling: every parameter carries its value in the same
        # list entry.
        (['--flash-attn on', '--parallel 1', '-c 24576'], 24576, True, 1),
        (['--flash-attn off', '--parallel 1', '-c 24576'], 24576, False, 1),
        # The same parameters as separate list entries.
        (['--flash-attn', 'on', '--parallel', '1', '-c', '24576'], 24576, True, 1),
        # The value attached to the flag.
        (['--flash-attn=on', '--parallel=1', '--ctx-size=24576'], 24576, True, 1),
        # The long form of the context size.
        (['--ctx-size 24576'], 24576, None, 4),
        (['--ctx-size=24576'], 24576, None, 4),
        # The short form of the context size.
        (['-c 24576'], 24576, None, 4),
        (['-c', '24576'], 24576, None, 4),
        # The parameters that are absent keep their default.
        ([], 8192, None, 4),
        # The alternative spellings of the Flash Attention flag.
        (['--flash-attention on'], 8192, True, 4),
        (['--diffusion-fa on'], 8192, True, 4),
        (['-fa on'], 8192, True, 4),
        # The flag that turns Flash Attention off.
        (['--no-flash-attn'], 8192, False, 4),
        # "auto" leaves the decision to the backend, so the estimate takes the
        # state that uses more memory.
        (['--flash-attn auto', '-c 24576'], 24576, False, 4),
        # A value that is not one of the accepted words leaves the flag unset
        # and keeps the other parameters readable.
        (['--flash-attn maybe', '-c 24576'], 24576, None, 4),
    ],
)
def test_from_args_reads_the_backend_parameters(
    backend_parameters,
    expected_ctx_size,
    expected_flash_attention,
    expected_parallel_size,
):
    params = _parse(backend_parameters)
    assert params.ctx_size == expected_ctx_size
    assert params.flash_attention == expected_flash_attention
    assert params.parallel_size == expected_parallel_size


@pytest.mark.parametrize('flag', ['-cb', '-cram 64', '-cmoe', '-ctkd q4_0'])
def test_foreign_short_options_do_not_hide_gguf_settings(flag):
    params = _parse(['-c32768', flag, '-ctk=q8_0', '-ctv f16', '-b1024'])
    assert params.ctx_size == 32768
    assert params.batch_size == 1024
    assert params.cache_type_k == 'q8_0'
    assert params.cache_type_v == 'f16'


def test_gguf_long_options_normalize_only_the_name():
    args = ['--ctx_size 32768', '--cache_type_k=q8_0', '--flash_attn on']
    params = _parse(args)
    assert params.ctx_size == 32768
    assert params.cache_type_k == 'q8_0'
    assert params.flash_attention is True
    assert args == ['--ctx_size 32768', '--cache_type_k=q8_0', '--flash_attn on']


def test_from_args_keeps_the_other_parameters_readable():
    """A parameter that the parser does not know does not hide the known ones."""
    params = _parse(['--unknown-parameter 1', '-c 24576', '--parallel 1'])
    assert params.ctx_size == 24576
    assert params.parallel_size == 1


def test_from_args_does_not_mutate_the_backend_parameters():
    backend_parameters = ['--flash-attn on', '--parallel 1', '-c 24576']
    _parse(backend_parameters)
    assert backend_parameters == ['--flash-attn on', '--parallel 1', '-c 24576']


def test_from_args_survives_a_malformed_quotation():
    """A parameter that cannot be tokenized does not fail the whole parse."""
    params = _parse(["--header 'Bearer sk-xxx"])
    assert params.ctx_size == 8192


def test_extend_command_emits_the_parsed_parameters():
    params = _parse(['--flash-attn on', '--parallel 1', '-c 24576'])
    command = []
    params.extend_command(command)
    assert '--flash-attention=true' in command
    assert '--parallel-size=1' in command
    assert '--ctx-size=24576' in command


@pytest.mark.parametrize(
    'backend_parameters,expected',
    [
        ([], 4),
        (['--parallel', '-1'], 4),
        (['--parallel -1'], 4),
        (['--parallel=-1'], 4),
        (['-np', '-1'], 4),
        (['--parallel-size=-1'], 4),
        (['--parallel=2', '-np', '-1'], 4),
        (['-np -1', '--parallel=2'], 2),
        (['--parallel=1'], 1),
    ],
)
def test_gguf_parallel_size_uses_the_last_setting(backend_parameters, expected):
    params = _parse(backend_parameters)
    command = []
    params.extend_command(command)
    assert [arg for arg in command if arg.startswith('--parallel-size=')] == [
        f'--parallel-size={expected}'
    ]


def test_extend_command_keeps_flash_attention_off_for_auto():
    """The backend decides, so the estimate asks for the state that uses more memory."""
    params = _parse(['--flash-attn', 'auto'])
    command = []
    params.extend_command(command)
    assert '--flash-attention=false' in command
    assert '--flash-attention=true' not in command


@pytest.mark.parametrize(
    'backend_parameters,expected',
    [
        # gguf-parser rejects -1 (llama.cpp "auto"), so it is left out.
        (['-ngld -1'], None),
        (['--gpu-layers-draft=-1'], None),
        (['-ngld auto'], None),
        (['--gpu-layers-draft=all'], -2),
        (['--n-gpu-layers-draft', 'auto'], None),
        (['--spec-draft-ngl all'], -2),
        (['--spec-draft-ngl=0'], 0),
        (['-ngld 8 --spec-draft-ngl auto'], None),
        (['--spec-draft-ngl all -ngld 8'], 8),
        (['-ngld -2'], -2),
        (['--gpu-layers-draft=8'], 8),
    ],
)
def test_from_args_reads_the_draft_gpu_layers(backend_parameters, expected):
    params = _parse(['-c 16384', '-ctk q8_0', *backend_parameters])
    assert params.gpu_layers_draft == expected
    command = []
    params.extend_command(command)
    assert '--ctx-size=16384' in command
    assert '--cache-type-k=q8_0' in command
    layers = [arg for arg in command if arg.startswith('--gpu-layers-draft=')]
    assert layers == ([] if expected is None else [f'--gpu-layers-draft={expected}'])


@pytest.mark.parametrize(
    'backend_parameters,expected',
    [
        ([], 'false'),
        (['--no-kv-offload'], 'true'),
        (['--no-kv-offload --kv-offload'], 'false'),
        (['-nkvo', '-kvo'], 'false'),
        (['-kvo --no-kv-offload'], 'true'),
        (['--kv-offload', '-nkvo'], 'true'),
    ],
)
def test_last_kv_offload_switch_wins(backend_parameters, expected):
    command = []
    _parse(backend_parameters).extend_command(command)
    assert f'--no-kv-offload={expected}' in command


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'offload,expected',
    [
        (GPUOffloadEnum.Full, ['--gpu-layers', '-2']),
        (GPUOffloadEnum.Partial, ['--gpu-layers-step', '1']),
        (GPUOffloadEnum.Disable, ['--gpu-layers', '0']),
    ],
)
async def test_gguf_parser_command_offload_arguments(monkeypatch, offload, expected):
    monkeypatch.setattr(
        calculator.pkg_resources, 'files', lambda _: Path('/opt/gguf-parser')
    )
    monkeypatch.setattr(
        calculator,
        '_gguf_parser_command_args_from_source',
        AsyncMock(return_value=[]),
    )
    model = SimpleNamespace(backend_version=None, backend_parameters=[])
    command = await calculator._gguf_parser_command(model, offload)
    assert command[-2:] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'tensor_split,expected',
    [
        # llama.cpp split weights are relative proportions, so the parser
        # accepts them as given, fractions included.
        ([12.0, 11.0, 11.0, 10.0], ['--tensor-split', '12.0,11.0,11.0,10.0']),
        ([0.25, 0.25, 1.0, 1.0], ['--tensor-split', '0.25,0.25,1.0,1.0']),
        # System-computed VRAM splits arrive at a byte-sized magnitude and
        # are converted to MiB to prevent overflow; user weights arrive from
        # the selector scaled below that magnitude.
        (
            [51539607552.0, 47244640256.0, 47244640256.0, 42949672960.0],
            ['--tensor-split', '49152,45056,45056,40960'],
        ),
    ],
)
async def test_gguf_parser_command_tensor_split_arguments(
    monkeypatch, tensor_split, expected
):
    monkeypatch.setattr(
        calculator.pkg_resources, 'files', lambda _: Path('/opt/gguf-parser')
    )
    monkeypatch.setattr(
        calculator,
        '_gguf_parser_command_args_from_source',
        AsyncMock(return_value=[]),
    )
    model = SimpleNamespace(backend_version=None, backend_parameters=[])
    command = await calculator._gguf_parser_command(
        model, GPUOffloadEnum.Partial, tensor_split=tensor_split
    )
    assert command[-2:] == expected


@pytest.mark.parametrize(
    'backend_parameters,expected',
    [
        (['--ubatch-size=0'], 2048),
        (['-b 1024', '-ub 0'], 1024),
        (['-ub', '0', '-b 256', '--batch-size=1536'], 1536),
        (['-ub 0', '--ubatch-size 128'], 128),
        (['-b 1024'], None),
    ],
)
def test_zero_ubatch_follows_logical_batch(backend_parameters, expected):
    params = _parse(backend_parameters)
    assert params.ubatch_size == expected


@pytest.mark.parametrize(
    'backend_parameters,ctx_size,parallel_size',
    [
        (['--kv-unified-per-slot=4096'], 16384, 4),
        (['--kv-unified-per-slot 8192', '-np 2'], 16384, 2),
        (['--parallel -1', '--kv-unified-per-slot', '8192'], 32768, 4),
        (['--parallel -2', '--kv-unified-per-slot 2048'], 8192, 4),
        (['-c 0', '--kv-unified-per-slot 4096'], 0, 4),
        (['--kv-unified-per-slot 4096', '--ctx-size=2048'], 2048, 4),
        (['--kv-unified-per-slot 0'], 8192, 4),
    ],
)
def test_per_slot_context_estimate(backend_parameters, ctx_size, parallel_size):
    params = _parse(backend_parameters)
    command = []
    params.extend_command(command)
    assert f'--ctx-size={ctx_size}' in command
    assert f'--parallel-size={parallel_size}' in command
    assert not any(arg.startswith('--kv-unified-per-slot') for arg in command)


@pytest.mark.asyncio
async def test_gguf_parser_command_strips_remote_network_flags_for_local_path(
    monkeypatch,
):
    """LOCAL_PATH models omit remote HTTP/TLS/proxy flags when building gguf-parser args."""
    monkeypatch.setattr(
        calculator.pkg_resources, 'files', lambda _: Path('/opt/gguf-parser')
    )
    model = SimpleNamespace(
        source=SourceEnum.LOCAL_PATH,
        local_path='/models/example.gguf',
        backend_version=None,
        backend_parameters=[
            '--ctx-size=16384',
            '--header',
            'X-Test: secret',
            '--skip-tls-verify',
            '--skip-proxy',
            '--skip-dns-cache',
            '--skip-range-download-detect',
        ],
    )

    command = await calculator._gguf_parser_command(model, GPUOffloadEnum.Full)

    assert '--ctx-size=16384' in command
    assert command[-2:] == ['--path', '/models/example.gguf']
    for forbidden in (
        '--header',
        '--skip-tls-verify',
        '--skip-proxy',
        '--skip-dns-cache',
        '--skip-range-download-detect',
    ):
        assert not any(str(arg).startswith(forbidden) for arg in command)


@pytest.mark.asyncio
async def test_gguf_parser_command_retains_remote_network_flags_for_remote_source(
    monkeypatch,
):
    """Remote sources preserve explicit HTTP/TLS/proxy flags for gguf-parser."""
    monkeypatch.setattr(
        calculator.pkg_resources, 'files', lambda _: Path('/opt/gguf-parser')
    )
    monkeypatch.setattr(
        calculator,
        '_gguf_parser_command_args_from_source',
        AsyncMock(return_value=['--hf-repo', 'org/repo', '--hf-file', 'm.gguf']),
    )
    model = SimpleNamespace(
        source=SourceEnum.HUGGING_FACE,
        backend_version=None,
        backend_parameters=[
            '--header',
            'X-Custom: value',
            '--skip-tls-verify',
            '--skip-proxy',
            '--skip-dns-cache',
            '--skip-range-download-detect',
        ],
    )

    command = await calculator._gguf_parser_command(model, GPUOffloadEnum.Full)

    assert '--header=X-Custom: value' in command
    assert '--skip-tls-verify=true' in command
    assert '--skip-proxy=true' in command
    assert '--skip-dns-cache=true' in command
    assert '--skip-range-download-detect=true' in command

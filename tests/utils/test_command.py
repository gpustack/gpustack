import shutil
import subprocess
import pytest

from gpustack.utils.command import (
    REDACTED,
    _bool_flag_on,
    backend_version_in_range,
    build_pypi_packages_install_script,
    is_command_available,
    drop_empty_flag_values,
    extract_flag_arguments,
    find_parameter,
    find_int_parameter,
    find_bool_parameter,
    find_last_int_parameter,
    find_last_parameter,
    get_versioned_command,
    extend_args_no_exist,
    flatten_to_argv,
    format_backend_parameters,
    is_parameter_key,
    merge_flag_arguments,
    parse_bool_flag_value,
    resolve_executor_backend,
    rewrite_value_bool_flags,
    sglang_low_priority_values_first,
    safe_split,
    sanitize_args,
    run_command_trust_remote_code,
    trust_remote_code_enabled,
)


def test_is_command_available_true(monkeypatch):
    # Simulate that shutil.which finds the command
    monkeypatch.setattr(shutil, 'which', lambda name: f'/usr/bin/{name}')
    assert is_command_available('foo') is True


def test_is_command_available_false(monkeypatch):
    # Simulate that shutil.which does not find the command
    monkeypatch.setattr(shutil, 'which', lambda name: None)
    assert is_command_available('bar') is False


@pytest.mark.parametrize(
    'parameters,param_names,expected',
    [
        (None, ['foo'], None),
        ([], ['foo'], None),
        (['--foo=bar'], ['foo'], 'bar'),
        (['-f=baz'], ['f'], 'baz'),
        (['--foo=bar=baz'], ['foo'], 'bar=baz'),
        (['--foo', 'value'], ['foo'], 'value'),
        (['-f', 'val'], ['f'], 'val'),
        # multiple names: should match first key in parameters
        (['--x=5'], ['y', 'x'], '5'),
        # missing value after flag
        (['--foo'], ['foo'], None),
        # key not present
        (['--bar=1', '--baz', '2'], ['foo'], None),
        # Leading whitespace with = format (most common case)
        ([' --max-model-len=8192'], ['max-model-len'], '8192'),
        (['  --foo=bar'], ['foo'], 'bar'),
        (['  --foo bar'], ['foo'], 'bar'),
        # Note: cases with whitespace AROUND '=' (e.g. "--foo =bar",
        # "--foo  =  bar") were dropped — under shlex tokenization "=" becomes
        # its own token and the result is no longer a meaningful CLI form.
        (
            [
                '--hf-overrides \'{"rope_scaling": {"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768}}\''
            ],
            ['hf-overrides'],
            '{"rope_scaling": {"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768}}',
        ),
        (
            [
                '--hf-overrides={"rope_scaling": {"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768}}'
            ],
            ['hf-overrides'],
            '{"rope_scaling": {"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768}}',
        ),
    ],
)
def test_find_parameter(parameters, param_names, expected):
    assert find_parameter(parameters, param_names) == expected


@pytest.mark.parametrize(
    'reader,expected',
    [
        (find_parameter, '9000'),
        (find_last_parameter, '9001'),
        (find_int_parameter, 9000),
        (find_last_int_parameter, 9001),
    ],
)
def test_parameter_readers_match_a_string_name_exactly(reader, expected):
    assert reader(['--port=8000'], 'master-port') is None
    argv = [
        '--port=8000',
        '--master-port=9000',
        '--master-port',
        '9001',
        '--port=8001',
    ]
    assert reader(argv, 'master-port', tokenized=True) == expected


def test_bool_parameter_ignores_a_substring_of_a_string_name():
    assert not find_bool_parameter(['--cache'], 'enable-cache')


@pytest.mark.parametrize(
    'parameters,last_wins,expected',
    [
        (['--enable-cache'], False, True),
        (['--enable-cache', '--no-enable-cache'], True, False),
        (['--no-enable-cache', '--enable-cache'], True, True),
    ],
)
def test_bool_parameter_matches_string_names_exactly(parameters, last_wins, expected):
    enabled = find_bool_parameter(
        parameters,
        'enable-cache',
        negative_param_names='no-enable-cache',
        last_wins=last_wins,
    )
    assert enabled is expected


@pytest.mark.parametrize(
    'parameters,param_names,expected',
    [
        # Bare flag.
        (['--foo'], ['foo'], True),
        (['-f'], ['f'], True),
        (['--enable-feature'], ['enable-feature'], True),
        # Flag not present.
        (['--bar'], ['foo'], False),
        ([], ['foo'], False),
        # Whitespace around the token.
        ([' --foo'], ['foo'], True),
        (['  --enable-feature'], ['enable-feature'], True),
        (['--foo  '], ['foo'], True),
        (['  --foo  '], ['foo'], True),
        # Truthy values (space-separated).
        (['--foo', 'true'], ['foo'], True),
        (['--foo', '1'], ['foo'], True),
        (['--foo', 'yes'], ['foo'], True),
        (['--foo', 'on'], ['foo'], True),
        (['--foo', 'YES'], ['foo'], True),
        # Truthy values (= form).
        (['--foo=true'], ['foo'], True),
        (['--foo=1'], ['foo'], True),
        (['--foo=Yes'], ['foo'], True),
        # Falsy values (space-separated).
        (['--foo', 'false'], ['foo'], False),
        (['--foo', '0'], ['foo'], False),
        (['--foo', 'no'], ['foo'], False),
        (['--foo', 'off'], ['foo'], False),
        (['--foo', 'No'], ['foo'], False),
        # Falsy values (= form).
        (['--foo=false'], ['foo'], False),
        (['--foo=0'], ['foo'], False),
        (['--foo=NO'], ['foo'], False),
        # Unrecognized value -> optimistic True (user declared the key).
        (['--foo=bar'], ['foo'], True),
        (['--foo', 'always'], ['foo'], True),
        # First occurrence wins.
        (['--foo', 'false', '--foo'], ['foo'], False),
        (['--foo', '--foo=false'], ['foo'], True),
        # Followed by another key -> bare flag semantics.
        (['--foo', '--other'], ['foo'], True),
        # Multiple alias names.
        (['--bar=false'], ['foo', 'bar'], False),
        (['--foo', '--bar=true'], ['foo', 'bar'], True),
    ],
)
def test_find_bool_parameter(parameters, param_names, expected):
    assert find_bool_parameter(parameters, param_names) is expected


@pytest.mark.parametrize(
    'command_name,version,expected',
    [
        ('mycmd.exe', '1.0', 'mycmd_1.0.exe'),
        ('tool', '2.3.4', 'tool_2.3.4'),
        ('app.bin', 'v2', 'app.bin_v2'),
        ('', 'v', '_v'),
    ],
)
def test_get_versioned_command(command_name, version, expected):
    assert get_versioned_command(command_name, version) == expected


@pytest.mark.parametrize(
    'initial_args,new_args,expected',
    [
        # Branch 1: Add tuple (key, value) when key doesn't exist
        ([], [('--host', '127.0.0.1')], ['--host', '127.0.0.1']),
        # Branch 2: Skip tuple when key already exists (exact match)
        (['--host', '0.0.0.0'], [('--host', '127.0.0.1')], ['--host', '0.0.0.0']),
        # Branch 3: Skip tuple when key exists with = format
        (['--host=0.0.0.0'], [('--host', '127.0.0.1')], ['--host=0.0.0.0']),
        # Branch 4: Add single flag when it doesn't exist
        ([], ['--enable-metrics'], ['--enable-metrics']),
        # Branch 5: Skip single flag when it already exists
        (['--enable-metrics'], ['--enable-metrics'], ['--enable-metrics']),
        # Mixed: Add multiple arguments
        (
            ['--port', '8080'],
            [('--host', '127.0.0.1'), '--enable-metrics', ('--workers', '4')],
            [
                '--port',
                '8080',
                '--host',
                '127.0.0.1',
                '--enable-metrics',
                '--workers',
                '4',
            ],
        ),
        # Edge case: No new args to add
        (['--existing', 'value'], [], ['--existing', 'value']),
    ],
)
def test_extend_args_no_exist(initial_args, new_args, expected):
    extend_args_no_exist(initial_args, *new_args)
    assert initial_args == expected


@pytest.mark.parametrize(
    'parameters,expected',
    [
        (
            [
                '--max-model-len',
                '8192',
                '--disable-access-log-for-endpoints',
                '/metrics',
            ],
            ['--max-model-len=8192', '--disable-access-log-for-endpoints=/metrics'],
        ),
        (
            ['--enable-prefix-caching', '--max-seq-len=32768'],
            ['--enable-prefix-caching', '--max-seq-len=32768'],
        ),
        (
            ['--max-prefill-tokens', '-1', '--no-metrics'],
            ['--max-prefill-tokens=-1', '--no-metrics'],
        ),
        # Multi-value flag (argparse nargs='+'): vLLM --lora-modules with
        # multiple JSON adapter specs must keep flag + values as separate
        # space-separated tokens; collapsing to "--lora-modules=<json>"
        # would orphan every adapter past the first.
        (
            [
                '--lora-modules',
                '{"name":"a","path":"/a"}',
                '{"name":"b","path":"/b"}',
                '--port',
                '8080',
            ],
            [
                '--lora-modules',
                '{"name":"a","path":"/a"}',
                '{"name":"b","path":"/b"}',
                '--port=8080',
            ],
        ),
        # SGLang --lora-paths uses key=value syntax for each adapter; multiple
        # values must remain separate tokens after the flag.
        (
            ['--lora-paths', 'a=/a', 'b=/b', '--port', '8080'],
            ['--lora-paths', 'a=/a', 'b=/b', '--port=8080'],
        ),
        (None, []),
    ],
)
def test_format_backend_parameters(parameters, expected):
    assert format_backend_parameters(parameters) == expected


@pytest.mark.parametrize(
    'expr,split_expected,find_key,find_expected',
    [
        ('--tp 2 \\', ['--tp', '2'], 'tp', '2'),
        ('--tp 2 \\\n', ['--tp', '2'], 'tp', '2'),
        ('--tp 2 \\\r\n', ['--tp', '2'], 'tp', '2'),
        (
            '--model-path "C:\\Users\\foo"',
            ['--model-path', 'C:\\Users\\foo'],
            'model-path',
            'C:\\Users\\foo',
        ),
        ('--name foo\\\\', ['--name', 'foo\\'], 'name', 'foo\\'),
        (
            '--extra={"path":"a\\\\b"}',
            ['--extra={"path":"a\\\\b"}'],
            'extra',
            '{"path":"a\\\\b"}',
        ),
        ('\\', [], None, None),
    ],
)
def test_backslash_handling(expr, split_expected, find_key, find_expected):
    assert safe_split(expr) == split_expected
    if find_key is not None:
        assert find_parameter([expr], [find_key]) == find_expected


def test_safe_split_placeholder_collision():
    # A user-supplied literal that looks like the legacy JSON placeholder must
    # not be rewritten when a real JSON segment elsewhere triggers masking.
    tokens = safe_split('--foo=__JSON_0__ --config={"key":"value"}')
    assert tokens == ['--foo=__JSON_0__', '--config={"key":"value"}']


@pytest.mark.parametrize(
    'expr,expected',
    [
        (r'--c={\"a\":\"b\"}', ['--c={"a":"b"}']),
        (r'"--c={\"a\": \"b c\"}"', ['--c={"a": "b c"}']),
        (r'"--c=[\"x\", \"y z\"]"', ['--c=["x", "y z"]']),
        (r'"--c={\"a\": {\"b\": \"c\"}}"', ['--c={"a": {"b": "c"}}']),
        (r'"--c={\"a\": [1, 2]}"', ['--c={"a": [1, 2]}']),
        (r'--c={"a": "say \"hi\""}', [r'--c={"a": "say \"hi\""}']),
        (
            r'"--c={\"a\": \"b c\"}" --hf-overrides={"k": "v w"}',
            ['--c={"a": "b c"}', '--hf-overrides={"k": "v w"}'],
        ),
        (r"--c='{\"a\": \"b\"}'", [r'--c={\"a\": \"b\"}']),
    ],
)
def test_safe_split_preserves_shell_escaped_json(expr, expected):
    assert safe_split(expr) == expected


@pytest.mark.parametrize(
    'token,expected',
    [
        ('--foo', True),
        ('-f', True),
        ('--enable-expert-parallel', True),
        ('foo', False),
        ('', False),
        ('-', False),
        # POSIX end-of-options marker is not a key.
        ('--', False),
        # Negative numbers are values, not keys.
        ('-1', False),
        ('-0.5', False),
        ('-.5', False),
        ('-1e10', False),
    ],
)
def test_is_parameter_key(token, expected):
    assert is_parameter_key(token) is expected


@pytest.mark.parametrize(
    'parameters,expected',
    [
        # Empty / falsy inputs.
        (None, []),
        ([], []),
        ([''], []),
        (['   '], []),
        # Form A: one full --key value per element.
        (
            ['--max-model-len 8192', '--gpu-memory-utilization 0.9'],
            ['--max-model-len', '8192', '--gpu-memory-utilization', '0.9'],
        ),
        # Form B: --key=value per element.
        (['--max-model-len=8192'], ['--max-model-len=8192']),
        # Form C: flat argv, one token per element (identity).
        (
            ['--host', '0.0.0.0', '--port', '8080'],
            ['--host', '0.0.0.0', '--port', '8080'],
        ),
        # Form C with multi-value parameter (vLLM --lora-modules).
        (
            [
                '--lora-modules',
                '{"name": "x1", "path": "/p1"}',
                '{"name": "x2", "path": "/p2"}',
            ],
            [
                '--lora-modules',
                '{"name": "x1", "path": "/p1"}',
                '{"name": "x2", "path": "/p2"}',
            ],
        ),
        # Form D: a whole command line pasted into one element (issue #5200).
        (
            ['--a 1 --b=2 --flag'],
            ['--a', '1', '--b=2', '--flag'],
        ),
        # JSON in equal form (JSON-masking path).
        (
            ['--compilation-config={"cudagraph_mode": "FULL_DECODE_ONLY"}'],
            ['--compilation-config={"cudagraph_mode": "FULL_DECODE_ONLY"}'],
        ),
        # Quoted JSON in space form.
        (
            ['--speculative-config \'{"num_speculative_tokens": 2}\''],
            ['--speculative-config', '{"num_speculative_tokens": 2}'],
        ),
        # Negative numeric value is glued to its key (not mistaken for a flag).
        (
            ['--temperature -0.5'],
            ['--temperature', '-0.5'],
        ),
        # Shell line-continuation backslash inside one element.
        (
            ['--tp 2 \\\n--max-model-len 8192'],
            ['--tp', '2', '--max-model-len', '8192'],
        ),
        # Mixed shapes: A + B + D blended.
        (
            ['--tp 2', '--max-model-len=8192 --gpu-memory-utilization 0.9'],
            [
                '--tp',
                '2',
                '--max-model-len=8192',
                '--gpu-memory-utilization',
                '0.9',
            ],
        ),
    ],
)
def test_flatten_to_argv(parameters, expected):
    assert flatten_to_argv(parameters) == expected


def test_flatten_to_argv_issue_5200_full_paste():
    """Round-trip the long paste from the issue body."""
    pasted = (
        '--data-parallel-size 2 --data-parallel-size-local 1 '
        '--data-parallel-backend=ray --tensor-parallel-size 8 '
        '--enable-expert-parallel --tokenizer-mode deepseek_v32 '
        '--tool-call-parser deepseek_v32 --enable-auto-tool-choice '
        '--reasoning-parser deepseek_v3 --quantization ascend --seed 1024 '
        '--max-num-seqs 16 --max-model-len 65536 --max-num-batched-tokens 4096 '
        '--no-enable-prefix-caching --trust-remote-code '
        '--gpu-memory-utilization 0.92 '
        '--compilation-config={"cudagraph_mode": "FULL_DECODE_ONLY"} '
        '--speculative-config \'{"num_speculative_tokens": 2, "method": "deepseek_mtp"}\''
    )
    argv = flatten_to_argv([pasted])
    # 19 keys plus 17 values (2 flags have no value) → 36 tokens total.
    keys = [t for t in argv if is_parameter_key(t)]
    assert len(keys) == 19
    # JSON payloads should each be a single token.
    assert '{"cudagraph_mode": "FULL_DECODE_ONLY"}' in (
        ''.join(argv)
    )  # equal-form retained as one token
    assert '{"num_speculative_tokens": 2, "method": "deepseek_mtp"}' in argv


@pytest.mark.parametrize(
    'parameters,param_names,expected',
    [
        # Cross-element flat form (the case that previously bypassed validation).
        (['--gpu-memory-utilization', '0.8', '--port', '8080'], ['port'], '8080'),
        # Multi-key in one element (issue #5200).
        (['--gpu-memory-utilization 0.8 --port 8080'], ['port'], '8080'),
        (['--gpu-memory-utilization=0.8 --port=8080'], ['port'], '8080'),
        # Multi-value: find returns the first value.
        (
            ['--lora-modules', '{"name": "x1"}', '{"name": "x2"}'],
            ['lora-modules'],
            '{"name": "x1"}',
        ),
    ],
)
def test_find_parameter_argv_stream(parameters, param_names, expected):
    assert find_parameter(parameters, param_names) == expected


def test_find_bool_parameter_argv_stream():
    # Buried in a multi-param paste.
    assert find_bool_parameter(
        ['--tp 8 --enable-expert-parallel --max-model-len 1024'],
        ['enable-expert-parallel'],
    )
    # Cross-element flat form.
    assert find_bool_parameter(
        ['--tp', '8', '--enable-expert-parallel'],
        ['enable-expert-parallel'],
    )
    # Absent.
    assert not find_bool_parameter(
        ['--tp 8 --max-model-len 1024'],
        ['enable-expert-parallel'],
    )


@pytest.mark.parametrize(
    'reader, names, expected',
    [
        (find_parameter, ['tp'], '2'),
        (find_last_parameter, ['tp'], '4'),
        (find_int_parameter, ['tp'], 2),
        (find_last_int_parameter, ['tp'], 4),
        (find_bool_parameter, ['data-parallel-hybrid-lb'], False),
        (
            find_parameter,
            ['chat-template'],
            "You're helpful. --data-parallel-hybrid-lb --tp=8",
        ),
    ],
)
def test_parameter_readers_preserve_tokenized_argument_values(reader, names, expected):
    argv = [
        "--chat-template=You're helpful. --data-parallel-hybrid-lb --tp=8",
        '--tp=2',
        '--tp=4',
    ]
    assert reader(argv, names, tokenized=True) == expected


@pytest.mark.parametrize(
    "arguments, expected",
    [
        # Flag with empty value pair is dropped entirely.
        (["--chunk-size", "", "--port", "8080"], ["--port", "8080"]),
        # Inline empty value is dropped.
        (["--chunk-size=", "--port=8080"], ["--port=8080"]),
        # Standalone empty positional token is dropped.
        (["serve", "", "--port", "8080"], ["serve", "--port", "8080"]),
        # Bare flags followed by another flag or end of list are kept.
        (["--verbose", "--port", "8080"], ["--verbose", "--port", "8080"]),
        (["--port", "8080", "--verbose"], ["--port", "8080", "--verbose"]),
        # Non-empty values are untouched.
        (["--chunk-size", "256"], ["--chunk-size", "256"]),
        ([], []),
    ],
)
def test_drop_empty_flag_values(arguments, expected):
    assert drop_empty_flag_values(arguments) == expected


@pytest.mark.parametrize(
    "base, overrides, expected",
    [
        # Override replaces a "--key value" pair regardless of its own form.
        (
            ["server", "--ram", "8", "--port", "9000"],
            ["--ram=16"],
            ["server", "--port", "9000", "--ram=16"],
        ),
        # Override replaces a "--key=value" token.
        (
            ["server", "--ram=8"],
            ["--ram", "16"],
            ["server", "--ram", "16"],
        ),
        # Non-conflicting overrides are appended verbatim.
        (
            ["server", "--port", "9000"],
            ["--eviction-policy=LRU"],
            ["server", "--port", "9000", "--eviction-policy=LRU"],
        ),
        # Multi-value conflicting flag loses all of its value tokens.
        (
            ["server", "--modules", "a", "b", "--port", "9000"],
            ["--modules", "c"],
            ["server", "--port", "9000", "--modules", "c"],
        ),
        # Override value tokens are never mistaken for flag names.
        (
            ["server", "--offset", "1"],
            ["--offset", "-2"],
            ["server", "--offset", "-2"],
        ),
        ([], ["--flag"], ["--flag"]),
        (["server"], [], ["server"]),
    ],
)
def test_merge_flag_arguments(base, overrides, expected):
    assert merge_flag_arguments(base, overrides) == expected


@pytest.mark.parametrize(
    "args, flag, expected_remaining, expected_extracted",
    [
        # pair form, repeated occurrences, order preserved on both sides
        (
            ["serve", "--l2-adapter", "{json1}", "--x", "--l2-adapter", "{json2}"],
            "--l2-adapter",
            ["serve", "--x"],
            ["--l2-adapter", "{json1}", "--l2-adapter", "{json2}"],
        ),
        # equals form
        (
            ["--l2-adapter={json}", "--y=1"],
            "--l2-adapter",
            ["--y=1"],
            ["--l2-adapter={json}"],
        ),
        # absent flag leaves everything in place
        (["run", "--y", "2"], "--l2-adapter", ["run", "--y", "2"], []),
        # multi-value flags carry all their value tokens along
        (
            ["--l2-adapter", "a", "b", "--y"],
            "--l2-adapter",
            ["--y"],
            ["--l2-adapter", "a", "b"],
        ),
    ],
)
def test_extract_flag_arguments(args, flag, expected_remaining, expected_extracted):
    remaining, extracted = extract_flag_arguments(args, flag)
    assert remaining == expected_remaining
    assert extracted == expected_extracted


class TestSanitizeArgs:
    """Credential redaction for logged command lines.

    ``--progress-auth`` carries the worker token, so the container command line
    printed at workload creation would otherwise hand it to anyone who can read
    the worker log.
    """

    def test_the_value_after_the_flag_is_redacted(self):
        args = ['benchmark', 'run', '--progress-auth', 'sk-worker-token', '--rate', '4']
        assert sanitize_args(args) == [
            'benchmark',
            'run',
            '--progress-auth',
            REDACTED,
            '--rate',
            '4',
        ]

    def test_the_inline_form_is_redacted(self):
        assert sanitize_args(['--progress-auth=sk-worker-token']) == [
            f'--progress-auth={REDACTED}'
        ]

    def test_everything_else_is_left_alone(self):
        # Only GPUStack-injected credentials are redacted. A blanket match on
        # "token" would also swallow values an operator needs to read.
        args = ['--token-timeout', '60', '--max-tokens', '128', '--target', 'http://x']
        assert sanitize_args(args) == args

    def test_a_trailing_flag_without_a_value_does_not_crash(self):
        assert sanitize_args(['--rate', '4', '--progress-auth']) == [
            '--rate',
            '4',
            '--progress-auth',
        ]

    def test_non_string_elements_survive(self):
        # _build_command_args stringifies most values, but not all of them.
        assert sanitize_args(['--rate', 4]) == ['--rate', '4']


@pytest.mark.parametrize(
    "case_name, backend_parameters, backend_version, image_name, expected",
    [
        # A gpustack-runner image always bundles Ray, whichever vLLM it ships.
        ("runner image", None, None, None, "ray"),
        ("runner image, pinned version", None, "0.11.0", None, "ray"),
        # A '-custom' version names the engine version, so Ray is assumed
        # present below the release that dropped it and absent from there on.
        ("custom version below the cut", None, "0.17.0-custom", None, "ray"),
        ("custom version at the cut", None, "0.18.0-custom", None, "mp"),
        ("custom prerelease below the cut", None, "0.17.0rc1-custom", None, "ray"),
        ("custom prerelease at the cut", None, "0.18.0rc1-custom", None, "mp"),
        ("custom prerelease above the cut", None, "0.19.0rc1-custom", None, "mp"),
        # A pinned image may not bundle Ray, regardless of any version label.
        ("pinned image", None, None, "vllm/vllm-openai:nightly", "mp"),
        (
            "pinned image with an old version label",
            None,
            "0.17.0-custom",
            "vllm/vllm-openai:nightly",
            "mp",
        ),
        # An explicit choice outranks every default.
        (
            "pinned image, user asks for ray",
            ["--distributed-executor-backend=ray"],
            None,
            "vllm/vllm-openai:nightly",
            "ray",
        ),
        (
            "runner image, user asks for mp",
            ["--distributed-executor-backend=mp"],
            None,
            None,
            "mp",
        ),
        (
            "uppercase custom suffix at the cut",
            None,
            "0.18.0-CUSTOM",
            None,
            "mp",
        ),
        (
            "custom CUDA build tag below the cut",
            None,
            "0.17.0-cu128-custom",
            None,
            "ray",
        ),
        (
            "custom CUDA build tag at the cut",
            None,
            "0.18.0-cu128-custom",
            None,
            "mp",
        ),
        (
            "non-suffix custom substring on runner image",
            None,
            "0.18.0-custom-runner",
            None,
            "ray",
        ),
        (
            "runner image, underscore alias asks for mp",
            ["--distributed_executor_backend=mp"],
            "0.18.0",
            None,
            "mp",
        ),
        (
            "pinned image, underscore alias asks for ray",
            ["--distributed_executor_backend=ray"],
            None,
            "vllm/vllm-openai:nightly",
            "ray",
        ),
        (
            "last explicit executor wins when overriding ray with mp",
            [
                "--distributed-executor-backend=ray",
                "--distributed-executor-backend=mp",
            ],
            "0.18.0",
            None,
            "mp",
        ),
        (
            "last explicit executor wins when overriding mp with ray",
            [
                "--distributed-executor-backend=mp",
                "--distributed_executor_backend=ray",
            ],
            None,
            "vllm/vllm-openai:nightly",
            "ray",
        ),
    ],
)
def test_resolve_executor_backend(
    case_name, backend_parameters, backend_version, image_name, expected
):
    actual = resolve_executor_backend(backend_parameters, backend_version, image_name)
    assert actual == expected, f"case {case_name}: expected {expected}, got {actual}"


def test_resolve_executor_backend_tokenized_preserves_quoted_values():
    argv = [
        "--distributed_executor_backend=mp",
        "--served-model-name=demo --distributed_executor_backend=ray",
    ]
    assert resolve_executor_backend(argv, "0.18.0", None, tokenized=True) == "mp"


def test_find_last_parameter_reads_an_argv_the_way_argparse_does():
    """`find_parameter` answers with the first occurrence, which is the right
    answer for detecting that a key is present and the wrong one for reporting
    what the process will run: argparse keeps the last. The two only disagree
    when one argv names a key twice, and there the difference is the whole
    value."""
    parameters = ['--dtype', 'auto', '--dtype', 'float16']
    assert find_parameter(parameters, ['dtype']) == 'auto'
    assert find_last_parameter(parameters, ['dtype']) == 'float16'


def test_find_last_parameter_matches_find_parameter_on_a_single_occurrence():
    for parameters in (
        ['--dtype=float16'],
        ['--dtype float16'],
        ['--tp 8 --dtype bfloat16 --max-model-len 1024'],
    ):
        assert find_last_parameter(parameters, ['dtype']) == find_parameter(
            parameters, ['dtype']
        )


def test_find_last_parameter_is_none_for_an_absent_or_flag_only_key():
    assert find_last_parameter(['--dtype', 'auto'], ['block-size']) is None
    assert (
        find_last_parameter(['--enable-prefix-caching'], ['enable-prefix-caching'])
        is None
    )
    assert find_last_parameter(None, ['dtype']) is None


def test_find_last_int_parameter_takes_the_last_value_and_fails_quiet():
    assert find_last_int_parameter(['--tp', '8', '--tp', '4'], ['tp']) == 4
    # Aliases are one key: the last spelling still wins.
    assert (
        find_last_int_parameter(
            ['--tensor-parallel-size=8', '--tp-size=2'],
            ['tensor-parallel-size', 'tp-size'],
        )
        == 2
    )
    # A value the engine would reject is not a value to draw conclusions from.
    assert find_last_int_parameter(['--tp', 'eight'], ['tp']) is None


FLASH_FLAGS = {
    '--flash-attention': '--no-flash-attention',
    '--flash-attn': '--no-flash-attn',
    '--diffusion-fa': '--no-diffusion-fa',
    '-fa': '--no-flash-attn',
}


@pytest.mark.parametrize(
    'argv,expected,expected_unrecognized',
    [
        # A value in a separate token.
        (
            ['--flash-attn', 'on'],
            ['--flash-attn'],
            [],
        ),
        # A value attached to the flag.
        (
            ['--flash-attn=on'],
            ['--flash-attn'],
            [],
        ),
        # A value that turns the flag off.
        (
            ['--flash-attn', 'off'],
            ['--no-flash-attn'],
            [],
        ),
        (
            ['--flash-attn=off'],
            ['--no-flash-attn'],
            [],
        ),
        # "auto" leaves the decision to the backend, so the estimate assumes the
        # feature is off.
        (
            ['--flash-attn', 'auto'],
            ['--no-flash-attn'],
            [],
        ),
        # The values are matched case-insensitively.
        (
            ['--flash-attn', 'OFF'],
            ['--no-flash-attn'],
            [],
        ),
        # A bare flag carries no value.
        (
            ['--flash-attn'],
            ['--flash-attn'],
            [],
        ),
        # A flag that is not followed by a value keeps its own spelling.
        (
            ['--flash-attn', '--ctx-size', '24576'],
            ['--flash-attn', '--ctx-size', '24576'],
            [],
        ),
        # The other flags are left alone.
        (
            ['--ctx-size', '24576', '--parallel', '1'],
            ['--ctx-size', '24576', '--parallel', '1'],
            [],
        ),
        # An unrecognized value drops the flag and is reported.
        (
            ['--flash-attn', 'maybe', '--ctx-size', '24576'],
            ['--ctx-size', '24576'],
            ['maybe'],
        ),
        # An unrecognized value attached to the flag drops it as well.
        (
            ['--flash-attn=maybe'],
            [],
            ['maybe'],
        ),
        # "enable" and "disable" are not the words llama.cpp accepts.
        (
            ['--flash-attn', 'enable'],
            [],
            ['enable'],
        ),
        (
            ['--flash-attn=disable'],
            [],
            ['disable'],
        ),
    ],
)
def test_rewrite_value_bool_flags(argv, expected, expected_unrecognized):
    result, unrecognized = rewrite_value_bool_flags(argv, FLASH_FLAGS)
    assert result == expected
    assert unrecognized == expected_unrecognized


@pytest.mark.parametrize(
    'value,expected',
    [
        ('on', True),
        ('enabled', True),
        ('true', True),
        ('1', True),
        ('auto', False),
        ('-1', False),
        ('off', False),
        ('disabled', False),
        ('false', False),
        ('0', False),
        ('maybe', None),
        ('enable', None),
        ('disable', None),
        ('', None),
    ],
)
def test_parse_bool_flag_value(value, expected):
    assert parse_bool_flag_value(value) == expected


@pytest.mark.parametrize(
    'parameters,expected',
    [
        (None, False),
        ([], False),
        (['--foo=false', '--foo'], True),
        (['--foo', '--foo=false'], False),
        (['--foo=false --bar true'], True),
        (['--bar=true', '--foo', 'OFF'], False),
        (['--foo', '--bar=unknown'], True),
    ],
)
def test_find_bool_parameter_can_use_the_last_alias(parameters, expected):
    assert find_bool_parameter(parameters, ['foo', 'bar'], last_wins=True) == expected


@pytest.mark.parametrize('alias_type', [list, tuple])
@pytest.mark.parametrize('tokenized', [False, True])
@pytest.mark.parametrize(
    'parameters,expected',
    [
        (['--no-foo'], False),
        (['--foo', '--no-foo'], False),
        (['--no-foo', '--bar'], True),
        (['--bar', '--no-foo', '--foo'], True),
        (['--no-foo', '--bar=false'], False),
        (['--foo', '--unrelated'], True),
    ],
)
def test_find_bool_parameter_resolves_explicit_negative_aliases(
    parameters, expected, tokenized, alias_type
):
    assert (
        find_bool_parameter(
            parameters if tokenized else [' '.join(parameters)],
            alias_type(('foo', 'bar')),
            negative_param_names=alias_type(('no-foo',)),
            last_wins=True,
            tokenized=tokenized,
        )
        is expected
    )


@pytest.mark.parametrize(
    'version,expected',
    [
        ('0.18.0', True),
        ('0.18.0-CUSTOM', True),
        ('0.18.0+cu128-custom', True),
        ('0.18.0+vendor-cu128-custom', True),
        ('0.18.0rc1-custom', False),
        ('0.18.0-vendor-custom', False),
        ('nightly-custom', False),
        (None, False),
    ],
)
def test_backend_version_in_range_checks_suffix_normalized_engine_version(
    version, expected
):
    assert backend_version_in_range(version, '>=0.18.0') is expected


def test_independent_image_with_unknown_version_defaults_to_mp():
    version = "0.1-nightly-custom"
    image = "vendor/vllm:nightly"
    assert resolve_executor_backend(None, version, image) == "mp"
    assert (
        resolve_executor_backend(["--distributed-executor-backend=ray"], version, image)
        == "ray"
    )


@pytest.mark.parametrize("fail_fast", [False, True])
def test_build_pypi_packages_install_script(fail_fast):
    script = build_pypi_packages_install_script(fail_fast=fail_fast)
    assert 'if [ -n "${PYPI_PACKAGES_INSTALL:-}" ]; then' in script
    assert 'echo "Installing additional PyPI packages..."' in script
    assert (
        'echo "Installing additional PyPi packages: ${PYPI_PACKAGES_INSTALL}"'
        not in script
    )
    for line in script.splitlines():
        if line.strip().startswith("echo "):
            assert "${PYPI_PACKAGES_INSTALL}" not in line
    assert 'export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-500}"' in script
    assert 'export UV_NO_CACHE="${UV_NO_CACHE:-1}"' in script
    assert 'export PIP_TIMEOUT="${PIP_TIMEOUT:-500}"' in script
    assert 'export PIP_NO_CACHE_DIR="${PIP_NO_CACHE_DIR:-1}"' in script
    assert (
        "set -f\n        uv pip install --system ${PYPI_PACKAGES_INSTALL}\n        set +f"
        in script
    )
    assert "uv pip tree --system || true" in script
    assert (
        "set -f\n        pip install ${PYPI_PACKAGES_INSTALL}\n        set +f" in script
    )
    assert "pip freeze || true" in script
    assert (
        'echo "Warning: neither uv nor pip found; cannot install PYPI_PACKAGES_INSTALL" >&2'
        in script
    )
    if fail_fast:
        assert "        exit 1\n" in script
    else:
        assert "exit 1" not in script
    assert "unset PYPI_PACKAGES_INSTALL" in script
    assert script.endswith("fi\n")

    sh = shutil.which("sh")
    if sh:
        subprocess.run([sh, "-n"], input=script, text=True, check=True)


def test_build_pypi_packages_install_script_preserves_caller_overrides_and_disables_globbing(
    tmp_path,
):
    sh = shutil.which("sh")
    if not sh:
        pytest.skip("sh not available")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    # Files that would match `pkg[a]` or `*` if pathname expansion were enabled.
    (work_dir / "pkga").write_text("")
    (work_dir / "stray.txt").write_text("")

    record_file = tmp_path / "uv_record.txt"
    uv_stub = bin_dir / "uv"
    uv_stub.write_text(
        "#!/bin/sh\n"
        f'if [ "$1" = "pip" ] && [ "$2" = "install" ]; then\n'
        f'    printf "TIMEOUT=%s\\nNOCACHE=%s\\nARGS=%s\\n" '
        f'"$UV_HTTP_TIMEOUT" "$UV_NO_CACHE" "$*" > "{record_file}"\n'
        "fi\n"
    )
    uv_stub.chmod(0o755)

    script = "#!/bin/sh\nset -e\n" + build_pypi_packages_install_script(fail_fast=True)
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "PYPI_PACKAGES_INSTALL": "pkg[a] *",
        "UV_HTTP_TIMEOUT": "600",
        "UV_NO_CACHE": "0",
    }
    subprocess.run([sh, "-c", script], cwd=work_dir, env=env, check=True)

    recorded = record_file.read_text()
    assert "TIMEOUT=600\n" in recorded
    assert "NOCACHE=0\n" in recorded
    assert "ARGS=pip install --system pkg[a] *\n" in recorded


@pytest.mark.parametrize(
    'parameters,argv,expected',
    [
        (['--priority'], [], None),
        ([], ['--priority'], None),
        (['--priority=false'], ['--enable-priority-scheduling'], True),
        (
            ['--enable-priority-scheduling=false'],
            ['--enable-priority-scheduling'],
            False,
        ),
    ],
)
def test_priority_flag_matches_a_string_name_exactly(parameters, argv, expected):
    assert _bool_flag_on(parameters, argv, 'enable-priority-scheduling') is expected


# SGLang's two priority flags are read alike: from the deployment's own
# parameters, and from the command it seeds only where those do not name the
# flag, the last value within a source winning.
@pytest.mark.parametrize(
    "read, flag",
    [
        (sglang_low_priority_values_first, "schedule-low-priority-values-first"),
    ],
)
@pytest.mark.parametrize(
    "parameters, run_command, expected",
    [
        # Neither source names the flag.
        ([], None, False),
        (None, "engine --serve", False),
        # A bare flag, in either spelling, or one set to a true value.
        (["--flag"], None, True),
        (["--flag_underscores"], None, True),
        (["--flag=true"], None, True),
        # One set to a false value turns it off; the last value wins.
        (["--flag", "false"], None, False),
        (["--flag=0"], None, False),
        (["--flag=false", "--flag"], None, True),
        (["--flag", "--flag=false"], None, False),
        # Read from the seeded command only where the parameters do not name it.
        ([], "engine --flag", True),
        ([], "engine --flag=false", False),
        # The parameters are passed after that command, so theirs is the value.
        (["--flag", "false"], "engine --flag", False),
        (["--flag"], "engine --flag=false", True),
    ],
)
def test_an_sglang_priority_flag_is_read_from_the_parameters_then_the_command(
    read, flag, parameters, run_command, expected
):
    def spelled(value):
        if value is None:
            return None
        return value.replace("flag_underscores", flag.replace("-", "_")).replace(
            "flag", flag
        )

    run_command = spelled(run_command)
    argv = run_command.split() if run_command else None

    assert read([spelled(p) for p in parameters or []], argv) is expected


@pytest.mark.parametrize(
    "arguments,expected",
    [
        ("--trust-remote-code /weights/custom-model", True),
        ("--trust_remote_code './weights/custom model'", True),
        ("--trust-remote-code Qwen/Qwen3-8B", True),
        ("--trust-remote-code {{model_path}}", True),
        ("--trust-remote-code {{model_name}}", True),
        ("--trust-remote-code -- Qwen/Qwen3-8B", True),
        ("--trust-remote-code=/weights/custom-model", False),
        ("--trust-remote-code=Qwen/Qwen3-8B", False),
        ("--trust-remote-code false /weights/custom-model", False),
        ("--trust-remote-code /weights/model --no-trust-remote-code", False),
        ("--trust_remote_code Qwen/Qwen3-8B --no_trust_remote_code", False),
        ("--trust-remote-code ••••••", False),
        ("--trust-remote-code [redacted]", False),
        ("--trust-remote-code /weights/••••••", False),
        ("--trust-remote-code Qwen/••••••", False),
        ("--trust-remote-code {{opaque_setting}}", False),
        ("--trust-remote-code unknown", False),
    ],
)
def test_trust_switch_before_positional_model(arguments, expected):
    assert run_command_trust_remote_code(f"python serve.py {arguments}") is expected
    assert trust_remote_code_enabled([arguments]) is expected

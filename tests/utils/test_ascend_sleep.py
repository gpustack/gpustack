"""What a user set for an engine that is to sleep on Ascend, and what is made of it."""

import json

import pytest

from gpustack.utils.ascend_sleep import (
    ALLOCATOR_ENV,
    cannot_wake,
    wants_expandable_segments,
    with_plain_weights,
    without_expandable_segments,
)

PLAIN = {"weight_nz_mode": 0}


@pytest.mark.parametrize(
    "parameters, env, version, expected",
    [
        ([], None, "0.34.0", False),
        (['--additional-config={"enable_cpu_binding":true}'], None, "0.34.0", False),
        (['--additional-config={"weight_nz_mode":0}'], None, "0.34.0", False),
        (['--additional-config={"weight_nz_mode":1}'], None, "0.34.0", True),
        (["--additional_config", '{"weight_nz_mode":2}'], None, "0.34.0", True),
        (["--additional-config.weight_nz_mode", "1"], None, "0.34.0", True),
        (["--additional_config.weight_nz_mode=0"], None, "0.34.0", False),
        (['--additional-config {"weight_nz_mode":1}'], None, None, True),
        # That makes a list of it.
        (["--additional-config.weight_nz_mode+=0"], None, "0.34.0", True),
        (["--additional-config.weight_nz_mode+", "0"], None, "0.34.0", True),
        (['--additional-config={"weight_nz_mode":1}'], None, "0.20.0rc1", True),
        # Before 0.20.0 nothing reads it there.
        (['--additional-config={"weight_nz_mode":1}'], None, "0.18.0", False),
        # vLLM takes the last one, and single fields over any whole object.
        (
            [
                '--additional-config={"weight_nz_mode":1}',
                '--additional-config={"weight_nz_mode":0}',
            ],
            None,
            "0.34.0",
            False,
        ),
        (
            [
                '--additional-config={"weight_nz_mode":1}',
                "--additional-config.enable_cpu_binding=true",
            ],
            None,
            "0.34.0",
            False,
        ),
        # Nothing can be added to what is no object.
        (["--additional-config=nonsense"], None, "0.34.0", True),
        # The option would replace what the file has for it.
        (["--config=/etc/vllm.yaml"], None, "0.34.0", True),
        (["--config=/etc/vllm.yaml"], None, "0.18.0", False),
        (
            ["--config=/etc/vllm.yaml", "--additional-config={}"],
            None,
            "0.34.0",
            False,
        ),
        ([], {"VLLM_ASCEND_ENABLE_NZ": "1"}, "0.18.0", True),
        ([], {"VLLM_ASCEND_ENABLE_NZ": "2"}, "0.23.0", True),
        ([], {"VLLM_ASCEND_ENABLE_NZ": "0"}, "0.18.0", False),
        # These versions do not read it.
        ([], {"VLLM_ASCEND_ENABLE_NZ": "1"}, "0.10.2", False),
        ([], {"VLLM_ASCEND_ENABLE_NZ": "1"}, "0.34.0", False),
    ],
)
def test_an_engine_cannot_wake_with_the_other_weight_format(
    parameters, env, version, expected
):
    assert cannot_wake(parameters, env, version) is expected


@pytest.mark.parametrize(
    "given, expected",
    [
        ([], ["--additional-config", json.dumps(PLAIN)]),
        (
            ["--additional-config", '{"a":{"b":1}}', "--port=1"],
            ["--port=1", "--additional-config", '{"a": {"b": 1}, "weight_nz_mode": 0}'],
        ),
        (
            ['--additional_config={"a":1}'],
            ["--additional-config", '{"a": 1, "weight_nz_mode": 0}'],
        ),
        # Only the last one counts for vLLM.
        (
            ['--additional-config={"a":1}', '--additional-config={"b":2}'],
            ["--additional-config", '{"b": 2, "weight_nz_mode": 0}'],
        ),
        # It makes one object of these, and leaves out the others.
        (
            ["--additional-config.a", "1", "--additional_config.b.c=2"],
            [
                "--additional-config.a",
                "1",
                "--additional_config.b.c=2",
                "--additional-config.weight_nz_mode=0",
            ],
        ),
        (
            ['--additional-config={"a":1}', "--additional-config.b=2"],
            ["--additional-config.b=2", "--additional-config.weight_nz_mode=0"],
        ),
        (
            ["--additional-config.weight_nz_mode=0"],
            ["--additional-config.weight_nz_mode=0"],
        ),
        (
            [
                "--additional-config.weight_nz_mode+=1",
                "--additional-config.weight_nz_mode=0",
            ],
            [
                "--additional-config.weight_nz_mode+=1",
                "--additional-config.weight_nz_mode=0",
            ],
        ),
    ],
)
def test_the_plain_format_is_added_where_the_engine_looks(given, expected):
    assert with_plain_weights(["m", *given], "0.34.0") == ["m", *expected]


def test_a_version_without_the_option_does_not_get_it():
    arguments = ["m", '--additional-config={"a":1}']
    assert with_plain_weights(arguments, "0.18.0") is arguments


@pytest.mark.parametrize(
    "given, asked_for, expected",
    [
        ("Expandable_Segments:True", True, "expandable_segments:False"),
        (" expandable_segments : true ,a:1", True, "a:1,expandable_segments:False"),
        ("expandable_segments:False", False, "expandable_segments:False"),
        (
            "foo_expandable_segments:True",
            False,
            "foo_expandable_segments:True,expandable_segments:False",
        ),
    ],
)
def test_expandable_segments_are_known_by_their_name(given, asked_for, expected):
    assert wants_expandable_segments({ALLOCATOR_ENV: given}) is asked_for
    assert without_expandable_segments(given) == expected

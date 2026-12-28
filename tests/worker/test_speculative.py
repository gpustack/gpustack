import json
import logging

import pytest

from gpustack.worker.speculative import (
    compose_speculative_config,
    without_speculative_config,
)

DEPLOYMENT = {"method": "dflash", "num_speculative_tokens": 7, "model": "/m/draft"}


def config_of(arguments):
    (index,) = [i for i, a in enumerate(arguments) if a == "--speculative-config"]
    return index, json.loads(arguments[index + 1])


def test_the_users_options_join_the_deployments_config():
    arguments = compose_speculative_config(
        [
            "/m/model",
            "--speculative-config",
            json.dumps(DEPLOYMENT),
            "--max-num-seqs=64",
            "--speculative-config.draft_sample_method=probabilistic",
            "--speculative-config.enforce_eager",
            "true",
            "--speculative-config.rejection.method=block",
        ],
        DEPLOYMENT,
    )

    index, config = config_of(arguments)
    assert index == 1
    assert config == {
        **DEPLOYMENT,
        "draft_sample_method": "probabilistic",
        "enforce_eager": True,
        "rejection": {"method": "block"},
    }
    assert arguments[3:] == ["--max-num-seqs=64"]


def test_the_users_keys_win_over_the_deployments(caplog):
    with caplog.at_level(logging.WARNING, logger="gpustack.worker.speculative"):
        arguments = compose_speculative_config(
            [
                "--speculative-config",
                json.dumps(DEPLOYMENT),
                '--speculative-config={"method":"mtp","attention_backend":"FA"}',
            ],
            DEPLOYMENT,
        )

    _, config = config_of(arguments)
    assert config == {**DEPLOYMENT, "method": "mtp", "attention_backend": "FA"}
    assert "method" in caplog.text


def test_the_users_own_flags_reach_vllm_as_written():
    arguments = [
        '--speculative_config={"method":"mtp","num_speculative_tokens":1}',
        "--speculative-config.num_speculative_tokens=3",
    ]

    assert compose_speculative_config(arguments) is arguments


@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param(["--max-num-seqs=64"], id="none"),
        pytest.param(["--speculative-config", json.dumps(DEPLOYMENT)], id="one"),
        pytest.param(
            ["--speculative-config", json.dumps(DEPLOYMENT), "--speculative-config=x"],
            id="not-a-json-object",
        ),
    ],
)
def test_arguments_with_nothing_to_merge_are_left_as_they_are(arguments):
    assert compose_speculative_config(arguments, DEPLOYMENT) is arguments


def test_the_users_flags_are_told_apart_from_the_rest():
    assert without_speculative_config(
        [
            "--max-num-seqs=64",
            "--speculative-config.enforce_eager",
            "true",
            "--speculative-config={}",
            "--block-size=16",
        ]
    ) == ["--max-num-seqs=64", "--block-size=16"]


@pytest.mark.parametrize(
    "flags, expected",
    [
        pytest.param(["--speculative-config.max_model_len=64k"], 64000, id="decimal"),
        pytest.param(["--speculative-config.max_model_len=64K"], 65536, id="binary"),
        pytest.param(["--speculative-config.max_model_len=1.5k"], 1500, id="fraction"),
        pytest.param(["--speculative-config.max_model_len=1.5K"], "1.5K", id="no-1.5K"),
        pytest.param(
            [
                "--speculative-config.backends+=a,b",
                "--speculative-config.backends+",
                "c",
            ],
            ["a", "b", "c"],
            id="list",
        ),
    ],
)
def test_the_users_values_are_read_as_vllm_reads_them(flags, expected):
    arguments = compose_speculative_config(
        ["--speculative-config", json.dumps(DEPLOYMENT), *flags], DEPLOYMENT
    )

    _, config = config_of(arguments)
    (key,) = set(config) - set(DEPLOYMENT)
    assert config[key] == expected

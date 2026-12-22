"""The engine parameters the request priority switch starts an engine with.

With ``request_priority_mode`` on, GPUStack starts vLLM and SGLang on
priority scheduling itself; a policy the deployment set is what the engine
runs with, and is never replaced.
"""

from types import SimpleNamespace

import pytest

from gpustack.schemas.models import RequestPriorityModeEnum
from gpustack.utils.command import (
    engine_version_schedules_by_priority,
    extend_sglang_priority_scheduling_arguments,
    extend_vllm_priority_scheduling_arguments,
    request_priority_injection_enabled,
    sglang_priority_scheduling_state,
    vllm_priority_scheduling_state,
)


@pytest.mark.parametrize(
    "mode, expected",
    [
        (RequestPriorityModeEnum.OFF, False),
        (RequestPriorityModeEnum.AUTO, True),
        (RequestPriorityModeEnum.INCREASE, True),
        (RequestPriorityModeEnum.DECREASE, True),
        (None, False),
        ("OFF", False),
        ("AUTO", True),
    ],
)
def test_the_switch_is_everything_but_off(mode, expected):
    assert (
        request_priority_injection_enabled(SimpleNamespace(request_priority_mode=mode))
        is expected
    )
    assert request_priority_injection_enabled(SimpleNamespace()) is False


@pytest.mark.parametrize(
    "backend, extend, state, on, other",
    [
        (
            "vLLM",
            extend_vllm_priority_scheduling_arguments,
            vllm_priority_scheduling_state,
            ["--scheduling-policy", "priority"],
            ["--scheduling-policy", "fcfs"],
        ),
        (
            "SGLang",
            extend_sglang_priority_scheduling_arguments,
            sglang_priority_scheduling_state,
            ["--enable-priority-scheduling"],
            ["--enable-priority-scheduling", "false"],
        ),
    ],
)
def test_nothing_said_is_started_on(backend, extend, state, on, other):
    arguments = ["/model"]

    assert extend(arguments, []) is True
    assert arguments[-len(on) :] == on
    # Once is enough: a second pass adds nothing.
    assert extend(arguments, []) is False
    assert arguments.count(on[0]) == 1
    # And nothing said is read as on.
    assert state([], arguments) is True
    assert state([], None) is None


@pytest.mark.parametrize(
    "backend, extend, state, on, other",
    [
        (
            "vLLM",
            extend_vllm_priority_scheduling_arguments,
            vllm_priority_scheduling_state,
            ["--scheduling-policy", "priority"],
            ["--scheduling-policy", "fcfs"],
        ),
        (
            "SGLang",
            extend_sglang_priority_scheduling_arguments,
            sglang_priority_scheduling_state,
            ["--enable-priority-scheduling"],
            ["--enable-priority-scheduling", "false"],
        ),
    ],
)
def test_what_the_deployment_set_is_what_runs(backend, extend, state, on, other):
    arguments = ["/model"]

    # Turned on by the deployment: left as it is.
    assert extend(arguments, list(on)) is False
    assert on[0] not in arguments
    assert state(list(on), arguments) is True

    # Turned off by the deployment: not replaced, and read as off.
    assert extend(arguments, list(other)) is False
    assert on[0] not in arguments
    assert state(list(other), arguments) is False


@pytest.mark.parametrize(
    "extend, key, value",
    [
        (extend_vllm_priority_scheduling_arguments, "--scheduling-policy", "priority"),
        (
            extend_sglang_priority_scheduling_arguments,
            "--enable-priority-scheduling",
            None,
        ),
    ],
)
def test_a_command_already_seeded_is_left_to_it(extend, key, value):
    """A version's run command that sets the parameter is the engine's to
    run with; GPUStack adds nothing beside it."""
    arguments = ["/model", key] + ([value] if value else [])

    assert extend(arguments, []) is False
    assert arguments.count(key) == 1


@pytest.mark.parametrize(
    "family, version, takes",
    [
        # Known and from before the flag: starting it with the flag fails.
        ("vllm", "0.8.5", False),
        # A CUDA build tag names a release once read as the local segment it
        # is; left unread, an engine from before the flag would pass.
        ("vllm", "0.8.5-cu128-custom", False),
        ("sglang", "0.4.2-cu128", False),
        ("vllm", "0.9.2-cu128-custom", True),
        ("sglang", "0.5.2", False),
        # From the first version that has it, in the spellings a version wears.
        ("vllm", "0.9.2", True),
        ("vllm", "0.33.0", True),
        ("vllm", "0.33.0-cu128", True),
        ("sglang", "0.5.3", True),
        ("sglang", "0.5.8.post1", True),
        # Nothing to read a release from: the catalog's latest, or another
        # family's key, is taken to be current rather than refused.
        ("vllm", None, True),
        ("vllm", "auto", True),
        ("vllm", "vendor-1", True),
        ("mindie", "1.0.0", True),
    ],
)
def test_an_engine_version_before_the_flag_does_not_get_it(family, version, takes):
    assert engine_version_schedules_by_priority(family, version) is takes


@pytest.mark.parametrize(
    "parameters, expected",
    [
        # The last mention is the one the engine runs with, and it is not a
        # value yet: unknown, not the earlier flag's.
        (
            ["--enable-priority-scheduling", "--enable-priority-scheduling", "{{on}}"],
            None,
        ),
        (["--enable-priority-scheduling", "{{on}}"], None),
        # Written out, the last mention is read as written.
        (
            ["--enable-priority-scheduling", "{{on}}", "--enable-priority-scheduling"],
            True,
        ),
        (
            [
                "--enable-priority-scheduling",
                "{{on}}",
                "--enable-priority-scheduling",
                "false",
            ],
            False,
        ),
    ],
)
def test_a_placeholder_for_the_last_mention_leaves_the_state_unknown(
    parameters, expected
):
    assert sglang_priority_scheduling_state(parameters) is expected

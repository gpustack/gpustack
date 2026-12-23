import pytest

from gpustack.utils.envs import launch_added_env


@pytest.mark.parametrize(
    "env,configured,inherited,expected",
    [
        # Neither configured nor inherited: the launch set it.
        ({"UCX_NET_DEVICES": "eth0"}, {}, {}, {"UCX_NET_DEVICES": "eth0"}),
        # The user's value, as rendered, is the user's.
        ({"ADDR": "10.0.0.5"}, {"ADDR": "10.0.0.5"}, {}, {}),
        # A configured variable the launch overrode is reported with the
        # value the process actually starts with.
        (
            {"NPU_MEMORY_FRACTION": "0.9"},
            {"NPU_MEMORY_FRACTION": "0.8"},
            {},
            {"NPU_MEMORY_FRACTION": "0.9"},
        ),
        # Passed through from the host unchanged: the Worker's, not the launch's.
        ({"HTTP_PROXY": "http://proxy"}, {}, {"HTTP_PROXY": "http://proxy"}, {}),
        # A host variable the launch replaced is the launch's.
        (
            {"OMP_NUM_THREADS": "1"},
            {},
            {"OMP_NUM_THREADS": "8"},
            {"OMP_NUM_THREADS": "1"},
        ),
        # A configured variable the launch set back to the host's value was
        # still overridden: the user's value is not what the process got.
        (
            {"TASK_QUEUE_ENABLE": "0"},
            {"TASK_QUEUE_ENABLE": "1"},
            {"TASK_QUEUE_ENABLE": "0"},
            {"TASK_QUEUE_ENABLE": "0"},
        ),
        # A user value that replaced the host's is the user's.
        ({"TZ": "UTC"}, {"TZ": "UTC"}, {"TZ": "Asia/Shanghai"}, {}),
        ({}, {"TEST": "123"}, {"HOME_DIR": "/root"}, {}),
    ],
)
def test_launch_added_env_keeps_only_what_the_launch_set(
    env, configured, inherited, expected
):
    assert launch_added_env(env, configured, inherited) == expected

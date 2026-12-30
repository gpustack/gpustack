"""A version's container entrypoint renders its `{{name}}` tokens.

A custom version can declare parallelism in the entrypoint
(`sglang serve --tp={{gpu_count}}`) instead of the run command. Only the run
command and env values were rendered, so the entrypoint reached the engine
verbatim and the container died on the literal argument.
"""

from types import SimpleNamespace
from unittest.mock import Mock

from gpustack.worker.backends.vllm import VLLMServer


def _server(entrypoint):
    server = object.__new__(VLLMServer)
    server._model_spec = None
    server._model = SimpleNamespace(backend_version=None)
    server._model_instance = SimpleNamespace(
        role=None, port=8000, model_name="qwen", group_id=None
    )
    server._model_path = "/models/qwen"
    server._worker = SimpleNamespace(ip="10.0.0.5")
    server._get_selected_gpu_devices = Mock(
        return_value=[SimpleNamespace(index=0), SimpleNamespace(index=1)]
    )
    server.inference_backend = Mock()
    server.inference_backend.get_container_entrypoint.return_value = entrypoint
    return server


def test_entrypoint_placeholders_render_like_the_run_command():
    server = _server(
        ["sglang", "serve", "--tp={{gpu_count}}", "--model-path", "{{model_path}}"]
    )

    assert server._get_configured_entrypoint() == [
        "sglang",
        "serve",
        "--tp=2",
        "--model-path",
        "/models/qwen",
    ]


def test_entrypoint_without_placeholders_is_unchanged():
    server = _server(["vllm", "serve"])

    assert server._get_configured_entrypoint() == ["vllm", "serve"]


def test_a_placeholder_that_resolves_to_nothing_does_not_come_back_as_its_token():
    # render() answers "" for a value that is None, which means empty. Falling
    # back to the token on a falsy result would put `{{gpu_ids}}` back into the
    # command, which is the bug this change fixes.
    # The token is the whole element, so a value that resolves to nothing
    # leaves an empty argument rather than the token itself.
    server = _server(["sglang", "serve", "{{gpu_ids}}"])
    server._template_variables = Mock(return_value={"gpu_ids": None})

    assert server._get_configured_entrypoint() == ["sglang", "serve", ""]

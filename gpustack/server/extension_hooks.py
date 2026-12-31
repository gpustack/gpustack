"""What extension plugins set for the whole process while they are loaded.

A coordinator is not among it: the Server asks for one when it starts, and sets the
one of its own where no plugin has any.
"""

from gpustack.monitoring import gateway_load
from gpustack.server.replicas import cold_start, engine_sleep, scaling_intent


def reset_extension_hooks() -> None:
    """Have the process as if no plugin was ever loaded."""
    scaling_intent.set_autoscaling_provided(False)
    cold_start.install_gate(None)
    engine_sleep.install_keeper(None)
    gateway_load.forget_request_sources()

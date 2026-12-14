"""The LB route plugin defines no payload shapes of its own.

LB is a base capability: its route-level configuration lives in
``ModelRoute.meta["lb"]`` (validated through the ``plugins.lb``
section — health, reject, and the group definitions a target can join)
and its per-target knobs — ``max_running_requests`` and the group
membership ``groups`` — are first-class columns on
``model_route_targets``, edited like any other target field. The
separately shipped capability plugins (gpustack-lb-session-affinity,
gpustack-lb-least-load) are the real external-plugin pattern.
"""

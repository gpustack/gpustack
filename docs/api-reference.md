# API Reference

GPUStack provides a built-in Swagger UI. You can access it by navigating to `<gpustack-server-url>/docs` in your browser to view and interact with the APIs.

![Swagger UI](assets/swagger-ui.png)

## Deployment backends

**Breaking change for API clients.** `POST /v2/models` requires an explicit `backend`, such as `"backend": "vLLM"`. A missing field, `null`, an empty string, or whitespace alone returns HTTP 422. Model evaluation and catalog recommendations still accept requests without a backend.

For `PUT /v2/models/{id}`, omit `backend` to keep the current engine. Sending `null` or a blank name to clear a configured backend returns HTTP 400.

Existing deployments and older YAML imports with a missing, `null`, or empty backend use `Custom` for GGUF files and `vLLM` otherwise. Exports include the effective backend.

If a manual GPU pool still has a saved `gpu_selector.gpus_per_replica` that conflicts with the engine's parallelism, clear it to recalculate the width or set it explicitly. For example, with four selected GPUs and `--tensor-parallel-size=2` alone, set the width to `2`.

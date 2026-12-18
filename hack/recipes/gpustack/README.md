# GPUStack hardware profiles

Add a YAML list in `<publisher>/<checkpoint>.yaml` using the lowercased Hugging
Face repository ID. The exact checkpoint must exist in the packaged catalog
or the upstream snapshot. Different quantizations often have different IDs.
Use the catalog's ModelScope ID for the same checkpoint in
[`../modelscope.yaml`](../modelscope.yaml) if the two hubs use different names.

Each entry describes one worker. Use GPU IDs from [hardware.yaml](../hardware.yaml).
Combine cards only when they use the same launch. Set the backend version range,
card count, and parallelism flags together. Check that a packaged runner satisfies
the range for each vendor and accelerator variant. Use `--flag=value` for flags
with values. Leave host, port, model paths, hub selection and credentials to the
deployment. See [Qwen3-0.6B](qwen/qwen3-0.6b.yaml) for examples.

Run `make build-recipes` to rebuild from the packaged snapshot offline. Run
`make sync-recipes` to refresh upstream as well. Both replace the generated
profiles, so deleting a file withdraws its configurations. An upstream
configuration for the same checkpoint, backend and device takes precedence
regardless of card count. Remove redundant profiles when reviewing a refresh.

Run `uv run pytest tests/hack/test_maintained_recipes.py` and commit the YAML
sources with `gpustack/assets/model-recipes.yaml`. These checks cover rendering
and runner availability. The UI labels these configurations as provided by
GPUStack. Hardware validation requires deploying the model on the listed cards.

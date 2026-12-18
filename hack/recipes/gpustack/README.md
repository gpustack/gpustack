# GPUStack hardware profiles

Use one file per checkpoint in `<publisher>/<checkpoint>.yaml`, lowercasing
the repository ID in the path. Different quantizations can have different IDs.

## Existing checkpoint

Use a YAML list of profiles for an exact checkpoint already in the packaged
catalog or upstream snapshot. These profiles follow the existing card and its
hub mappings. Catalog-only profiles disappear when that catalog is absent.
See [Qwen3-0.6B](qwen/qwen3-0.6b.yaml) for an example.

## Standalone checkpoint

For a model without a catalog or upstream card, inspect the public repository
once and save a reviewed metadata snapshot alongside its profiles.

```bash
scratch=$(mktemp -d)
uv run python hack/import_recipes.py --inspect-model Qwen/Qwen3-4B \
  --icon-dir "$scratch/icons" > "$scratch/qwen3-4b.yaml"
```

Use `--model-source model_scope` for a native ModelScope repository. For a
Hugging Face checkpoint, optionally supply `--modelscope-id publisher/checkpoint`.
The inspector checks the public file listing for weights, reads the config
and compares the architecture fingerprint and quantization of a proposed
mirror. These checks cannot establish that two sets of weights are identical.
Confirm the repository, mirror, license and category before publishing.

Keep the generated `model` metadata and fill in the `profiles` list with at
least one launch. Store the result under the lowercased repository path.
Preserve `first_synced_at` when refreshing metadata. Builds use this snapshot
offline. If the catalog or upstream adds the same checkpoint, its metadata
takes precedence. Review hub conflicts and convert the file to a list when
the existing card can own the profiles.

### Review the catalog card

Edit the generated `model` fields before adding a standalone checkpoint. The
build uses the same card formatter as the upstream recipes.

- Set `title` if the checkpoint name needs a display label. Replace the
  generated architecture summary in `description` with a concise description
  of the model's purpose when a better one is available.
- `parameters` and `active_parameters` are **counts**. The inspector recognizes
  unambiguous names such as `30B-A3B` and falls back to hub tensor counts.
  Confirm the published values, especially for quantized and MoE checkpoints.
- `context_length` is the model's context in tokens. The inspector checks the
  text configuration and supported RoPE scaling. Review this against the
  published limit. A launch may choose a smaller window. The build generates
  the context tag. Use `capabilities` for labels such as `vision`, `tools`
  and `reasoning`. Check vision hints and add other supported labels explicitly.
- `icon` points under `/static/catalog_icons/`. Inspection reuses packaged
  logos. With `--icon-dir`, missing Hugging Face provider icons are staged
  under `providers/` there. Check the image and its usage terms, then copy
  approved files to `static/catalog_icons/providers/` and commit them with
  the profile. For a native ModelScope model, choose a local logo explicitly
  if the catalog lacks one. Omit unknown fields instead of guessing.

## Launch and validation

Each entry describes one worker. Use GPU IDs from [hardware.yaml](../hardware.yaml).
Combine cards only when they use the same launch. Set the backend version range,
card count, and parallelism flags together. Recipe Builder derives the strategy
and parallel degrees from the launch flags. Do not supply a display name or infer
latency or throughput goals from card count. Check that a packaged runner satisfies
the range for each vendor and accelerator variant. Use `--flag=value` for flags
with values. Leave host, port, model paths, hub selection and credentials to the
deployment. Review any requirement to run remote model code separately.

For vLLM-Omni, use `backend: vLLM` and include `--omni`. Check that the
Runner for the target device ships the required `vllm-omni` dependency.
Use the pipeline's bundled default when it matches the requested deploy
config. For multi-stage models, check device assignments before adding
parallelism flags. Several stages can share a single device.

Run `make build-recipes` to rebuild from the packaged snapshot offline. Run
`make sync-recipes` to refresh upstream as well. Both replace the generated
profiles, so deleting a file withdraws its configurations. An upstream
configuration for the same checkpoint, backend and device takes precedence
regardless of card count. Remove redundant profiles when reviewing a refresh.

Run `uv run pytest tests/hack/test_maintained_recipes.py` and commit the YAML
sources with `gpustack/assets/model-recipes.yaml`. These checks cover rendering
and runner availability. The UI labels these configurations as provided by
GPUStack. Hardware validation requires deploying the model on the listed cards.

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
uv run python hack/import_recipes.py --inspect-model Qwen/Qwen3-4B > /tmp/qwen3-4b.yaml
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

## Launch and validation

Each entry describes one worker. Use GPU IDs from [hardware.yaml](../hardware.yaml).
Combine cards only when they use the same launch. Set the backend version range,
card count, and parallelism flags together. Check that a packaged runner satisfies
the range for each vendor and accelerator variant. Use `--flag=value` for flags
with values. Leave host, port, model paths, hub selection and credentials to the
deployment. Review any requirement to run remote model code separately.

Run `make build-recipes` to rebuild from the packaged snapshot offline. Run
`make sync-recipes` to refresh upstream as well. Both replace the generated
profiles, so deleting a file withdraws its configurations. An upstream
configuration for the same checkpoint, backend and device takes precedence
regardless of card count. Remove redundant profiles when reviewing a refresh.

Run `uv run pytest tests/hack/test_maintained_recipes.py` and commit the YAML
sources with `gpustack/assets/model-recipes.yaml`. These checks cover rendering
and runner availability. The UI labels these configurations as provided by
GPUStack. Hardware validation requires deploying the model on the listed cards.

# Contribute a deployment recipe

Use one file per weight repository under `recipes/<publisher>/<checkpoint>.yaml`.
Use lowercase for the path and preserve the repository ID's original spelling
in model metadata. Run the commands below from the GPUStack repository root
with [uv](https://docs.astral.sh/uv/) and Make installed.

## Contribute an exported recipe

1. In **Model Catalog → Recipes**, select the configurations you want to share
   and click **Export YAML**. **Contribute Recipe** opens a guide and a link to
   the [recipe issue form](https://github.com/gpustack/gpustack/issues/new?template=6_recipe.yml).
2. Review the entire export before posting. Remove credentials, internal
   addresses, local paths and private model names. Check environment variables,
   launch arguments, feature settings and any role-specific configuration.
   Use public model repositories. GitHub issues and attachments are public.
3. Paste the complete YAML into **Recipe YAML**, including `schema_version`
   and `recipes`. You can share several configurations in one issue.
   Hardware details, test results, screenshots and tuning notes are optional.
4. Choose whether GPUStack may display your GitHub username, confirm that the
   submission can be shared publicly and submit the issue. Declining credit
   hides the username and contribution link in GPUStack. The GitHub issue
   and its author remain public.

The template sets the **Enhancement** issue type and the `recipe` label.
The bot reads the original submission and ignores any appended automatic
translation. It checks consent and validates your export. For vLLM and SGLang it
checks explicit parallelism against the declared GPUs per worker times the
worker count. For P/D and E/P/D this applies to each engine replica. It then
compares each configuration with published recipes, open community drafts
that still have a staging file, and earlier configurations in the same issue.

- For exact matches, the bot links to the existing configuration. Remove
  duplicates from a mixed submission. New test
  results on an existing recipe are still useful to maintainers.
- For other submissions, an AI reviewer compares structured launch details
  such as hardware, topology and parallelism. New hardware or layout coverage
  can qualify for a draft without benchmarks. For tuning, explain the workload
  and include measurements to support performance claims. The reviewer compares
  explicit settings without assuming engine defaults. It receives changed
  setting names and up to 1,000 characters each from **Validation Results**
  and **Additional Notes**. The bot skips placeholders, fenced blocks and
  lines with recognizable credentials, addresses or local paths. Review the
  text yourself before posting. Include key numbers in plain text. The bot
  does not send attachments or exported environment values. Excerpts stay
  out of the staged file.
- The bot posts a short explanation on the issue. Reported results help
  maintainers assess a change and remain unverified until reproduced.
- The bot may open a draft PR, ask for more details or defer to a maintainer.
  Before a PR opens, edit the original issue to retry. The bot updates its
  comment in place. Once a PR exists, ask a maintainer to rerun the review.

Each issue gets at most one draft. Later edits do not overwrite the review
branch. If the draft is closed without merging, open a new recipe issue for
revisions and reference the original issue.

### Review a submission

If the bot needs help, check the linked configurations, hardware, workload
and evidence on the issue. A repository writer can apply the
`recipe-approved` label to open a draft after validation. This overrides
the duplicate and AI checks only for the issue body at the time of labeling.
Remove and reapply the label to approve a revision. Approval never skips
consent or export validation and does not merge the PR.

A manual publish run or an issue edit can replace a queued approval run.
If that happens, review the latest issue body, then remove and reapply
`recipe-approved` to approve it. Dry runs use a separate queue.

The workflow uses the same `CI_GPUSTACK_CODEREVIEW_LLM_URL` and
`CI_GPUSTACK_CODEREVIEW_LLM_MODEL` variables and
`CI_GPUSTACK_CODEREVIEW_LLM_AUTH_TOKEN` secret as code review. It also honors
`CI_GPUSTACK_CODEREVIEW_LLM_THINKING` and
`CI_GPUSTACK_CODEREVIEW_LLM_REASONING_EFFORT` when configured. If the service
is unavailable, its answer is invalid or the bot cannot list pending PRs,
the bot requests human review. If only the explanation format is invalid,
the bot keeps the decision and uses standard wording. An unreadable staging
file skips only that PR. Check the workflow warnings for any drafts that need
manual comparison.
The bot creates the `recipe-approved` label the first time it holds a submission.

### Rerun a review by issue number

In [Review a community recipe](https://github.com/gpustack/gpustack/actions/workflows/recipe-submission.yml),
choose **Run workflow**, select `main` and enter the issue number. Check
**Dry run** to preview the result in the run summary. From the CLI, replace
`1234` with the issue number and run

```sh
gh workflow run recipe-submission.yml -R gpustack/gpustack --ref main \
  -f issue_number=1234 -f dry_run=true
```

The reviewer reads the latest issue body, including the consent checkbox.
Put updates there instead of in comments. A manual run always checks for
duplicates and requests AI review when needed, even if the issue already
has the `recipe-approved` label.

- **Dry run** skips comments, label changes, branch pushes and PR creation.
  It still sends eligible submissions to the AI reviewer. To test without
  triggering automatic review, create a plain issue with the recipe form
  headings and consent text, leaving off the `recipe` label.
- **Publish** by adding `recipe` to the open issue, or run the workflow
  with Dry run unchecked on an already labeled open issue. A qualifying
  submission gets a draft only if the issue has never had a PR.
- **Existing PR** reviews exclude the issue's own draft from comparison.
  The bot updates the issue comment. A maintainer applies accepted changes
  to the open PR manually. Closed PRs stay closed. Merged PRs and closed
  issues can only be previewed.

### Prepare a draft for review

The draft stores the export under `document` in
`recipes/staging/issue-<number>.json`. Staged files do not enter the catalog.
Review the hardware, test results and additional notes on the issue. Confirm
the public checkpoint and check the launch settings for private or
environment-specific values. Convert each accepted configuration into a
maintained profile using the steps below. For [multi-worker and disaggregated
launches](#multi-worker-and-disaggregated-launches), map the exported hardware
to IDs in `hardware.yaml` and keep role settings under `disaggregation`.
Convert split flag and value pairs to `--flag=value`. Review each role's
arguments and environment before publishing.

Copy the staged issue number (e.g. `issue: 1234`) into each contributed
profile. Check the latest **Credit in GPUStack** answer on the issue before
publishing, since later edits do not update the draft automatically.

- **Yes** — copy the staged `contributor` (e.g. `contributor: octocat`).
  Verify the login against the issue author. The username links to the issue.
  A reviewed public HTTP(S) `contribution_url` can override that destination.
- **No** or missing — keep only `issue`. Do not add `contributor` or
  `contribution_url`. GPUStack displays **Community** without a name or link.

For direct PRs, include `contributor` only with permission. Without an issue
or a contribution URL, the username links to the GitHub profile. Omit all
three fields for GPUStack-maintained defaults.

Remove the staged file and rebuild the packaged recipes before marking the PR ready.
Accepted recipes ship with the next recipe update.

## Add hardware to an existing checkpoint

Find the exact weight repository in the Model Catalog or the
[packaged recipes](../gpustack/assets/model-recipes.yaml). Check the repository
ID, including any quantization suffix. A catalog card can offer several
quantizations of the same weights. Keep different releases, fine-tunes and
tasks separate even if their architectures match.

For a standalone quantization, set `model.base_repo_id` to the original weight
repository. For imported checkpoints with unusual names, maintainers can
record the same relationship in
[quantization-bases.yaml](../hack/recipes/quantization-bases.yaml).

If the file exists, append to its list or its `profiles` field. Otherwise
create a file containing a YAML list. GPUStack reuses the existing card and
hub mappings. A profile that depends solely on a catalog is available only
when that catalog is active.

Here is a complete example from
[Qwen3-Coder-Next](qwen/qwen3-coder-next.yaml). The first line enables
completion and validation in editors that support the YAML language server.

```yaml
# yaml-language-server: $schema=../schema.json
- backend: vLLM
  quantization: bf16
  hardware: [810e, m890]       # Both devices use the same launch settings.
  gpu_count: 4                # Cards on one worker.
  backend_parameters:
    - --tensor-parallel-size=4  # Split the model across all four cards.
    - --enforce-eager
```

Use [hardware.yaml](hardware.yaml) to look up device IDs. Add a separate
list entry when a different device needs different parameters. See
[Qwen3-8B](qwen/qwen3-8b.yaml) for a file with two backends.

For the same checkpoint, backend and hardware matcher, single-worker,
multi-worker, P/D and E/P/D launches can coexist. Each disaggregated mode
(e.g. `vllm-nixl` and `vllm-mooncake`) is distinct within its topology.
GPUStack accepts one maintained profile per combination. Changes to counts,
router settings or tuning flags alone do not create another entry.
If upstream covers the same combination, the build logs the overlap and
uses the upstream launch. Check the generated diff to confirm your
contribution takes effect.

## Multi-worker and disaggregated launches

These examples illustrate the file format. Validate the launch on the
target hardware before contributing it.

For an aggregated deployment, set `gpu_count` **per worker** and
`worker_count` for the whole launch (default `1`). The following example
uses eight GPUs across two workers.

```yaml
- backend: vLLM
  hardware: [h100]
  gpu_count: 4
  worker_count: 2
  backend_parameters: [--tensor-parallel-size=4, --pipeline-parallel-size=2]
```

For P/D, choose a managed mode from `GET /v2/pd-recipes` and supply
`prefill` and `decode`. For a model accepting images, E/P/D also requires
`topology: epd` and an `encoder`. Omit the top-level counts to derive them
from the roles. GPUStack supplies the default router when omitted.

```yaml
- backend: SGLang
  hardware: [h100]
  disaggregation:
    mode: sglang-mooncake
    roles:
      - name: prefill
        gpu_count: 4
        worker_count: 2
        backend_parameters: [--tp-size=8]
      - name: decode
        gpu_count: 4
        backend_parameters: [--tp-size=4]

- backend: vLLM
  hardware: [h100]
  disaggregation:
    mode: vllm-nixl
    topology: epd
    roles:
      - name: encoder
        replicas: 2
        backend_parameters: [--tensor-parallel-size=1]
      - name: prefill
        gpu_count: 4
        backend_parameters: [--tensor-parallel-size=4]
      - name: decode
        gpu_count: 4
        backend_parameters: [--tensor-parallel-size=4]
      - name: router
        backend: vLLM Router
        resources: {cpu: 2, memory: 2147483648}
```

- Role counts default to one. Each engine replica uses `gpu_count` cards
  on each of its `worker_count` workers. Its parallelism flags must use
  exactly that product. `replicas` multiplies the number of workers.
- The P/D example uses three workers. The E/P/D example uses four, two
  with one card each and two with four each. The hardware summary uses
  the largest per-worker count. Router and KV Conductor use no GPUs.
- To describe all engine replicas on one worker, set top-level
  `worker_count: 1`. Each role must fit on one worker. The group uses the
  sum of the cards for all engine replicas. Explicit counts must agree
  with the layout. These counts describe hardware fit. The scheduler chooses
  placement during deployment.
- Shared arguments and environment apply to engines. Put role-specific
  settings on each role. Use the [deployment recipe fields](../docs/user-guide/model-catalog.md)
  for supported routing features, readiness and local cache settings.
  Leave host addresses, device bindings, transfer connectors and shared
  cache service IDs to the target cluster.
- A role's `backend_version` pins an exact release. The build checks engine
  pins against the packaged Runner. Deployment preview resolves effective
  versions, router images and placement for the target cluster.

## Add a new checkpoint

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

Omit top-level `backend_version` when the latest
packaged Runner for each target device meets the launch requirements.
Use a PEP 440 constraint only when the launch needs a different version.
The build checks that a packaged Runner is available on each target device.
GPUStack selects the highest available version that satisfies the constraint.

Match the card count to the parallelism flags. Recipe Builder derives the strategy
and parallel degrees from the launch flags. Do not supply a display name or infer
latency or throughput goals from card count. Use `--flag=value` for flags
with values. Leave host, port, model paths, hub selection and credentials to the
deployment. Review any requirement to run remote model code separately.

For vLLM-Omni, use `backend: vLLM` and include `--omni`. Check that the
Runner for the target device ships the required `vllm-omni` dependency.
Use the pipeline's bundled default when it matches the requested deploy
config. For multi-stage models, check device assignments before adding
parallelism flags. Several stages can share a single device. If the stages
use different devices, name the bundled file with `--deploy-config` so the
build can check the card count against the scheduler's platform settings.
Bundled deploy configs use device indices local to one worker. Keep
`worker_count: 1` for each such launch and set `gpu_count` to the number
of cards its stages use on that worker.

PPU Omni launches require the HGGC 13.0 vLLM 0.33.0 image with the Omni
package. Pull the refreshed image on workers that cached the same tag
without Omni.

## Check and submit

```bash
make build-recipes
uv run pytest tests/hack/test_maintained_recipes.py
git diff -- gpustack/assets/model-recipes.yaml recipes/schema.json
```

The offline build uses the checked-in upstream snapshot. Both
`make build-recipes` and `make sync-recipes` generate [schema.json](schema.json)
from the profile types and hardware IDs when writing the packaged document.
Deleting a source file withdraws its profiles on the next build.
Leave upstream refreshes to a separate change.

Commit the source YAML and the rebuilt `gpustack/assets/model-recipes.yaml`.
Include `recipes/schema.json` if it changed. Open a pull request against
`gpustack/gpustack` on `main`. In the description, include:

- The exact weight repository and the hardware coverage this adds.
- The device model, card count, backend version and Runner image you tested.
- Whether the model started and served a sample request. If you only ran the
  offline checks, say which hardware still needs testing.
- Any required remote code, model access restrictions or known limitations.

CI checks the build, Runner compatibility and rendering for both catalogs.
The UI labels these configurations as provided by GPUStack. Real hardware
verification requires deploying on the listed devices.

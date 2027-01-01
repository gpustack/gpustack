# GPUStack

An open-source GPU cluster manager for running AI models. The Python package
is a single distribution that ships three runtimes — **server** (API + scheduler +
controllers), **worker** (runs inference backends on a node), and **CLI** — selected by
`gpustack <subcommand>`.

## Project

Stack: Python, FastAPI, SQLModel over SQLAlchemy (asyncio), Alembic, `uv` for dependency
management. Higress fronts inference traffic as the AI gateway. The shipped artifact is
a container image; the wheel is a build step inside it. Supported datastores are
PostgreSQL, openGauss, MySQL and OceanBase.

Directories whose contents are not obvious from the name:

```
gpustack/
  api/            auth, multi-tenancy (TenantContext), HTTP exceptions, middlewares
  client/         API clients; generated_*.py come from codegen/, never hand-edit them
  codegen/        Jinja templates that emit gpustack/client/generated_*.py
  config/         Config settings model — user-facing CLI flags / env / config file
  envs/           GPUSTACK_* operational tuning knobs, one module
  gateway/        Higress AI gateway integration, ext_auth, wasm plugins
  gpu_instances/  GPU Service: cloud GPU instances, their CRDs and controllers
  mixins/         ActiveRecordMixin, timestamp mixin
  policies/       scheduler worker_filters / scorers / candidate_selectors
  routes/         FastAPI routers; routes.py wires every router and its auth tier
  schemas/        SQLModel tables + Pydantic request/response models
  validation/     deployment configuration rules; pd/ groups PD validation
  server/         server runtime: controllers, event bus, services, collectors
  worker/         worker runtime, inference backends, benchmark and cache managers
hack/             the scripts behind every make target
```

## Code style

Formatting and linting are enforced by pre-commit; run `make lint` before you finish
(or `make lint-changed` and `make guardrails` during iteration to check changed files,
migrations, codegen freshness, and AST security/performance rules). Guardrails and invariant tests
verify route wiring, handler `TenantContext` coverage, cross-tenant CRUD/watch isolation
across tenant-owned tables (`tests/routes/test_tenant_isolation_*.py`), schema exposure,
static migration rules, control-plane scaling invariants
(`tests/server/test_scale_perf_invariants.py`), and AST security/performance patterns; they do not substitute for
endpoint-specific cross-Org foreign-key tests or multi-dialect migration testing across
PostgreSQL, openGauss, MySQL, and OceanBase.

- **black**, line length 88, `skip-string-normalization = true`. Do not convert `'…'` to
  `"…"` (or back) as a side effect — leave existing quoting alone.
- **flake8** (`.flake8`): `select = C,E,F,W,B,B950`, `ignore = E203,E501,W503,E701,E704`
  and pre-commit runs it with `--max-complexity=15`; that is the gate you must pass. A
  genuinely irreducible function gets `# noqa: C901` with the reason clear from context.
- `gpustack/migrations/` is excluded from black and flake8; `*/generated*` is
  excluded from flake8. Black still formats generated files, so run lint after
  regenerating them. Match the surrounding file's style in excluded files.
- **shellcheck** runs over `hack/*.sh` with `-x`. New scripts start with
  `set -o errexit -o nounset -o pipefail` and source `hack/lib/init.sh`, like the
  existing ones.
- **Logging**: `logger = logging.getLogger(__name__)` at module top. There is a custom
  `TRACE` level (`gpustack/logging.py`) available as `logger.trace(...)` at runtime.
- Type hints on public functions, `Optional[X]` / `List[X]` from `typing`; docstrings in
  the Google-ish `Args:` / `Returns:` form seen throughout `gpustack/utils/`.
- **Comments explain what the code does and why — never the change history.**
  Never write comments like "previously X, now Y", "renamed from…", or references to a
  commit, PR, or past bug. The same applies to test comments: state the invariant being
  verified, not the bug that motivated it.

## Security-sensitive changes

A mistake in these leaks data rather than breaking a build, so review them deliberately
and say in the PR what you checked:

- **A new or changed route** — pick the tier deliberately in `gpustack/routes/routes.py`
  (any authenticated user / tenant-scoped / platform admin / worker system principal).
- **Any query a tenant can reach** — filter by `TenantContext`: `tenant_list_conditions`
  for lists, `assert_resource_visible` and friends for single rows. Unfiltered means
  other Orgs' rows come back. When in doubt, deny.
- **Auth, API keys, tokens, SAML, cloud credentials** — never log a secret, never echo
  one back in a response.
- **Outbound URLs and filesystem paths** — reuse `gpustack/utils/url_security.py`
  (`validate_http_url`, `make_ssrf_request_hook`) for URL/SSRF validation (including
  redirect hops and IPv6-embedded metadata addresses) and
  `gpustack/utils/path_security.py` (`resolve_safe_path`) for base-directory
  confinement instead of hand-rolling ad-hoc checks.
- **A migration touching an ownership or permission column** — it silently rewrites who
  can see what.

## Performance-sensitive changes

Large fleets (thousands of workers and tens of thousands of GPUs) amplify O(N) queries,
event-loop stalls, and connection-pool pressure that stay invisible in small test setups:

- **Avoid hydrating `Worker.status` on list/summary/control-plane paths** — `Worker.status`
  is a large JSON column. Use column projections, `defer(Worker.status)`, raw-SQL loaders,
  or `resolve_worker_statuses` instead of unbounded `Worker.all(session)`.
- **Centralize worker-derived caches in `gpustack/server/worker_derived_cache.py`** — use
  `WorkerDerivedCache` rather than ad-hoc module-level dicts or extra
  `register_post_commit_hook("worker", ...)` hooks so singleflight locking, version guards,
  HA invalidation, and tenant scoping stay consistent. Pass `allow_commit` explicitly:
  `allow_commit=False` when the caller holds an open multi-query snapshot transaction.
- **Never open a second DB session while holding one** — calling `async_session()` /
  `get_async_session()` inside a function that already owns an `AsyncSession` can deadlock
  the global connection pool under concurrency. Reuse the caller's session (or guard on
  `session is None` / `not session.in_transaction()`).
- **Keep the asyncio event loop non-blocking** — never call `time.sleep`, synchronous
  `requests` / `urllib.request`, or blocking `subprocess` functions inside `async def`
  control-plane handlers; offload large-fleet CPU loops via `asyncio.to_thread()`.
- **Keep cache keys free of volatile telemetry** — fields that change on every heartbeat
  (such as GPU `power_used`, `temperature`, utilization rates, or memory usage) must not
  enter evaluation or placement cache keys.
- **Avoid O(N) per-worker network probes before solving** — narrow candidates first and
  probe only selected workers (or bounded batches) with explicit concurrency limits.
- **Preserve gateway scaling defaults** — keep Higress upstream concurrency limits
  (`GATEWAY_UPSTREAM_CONCURRENCY_THRESHOLD` / `defaultUpstreamConcurrencyThreshold`) at
  `>= 100000` across embedded s6 scripts and the Helm chart, and keep `/v2` API routes
  isolated from inference Wasm filters.

## Database migrations

Migrations are Alembic revisions under `gpustack/migrations/versions/`.

Rules:

- **Released revisions are immutable.** Changing one breaks upgrades for anyone already
  on it.
- **Unreleased schema changes get folded into the current release's bundle revision**
  (e.g. `…_v2_3_0_database_changes.py`) rather than accumulating one file per PR. Add a
  standalone revision only when the change must be separately ordered; expect it to be
  folded in before the release.
- **Every migration must work on PostgreSQL, openGauss, MySQL and OceanBase.** openGauss
  connects as the `postgresql` dialect and OceanBase as `mysql`, so `dialect.name`
  reports only two values for the four databases. Detect the compatible ones explicitly,
  the way `is_opengauss` in `gpustack/migrations/utils.py` does. The differences are
  real: enum types are shared in PostgreSQL but inlined per column in MySQL (see
  `gpustack/utils/sql_enum.py`), and openGauss lacks `jsonb_agg` /
  `jsonb_array_elements`.
- Make migrations re-runnable: guard with `table_exists` / `column_exists` from
  `gpustack/migrations/utils.py` rather than assuming a clean starting state.
- Write a real `downgrade()`, or leave `pass` with a comment explaining why the change
  is not reversible.
- Auto-generated output is a draft. Read it — Alembic routinely emits spurious type
  changes and drops it cannot infer.

## Tests

- `make test` (i.e. `uv run pytest`), or `make test-changed` to run only tests mapped
  from changed files. `tests/` mirrors the `gpustack/` package layout; put a new test
  next to its module's mirror directory.
- Async tests use `@pytest.mark.asyncio` explicitly — there is no `asyncio_mode = auto`.
- Root `conftest.py` provides module-scoped `temp_dir` and `config` fixtures (the latter
  calls `set_global_config`); `tests/conftest.py` puts the repo root first on `sys.path`
  and registers the `TRACE` log level. Reuse them instead of re-rolling setup.
- **No network, no real database, no real GPU in tests.** Mock at the client boundary;
  static inputs go in `tests/fixtures/`.
- Test the behavior a user or caller depends on. Prefer `@pytest.mark.parametrize` over
  near-duplicate test bodies, as `tests/utils/test_search.py` does.
- Add or update tests for any behavior change. A bug fix without a regression test is
  incomplete.

## Documentation

- `docs/` is the English source of truth; translations use matching paths under
  `docs-i18n/<language>/`. Preserve technical literals and English heading IDs.
- Add published pages to `mkdocs.yml` navigation; translate labels in
  `docs-i18n/mkdocs/<language>.yml`.
- See [Updating Documentation](docs/contributing.md#updating-documentation) for
  translation status, multilingual builds, deployment and live preview.
- `README.md` is canonical; `README_CN.md` and `README_JP.md` are translations — if you
  change one meaningfully, note in the PR that the others need updating.

## Git and pull requests

- Commit messages follow **Conventional Commits** with a scope drawn from the area
  touched: `feat(gateway): authenticate API keys at the gateway`,
  `fix(scheduler): …`, `refactor(clusters): …`, `docs: …`, `chore(deps): …`.
  The subject is lowercase, imperative, and says what changed in the product — not what
  files moved.
- Focus commit messages on the problem, solution, and relevant context.
  Put validation details in the PR description or task summary. Avoid listing
  unaffected areas unless relevant to understanding the change.
- **Do not add `Co-Authored-By` or other agent-attribution trailers.**
- **Never use a GitHub closing keyword in front of an issue reference** — `close`,
  `closes`, `closed`, `fix`, `fixes`, `fixed`, `resolve`, `resolves`, `resolved` — in a
  commit message or PR description. Merging would auto-close the issue and skip QA
  verification; issues stay open until QA closes them. Reference the issue with `ref`
  instead:

  ```
  ✗ fixes #1234
  ✗ Resolves #1234
  ✓ ref #1234
  ```

  The Conventional Commits `fix(scope):` prefix is fine — the auto-close only triggers
  when the keyword directly precedes an issue reference.
- Open an issue first for a large feature or a complex bug fix; small fixes can go
  straight to a PR (`docs/contributing.md`).
- When creating an issue, set its type using GitHub's **Issue Type** field.
  Do not use labels such as `bug` or `enhancement` to indicate the issue type.
- Target `main`. Backports to `v*-dev` happen by labelling a merged PR
  `backport/<branch>`.
- PR description: what changed, why, how it was verified. Call out schema migrations,
  new dependencies, and breaking API changes when present. Mention unaffected areas
  only when relevant to understanding the change.

## Notes

If something here contradicts what the code actually does, the code wins — and fixing
this file is part of the change.

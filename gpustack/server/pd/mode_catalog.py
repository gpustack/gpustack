import logging
from collections import Counter
from importlib.resources import files
from typing import Any, Dict, List, Optional, Set, Tuple

import yaml

from gpustack.schemas.models import PDModeEnum
from gpustack.schemas.pd_mode_resolution import (
    PDRecipeList,
    PDRecipeListItem,
)
from gpustack.schemas.pd_modes import (
    PDComposedCache,
    PDKVLease,
    PDMode,
    PDModeCatalog,
    PDNetDevicePlaneEnum,
    PDPairingToggle,
    PDPeerStyleEnum,
    PDRecipe,
    PDTransferMetrics,
    PDRouterProtocolEnum,
    iter_placeholders,
)
from gpustack.server.pd.recipe_features import (
    PD_FEATURE_CAPABILITIES,
    apply_pd_recipe_features,
)
from gpustack.utils.version import version_in_range
from gpustack.utils.command import find_last_parameter

logger = logging.getLogger(__name__)

_ASSET_NAME = "pd-modes.yaml"

_catalog: Optional[PDModeCatalog] = None


class PDModeCatalogError(Exception):
    """A malformed or out-of-sync PD-mode catalog.

    Unlike the cache-provider catalog, a broken declaration here is not
    survivable by degrading to an empty catalog: a mode the user can select
    but the catalog cannot answer for is a silent table miss at deploy time
    — nothing injected, and a deployment that comes up looking healthy while
    serving aggregated. So this raises, and the start-up caller lets it fail
    the process.
    """


def load_pd_mode_catalog(reload: bool = False) -> PDModeCatalog:
    """
    Load and validate the declarative PD-mode catalog from the bundled
    asset. The catalog is read-only and cached for the process lifetime, so
    calling this on a request path costs a dict lookup after the first time.
    """
    global _catalog
    if _catalog is not None and not reload:
        return _catalog

    yaml_file = files("gpustack.assets").joinpath(_ASSET_NAME)
    if not yaml_file.is_file():
        raise PDModeCatalogError(f"{_ASSET_NAME} is missing from the installation")
    try:
        raw = yaml.safe_load(yaml_file.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise PDModeCatalogError(f"{_ASSET_NAME} is not valid YAML: {e}") from e

    catalog = parse_pd_mode_catalog(raw)
    _catalog = catalog
    logger.debug(f"Loaded {len(_catalog.modes)} PD modes from {_ASSET_NAME}")
    return _catalog


def parse_pd_mode_catalog(raw: Any) -> PDModeCatalog:
    """
    Parse a catalog document into typed models, resolving each mode's
    kv_lease reference into the connector's declaration, then run the
    cross-source assertions. Split out from the asset read so the contract
    tests can drive it with a document.
    """
    if not isinstance(raw, dict):
        raise PDModeCatalogError(
            f"{_ASSET_NAME} must be a mapping with 'kv_leases' and 'modes' keys"
        )

    leases = _parse_kv_leases(raw.get("kv_leases"))
    composed_cache = _parse_composed_cache(raw.get("composed_cache"))
    pairing_toggles = _parse_pairing_toggles(raw.get("pairing_toggles"))
    transfer_metrics = _parse_transfer_metrics(raw.get("kv_transfer_metrics"), leases)
    modes: List[PDMode] = []
    recipes: Dict[str, List[PDRecipe]] = {}
    for entry in raw.get("modes") or []:
        if not isinstance(entry, dict):
            raise PDModeCatalogError(f"mode entries must be mappings, got {entry!r}")
        entry = dict(entry)
        name = entry.get("name")
        recipe_data = entry.pop('recipes', [])
        reference = entry.get("kv_lease")
        if isinstance(reference, str):
            lease = leases.get(reference)
            if lease is None:
                raise PDModeCatalogError(
                    f"mode '{name}' references kv_lease '{reference}', which is "
                    f"not declared. Declared: {sorted(leases)}"
                )
            entry["kv_lease"] = lease
            # One reference, two resolutions: the connector id decides both
            # the lease window and which counters exist, so a mode never
            # names the transport twice and the two can never disagree.
            entry["transfer_metrics"] = transfer_metrics.get(reference)
        try:
            mode = PDMode(**entry)
            modes.append(mode)
            recipes[mode.name] = _parse_recipes(recipe_data, mode)
        except Exception as e:
            raise PDModeCatalogError(f"mode '{name}' is invalid: {e}") from e

    _assert_names_match_enum(modes)
    _assert_shared_routers_have_not_drifted(modes)
    _assert_expired_metric_agrees(modes)
    _assert_gpu_filters_declared(modes)
    _assert_router_invocation_is_classified(modes)
    _assert_net_device_plane_is_read_somewhere(modes)
    _assert_composed_cache_backends_are_declared(composed_cache, modes)
    _assert_pairing_toggle_backends_are_declared(pairing_toggles, modes)
    return PDModeCatalog(
        kv_leases=leases,
        composed_cache=composed_cache,
        pairing_toggles=pairing_toggles,
        kv_transfer_metrics=transfer_metrics,
        modes=modes,
        recipes=recipes,
    )


def _parse_recipes(raw: List[dict], mode: PDMode) -> List[PDRecipe]:
    recipes = []
    for entry in raw:
        if not isinstance(entry, dict):
            raise ValueError(f"recipe entries must be mappings, got {entry!r}")
        recipes.append(PDRecipe.model_validate(_parse_recipe_entry(mode, entry)))

    keys = {(recipe.topology, recipe.router) for recipe in recipes}
    defaults = [recipe.topology for recipe in recipes if recipe.default]
    if len(keys) != len(recipes) or len(defaults) != len(set(defaults)):
        raise ValueError('duplicate recipe identity or default Router')
    for recipe in recipes:
        _validate_recipe(recipe, mode)
    return recipes


def _parse_recipe_entry(mode: PDMode, entry: dict) -> dict:
    data = dict(entry)
    if 'revisions' in data:
        raise ValueError(
            'recipe revisions are no longer supported; declare flat recipes'
        )
    build = data.pop('build', None)
    router_override = data.pop('router_spec', None)
    if data.get('vllm_stock_kv_router_versions') is not None and (
        data.get('router') != 'vLLM Router'
        or mode.name not in ('vllm-nixl', 'vllm-ascend-mooncake')
    ):
        raise ValueError(
            'vLLM stock KV Router range requires a vLLM Router recipe on '
            'vllm-nixl or vllm-ascend-mooncake'
        )
    if build is not None and 'mode_spec' in data:
        raise ValueError('build and mode_spec are mutually exclusive')
    if 'mode_spec' in data:
        if router_override is not None:
            raise ValueError('router_spec cannot override an explicit mode_spec')
        return data

    build = build or 'base'
    if build == 'sglang_epd':
        spec = _sglang_epd_spec(mode, data)
        data['mode_spec'] = _sglang_router_spec(spec, data, router_override)
        return data
    if build == 'motor':
        from gpustack.server.pd.motor_config import motor_mode_spec

        if router_override is not None or data.get('router') != 'MindIE-Motor':
            raise ValueError('Motor requires its own Router recipe')
        data['mode_spec'] = motor_mode_spec(mode)
        return data
    if build == 'base':
        data['mode_spec'] = _sglang_router_spec(mode, data, router_override)
        return data
    raise ValueError(f'unknown recipe build {build!r}')


def _sglang_epd_spec(mode: PDMode, recipe: dict) -> PDMode:
    from gpustack.schemas.pd_modes import PDModeRole, PDPortSpec

    if (
        mode.name not in ('sglang-mooncake', 'sglang-nixl')
        or recipe.get('topology') != 'epd'
        or recipe.get('router') not in ('SGLang Model Gateway', 'sgl-router')
    ):
        raise ValueError('SGLang Encoder discovery requires an SGLang E/P/D recipe')
    spec = mode.model_copy(deep=True)
    transfer = ['--encoder-transfer-backend', 'zmq_to_scheduler']
    spec.roles['encoder'] = PDModeRole(args=['--encoder-only', *transfer])
    prefill = spec.roles['prefill']
    prefill.ports.append(
        PDPortSpec(name='encoder_bootstrap', count=1, inject_to='args')
    )
    prefill.args.extend(
        [
            '--language-only',
            '--encoder-bootstrap-port',
            '{{ports.encoder_bootstrap}}',
            *transfer,
        ]
    )
    return PDMode.model_validate(spec.model_dump())


def _sglang_router_spec(mode: PDMode, recipe: dict, router: Optional[dict]) -> PDMode:
    peer_styles = {
        'SGLang Model Gateway': PDPeerStyleEnum.REPEATED_FLAG,
        'sgl-router': PDPeerStyleEnum.SGLANG_WORKER_URLS,
    }
    router_name = recipe.get('router')
    if mode.name not in ('sglang-mooncake', 'sglang-nixl'):
        if router is not None:
            raise ValueError('router_spec only applies to an SGLang Router recipe')
        return mode
    if router is None:
        raise ValueError('SGLang recipe requires an explicit router_spec')
    spec = PDMode.model_validate(
        {**mode.model_dump(), 'router': router, 'router_variants': []}
    )
    if not spec.router.peers or spec.router.peers.style != peer_styles.get(router_name):
        raise ValueError('SGLang recipe requires a matching Router declaration')
    return spec


def _validate_version_requirements(
    requirements: Dict[str, str], roles: Set[str], context: str
) -> None:
    for role, version_range in requirements.items():
        if role not in roles:
            raise ValueError(f'{context} names unknown role {role!r}')
        if any(
            version_in_range('0', constraint) is None
            for constraint in version_range.split(',')
        ):
            raise ValueError(
                f'invalid version range {version_range!r} for role {role!r}'
            )


def _validate_recipe(recipe: PDRecipe, mode: PDMode) -> None:
    if recipe.router not in {
        'vLLM Router',
        'SGLang Model Gateway',
        'sgl-router',
        'MindIE-Motor',
        'Custom',
    }:
        raise ValueError(f'unknown Router {recipe.router!r}')
    if recipe.default and recipe.status != 'active':
        raise ValueError('default recipe must have active status')
    engines = {'prefill', 'decode'} | (
        {'encoder'} if recipe.topology == 'epd' else set()
    )
    roles = engines | {'router'}
    spec = recipe.mode_spec
    if spec.router_variants:
        raise ValueError('recipe must declare a single Router configuration')
    for field in ('name', 'backends', 'gpu_filters', 'transport'):
        if getattr(spec, field) != getattr(mode, field):
            raise ValueError(f'recipe cannot change mode {field}')
    if spec.router is None or (mode.backends and set(spec.roles) != engines):
        raise ValueError('recipe roles must match the topology')
    _validate_version_requirements(recipe.requires, roles, 'version requirement')
    _validate_recipe_features(recipe)


def _validate_recipe_features(recipe: PDRecipe) -> None:
    roles = set(recipe.mode_spec.roles) | {'router'}
    for name, feature in recipe.features.items():
        _validate_version_requirements(
            feature.requires.versions, roles, f'feature {name!r} version requirement'
        )
        for role, requirement in feature.requires.roles.items():
            if role not in roles:
                raise ValueError(f'feature {name!r} names undeclared role {role!r}')
            unknown = set(requirement.capabilities) - PD_FEATURE_CAPABILITIES
            if unknown:
                raise ValueError(
                    f'feature {name!r} uses unknown capabilities {sorted(unknown)}'
                )
        for clause in feature.when:
            _validate_version_requirements(
                clause.condition.versions,
                roles,
                f'feature {name!r} when.versions',
            )
            for flag in clause.condition.router_flags:
                if not flag.startswith('--'):
                    raise ValueError(
                        f'feature {name!r} when.router_flags must use --flag syntax, '
                        f'got {flag!r}'
                    )
        apply_pd_recipe_features(recipe, [name])
        if feature.when:
            apply_pd_recipe_features(recipe, [name], apply_all_when=True)


def _recipe_facets(recipe: PDRecipe):
    mode = recipe.mode_spec
    connectors = set(mode.connector_variants.values())
    for engine_role in mode.roles.values():
        connector = engine_role.connector.get('kv_connector') or find_last_parameter(
            engine_role.args, ['disaggregation-transfer-backend']
        )
        if connector and not any(iter_placeholders(connector)):
            connectors.add(connector)
    roles = [*mode.roles, 'router']
    if (
        mode.router
        and mode.router.adapter == 'motor_v1'
        and 'kv_event_routing' in recipe.features
    ):
        roles.append('kv-conductor')
    return {
        'status': [recipe.status],
        'role': roles,
        'connector': sorted(connectors),
        'feature': list(recipe.features),
    }


def _hits(facets, filters):
    return all(
        value.casefold() in {item.casefold() for item in facets[key]}
        for key, value in filters.items()
        if key in facets
    )


def _matches_engine_version(recipe: PDRecipe, value: Optional[str]) -> bool:
    if not value:
        return True
    name, separator, version = value.rpartition(' ')
    mode = recipe.mode_spec
    if separator and name.casefold() not in {
        backend.casefold() for backend in mode.backends
    }:
        return False
    conditions = [
        condition
        for role in ('prefill', 'decode')
        if (condition := recipe.requires.get(role) or mode.backend_versions)
    ]
    return bool(conditions) and all(
        version_in_range(version, condition) is True for condition in conditions
    )


def search_pd_recipes(**filters: Optional[str]) -> PDRecipeList:
    """Search recipe identities and match filters on each recipe."""
    catalog = load_pd_mode_catalog()
    requested = {
        key: value.strip() for key, value in filters.items() if value and value.strip()
    }
    items = []
    counts = {
        key: Counter()
        for key in (
            'hardware',
            'engine',
            'transport',
            'topology',
            'router',
            'status',
            'role',
            'connector',
            'feature',
        )
    }
    for mode in catalog.modes:
        for recipe in catalog.recipes[mode.name]:
            facets = {
                'hardware': (
                    list(mode.gpu_filters.vendor or []) if mode.gpu_filters else []
                ),
                'engine': mode.backends,
                'transport': [mode.transport] if mode.transport else [],
                'topology': [recipe.topology],
                'router': [recipe.router],
            }
            searchable = ' '.join(
                [mode.name, mode.display_name or '', recipe.router]
            ).casefold()
            if (
                not _hits(facets, requested)
                or requested.get('q', '').casefold() not in searchable
            ):
                continue
            recipe_facets = _recipe_facets(recipe)
            if not _hits(recipe_facets, requested) or not _matches_engine_version(
                recipe, requested.get('version')
            ):
                continue
            items.append(
                PDRecipeListItem(
                    mode=mode.name,
                    display_name=mode.display_name,
                    hardware=facets['hardware'],
                    engine=mode.backends,
                    transport=mode.transport,
                    topology=recipe.topology,
                    router=recipe.router,
                    default=recipe.default,
                    status=recipe.status,
                    note=recipe.note,
                    requires=dict(recipe.requires),
                    features={
                        key: val.model_copy(deep=True)
                        for key, val in recipe.features.items()
                    },
                    mode_spec=recipe.mode_spec.model_copy(deep=True),
                )
            )
            for key, values in {**facets, **recipe_facets}.items():
                counts[key].update(values)
    return PDRecipeList(items=items, facets=counts)


def _parse_pairing_toggles(raw: Any) -> List[PDPairingToggle]:
    """Parse the boolean engine switches both roles must agree on."""
    toggles: List[PDPairingToggle] = []
    seen = set()
    for entry in raw or []:
        if not isinstance(entry, dict):
            raise PDModeCatalogError(
                f"pairing_toggles entries must be mappings, got {entry!r}"
            )
        try:
            declared = PDPairingToggle(**entry)
        except Exception as e:
            raise PDModeCatalogError(
                f"invalid pairing_toggles entry {entry!r}: {e}"
            ) from e
        identity = (declared.backend, declared.key)
        if identity in seen:
            raise PDModeCatalogError(
                f"duplicate pairing_toggle '{declared.key}' for backend "
                f"'{declared.backend}'"
            )
        seen.add(identity)
        toggles.append(declared)
    return toggles


def _assert_pairing_toggle_backends_are_declared(
    toggles: List[PDPairingToggle], modes: List[PDMode]
) -> None:
    """Same reason as the composed-cache check: the lookup keys on the backend
    string, so a misspelling stops applying in silence."""
    known = {backend for mode in modes for backend in (mode.backends or [])}
    unknown = sorted({toggle.backend for toggle in toggles} - known)
    if unknown:
        raise PDModeCatalogError(
            f"pairing_toggles names backends no mode declares: {unknown}. "
            f"Declared by modes: {sorted(known)}"
        )


def _parse_composed_cache(raw: Any) -> Dict[str, PDComposedCache]:
    """Parse the per-backend requirements for folding a cache in beside the PD
    connector. A backend with no entry composes unchecked, deliberately."""
    composed: Dict[str, PDComposedCache] = {}
    for entry in raw or []:
        if not isinstance(entry, dict):
            raise PDModeCatalogError(
                f"composed_cache entries must be mappings, got {entry!r}"
            )
        try:
            declared = PDComposedCache(**entry)
        except Exception as e:
            raise PDModeCatalogError(
                f"invalid composed_cache entry {entry!r}: {e}"
            ) from e
        if declared.backend in composed:
            raise PDModeCatalogError(
                f"duplicate composed_cache for backend '{declared.backend}'"
            )
        composed[declared.backend] = declared
    return composed


def _assert_composed_cache_backends_are_declared(
    composed: Dict[str, PDComposedCache], modes: List[PDMode]
) -> None:
    """A requirement for a backend no mode runs on is enforced against nothing.

    Catches the spelling slip the runtime would otherwise swallow: the check
    keys on the backend string, so 'vllm' instead of 'vLLM' silently stops
    applying rather than failing.
    """
    known = {backend for mode in modes for backend in (mode.backends or [])}
    unknown = sorted(set(composed) - known)
    if unknown:
        raise PDModeCatalogError(
            f"composed_cache names backends no mode declares: {unknown}. "
            f"Declared by modes: {sorted(known)}"
        )
    _assert_refused_roles_exist(composed, modes)


def _assert_refused_roles_exist(
    composed: Dict[str, PDComposedCache], modes: List[PDMode]
) -> None:
    """A refused role no recipe declares refuses nothing.

    Same failure shape as the backend check above, one level down: the refusal
    is matched against the member's role name, so 'decoder' instead of 'decode'
    would let a cache through onto the side that dies on a hit — and nothing at
    runtime would say so.
    """
    for backend, declared in composed.items():
        refusal = declared.refuse_cache_on
        if refusal is None or not refusal.roles:
            continue
        known = {
            name
            for mode in modes
            if backend in (mode.backends or [])
            for name in (mode.roles or {})
        }
        unknown = sorted(set(refusal.roles) - known)
        if unknown:
            raise PDModeCatalogError(
                f"composed_cache for '{backend}' refuses roles no recipe of "
                f"that backend declares: {unknown}. Declared: {sorted(known)}"
            )


def _parse_kv_leases(raw: Any) -> Dict[str, PDKVLease]:
    leases: Dict[str, PDKVLease] = {}
    for entry in raw or []:
        if not isinstance(entry, dict):
            raise PDModeCatalogError(
                f"kv_lease entries must be mappings, got {entry!r}"
            )
        try:
            lease = PDKVLease(**entry)
        except Exception as e:
            raise PDModeCatalogError(f"invalid kv_lease entry {entry!r}: {e}") from e
        if lease.connector in leases:
            raise PDModeCatalogError(f"duplicate kv_lease for '{lease.connector}'")
        leases[lease.connector] = lease
    return leases


def _parse_transfer_metrics(
    raw: Any, leases: Dict[str, PDKVLease]
) -> Dict[str, PDTransferMetrics]:
    """Parse the per-connector transfer-counter registry.

    Every connector with a lease must have an entry, even an all-null one.
    "Mooncake exports no Prometheus counters" is a measured fact and has to
    be written down; a connector simply missing from this table produces
    the same runtime behaviour — no numerator — from an oversight, and the
    two must not be indistinguishable.
    """
    metrics: Dict[str, PDTransferMetrics] = {}
    for entry in raw or []:
        if not isinstance(entry, dict):
            raise PDModeCatalogError(
                f"kv_transfer_metrics entries must be mappings, got {entry!r}"
            )
        try:
            declared = PDTransferMetrics(**entry)
        except Exception as e:
            raise PDModeCatalogError(
                f"invalid kv_transfer_metrics entry {entry!r}: {e}"
            ) from e
        if declared.connector in metrics:
            raise PDModeCatalogError(
                f"duplicate kv_transfer_metrics for '{declared.connector}'"
            )
        metrics[declared.connector] = declared

    undeclared = sorted(set(leases) - set(metrics))
    if undeclared:
        raise PDModeCatalogError(
            "every connector with a kv_lease must also declare its transfer "
            "counters, all-null if it exports none, so an absence is a "
            f"statement rather than an omission. Missing: {undeclared}"
        )
    unknown = sorted(set(metrics) - set(leases))
    if unknown:
        raise PDModeCatalogError(
            f"kv_transfer_metrics names connectors no kv_lease declares: {unknown}"
        )
    return metrics


# Router blocks that are meant to stay the same, and what each pair is allowed
# to differ in. Two recipes on one engine reach their router the same way --
# the same image, the same peer flags, the same membership API -- and the
# duplication is real: `sglang-mooncake` and `sglang-nixl` share both their
# default and versioned routers, and the two vLLM recipes share their router
# invocation apart from connector and tuning settings.
#
# Asserted rather than factored out, and deliberately in that order. The two
# keys most likely to drift are `membership_api` and `connection_args`, and
# what makes drift dangerous is that it is silent: a router started with one
# recipe's peer flags and another's membership API fails at registration, far
# from the edit. An assertion names the pair and the key at start-up,
# including when one sibling replaces a shared declaration.
_ROUTERS_THAT_MUST_AGREE: List[Tuple[str, str, Set[str]]] = [
    (
        PDModeEnum.SGLANG_MOONCAKE.value,
        PDModeEnum.SGLANG_NIXL.value,
        set(),
    ),
    (
        PDModeEnum.VLLM_NIXL.value,
        PDModeEnum.VLLM_ASCEND_MOONCAKE.value,
        # The connector each advertises, and the knobs an operator may turn.
        # Everything about reaching the router itself is shared.
        {"capabilities", "tunable_args"},
    ),
]


def _assert_shared_routers_have_not_drifted(modes: List[PDMode]) -> None:
    """Two recipes on one engine keep reaching their router the same way.

    See `_ROUTERS_THAT_MUST_AGREE` for why this is an assertion rather than a
    shared template. A pair listed there may differ only in the keys named
    with it; anything else is an edit made to one recipe and forgotten on the
    other, which surfaces as a router that starts and then cannot register.
    """
    by_name = {mode.name: mode for mode in modes}
    drifted = []
    # `command` is composed at load time from entrypoint + connection_args +
    # tunable_args, so it restates what is compared below. Left in, a pair that
    # is allowed to differ in `tunable_args` would always be reported as
    # differing in `command` too -- the derived consequence of a difference
    # that was declared acceptable.
    derived = {"command"}
    for left_name, right_name, allowed in _ROUTERS_THAT_MUST_AGREE:
        left, right = by_name.get(left_name), by_name.get(right_name)
        if left is None or right is None:
            # A pair this catalog no longer ships says nothing about drift.
            continue
        if left.router_variants != right.router_variants:
            drifted.append(
                f"'{left_name}' and '{right_name}' differ in router_variants"
            )
        if not left.router or not right.router:
            continue
        left_block = left.router.model_dump(mode="json")
        right_block = right.router.model_dump(mode="json")
        differing = {
            key
            for key in (set(left_block) | set(right_block)) - derived
            if left_block.get(key) != right_block.get(key)
        }
        unexpected = sorted(differing - allowed)
        if unexpected:
            drifted.append(
                f"'{left_name}' and '{right_name}' differ in {unexpected} "
                f"(allowed: {sorted(allowed) or 'nothing'})"
            )
    if drifted:
        raise PDModeCatalogError(
            f"{_ASSET_NAME} declares router blocks that are meant to stay the "
            "same and no longer do. An edit made to one recipe and not its "
            "sibling gives a router that starts and then fails to register, "
            "which reads as a broken deployment rather than a typo: "
            + "; ".join(drifted)
        )


def _assert_names_match_enum(modes: List[PDMode]) -> None:
    """The catalog's entry names must be exactly PDModeEnum's values.

    A name present on only one side does not raise anywhere near where it
    was written: the request validates against the enum, the injector then
    misses the table and injects nothing, and the deployment serves
    aggregated with no error anywhere. This has happened once already
    (`ascend-mooncake` vs `vllm-ascend-mooncake`), so it fails start-up
    instead.
    """
    declared = {mode.name for mode in modes}
    expected = {mode.value for mode in PDModeEnum}
    if declared == expected:
        return
    missing = sorted(expected - declared)
    unknown = sorted(declared - expected)
    raise PDModeCatalogError(
        f"{_ASSET_NAME} and PDModeEnum disagree — the catalog is looked up by "
        "mode name, so a mismatch is a silent table miss, not an error: "
        f"in the enum but missing from the catalog: {missing}; "
        f"in the catalog but not in the enum: {unknown}"
    )


def _assert_router_invocation_is_classified(modes: List[PDMode]) -> None:
    """A shipped router declares its invocation in the three classified parts.

    ``PDRouter`` accepts a bare ``command`` too — that is what keeps the type
    usable outside the catalog — so the requirement that *our* recipes classify
    theirs belongs here, where the subject is what we ship.

    Two things depend on the classification, and both fail silently without it:

    - The deploy form cannot tell a user which router flags they may change.
      Falling back to "the whole command, read-only" is a usable degradation,
      so this alone would not justify raising.
    - **The refusal list is read off ``connection_args``.** An unclassified
      router has an empty one, which turns "you may not set ``--prefill``"
      into "you may", and a second ``--prefill`` does not replace the injected
      peer — both shipped routers declare it ``action="append"``, so it adds
      one the router forwards to and cannot reach. That is the half that has
      to be caught at load time rather than at deploy time.
    """
    problems = []
    for mode in modes:
        for scope, router in mode.all_routers():
            if router.protocol == PDRouterProtocolEnum.USER_PROVIDED:
                continue
            if not router.entrypoint:
                problems.append(
                    f"'{mode.name}' ({scope}): router declares no entrypoint — "
                    "say which executable inside the image runs"
                )
            if not router.connection_args:
                problems.append(
                    f"'{mode.name}' ({scope}): router declares no connection_args — "
                    "the flags a deployment may not override are read from there, "
                    "so an empty list silently permits all of them"
                )
    if problems:
        raise PDModeCatalogError("; ".join(problems))


def _assert_net_device_plane_is_read_somewhere(modes: List[PDMode]) -> None:
    """A recipe that declares `net_device_plane: control` must reference
    `{{net_device}}`.

    The field only ever changes the value of that one placeholder, so declaring
    it on a recipe that never injects the placeholder is a statement that does
    nothing — and the shape it would be written in by mistake is the expensive
    one: somebody relaxing the multi-NIC refusal for `sglang-mooncake`, whose
    NIC is the engine's own business (`--disaggregation-ib-device`), would see
    no effect and go looking for the reason in code.

    Only the non-default direction is checked. `data` is what a recipe gets for
    saying nothing, so requiring it to be *used* would refuse every recipe that
    legitimately leaves the NIC to the engine.
    """
    problems = []
    for mode in modes:
        if mode.net_device_plane is not PDNetDevicePlaneEnum.CONTROL:
            continue
        if "{{net_device}}" in iter_placeholders(mode.roles):
            continue
        routers = list(mode.all_routers()) or [("router", None)]
        for scope, router in routers:
            if "{{net_device}}" in iter_placeholders(router):
                continue
            problems.append(
                f"'{mode.name}' ({scope}) declares net_device_plane "
                f"'{mode.net_device_plane.value}' but injects no "
                "{{net_device}} anywhere, so the declaration changes nothing"
            )
    if problems:
        raise PDModeCatalogError("; ".join(problems))


def _assert_gpu_filters_declared(modes: List[PDMode]) -> None:
    """Every recipe that injects something must say which accelerators it fits;
    the one that injects nothing must not.

    Both halves are load-bearing and neither is obvious:

    - **A built-in recipe without `gpu_filters` is offered everywhere.** That
      is how three NVIDIA-only recipes came to be selectable on Ascend and on
      AMD -- the earlier `runtime` field left "unconstrained" and "not
      declared" spelled the same way, so forgetting the constraint looked
      exactly like meaning "any accelerator".
    - **`custom` must stay unconstrained.** It injects nothing, so it is the
      only way to run PD on an engine × accelerator pair we ship no recipe
      for. Giving it a filter would turn "no built-in recipe" into "no PD".

    Keyed off `roles`/`router` rather than a name list so a fourth built-in
    recipe is caught by the same rule instead of needing an edit here.
    """
    problems = []
    for mode in modes:
        injects = bool(mode.roles) or any(
            router.protocol is not PDRouterProtocolEnum.USER_PROVIDED
            for _, router in mode.all_routers()
        )
        declared = mode.gpu_filters is not None and bool(mode.gpu_filters.vendor)
        if injects and not declared:
            problems.append(
                f"'{mode.name}' injects configuration but declares no "
                "gpu_filters.vendor, so it would be offered on every "
                "accelerator"
            )
        if injects and not mode.transport:
            problems.append(
                f"'{mode.name}' injects configuration but names no "
                "transport, so the derived one-liner has nothing to show"
            )
        if not injects and mode.transport:
            problems.append(
                f"'{mode.name}' injects nothing, so it has no transport of "
                "its own to name"
            )
        if not injects and declared:
            problems.append(
                f"'{mode.name}' injects nothing, so a gpu_filters constraint "
                "would only remove the escape hatch for accelerators we ship "
                "no recipe for"
            )
    if problems:
        raise PDModeCatalogError("; ".join(problems))


def _assert_expired_metric_agrees(modes: List[PDMode]) -> None:
    """`router.capabilities.kv_expired_metric` is the boolean the metrics
    collector reads; the lease registry carries the metric's name. Two
    spellings of one fact, so they have to agree — Mooncake exports no
    counter, and a mode claiming otherwise would poll for a metric that
    never appears."""
    for mode in modes:
        available = mode.kv_lease is not None and bool(mode.kv_lease.expired_metric)
        for scope, router in mode.all_routers():
            claimed = router.capabilities.kv_expired_metric
            if claimed != available:
                declared = mode.kv_lease.expired_metric if mode.kv_lease else None
                raise PDModeCatalogError(
                    f"mode '{mode.name}' ({scope}) claims kv_expired_metric={claimed} "
                    f"but its kv_lease declares expired_metric={declared}"
                )


def load_pd_modes(reload: bool = False) -> List[PDMode]:
    return load_pd_mode_catalog(reload=reload).modes


def get_pd_modes() -> List[PDMode]:
    return load_pd_mode_catalog().modes


def get_public_pd_modes() -> List[PDMode]:
    """Return catalog modes using each mode's default P/D recipe router."""
    catalog = load_pd_mode_catalog()
    result: List[PDMode] = []
    for mode in catalog.modes:
        default_pd = next(
            (
                recipe
                for recipe in catalog.recipes.get(mode.name, [])
                if recipe.topology == "pd" and recipe.default
            ),
            None,
        )
        result.append(default_pd.mode_spec if default_pd is not None else mode)
    return result


def get_pd_mode(name: str) -> Optional[PDMode]:
    return load_pd_mode_catalog().mode(name)


def pd_mode_for_model(model) -> Optional[PDMode]:
    """Read the frozen recipe or resolve the active router for a PD mode."""
    frozen = getattr(model, "_frozen_pd_mode", None)
    if frozen is not None:
        return frozen
    disaggregation = getattr(model, "disaggregation", None)
    if disaggregation is None:
        return None
    mode_name = (
        disaggregation.get("mode")
        if isinstance(disaggregation, dict)
        else getattr(disaggregation, "mode", None)
    )
    if mode_name is None:
        return None
    mode = get_pd_mode(
        mode_name.value if hasattr(mode_name, "value") else str(mode_name)
    )
    if mode is None:
        return None
    router = mode.router_for_model(model)
    if router is mode.router:
        return mode
    return mode.model_copy(update={"router": router, "router_variants": []})


def get_kv_leases() -> Dict[str, PDKVLease]:
    """Every connector's lease window, including connectors no shipped mode
    uses (MoRIIO) — which is the point of the whole-registry accessor, since a
    mode's own window is already resolved onto the mode."""
    return load_pd_mode_catalog().kv_leases


def get_kv_lease(connector: str) -> Optional[PDKVLease]:
    return load_pd_mode_catalog().kv_leases.get(connector)


def get_transfer_metrics(connector: str) -> Optional[PDTransferMetrics]:
    """One connector's KV-transfer counters. A mode's own are already
    resolved onto the mode; this is for the connector-first callers."""
    return load_pd_mode_catalog().kv_transfer_metrics.get(connector)


def get_pairing_toggles(backend: str) -> List[PDPairingToggle]:
    """Boolean engine switches both roles of a `backend` pair must agree on."""
    return [
        toggle
        for toggle in load_pd_mode_catalog().pairing_toggles
        if toggle.backend == backend
    ]


def get_composed_cache(backend: str) -> Optional[PDComposedCache]:
    """What this backend requires before a shared cache is folded in beside
    the PD connector, or None when it declares nothing — which is the answer
    for an engine that never composes the two."""
    return load_pd_mode_catalog().composed_cache.get(backend)


def vllm_stock_kv_router_versions(mode_name: Optional[str] = None) -> List[str]:
    """Return declared stock vLLM KV Router version specifiers from the catalog."""
    catalog = load_pd_mode_catalog()
    modes = [mode_name] if mode_name is not None else list(catalog.recipes)
    specifiers: List[str] = []
    for name in modes:
        for recipe in catalog.recipes.get(name, []):
            if recipe.router != 'vLLM Router':
                continue
            if (
                recipe.vllm_stock_kv_router_versions
                and recipe.vllm_stock_kv_router_versions not in specifiers
            ):
                specifiers.append(recipe.vllm_stock_kv_router_versions)
    return specifiers

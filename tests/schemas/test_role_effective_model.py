"""Projecting a role's overrides onto a Model.

A RoleSpec field left as None inherits the Model field of the same name.
Nothing downstream performs that merge — the worker's start path and the
scheduler's filters/selectors/scorers all read Model-level fields directly —
so it happens once, at the two points where a Model is handed to those
readers. These tests pin the three things that make that safe: the merge is
correct, a role-less model is untouched, and the projection can never reach
the database.
"""

from datetime import datetime

import pytest
from pydantic import ValidationError

from gpustack.schemas.model_sets import ModelSpec
from gpustack.schemas.models import (
    BackendEnum,
    CategoryEnum,
    DisaggregationSpec,
    role_takes_no_accelerator,
    ExtendedKVCacheConfig,
    GPUSelector,
    GPUTypeSelector,
    KVCacheModeEnum,
    Model,
    ModelConfigSnapshot,
    ModelCreate,
    ModelPublic,
    ModelUpdate,
    RoleEffectiveModel,
    RoleSpec,
    RoleResources,
    ROUTER_DEFAULT_CPU,
    ROUTER_DEFAULT_MEMORY,
    find_role,
    role_container_resources,
    SourceEnum,
    get_backend,
    is_omni_model,
    role_effective_model,
)


def _model(**kwargs):
    base = dict(
        id=7,
        name="llama-70b-pd",
        source="local_path",
        local_path="/models/llama",
        backend="vLLM",
        backend_version="0.11.0",
        backend_parameters=["--model-level"],
        env={"MODEL_LEVEL": "1"},
        image_name="model/image",
        replicas=1,
        cluster_id=3,
    )
    base.update(kwargs)
    return Model(**base)


def _pd_roles():
    return [
        RoleSpec(
            name="prefill",
            replicas=3,
            backend_parameters=["--enforce-eager", "--max-num-batched-tokens=8192"],
            env={"HCCL_CONNECT_TIMEOUT": "120", "HCCL_BUFFSIZE": "2560"},
        ),
        RoleSpec(
            name="decode",
            replicas=1,
            backend_parameters=["--max-num-batched-tokens=120"],
            env={"HCCL_CONNECT_TIMEOUT": "1200", "HCCL_BUFFSIZE": "1024"},
        ),
        RoleSpec(name="router", dependencies=["prefill", "decode"]),
    ]


# --- the no-op baseline -------------------------------------------------


def test_a_model_without_roles_is_returned_unchanged():
    model = _model()
    assert role_effective_model(model, "prefill") is model
    assert role_effective_model(model, None) is model


def test_a_role_less_instance_of_a_role_bearing_model_is_unchanged():
    # An instance created before roles were added carries role=None.
    model = _model(roles=_pd_roles())
    assert role_effective_model(model, None) is model


def test_an_unknown_role_name_is_returned_unchanged():
    model = _model(roles=_pd_roles())
    assert role_effective_model(model, "encoder") is model


def test_find_role():
    model = _model(roles=_pd_roles())
    assert find_role(model, "decode").replicas == 1
    assert find_role(model, "encoder") is None
    assert find_role(model, None) is None
    assert find_role(_model(), "prefill") is None


# --- the merge ----------------------------------------------------------


def test_declared_fields_override_and_the_rest_inherit():
    model = _model(roles=_pd_roles())
    prefill = role_effective_model(model, "prefill")

    # Overridden.
    assert prefill.backend_parameters == [
        "--enforce-eager",
        "--max-num-batched-tokens=8192",
    ]
    assert prefill.env == {"HCCL_CONNECT_TIMEOUT": "120", "HCCL_BUFFSIZE": "2560"}
    # Inherited: the role declares neither.
    assert prefill.backend == "vLLM"
    assert prefill.backend_version == "0.11.0"
    assert prefill.image_name == "model/image"
    # Identity carried through, so downstream readers still know what this is.
    assert (prefill.id, prefill.name, prefill.cluster_id) == (7, "llama-70b-pd", 3)


def test_two_roles_of_one_model_get_different_values():
    # The whole point: on real hardware prefill and decode differ in nearly
    # every performance-related parameter.
    model = _model(roles=_pd_roles())
    prefill = role_effective_model(model, "prefill")
    decode = role_effective_model(model, "decode")

    assert prefill.env["HCCL_CONNECT_TIMEOUT"] == "120"
    assert decode.env["HCCL_CONNECT_TIMEOUT"] == "1200"
    assert prefill.backend_parameters != decode.backend_parameters


def test_a_role_declaring_nothing_inherits_everything():
    model = _model(roles=_pd_roles())
    router = role_effective_model(model, "router")

    assert router.backend_parameters == ["--model-level"]
    assert router.env == {"MODEL_LEVEL": "1"}
    assert router.image_name == "model/image"


@pytest.mark.parametrize("backend", [None, "SGLang"])
def test_blank_role_version_and_image_are_unset(backend):
    role = RoleSpec(name="router", backend=backend, backend_version="", image_name="  ")
    model = _model(roles=[role])
    assert role.backend_version is None
    assert role.image_name is None

    role.backend_version = " "
    role.image_name = ""
    projected = role_effective_model(model, "router")
    assert projected.backend_version == (None if backend else model.backend_version)
    assert projected.image_name == (None if backend else model.image_name)


@pytest.mark.parametrize(
    "mode,role_env,expected",
    [
        (None, None, {"COMMON": "1", "LOG_LEVEL": "warn"}),
        (None, {}, {}),
        (None, {"LOG_LEVEL": "info"}, {"LOG_LEVEL": "info"}),
        ("merge", {}, {"COMMON": "1", "LOG_LEVEL": "warn"}),
        ("merge", {"LOG_LEVEL": ""}, {"COMMON": "1", "LOG_LEVEL": ""}),
        ("replace", None, {}),
        ("replace", {"LOG_LEVEL": "info"}, {"LOG_LEVEL": "info"}),
    ],
)
def test_role_environment_mode(mode, role_env, expected):
    deployment_env = {"COMMON": "1", "LOG_LEVEL": "warn"}
    model = _model(
        env=deployment_env,
        roles=[RoleSpec(name="decode", env=role_env, env_mode=mode)],
    )

    projected = role_effective_model(model, "decode")

    assert projected.env == expected
    assert model.env == deployment_env
    assert model.roles[0].env == role_env


@pytest.mark.parametrize("name", ["prefill", "decode", "router"])
def test_an_independent_backend_owns_its_optional_launch_fields(name):
    model = _model(
        run_command="parent-command",
        roles=[RoleSpec(name=name, backend="vLLM", backend_version=None)],
    )
    projected = role_effective_model(model, name)

    assert projected.backend == "vLLM"
    assert projected.backend_version is None
    assert projected.image_name is None
    assert projected.run_command is None
    assert model.backend_version == "0.11.0"
    assert model.image_name == "model/image"


def test_an_independent_backend_version_does_not_use_the_parent_image():
    model = _model(
        roles=[RoleSpec(name="decode", backend="SGLang", backend_version="0.5.18")]
    )
    projected = role_effective_model(model, "decode")

    assert projected.backend == "SGLang"
    assert projected.backend_version == "0.5.18"
    assert projected.image_name is None


def test_an_inherited_backend_follows_parent_changes():
    model = _model(roles=[RoleSpec(name="prefill")])
    model.backend_version = "0.30.0"
    model.image_name = "parent:new"

    projected = role_effective_model(model, "prefill")
    assert projected.backend_version == "0.30.0"
    assert projected.image_name == "parent:new"


def test_a_partial_image_override_preserves_legacy_field_inheritance():
    model = _model(roles=[RoleSpec(name="router", image_name="router:custom")])
    projected = role_effective_model(model, "router")

    assert projected.backend == "vLLM"
    assert projected.backend_version == "0.11.0"
    assert projected.image_name == "router:custom"


def test_an_explicit_empty_engine_command_does_not_inherit_parent_command():
    model = _model(
        run_command="parent-command",
        roles=[RoleSpec(name="prefill", run_command="")],
    )
    assert role_effective_model(model, "prefill").run_command == ""


@pytest.mark.parametrize("backend", ["", " ", "\t\n"])
def test_empty_role_backends_use_deployment_defaults(backend):
    role = RoleSpec(name="prefill", backend=backend)
    assert role.backend is None
    model = _model(roles=[role], run_command="parent-command")
    effective = role_effective_model(model, "prefill")
    assert effective.backend == model.backend
    assert effective.backend_version == model.backend_version
    assert effective.image_name == model.image_name
    assert effective.run_command == model.run_command


def test_replicas_is_projected_from_the_role():
    # roles[].replicas is the only scaling truth; Model.replicas is a 0/1
    # deployment switch. Inside the read paths the role's count is what
    # decides GPUs-per-replica and the multi-replica overcommit rule.
    model = _model(roles=_pd_roles(), replicas=1)
    assert role_effective_model(model, "prefill").replicas == 3
    assert role_effective_model(model, "decode").replicas == 1
    assert model.replicas == 1


def test_a_stopped_group_still_projects_the_role_count():
    model = _model(roles=_pd_roles(), replicas=0)
    assert role_effective_model(model, "prefill").replicas == 3


def test_nested_override_objects_are_projected():
    roles = [
        RoleSpec(
            name="prefill",
            gpu_selector=GPUSelector(gpus_per_replica=2),
            extended_kv_cache=ExtendedKVCacheConfig(
                enabled=True, mode=KVCacheModeEnum.LOCAL
            ),
        ),
        RoleSpec(name="decode"),
    ]
    model = _model(roles=roles)
    prefill = role_effective_model(model, "prefill")

    assert prefill.gpu_selector.gpus_per_replica == 2
    assert prefill.extended_kv_cache.enabled is True
    # The sibling inherits the Model's (absent) values rather than prefill's.
    assert role_effective_model(model, "decode").gpu_selector is None


@pytest.mark.parametrize(
    "selector",
    [
        {"gpu_selector": GPUSelector(gpu_ids=["engine-node:cuda:0"])},
        {"gpu_type_selector": GPUTypeSelector(type="accelerator-large")},
    ],
)
def test_router_projection_drops_deployment_gpu_pins(selector):
    model = _model(
        roles=_pd_roles(),
        worker_selector={"pool": "shared"},
        **selector,
    )

    router = role_effective_model(model, "router")
    assert router.gpu_selector is None
    assert router.gpu_type_selector is None
    assert router.worker_selector == {"pool": "shared"}
    engine = role_effective_model(model, "prefill")
    assert engine.gpu_selector == model.gpu_selector
    assert engine.gpu_type_selector == model.gpu_type_selector


def test_every_role_override_field_is_projected():
    # Derived, not listed, so adding an override to RoleSpec cannot silently
    # fail to be projected. This test is what makes that claim true.
    #
    # Reads the production set rather than restating it: a copy here has to be
    # edited every time a role-own field is added, and the edit is indis-
    # tinguishable from the mistake this guards against. Importing it keeps the
    # coverage — a new field nobody declared as role-own still arrives in the
    # override set and still has to find a Model field — while dropping the
    # duplication that made the test fail for a correct change.
    from gpustack.schemas.models import _ROLE_OWN_FIELDS

    role_fields = set(RoleSpec.model_fields)
    model_fields = set(Model.model_fields)
    for field in role_fields - _ROLE_OWN_FIELDS:
        assert field in model_fields, f"RoleSpec.{field} has no Model field to override"


# --- the projection must never reach the database -----------------------


def test_the_projection_is_not_an_orm_object():
    model = _model(roles=_pd_roles())
    projected = role_effective_model(model, "prefill")

    assert isinstance(projected, RoleEffectiveModel)
    assert not isinstance(projected, Model)
    # A Model carries SQLAlchemy identity state; a projection must not, or a
    # session flush could write a role's overrides onto the Model row.
    assert hasattr(model, "_sa_instance_state")
    assert not hasattr(projected, "_sa_instance_state")


def test_model_copy_would_have_shared_the_orm_identity():
    # Pins the reason RoleEffectiveModel exists: the obvious implementation is
    # unsafe, and silently so.
    model = _model(roles=_pd_roles())
    shallow = model.model_copy()
    assert shallow._sa_instance_state is model._sa_instance_state


def test_projecting_does_not_mutate_the_source():
    model = _model(roles=_pd_roles())
    before_params = list(model.backend_parameters)
    before_env = dict(model.env)

    role_effective_model(model, "prefill")

    assert model.backend_parameters == before_params
    assert model.env == before_env
    assert model.replicas == 1


def test_mutating_a_projected_list_does_not_reach_the_role():
    # The worker substitutes {data_dir} into backend_parameters in place.
    model = _model(roles=_pd_roles())
    projected = role_effective_model(model, "prefill")

    projected.backend_parameters[0] = "--rewritten"

    assert find_role(model, "prefill").backend_parameters[0] == "--enforce-eager"


def test_the_projection_carries_no_aggregate_status():
    # state / role_status / degradations are model-wide aggregates. A worker or
    # a scheduling pass acting on them would be reading the wrong thing.
    for field in ("state", "role_status", "degradations", "stale"):
        assert field in Model.model_fields
        assert field not in RoleEffectiveModel.model_fields


# --- the worker's view --------------------------------------------------


@pytest.mark.parametrize("role_name", ["prefill", "decode", "router"])
def test_a_model_public_projects_the_same_way(role_name):
    # The worker reads the model over the API, so it holds a ModelPublic
    # rather than a Model.
    model = _model(roles=_pd_roles())
    now = datetime(2026, 8, 21, 10, 0, 0)
    public = ModelPublic.model_validate(
        model, update={"created_at": now, "updated_at": now}
    )
    projected = role_effective_model(public, role_name)
    expected = role_effective_model(model, role_name)

    assert projected.backend_parameters == expected.backend_parameters
    assert projected.env == expected.env
    assert projected.replicas == expected.replicas


@pytest.mark.parametrize(
    "role_name,identity,family",
    [
        (None, "vendor", BackendEnum.VLLM),
        ("prefill", "vendor", BackendEnum.VLLM),
        ("decode", "nightly", BackendEnum.SGLANG),
        ("router", "router-private", "router-private"),
    ],
)
def test_role_projection_resolves_its_own_backend_family(role_name, identity, family):
    from gpustack.schemas.models import get_backend_family

    model = _model(
        backend="vendor",
        distributed_inference_across_workers=False,
        roles=[
            RoleSpec(name="prefill"),
            RoleSpec(name="decode", backend="nightly"),
            RoleSpec(name="router", backend="router-private"),
        ],
    )
    families = {"vendor": BackendEnum.VLLM, "nightly": BackendEnum.SGLANG}

    projected = role_effective_model(model, role_name)

    assert projected.backend == get_backend(projected) == identity
    assert get_backend_family(projected, families) == family
    assert projected.distributed_inference_across_workers is False
    assert model.backend == "vendor"
    assert get_backend_family(model, {}) == "vendor"


def test_role_projection_keeps_deployment_distributed_setting():
    model = _model(
        backend="vendor",
        distributed_inference_across_workers=True,
        roles=[RoleSpec(name="decode", backend="standalone")],
    )

    projected = role_effective_model(model, "decode")

    assert projected.backend == "standalone"
    assert projected.distributed_inference_across_workers is True
    assert model.distributed_inference_across_workers is True


@pytest.mark.parametrize("backend", [None, "vendor"])
def test_router_projection_does_not_inherit_engine_family(backend):
    from gpustack.schemas.models import get_backend_family

    model = _model(
        backend="vendor",
        backend_parameters=["--omni"],
        roles=[RoleSpec(name="router", backend=backend)],
    )
    families = {"vendor": BackendEnum.VLLM}
    projected = role_effective_model(model, "router")

    assert get_backend_family(model, families, model.roles[0]) == "vendor"
    assert get_backend_family(projected, {}) == get_backend(projected) == "vendor"
    assert get_backend_family(model, families) == BackendEnum.VLLM
    assert is_omni_model(model, backend_family=get_backend_family(model, families))
    assert not is_omni_model(projected, backend_family=get_backend(projected))


@pytest.mark.parametrize(
    "backend,family",
    [
        (None, BackendEnum.VLLM),
        ("vLLM", BackendEnum.VLLM),
        ("vllm", BackendEnum.VLLM),
        (" vLlM ", BackendEnum.VLLM),
        ("SGLang", BackendEnum.SGLANG),
        ("MindIE", BackendEnum.ASCEND_MINDIE),
        ("Custom", BackendEnum.CUSTOM),
        ("standalone", "standalone"),
    ],
)
def test_backend_family_normalizes_builtins_without_mutating_identity(backend, family):
    from gpustack.schemas.models import get_backend_family

    model = _model(backend=backend)
    families = {"vLLM": BackendEnum.SGLANG, "vllm": BackendEnum.SGLANG}
    assert get_backend_family(model, families) == family
    assert model.backend == backend


@pytest.mark.parametrize(
    "backend,canonical",
    [
        ("vllm", BackendEnum.VLLM),
        ("sglang", BackendEnum.SGLANG),
        ("mindie", BackendEnum.ASCEND_MINDIE),
        ("voxbox", BackendEnum.VOX_BOX),
        ("custom", BackendEnum.CUSTOM),
        ("vendor-vllm", "vendor-vllm"),
        (None, None),
    ],
)
def test_new_and_evaluated_specs_canonicalize_builtin_backend_names(backend, canonical):
    values = {
        "name": "test-model",
        "source": "local_path",
        "local_path": "/model",
        "backend": backend,
        "roles": [
            RoleSpec(name="decode", backend="vllm"),
            RoleSpec(name="prefill", backend="vendor-vllm"),
        ],
    }

    for schema in (ModelCreate, ModelSpec):
        if schema is ModelCreate and backend is None:
            with pytest.raises(ValidationError) as error:
                schema(**values)
            assert [e["loc"] for e in error.value.errors()] == [("backend",)]
            continue

        spec = schema(**values)
        assert spec.backend == canonical
        assert [role.backend for role in spec.roles] == [
            BackendEnum.VLLM,
            "vendor-vllm",
        ]


@pytest.mark.parametrize("schema", [ModelCreate, ModelSpec])
def test_specs_reject_non_string_backend(schema):
    with pytest.raises(ValidationError):
        schema(
            name="test-model",
            source="local_path",
            local_path="/model",
            backend=123,
        )


def test_canonicalize_helpers_preserve_unchanged_fields_set():
    from gpustack.schemas.models import (
        canonicalize_model_backend_names,
        canonicalize_role_backends,
    )

    role = RoleSpec(name="decode")
    roles = [role]
    assert canonicalize_role_backends(roles) is roles
    assert "backend" not in role.model_fields_set

    model = _model(backend="vLLM", roles=[role])
    assert canonicalize_model_backend_names(model) is model


def test_engine_command_changed_ignores_builtin_backend_case_only():
    from gpustack.routes.models import _engine_command_changed

    before = {
        "backend": "vLLM",
        "roles": [{"name": "prefill", "backend": "vLLM"}],
    }
    update = ModelUpdate.model_validate(
        {
            "name": "test-model",
            "source": "local_path",
            "local_path": "/model",
            "backend": "vllm",
            "roles": [{"name": "prefill", "backend": "vllm"}],
        }
    )
    assert not _engine_command_changed(before, update)

    changed = ModelUpdate.model_validate(
        {
            "name": "test-model",
            "source": "local_path",
            "local_path": "/model",
            "backend": "SGLang",
            "roles": [{"name": "prefill", "backend": "vllm"}],
        }
    )
    assert _engine_command_changed(before, changed)


def test_engine_command_changed_detects_legacy_to_canonical_backend():
    from gpustack.routes.models import _engine_command_changed

    before = {
        "backend": "vllm",
        "roles": [{"name": "prefill", "backend": "vllm"}],
    }
    promoted = ModelUpdate.model_validate(
        {
            "name": "test-model",
            "source": "local_path",
            "local_path": "/model",
            "backend": "vLLM",
            "roles": [{"name": "prefill", "backend": "vLLM"}],
        }
    )
    assert _engine_command_changed(before, promoted)

    echo = ModelUpdate.model_validate(
        {
            "name": "test-model",
            "source": "local_path",
            "local_path": "/model",
            "backend": "vllm",
            "roles": [{"name": "prefill", "backend": "vllm"}],
        }
    )
    assert not _engine_command_changed(before, echo)


def test_update_preserves_legacy_backend_echo_for_round_trips():
    payload = {
        "name": "legacy-model",
        "source": "local_path",
        "local_path": "/model",
        "backend": "vllm",
        "roles": [{"name": "decode", "backend": "vllm"}],
    }

    update = ModelUpdate.model_validate(payload)

    assert update.backend == "vllm"
    assert update.roles[0].backend == "vllm"


def test_custom_backend_requires_resolved_family_context():
    from gpustack.schemas.models import get_backend_family, require_backend_family

    model = _model(
        backend="my-custom",
        backend_parameters=["--omni"],
        roles=[RoleSpec(name="router", backend="my-router")],
    )
    with pytest.raises(ValueError, match="backend_families is required.*my-custom"):
        get_backend_family(model, None)
    with pytest.raises(ValueError, match="backend_family is required.*my-custom"):
        is_omni_model(model)

    assert get_backend_family(model, {}) == "my-custom"
    assert get_backend_family(model, None, model.roles[0]) == "my-router"
    assert (
        get_backend_family(_model(backend=BackendEnum.VLLM), None) == BackendEnum.VLLM
    )
    assert require_backend_family("my-router", None, role="router") == "my-router"
    assert require_backend_family(BackendEnum.VLLM, None) == BackendEnum.VLLM
    assert not is_omni_model(model, backend_family="my-custom")
    assert is_omni_model(model, backend_family=BackendEnum.VLLM)


@pytest.mark.parametrize(
    "backend,family,parameters,categories,omni",
    [
        (BackendEnum.VLLM, None, ["--omni"], [], True),
        (None, None, ["--omni"], [], True),
        ("vendor", BackendEnum.VLLM, ["--omni=yes"], [], True),
        ("vendor", BackendEnum.VLLM, ["--omni false", "--omni"], [], False),
        ("vendor", BackendEnum.VLLM, ["--omni", "--omni=false"], [], True),
        ("vendor", BackendEnum.VLLM, [], [CategoryEnum.LLM], False),
        ("vendor", BackendEnum.SGLANG, ["--omni"], [], False),
        ("vendor", None, ["--omni"], [], False),
        ("vendor", None, [], [CategoryEnum.IMAGE], True),
        ("vendor", None, [], [CategoryEnum.TEXT_TO_SPEECH], True),
        ("vendor", BackendEnum.VLLM, [], [CategoryEnum.SPEECH_TO_TEXT], False),
    ],
)
def test_is_omni_model_uses_backend_family_and_categories(
    backend, family, parameters, categories, omni
):
    model = _model(
        backend=backend, backend_parameters=parameters, categories=categories
    )
    assert is_omni_model(model, backend_family=family or backend) is omni


@pytest.mark.parametrize(
    "settings,expected",
    [
        ({}, True),
        ({"distributed_inference_across_workers": None}, True),
        ({"distributed_inference_across_workers": False}, False),
    ],
)
@pytest.mark.parametrize("family", [BackendEnum.VLLM, BackendEnum.SGLANG])
def test_fresh_model_defaults_after_family_resolution(settings, expected, family):
    spec = ModelCreate(
        name="test-model",
        source="local_path",
        local_path="/model",
        backend="vendor",
        **settings,
    )
    from gpustack.routes.models import _default_distributed_inference

    _default_distributed_inference(spec, spec, family)
    row = Model.model_validate(spec.model_dump())

    assert row.distributed_inference_across_workers is expected
    assert row.backend == "vendor"


@pytest.mark.parametrize(
    "settings,expected",
    [
        ({}, True),
        ({"distributed_inference_across_workers": None}, True),
        ({"distributed_inference_across_workers": False}, False),
    ],
)
def test_catalog_spec_default_round_trips_and_can_be_recalculated(settings, expected):
    spec = ModelSpec(
        name="test-model",
        source="local_path",
        local_path="/model",
        backend="vendor",
        **settings,
    )
    config = spec.model_dump(mode="json", exclude_none=True)
    assert config.get("distributed_inference_across_workers") is (
        None
        if settings.get("distributed_inference_across_workers", False) is None
        else False
    )
    round_trip = ModelSpec.model_validate(config)
    assert round_trip.backend == spec.backend

    resolved = spec.model_copy()
    from gpustack.routes.models import _default_distributed_inference

    _default_distributed_inference(resolved, resolved, BackendEnum.VLLM)
    assert resolved.backend == spec.backend == "vendor"
    assert resolved.distributed_inference_across_workers is expected
    assert spec.distributed_inference_across_workers is config.get(
        "distributed_inference_across_workers"
    )


@pytest.mark.parametrize(
    "settings,expected",
    [
        ({}, False),
        ({"distributed_inference_across_workers": False}, False),
        ({"distributed_inference_across_workers": None}, True),
    ],
)
def test_sparse_update_uses_stored_backend_and_preserves_explicit_false(
    settings, expected
):
    from gpustack.schemas.models import get_backend_family
    from gpustack.validation.pd.common import effective_model_spec

    stored = _model(backend="vendor", distributed_inference_across_workers=False)
    patch = ModelUpdate(
        name=stored.name, source=stored.source, local_path=stored.local_path, **settings
    )
    assert patch.model_dump(exclude_unset=True).keys() == {
        "name",
        "source",
        "local_path",
        *settings,
    }
    effective = effective_model_spec(patch, stored)
    from gpustack.routes.models import _default_distributed_inference

    family = get_backend_family(effective, {"vendor": BackendEnum.VLLM})
    _default_distributed_inference(patch, effective, family, stored)

    assert family == BackendEnum.VLLM
    assert effective.distributed_inference_across_workers is expected
    assert patch.backend is None
    assert stored.backend == "vendor"
    assert stored.distributed_inference_across_workers is False


def test_backend_family_context_stays_out_of_orm_api_and_snapshot():
    from sqlalchemy import inspect
    from sqlmodel import Session, create_engine

    from gpustack.schemas.models import get_backend_family

    engine = create_engine("sqlite://")
    Model.__table__.create(engine)
    with Session(engine) as session:
        row = _model(
            backend="nightly",
            source=SourceEnum.LOCAL_PATH,
            local_path="/model",
            roles=[RoleSpec(name="decode", backend="vendor-decode")],
        )
        session.add(row)
        session.commit()
        model_id = row.id
    with Session(engine) as session:
        loaded = session.get(Model, model_id)
        assert loaded.__pydantic_private__ is None
        projected = role_effective_model(loaded, "decode")
        families = {"nightly": BackendEnum.SGLANG, "vendor-decode": BackendEnum.VLLM}
        assert get_backend_family(loaded, families) == BackendEnum.SGLANG
        assert get_backend_family(projected, families) == BackendEnum.VLLM
        assert not inspect(loaded).modified
        assert loaded.__pydantic_private__ is None

        public = ModelPublic.model_validate(loaded)
        snapshot = ModelConfigSnapshot.model_validate(loaded, from_attributes=True)
        patch = ModelUpdate.model_validate(public.model_dump())
        for obj in (loaded, public, snapshot, patch):
            assert "backend_family" not in obj.model_dump()
        assert "backend_family" not in Model.__table__.columns
        assert (
            get_backend_family(public, {}) == get_backend_family(patch, {}) == "nightly"
        )


@pytest.mark.parametrize("role_name", ["prefill", "router"])
def test_every_frozen_plan_input_survives_projection(role_name):
    from gpustack.schemas.models import FROZEN_PD_ATTRS

    model = _model(roles=_pd_roles())
    now = datetime(2026, 8, 21, 10, 0, 0)
    public = ModelPublic.model_validate(
        model, update={"created_at": now, "updated_at": now}
    )
    values = {name: object() for name in FROZEN_PD_ATTRS}
    for name, value in values.items():
        setattr(public, name, value)

    projected = role_effective_model(public, role_name)

    assert {name: getattr(projected, name) for name in FROZEN_PD_ATTRS} == values


def test_a_raw_model_projection_leaves_kv_conductor_configuration_unknown():
    model = _model(roles=_pd_roles())
    projected = role_effective_model(model, "prefill")

    assert projected._configured_kv_conductor is None
    assert projected._frozen_pd_role_platforms == {}

    now = datetime(2026, 8, 21, 10, 0, 0)
    public = ModelPublic.model_validate(
        model, update={"created_at": now, "updated_at": now}
    )
    assert public._configured_kv_conductor is None
    assert role_effective_model(public, "prefill")._configured_kv_conductor is None

    public._configured_kv_conductor = False
    assert role_effective_model(public, "prefill")._configured_kv_conductor is False


def test_the_projection_is_unhashable_just_like_a_model():
    # Not an oversight: SQLModel sets __hash__ = None on a table class, so
    # `Model` is unhashable too (ModelInstance overrides it to go into a
    # queue). A projection behaving the same way means a reader that starts
    # hashing models fails for both, not only for role-bearing deployments.
    model = _model(roles=_pd_roles())
    projected = role_effective_model(model, "prefill")

    assert Model.__hash__ is None
    with pytest.raises(TypeError):
        hash(projected)
    with pytest.raises(TypeError):
        hash(model)


# --- which roles take no accelerator --------------------------------------- #


def test_a_managed_router_takes_no_accelerator_without_being_told():
    """It is a proxy: it forwards to the members holding the weights and loads
    none itself. Relying on the `cpu_only` flag alone was measured to leave the
    router unschedulable on a two-card host whose cards its own prefill and
    decode had just filled — and the deploy form only registers that flag on
    the hand-written branch, so it is False in every group the UI produces."""
    model = _model(
        roles=[
            RoleSpec(name="prefill", replicas=1),
            RoleSpec(name="router", replicas=1),
        ]
    )

    assert role_takes_no_accelerator(model, "router") is True
    assert role_takes_no_accelerator(model, "prefill") is False


def test_a_user_supplied_router_takes_no_accelerator_either():
    """A router cannot ask for a card, however it was supplied. The only sizing
    reachable on that path is `estimate_model_vram`, which returns the MODEL'S
    WEIGHTS — so «a custom router with a GPU» would book a proxy at 164 GiB for
    a 72B model, with no per-role way to override it
    (`GPUSTACK_MODEL_VRAM_CLAIM` is model-level and would mis-size prefill and
    decode too).

    So the answer is the role's name, image and command or not. A GPU-bearing
    role that is neither prefill nor decode comes back as a new role NAME."""
    model = _model(
        roles=[
            RoleSpec(
                name="router",
                replicas=1,
                image_name="me/router:1",
                run_command="my-router",
            )
        ]
    )
    assert role_takes_no_accelerator(model, "router") is True


def test_a_stale_cpu_only_on_a_gpu_role_is_read_straight_past():
    """`RoleSpec` takes pydantic's default `extra="ignore"`, so an old row or
    an old client still sending the flag loads without error — and no longer
    has any effect. Worth pinning because the flag was accepted on ANY role:
    `cpu_only: true` on prefill was never refused at admission, and it
    produced a prefill placed with no card. That footgun closes here."""
    model = _model(
        roles=[
            RoleSpec.model_validate(
                {"name": "prefill", "replicas": 1, "cpu_only": True}
            )
        ]
    )
    assert role_takes_no_accelerator(model, "prefill") is False


def test_a_role_less_model_takes_accelerators():
    model = _model()
    assert role_takes_no_accelerator(model, None) is False
    assert role_takes_no_accelerator(model, "router") is False


@pytest.mark.parametrize("enabled", [False, True])
def test_standalone_non_model_placement_requires_opt_in(enabled):
    model = _model(
        backend="Custom",
        env={"GPUSTACK_NON_MODEL_WORKLOAD": str(enabled).lower()},
    )

    assert role_takes_no_accelerator(model, None) is enabled
    assert role_takes_no_accelerator(model, "router") is False


@pytest.mark.parametrize("role", [None, "prefill", "decode", "router"])
def test_non_model_flag_does_not_change_role_classification(role):
    model = _model(
        env={"GPUSTACK_NON_MODEL_WORKLOAD": "true"},
        roles=_pd_roles(),
    )

    assert role_takes_no_accelerator(model, role) is (role == "router")


def test_non_model_flag_does_not_make_native_pd_accelerator_free():
    model = _model(
        env={"GPUSTACK_NON_MODEL_WORKLOAD": "true"},
        disaggregation=DisaggregationSpec(mode="vllm-nixl"),
    )

    assert role_takes_no_accelerator(model, None) is False


@pytest.mark.parametrize(
    "cpu,memory", [(None, None), (1.5, None), (None, 64 * 1024**2), (2, 4 * 1024**3)]
)
def test_non_model_shared_resources_apply_ram_default_and_explicit_overrides(
    cpu, memory
):
    env = {"GPUSTACK_NON_MODEL_WORKLOAD": "true"}
    if cpu is not None:
        env["GPUSTACK_MODEL_CPU_CLAIM"] = str(cpu)
    if memory is not None:
        env["GPUSTACK_MODEL_RAM_CLAIM"] = str(memory)
    model = _model(backend="Custom", env=env)

    resources = role_container_resources(model, None)

    assert resources.cpu == cpu
    assert resources.memory == (memory if memory is not None else 2 * 1024**3)


@pytest.mark.parametrize(
    "declared", [None, RoleResources(cpu=1.5), RoleResources(memory=4 * 1024**3)]
)
def test_router_resources_keep_declared_values_and_default_floor(declared):
    model = _model(roles=[RoleSpec(name="router", resources=declared)])

    resources = role_container_resources(model, "router")

    assert resources.cpu == (
        declared.cpu if declared and declared.cpu is not None else ROUTER_DEFAULT_CPU
    )
    assert resources.memory == (
        declared.memory
        if declared and declared.memory is not None
        else ROUTER_DEFAULT_MEMORY
    )


@pytest.mark.parametrize("version", [None, "nightly", "0.23.0-custom", "26.0.0"])
def test_engine_version_does_not_interpret_independent_backend_keys(version):
    from gpustack.schemas.models import get_engine_version

    model = _model(backend="vendor-vllm", backend_version=version)
    assert get_engine_version(model) is None
    assert model.backend_version == version


@pytest.mark.parametrize("backend", [None, BackendEnum.VLLM, BackendEnum.SGLANG])
@pytest.mark.parametrize("version", [None, "0.20.0", "0.20.0-custom"])
def test_engine_version_preserves_builtin_versions(backend, version):
    from gpustack.schemas.models import get_engine_version

    assert (
        get_engine_version(_model(backend=backend, backend_version=version)) == version
    )


@pytest.mark.parametrize(
    "role,expected",
    [
        (RoleSpec(name="decode"), "0.23.0"),
        (RoleSpec(name="decode", backend=BackendEnum.SGLANG), None),
        (
            RoleSpec(name="decode", backend="vendor-vllm", backend_version="26.0.0"),
            None,
        ),
        (RoleSpec(name="decode", backend_version="0.24.0"), "0.24.0"),
    ],
)
def test_engine_version_respects_role_backend_ownership(role, expected):
    from gpustack.schemas.models import get_engine_version

    model = _model(backend_version="0.23.0", roles=[role])
    assert get_engine_version(model, role) == expected
    assert get_engine_version(role_effective_model(model, "decode")) == expected

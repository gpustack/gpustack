from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gpustack_runtime.deployer import ContainerMountModeEnum, ContainerMountVolume

from gpustack.schemas.clusters import Cluster, ClusterProvider
from gpustack.schemas.models import (
    DisaggregationSpec,
    Model,
    ModelCreate,
    PDModeEnum,
    RoleNameEnum,
    RoleSpec,
    SourceEnum,
    VolumeMount,
    VolumeMountTypeEnum,
    role_effective_model,
)
from gpustack.server.controllers import model_spec_digest
from gpustack.server.model_revisions import deployment_spec
from gpustack.validation.volume_mounts import validate_deployment_volume_mounts
from gpustack.worker.backends.base import InferenceServer


def _make_cluster(
    *,
    cluster_id: int = 1,
    provider: ClusterProvider = ClusterProvider.Docker,
) -> Cluster:
    return Cluster(
        id=cluster_id,
        name=f"cluster-{cluster_id}",
        provider=provider,
    )


def _make_model(
    *,
    cluster_id: int = 1,
    volume_mounts=None,
    roles=None,
) -> Model:
    return Model(
        id=1,
        name="demo",
        cluster_id=cluster_id,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/repo",
        volume_mounts=volume_mounts,
        roles=roles,
    )


class TestVolumeMountSchema:
    @pytest.mark.parametrize(
        "mount_path",
        [
            "/",
            "/proc",
            "/proc/sys",
            "/sys",
            "/dev/shm",
            "/gpustack",
            "/gpustack/supervisor.py",
            "/var/lib",
            "/var/lib/gpustack",
            "/var/lib/gpustack/cache",
        ],
    )
    def test_rejects_reserved_container_targets(self, mount_path):
        with pytest.raises(ValueError, match="reserved"):
            VolumeMount(host_path="/mnt/data", mount_path=mount_path)

    def test_pvc_sub_path_allows_dot_prefixed_names_and_rejects_traversal(self):
        vm1 = VolumeMount(
            type=VolumeMountTypeEnum.PVC,
            claim_name="shared-pvc",
            sub_path="..hidden/data",
            mount_path="/data",
        )
        assert vm1.sub_path == "..hidden/data"

        vm2 = VolumeMount(
            type=VolumeMountTypeEnum.PVC,
            claim_name="shared-pvc",
            sub_path="./..data",
            mount_path="/data",
        )
        assert vm2.sub_path == "..data"

        for bad in ("..", "../escape", "a/../b", "/abs/path"):
            with pytest.raises(ValueError):
                VolumeMount(
                    type=VolumeMountTypeEnum.PVC,
                    claim_name="shared-pvc",
                    sub_path=bad,
                    mount_path="/data",
                )

    def test_host_path_defaults_and_normalization(self):
        vm = VolumeMount(host_path="/mnt/models/", mount_path="/models//weights/")
        assert vm.type == VolumeMountTypeEnum.HOST_PATH
        assert vm.host_path == "/mnt/models"
        assert vm.mount_path == "/models/weights"
        assert vm.read_only is False
        assert vm.claim_name is None
        assert vm.sub_path is None

    def test_pvc_with_sub_path(self):
        vm = VolumeMount(
            type=VolumeMountTypeEnum.PVC,
            claim_name="shared-videos",
            sub_path="wan2.1/out/",
            mount_path="/output",
            read_only=True,
        )
        assert vm.claim_name == "shared-videos"
        assert vm.sub_path == "wan2.1/out"
        assert vm.mount_path == "/output"
        assert vm.read_only is True

    def test_pvc_blank_sub_path_normalized_to_none(self):
        vm = VolumeMount(
            type=VolumeMountTypeEnum.PVC,
            claim_name="shared-videos",
            sub_path="   ",
            mount_path="/output",
        )
        assert vm.sub_path is None

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            (
                {"mount_path": "/output"},
                "host_path is required",
            ),
            (
                {"host_path": "relative/path", "mount_path": "/output"},
                "absolute path",
            ),
            (
                {"host_path": "/data/../etc", "mount_path": "/output"},
                "'..' path segments",
            ),
            (
                {"host_path": "/data", "mount_path": "relative/target"},
                "absolute path",
            ),
            (
                {"host_path": "/", "mount_path": "/output"},
                "Host path '/' is not allowed",
            ),
            (
                {"host_path": "/data", "mount_path": "/"},
                "is reserved",
            ),
            (
                {"host_path": "/data", "mount_path": "/var/lib"},
                "is reserved",
            ),
            (
                {"host_path": "/data", "mount_path": "/var/lib/gpustack/cache"},
                "is reserved",
            ),
            (
                {
                    "host_path": "/data",
                    "claim_name": "pvc-1",
                    "mount_path": "/output",
                },
                "claim_name is not allowed",
            ),
            (
                {
                    "host_path": "/data",
                    "sub_path": "sub",
                    "mount_path": "/output",
                },
                "sub_path is not allowed",
            ),
            (
                {
                    "type": "pvc",
                    "mount_path": "/output",
                },
                "claim_name is required",
            ),
            (
                {
                    "type": "pvc",
                    "claim_name": "Invalid_PVC",
                    "mount_path": "/output",
                },
                "Invalid claim_name",
            ),
            (
                {
                    "type": "pvc",
                    "claim_name": "store..data",
                    "mount_path": "/output",
                },
                "Invalid claim_name",
            ),
            (
                {
                    "type": "pvc",
                    "claim_name": "store.-data",
                    "mount_path": "/output",
                },
                "Invalid claim_name",
            ),
            (
                {
                    "type": "pvc",
                    "claim_name": "data-.store",
                    "mount_path": "/output",
                },
                "Invalid claim_name",
            ),
            (
                {
                    "type": "pvc",
                    "claim_name": "valid-pvc",
                    "host_path": "/data",
                    "mount_path": "/output",
                },
                "host_path is not allowed",
            ),
            (
                {
                    "type": "pvc",
                    "claim_name": "valid-pvc",
                    "sub_path": "/abs/sub",
                    "mount_path": "/output",
                },
                "relative path",
            ),
            (
                {
                    "type": "pvc",
                    "claim_name": "valid-pvc",
                    "sub_path": "a/../b",
                    "mount_path": "/output",
                },
                "'..' path segments",
            ),
        ],
    )
    def test_invalid_volume_mount_rejected(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            VolumeMount(**kwargs)


class TestDeploymentVolumeMountValidation:
    def test_allows_host_path_on_docker_and_k8s_and_pvc_on_k8s(self):
        host_model = _make_model(
            volume_mounts=[
                VolumeMount(host_path="/mnt/models", mount_path="/models"),
                VolumeMount(
                    host_path="/etc/ssl/certs", mount_path="/certs", read_only=True
                ),
            ]
        )
        validate_deployment_volume_mounts(
            host_model, cluster=_make_cluster(provider=ClusterProvider.Docker)
        )
        validate_deployment_volume_mounts(
            host_model, cluster=_make_cluster(provider=ClusterProvider.Kubernetes)
        )

        pvc_model = _make_model(
            volume_mounts=[
                VolumeMount(
                    type=VolumeMountTypeEnum.PVC,
                    claim_name="shared-videos",
                    sub_path="run1",
                    mount_path="/output",
                )
            ]
        )
        validate_deployment_volume_mounts(
            pvc_model, cluster=_make_cluster(provider=ClusterProvider.Kubernetes)
        )

    def test_rejects_pvc_on_docker_cluster_and_missing_cluster(self):
        pvc_model = _make_model(
            volume_mounts=[
                VolumeMount(
                    type=VolumeMountTypeEnum.PVC,
                    claim_name="videos-pvc",
                    mount_path="/output",
                )
            ]
        )
        with pytest.raises(ValueError, match="only supported on Kubernetes clusters"):
            validate_deployment_volume_mounts(
                pvc_model, cluster=_make_cluster(provider=ClusterProvider.Docker)
            )
        with pytest.raises(ValueError, match="valid target cluster is required"):
            validate_deployment_volume_mounts(
                pvc_model, cluster=None, require_cluster=True
            )

    def test_rejects_duplicate_mount_paths_and_allows_nested_targets(self):
        dup_model = _make_model(
            volume_mounts=[
                VolumeMount(host_path="/data/a", mount_path="/output"),
                VolumeMount(host_path="/data/b", mount_path="/output/"),
            ]
        )
        with pytest.raises(ValueError, match="Duplicate volume mount_path '/output'"):
            validate_deployment_volume_mounts(dup_model, cluster=_make_cluster())

        nested_model = _make_model(
            volume_mounts=[
                VolumeMount(host_path="/data/ro", mount_path="/data", read_only=True),
                VolumeMount(host_path="/data/rw", mount_path="/data/output"),
            ]
        )
        validate_deployment_volume_mounts(nested_model, cluster=_make_cluster())

    def test_rejects_mounts_on_kv_conductor_and_plan_resolved_isolated_router(self):
        cluster = _make_cluster()

        kv_model = _make_model(
            roles=[
                RoleSpec(
                    name=RoleNameEnum.KV_CONDUCTOR,
                    volume_mounts=[
                        VolumeMount(host_path="/mnt/data", mount_path="/data")
                    ],
                )
            ]
        )
        with pytest.raises(ValueError, match="isolated container"):
            validate_deployment_volume_mounts(kv_model, cluster=cluster)

        # Resolved execution plan with role_catalog sgl-router runs isolated -> rejected.
        isolated_plan = {
            "mode_spec": {"router": {"protocol": "same_dispatch", "adapter": None}},
            "roles": {
                "router": {
                    "backend": "sgl-router",
                    "image_source": "role_catalog",
                }
            },
        }
        sglang_router_model = Model(
            id=2,
            name="pd-sglang",
            cluster_id=1,
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="org/repo",
            disaggregation=DisaggregationSpec(mode=PDModeEnum.SGLANG_MOONCAKE),
            roles=[
                RoleSpec(
                    name=RoleNameEnum.ROUTER,
                    backend="SGLang Router",
                    volume_mounts=[
                        VolumeMount(host_path="/mnt/data", mount_path="/data")
                    ],
                )
            ],
        )
        with pytest.raises(ValueError, match="isolated container"):
            validate_deployment_volume_mounts(
                sglang_router_model, cluster=cluster, pd_plan=isolated_plan
            )

        # Engine-sourced sgl-router is not isolated -> allowed.
        engine_router_plan = {
            "mode_spec": {"router": {"protocol": "same_dispatch", "adapter": None}},
            "roles": {
                "router": {
                    "backend": "sgl-router",
                    "image_source": "engine",
                }
            },
        }
        engine_router_model = Model(
            id=3,
            name="pd-sglang-engine",
            cluster_id=1,
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="org/repo",
            disaggregation=DisaggregationSpec(mode=PDModeEnum.SGLANG_MOONCAKE),
            roles=[
                RoleSpec(
                    name=RoleNameEnum.ROUTER,
                    backend="sgl-router",
                    volume_mounts=[
                        VolumeMount(host_path="/mnt/router-cfg", mount_path="/cfg")
                    ],
                )
            ],
        )
        validate_deployment_volume_mounts(
            engine_router_model, cluster=cluster, pd_plan=engine_router_plan
        )

        # Motor router runs via MotorServer without configured mounts -> rejected.
        motor_plan = {
            "mode_spec": {
                "router": {"protocol": "same_dispatch", "adapter": "motor_v1"}
            },
            "roles": {
                "router": {
                    "backend": "MindIE-Motor",
                    "image_source": "role_catalog",
                }
            },
        }
        motor_router_model = Model(
            id=5,
            name="pd-motor",
            cluster_id=1,
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="org/repo",
            disaggregation=DisaggregationSpec(mode=PDModeEnum.VLLM_ASCEND_MOONCAKE),
            roles=[
                RoleSpec(
                    name=RoleNameEnum.ROUTER,
                    backend="MindIE-Motor",
                    volume_mounts=[
                        VolumeMount(host_path="/mnt/motor-cfg", mount_path="/cfg")
                    ],
                )
            ],
        )
        with pytest.raises(ValueError, match="isolated container"):
            validate_deployment_volume_mounts(
                motor_router_model, cluster=cluster, pd_plan=motor_plan
            )
        with pytest.raises(ValueError, match="isolated container"):
            validate_deployment_volume_mounts(motor_router_model, cluster=cluster)

        # User-provided custom PD router is allowed to declare mounts.
        custom_router_model = Model(
            id=4,
            name="pd-custom",
            cluster_id=1,
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="org/repo",
            disaggregation=DisaggregationSpec(mode=PDModeEnum.CUSTOM),
            roles=[
                RoleSpec(
                    name=RoleNameEnum.ROUTER,
                    image_name="my-org/custom-router:v1",
                    volume_mounts=[
                        VolumeMount(host_path="/mnt/router-cfg", mount_path="/cfg")
                    ],
                )
            ],
        )
        validate_deployment_volume_mounts(custom_router_model, cluster=cluster)

    @pytest.mark.parametrize(
        "mount_path",
        ["/etc/hccn.conf", "/etc", "/etc/hccn.conf/nested"],
    )
    def test_rejects_pd_recipe_host_file_collisions_at_server_validation(
        self, mount_path
    ):
        ascend_plan = {
            "mode_spec": {
                "roles": {
                    "prefill": {"host_files": ["/etc/hccn.conf"]},
                    "decode": {"host_files": ["/etc/hccn.conf"]},
                }
            },
            "roles": {},
        }
        model = _make_model(
            volume_mounts=[
                VolumeMount(
                    host_path="/mnt/custom", mount_path=mount_path, read_only=True
                )
            ],
            roles=[
                RoleSpec(name=RoleNameEnum.PREFILL, replicas=1),
                RoleSpec(name=RoleNameEnum.DECODE, replicas=1),
            ],
        )
        with pytest.raises(
            ValueError, match="conflicts with required PD recipe host file"
        ):
            validate_deployment_volume_mounts(
                model, cluster=_make_cluster(), pd_plan=ascend_plan
            )

        # If every role with host_files overrides volume_mounts=[], no collision occurs.
        cleared_model = _make_model(
            volume_mounts=[
                VolumeMount(
                    host_path="/mnt/custom", mount_path=mount_path, read_only=True
                )
            ],
            roles=[
                RoleSpec(name=RoleNameEnum.PREFILL, replicas=1, volume_mounts=[]),
                RoleSpec(name=RoleNameEnum.DECODE, replicas=1, volume_mounts=[]),
            ],
        )
        validate_deployment_volume_mounts(
            cleared_model, cluster=_make_cluster(), pd_plan=ascend_plan
        )

    @pytest.mark.parametrize(
        "mount_path",
        ["/etc/hccn.conf", "/etc", "/etc/hccn.conf/nested"],
    )
    def test_rejects_legacy_pd_ascend_host_file_collisions_without_pd_plan(
        self, mount_path
    ):
        legacy_ascend_model = Model(
            id=6,
            name="pd-ascend-legacy",
            cluster_id=1,
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="org/repo",
            disaggregation=DisaggregationSpec(mode=PDModeEnum.VLLM_ASCEND_MOONCAKE),
            volume_mounts=[
                VolumeMount(
                    host_path="/mnt/custom", mount_path=mount_path, read_only=True
                )
            ],
            roles=[
                RoleSpec(name=RoleNameEnum.PREFILL, replicas=1),
                RoleSpec(name=RoleNameEnum.DECODE, replicas=1),
            ],
        )
        with pytest.raises(
            ValueError, match="conflicts with required PD recipe host file"
        ):
            validate_deployment_volume_mounts(
                legacy_ascend_model, cluster=_make_cluster(), pd_plan=None
            )

    def test_apply_pd_resolution_volume_mount_validation_blocks_signing(self):
        from gpustack.schemas.pd_mode_resolution import PDDeploymentResolution
        from gpustack.server.pd.mode_resolver import resolution_can_commit
        from gpustack.validation.volume_mounts import (
            apply_pd_resolution_volume_mount_validation,
        )

        ascend_plan = {
            "mode_spec": {
                "roles": {
                    "prefill": {"host_files": ["/etc/hccn.conf"]},
                }
            },
            "roles": {},
        }
        deployment = ModelCreate(
            name="pd-ascend",
            backend="MindIE",
            cluster_id=1,
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="org/repo",
            volume_mounts=[
                VolumeMount(host_path="/etc/hccn.conf", mount_path="/etc/hccn.conf")
            ],
            roles=[RoleSpec(name=RoleNameEnum.PREFILL, replicas=1)],
        )
        resolution = SimpleNamespace(
            status="satisfied",
            plan=ascend_plan,
            reasons=[],
            can_commit=False,
        )
        apply_pd_resolution_volume_mount_validation(
            resolution, deployment, cluster=_make_cluster(), require_cluster=True
        )
        assert resolution.status == "mismatch"
        assert resolution.plan is None
        assert resolution.reasons[0].code == "invalid_volume_mounts"
        assert not resolution_can_commit(
            PDDeploymentResolution(
                mode="vllm-ascend-mooncake",
                status=resolution.status,
                reasons=resolution.reasons,
            )
        )


class TestRoleProjectionDigestRevisionsAndWorkerMounts:
    def test_role_effective_model_inheritance_and_override(self):
        base_mount = VolumeMount(host_path="/mnt/base", mount_path="/base")
        decode_mount = VolumeMount(host_path="/mnt/decode", mount_path="/decode")
        model = _make_model(
            volume_mounts=[base_mount],
            roles=[
                RoleSpec(name="prefill"),
                RoleSpec(name="decode", volume_mounts=[decode_mount]),
                RoleSpec(name="router", volume_mounts=[]),
            ],
        )

        assert role_effective_model(model, "prefill").volume_mounts == [base_mount]
        assert role_effective_model(model, "decode").volume_mounts == [decode_mount]
        assert role_effective_model(model, "router").volume_mounts == []

    @pytest.mark.asyncio
    async def test_model_spec_digest_upgrade_compatibility(self):
        m_none = _make_model(volume_mounts=None)
        m_empty = _make_model(volume_mounts=[])
        m_with = _make_model(
            volume_mounts=[VolumeMount(host_path="/mnt/out", mount_path="/out")]
        )

        d_none = await model_spec_digest(SimpleNamespace(info={}), m_none)
        d_empty = await model_spec_digest(SimpleNamespace(info={}), m_empty)
        d_with = await model_spec_digest(SimpleNamespace(info={}), m_with)

        assert d_none == d_empty
        assert d_with != d_none

    def test_deployment_spec_preserves_role_empty_override(self):
        model = ModelCreate(
            name="pd-demo",
            backend="vLLM",
            cluster_id=1,
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="org/repo",
            volume_mounts=[],
            roles=[
                RoleSpec(name="prefill"),
                RoleSpec(name="decode", volume_mounts=[]),
            ],
        )
        spec = deployment_spec(model)
        assert spec["volume_mounts"] is None
        assert spec["roles"][0]["volume_mounts"] is None
        assert spec["roles"][1]["volume_mounts"] == []

    def test_worker_get_configured_mounts(self, monkeypatch):
        class _StubServer(InferenceServer):
            def start(self):
                pass

        monkeypatch.setattr(
            "gpustack.worker.backends.base.runtime_envs."
            "GPUSTACK_RUNTIME_DEPLOY_MIRRORED_DEPLOYMENT",
            True,
        )
        server = object.__new__(_StubServer)
        server._model = _make_model(
            volume_mounts=[
                VolumeMount(
                    host_path="/host/weights",
                    mount_path="/models",
                    read_only=True,
                ),
                VolumeMount(
                    type=VolumeMountTypeEnum.PVC,
                    claim_name="videos-pvc",
                    sub_path="wan/out",
                    mount_path="/output",
                    read_only=False,
                ),
            ]
        )
        server._model_path = "/models/config.json"
        server._pd_injection = MagicMock(return_value=None)

        mounts = server._get_configured_mounts()
        assert len(mounts) == 2

        assert mounts[0].volume == ContainerMountVolume(host_path="/host/weights")
        assert mounts[0].host_path == "/host/weights"
        assert mounts[0].path == "/models"
        assert mounts[0].mode == ContainerMountModeEnum.ROX
        assert mounts[0].claim_name is None

        assert mounts[1].volume == ContainerMountVolume(claim_name="videos-pvc")
        assert mounts[1].claim_name == "videos-pvc"
        assert mounts[1].subpath == "wan/out"
        assert mounts[1].path == "/output"
        assert mounts[1].mode == ContainerMountModeEnum.RWX
        assert mounts[1].host_path is None

    @pytest.mark.parametrize(
        "mount_path",
        [
            "/etc/hccn.conf",
            "/etc",
            "/etc/hccn.conf/nested",
        ],
    )
    def test_worker_get_configured_mounts_rejects_pd_host_file_collision(
        self, monkeypatch, mount_path
    ):
        class _StubServer(InferenceServer):
            def start(self):
                pass

        monkeypatch.setattr(
            "gpustack.worker.backends.base.runtime_envs."
            "GPUSTACK_RUNTIME_DEPLOY_MIRRORED_DEPLOYMENT",
            True,
        )
        server = object.__new__(_StubServer)
        server._model = _make_model(
            volume_mounts=[VolumeMount(host_path="/host/custom", mount_path=mount_path)]
        )
        server._model_path = None
        server._pd_injection = MagicMock(
            return_value=SimpleNamespace(
                host_mounts=[],
                host_files=["/etc/hccn.conf"],
            )
        )

        with pytest.raises(
            ValueError, match="conflicts with required PD recipe host file"
        ):
            server._get_configured_mounts()

    @pytest.mark.parametrize(
        "mirrored,backend_parameters,expect_chat_templates_mount",
        [
            (
                False,
                [
                    "--chat-template=/var/lib/gpustack/chat_templates/qwen3_reranker.jinja"
                ],
                True,
            ),
            (
                True,
                [
                    "--chat-template=/var/lib/gpustack/chat_templates/qwen3_reranker.jinja"
                ],
                False,
            ),
            (
                False,
                ["--max-model-len=8192"],
                False,
            ),
        ],
    )
    def test_worker_get_configured_mounts_chat_templates(
        self,
        monkeypatch,
        mirrored,
        backend_parameters,
        expect_chat_templates_mount,
    ):
        class _StubServer(InferenceServer):
            def start(self):
                pass

        monkeypatch.setattr(
            "gpustack.worker.backends.base.runtime_envs."
            "GPUSTACK_RUNTIME_DEPLOY_MIRRORED_DEPLOYMENT",
            mirrored,
        )
        server = object.__new__(_StubServer)
        server._config = SimpleNamespace(data_dir="/var/lib/gpustack")
        model = _make_model()
        model.backend_parameters = backend_parameters
        server._model = model
        server._model_path = None
        server._pd_injection = MagicMock(return_value=None)

        mounts = server._get_configured_mounts()
        if expect_chat_templates_mount:
            assert len(mounts) == 1
            assert mounts[0].path == "/var/lib/gpustack/chat_templates"
            assert mounts[0].mode == ContainerMountModeEnum.ROX
        else:
            assert mounts == []

    @pytest.mark.asyncio
    async def test_system_worker_update_preserves_admin_volume_mounts(
        self, monkeypatch
    ):
        from unittest.mock import AsyncMock

        from gpustack.api.exceptions import ForbiddenException
        from gpustack.routes.models import save_model_update
        from gpustack.schemas.models import ModelUpdate
        from gpustack.schemas.users import PrincipalType

        stored = Model(
            id=10,
            name="demo",
            cluster_id=1,
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="org/repo",
            backend="vLLM",
            backend_version=None,
            volume_mounts=[],
            meta={"existing": True, "n_ctx": 4096, "n_slot": 2},
        )
        stored.pd_revision_state = None

        stale_payload = ModelUpdate(
            name=stored.name,
            cluster_id=1,
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="org/repo",
            backend="vLLM",
            backend_version="0.9.1",
            volume_mounts=[VolumeMount(host_path="/host/old", mount_path="/old")],
            meta={"detected": "ok", "max_model_len": 8192},
        )

        captured = {}

        async def _fake_update(self, model_obj, data, auto_commit=True):
            captured.clear()
            captured.update(data)
            for k, v in data.items():
                setattr(model_obj, k, v)
            return model_obj

        monkeypatch.setattr("gpustack.routes.models.ModelService.update", _fake_update)
        monkeypatch.setattr(
            "gpustack.routes.models.ModelInstance.all_by_fields",
            AsyncMock(
                return_value=[SimpleNamespace(worker_id=7, distributed_servers=None)]
            ),
        )
        session = SimpleNamespace(
            bind=SimpleNamespace(dialect=SimpleNamespace(name="postgresql")),
            commit=AsyncMock(),
            rollback=AsyncMock(),
        )
        worker_user = SimpleNamespace(
            id=99,
            kind=PrincipalType.SYSTEM,
            worker=SimpleNamespace(id=7, cluster_id=1),
        )
        ctx = SimpleNamespace(user=worker_user)

        result = await save_model_update(session, ctx, stored, stale_payload)
        assert result.volume_mounts == []
        assert "volume_mounts" not in captured
        assert captured["backend_version"] == "0.9.1"
        assert captured["meta"] == {
            "existing": True,
            "detected": "ok",
            "max_model_len": 8192,
        }
        session.commit.assert_awaited_once()

        # Stale worker from a previous backend (vLLM or implicit default None)
        # must not backfill version or overwrite meta on SGLang (and vice versa).
        switched_backend = Model(
            id=11,
            name="switched",
            cluster_id=1,
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="org/repo",
            backend="SGLang",
            backend_version=None,
            meta={"max_model_len": 32768},
        )
        switched_backend.pd_revision_state = None
        captured.clear()
        await save_model_update(session, ctx, switched_backend, stale_payload)
        assert captured == {}
        assert switched_backend.backend_version is None
        assert switched_backend.meta == {"max_model_len": 32768}

        default_vllm_payload = ModelUpdate(
            name=stored.name,
            cluster_id=1,
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="org/repo",
            backend=None,
            backend_version="0.12.0",
            meta={"max_model_len": 4096},
        )
        captured.clear()
        await save_model_update(session, ctx, switched_backend, default_vllm_payload)
        assert captured == {}
        assert switched_backend.backend_version is None
        assert switched_backend.meta == {"max_model_len": 32768}

        default_vllm_model = Model(
            id=13,
            name="default-vllm",
            cluster_id=1,
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="org/repo",
            backend=None,
            backend_version=None,
            meta={"max_model_len": 32768},
        )
        default_vllm_model.pd_revision_state = None
        sglang_payload = ModelUpdate(
            name=default_vllm_model.name,
            cluster_id=1,
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="org/repo",
            backend="SGLang",
            backend_version="0.5.0",
            meta={"max_model_len": 4096},
        )
        captured.clear()
        await save_model_update(session, ctx, default_vllm_model, sglang_payload)
        assert captured == {}
        assert default_vllm_model.backend_version is None
        assert default_vllm_model.meta == {"max_model_len": 32768}

        # Explicit image_name deployments must not be backfilled with backend_version.
        pinned_image = Model(
            id=12,
            name="pinned-img",
            cluster_id=1,
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="org/repo",
            backend="vLLM",
            image_name="vllm/vllm-openai:v0.12.0",
            backend_version=None,
            meta={},
        )
        pinned_image.pd_revision_state = None
        captured.clear()
        await save_model_update(session, ctx, pinned_image, stale_payload)
        assert "backend_version" not in captured
        assert pinned_image.backend_version is None

        # Worker from a different cluster or unbound SYSTEM principal is rejected.
        wrong_ctx = SimpleNamespace(
            user=SimpleNamespace(
                id=100,
                kind=PrincipalType.SYSTEM,
                worker=SimpleNamespace(id=8, cluster_id=2),
            )
        )
        with pytest.raises(ForbiddenException):
            await save_model_update(session, wrong_ctx, stored, stale_payload)

        unbound_ctx = SimpleNamespace(
            user=SimpleNamespace(
                id=101,
                name="other-system",
                kind=PrincipalType.SYSTEM,
                worker=None,
            )
        )
        with pytest.raises(ForbiddenException):
            await save_model_update(session, unbound_ctx, stored, stale_payload)

        # Legacy server-token worker principal (id=None, system-worker-*) stays
        # compatible while still restricted to runtime metadata fields.
        from gpustack.api.auth import SYSTEM_WORKER_USER_PREFIX

        legacy_model = Model(
            id=14,
            name="legacy-worker-target",
            cluster_id=1,
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="org/repo",
            backend="vLLM",
            backend_version=None,
            volume_mounts=[],
            meta={"existing": True},
        )
        legacy_model.pd_revision_state = None
        legacy_ctx = SimpleNamespace(
            user=SimpleNamespace(
                id=None,
                name=f"{SYSTEM_WORKER_USER_PREFIX}legacy",
                kind=PrincipalType.SYSTEM,
                worker=None,
            )
        )
        captured.clear()
        legacy_result = await save_model_update(
            session, legacy_ctx, legacy_model, stale_payload
        )
        assert legacy_result.volume_mounts == []
        assert "volume_mounts" not in captured
        assert captured["backend_version"] == "0.9.1"

    def test_execution_spec_treats_missing_and_none_volume_mounts_equivalently(self):
        from gpustack.server.model_revisions import execution_spec

        legacy_snapshot = {
            "backend": "vLLM",
            "roles": [
                {"name": "prefill", "replicas": 1},
                {"name": "decode", "replicas": 1},
            ],
        }
        new_snapshot = {
            "backend": "vLLM",
            "volume_mounts": None,
            "roles": [
                {"name": "prefill", "replicas": 2, "volume_mounts": None},
                {"name": "decode", "replicas": 1, "volume_mounts": None},
            ],
        }
        assert execution_spec(legacy_snapshot) == execution_spec(new_snapshot)

        # Explicit empty role override [] remains distinct from inheritance (None).
        override_empty_snapshot = {
            "backend": "vLLM",
            "volume_mounts": None,
            "roles": [
                {"name": "prefill", "replicas": 2, "volume_mounts": []},
                {"name": "decode", "replicas": 1, "volume_mounts": None},
            ],
        }
        assert execution_spec(override_empty_snapshot) != execution_spec(
            legacy_snapshot
        )

    def test_rollback_to_legacy_snapshot_clears_live_mounts_and_avoids_false_role_diff(
        self,
    ):
        from gpustack.schemas.model_revisions import ModelRevision
        from gpustack.server.model_revisions import (
            build_rollback_preview,
            deployment_spec,
            rollback_spec,
        )

        # Case 1: Live deployment has /output with prefill overridden to [].
        # Rolling back to a legacy snapshot (no volume_mounts field) must clear
        # deployment volume_mounts to None so prefill does not inherit /output.
        live_with_mounts = _make_model(
            volume_mounts=[VolumeMount(host_path="/srv/results", mount_path="/output")],
            roles=[
                RoleSpec(name=RoleNameEnum.PREFILL, replicas=1, volume_mounts=[]),
                RoleSpec(name=RoleNameEnum.DECODE, replicas=1),
            ],
        )
        current = deployment_spec(live_with_mounts)
        legacy_target_spec = {k: v for k, v in current.items() if k != "volume_mounts"}
        legacy_target_spec["roles"] = [
            {k: v for k, v in role.items() if k != "volume_mounts"}
            for role in current["roles"]
        ]
        rolled = rollback_spec(current, legacy_target_spec)
        assert rolled["volume_mounts"] is None
        assert all(role["volume_mounts"] is None for role in rolled["roles"])

        # Case 2: Live deployment has no mounts; previewing rollback to an
        # identical legacy snapshot (missing volume_mounts keys) reports no diff.
        live_without_mounts = _make_model(
            volume_mounts=None,
            roles=[
                RoleSpec(name=RoleNameEnum.PREFILL, replicas=1),
                RoleSpec(name=RoleNameEnum.DECODE, replicas=1),
            ],
        )
        current_clean = deployment_spec(live_without_mounts)
        legacy_clean_spec = {
            k: v for k, v in current_clean.items() if k != "volume_mounts"
        }
        legacy_clean_spec["roles"] = [
            {k: v for k, v in role.items() if k != "volume_mounts"}
            for role in current_clean["roles"]
        ]
        latest_rev = ModelRevision(
            model_id=1, revision=2, spec=current_clean, plan=None
        )
        target_rev = ModelRevision(
            model_id=1, revision=1, spec=legacy_clean_spec, plan=None
        )
        preview = build_rollback_preview(
            live_without_mounts, latest_rev, target_rev, status=None
        )
        assert preview.changed is False
        assert preview.changes == []

    @pytest.mark.asyncio
    async def test_import_revalidates_volume_mounts_against_confirmed_pd_plan(
        self, monkeypatch
    ):
        from unittest.mock import AsyncMock

        from gpustack.api.exceptions import BadRequestException
        from gpustack.routes.models import _revalidate_imported_volume_mounts

        entry = ModelCreate(
            name="pd-import",
            backend="SGLang",
            cluster_id=1,
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="org/repo",
            disaggregation=DisaggregationSpec(mode=PDModeEnum.SGLANG_MOONCAKE),
            roles=[
                RoleSpec(
                    name=RoleNameEnum.ROUTER,
                    backend="SGLang Router",
                    volume_mounts=[
                        VolumeMount(host_path="/mnt/data", mount_path="/data")
                    ],
                )
            ],
        )
        confirmed_plan = {
            "mode_spec": {"router": {"protocol": "same_dispatch", "adapter": None}},
            "roles": {
                "router": {
                    "backend": "sgl-router",
                    "image_source": "role_catalog",
                }
            },
        }
        monkeypatch.setattr(
            "gpustack.routes.models.Cluster.one_by_id",
            AsyncMock(return_value=_make_cluster()),
        )
        with pytest.raises(BadRequestException) as exc_info:
            await _revalidate_imported_volume_mounts(
                SimpleNamespace(), entry, confirmed_plan
            )
        assert "isolated container" in exc_info.value.message

    def test_project_pd_execution_model_does_not_leak_live_mounts_into_old_snapshot(
        self,
    ):
        from gpustack.schemas.model_revisions import PDExecutionConfig
        from gpustack.schemas.models import ModelPublic
        from gpustack.worker.pd_execution import project_pd_execution_model

        old_spec = {
            "id": 20,
            "name": "pd-legacy",
            "source": "local_path",
            "local_path": "/model",
            "created_at": "2026-11-01T00:00:00Z",
            "updated_at": "2026-11-01T00:00:00Z",
            "disaggregation": {"mode": "custom", "topology": "pd"},
            "roles": [{"name": "prefill"}, {"name": "decode"}, {"name": "router"}],
        }
        live_model = ModelPublic.model_validate(
            {
                **old_spec,
                "volume_mounts": [
                    {"type": "host_path", "host_path": "/mnt/new", "mount_path": "/new"}
                ],
            }
        )
        projected = project_pd_execution_model(
            live_model,
            PDExecutionConfig(
                revision=1,
                spec=old_spec,
                plan={
                    "mode": "custom",
                    "topology": "pd",
                    "router": "Custom",
                    "recipe_revision": 1,
                    "catalog_digest": "test",
                    "mode_spec": {"name": "custom", "roles": {}},
                    "roles": {
                        name: {
                            "backend": "vLLM",
                            "image_name": "example/engine:1",
                            "command_source": "backend_version",
                        }
                        for name in ("prefill", "decode", "router")
                    },
                },
            ),
        )
        assert projected.volume_mounts is None

"""Model operation helpers for E2E testing."""

import hashlib
import logging
from typing import Dict, List, Optional

from .backends import parse_gpu_types, platform_for_gpu_type
from .client import GPUStackClient
from .config import (
    E2EConfig,
    MODEL_SOURCES,
    MODEL_SOURCE_HUGGINGFACE,
    MODEL_SOURCE_MODEL_SCOPE,
)
from .wait import wait_for_model_ready, wait_for_model_deleted, wait_for_model_stopped

logger = logging.getLogger(__name__)

# Create-model payload field carrying the repository ID, per model source.
SOURCE_REPO_ID_FIELDS = {
    MODEL_SOURCE_HUGGINGFACE: "huggingface_repo_id",
    MODEL_SOURCE_MODEL_SCOPE: "model_scope_model_id",
}

# Create-model payload field carrying a single model file, per model source.
SOURCE_FILE_FIELDS = {
    MODEL_SOURCE_HUGGINGFACE: "huggingface_filename",
    MODEL_SOURCE_MODEL_SCOPE: "model_scope_file_path",
}


def model_source_fields(source: str, repo_id: str, filename: str = None) -> dict:
    """Create-model payload fields for a model source and repository.

    Args:
        source: Model source (huggingface or model_scope).
        repo_id: Repository ID on that source.
        filename: Single model file within the repository (for GGUF models).

    Returns:
        Payload fields, e.g. {"source": "huggingface",
        "huggingface_repo_id": "Qwen/Qwen3-0.6B"}.
    """
    if source not in MODEL_SOURCES:
        raise ValueError(
            f"Unsupported model source: {source} "
            f"(expected one of: {', '.join(MODEL_SOURCES)})"
        )
    fields = {"source": source, SOURCE_REPO_ID_FIELDS[source]: repo_id}
    if filename:
        fields[SOURCE_FILE_FIELDS[source]] = filename
    return fields


# A Kubernetes label may not exceed 63 characters, and the server derives
# each instance name from the model name plus a five-character suffix
# (e.g. "-ngzm1"), so the deployment name itself must stay within 57.
_INSTANCE_LABEL_BUDGET = 57
_TRUNCATION_HASH_LEN = 6


def _fit_instance_label(name: str) -> str:
    """Cap a deployment name so its instance names stay valid labels.

    Overlong names are truncated to the budget and stamped with a digest
    of the full intended name. Truncation is deterministic, so identical
    calls keep producing the same name and reuse-by-name keeps working;
    the digest keeps two long names that share a prefix from collapsing
    into one after truncation.
    """
    if len(name) <= _INSTANCE_LABEL_BUDGET:
        return name
    keep = _INSTANCE_LABEL_BUDGET - _TRUNCATION_HASH_LEN - 1
    digest = hashlib.sha1(name.encode("utf-8")).hexdigest()[:_TRUNCATION_HASH_LEN]
    return f"{name[:keep].rstrip('-')}-{digest}"


def model_name(e2e_config: E2EConfig, base: str) -> str:
    """Deployment name for the platform under test.

    NVIDIA is the default platform and contributes nothing; every other
    configured gpu.type appends its platform ("rocm", "cann"), so a model
    left over from a run on one platform is never reused by a run on
    another, whose recipes and images differ.
    """
    gpu_types = [t for t in parse_gpu_types(e2e_config.gpu.type) if t != "nvidia"]
    suffix = "-".join(platform_for_gpu_type(t) or t for t in gpu_types)
    if e2e_config.release_validation and e2e_config.run_id:
        base = base.removeprefix("e2e-")
        prefix = f"e2e-release-{e2e_config.run_id}"
        return _fit_instance_label(
            "-".join(part for part in (prefix, base, suffix) if part)
        )
    return _fit_instance_label(f"{base}-{suffix}" if suffix else base)


class ModelCompatibilityError(ValueError):
    """An existing model does not match the requested deployment."""


def _version_matches(actual, expected) -> bool:
    if expected is None:
        return True
    if actual is None:
        return False
    return str(actual).strip().removeprefix("v") == str(expected).strip().removeprefix(
        "v"
    )


def _field_mismatches(expected, actual, path: str) -> List[str]:
    if isinstance(expected, dict):
        actual = actual if isinstance(actual, dict) else {}
        mismatches = []
        for key, value in expected.items():
            mismatches.extend(
                _field_mismatches(value, actual.get(key), f"{path}.{key}")
            )
        return mismatches
    if isinstance(expected, list):
        # Element-wise recursion gives lists the same subset semantics as
        # dicts: the server echoes stored objects back with every optional
        # field present, so exact equality would reject an exact match.
        actual = actual if isinstance(actual, list) else []
        if len(actual) != len(expected):
            return [path]
        mismatches = []
        for index, (expected_item, actual_item) in enumerate(zip(expected, actual)):
            mismatches.extend(
                _field_mismatches(expected_item, actual_item, f"{path}[{index}]")
            )
        return mismatches
    if path == "categories" and isinstance(actual, list):
        return [] if sorted(actual) == sorted(expected) else [path]
    return [] if actual == expected else [path]


def _role_layout(roles: Optional[List[dict]]) -> Dict[str, int]:
    """Map role name to replica count, the comparable part of a role list."""
    return {role.get("name"): role.get("replicas") for role in roles or []}


def _assert_role_layout_reusable(
    name: str, model: dict, requested_roles: List[dict]
) -> None:
    """Reject a leftover whose role names differ from the request.

    Role replica counts are restorable state, converged on reuse; the set of
    role names is the group's identity and cannot be reconciled in place.
    """
    if set(_role_layout(model.get("roles"))) != set(_role_layout(requested_roles)):
        raise ModelCompatibilityError(
            f"Model {name} is incompatible; fields: roles. "
            "Use a fresh run namespace or remove the leftover model"
        )


def assert_model_compatible(
    model: dict,
    backend: str = None,
    backend_version: Optional[str] = None,
    source: Optional[str] = None,
    repo_id: Optional[str] = None,
    filename: Optional[str] = None,
    expected_fields: Optional[Dict] = None,
) -> None:
    """Raise a field-level error when an existing model cannot be reused."""
    expected = dict(expected_fields or {})
    if backend is not None:
        expected["backend"] = backend
    if source is not None:
        expected["source"] = source
    if repo_id is not None and source is not None:
        expected[SOURCE_REPO_ID_FIELDS[source]] = repo_id
    if filename is not None and source is not None:
        expected[SOURCE_FILE_FIELDS[source]] = filename

    mismatches = []
    for key, value in expected.items():
        mismatches.extend(_field_mismatches(value, model.get(key), key))
    if not _version_matches(model.get("backend_version"), backend_version):
        mismatches.append("backend_version")
    if mismatches:
        details = ", ".join(sorted(set(mismatches)))
        raise ModelCompatibilityError(
            f"Model {model.get('name', '')} is incompatible; fields: {details}. "
            "Use a fresh run namespace or remove the leftover model"
        )


class ModelHelper:
    """Model operation helper class."""

    def __init__(self, client: GPUStackClient, release_validator=None):
        """
        Initialize helper.

        Args:
            client: GPUStack client
            release_validator: Optional release evidence and version validator
        """
        self.client = client
        self.release_validator = release_validator
        self._default_cluster_id = None
        # Models stop_running_models scaled to zero, with the replica
        # counts to put back at session teardown
        self._stopped_for_restore: list = []

    def validate_ready_model(self, model: dict) -> dict:
        """Validate release evidence after a model becomes ready."""
        if self.release_validator is not None:
            self.release_validator.validate_model(model)
        return model

    def _apply_target_selection(self, model_data: dict) -> None:
        """Apply an explicit image only in pinned-image release mode."""
        if self.release_validator is None:
            return
        target = self.release_validator.target
        if target.selection_mode != "pinned-image":
            return
        configured = model_data.get("image_name")
        if configured and configured != target.runner_image:
            raise ModelCompatibilityError(
                f"Deployment image {configured} conflicts with pinned target "
                f"{target.runner_image}"
            )
        model_data["image_name"] = target.runner_image

    def _assert_reuse_allowed(self, name: str) -> None:
        """Allow compatible reuse within this run and reject history reuse."""
        if self.release_validator is None:
            return
        prefix = f"e2e-release-{self.release_validator.target.run_id}-"
        if not name.startswith(prefix):
            raise ModelCompatibilityError(
                f"Model {name} is outside this release run; history reuse is forbidden"
            )

    def _get_default_cluster_id(self) -> int:
        """Get the default cluster ID, cached after first call."""
        if self._default_cluster_id is None:
            cluster = self.client.get_default_cluster()
            if cluster is None:
                raise RuntimeError(
                    "No default cluster found. "
                    "Ensure the server is fully initialized before creating models."
                )
            self._default_cluster_id = cluster["id"]
            logger.info(f"Using default cluster ID: {self._default_cluster_id}")
        return self._default_cluster_id

    def catalog_backends(self, catalog_name: str) -> list:
        """Backends the server's catalog offers for the model, on any cluster.

        Cluster compatibility is not filtered here: a backend listed but
        incompatible surfaces when the deployment selects its spec.
        """
        result = self.client.list_catalog_models(search=catalog_name)
        catalog_model = next(
            (m for m in result.get("items", []) if m.get("name") == catalog_name),
            None,
        )
        if catalog_model is None:
            raise RuntimeError(f"Catalog model '{catalog_name}' not found")
        specs = self.client.get_catalog_model_specs(catalog_model["id"]).get(
            "items", []
        )
        return sorted({s.get("backend") for s in specs})

    def deploy_model_from_catalog(
        self,
        catalog_name: str,
        name: str = None,
        replicas: int = 1,
        wait: bool = True,
        timeout: int = 600,
        cluster_id: int = None,
        **kwargs,
    ) -> dict:
        """
        Deploy model from the catalog.

        Looks up the catalog entry by name and takes the deployment
        parameters (source, backend, backend parameters) from its first
        spec compatible with the selected cluster. Passing ``backend``
        selects the spec of that backend instead of the first one — the
        API equivalent of picking the backend in the catalog deploy
        dialog.

        Args:
            catalog_name: Catalog model set name (e.g. "Qwen3-0.6B")
            name: Model name (defaults to catalog name)
            replicas: Number of replicas
            wait: Wait for model to be ready
            timeout: Wait timeout in seconds
            cluster_id: Target cluster ID (defaults to the default cluster)
            **kwargs: Additional model parameters; ``backend`` selects the
                catalog spec by backend

        Returns:
            Model info
        """
        if cluster_id is None:
            cluster_id = self._get_default_cluster_id()

        requested_backend = kwargs.pop("backend", None)

        # Find the catalog entry by exact name.
        result = self.client.list_catalog_models(search=catalog_name)
        catalog_model = next(
            (m for m in result.get("items", []) if m.get("name") == catalog_name),
            None,
        )
        if catalog_model is None:
            raise RuntimeError(f"Catalog model '{catalog_name}' not found")
        logger.info(f"Found catalog model: {catalog_name} (id={catalog_model['id']})")

        # Get deployment specs compatible with the selected cluster.
        specs = self.client.get_catalog_model_specs(
            catalog_model["id"], cluster_id=cluster_id
        ).get("items", [])
        if not specs:
            raise RuntimeError(f"Catalog model '{catalog_name}' has no compatible spec")
        spec = specs[0]
        if requested_backend:
            spec = next(
                (s for s in specs if s.get("backend") == requested_backend),
                None,
            )
            if spec is None:
                available = sorted({s.get("backend") for s in specs})
                raise RuntimeError(
                    f"Catalog model '{catalog_name}' has no {requested_backend} "
                    f"spec compatible with the cluster (available: {available})"
                )

        if not name:
            name = catalog_model["name"]

        model_data = {
            "name": name,
            "source": spec.get("source", "huggingface"),
            "replicas": replicas,
            "categories": catalog_model.get("categories", ["llm"]),
            "cluster_id": cluster_id,
        }
        for key in (
            "backend",
            "backend_version",
            "backend_parameters",
            "huggingface_repo_id",
            "huggingface_filename",
            "model_scope_model_id",
        ):
            if spec.get(key):
                model_data[key] = spec[key]

        model_data.update(kwargs)
        self._apply_target_selection(model_data)

        logger.info(
            f"Creating model '{name}' from catalog '{catalog_name}' "
            f"(backend: {spec.get('backend')})"
        )
        model = self.client.create_model(**model_data)
        model_id = model["id"]
        logger.info(f"Model created with ID: {model_id}")

        if wait:
            model = wait_for_model_ready(self.client, model_id, timeout=timeout)
            self.validate_ready_model(model)

        return model

    def deploy_model(
        self,
        repo_id: str,
        source: str = MODEL_SOURCE_HUGGINGFACE,
        name: str = None,
        filename: str = None,
        backend: str = "vLLM",
        replicas: int = 1,
        categories: list = None,
        wait: bool = True,
        timeout: int = 600,
        **kwargs,
    ) -> dict:
        """
        Deploy a model from a remote source repository.

        Args:
            repo_id: Repository ID on the source (e.g. "Qwen/Qwen3-0.6B")
            source: Model source (huggingface or model_scope)
            name: Model name (defaults to repo name)
            filename: Single model file within the repository (for GGUF models)
            backend: Inference backend
            replicas: Number of replicas
            categories: Model categories
            wait: Wait for model to be ready
            timeout: Wait timeout in seconds
            **kwargs: Additional model parameters

        Returns:
            Model info
        """
        if not name:
            name = repo_id.split("/")[-1]

        if not categories:
            categories = ["llm"]

        model_data = model_source_fields(source, repo_id, filename)
        model_data.update(
            {
                "name": name,
                "backend": backend,
                "replicas": replicas,
                "categories": categories,
                "cluster_id": self._get_default_cluster_id(),
            }
        )

        model_data.update(kwargs)
        self._apply_target_selection(model_data)

        logger.info(f"Deploying {source} model: {repo_id}")
        model = self.client.create_model(**model_data)
        model_id = model["id"]
        logger.info(f"Model created with ID: {model_id}")

        if wait:
            model = wait_for_model_ready(self.client, model_id, timeout=timeout)
            self.validate_ready_model(model)

        return model

    def deploy_huggingface_model(
        self,
        repo_id: str,
        name: str = None,
        filename: str = None,
        backend: str = "vLLM",
        replicas: int = 1,
        categories: list = None,
        wait: bool = True,
        timeout: int = 600,
        **kwargs,
    ) -> dict:
        """
        Deploy HuggingFace model.

        Args:
            repo_id: HuggingFace repository ID
            name: Model name (defaults to repo name)
            filename: GGUF filename (for GGUF models)
            backend: Inference backend
            replicas: Number of replicas
            categories: Model categories
            wait: Wait for model to be ready
            timeout: Wait timeout in seconds
            **kwargs: Additional model parameters

        Returns:
            Model info
        """
        return self.deploy_model(
            repo_id=repo_id,
            source=MODEL_SOURCE_HUGGINGFACE,
            name=name,
            filename=filename,
            backend=backend,
            replicas=replicas,
            categories=categories,
            wait=wait,
            timeout=timeout,
            **kwargs,
        )

    def get_or_deploy_model(
        self,
        repo_id: str,
        source: str = MODEL_SOURCE_HUGGINGFACE,
        name: str = None,
        wait: bool = True,
        timeout: int = 600,
        **kwargs,
    ) -> tuple[dict, bool]:
        """Deploy a model from a source unless one with the same name exists.

        A stopped leftover model (replicas == 0) is scaled back to the
        requested replica count before waiting for readiness. For a
        disaggregated group (``roles`` given), the leftover's role names must
        match the request, and a differing xPyD ratio is converged to the
        requested role replica counts before reuse.

        Args:
            repo_id: Repository ID on the source
            source: Model source (huggingface or model_scope)
            name: Model name (defaults to repo name)
            wait: Wait for model to be ready
            timeout: Wait timeout in seconds
            **kwargs: Additional parameters for deploy_model

        Returns:
            Tuple of (model info, created). ``created`` is False when an
            existing model was reused, so callers can skip deleting models
            they did not deploy.
        """
        if not name:
            name = repo_id.split("/")[-1]

        model = self.client.get_model_by_name(name)
        if model is not None:
            self._assert_reuse_allowed(name)
            requested_roles = kwargs.get("roles")
            assert_model_compatible(
                model,
                backend=kwargs.get("backend"),
                backend_version=kwargs.get("backend_version"),
                source=source,
                repo_id=repo_id,
                expected_fields={
                    key: value
                    for key, value in kwargs.items()
                    if key not in ("replicas", "roles", "backend_version")
                },
            )
            if requested_roles is not None:
                _assert_role_layout_reusable(name, model, requested_roles)
            logger.info(f"Model '{name}' already exists (id={model['id']}), reusing")
            if requested_roles is not None and _role_layout(
                model.get("roles")
            ) != _role_layout(requested_roles):
                logger.info(
                    f"Model '{name}' has a different xPyD ratio, converging "
                    f"roles to {_role_layout(requested_roles)}"
                )
                model = self.client.update_model(model["id"], roles=requested_roles)
            if not model.get("replicas"):
                replicas = kwargs.get("replicas", 1)
                logger.info(
                    f"Model '{name}' is stopped, scaling back to "
                    f"{replicas} replica(s)"
                )
                self.scale_model(model["id"], replicas=replicas, wait=False)
            if wait:
                model = wait_for_model_ready(self.client, model["id"], timeout=timeout)
            return model, False

        model = self.deploy_model(
            repo_id=repo_id,
            source=source,
            name=name,
            wait=wait,
            timeout=timeout,
            **kwargs,
        )
        return model, True

    def get_or_deploy_catalog_model(
        self,
        catalog_name: str,
        name: str = None,
        wait: bool = True,
        timeout: int = 600,
        **kwargs,
    ) -> tuple[dict, bool]:
        """Deploy a catalog model unless one with the same name exists.

        A stopped leftover model (replicas == 0) is scaled back to one
        replica before waiting for readiness.

        Args:
            catalog_name: Catalog model set name (e.g. "Qwen3-Embedding-0.6B")
            name: Model name (defaults to catalog name)
            wait: Wait for model to be ready
            timeout: Wait timeout in seconds
            **kwargs: Additional parameters for deploy_model_from_catalog

        Returns:
            Tuple of (model info, created). ``created`` is False when an
            existing model was reused, so callers can skip deleting models
            they did not deploy.
        """
        if not name:
            name = catalog_name

        model = self.client.get_model_by_name(name)
        if model is not None:
            self._assert_reuse_allowed(name)
            assert_model_compatible(
                model,
                backend=kwargs.get("backend"),
                backend_version=kwargs.get("backend_version"),
                expected_fields={
                    key: value
                    for key, value in kwargs.items()
                    if key not in ("replicas", "backend_version")
                },
            )
            logger.info(f"Model '{name}' already exists (id={model['id']}), reusing")
            if not model.get("replicas"):
                logger.info(f"Model '{name}' is stopped, scaling back to 1 replica")
                self.scale_model(model["id"], replicas=1, wait=False)
            if wait:
                model = wait_for_model_ready(self.client, model["id"], timeout=timeout)
            return model, False

        model = self.deploy_model_from_catalog(
            catalog_name=catalog_name,
            name=name,
            wait=wait,
            timeout=timeout,
            **kwargs,
        )
        return model, True

    def delete_model_and_wait(
        self,
        model_id: int,
        timeout: int = 120,
    ) -> bool:
        """
        Delete model and wait for completion.

        Args:
            model_id: Model ID
            timeout: Wait timeout in seconds

        Returns:
            Whether deletion succeeded
        """
        logger.info(f"Deleting model: {model_id}")
        self.client.delete_model(model_id)
        return wait_for_model_deleted(self.client, model_id, timeout=timeout)

    def verify_model_inference(
        self,
        model_name: str,
        prompt: str = "Hello, how are you?",
        max_tokens: int = 50,
        **kwargs,
    ) -> dict:
        """
        Verify model inference.

        Args:
            model_name: Model name (or route name)
            prompt: Test prompt
            max_tokens: Maximum tokens to generate
            **kwargs: Additional chat completion parameters

        Returns:
            Inference response
        """
        logger.info(f"Testing inference for model: {model_name}")

        response = self.client.chat_completion(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            **kwargs,
        )

        # Verify response
        assert "choices" in response, "Response missing 'choices'"
        assert len(response["choices"]) > 0, "Response has no choices"
        assert "message" in response["choices"][0], "Choice missing 'message'"

        message = response["choices"][0]["message"]
        # Reasoning models can exhaust max_tokens on the reasoning trace and
        # return null content; the output then lives in reasoning_content
        # (or reasoning, depending on the backend's parser).
        content = message.get("content")
        reasoning = message.get("reasoning_content") or message.get("reasoning")
        logger.info(
            f"Inference successful, content length: {len(content or '')}, "
            f"reasoning length: {len(reasoning or '')}"
        )

        return response

    def verify_embedding(
        self,
        model_name: str,
        input_text: str = "Hello, world!",
    ) -> dict:
        """
        Verify embedding model.

        Args:
            model_name: Model name
            input_text: Input text

        Returns:
            Embedding response
        """
        logger.info(f"Testing embedding for model: {model_name}")

        response = self.client.embedding(model=model_name, input=input_text)

        assert "data" in response, "Response missing 'data'"
        assert len(response["data"]) > 0, "Response has no data"
        assert "embedding" in response["data"][0], "Data missing 'embedding'"

        embedding = response["data"][0]["embedding"]
        logger.info(f"Embedding successful, dimension: {len(embedding)}")

        return response

    def verify_rerank(
        self,
        model_name: str,
        query: str = "What is the capital of China?",
        documents: list = None,
    ) -> dict:
        """
        Verify reranker model.

        Args:
            model_name: Model name
            query: Query to rank documents against
            documents: Documents to rank

        Returns:
            Rerank response
        """
        if documents is None:
            documents = [
                "The capital of China is Beijing.",
                "Paris is the capital of France.",
                "The quick brown fox jumps over the lazy dog.",
            ]

        logger.info(f"Testing rerank for model: {model_name}")

        response = self.client.rerank(
            model=model_name,
            query=query,
            documents=documents,
        )

        # SGLang returns its native response: a bare list of
        # {"score", "document", "index"} items instead of the
        # OpenAI-style {"results": [{"relevance_score": ...}]} envelope.
        if isinstance(response, list):
            response = {
                "results": [
                    {
                        "relevance_score": item.get("score"),
                        "document": (
                            {"text": item.get("document")}
                            if isinstance(item.get("document"), str)
                            else item.get("document")
                        ),
                        "index": item.get("index"),
                    }
                    for item in response
                ]
            }

        results = response.get("results", [])
        assert results, "Response missing 'results'"
        scores = [result.get("relevance_score") for result in results]
        assert all(
            score is not None for score in scores
        ), "Result missing 'relevance_score'"
        logger.info(f"Rerank successful, top relevance score: {scores[0]}")

        return response

    def scale_model(
        self,
        model_id: int,
        replicas: int,
        wait: bool = True,
        timeout: int = 600,
    ) -> dict:
        """
        Scale model replicas.

        Args:
            model_id: Model ID
            replicas: Target replica count
            wait: Wait for completion
            timeout: Wait timeout in seconds

        Returns:
            Updated model info
        """
        logger.info(f"Scaling model {model_id} to {replicas} replicas")

        model = self.client.update_model(model_id, replicas=replicas)

        if wait:
            model = wait_for_model_ready(self.client, model_id, timeout=timeout)
            self.validate_ready_model(model)

        return model

    def stop_model(
        self,
        model_id: int,
        wait: bool = True,
        timeout: int = 300,
    ) -> dict:
        """
        Stop a model by scaling it to zero replicas.

        The model is kept and can be started again later; stopping releases
        its GPU resources.

        Args:
            model_id: Model ID
            wait: Wait for the model to stop
            timeout: Wait timeout in seconds

        Returns:
            Updated model info
        """
        logger.info(f"Stopping model {model_id}")
        model = self.client.update_model(model_id, replicas=0)

        if wait:
            wait_for_model_stopped(self.client, model_id, timeout=timeout)

        return model

    def stop_running_models(self, exclude_ids: list = None) -> list:
        """
        Scale every model with replicas != 0 down to zero.

        Frees the GPU resources held by other models so the model about to
        be deployed can be scheduled. Models that fail to stop are logged
        and skipped; a deployment that still cannot be scheduled fails on
        its own readiness wait. What was taken down is remembered, so
        ``restore_stopped_models`` can put the original replica counts
        back at session end — on a server the suite did not deploy
        itself, those models belong to someone else.

        Args:
            exclude_ids: Model IDs to leave running, e.g. the model the
                caller is about to reuse

        Returns:
            Descriptions of the models that were stopped
        """
        excluded = set(exclude_ids or [])
        stopped = []
        result = self.client.list_models()
        for model in result.get("items", []):
            if model["id"] in excluded or not model.get("replicas"):
                continue
            logger.info(
                f"Stopping model {model.get('name')} (id={model['id']}, "
                f"replicas={model['replicas']}) to free GPU resources"
            )
            # stop_model sets replicas=0 before waiting for the scale-down;
            # a wait timeout must still be restored at session teardown.
            self._stopped_for_restore.append(
                {
                    "id": model["id"],
                    "name": model.get("name"),
                    "replicas": model.get("replicas"),
                }
            )
            try:
                self.stop_model(model["id"], wait=True)
                stopped.append(
                    f"{model.get('name')} (id={model['id']}, "
                    f"replicas={model['replicas']})"
                )
            except Exception as e:
                logger.warning(f"Failed to stop model {model['id']}: {e}")
        return stopped

    def restore_stopped_models(self) -> list:
        """
        Scale back the models ``stop_running_models`` took down.

        Best-effort per model at session teardown: a model deleted in the
        meantime is skipped, and one already back at its original replica
        count is left alone.

        Returns:
            Descriptions of the models that were restored
        """
        restored = []
        while self._stopped_for_restore:
            entry = self._stopped_for_restore.pop()
            try:
                model = self.client.get_model(entry["id"])
            except Exception as e:
                logger.warning(
                    f"Cannot look up {entry['name']} (id={entry['id']}) "
                    f"for restore: {e}"
                )
                continue
            if model.get("replicas") == entry["replicas"]:
                continue
            try:
                self.client.update_model(entry["id"], replicas=entry["replicas"])
                restored.append(
                    f"{entry['name']} (id={entry['id']}, "
                    f"replicas={entry['replicas']})"
                )
                logger.info(f"Restored model {entry['name']} to {entry['replicas']}")
            except Exception as e:
                logger.warning(f"Failed to restore model {entry['id']}: {e}")
        return restored

    def get_model_instances(self, model_id: int) -> list:
        """
        Get all instances of a model.

        Args:
            model_id: Model ID

        Returns:
            Instance list
        """
        result = self.client.list_model_instances(model_id=model_id)
        return result.get("items", [])

    def get_instance_logs(self, instance_id: int, tail: int = 100) -> str:
        """
        Get instance logs.

        Args:
            instance_id: Instance ID
            tail: Number of log lines

        Returns:
            Log content
        """
        return self.client.get_model_instance_logs(instance_id, tail=tail)

    def cleanup_test_models(self, name_prefix: str = "e2e-test") -> int:
        """
        Clean up test models.

        Args:
            name_prefix: Model name prefix

        Returns:
            Number of deleted models
        """
        logger.info(f"Cleaning up test models with prefix: {name_prefix}")

        result = self.client.list_models(search=name_prefix)
        models = result.get("items", [])
        count = 0

        for model in models:
            if model.get("name", "").startswith(name_prefix):
                try:
                    self.client.delete_model(model["id"])
                    count += 1
                    logger.info(f"Deleted model: {model['name']}")
                except Exception as e:
                    logger.warning(f"Failed to delete model {model['name']}: {e}")

        return count

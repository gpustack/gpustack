"""Multimodal model deployment tests, organized by inference backend.

- TestMultimodalVLLM: image generation (Z-Image-Turbo), TTS
  (Qwen3-TTS-CustomVoice) and ASR (Qwen3-ASR)
- TestMultimodalSGLang / TestMultimodalMindIE: image generation
  (Z-Image-Turbo)

The platform under test comes from gpu.type (--gpu-type / E2E_GPU_TYPE /
config.yaml), not from the test code: a backend the platform does not
support is skipped at collection time per
e2e.utils.backends.BACKEND_PLATFORMS, so the same classes run on CUDA,
ROCm and CANN environments unchanged. The same collection-time skip
applies to a single model a gpu.type does not support, declared with
@pytest.mark.skip_gpu_types (Z-Image-Turbo image generation excludes
"amd"). Release validation declares the same applicability in
e2e/release_matrix.yaml and excludes unsupported cases before test execution.

The model source of a deployment comes from models.source
(--model-source / E2E_MODEL_SOURCE / config.yaml): the configured model
is pulled from HuggingFace or ModelScope, and the configured model IDs
must exist on that source.

The inference backend version of a deployment comes from the
models.backend_versions section of config.yaml, keyed by
"<platform>_<backend>" (e.g. cuda_vLLM, cann_SGLang), or from the
--backend-version BACKEND=VERSION CLI override; a backend without an
entry is deployed with the server default version.

A multimodal model typically needs the GPU to itself, so every deployment
first stops any other model still holding replicas before its own model
is created.
"""

import base64
import json
import logging
from pathlib import Path
from typing import List, Optional

import allure
import pytest

from e2e.utils.backends import resolve_backend_version
from e2e.utils.client import GPUStackClient
from e2e.utils.config import E2EConfig
from e2e.utils.models import ModelHelper, model_name
from e2e.utils.wait import wait_for_model_ready

logger = logging.getLogger(__name__)

ASR_AUDIO_FILE = (
    Path(__file__).parents[2] / "fixtures" / "assets" / "audio" / "tell_me_a_joke.m4a"
)


def _stop_running_models(
    model_helper: ModelHelper, exclude_ids: Optional[List[int]] = None
) -> None:
    """Scale every model with replicas != 0 down to zero.

    Frees the GPU resources held by other models so the model about to be
    deployed can be scheduled.

    Args:
        exclude_ids: Model IDs to leave running, e.g. the model the
            caller is about to reuse.
    """
    stopped = model_helper.stop_running_models(exclude_ids=exclude_ids)
    allure.attach(
        "\n".join(stopped) if stopped else "no running models",
        name="Stopped models",
        attachment_type=allure.attachment_type.TEXT,
    )


def _model_name(repo_id: str, backend: str) -> str:
    """Base deployment name for a model/backend pair.

    A model left over from a previous run on the same backend is reused
    by name; the platform suffix is appended by the deploy helper.
    """
    return f"e2e-test-{repo_id.split('/')[-1]}-{backend.lower()}"


def _deploy_multimodal_model(
    gpustack_client: GPUStackClient,
    model_helper: ModelHelper,
    e2e_config: E2EConfig,
    repo_id: str,
    name: str,
    backend: str,
    categories: List[str],
    source: Optional[str] = None,
    cleanup_models: Optional[List[int]] = None,
) -> dict:
    """Stop models holding the GPU, then deploy a model and wait for it.

    A model left over from a previous run is reused instead of recreated:
    when it is stopped (replicas == 0) it is scaled back to one replica
    first. Only a model created here is registered for cleanup, so reused
    models survive the test teardown.

    The model source comes from models.source (--model-source /
    E2E_MODEL_SOURCE / config.yaml) and defaults to HuggingFace; the
    backend version is taken from the models.backend_versions section of
    the config ("<platform>_<backend>" keys), with a backend without an
    entry using the server default.

    Args:
        source: Model source override; defaults to the configured
            models.source.
        cleanup_models: Optional list that receives the created model ID
            right after creation, so the model is cleaned up even when the
            readiness wait fails.

    Returns:
        Ready model info.
    """
    source = source or e2e_config.models.source
    name = model_name(e2e_config, name)
    backend_version = resolve_backend_version(e2e_config, backend)
    existing = gpustack_client.get_model_by_name(name)

    with allure.step("Stop other models to free GPU resources"):
        _stop_running_models(
            model_helper, exclude_ids=[existing["id"]] if existing else None
        )

    version_label = f" {backend_version}" if backend_version else ""
    with allure.step(
        f"Deploy model {repo_id} from {source} " f"(backend: {backend}{version_label})"
    ):
        model, created = model_helper.get_or_deploy_model(
            repo_id=repo_id,
            source=source,
            name=name,
            backend=backend,
            backend_version=backend_version,
            categories=categories,
            replicas=1,
            wait=False,
            timeout=e2e_config.models.deploy_timeout,
        )
        if created and cleanup_models is not None:
            cleanup_models.append(model["id"])

    with allure.step(f"Wait for model {name} to be ready"):
        model = wait_for_model_ready(
            gpustack_client,
            model["id"],
            timeout=e2e_config.models.deploy_timeout,
        )
        model_helper.validate_ready_model(model)
        logger.info(
            f"Model {name} is ready: state={model.get('state')}, "
            f"ready_replicas={model['ready_replicas']}, "
            f"backend={model.get('backend')}, "
            f"backend_version={model.get('backend_version')}"
        )
        allure.attach(
            json.dumps(model, indent=2),
            name="Ready model",
            attachment_type=allure.attachment_type.JSON,
        )
        assert model["ready_replicas"] >= 1

    return model


def _verify_image_inference(gpustack_client: GPUStackClient, model_name: str) -> None:
    """Verify image generation returns a non-empty image."""
    with allure.step(f"Run image generation on model {model_name}"):
        response = gpustack_client.image_generation(
            model=model_name,
            prompt="a lovely cat.",
            n=1,
            size="512x512",
            response_format="b64_json",
            seed=123456,
        )
        data = response.get("data", [])
        assert data, "Response has no image data"
        b64_image = data[0].get("b64_json")
        assert b64_image, "Response image data is empty"
        image_bytes = base64.b64decode(b64_image)
        logger.info(
            f"Image generation on {model_name} returned "
            f"{len(image_bytes)} image bytes"
        )
        allure.attach(
            image_bytes,
            name="Generated image",
            attachment_type=allure.attachment_type.PNG,
        )


def _verify_tts_inference(
    gpustack_client: GPUStackClient, model_name: str, voice: str
) -> None:
    """Verify text-to-speech inference returns non-empty audio."""
    with allure.step(f"Run TTS inference on model {model_name}"):
        audio_content = gpustack_client.audio_speech(
            model=model_name,
            input="Welcome to GPUStack.",
            voice=voice,
        )
        logger.info(
            f"TTS inference on {model_name} returned "
            f"{len(audio_content)} audio bytes"
        )
        allure.attach(
            f"audio bytes: {len(audio_content)}",
            name="TTS response size",
            attachment_type=allure.attachment_type.TEXT,
        )
        assert len(audio_content) > 0, "Empty audio response"


def _verify_asr_inference(
    gpustack_client: GPUStackClient, model_name: str, audio_path: Path
) -> None:
    """Verify speech-to-text inference returns a non-empty transcription."""
    with allure.step(f"Run ASR inference on model {model_name}"):
        result = gpustack_client.audio_transcription(
            model=model_name,
            file=audio_path.read_bytes(),
            filename=audio_path.name,
            language="en",
        )
        text = result.get("text", "")
        logger.info(f"ASR inference on {model_name} transcribed: {text!r}")
        allure.attach(
            json.dumps(result, indent=2, ensure_ascii=False),
            name="ASR transcription",
            attachment_type=allure.attachment_type.JSON,
        )
        assert text, "Empty transcription response"


def _deploy_image_model(
    gpustack_client: GPUStackClient,
    model_helper: ModelHelper,
    e2e_config: E2EConfig,
    cleanup_models,
    backend: str,
) -> dict:
    """Deploy the configured image generation model with a backend."""
    repo_id = e2e_config.models.multimodal.image
    return _deploy_multimodal_model(
        gpustack_client,
        model_helper,
        e2e_config,
        repo_id=repo_id,
        name=_model_name(repo_id, backend),
        backend=backend,
        categories=["image"],
        cleanup_models=cleanup_models,
    )


@allure.feature("Multimodal Models")
@allure.story("Multimodal Models with vLLM")
@pytest.mark.multimodal
@pytest.mark.vllm
@pytest.mark.runner
@pytest.mark.runner_release
class TestMultimodalVLLM:
    """Multimodal model tests with the vLLM backend."""

    @allure.title("Deploy image generation model (Z-Image-Turbo) with vLLM")
    @allure.severity(allure.severity_level.CRITICAL)
    @pytest.mark.skip_gpu_types("amd")  # Z-Image-Turbo is not supported on ROCm
    def test_deploy_image_model(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        cleanup_models,
    ):
        model = _deploy_image_model(
            gpustack_client, model_helper, e2e_config, cleanup_models, "vLLM"
        )
        _verify_image_inference(gpustack_client, model["name"])

    @allure.title("Deploy TTS model (Qwen3-TTS-CustomVoice) with vLLM")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_tts_model(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        cleanup_models,
    ):
        repo_id = e2e_config.models.multimodal.tts
        model = _deploy_multimodal_model(
            gpustack_client,
            model_helper,
            e2e_config,
            repo_id=repo_id,
            name=_model_name(repo_id, "vLLM"),
            backend="vLLM",
            categories=["text_to_speech"],
            cleanup_models=cleanup_models,
        )
        _verify_tts_inference(
            gpustack_client, model["name"], e2e_config.models.multimodal.tts_voice
        )

    @allure.title("Deploy ASR model (Qwen3-ASR) with vLLM")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_asr_model(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        cleanup_models,
    ):
        repo_id = e2e_config.models.multimodal.asr
        model = _deploy_multimodal_model(
            gpustack_client,
            model_helper,
            e2e_config,
            repo_id=repo_id,
            name=_model_name(repo_id, "vLLM"),
            backend="vLLM",
            categories=["speech_to_text"],
            cleanup_models=cleanup_models,
        )
        if not ASR_AUDIO_FILE.exists():
            pytest.skip(f"ASR audio test file not found: {ASR_AUDIO_FILE}")
        _verify_asr_inference(gpustack_client, model["name"], ASR_AUDIO_FILE)


@allure.feature("Multimodal Models")
@allure.story("Multimodal Models with SGLang")
@pytest.mark.multimodal
@pytest.mark.sglang
@pytest.mark.runner
@pytest.mark.runner_release
class TestMultimodalSGLang:
    """Multimodal model tests with the SGLang backend."""

    @allure.title("Deploy image generation model (Z-Image-Turbo) with SGLang")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_deploy_image_model(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        cleanup_models,
    ):
        model = _deploy_image_model(
            gpustack_client, model_helper, e2e_config, cleanup_models, "SGLang"
        )
        _verify_image_inference(gpustack_client, model["name"])

    @allure.title("Deploy ASR model (Qwen3-ASR) with SGLang")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_asr_model(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        cleanup_models,
    ):
        repo_id = e2e_config.models.multimodal.asr
        model = _deploy_multimodal_model(
            gpustack_client,
            model_helper,
            e2e_config,
            repo_id=repo_id,
            name=_model_name(repo_id, "SGLang"),
            backend="SGLang",
            categories=["speech_to_text"],
            cleanup_models=cleanup_models,
        )
        if not ASR_AUDIO_FILE.exists():
            pytest.skip(f"ASR audio test file not found: {ASR_AUDIO_FILE}")
        _verify_asr_inference(gpustack_client, model["name"], ASR_AUDIO_FILE)

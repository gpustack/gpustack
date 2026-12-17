"""Architecture classification for supported inference models."""

import pytest

from gpustack.scheduler.model_registry import detect_model_type, is_multimodal_model
from gpustack.schemas.models import CategoryEnum


@pytest.mark.parametrize(
    "architecture, expected_category",
    [
        ("InklingForCausalLM", CategoryEnum.LLM),
        ("InklingForConditionalGeneration", CategoryEnum.LLM),
        ("LongcatFlashNgramForCausalLM", CategoryEnum.LLM),
        ("Qwen3_5ForCausalLM", CategoryEnum.LLM),
        ("Qwen3_5MoeForCausalLM", CategoryEnum.LLM),
        ("Cosmos3EdgeForConditionalGeneration", CategoryEnum.LLM),
        ("KimiK3ForConditionalGeneration", CategoryEnum.LLM),
        ("VaultGemmaForCausalLM", CategoryEnum.LLM),
        ("BertForMaskedLM", CategoryEnum.EMBEDDING),
        ("RobertaForTokenClassification", CategoryEnum.RERANKER),
        ("XLMRobertaForTokenClassification", CategoryEnum.RERANKER),
        ("Qwen3ForSequenceClassification", CategoryEnum.RERANKER),
        ("Qwen3VLForSequenceClassification", CategoryEnum.RERANKER),
        ("VibeVoiceAsrForConditionalGeneration", CategoryEnum.SPEECH_TO_TEXT),
    ],
)
def test_detect_model_type(architecture: str, expected_category: CategoryEnum):
    """An UNKNOWN category blocks deployment outright: evaluate_pretrained_config
    raises "Unsupported architecture" for a vLLM model without an explicit
    backend_version."""
    assert detect_model_type([architecture]) == expected_category


@pytest.mark.parametrize(
    "architecture,category,multimodal",
    [
        ("BailingMoeV3ForCausalLM", CategoryEnum.LLM, False),
        ("GraniteMoeSWAForCausalLM", CategoryEnum.LLM, False),
        ("GraniteSWAForCausalLM", CategoryEnum.LLM, False),
        ("HYV4ForCausalLM", CategoryEnum.LLM, False),
        ("K2HorizonForCausalLM", CategoryEnum.LLM, False),
        ("MuseGlimmerForCausalLM", CategoryEnum.LLM, False),
        ("NanbeigeForCausalLM", CategoryEnum.LLM, False),
        ("Qwen4ExpForCausalLM", CategoryEnum.LLM, False),
        ("DeepseekV3BidirectionalModel", CategoryEnum.EMBEDDING, False),
        ("BailingMoeV3VLForConditionalGeneration", CategoryEnum.LLM, True),
        ("CohereCompassForConditionalGeneration", CategoryEnum.LLM, True),
        ("DeepseekV4ForConditionalGeneration", CategoryEnum.LLM, True),
        ("Dots3NoteForCausalLM", CategoryEnum.LLM, True),
        ("InternS2MobiusForConditionalGeneration", CategoryEnum.LLM, True),
        ("MuseGlimmerForConditionalGeneration", CategoryEnum.LLM, True),
        ("NemotronH_Omni_Reasoning_V3", CategoryEnum.LLM, True),
        ("Qwen4ExpForConditionalGeneration", CategoryEnum.LLM, True),
    ],
)
def test_vllm_031_model_categories(architecture, category, multimodal):
    assert detect_model_type([architecture]) == category
    assert is_multimodal_model([architecture]) is multimodal


@pytest.mark.parametrize(
    "architecture,category,multimodal",
    [
        ("AliceAIForCausalLM", CategoryEnum.LLM, False),
        ("BeamForCausalLM", CategoryEnum.LLM, False),
        ("DomynEdgeForCausalLM", CategoryEnum.LLM, False),
        ("DoryForCausalLM", CategoryEnum.LLM, False),
        ("FlintForCausalLM", CategoryEnum.LLM, False),
        ("Step5ForCausalLM", CategoryEnum.LLM, False),
        ("Lfm2BidirectionalModel", CategoryEnum.EMBEDDING, False),
        ("ColUltraVBertForRetrieval", CategoryEnum.EMBEDDING, False),
        ("ModernVBertModel", CategoryEnum.EMBEDDING, False),
        ("ClefFlashForJointSchema", CategoryEnum.RERANKER, False),
        ("D3ForSequenceClassification", CategoryEnum.RERANKER, False),
        ("Alpamayo2Super", CategoryEnum.LLM, True),
        ("MiniCPMOcrForConditionalGeneration", CategoryEnum.LLM, True),
        ("MuseSparkForConditionalGeneration", CategoryEnum.LLM, True),
        ("RadioMBartPrefixForCausalLM", CategoryEnum.LLM, True),
        ("Step5ForConditionalGeneration", CategoryEnum.LLM, True),
        ("Kolibri1ForCausalLM", CategoryEnum.LLM, False),
    ],
)
def test_vllm_033_model_categories(architecture, category, multimodal):
    assert detect_model_type([architecture]) == category
    assert is_multimodal_model([architecture]) is multimodal


@pytest.mark.parametrize(
    "architecture,category,multimodal",
    [
        ("Lfm3ForCausalLM", CategoryEnum.LLM, False),
        ("MistralLarge4ForCausalLM", CategoryEnum.LLM, False),
        ("RicursiveForCausalLM", CategoryEnum.LLM, False),
        ("UnlimitedOCR2TextForCausalLM", CategoryEnum.LLM, False),
        ("ZayaForCausalLM", CategoryEnum.LLM, False),
        ("UltraVBertModel", CategoryEnum.EMBEDDING, False),
        ("KimiK31ForConditionalGeneration", CategoryEnum.LLM, True),
        ("Lfm3AudioForConditionalGeneration", CategoryEnum.LLM, True),
        ("Lfm3VlForConditionalGeneration", CategoryEnum.LLM, True),
        ("CanaryForConditionalGeneration", CategoryEnum.SPEECH_TO_TEXT, False),
        ("MingV3ASRForConditionalGeneration", CategoryEnum.SPEECH_TO_TEXT, False),
        (
            "Nemotron3_5TranscribeForConditionalGeneration",
            CategoryEnum.SPEECH_TO_TEXT,
            False,
        ),
    ],
)
def test_vllm_034_model_categories(architecture, category, multimodal):
    assert detect_model_type([architecture]) == category
    assert is_multimodal_model([architecture]) is multimodal


@pytest.mark.parametrize(
    "architecture,category,multimodal",
    [
        ("MiniCPM5MoEForCausalLM", CategoryEnum.LLM, False),
        ("NemotronLabsDiffusionForCausalLM", CategoryEnum.LLM, False),
        ("NemotronLabsDiffusionModel", CategoryEnum.LLM, False),
        ("ModernBertDecoderForCausalLM", CategoryEnum.LLM, False),
        ("YoutuForCausalLM", CategoryEnum.LLM, False),
        ("GteForSequenceClassification", CategoryEnum.RERANKER, False),
        ("ShieldGemma2ForImageClassification", CategoryEnum.RERANKER, False),
        ("GraniteDoclingForConditionalGeneration", CategoryEnum.LLM, True),
        ("HYV4VLForConditionalGeneration", CategoryEnum.LLM, True),
        ("Inkling2ForConditionalGeneration", CategoryEnum.LLM, True),
        ("Inkling2LoopForConditionalGeneration", CategoryEnum.LLM, True),
        ("Lfm3OmniForConditionalGeneration", CategoryEnum.LLM, True),
        ("Nemotron4ForConditionalGeneration", CategoryEnum.LLM, True),
        ("Qwen2_5OmniThinkerForConditionalGeneration", CategoryEnum.LLM, True),
        ("Qwen3OmniMoeThinkerForConditionalGeneration", CategoryEnum.LLM, True),
        ("Qwen3_5ForSlotDecision", CategoryEnum.LLM, True),
        ("OmniASRForConditionalGeneration", CategoryEnum.SPEECH_TO_TEXT, False),
        (
            "TransformersMultiModalForTranscription",
            CategoryEnum.SPEECH_TO_TEXT,
            False,
        ),
    ],
)
def test_vllm_035_model_categories(architecture, category, multimodal):
    assert detect_model_type([architecture]) == category
    assert is_multimodal_model([architecture]) is multimodal


@pytest.mark.parametrize(
    "architecture,multimodal",
    [
        ("DeepseekV41ForCausalLM", True),
        ("Glm5NextForCausalLM", False),
        ("Glm5NextForConditionalGeneration", True),
        ("Qwen3_5ForConditionalGeneration", True),
        ("KimiK3ForConditionalGeneration", True),
        ("MuseGlimmerForConditionalGeneration", True),
        ("MiMoV2ForCausalLM", False),
        ("HYV3ForCausalLM", False),
        ("GlmMoeDsaForCausalLM", False),
        ("MiniMaxM3SparseForConditionalGeneration", True),
        ("KimiK25ForConditionalGeneration", True),
        ("DiffusionGemmaForBlockDiffusion", True),
    ],
)
def test_catalog_model_classification(architecture, multimodal):
    architectures = [architecture]
    assert detect_model_type(architectures) == CategoryEnum.LLM
    assert is_multimodal_model(architectures) is multimodal


@pytest.mark.parametrize(
    "architecture",
    [
        "BailingMoeV3MTPModel",
        "DFlash2DraftModel",
        "DFlash2BeamDraftModel",
        "DFlashQwen3XPressModel",
        "MuseSparkDSparkModel",
        "ParseAuxMTPModel",
        "Qwen3XPressModel",
        "Step5MTP",
        "TransformersForMTP",
        "TransformersMoEForMTP",
        "DFlashMuseGlimmerAssistantModel",
        "DSparkV41DraftModel",
        "Dots3NoteMTPModel",
        "Glm5NextMTPModel",
        "HYV4MTPModel",
        "InternS2MobiusMTP",
        "MuseGlimmerAssistantModel",
        "Qwen4ExpMTP",
        "DFlash2RicursiveDraftModel",
        "DSparkMiniMaxDraftModel",
        "MistralLarge4DSparkModel",
        "Nemotron3_5TranscribeMTPModel",
        "DSpineDraftModel",
        "HYV4DFlyModel",
        "Inkling2DSparkModel",
        "NemotronShortcutMTPModel",
    ],
)
def test_draft_architectures_are_not_standalone_models(architecture):
    assert detect_model_type([architecture]) == CategoryEnum.UNKNOWN


def test_multimodal_and_exaone_rename():
    assert is_multimodal_model(["KimiK3ForConditionalGeneration"]) is True
    assert is_multimodal_model(["Cosmos3EdgeForConditionalGeneration"]) is True

    # vLLM renamed ExaoneMoE to ExaoneMoe in v0.27.1; both spellings must work.
    assert detect_model_type(["ExaoneMoEForCausalLM"]) == CategoryEnum.LLM
    assert detect_model_type(["ExaoneMoeForCausalLM"]) == CategoryEnum.LLM

    # Draft models are never deployed standalone, so vLLM's speculative
    # decoding group stays out of the list.
    for architecture in [
        "Gemma4DSparkModel",
        "K3DSparkModel",
        "InklingMTPModel",
        "KimiK3MTPModel",
    ]:
        assert detect_model_type([architecture]) == CategoryEnum.UNKNOWN

# Synced with https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/models/registry.py
# Update these when the builtin vLLM is updated
# NOTE: entries are only added/renamed here, never removed, so that older vLLM
# versions and other backends (SGLang, Ascend MindIE) keep recognizing them.
# List of supported model architectures for the default version of the vLLM backend
# TODO version-aware support list
from typing import List

from gpustack.schemas.models import CategoryEnum

_TEXT_GENERATION_MODELS = [
    # [Decoder-only]
    "AliceAIForCausalLM",
    "ApertusForCausalLM",
    "AquilaModel",
    "AquilaForCausalLM",
    "ArceeForCausalLM",
    "ArcticForCausalLM",
    "AXK1ForCausalLM",
    "MiniMaxForCausalLM",
    "MiniMaxText01ForCausalLM",
    "MiniMaxM1ForCausalLM",
    "BaiChuanForCausalLM",
    "BaichuanForCausalLM",
    "BailingMoeForCausalLM",
    "BailingMoeV2ForCausalLM",
    "BailingMoeV2_5ForCausalLM",
    "BailingMoeV3ForCausalLM",
    "BambaForCausalLM",
    "BeamForCausalLM",
    "BloomForCausalLM",
    "ChatGLMModel",
    "ChatGLMForConditionalGeneration",
    "CohereForCausalLM",
    "Cohere2ForCausalLM",
    "CwmForCausalLM",
    "DbrxForCausalLM",
    "DeepseekForCausalLM",
    "DeepseekV2ForCausalLM",
    "DeepseekV3ForCausalLM",
    "DeepseekV32ForCausalLM",
    "DomynEdgeForCausalLM",
    "DoryForCausalLM",
    "Dots1ForCausalLM",
    "Ernie4_5_ForCausalLM",
    "Ernie4_5ForCausalLM",  # Note: New class for "Ernie4_5_ForCausalLM"
    "Ernie4_5_MoeForCausalLM",
    "ExaoneForCausalLM",
    "Exaone4ForCausalLM",
    "ExaoneMoEForCausalLM",  # Note: Renamed to "ExaoneMoeForCausalLM" in vLLM v0.27.1
    "ExaoneMoeForCausalLM",
    "Fairseq2LlamaForCausalLM",
    "FalconForCausalLM",
    "FalconMambaForCausalLM",
    "FalconH1ForCausalLM",
    "FlexOlmoForCausalLM",
    "FlintForCausalLM",
    "GemmaForCausalLM",
    "Gemma2ForCausalLM",
    "Gemma3ForCausalLM",
    "Gemma3nForCausalLM",
    "Qwen3NextForCausalLM",
    "Qwen4ExpForCausalLM",
    "GlmForCausalLM",
    "Glm4ForCausalLM",
    "Glm4MoeForCausalLM",
    "Glm4MoeLiteForCausalLM",
    "Glm5NextForCausalLM",
    "GlmMoeDsaForCausalLM",
    "GptOssForCausalLM",
    "GPT2LMHeadModel",
    "GPTBigCodeForCausalLM",
    "GPTJForCausalLM",
    "GPTNeoXForCausalLM",
    "GraniteForCausalLM",
    "GraniteMoeForCausalLM",
    "GraniteMoeHybridForCausalLM",
    "GraniteMoeSharedForCausalLM",
    "GraniteMoeSWAForCausalLM",
    "GraniteSWAForCausalLM",
    "GritLM",
    "Grok1ModelForCausalLM",
    "Grok1ForCausalLM",
    "HunYuanMoEV1ForCausalLM",
    "HunYuanDenseV1ForCausalLM",
    "HCXVisionForCausalLM",
    "InternLMForCausalLM",
    "InternLM2ForCausalLM",
    "InternLM2VEForCausalLM",
    "InternLM3ForCausalLM",
    "IQuestCoderForCausalLM",
    "IQuestLoopCoderForCausalLM",
    "JAISLMHeadModel",
    "JambaForCausalLM",
    "K2HorizonForCausalLM",
    "KimiLinearForCausalLM",
    "Lfm2ForCausalLM",
    "Lfm2MoeForCausalLM",
    "Lfm3ForCausalLM",
    "LlamaForCausalLM",
    "LLaMAForCausalLM",
    "Llama4ForCausalLM",
    "LongcatFlashForCausalLM",
    "LongcatFlashNgramForCausalLM",
    "MambaForCausalLM",
    "Mamba2ForCausalLM",
    "MellumForCausalLM",
    "MiniCPMForCausalLM",
    "MiniCPM3ForCausalLM",
    "MiniCPM5MoEForCausalLM",
    "MiniMaxForCausalLM",
    "MiniMaxText01ForCausalLM",
    "MiniMaxM1ForCausalLM",
    "MiniMaxM2ForCausalLM",
    "MiniMaxM3SparseForCausalLM",
    "MistralForCausalLM",
    "MixtralForCausalLM",
    "MotifForCausalLM",
    "QuantMixtralForCausalLM",
    "MptForCausalLM",
    "MPTForCausalLM",
    "MuseGlimmerForCausalLM",
    "MiMoForCausalLM",
    "MiMoV2FlashForCausalLM",
    "NemotronForCausalLM",
    "NemotronHForCausalLM",
    "NemotronHPuzzleForCausalLM",
    "NemotronLabsDiffusionForCausalLM",
    "NemotronLabsDiffusionModel",
    "OlmoForCausalLM",
    "Olmo2ForCausalLM",
    "Olmo3ForCausalLM",
    "OlmoeForCausalLM",
    "OPTForCausalLM",
    "OrionForCausalLM",
    "OuroForCausalLM",
    "PanguEmbeddedForCausalLM",
    "PanguProMoEV2ForCausalLM",
    "PanguUltraMoEForCausalLM",
    "PersimmonForCausalLM",
    "PhiForCausalLM",
    "Phi3ForCausalLM",
    "Phi3SmallForCausalLM",
    "PhiMoEForCausalLM",
    "Phi4FlashForCausalLM",
    "Plamo2ForCausalLM",
    "QWenLMHeadModel",
    "Qwen2ForCausalLM",
    "Qwen2MoeForCausalLM",
    "Qwen3ForCausalLM",
    "Qwen3MoeForCausalLM",
    "Qwen3_5ForCausalLM",
    "Qwen3_5MoeForCausalLM",
    "RWForCausalLM",
    "RicursiveForCausalLM",
    "SeedOssForCausalLM",
    "Step1ForCausalLM",
    "Step3TextForCausalLM",
    "Step3p5ForCausalLM",
    "Step5ForCausalLM",
    "StableLMEpochForCausalLM",
    "StableLmForCausalLM",
    "Starcoder2ForCausalLM",
    "SolarForCausalLM",
    "TeleChat2ForCausalLM",
    "TeleFLMForCausalLM",
    "UnlimitedOCR2TextForCausalLM",
    "XverseForCausalLM",
    "Zamba2ForCausalLM",
    "ZayaForCausalLM",
    "AfmoeForCausalLM",
    "Cohere2MoeForCausalLM",
    "DeepseekV4ForCausalLM",
    "Gemma4ForCausalLM",
    "HCXVisionV2ForCausalLM",
    "HrmTextForCausalLM",
    "HYV3ForCausalLM",
    "HYV4ForCausalLM",
    "HYV4FlashForCausalLM",
    "HyperCLOVAXForCausalLM",
    "InklingForCausalLM",
    "InklingForConditionalGeneration",
    "Jais2ForCausalLM",
    "LagunaForCausalLM",
    "MiMoV2ForCausalLM",
    "Ministral3ForCausalLM",
    "MistralLarge3ForCausalLM",
    "MistralLarge4ForCausalLM",
    "OlmoHybridForCausalLM",
    "Param2MoEForCausalLM",
    "Plamo3ForCausalLM",
    "Rnj1ForCausalLM",
    "SarvamMLAForCausalLM",
    "SarvamMoEForCausalLM",
    "TeleChatForCausalLM",
    "TeleChat3ForCausalLM",
    # [Encoder-decoder]
    "BartModel",
    "BartForConditionalGeneration",
    "MBartForConditionalGeneration",
]

_EMBEDDING_MODELS = [
    # [Text-only]
    "BertForMaskedLM",
    "BertModel",
    "BertSpladeSparseEmbeddingModel",
    "HF_ColBERT",
    "ColBERTModernBertModel",
    "ColBERTJinaRobertaModel",
    "DeciLMForCausalLM",
    "DeepseekV3BidirectionalModel",
    "Gemma2Model",
    "Gemma3TextModel",
    # "GlmForCausalLM", # Registered in _TEXT_GENERATION_MODELS
    "GPT2ForSequenceClassification",
    # "GritLM",
    "GteModel",
    "GteNewModel",
    "InternLM2ForRewardModel",
    "JambaForSequenceClassification",
    "Lfm2BidirectionalModel",
    "LlamaBidirectionalModel",
    "LlamaModel",
    # "AquilaModel", # Registered in _TEXT_GENERATION_MODELS
    # "AquilaForCausalLM", # Registered in _TEXT_GENERATION_MODELS
    # "InternLMForCausalLM", # Registered in _TEXT_GENERATION_MODELS
    # "InternLM3ForCausalLM", # Registered in _TEXT_GENERATION_MODELS
    # "LlamaForCausalLM", # Registered in _TEXT_GENERATION_MODELS
    # "LLaMAForCausalLM", # Registered in _TEXT_GENERATION_MODELS
    # "MistralForCausalLM", # Registered in _TEXT_GENERATION_MODELS
    # "XverseForCausalLM", # Registered in _TEXT_GENERATION_MODELS
    "MistralModel",
    "ModernBertModel",
    "NomicBertModel",
    # "Phi3ForCausalLM", # Registered in _TEXT_GENERATION_MODELS
    "Qwen2Model",
    # "Qwen2ForCausalLM", # Registered in _TEXT_GENERATION_MODELS
    "Qwen2ForRewardModel",
    "Qwen2ForProcessRewardModel",
    "RobertaForMaskedLM",
    "RobertaModel",
    # "TeleChat2ForCausalLM", # Registered in _TEXT_GENERATION_MODELS
    "VoyageQwen3BidirectionalEmbedModel",
    "XLMRobertaModel",
    "BgeM3EmbeddingModel",
    # [Multimodal]
    # "LlavaNextForConditionalGeneration", # Registered in _TEXT_GENERATION_MODELS
    # "Phi3VForCausalLM",
    # "Qwen2VLForConditionalGeneration", # Registered in _TEXT_GENERATION_MODELS
    "CLIPModel",
    "EmbeddingGemma2Model",
    "ColUltraVBertForRetrieval",
    "UltraVBertModel",
    "ModernVBertModel",
    "ColModernVBertForRetrieval",
    "ColQwen3",
    "OpsColQwen3Model",
    "Qwen3VLNemotronEmbedModel",
    "SiglipModel",
    "LlamaNemotronVLModel",
    "PrithviGeoSpatialMAE",
    "Terratorch",
    "ErnieModel",
    "JinaEmbeddingsV5Model",
    "ColBERTLfm2Model",
    "ColPaliForRetrieval",
    "ColQwen3_5",
]

_CROSS_ENCODER_MODELS = [
    "BertForSequenceClassification",
    "BertForTokenClassification",
    "ClefFlashForJointSchema",
    "ClefOmniForJointSchema",
    "D3ForSequenceClassification",
    "GteNewForSequenceClassification",
    "GteForSequenceClassification",
    "RobertaForSequenceClassification",
    "RobertaForTokenClassification",
    "XLMRobertaForSequenceClassification",
    "XLMRobertaForTokenClassification",
    "ModernBertForSequenceClassification",
    "ModernBertForTokenClassification",
    "Qwen3ForSequenceClassification",
    "Qwen3VLForSequenceClassification",
    "JinaVLForRanking",
    "LlamaBidirectionalForSequenceClassification",
    "LlamaNemotronVLForSequenceClassification",
    "ErnieForTokenClassification",
    "ErnieForSequenceClassification",
    "Qwen3ASRForcedAlignerForTokenClassification",
    "OpenAIPrivacyFilterForTokenClassification",
    "JinaForRanking",
    "ShieldGemma2ForImageClassification",
]

_MULTIMODAL_MODELS = [
    # [Decoder-only]
    "Alpamayo2Super",
    "AriaForConditionalGeneration",
    "AudioFlamingo3ForConditionalGeneration",
    "MusicFlamingoForConditionalGeneration",
    "AyaVisionForConditionalGeneration",
    "BailingMoeV3VLForConditionalGeneration",
    "BeeForConditionalGeneration",
    "Blip2ForConditionalGeneration",
    "ChameleonForConditionalGeneration",
    "Cohere2VisionForConditionalGeneration",
    "CohereCompassForConditionalGeneration",
    "Cosmos3ForConditionalGeneration",
    "Cosmos3EdgeForConditionalGeneration",
    "DeepseekV4ForConditionalGeneration",
    "DeepseekV41ForCausalLM",
    "DeepseekVLV2ForCausalLM",
    "DeepseekOCRForCausalLM",
    "DeepseekOCR2ForCausalLM",
    "Dots3NoteForCausalLM",
    "UnlimitedOCRForCausalLM",
    "DotsOCRForCausalLM",
    "Eagle2_5_VLForConditionalGeneration",
    "Ernie4_5_VLMoeForConditionalGeneration",
    "FuyuForCausalLM",
    "Gemma3ForConditionalGeneration",
    "Gemma3nForConditionalGeneration",
    "GLM4VForCausalLM",
    "Glm4vForConditionalGeneration",
    "Glm4v_moeForConditionalGeneration",
    "Glm4vMoeForConditionalGeneration",  # Note: New class for "Glm4v_moeForConditionalGeneration"
    "Glm5NextForConditionalGeneration",
    "GlmOcrForConditionalGeneration",
    "H2OVLChatModel",
    "HunYuanVLForConditionalGeneration",
    "StepVLForConditionalGeneration",
    "InternVLChatModel",
    "NemotronH_Nano_VL_V2",
    "InternS1ForConditionalGeneration",
    "InternVLForConditionalGeneration",
    "InternS1ProForConditionalGeneration",
    "InternS2MobiusForConditionalGeneration",
    "Idefics3ForConditionalGeneration",
    "IsaacForConditionalGeneration",
    "SmolVLMForConditionalGeneration",
    "KananaVForConditionalGeneration",
    "KeyeForConditionalGeneration",
    "KeyeVL1_5ForConditionalGeneration",
    "RadioMBartPrefixForCausalLM",
    "RForConditionalGeneration",
    "KimiVLForConditionalGeneration",
    "KimiK25ForConditionalGeneration",
    "KimiK3ForConditionalGeneration",
    "KimiK31ForConditionalGeneration",
    "MuseGlimmerForConditionalGeneration",
    "MuseSparkForConditionalGeneration",
    "LightOnOCRForConditionalGeneration",
    "Lfm2VlForConditionalGeneration",
    "Lfm3AudioForConditionalGeneration",
    "Lfm3OmniForConditionalGeneration",
    "Lfm3VlForConditionalGeneration",
    "Llama_Nemotron_Nano_VL",
    "Llama4ForConditionalGeneration",
    "LlavaForConditionalGeneration",
    "LlavaNextForConditionalGeneration",
    "LlavaNextVideoForConditionalGeneration",
    "LlavaOnevisionForConditionalGeneration",
    "LlavaOnevision2ForConditionalGeneration",
    "MantisForConditionalGeneration",
    "MiDashengLMModel",
    "MossAudioModel",
    "MiniMaxVL01ForConditionalGeneration",
    "MiniMaxM3SparseForConditionalGeneration",
    "MiniCPMO",
    "MiniCPMOcrForConditionalGeneration",
    "MiniCPMV",
    "Mistral3ForConditionalGeneration",
    "MolmoForCausalLM",
    "Molmo2ForConditionalGeneration",
    "NVLM_D",
    "OpenPanguVLForConditionalGeneration",
    "Ovis",
    "Ovis2_5",
    "Ovis2_6ForCausalLM",
    "Ovis2_6_MoeForCausalLM",
    "PaddleOCRVLForConditionalGeneration",
    "PaliGemmaForConditionalGeneration",
    "Phi3VForCausalLM",
    "Phi4MMForCausalLM",
    "Phi4MultimodalForCausalLM",
    "PixtralForConditionalGeneration",
    "QwenVLForConditionalGeneration",
    "Qwen2VLForConditionalGeneration",
    "Qwen2_5_VLForConditionalGeneration",
    "Qwen2AudioForConditionalGeneration",
    "Qwen2_5OmniModel",
    "Qwen2_5OmniForConditionalGeneration",
    "Qwen2_5OmniThinkerForConditionalGeneration",
    "Qwen3OmniMoeForConditionalGeneration",
    "Qwen3OmniMoeThinkerForConditionalGeneration",
    "Qwen3VLForConditionalGeneration",
    "Qwen3VLMoeForConditionalGeneration",
    "Qwen3_5ForConditionalGeneration",
    "Qwen3_5MoeForConditionalGeneration",
    "Qwen3_5ForSlotDecision",
    "Qwen4ExpForConditionalGeneration",
    "Qwen4MoeForConditionalGeneration",
    "HYV4FlashVLForConditionalGeneration",
    "HYV4VLForConditionalGeneration",
    "UltravoxModel",
    "SkyworkR1VChatModel",
    "Step3VLForConditionalGeneration",
    "Step3p7ForConditionalGeneration",
    "Step5ForConditionalGeneration",
    "TarsierForConditionalGeneration",
    "Tarsier2ForConditionalGeneration",
    "VoxtralStreamingGeneration",
    # [Encoder-decoder]
    "Florence2ForConditionalGeneration",
    "MllamaForConditionalGeneration",
    "Llama4ForConditionalGeneration",
    "SkyworkR1VChatModel",
    "NemotronParseForConditionalGeneration",
    "BagelForConditionalGeneration",
    "Cheers",
    "CheersForConditionalGeneration",
    "Exaone4_5_ForConditionalGeneration",
    "Gemma4ForConditionalGeneration",
    "Gemma4UnifiedForConditionalGeneration",
    "DiffusionGemmaForBlockDiffusion",
    "Granite4VisionForConditionalGeneration",
    "GraniteDoclingForConditionalGeneration",
    "Moondream3ForCausalLM",
    "HfMoondream",
    "Inkling2ForConditionalGeneration",
    "Inkling2LoopForConditionalGeneration",
    "InternS2PreviewForConditionalGeneration",
    "MiMoV2OmniForCausalLM",
    "MiniCPMV4_6ForConditionalGeneration",
    "MiniCPMV4_7ForConditionalGeneration",
    "MoonshotKimiaForCausalLM",
    "MossTranscribeDiarizeForConditionalGeneration",
    "NemotronH_Nano_Omni_Reasoning_V3",
    "NemotronH_Super_Omni_Reasoning_V3",
    "NemotronH_Omni_Reasoning_V3",
    "Nemotron4ForConditionalGeneration",
    "OpenCUAForConditionalGeneration",
    "OpenVLAForActionPrediction",
    "Phi4ForCausalLMV",
    "QianfanOCRForConditionalGeneration",
]

_SPEECH_TO_TEXT_MODELS = [
    "FireRedASR2ForConditionalGeneration",
    "FunASRForConditionalGeneration",
    "FunAudioChatForConditionalGeneration",
    "GlmAsrForConditionalGeneration",
    "GraniteSpeechForConditionalGeneration",
    "GraniteSpeechPlusForConditionalGeneration",
    "Qwen3ASRForConditionalGeneration",
    "Qwen3ASRRealtimeGeneration",
    "VoxtralForConditionalGeneration",
    "VoxtralRealtimeGeneration",
    "WhisperForConditionalGeneration",
    "CohereAsrForConditionalGeneration",
    "FireRedLIDForConditionalGeneration",
    "VibeVoiceAsrForConditionalGeneration",
    "OmniASRForConditionalGeneration",
    "CanaryForConditionalGeneration",
    "MingV3ASRForConditionalGeneration",
    "Nemotron3_5TranscribeForConditionalGeneration",
]

_TEXT_TO_SPEECH_MODELS = [
    "Qwen3TTSForConditionalGeneration",
]

_TRANSFORMERS_SUPPORTED_MODELS = [
    # Text generation models
    "Kolibri1ForCausalLM",
    "ModernBertDecoderForCausalLM",
    "NanbeigeForCausalLM",
    "SmolLM3ForCausalLM",
    "VaultGemmaForCausalLM",
    "YoutuForCausalLM",
    # Multimodal models
    "Emu3ForConditionalGeneration",
]


_TRANSFORMERS_BACKEND_TEXT_GENERATION_MODELS = [
    "TransformersModel",
    "TransformersForCausalLM",
    "TransformersMoEForCausalLM",
]

_TRANSFORMERS_BACKEND_MULTIMODAL_MODELS = [
    "TransformersForMultimodalLM",
    "TransformersMultiModalForCausalLM",
    "TransformersMultiModalMoEForCausalLM",
]

_TRANSFORMERS_BACKEND_EMBEDDING_MODELS = [
    "TransformersEmbeddingModel",
    "TransformersMoEEmbeddingModel",
    "TransformersMultiModalEmbeddingModel",
]

_TRANSFORMERS_BACKEND_CROSS_ENCODER_MODELS = [
    "TransformersForSequenceClassification",
    "TransformersMoEForSequenceClassification",
    "TransformersMultiModalForSequenceClassification",
]

_TRANSFORMERS_BACKEND_SPEECH_TO_TEXT_MODELS = [
    "TransformersMultiModalForTranscription",
]

_LLM_MODELS = (
    _TEXT_GENERATION_MODELS
    + _MULTIMODAL_MODELS
    + _TRANSFORMERS_SUPPORTED_MODELS
    + _TRANSFORMERS_BACKEND_TEXT_GENERATION_MODELS
    + _TRANSFORMERS_BACKEND_MULTIMODAL_MODELS
)

_EMBEDDING_MODELS = _EMBEDDING_MODELS + _TRANSFORMERS_BACKEND_EMBEDDING_MODELS

_RERANKER_MODELS = _CROSS_ENCODER_MODELS + _TRANSFORMERS_BACKEND_CROSS_ENCODER_MODELS

_SPEECH_TO_TEXT_MODELS = (
    _SPEECH_TO_TEXT_MODELS + _TRANSFORMERS_BACKEND_SPEECH_TO_TEXT_MODELS
)


def detect_model_type(architectures: List[str]) -> CategoryEnum:
    """
    Detect the model type based on the architectures.

    Args:
        architectures: List of model architecture names.

    Returns:
        The detected model category.
    """
    for architecture in architectures or []:
        if architecture in _EMBEDDING_MODELS:
            return CategoryEnum.EMBEDDING
        if architecture in _RERANKER_MODELS:
            return CategoryEnum.RERANKER
        if architecture in _SPEECH_TO_TEXT_MODELS:
            return CategoryEnum.SPEECH_TO_TEXT
        if architecture in _TEXT_TO_SPEECH_MODELS:
            return CategoryEnum.TEXT_TO_SPEECH
        if architecture in _LLM_MODELS:
            return CategoryEnum.LLM
    return CategoryEnum.UNKNOWN


def is_multimodal_model(architectures: List[str]) -> bool:
    """
    Check if the model is a multimodal model based on the architectures.

    Args:
        architectures: List of model architecture names.

    Returns:
        True if the model is multimodal, False otherwise.
    """
    for architecture in architectures or []:
        if architecture in _MULTIMODAL_MODELS:
            return True
    return False

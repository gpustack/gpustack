import math
import re
from typing import Any, Mapping, Optional

from gpustack.schemas.model_usage import USAGE_QUANTITY_MAX

# Audio endpoints (path after ``/v1/`` or ``/v1-openai/``).
AUDIO_SPEECH_ENDPOINTS = frozenset({"audio/speech"})


def _seconds_to_ms(value: Any) -> Optional[int]:
    """Convert a positive duration in seconds into bounded integer milliseconds."""
    if value is None or isinstance(value, bool):
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(seconds) or seconds <= 0:
        return None
    if seconds >= USAGE_QUANTITY_MAX / 1000.0:
        return USAGE_QUANTITY_MAX
    try:
        ms = int(round(seconds * 1000))
    except (OverflowError, ValueError):
        return USAGE_QUANTITY_MAX
    return min(max(ms, 0), USAGE_QUANTITY_MAX)


def parse_audio_speech_characters(params: Optional[Mapping[str, Any]]) -> int:
    """Count Unicode characters in a ``/v1/audio/speech`` request ``input`` field."""
    if not params or not isinstance(params, Mapping):
        return 0
    text = params.get("input")
    if not isinstance(text, str) or not text:
        return 0
    return min(len(text), USAGE_QUANTITY_MAX)


def parse_audio_transcription_duration_ms(
    payload: Optional[Mapping[str, Any]],
) -> Optional[int]:
    """Extract transcribed audio duration in milliseconds from a JSON response.

    Supports OpenAI's newer ``usage.seconds`` field (``gpt-4o-transcribe``),
    Whisper's top-level ``duration`` field (``verbose_json``), and falls back
    to the maximum ``segments[].end`` timestamp when present. Returns ``None``
    when the response carries no parseable duration (unknown duration).
    """
    if not payload or not isinstance(payload, Mapping):
        return None

    usage = payload.get("usage")
    if isinstance(usage, Mapping):
        duration_ms = _seconds_to_ms(usage.get("seconds"))
        if duration_ms is not None and duration_ms > 0:
            return duration_ms

    duration_ms = _seconds_to_ms(payload.get("duration"))
    if duration_ms is not None and duration_ms > 0:
        return duration_ms

    segments = payload.get("segments")
    if isinstance(segments, list):
        max_end_ms = 0
        for segment in segments:
            if isinstance(segment, Mapping):
                end_ms = _seconds_to_ms(segment.get("end"))
                if end_ms is not None and end_ms > max_end_ms:
                    max_end_ms = end_ms
        if max_end_ms > 0:
            return max_end_ms

    return None


# SRT / WebVTT timestamp pattern: ``HH:MM:SS,mmm``, ``HH:MM:SS.mmm``, or ``MM:SS.mmm``.
_SUBTITLE_TIMESTAMP_RE = re.compile(r"(?:(\d{1,3}):)?(\d{2}):(\d{2})[.,](\d{3})")


def parse_audio_subtitle_duration_ms(text: Optional[str]) -> Optional[int]:
    """Approximate audio duration (ms) from the last timestamp in SRT/VTT text."""
    if not text or not isinstance(text, str):
        return None
    # Only scan the tail window so huge transcripts stay O(1) in CPU/memory.
    window = text[-16384:] if len(text) > 16384 else text
    max_ms = 0
    for match in _SUBTITLE_TIMESTAMP_RE.finditer(window):
        hours = int(match.group(1)) if match.group(1) else 0
        minutes = int(match.group(2))
        seconds = int(match.group(3))
        millis = int(match.group(4))
        total_ms = ((hours * 3600 + minutes * 60 + seconds) * 1000) + millis
        if total_ms > max_ms:
            max_ms = total_ms
    if max_ms <= 0:
        return None
    return min(max_ms, USAGE_QUANTITY_MAX)


def compute_audio_speech_usage(characters: Optional[int]) -> int:
    """Bound a TTS character count to the BIGINT storage range."""
    if characters is None or isinstance(characters, bool):
        return 0
    return min(max(int(characters), 0), USAGE_QUANTITY_MAX)


def compute_audio_transcription_usage(duration_ms: Optional[int]) -> Optional[int]:
    """Bound an STT audio duration (ms) to the BIGINT range, preserving ``None``."""
    if duration_ms is None or isinstance(duration_ms, bool):
        return None
    return min(max(int(duration_ms), 0), USAGE_QUANTITY_MAX)


def audio_ms_to_seconds(duration_ms: Optional[int]) -> float:
    """Convert stored millisecond audio duration to API-facing seconds."""
    if not duration_ms or duration_ms <= 0:
        return 0.0
    return round(duration_ms / 1000.0, 2)


def audio_ms_to_optional_seconds(duration_ms: Optional[int]) -> Optional[float]:
    """Convert nullable per-request millisecond audio duration to seconds or ``None``."""
    if duration_ms is None:
        return None
    if duration_ms <= 0:
        return 0.0
    return round(duration_ms / 1000.0, 2)

import re
from dataclasses import dataclass
from typing import Any, List, Mapping, Optional, Tuple

from pydantic import BaseModel
from openai.types.image import Image

from gpustack.schemas.model_usage import USAGE_QUANTITY_MAX

# Inference endpoints (path after ``/v1/``) whose usage is metered in images.
IMAGE_GENERATION_ENDPOINTS = frozenset({"images/generations", "images/edits"})

# ``1024x1024`` / ``1792X1024``. OpenAI-compatible backends also accept
# ``auto`` and backend-specific presets, which carry no pixel dimensions.
_IMAGE_SIZE_PATTERN = re.compile(r"^\s*(\d{1,6})\s*[xX*]\s*(\d{1,6})\s*$")


class ImageData(BaseModel):
    index: int
    object: str
    progress: float
    b64_json: Optional[str] = None
    finish_reason: Optional[str] = None


class ImageGenerationChunk(BaseModel):
    created: int
    object: str
    model: Optional[str] = None
    data: List[ImageData] = []
    usage: Optional[dict] = None


class ImagesResponse(BaseModel):
    created: int

    data: Optional[List[Image]] = None

    usage: Optional[dict] = None


@dataclass(frozen=True)
class ImageRequestParams:
    """The billing-relevant parameters of an image generation request.

    Captured by the inference proxy before the request is forwarded, so the
    usage middleware can meter the response without re-reading (possibly
    multipart) request bodies.
    """

    n: int = 1
    size: Optional[str] = None
    # Explicit ``width`` / ``height`` override the matching side of ``size``
    # (SGLang diffusion does this), so they are kept separately.
    width: Optional[int] = None
    height: Optional[int] = None

    @classmethod
    def from_mapping(cls, params: Optional[Mapping[str, Any]]) -> "ImageRequestParams":
        """Build from a JSON body or a form, tolerating missing / malformed values.

        Args:
            params: The request's JSON body or form fields.

        Returns:
            The parsed parameters; ``n`` falls back to the OpenAI default of 1.
        """
        if not params:
            return cls()
        try:
            n = int(params.get("n") or 1)
        except (TypeError, ValueError):
            n = 1
        size = params.get("size")
        return cls(
            n=max(n, 1),
            size=size if isinstance(size, str) else None,
            width=_positive_int(params.get("width")),
            height=_positive_int(params.get("height")),
        )

    def dimensions(self) -> Optional[Tuple[int, int]]:
        """The rendered ``(width, height)``, or ``None`` when not concrete.

        ``width`` / ``height`` win over the matching side of ``size``.
        """
        width, height = parse_image_size(self.size) or (None, None)
        width = self.width or width
        height = self.height or height
        if width is None or height is None:
            return None
        return width, height


def _positive_int(value: Any) -> Optional[int]:
    """A positive integer request field (JSON number or form string), else None."""
    if isinstance(value, bool):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def parse_image_size(size: Optional[str]) -> Optional[Tuple[int, int]]:
    """Parse a ``WIDTHxHEIGHT`` image size.

    Args:
        size: The ``size`` request parameter.

    Returns:
        ``(width, height)``, or ``None`` when the value is absent, symbolic
        (``auto``) or not a positive pixel size.
    """
    if not size:
        return None
    match = _IMAGE_SIZE_PATTERN.match(size)
    if not match:
        return None
    width, height = int(match.group(1)), int(match.group(2))
    if width <= 0 or height <= 0:
        return None
    return width, height


def compute_image_usage(
    params: Optional[ImageRequestParams], generated_count: Optional[int] = None
) -> Tuple[int, int]:
    """Derive the metered image quantities for one image generation request.

    Args:
        params: Parameters of the request, or ``None`` when they were not captured.
        generated_count: Number of images the backend actually returned, when
            the response exposes it. It takes precedence over the requested
            ``n`` because a backend may return fewer images than asked for.

    Returns:
        ``(image_count, image_pixel_count)``. The pixel count is 0 when the
        request names no concrete width and height.
    """
    params = params or ImageRequestParams()
    count = generated_count if generated_count is not None else params.n
    # ``n`` is client input: bound it to what the usage columns can hold.
    count = min(max(count, 0), USAGE_QUANTITY_MAX)
    dimensions = params.dimensions()
    if dimensions is None:
        return count, 0
    width, height = dimensions
    return count, min(count * width * height, USAGE_QUANTITY_MAX)


def finished_image_indexes(chunk: Mapping[str, Any]) -> List[int]:
    """Indexes of the images a streamed image generation chunk completes.

    Image streams report per-image progress; an image is done once its
    ``finish_reason`` is set.

    Args:
        chunk: One decoded ``data:`` payload of an image generation stream.

    Returns:
        The ``index`` of every image the chunk marks as finished.
    """
    data = chunk.get("data")
    if not isinstance(data, list):
        return []
    return [
        item.get("index", 0)
        for item in data
        if isinstance(item, Mapping) and item.get("finish_reason")
    ]


# OpenAI's streamed image events: one per finished image, no ``data`` list.
_COMPLETED_IMAGE_EVENTS = frozenset(
    {"image_generation.completed", "image_edit.completed"}
)


def terminal_image_count(chunk: Mapping[str, Any]) -> int:
    """Images delivered by a final image frame that has no ``finish_reason``.

    vLLM-Omni ends a stream with one ``{"type": "image", "data": [...]}``
    frame holding every image; OpenAI sends one ``image_*.completed`` event
    per image. Neither marks images with ``finish_reason``.

    Args:
        chunk: One decoded ``data:`` payload of an image generation stream.

    Returns:
        The number of images the frame delivers, 0 for any other chunk.
    """
    kind = chunk.get("type")
    if kind in _COMPLETED_IMAGE_EVENTS:
        return 1
    if kind == "image":
        data = chunk.get("data")
        if isinstance(data, list):
            return sum(1 for item in data if isinstance(item, Mapping))
    return 0

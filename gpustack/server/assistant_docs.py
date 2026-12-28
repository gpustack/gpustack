"""Provide deployment guides and search the bundled MkDocs Material index offline."""

import html
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Literal, Optional
from urllib.parse import unquote

from starlette.concurrency import run_in_threadpool

_HELP_DIR = Path(__file__).resolve().parents[1] / "help"
_MISSING = "Offline documentation index is not installed in this server build."
_PREFIXES = {"en": "/help/", "zh": "/help/zh/"}
_CJK_CHARS = r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_CJK = re.compile(f"[{_CJK_CHARS}]")
_TOKEN = re.compile(
    rf"(?P<cjk>[{_CJK_CHARS}]+)|"
    r"(?P<technical>(?<![a-z0-9])sm\s+\d+(?:\.\d+)?|"
    r"--[a-z0-9][a-z0-9_-]*|[a-z0-9]+(?:[-_.][a-z0-9]+)+)|"
    r"(?P<word>[a-z0-9]+)",
    re.I,
)
_TAGS = re.compile(r"<(?:/?[A-Za-z][^>]*|!--[\s\S]*?--)>")
_INVALID_LOCATION = re.compile(r"\.\.|[\\:?\x00-\x1f\x7f-\x9f]|^//")
_STOP_WORDS = frozenset(
    "a an and are can do for how in is it of on or set the to use what with".split()
)
_FIELD_WEIGHTS = (5.0, 2.5, 1.0)
_EXACT_WEIGHT = 6
_CACHE_LOCK = Lock()


def _clean(text: str) -> str:
    # Material can insert zero-width word boundaries into Han text.
    return " ".join(html.unescape(_TAGS.sub(" ", text)).replace("\u200b", "").split())


def _normalize(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    for suffix in ("ing", "ed", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def _tokens(text: str):
    """Yield each indexed term and its span in the source text."""
    for match in _TOKEN.finditer(text):
        start, end = match.span()
        word = match[0].lower()
        if match.lastgroup == "cjk":
            for i, char in enumerate(word):
                yield char, start + i, start + i + 1
                if i + 1 < len(word):
                    yield word[i : i + 2], start + i, start + i + 2
        elif match.lastgroup == "technical":
            yield "=" + " ".join(word.split()), start, end
            for part in re.finditer(r"[a-z0-9]+", word):
                if part[0] not in _STOP_WORDS:
                    yield _normalize(part[0]), start + part.start(), start + part.end()
        elif word not in _STOP_WORDS:
            yield _normalize(word), start, end


@dataclass(frozen=True)
class _Section:
    location: str
    title: str
    category: str
    text: str
    lang: str

    def metadata(self) -> dict:
        return {
            "location": self.location,
            "title": self.title,
            "category": self.category,
            "url": _PREFIXES[self.lang] + self.location,
        }


@dataclass
class _Index:
    sections: dict[str, _Section]
    pages: dict[str, list[_Section]]
    postings: dict[str, dict[str, float]]
    idf: dict[str, float]
    categories: set[str]


_CACHE: dict[tuple[Path, str], tuple[int, int, _Index]] = {}


def _sections(rows: list, lang: str) -> dict[str, _Section]:
    titles = {row["location"]: _clean(row["title"]) for row in rows}
    sections = {}
    for row in rows:
        location = row["location"]
        page, anchor, _ = location.partition("#")
        title = titles[location]
        if anchor and titles.get(page):
            title = f"{titles[page]} > {title}"
        sections[location] = _Section(
            location, title, page.split("/", 1)[0], _clean(row["text"]), lang
        )
    return sections


def _build_index(sections: dict[str, _Section]) -> _Index:
    if not sections:
        raise ValueError("Documentation index contains no sections.")

    postings = defaultdict(dict)
    pages = defaultdict(list)
    fields = []
    for section in sections.values():
        page, anchor, _ = section.location.partition("#")
        if anchor:
            pages[page].append(section)
        fields.append(
            [
                Counter(token for token, _, _ in _tokens(value))
                for value in (section.title, section.location, section.text)
            ]
        )

    averages = [
        sum(sum(field.values()) for field in column) / len(sections) or 1
        for column in zip(*fields)
    ]
    for location, row in zip(sections, fields):
        for counts, average, weight in zip(row, averages, _FIELD_WEIGHTS):
            # BM25 with independent field-length normalization (k1=1.2, b=0.75).
            norm = 1.2 * (0.25 + 0.75 * sum(counts.values()) / average)
            for token, count in counts.items():
                scores = postings[token]
                scores[location] = scores.get(location, 0) + (
                    weight * count * 2.2 / (count + norm)
                )
    idf = {
        token: math.log1p((len(sections) - len(scores) + 0.5) / (len(scores) + 0.5))
        for token, scores in postings.items()
    }
    return _Index(
        sections, pages, postings, idf, {s.category for s in sections.values()} - {""}
    )


def _load_index(help_dir: Path, lang: str) -> Optional[_Index]:
    key = help_dir, lang
    root = help_dir / "zh" if lang == "zh" else help_dir
    path = root / "search" / "search_index.json"
    with _CACHE_LOCK:
        try:
            stat = path.stat()
            version = stat.st_mtime_ns, stat.st_size
            cached = _CACHE.get(key)
            if cached and cached[:2] == version:
                return cached[2]
            rows = json.loads(path.read_text(encoding="utf-8"))["docs"]
            index = _build_index(_sections(rows, lang))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            _CACHE.pop(key, None)
            return None
        _CACHE[key] = (*version, index)
        return index


def _rank(
    index: _Index,
    terms: set[str],
    category: Optional[str],
) -> list:
    scores = defaultdict(float)
    for token in sorted(terms):
        weight = index.idf.get(token, 0)
        if token.startswith("="):
            weight *= _EXACT_WEIGHT
        elif len(token) == 1 and _CJK.fullmatch(token):
            weight *= 0.2
        for location, score in index.postings.get(token, {}).items():
            section = index.sections[location]
            if not category or section.category == category:
                scores[location] += score * weight
    return sorted(scores.items(), key=lambda item: -item[1])


def _low_relevance(index: _Index, hits: list, terms: set[str]) -> bool:
    if not hits or hits[0][1] < 2.5:
        return True
    location = hits[0][0]
    exact = {token for token in terms if token.startswith("=")}
    if any(location not in index.postings.get(token, {}) for token in exact):
        return True
    informative = {token for token in terms if len(token) > 1}
    matched = sum(location in index.postings.get(token, {}) for token in informative)
    return matched < len(informative) / 2


def _clip(text: str, max_bytes: int) -> str:
    return text.encode("utf-8")[: max(0, max_bytes)].decode("utf-8", errors="ignore")


def _snippet(section: _Section, index: _Index, terms: set[str], budget: int) -> str:
    text = section.text
    best = max(
        ((token, start, end) for token, start, end in _tokens(text) if token in terms),
        key=lambda match: index.idf[match[0]]
        * (_EXACT_WEIGHT if match[0].startswith("=") else 1),
        default=None,
    )
    if best is None:
        return _clip(text[:240], budget)
    _, start, end = best
    match = text[start:end]
    # Give the term priority when the response budget leaves little room for context.
    context = max(0, budget - len(match.encode("utf-8"))) // 2
    before = _clip(text[max(0, start - 120) : start][::-1], context)[::-1]
    after = text[end : end + 120]
    return _clip(before + match + after, budget).strip()


def _json_size(value: dict) -> int:
    return len(json.dumps(value, ensure_ascii=False).encode("utf-8"))


def _search_payload(hits, terms, indexes, category, limit, budget):
    result = {"available": bool(indexes), "results": []}
    if not indexes:
        result["message"] = _MISSING
    elif category and not hits:
        categories = sorted(set().union(*(index.categories for index in indexes)))
        result["available_categories"] = categories
        while categories and _json_size(result) > budget:
            categories.pop()
    if _json_size(result) > budget:
        result.pop("message", None)
        result.pop("available_categories", None)
    if _json_size(result) > budget:
        return {}

    picked = []
    seen = set()
    for location, _, index in hits:
        if location in seen:
            continue
        section = index.sections[location]
        row = {**section.metadata(), "snippet": "", "lang": section.lang}
        result["results"].append(row)
        if _json_size(result) + 24 * len(result["results"]) > budget:
            result["results"].pop()
            continue
        seen.add(location)
        picked.append((section, index, row))
        if len(picked) == limit:
            break
    for i, (section, index, row) in enumerate(picked):
        remaining = budget - _json_size(result)
        snippet = _snippet(section, index, terms, remaining // (len(picked) - i))
        row["snippet"] = snippet
        while snippet and _json_size(result) > budget:
            snippet = snippet[:-1]
            row["snippet"] = snippet
    return result


def search_docs(
    query: str,
    *,
    category: Optional[str] = None,
    lang: Optional[str] = None,
    limit: int = 5,
    max_response_bytes: int = 1024,
    help_dir: Optional[Path] = None,
) -> dict:
    """Rank matching sections and return a bounded UTF-8 JSON result."""
    help_dir = (help_dir or _HELP_DIR).resolve()
    lang = lang or ("zh" if _CJK.search(query) else "en")
    category = category.strip().lower() if category else None
    terms = {token for token, _, _ in _tokens(query)}
    indexes = []
    hits = []
    index = _load_index(help_dir, lang) if lang in _PREFIXES else None
    if index is not None:
        indexes.append(index)
        hits.extend((*hit, index) for hit in _rank(index, terms, category))
    if lang == "zh" and (index is None or _low_relevance(index, hits, terms)):
        if english := _load_index(help_dir, "en"):
            indexes.append(english)
            hits.extend((*hit, english) for hit in _rank(english, terms, category))
    hits.sort(key=lambda hit: -hit[1])
    return _search_payload(
        hits,
        terms,
        indexes,
        category,
        min(5, max(1, limit)),
        max_response_bytes,
    )


def read_doc(
    location: str,
    *,
    lang: Optional[str] = None,
    max_bytes: int = 3072,
    help_dir: Optional[Path] = None,
) -> dict:
    """Read the indexed section for a relative location or a local help URL."""
    decoded = unquote(location)
    if _INVALID_LOCATION.search(decoded) or _INVALID_LOCATION.search(location):
        return {"available": False, "error": "Invalid documentation location."}
    for language, prefix in reversed(_PREFIXES.items()):
        if location.startswith(prefix):
            location = location[len(prefix) :]
            lang = language
            break
    location = location.lstrip("/")
    help_dir = (help_dir or _HELP_DIR).resolve()
    available = False
    for language in (lang,) if lang else ("en", "zh"):
        if (
            language not in _PREFIXES
            or (index := _load_index(help_dir, language)) is None
        ):
            continue
        available = True
        section = index.sections.get(location) or index.sections.get(unquote(location))
        if section is None:
            continue
        content = _clip(section.text, max_bytes)
        page = section.location.partition("#")[0]
        return {
            "available": True,
            **section.metadata(),
            "content": content,
            "truncated": content != section.text,
            "next_sections": [
                {"location": sibling.location, "title": sibling.title}
                for sibling in index.pages.get(page, [])
                if sibling != section
            ][:5],
        }
    return {
        "available": available,
        "error": "Documentation section not found." if available else _MISSING,
    }


async def search_docs_async(
    query: str,
    *,
    category: Optional[str] = None,
    lang: Optional[str] = None,
    limit: int = 5,
    max_response_bytes: int = 1024,
    help_dir: Optional[Path] = None,
) -> dict:
    """Search documentation with index I/O and ranking off the event loop."""
    return await run_in_threadpool(
        search_docs,
        query,
        category=category,
        lang=lang,
        limit=limit,
        max_response_bytes=max_response_bytes,
        help_dir=help_dir,
    )


async def read_doc_async(
    location: str,
    *,
    lang: Optional[str] = None,
    max_bytes: int = 3072,
    help_dir: Optional[Path] = None,
) -> dict:
    """Read documentation with path resolution and index I/O off the event loop."""
    return await run_in_threadpool(
        read_doc, location, lang=lang, max_bytes=max_bytes, help_dir=help_dir
    )


DeploymentGuideTopic = Literal[
    "standard_deploy", "pd_disaggregation", "compatibility_rules", "backend_parameters"
]

DEPLOYMENT_GUIDES = {
    "standard_deploy": (
        "1. Use get_resources to select a deployable cluster and inspect its full GPU "
        "inventory. Use get_inference_backends for its supported backend and versions. "
        "Use get_model_files to check the location and state of cached files.\n"
        "2. Search the catalog, then get_catalog_specs for the target cluster. Use "
        "model_set_id with the returned spec_index, including when name is empty. "
        "For Hugging Face or ModelScope pass the exact repo_id and optional filename "
        "(required for selecting a specific GGUF file). For worker-local files set "
        "source=local_path and pass the path as seen by the worker. The exact worker "
        "and GPU IDs come from get_resources. A cached file on one worker doesn't "
        "establish that the other workers have the file.\n"
        "3. Evaluate the intended configuration, then propose_deployment. Use a new "
        "name for a conflicting model or automatic route. Add only requested flag "
        "overrides. Report the estimates and warnings alongside the card. Static "
        "placement does not test downloads, container startup, cache connections, "
        "inference or throughput. Observe the deployment after user confirmation."
    ),
    "pd_disaggregation": (
        "Consider PD when prefill and decode have materially different load or latency "
        "requirements and have suitable accelerators and a fast KV transfer path. "
        "Prefer a standalone deployment for a single-GPU or small workload unless "
        "there is a reason to measure PD. Call resolve_pd_modes for the cluster and "
        "backend and get_cluster_topology before selecting a gather layer. Pick an "
        "explicit vendor if several partitions can host the group.\n"
        "Set config.disaggregation.mode and explicit roles.prefill, roles.decode "
        "and roles.router. Put counts on the roles and leave top-level replicas=1. "
        "For a managed mode use a router with replicas=1 and omit its backend to "
        "use the recipe's router, or specify a registered independent router backend. "
        "Use the selected router's tunable_args and avoid its platform_owned_flags. "
        "Custom mode requires manually configured connectivity. A group without "
        "a router does not register a GPUStack serving endpoint.\n"
        "Role backend_parameters replace the entire inherited flag list. Keep "
        "engine settings used for pairing (including TP and the KV layout) "
        "consistent with the selected recipe. Do not configure lora_list or "
        "scaling_schedule for PD. For a configuration change that requires "
        "rebuilding the group, plan Stop then Start with confirmation."
    ),
    "compatibility_rules": (
        "Match engine, precision and GPU architecture with the backend catalog and "
        "the target cluster's live device information. For NVIDIA, native FP8 "
        "typically requires SM 8.9+, and the platform's SGLang NVIDIA GPU filter "
        "requires SM 8.0+. FP8 support below SM 8.9 depends on the actual engine "
        "and kernels. If uncertain, warn and consider a supported checkpoint in "
        "BF16, AWQ or GPTQ. On Ascend, check the SoC/CANN combination and available "
        "backend versions for MindIE and vLLM-Ascend. A managed Ascend PD recipe "
        "applies to its declared backend only. Check the selected PD recipe and "
        "cache provider before enabling shared KV cache. Models with hybrid "
        "attention may require different local cache settings or have unsupported "
        "shared-cache integrations.\n"
        "Static sizing estimates weights, KV capacity and overhead. As a rough "
        "check, weights use parameter count times bytes per parameter, with "
        "additional runtime and quantization metadata. KV use grows with context "
        "and concurrency. Compare evaluation's bytes/GiB per replica or per PD "
        "role. Standalone resource_claim sizes one replica. Use placement_preview "
        "to check the proposed workers and devices for each instance. A preview "
        "does not reserve resources or verify engine startup."
    ),
    "backend_parameters": (
        "Supply config.parameters as a map from exact flag name to a list of argv "
        "values. Use [] for a switch and null to remove the flag. Use flag names "
        "for the selected backend and version. For vLLM, common examples are "
        "--max-model-len, --tensor-parallel-size and --gpu-memory-utilization. "
        "For SGLang, check --context-length, --tp and --mem-fraction-static. "
        "MindIE uses its own version-specific settings, such as --max-seq-len; "
        "verify the selected release's argument format. VoxBox serves audio "
        "models and does not use LLM context or tensor-parallel flags.\n"
        "Keep catalog parser flags unless explicitly changing them. GPUStack "
        "owns serving settings such as --port, --api-key and --served-model-name; "
        "leave them unset. Do not supply credentials in chat. For PD, keep "
        "platform-owned peer flags unset and check the selected mode's router "
        "metadata before adding router flags."
    ),
}

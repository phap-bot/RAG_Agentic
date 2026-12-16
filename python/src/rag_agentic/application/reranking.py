"""Shared reranking and result selection.

Ports ``internal/reranking/rerank.go``, ``image.go`` and ``mmr.go`` from
Tencent/WeKnora (see LICENSE). Selection tracing remains a separate unit.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
import json
import logging
import math
import unicodedata
from threading import Event
from typing import Callable, Protocol, Sequence

import jieba
from opentelemetry import context as otel_context

from rag_agentic.models.rerank_contracts import RankResult
from rag_agentic.models.embedding_contracts import EmbeddingImage
from rag_agentic.models.imageprep import prepare_embedding_image
from rag_agentic.models.rerank_passage import (
    PassageSource,
    enriched_passage,
    model_passage,
    validate_image_info,
)
from rag_agentic.tracing.langfuse import SpanOptions, get_manager


logger = logging.getLogger(__name__)

DEFAULT_THRESHOLD = 0.2
DEFAULT_FALLBACK_MIN_SCORE = 0.15
DEFAULT_MAX_CANDIDATES = 200
DEFAULT_MMR_LAMBDA = 0.7
_DEGRADE_FLOOR = 0.3
_DEGRADE_FACTOR = 0.7
_COMPOSITE_SCORE_KEY = "composite_score"
_GRAPH_MATCH_TYPE = 6
_IMAGE_VECTOR_CHUNK_TYPE = "image_vector"
_IMAGE_KEEP_METADATA_KEY = "kept_by"
_IMAGE_KEEP_REASON = "image_vector"
_PICTORIAL_OCR_RUNES = 200
_MAX_KEPT_IMAGES = 2
_IMAGE_LOAD_CONCURRENCY = 4
_MIN_IMAGE_KEEP_SCORE = 0.25


class Reranker(Protocol):
    def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        cancellation_event: Event | None = None,
    ) -> list[RankResult]: ...


@dataclass
class RerankDocument:
    """Rerank input fields mapped from Go ``types.SearchResult``."""

    id: str
    passage: PassageSource
    score: float
    match_type: int = 0
    vector_score: float = 0.0
    knowledge_id: str = ""
    knowledge_source: str = ""
    metadata: dict[str, str] | None = None

    @property
    def chunk_type(self) -> str:
        return self.passage.chunk_type


@dataclass(frozen=True)
class RerankOptions:
    threshold: float = 0.0
    top_k: int = 0
    fallback_min_score: float = 0.0
    max_candidates: int = 0
    faq_score_boost: float = 0.0
    load_image: Callable[[RerankDocument, Event | None], bytes] | None = field(
        default=None, compare=False, repr=False
    )
    image_keep_score: float = 0.0


@dataclass
class RerankDiagnostics:
    applied: bool = False
    outcome: str = ""
    threshold: float = 0.0
    effective_threshold: float = 0.0
    top_score: float = 0.0
    candidate_count: int = 0
    result_count: int = 0
    images_scored: int = 0
    images_kept: int = 0
    error: str = ""


@dataclass
class RerankResultSet:
    results: list[RerankDocument | None] = field(default_factory=list)
    indices: list[int] = field(default_factory=list)
    diagnostics: RerankDiagnostics = field(default_factory=RerankDiagnostics)
    candidates: list[RerankDocument] = field(default_factory=list)
    passages: list[str] = field(default_factory=list)
    model_scores: list[RankResult] = field(default_factory=list)
    scored: list[RerankDocument] = field(default_factory=list)
    scored_as_image: set[int] = field(default_factory=set, repr=False)


def fallback_min_score(explicit_scope: bool) -> float:
    """Allow scoped searches to keep their top result even for negative scores."""
    return -math.inf if explicit_scope else DEFAULT_FALLBACK_MIN_SCORE


def image_keep_score_for(vector_threshold: float) -> float:
    return max(vector_threshold, _MIN_IMAGE_KEEP_SCORE)


def rerank(
    model: Reranker,
    query: str,
    results: Sequence[RerankDocument | None],
    options: RerankOptions = RerankOptions(),
    *,
    cancellation_event: Event | None = None,
) -> RerankResultSet:
    """Score candidates, degrade an all-rejecting threshold, and select results.

    Provider failures return the original rows in retrieval order, matching the
    Go caller contract. Result copies carry scores; inputs are never mutated.
    """
    output = RerankResultSet(
        diagnostics=RerankDiagnostics(
            threshold=options.threshold,
            effective_threshold=options.threshold,
        )
    )
    try:
        return _rerank_impl(
            model, query, results, options, cancellation_event, output
        )
    finally:
        _record_selection(results, output, options)


def _rerank_impl(
    model: Reranker,
    query: str,
    results: Sequence[RerankDocument | None],
    options: RerankOptions,
    cancellation_event: Event | None,
    output: RerankResultSet,
) -> RerankResultSet:
    candidate_indices: list[int] = []
    for input_index, result in enumerate(results):
        if result is None:
            continue
        passage = model_passage(result.passage)
        if not passage.strip():
            continue
        candidate_indices.append(input_index)
        output.candidates.append(result)
        output.passages.append(passage)

    keep = _top_by_score(output.candidates, options.max_candidates)
    if keep is not None:
        kept_candidates: list[RerankDocument] = []
        kept_passages: list[str] = []
        kept_indices: list[int] = []
        for index, candidate in enumerate(output.candidates):
            if index not in keep:
                continue
            kept_candidates.append(candidate)
            kept_passages.append(output.passages[index])
            kept_indices.append(candidate_indices[index])
        output.candidates = kept_candidates
        output.passages = kept_passages
        candidate_indices = kept_indices

    output.diagnostics.candidate_count = len(output.candidates)
    if not output.candidates:
        output.diagnostics.outcome = "no_candidates"
        return output

    passage_limit = getattr(model, "max_passage_runes", None)
    if callable(passage_limit):
        _fit_passages(output.passages, passage_limit(query))

    image_positions, images = _image_candidates(
        model, output.candidates, options.load_image, cancellation_event
    )
    try:
        model_scores, scored_as_image = _score_candidates(
            model,
            query,
            output.passages,
            image_positions,
            images,
            cancellation_event,
        )
    except Exception as exc:
        logger.warning("[Rerank] Model call failed; keeping retrieval order: %s", exc)
        output.diagnostics.outcome = "model_error"
        output.diagnostics.error = str(exc)
        output.results = list(results)
        output.indices = list(range(len(results)))
        output.diagnostics.result_count = len(results)
        return output

    output.diagnostics.images_scored = len(scored_as_image)
    output.scored_as_image = scored_as_image

    output.model_scores = [
        score
        for score in model_scores
        if 0 <= score.index < len(output.candidates)
    ]
    output.diagnostics.applied = True
    top = _best_score(output.model_scores)
    if top is not None:
        output.diagnostics.top_score = top.relevance_score

    passing, outcome, effective_threshold = _apply_threshold(
        output.model_scores, options
    )
    output.diagnostics.outcome = outcome
    output.diagnostics.effective_threshold = effective_threshold

    scored_with_indices = [
        (
            _scored_copy(
                output.candidates[item.index],
                item.relevance_score,
                options.faq_score_boost,
            ),
            candidate_indices[item.index],
        )
        for item in passing
    ]
    scored_with_indices.sort(
        key=lambda pair: (-pair[0].score, -pre_boost_score(pair[0]))
    )
    output.scored = [row for row, _ in scored_with_indices]
    scored_input_indices = [index for _, index in scored_with_indices]

    picks = list(range(len(output.scored)))
    if options.top_k > 0:
        picks = select_mmr(
            output.scored,
            min(options.top_k, len(output.scored)),
            DEFAULT_MMR_LAMBDA,
        )
    output.results = [output.scored[index] for index in picks]
    output.indices = [scored_input_indices[index] for index in picks]
    for score in _kept_images(
        output.candidates,
        output.model_scores,
        passing,
        scored_as_image,
        options,
    ):
        image_result = _scored_copy(
            output.candidates[score.index],
            score.relevance_score,
            options.faq_score_boost,
        )
        if image_result.metadata is None:
            image_result.metadata = {}
        image_result.metadata[_IMAGE_KEEP_METADATA_KEY] = _IMAGE_KEEP_REASON
        output.results.append(image_result)
        output.indices.append(candidate_indices[score.index])
        output.diagnostics.images_kept += 1
    output.diagnostics.result_count = len(output.results)
    logger.info(
        "[Rerank] %d candidates -> %d results, outcome=%s threshold=%.3f "
        "effective=%.3f top=%.4f",
        len(output.candidates),
        len(output.results),
        outcome,
        options.threshold,
        effective_threshold,
        output.diagnostics.top_score,
    )
    return output


def summarize_selection(
    input_results: Sequence[RerankDocument | None],
    result: RerankResultSet,
    options: RerankOptions,
) -> dict[str, object]:
    """Summarize selection outcomes without including passage contents."""
    candidate_positions = {
        id(candidate): position for position, candidate in enumerate(result.candidates)
    }
    returned = {
        input_index: row
        for input_index, row in zip(result.indices, result.results)
    }
    model_scores = {
        score.index: score.relevance_score for score in result.model_scores
    }
    passed = {row.id for row in result.scored}

    input_types: dict[str, int] = {}
    candidate_types: dict[str, int] = {}
    output_types: dict[str, int] = {}
    for row in input_results:
        if row is not None:
            _increment(input_types, row.chunk_type)
    for row in result.candidates:
        _increment(candidate_types, row.chunk_type)
    for row in result.results:
        if row is not None:
            _increment(output_types, row.chunk_type)

    image_samples: list[dict[str, object]] = []
    decisions: dict[str, int] = {}
    image_count = 0
    for input_index, row in enumerate(input_results):
        if row is None:
            continue
        if row.chunk_type != _IMAGE_VECTOR_CHUNK_TYPE:
            continue
        image_count += 1
        candidate_position = candidate_positions.get(id(row))
        is_candidate = candidate_position is not None
        has_score = is_candidate and candidate_position in model_scores
        score = model_scores.get(candidate_position) if is_candidate else None

        decision = "candidate_cap_or_empty_passage"
        if input_index in returned:
            decision = "kept"
            kept_result = returned[input_index]
            if result.diagnostics.outcome == "model_error":
                decision = "model_error_fallback"
            elif (
                kept_result is not None
                and kept_result.metadata is not None
                and kept_result.metadata.get(_IMAGE_KEEP_METADATA_KEY)
                == _IMAGE_KEEP_REASON
            ):
                decision = "image_vector_fallback"
        elif is_candidate:
            if not has_score:
                decision = "no_model_score"
            elif row.id in passed:
                decision = "top_k_mmr_cut"
            else:
                decision = "rerank_rejected"
        _increment(decisions, decision)

        if len(image_samples) >= 10:
            continue
        sample: dict[str, object] = {
            "input_rank": input_index + 1,
            "chunk_id": row.id,
            "knowledge_id": row.knowledge_id,
            "vector_score": _format_float(row.vector_score),
            "retrieval_score": _format_float(row.score),
            "decision": decision,
        }
        if is_candidate and has_score:
            sample["model_score"] = _format_float(score)  # type: ignore[arg-type]
            sample["scored_as"] = (
                "image"
                if candidate_position in result.scored_as_image
                else "text"
            )
        image_samples.append(sample)

    return {
        "input_count": len(input_results),
        "candidate_count": len(result.candidates),
        "output_count": len(result.results),
        "input_chunk_types": input_types,
        "candidate_chunk_types": candidate_types,
        "output_chunk_types": output_types,
        "outcome": result.diagnostics.outcome,
        "images_scored": result.diagnostics.images_scored,
        "images_kept_by_vector": result.diagnostics.images_kept,
        "image_decision_counts": decisions,
        "image_samples": image_samples,
        "image_samples_truncated": image_count - len(image_samples),
        "threshold": _format_general_float(options.threshold),
        "effective_threshold": _format_general_float(
            result.diagnostics.effective_threshold
        ),
        "fallback_min_score": _format_general_float(options.fallback_min_score),
        "image_keep_score": _format_general_float(options.image_keep_score),
        "max_candidates": options.max_candidates,
        "top_k": options.top_k,
        "top_model_score": _format_general_float(result.diagnostics.top_score),
    }


def _increment(counts: dict[str, int], key: str) -> None:
    counts[key] = counts.get(key, 0) + 1


def _format_general_float(value: float) -> str:
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "+Inf" if value > 0 else "-Inf"
    rendered = repr(value)
    return rendered[:-2] if rendered.endswith(".0") else rendered


def _record_selection(
    input_results: Sequence[RerankDocument | None],
    result: RerankResultSet,
    options: RerankOptions,
) -> None:
    try:
        summary = summarize_selection(input_results, result, options)
    except Exception:
        logger.warning("[Rerank] Failed to summarize selection", exc_info=True)
        return

    name = "diagnostics.rerank.selection"
    logger.info(name, extra={"fields": summary})
    manager = get_manager()
    if manager is None:
        return
    try:
        _, span = manager.start_span(
            otel_context.get_current(),
            SpanOptions(
                name=name,
                metadata={
                    "observation_kind": "diagnostic",
                    "sample_scope": "image_vectors",
                },
            ),
        )
        span.finish(summary)
    except Exception:
        logger.warning("[Rerank] Failed to record selection span", exc_info=True)


def _top_by_score(
    results: Sequence[RerankDocument], limit: int
) -> set[int] | None:
    if limit <= 0 or len(results) <= limit:
        return None
    keep = {index for index, row in enumerate(results) if row.match_type == _GRAPH_MATCH_TYPE}
    ordinary = [
        index for index, row in enumerate(results) if row.match_type != _GRAPH_MATCH_TYPE
    ]
    if len(ordinary) <= limit:
        return None
    ordinary.sort(key=lambda index: -results[index].score)
    keep.update(ordinary[:limit])
    return keep


def _fit_passages(passages: list[str], limit: int) -> None:
    if limit <= 0:
        return
    trimmed = 0
    for index, passage in enumerate(passages):
        if len(passage) > limit:
            passages[index] = passage[:limit]
            trimmed += 1
    if trimmed:
        logger.info(
            "[Rerank] Trimmed %d passages to the model's %d-character limit",
            trimmed,
            limit,
        )


def _image_candidates(
    model: Reranker,
    candidates: Sequence[RerankDocument],
    load_image: Callable[[RerankDocument, Event | None], bytes] | None,
    cancellation_event: Event | None,
) -> tuple[list[int], list[EmbeddingImage]]:
    accepts_images = getattr(model, "accepts_images", None)
    image_limits = getattr(model, "image_limits", None)
    if (
        load_image is None
        or not callable(accepts_images)
        or not accepts_images()
        or not callable(image_limits)
    ):
        return [], []

    limits = image_limits()
    prepared: list[EmbeddingImage | None] = [None] * len(candidates)

    def prepare(index: int, result: RerankDocument) -> tuple[int, EmbeddingImage]:
        data = load_image(result, cancellation_event)
        image = prepare_embedding_image(data, limits)
        return index, image

    with ThreadPoolExecutor(max_workers=_IMAGE_LOAD_CONCURRENCY) as executor:
        futures = {
            executor.submit(prepare, index, result): (index, result)
            for index, result in enumerate(candidates)
            if result.chunk_type == _IMAGE_VECTOR_CHUNK_TYPE
        }
        for future in as_completed(futures):
            index, result = futures[future]
            try:
                prepared[index] = future.result()[1]
            except Exception as exc:
                logger.warning(
                    "[Rerank] Image of %s cannot be loaded or prepared; scoring its text: %s",
                    result.id,
                    exc,
                )

    positions = [index for index, image in enumerate(prepared) if image is not None]
    return positions, [prepared[index] for index in positions]


def _score_candidates(
    model: Reranker,
    query: str,
    passages: Sequence[str],
    image_positions: Sequence[int],
    images: Sequence[EmbeddingImage],
    cancellation_event: Event | None,
) -> tuple[list[RankResult], set[int]]:
    scored_as_image: set[int] = set()
    scores: list[RankResult] = []
    if images:
        image_rerank = getattr(model, "rerank_images", None)
        try:
            if not callable(image_rerank):
                raise TypeError("image reranker has no rerank_images method")
            if cancellation_event is None:
                image_scores = image_rerank(query, list(images))
            else:
                image_scores = image_rerank(
                    query, list(images), cancellation_event=cancellation_event
                )
        except Exception as exc:
            logger.warning(
                "[Rerank] Image scoring failed; scoring those hits as text: %s", exc
            )
        else:
            for score in image_scores:
                if not 0 <= score.index < len(image_positions):
                    continue
                candidate_index = image_positions[score.index]
                scored_as_image.add(candidate_index)
                scores.append(replace(score, index=candidate_index))

    text_positions = [
        index for index in range(len(passages)) if index not in scored_as_image
    ]
    if not text_positions:
        return scores, scored_as_image

    text_passages = [passages[index] for index in text_positions]
    if cancellation_event is None:
        text_scores = model.rerank(query, text_passages)
    else:
        text_scores = model.rerank(
            query, text_passages, cancellation_event=cancellation_event
        )
    for score in text_scores:
        if not 0 <= score.index < len(text_positions):
            continue
        scores.append(replace(score, index=text_positions[score.index]))
    scores.sort(key=lambda score: -score.relevance_score)
    return scores, scored_as_image


def _is_pictorial(result: RerankDocument) -> bool:
    raw = result.passage.image_info_json
    try:
        image_infos = json.loads(raw, parse_constant=_reject_json_constant) if raw else None
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        logger.warning(
            "[Rerank] Unreadable image info on image hit %s; treating it as text: %s",
            result.id,
            exc,
        )
        return False
    if not isinstance(image_infos, list) or not image_infos:
        logger.warning(
            "[Rerank] Unreadable image info on image hit %s; treating it as text",
            result.id,
        )
        return False

    ocr_runes = 0
    for image_info in image_infos:
        if image_info is None:
            continue
        if not isinstance(image_info, dict):
            logger.warning(
                "[Rerank] Unreadable image info on image hit %s; treating it as text",
                result.id,
            )
            return False
        try:
            validate_image_info(image_info)
        except ValueError as exc:
            logger.warning(
                "[Rerank] Unreadable image info on image hit %s; treating it as text: %s",
                result.id,
                exc,
            )
            return False
        ocr_text = image_info.get("ocr_text")
        if ocr_text is None:
            continue
        if not isinstance(ocr_text, str):
            logger.warning(
                "[Rerank] Unreadable image info on image hit %s; treating it as text",
                result.id,
            )
            return False
        ocr_runes += len(ocr_text)
    return ocr_runes < _PICTORIAL_OCR_RUNES


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant {value}")


def _kept_images(
    candidates: Sequence[RerankDocument],
    scores: Sequence[RankResult],
    passing: Sequence[RankResult],
    scored_as_image: set[int],
    options: RerankOptions,
) -> list[RankResult]:
    if options.image_keep_score <= 0:
        return []
    passed_indices = {score.index for score in passing}
    kept = [
        score
        for score in scores
        if score.index not in passed_indices
        and score.index not in scored_as_image
        and candidates[score.index].chunk_type == _IMAGE_VECTOR_CHUNK_TYPE
        and candidates[score.index].vector_score >= options.image_keep_score
        and _is_pictorial(candidates[score.index])
    ]
    kept.sort(key=lambda score: -candidates[score.index].vector_score)
    return kept[:_MAX_KEPT_IMAGES]


def _apply_threshold(
    scores: Sequence[RankResult], options: RerankOptions
) -> tuple[list[RankResult], str, float]:
    threshold = options.threshold
    passing = _filter_scores(scores, threshold)
    if passing:
        return passing, "ok", threshold
    if threshold > _DEGRADE_FLOOR:
        threshold = max(threshold * _DEGRADE_FACTOR, _DEGRADE_FLOOR)
        passing = _filter_scores(scores, threshold)
        if passing:
            return passing, "threshold_degraded", threshold
    top = _best_score(scores)
    if top is not None and top.relevance_score >= options.fallback_min_score:
        return [top], "fallback_top1", threshold
    return [], "all_below_threshold", threshold


def _filter_scores(
    scores: Sequence[RankResult], threshold: float
) -> list[RankResult]:
    return [score for score in scores if score.relevance_score >= threshold]


def _best_score(scores: Sequence[RankResult]) -> RankResult | None:
    if not scores:
        return None
    best = scores[0]
    for score in scores[1:]:
        if score.relevance_score > best.relevance_score:
            best = score
    return best


def _scored_copy(
    result: RerankDocument, model_score: float, faq_boost: float
) -> RerankDocument:
    metadata = dict(result.metadata) if result.metadata is not None else {}
    base_score = result.score
    copy = replace(result, metadata=metadata)
    metadata["base_score"] = _format_float(base_score)
    metadata["model_score"] = _format_float(model_score)
    copy.score = composite_score(copy, model_score, base_score)
    metadata[_COMPOSITE_SCORE_KEY] = _format_float(copy.score)
    if faq_boost > 1.0 and copy.chunk_type == "faq":
        metadata["faq_boosted"] = "true"
        metadata["faq_original_score"] = _format_float(copy.score)
        copy.score = min(copy.score * faq_boost, 1.0)
    return copy


def composite_score(
    result: RerankDocument, model_score: float, base_score: float
) -> float:
    source_weight = 0.95 if result.knowledge_source.lower() == "web_search" else 1.0
    if result.match_type == _GRAPH_MATCH_TYPE:
        base_score = model_score
    composite = 0.6 * model_score + 0.3 * base_score + 0.1 * source_weight
    return min(max(composite, 0.0), 1.0)


def pre_boost_score(result: RerankDocument | None) -> float:
    if result is None:
        return 0.0
    if result.metadata is not None:
        raw_score = result.metadata.get(_COMPOSITE_SCORE_KEY)
        if raw_score is not None:
            try:
                return float(raw_score)
            except ValueError:
                pass
    return result.score


def select_mmr(
    results: Sequence[RerankDocument], k: int, lambda_: float
) -> list[int]:
    """Select by score minus maximum Jaccard redundancy; ties keep input order."""
    if k <= 0 or not results:
        return []
    if k == 1:
        best, best_score = 0, -math.inf
        for index, result in enumerate(results):
            score = lambda_ * result.score
            if score > best_score:
                best, best_score = index, score
        return [best]

    tokens = [
        _tokenize_simple(enriched_passage(result.passage)) for result in results
    ]
    term_ids: dict[str, int] = {}
    token_ids: list[list[int]] = []
    postings: list[list[int]] = []
    for row_index, row_tokens in enumerate(tokens):
        ids = []
        for token in sorted(row_tokens):
            term_id = term_ids.get(token)
            if term_id is None:
                term_id = len(postings)
                term_ids[token] = term_id
                postings.append([])
            postings[term_id].append(row_index)
            ids.append(term_id)
        token_ids.append(ids)

    remaining = list(range(len(results)))
    selected: list[int] = []
    max_redundancy = [0.0] * len(results)
    taken = [False] * len(results)
    intersections = [0] * len(results)
    while len(selected) < min(k, len(results)) and remaining:
        best_pos = 0
        best_score = -math.inf
        for position, index in enumerate(remaining):
            mmr_score = (
                lambda_ * results[index].score
                - (1.0 - lambda_) * max_redundancy[index]
            )
            if mmr_score > best_score:
                best_pos, best_score = position, mmr_score
        chosen = remaining.pop(best_pos)
        selected.append(chosen)
        taken[chosen] = True
        if len(selected) == k or not remaining:
            break

        touched: list[int] = []
        for term_id in token_ids[chosen]:
            for index in postings[term_id]:
                if taken[index]:
                    continue
                if intersections[index] == 0:
                    touched.append(index)
                intersections[index] += 1
        for index in touched:
            intersection = intersections[index]
            union = len(tokens[index]) + len(tokens[chosen]) - intersection
            redundancy = intersection / union if union else 0.0
            max_redundancy[index] = max(max_redundancy[index], redundancy)
            intersections[index] = 0
    return selected


def _tokenize_simple(text: str) -> set[str]:
    text = text.strip().lower()
    if not text:
        return set()
    words = (
        jieba.cut_for_search(text, HMM=True)
        if any(_is_han(character) for character in text)
        else text.split()
    )
    return {
        word
        for raw_word in words
        if (word := raw_word.strip())
        and len(word) > 1
        and not all(
            character.isspace()
            or unicodedata.category(character)[0] in {"P", "S", "Z"}
            for character in word
        )
    }


def _is_han(character: str) -> bool:
    if character in {"々", "〇"}:
        return True
    name = unicodedata.name(character, "")
    return "CJK UNIFIED IDEOGRAPH" in name or "CJK COMPATIBILITY IDEOGRAPH" in name


def _format_float(value: float) -> str:
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "+Inf" if value > 0 else "-Inf"
    return f"{value:.4f}"


__all__ = [
    "DEFAULT_FALLBACK_MIN_SCORE",
    "DEFAULT_MAX_CANDIDATES",
    "DEFAULT_MMR_LAMBDA",
    "DEFAULT_THRESHOLD",
    "RerankDiagnostics",
    "RerankDocument",
    "RerankOptions",
    "RerankResultSet",
    "composite_score",
    "fallback_min_score",
    "image_keep_score_for",
    "pre_boost_score",
    "rerank",
    "select_mmr",
    "summarize_selection",
]

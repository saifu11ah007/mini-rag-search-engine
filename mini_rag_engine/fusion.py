"""Hybrid rank and score fusion for heterogeneous retriever candidate lists."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
import math

from mini_rag_engine.bm25 import ScoredChunk
from mini_rag_engine.chunker import TextChunk

_VALID_METHODS = frozenset({"rrf", "weighted"})


def _validate_finite_number(value: float, name: str, allow_zero: bool = True) -> float:
    """Validate that value is a finite real number (excluding bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite")
    if numeric < 0.0 or (not allow_zero and numeric == 0.0):
        bound = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be {bound}")
    return numeric


def _validate_top_k(top_k: int | None) -> int | None:
    """Validate optional positive integer top_k limit."""
    if top_k is None:
        return None
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer or None")
    return top_k


def _validate_ranked_lists(
    ranked_lists: Sequence[Sequence[ScoredChunk]],
) -> list[list[ScoredChunk]]:
    """Validate non-empty sequence of candidate lists without duplicate chunk IDs."""
    if isinstance(ranked_lists, (str, bytes)) or not isinstance(ranked_lists, Sequence):
        raise TypeError("ranked_lists must be a sequence of ScoredChunk sequences")
    if not ranked_lists:
        raise ValueError("ranked_lists must not be empty")

    validated: list[list[ScoredChunk]] = []
    for list_idx, candidates in enumerate(ranked_lists):
        if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Sequence):
            raise TypeError(f"ranked_lists[{list_idx}] must be a sequence of ScoredChunk")
        seen_ids: set[str] = set()
        cleaned: list[ScoredChunk] = []
        for item in candidates:
            if not isinstance(item, ScoredChunk):
                raise TypeError("all items in ranked_lists must be ScoredChunk instances")
            if isinstance(item.score, bool) or not isinstance(item.score, (int, float)):
                raise TypeError("ScoredChunk.score must be a finite number")
            if not math.isfinite(float(item.score)):
                raise ValueError("ScoredChunk.score must be finite")
            chunk_id = item.chunk.chunk_id
            if chunk_id in seen_ids:
                raise ValueError(f"Duplicate chunk_id {chunk_id!r} in ranked_lists[{list_idx}]")
            seen_ids.add(chunk_id)
            cleaned.append(item)
        validated.append(cleaned)
    return validated


def _validate_weights(
    weights: Sequence[float] | None,
    num_lists: int,
    normalize_sum: bool,
) -> list[float]:
    """Validate per-retriever weights and optionally normalize them to sum to 1.0."""
    if weights is None:
        raw = [1.0] * num_lists
    else:
        if isinstance(weights, (str, bytes)) or not isinstance(weights, Sequence):
            raise TypeError("weights must be a sequence of numbers or None")
        if len(weights) != num_lists:
            raise ValueError("weights length must match number of ranked_lists")
        raw = [_validate_finite_number(w, f"weights[{i}]") for i, w in enumerate(weights)]

    total = sum(raw)
    if total <= 0.0:
        raise ValueError("weights must have a positive sum")
    if normalize_sum:
        return [w / total for w in raw]
    return raw


def min_max_normalize(scores: Sequence[float]) -> list[float]:
    """Scale finite scores into [0.0, 1.0]; constant sequences map to 1.0 if > 0 else 0.0."""
    if isinstance(scores, (str, bytes)) or not isinstance(scores, Sequence):
        raise TypeError("scores must be a sequence of numbers")
    if not scores:
        return []

    values: list[float] = []
    for idx, score in enumerate(scores):
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise TypeError(f"scores[{idx}] must be a number")
        numeric = float(score)
        if not math.isfinite(numeric):
            raise ValueError(f"scores[{idx}] must be finite")
        values.append(numeric)

    low = min(values)
    high = max(values)
    span = high - low
    if span == 0.0:
        fill = 1.0 if high > 0.0 else 0.0
        return [fill for _ in values]
    return [(value - low) / span for value in values]


def _finalize_ranked(
    chunks_by_id: dict[str, TextChunk],
    fused_scores: dict[str, float],
    top_k: int | None,
) -> list[ScoredChunk]:
    """Sort fused scores descending with deterministic chunk_id tie-breaking."""
    ranked_ids = sorted(fused_scores, key=lambda cid: (-fused_scores[cid], cid))
    if top_k is not None:
        ranked_ids = ranked_ids[:top_k]
    return [
        ScoredChunk(chunk=chunks_by_id[cid], score=fused_scores[cid], rank=rank)
        for rank, cid in enumerate(ranked_ids, start=1)
    ]


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[ScoredChunk]],
    k: float = 60.0,
    weights: Sequence[float] | None = None,
    top_k: int | None = None,
) -> list[ScoredChunk]:
    """Merge ranked candidate lists using weighted Reciprocal Rank Fusion (RRF)."""
    validated_lists = _validate_ranked_lists(ranked_lists)
    k_val = _validate_finite_number(k, "k")
    limit = _validate_top_k(top_k)
    list_weights = _validate_weights(weights, len(validated_lists), normalize_sum=False)

    chunks_by_id: dict[str, TextChunk] = {}
    fused_scores: dict[str, float] = defaultdict(float)

    for candidates, weight in zip(validated_lists, list_weights):
        if weight == 0.0:
            continue
        for pos, item in enumerate(candidates, start=1):
            cid = item.chunk.chunk_id
            chunks_by_id.setdefault(cid, item.chunk)
            fused_scores[cid] += weight / (k_val + pos)

    return _finalize_ranked(chunks_by_id, fused_scores, limit)


def weighted_score_fusion(
    ranked_lists: Sequence[Sequence[ScoredChunk]],
    weights: Sequence[float] | None = None,
    normalize: bool = True,
    top_k: int | None = None,
) -> list[ScoredChunk]:
    """Merge candidate lists via weighted sum of min-max normalized or raw scores."""
    if not isinstance(normalize, bool):
        raise TypeError("normalize must be a bool")
    validated_lists = _validate_ranked_lists(ranked_lists)
    limit = _validate_top_k(top_k)
    list_weights = _validate_weights(weights, len(validated_lists), normalize_sum=True)

    chunks_by_id: dict[str, TextChunk] = {}
    fused_scores: dict[str, float] = defaultdict(float)

    for candidates, weight in zip(validated_lists, list_weights):
        if not candidates or weight == 0.0:
            continue
        raw_scores = [float(item.score) for item in candidates]
        scaled = min_max_normalize(raw_scores) if normalize else raw_scores
        for item, score in zip(candidates, scaled):
            cid = item.chunk.chunk_id
            chunks_by_id.setdefault(cid, item.chunk)
            fused_scores[cid] += weight * score

    return _finalize_ranked(chunks_by_id, fused_scores, limit)


def fuse_ranked_lists(
    ranked_lists: Sequence[Sequence[ScoredChunk]],
    method: str = "rrf",
    k: float = 60.0,
    weights: Sequence[float] | None = None,
    normalize: bool = True,
    top_k: int | None = None,
) -> list[ScoredChunk]:
    """Dispatch candidate list fusion to RRF or weighted score blending."""
    if not isinstance(method, str):
        raise TypeError("method must be a string")
    if method not in _VALID_METHODS:
        raise ValueError(f"Unknown fusion method {method!r}; expected one of {sorted(_VALID_METHODS)}")
    if method == "rrf":
        return reciprocal_rank_fusion(ranked_lists, k=k, weights=weights, top_k=top_k)
    return weighted_score_fusion(ranked_lists, weights=weights, normalize=normalize, top_k=top_k)


class HybridFuser:
    """Configurable hybrid rank and score fuser for multi-retriever outputs."""

    def __init__(
        self,
        method: str = "rrf",
        k: float = 60.0,
        weights: Sequence[float] | None = None,
        normalize: bool = True,
    ) -> None:
        if not isinstance(method, str):
            raise TypeError("method must be a string")
        if method not in _VALID_METHODS:
            raise ValueError(f"Unknown fusion method {method!r}; expected one of {sorted(_VALID_METHODS)}")
        if not isinstance(normalize, bool):
            raise TypeError("normalize must be a bool")
        self.method = method
        self.k = _validate_finite_number(k, "k")
        self.weights = list(weights) if weights is not None else None
        if self.weights is not None:
            _validate_weights(self.weights, len(self.weights), normalize_sum=False)
        self.normalize = normalize

    def fuse(
        self,
        ranked_lists: Sequence[Sequence[ScoredChunk]],
        top_k: int | None = None,
    ) -> list[ScoredChunk]:
        """Merge ranked candidate lists using the configured fusion strategy."""
        return fuse_ranked_lists(
            ranked_lists=ranked_lists,
            method=self.method,
            k=self.k,
            weights=self.weights,
            normalize=self.normalize,
            top_k=top_k,
        )

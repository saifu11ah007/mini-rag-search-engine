"""Tests for mini_rag_engine.fusion."""

from __future__ import annotations

import math

import pytest

from mini_rag_engine.bm25 import BM25Retriever, ScoredChunk
from mini_rag_engine.chunker import TextChunk, chunk_corpus
from mini_rag_engine.corpus import build_corpus
from mini_rag_engine.fusion import (
    HybridFuser,
    fuse_ranked_lists,
    min_max_normalize,
    reciprocal_rank_fusion,
    weighted_score_fusion,
)
from mini_rag_engine.lsa_retriever import LSARetriever


def _make_chunk(chunk_id: str, text: str = "sample chunk text") -> TextChunk:
    tokens = tuple(text.split())
    return TextChunk(
        chunk_id=chunk_id,
        doc_id=chunk_id.split("__", maxsplit=1)[0],
        title="Title",
        topic="astronomy",
        chunk_index=0,
        text=text,
        tokens=tokens,
        start_char=0,
        end_char=len(text),
        start_token=0,
        end_token=len(tokens),
    )


def test_min_max_normalize_known_and_edge_cases() -> None:
    assert min_max_normalize([]) == []
    assert min_max_normalize([-2.0, 0.0, 2.0]) == pytest.approx([0.0, 0.5, 1.0])
    assert min_max_normalize([5.0]) == [1.0]
    assert min_max_normalize([3.5, 3.5, 3.5]) == [1.0, 1.0, 1.0]
    assert min_max_normalize([0.0, 0.0]) == [0.0, 0.0]

    with pytest.raises(ValueError, match="finite"):
        min_max_normalize([1.0, math.nan])
    with pytest.raises(TypeError, match="number"):
        min_max_normalize([True])  # type: ignore[list-item]


def test_reciprocal_rank_fusion_exact_scores_and_tie_breaking() -> None:
    c1 = _make_chunk("doc_b__chunk_000")
    c2 = _make_chunk("doc_a__chunk_000")
    c3 = _make_chunk("doc_c__chunk_000")

    list_a = [ScoredChunk(c1, 10.0, 1), ScoredChunk(c2, 5.0, 2)]
    list_b = [ScoredChunk(c2, 0.9, 1), ScoredChunk(c1, 0.8, 2), ScoredChunk(c3, 0.1, 3)]

    fused = reciprocal_rank_fusion([list_a, list_b], k=60.0)
    assert [item.chunk.chunk_id for item in fused] == [
        "doc_a__chunk_000",
        "doc_b__chunk_000",
        "doc_c__chunk_000",
    ]
    assert [item.rank for item in fused] == [1, 2, 3]
    expected_shared = (1.0 / 61.0) + (1.0 / 62.0)
    assert fused[0].score == pytest.approx(expected_shared)
    assert fused[1].score == pytest.approx(expected_shared)
    assert fused[2].score == pytest.approx(1.0 / 63.0)

    weighted = reciprocal_rank_fusion([list_a, list_b], k=0.0, weights=[2.0, 1.0], top_k=2)
    assert len(weighted) == 2
    assert weighted[0].chunk.chunk_id == "doc_b__chunk_000"
    assert weighted[0].score == pytest.approx(2.0 / 1.0 + 1.0 / 2.0)


def test_weighted_score_fusion_normalized_and_unnormalized() -> None:
    c1 = _make_chunk("c1")
    c2 = _make_chunk("c2")
    c3 = _make_chunk("c3")

    bm25_list = [ScoredChunk(c1, 10.0, 1), ScoredChunk(c2, 2.0, 2)]
    lsa_list = [ScoredChunk(c2, 0.9, 1), ScoredChunk(c3, 0.1, 2)]

    blended = weighted_score_fusion([bm25_list, lsa_list], weights=[0.25, 0.75], normalize=True)
    scores = {item.chunk.chunk_id: item.score for item in blended}
    assert scores["c2"] == pytest.approx(0.75 * 1.0)
    assert scores["c1"] == pytest.approx(0.25 * 1.0)
    assert scores["c3"] == pytest.approx(0.0)
    assert [item.chunk.chunk_id for item in blended] == ["c2", "c1", "c3"]

    raw_blended = weighted_score_fusion([bm25_list, lsa_list], weights=[1.0, 1.0], normalize=False)
    raw_scores = {item.chunk.chunk_id: item.score for item in raw_blended}
    assert raw_scores["c1"] == pytest.approx(5.0)
    assert raw_scores["c2"] == pytest.approx(1.45)
    assert raw_scores["c3"] == pytest.approx(0.05)

    assert weighted_score_fusion([[], []]) == []


def test_hybrid_fuser_with_bm25_and_lsa_retrievers() -> None:
    docs, queries = build_corpus()
    chunks = chunk_corpus(docs, chunk_size=35, overlap=10)
    bm25 = BM25Retriever(chunks=chunks)
    lsa = LSARetriever(n_components=12, random_state=42, chunks=chunks)

    query_text = queries[0].text
    bm25_hits = bm25.search(query_text, top_k=5)
    lsa_hits = lsa.search(query_text, top_k=5)

    rrf_fuser = HybridFuser(method="rrf", k=60.0)
    rrf_results = rrf_fuser.fuse([bm25_hits, lsa_hits], top_k=5)
    assert len(rrf_results) == 5
    assert [item.rank for item in rrf_results] == [1, 2, 3, 4, 5]
    assert all(
        rrf_results[i].score >= rrf_results[i + 1].score
        for i in range(len(rrf_results) - 1)
    )
    assert rrf_results[0].chunk.doc_id == "astro_01"

    weighted_results = fuse_ranked_lists(
        [bm25_hits, lsa_hits],
        method="weighted",
        weights=[0.6, 0.4],
        top_k=4,
    )
    assert len(weighted_results) == 4
    assert weighted_results[0].chunk.doc_id == "astro_01"


def test_fusion_invalid_inputs() -> None:
    c1 = _make_chunk("c1")
    valid_list = [ScoredChunk(c1, 1.0, 1)]

    with pytest.raises(ValueError, match="must not be empty"):
        reciprocal_rank_fusion([])

    with pytest.raises(ValueError, match="Duplicate chunk_id"):
        weighted_score_fusion([[ScoredChunk(c1, 1.0, 1), ScoredChunk(c1, 0.5, 2)]])

    with pytest.raises(TypeError, match="ScoredChunk"):
        reciprocal_rank_fusion([[c1]])  # type: ignore[list-item]

    with pytest.raises(ValueError, match="non-negative"):
        reciprocal_rank_fusion([valid_list], k=-1.0)

    with pytest.raises(ValueError, match="weights length"):
        weighted_score_fusion([valid_list], weights=[0.5, 0.5])

    with pytest.raises(ValueError, match="positive sum"):
        weighted_score_fusion([valid_list, valid_list], weights=[0.0, 0.0])

    with pytest.raises(ValueError, match="positive integer"):
        reciprocal_rank_fusion([valid_list], top_k=0)

    with pytest.raises(ValueError, match="Unknown fusion method"):
        HybridFuser(method="borda")

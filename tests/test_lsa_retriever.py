"""Tests for mini_rag_engine.lsa_retriever."""

from __future__ import annotations

import numpy as np
import pytest

from mini_rag_engine.bm25 import ScoredChunk
from mini_rag_engine.chunker import TextChunk, chunk_corpus
from mini_rag_engine.corpus import build_corpus
from mini_rag_engine.lsa_retriever import LSARetriever


def _make_chunk(chunk_id: str, doc_id: str, tokens: tuple[str, ...]) -> TextChunk:
    text = " ".join(tokens)
    return TextChunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        title=doc_id,
        topic="test",
        chunk_index=0,
        text=text,
        tokens=tokens,
        start_char=0,
        end_char=len(text),
        start_token=0,
        end_token=len(tokens),
    )


def test_orthogonal_chunks_known_cosine_scores() -> None:
    """Orthogonal chunks yield exact 1.0 and 0.0 cosine similarities in 2D LSA."""
    chunks = [
        _make_chunk("c0", "d0", ("alpha", "beta")),
        _make_chunk("c1", "d1", ("gamma", "delta")),
    ]
    retriever = LSARetriever(n_components=2, remove_stopwords=False, chunks=chunks)

    assert retriever.is_fitted
    assert retriever.num_chunks == 2
    assert retriever.vocab_size == 4
    assert retriever.effective_components == 2

    results = retriever.search("alpha beta", top_k=2)
    assert len(results) == 2
    assert isinstance(results[0], ScoredChunk)
    assert results[0].chunk.chunk_id == "c0"
    assert results[0].rank == 1
    assert results[0].score == pytest.approx(1.0, abs=1e-9)
    assert results[1].chunk.chunk_id == "c1"
    assert results[1].rank == 2
    assert results[1].score == pytest.approx(0.0, abs=1e-9)

    all_scores = retriever.score_all("gamma delta")
    assert all_scores["c1"] == pytest.approx(1.0, abs=1e-9)
    assert all_scores["c0"] == pytest.approx(0.0, abs=1e-9)


def test_synthetic_corpus_retrieval_and_determinism() -> None:
    """LSA retrieves relevant topic chunks and produces deterministic SVD fits."""
    docs, queries = build_corpus()
    chunks = chunk_corpus(docs, chunk_size=35, overlap=10)

    r1 = LSARetriever(n_components=16, random_state=42, chunks=chunks)
    r2 = LSARetriever(n_components=16, random_state=42, chunks=chunks)

    assert r1.effective_components == 16
    np.testing.assert_allclose(r1.singular_values, r2.singular_values, rtol=1e-12, atol=1e-12)
    assert np.all(np.diff(r1.singular_values) <= 1e-12)

    for query in queries:
        res1 = r1.search(query.text, top_k=3)
        res2 = r2.search(query.text, top_k=3)
        assert [r.chunk.chunk_id for r in res1] == [r.chunk.chunk_id for r in res2]
        assert len(res1) == 3
        top_topics = {r.chunk.topic for r in res1}
        assert query.topic in top_topics

        score_map = r1.score_all(query.text)
        assert len(score_map) == len(chunks)
        assert all(-1.0 - 1e-9 <= val <= 1.0 + 1e-9 for val in score_map.values())


def test_edge_cases_single_chunk_oov_and_linear_tf() -> None:
    """Handle single-chunk fallback SVD, OOV/empty queries, and sublinear_tf=False."""
    single = [_make_chunk("only", "d_only", ("exoplanet", "transit", "star"))]
    retriever = LSARetriever(
        n_components=10,
        remove_stopwords=False,
        sublinear_tf=False,
        chunks=single,
    )
    assert retriever.effective_components == 1

    hits = retriever.search("transit star", top_k=5)
    assert len(hits) == 1
    assert hits[0].chunk.chunk_id == "only"
    assert hits[0].score == pytest.approx(1.0, abs=1e-9)

    q_emb = retriever.transform_query("exoplanet")
    assert np.linalg.norm(q_emb) == pytest.approx(1.0, abs=1e-9)

    assert retriever.search("", top_k=3) == []
    assert retriever.search("unknown_token_xyz", top_k=3) == []
    assert retriever.score_all("unknown_token_xyz") == {"only": 0.0}


def test_invalid_inputs_and_unfitted_errors() -> None:
    """Reject invalid parameters, malformed chunks, and unfitted calls."""
    with pytest.raises(ValueError, match="n_components"):
        LSARetriever(n_components=0)
    with pytest.raises(ValueError, match="n_components"):
        LSARetriever(n_components=True)
    with pytest.raises(TypeError, match="remove_stopwords"):
        LSARetriever(remove_stopwords="yes")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="sublinear_tf"):
        LSARetriever(sublinear_tf=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="random_state"):
        LSARetriever(random_state=False)

    unfitted = LSARetriever()
    with pytest.raises(RuntimeError):
        unfitted.search("test")
    with pytest.raises(RuntimeError):
        unfitted.score_all("test")
    with pytest.raises(RuntimeError):
        unfitted.transform_query("test")
    with pytest.raises(RuntimeError):
        _ = unfitted.singular_values

    with pytest.raises(ValueError, match="empty"):
        unfitted.fit([])
    with pytest.raises(TypeError, match="TextChunk"):
        unfitted.fit(["not a chunk"])  # type: ignore[list-item]

    dup = [
        _make_chunk("c0", "d0", ("planet",)),
        _make_chunk("c0", "d0", ("star",)),
    ]
    with pytest.raises(ValueError, match="Duplicate chunk_id"):
        unfitted.fit(dup)

    stopword_only = [_make_chunk("sw", "d_sw", ("the", "and", "of"))]
    with pytest.raises(ValueError, match="Vocabulary is empty"):
        LSARetriever(remove_stopwords=True).fit(stopword_only)

    fitted = LSARetriever(chunks=[_make_chunk("c0", "d0", ("planet", "orbit"))])
    with pytest.raises(TypeError, match="query"):
        fitted.search(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="top_k"):
        fitted.search("planet", top_k=0)
    with pytest.raises(ValueError, match="top_k"):
        fitted.search("planet", top_k=True)

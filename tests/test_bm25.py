"""Unit and integration tests for mini_rag_engine.bm25."""

from __future__ import annotations

import math

import pytest

from mini_rag_engine.bm25 import BM25Retriever, ScoredChunk
from mini_rag_engine.chunker import TextChunk, chunk_corpus
from mini_rag_engine.corpus import build_corpus


def _make_chunk(chunk_id: str, tokens: tuple[str, ...], doc_id: str = "doc_0") -> TextChunk:
    text = " ".join(tokens)
    return TextChunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        title="Test",
        topic="test",
        chunk_index=0,
        text=text,
        tokens=tokens,
        start_char=0,
        end_char=len(text),
        start_token=0,
        end_token=len(tokens),
    )


def test_bm25_exact_known_scores() -> None:
    chunks = [
        _make_chunk("c0", ("alpha", "beta", "alpha"), doc_id="d0"),
        _make_chunk("c1", ("beta", "gamma"), doc_id="d1"),
    ]
    retriever = BM25Retriever(k1=1.5, b=0.75).fit(chunks)

    expected_idf_alpha = math.log(1.0 + (2 - 1 + 0.5) / (1 + 0.5))
    expected_idf_beta = math.log(1.0 + (2 - 2 + 0.5) / (2 + 0.5))
    assert retriever.get_idf("alpha") == pytest.approx(expected_idf_alpha)
    assert retriever.get_idf("beta") == pytest.approx(expected_idf_beta)
    assert retriever.get_idf("missing") == 0.0

    # avgdl = 2.5, c0 length = 3 -> norm = 1 - 0.75 + 0.75 * (3 / 2.5) = 1.15
    expected_c0 = expected_idf_alpha * (2 * 2.5) / (2 + 1.5 * 1.15)
    hits = retriever.search("alpha", top_k=5)
    assert len(hits) == 1
    assert isinstance(hits[0], ScoredChunk)
    assert hits[0].chunk.chunk_id == "c0"
    assert hits[0].rank == 1
    assert hits[0].score == pytest.approx(expected_c0)

    all_scores = retriever.score_all("alpha")
    assert all_scores["c0"] == pytest.approx(expected_c0)
    assert all_scores["c1"] == 0.0


def test_bm25_k1_and_b_parameter_behavior() -> None:
    chunks = [
        _make_chunk("short", ("signal", "noise"), doc_id="d0"),
        _make_chunk("long_rep", ("signal", "signal", "a", "b", "c", "d"), doc_id="d1"),
    ]

    # With k1=0 and b=0, tf saturation and length normalization collapse to pure IDF.
    idf_only = BM25Retriever(k1=0.0, b=0.0, chunks=chunks)
    scores_flat = idf_only.score_all("signal")
    assert scores_flat["short"] == pytest.approx(scores_flat["long_rep"])
    assert scores_flat["short"] == pytest.approx(idf_only.get_idf("signal"))

    # Increasing b increases length penalty on longer chunks for equal tf.
    equal_tf_chunks = [
        _make_chunk("c_short", ("signal",), doc_id="d0"),
        _make_chunk("c_long", ("signal", "pad1", "pad2", "pad3", "pad4"), doc_id="d1"),
    ]
    no_len_norm = BM25Retriever(k1=1.2, b=0.0, chunks=equal_tf_chunks).score_all("signal")
    full_len_norm = BM25Retriever(k1=1.2, b=1.0, chunks=equal_tf_chunks).score_all("signal")
    assert no_len_norm["c_short"] == pytest.approx(no_len_norm["c_long"])
    assert full_len_norm["c_short"] > full_len_norm["c_long"]


def test_bm25_stopwords_and_empty_query_edge_cases() -> None:
    chunks = [
        _make_chunk("c0", ("the", "exoplanet", "transit"), doc_id="d0"),
        _make_chunk("c1", ("the", "stellar", "core"), doc_id="d1"),
    ]
    retriever = BM25Retriever(remove_stopwords=True, chunks=chunks)

    # Stopword-only or unseen queries return no hits.
    assert retriever.search("the and of", top_k=3) == []
    assert retriever.search("   ", top_k=3) == []
    assert retriever.search("nonexistent_term", top_k=3) == []

    # Repeated query terms accumulate score and ties break deterministically by chunk_id.
    tie_chunks = [
        _make_chunk("b_chunk", ("orbit", "star"), doc_id="d1"),
        _make_chunk("a_chunk", ("orbit", "moon"), doc_id="d0"),
    ]
    tie_hits = BM25Retriever(chunks=tie_chunks).search("orbit", top_k=2)
    assert [hit.chunk.chunk_id for hit in tie_hits] == ["a_chunk", "b_chunk"]
    assert [hit.rank for hit in tie_hits] == [1, 2]


def test_bm25_corpus_retrieval_accuracy() -> None:
    docs, queries = build_corpus()
    chunks = chunk_corpus(docs, chunk_size=35, overlap=10)
    retriever = BM25Retriever(k1=1.5, b=0.75, remove_stopwords=True).fit(chunks)

    assert retriever.is_fitted
    assert retriever.num_chunks == len(chunks)

    for query in queries:
        hits = retriever.search(query.text, top_k=3)
        assert len(hits) > 0
        top_doc_ids = {hit.chunk.doc_id for hit in hits}
        primary_docs = {doc_id for doc_id, grade in query.relevance.items() if grade == 3}
        assert top_doc_ids & primary_docs


def test_bm25_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        BM25Retriever(k1=-0.1)
    with pytest.raises(ValueError):
        BM25Retriever(k1=True)
    with pytest.raises(ValueError):
        BM25Retriever(b=-0.01)
    with pytest.raises(ValueError):
        BM25Retriever(b=1.01)
    with pytest.raises(ValueError):
        BM25Retriever(b=False)
    with pytest.raises(TypeError):
        BM25Retriever(remove_stopwords="yes")  # type: ignore[arg-type]

    unfitted = BM25Retriever()
    assert not unfitted.is_fitted
    with pytest.raises(RuntimeError):
        unfitted.search("exoplanet")
    with pytest.raises(RuntimeError):
        unfitted.score_all("exoplanet")
    with pytest.raises(RuntimeError):
        unfitted.get_idf("exoplanet")

    with pytest.raises(ValueError):
        unfitted.fit([])

    c0 = _make_chunk("dup", ("hello",))
    with pytest.raises(ValueError):
        unfitted.fit([c0, c0])

    fitted = BM25Retriever(chunks=[c0])
    with pytest.raises(ValueError):
        fitted.search("hello", top_k=0)
    with pytest.raises(ValueError):
        fitted.search("hello", top_k=True)
    with pytest.raises(TypeError):
        fitted.search(123)  # type: ignore[arg-type]

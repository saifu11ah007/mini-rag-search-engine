"""Tests for mini_rag_engine.chunker."""

from __future__ import annotations

import pytest

from mini_rag_engine.chunker import (
    STOPWORDS,
    TextChunk,
    chunk_corpus,
    chunk_document,
    normalize_text,
    tokenize,
    tokenize_with_spans,
)
from mini_rag_engine.corpus import Document, get_documents


def test_normalize_text_and_tokenize_known_values() -> None:
    raw = "  Grid-Scale\tBattery\n (LFP)  \uff21\uff22\uff23!  "
    assert normalize_text(raw) == "grid-scale battery (lfp) abc!"
    assert tokenize(raw) == ["grid", "scale", "battery", "lfp", "abc"]

    sentence = "The Raft leader sends a heartbeat to the cluster."
    filtered = tokenize(sentence, remove_stopwords=True)
    assert filtered == ["raft", "leader", "sends", "heartbeat", "cluster"]
    assert all(tok not in STOPWORDS for tok in filtered)


def test_tokenize_with_spans_matches_original_substrings() -> None:
    text = "Transit photometry: wide-gap, 100% accuracy."
    spans = tokenize_with_spans(text)
    assert [(tok, text[s:e]) for tok, s, e in spans] == [
        ("transit", "Transit"),
        ("photometry", "photometry"),
        ("wide", "wide"),
        ("gap", "gap"),
        ("100", "100"),
        ("accuracy", "accuracy"),
    ]


def test_chunk_document_sliding_window_overlap_and_metadata() -> None:
    doc = Document(
        doc_id="doc_1",
        title="Sample Title",
        topic="astronomy",
        text="alpha beta gamma delta epsilon zeta eta theta",
    )
    chunks = chunk_document(doc, chunk_size=4, overlap=2)

    assert len(chunks) == 3
    assert all(isinstance(chunk, TextChunk) for chunk in chunks)
    assert [chunk.chunk_id for chunk in chunks] == [
        "doc_1__chunk_000",
        "doc_1__chunk_001",
        "doc_1__chunk_002",
    ]
    assert [chunk.tokens for chunk in chunks] == [
        ("alpha", "beta", "gamma", "delta"),
        ("gamma", "delta", "epsilon", "zeta"),
        ("epsilon", "zeta", "eta", "theta"),
    ]
    assert [(chunk.start_token, chunk.end_token) for chunk in chunks] == [
        (0, 4),
        (2, 6),
        (4, 8),
    ]
    for chunk in chunks:
        assert chunk.doc_id == "doc_1"
        assert chunk.title == "Sample Title"
        assert chunk.topic == "astronomy"
        assert doc.text[chunk.start_char : chunk.end_char] == chunk.text


def test_chunk_document_edge_cases() -> None:
    empty_doc = Document("empty", "Empty", "botany", "   ... --- !!!  ")
    assert chunk_document(empty_doc, chunk_size=10, overlap=2) == []

    short_doc = Document("short", "Short", "botany", "one two three")
    short_chunks = chunk_document(short_doc, chunk_size=10, overlap=3)
    assert len(short_chunks) == 1
    assert short_chunks[0].tokens == ("one", "two", "three")
    assert short_chunks[0].text == "one two three"

    non_overlapping = chunk_document(
        Document("no_ov", "No Overlap", "botany", "a b c d e"),
        chunk_size=2,
        overlap=0,
    )
    assert [chunk.tokens for chunk in non_overlapping] == [
        ("a", "b"),
        ("c", "d"),
        ("e",),
    ]


def test_chunk_corpus_on_builtin_documents() -> None:
    docs = get_documents()
    chunks = chunk_corpus(docs, chunk_size=25, overlap=5)
    assert len(chunks) > len(docs)
    doc_map = {doc.doc_id: doc for doc in docs}
    assert {chunk.doc_id for chunk in chunks} == set(doc_map)
    for chunk in chunks:
        parent = doc_map[chunk.doc_id]
        assert parent.text[chunk.start_char : chunk.end_char] == chunk.text
        assert 1 <= len(chunk.tokens) <= 25


def test_invalid_inputs_raise_expected_errors() -> None:
    doc = Document("d1", "Title", "astronomy", "one two three four")

    with pytest.raises(TypeError):
        normalize_text(123)  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        tokenize_with_spans(None)  # type: ignore[arg-type]

    for bad_size, bad_overlap in [(0, 0), (-5, 0), (True, 0), (4, -1), (4, 4), (4, 5), (4, False)]:
        with pytest.raises(ValueError):
            chunk_document(doc, chunk_size=bad_size, overlap=bad_overlap)

    with pytest.raises(ValueError, match="Duplicate doc_id"):
        chunk_corpus([doc, doc], chunk_size=3, overlap=1)

"""Tests for the synthetic multi-topic corpus and QA queries module."""

from __future__ import annotations

import pytest

from mini_rag_engine.corpus import (
    TOPICS,
    Document,
    Query,
    build_corpus,
    get_documents,
    get_queries,
    validate_relevance,
)


def test_default_corpus_structure_and_integrity() -> None:
    docs, queries = build_corpus()
    assert len(TOPICS) == 5
    assert len(docs) == 15
    assert len(queries) == 15
    assert {doc.topic for doc in docs} == set(TOPICS)
    assert {query.topic for query in queries} == set(TOPICS)
    assert len({doc.doc_id for doc in docs}) == len(docs)
    assert len({query.query_id for query in queries}) == len(queries)
    for doc in docs:
        assert doc.title.strip()
        assert len(doc.text.split()) >= 40
    validate_relevance(docs, queries)


def test_topic_filtering_deduplication_and_isolation() -> None:
    docs, queries = build_corpus(topics=["astronomy", "botany", "astronomy"])
    assert len(docs) == 6
    assert len(queries) == 6
    assert {doc.topic for doc in docs} == {"astronomy", "botany"}
    assert {query.topic for query in queries} == {"astronomy", "botany"}
    assert get_documents(topics=["astronomy", "botany"]) == docs
    assert get_queries(topics=["astronomy", "botany"]) == queries

    # Mutating returned relevance mapping must not leak to future calls.
    original_map = dict(queries[0].relevance)
    queries[0].relevance["astro_01"] = 99
    _, fresh_queries = build_corpus(topics=["astronomy", "botany"])
    assert fresh_queries[0].relevance == original_map


def test_deterministic_shuffle() -> None:
    docs_unshuffled, queries_unshuffled = build_corpus(shuffle=False)
    docs_a, queries_a = build_corpus(seed=123, shuffle=True)
    docs_b, queries_b = build_corpus(seed=123, shuffle=True)
    docs_c, queries_c = build_corpus(seed=999, shuffle=True)

    assert docs_a == docs_b
    assert queries_a == queries_b
    assert [d.doc_id for d in docs_a] != [d.doc_id for d in docs_unshuffled]
    assert [q.query_id for q in queries_a] != [q.query_id for q in queries_unshuffled]
    assert [d.doc_id for d in docs_a] != [d.doc_id for d in docs_c]
    assert [q.query_id for q in queries_a] != [q.query_id for q in queries_c]


def test_graded_relevance_properties() -> None:
    docs, queries = build_corpus()
    doc_by_id = {doc.doc_id: doc for doc in docs}
    all_grades = {grade for query in queries for grade in query.relevance.values()}
    assert all_grades == {1, 2, 3}

    for query in queries:
        primary_docs = [doc_id for doc_id, grade in query.relevance.items() if grade == 3]
        assert len(primary_docs) >= 1
        assert all(doc_by_id[doc_id].topic == query.topic for doc_id in primary_docs)


def test_invalid_inputs_and_validation_errors() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        build_corpus(topics=[])
    with pytest.raises(ValueError, match="Unknown topic"):
        build_corpus(topics=["astronomy", "astrophysics"])

    valid_doc = Document("d1", "Title", "astronomy", "Some sample text.")
    with pytest.raises(ValueError, match="Duplicate doc_id"):
        validate_relevance([valid_doc, valid_doc], [])

    q1 = Query("q1", "Question?", "astronomy", {"d1": 3})
    with pytest.raises(ValueError, match="Duplicate query_id"):
        validate_relevance([valid_doc], [q1, q1])

    with pytest.raises(ValueError, match="empty relevance"):
        validate_relevance([valid_doc], [Query("q2", "Q?", "astronomy", {})])

    with pytest.raises(ValueError, match="missing document"):
        validate_relevance([valid_doc], [Query("q3", "Q?", "astronomy", {"missing": 2})])

    with pytest.raises(ValueError, match="invalid relevance grade"):
        validate_relevance([valid_doc], [Query("q4", "Q?", "astronomy", {"d1": 0})])

    with pytest.raises(ValueError, match="invalid relevance grade"):
        validate_relevance([valid_doc], [Query("q5", "Q?", "astronomy", {"d1": True})])

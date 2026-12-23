"""Text normalization, tokenization, and overlapping sliding-window chunking."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import re
import unicodedata

from mini_rag_engine.corpus import Document

_TOKEN_PATTERN = re.compile(r"[^\W_]+", flags=re.UNICODE)

STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "such",
        "that",
        "the",
        "their",
        "these",
        "this",
        "to",
        "was",
        "were",
        "which",
        "with",
    }
)


@dataclass(frozen=True)
class TextChunk:
    """An overlapping token-window chunk linked to its parent document and spans."""

    chunk_id: str
    doc_id: str
    title: str
    topic: str
    chunk_index: int
    text: str
    tokens: tuple[str, ...]
    start_char: int
    end_char: int
    start_token: int
    end_token: int


def normalize_text(text: str) -> str:
    """Apply NFKC normalization, lowercasing, and whitespace collapsing."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    normalized = unicodedata.normalize("NFKC", text).lower()
    return " ".join(normalized.split())


def tokenize_with_spans(
    text: str,
    remove_stopwords: bool = False,
) -> list[tuple[str, int, int]]:
    """Extract normalized alphanumeric tokens with exact character spans in text."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    spans: list[tuple[str, int, int]] = []
    for match in _TOKEN_PATTERN.finditer(text):
        token = unicodedata.normalize("NFKC", match.group(0)).lower()
        if remove_stopwords and token in STOPWORDS:
            continue
        spans.append((token, match.start(), match.end()))
    return spans


def tokenize(text: str, remove_stopwords: bool = False) -> list[str]:
    """Return normalized tokens extracted from text."""
    return [token for token, _, _ in tokenize_with_spans(text, remove_stopwords=remove_stopwords)]


def _validate_chunk_params(chunk_size: int, overlap: int) -> None:
    """Validate sliding-window chunking parameters."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if isinstance(overlap, bool) or not isinstance(overlap, int) or overlap < 0:
        raise ValueError("overlap must be a non-negative integer")
    if overlap >= chunk_size:
        raise ValueError("overlap must be strictly smaller than chunk_size")


def chunk_document(
    document: Document,
    chunk_size: int = 35,
    overlap: int = 10,
    remove_stopwords: bool = False,
) -> list[TextChunk]:
    """Split a document into overlapping token-window chunks with span metadata."""
    _validate_chunk_params(chunk_size, overlap)
    token_spans = tokenize_with_spans(document.text, remove_stopwords=remove_stopwords)
    if not token_spans:
        return []

    step = chunk_size - overlap
    total_tokens = len(token_spans)
    chunks: list[TextChunk] = []
    start = 0
    chunk_index = 0

    while start < total_tokens:
        end = min(start + chunk_size, total_tokens)
        window = token_spans[start:end]
        start_char = window[0][1]
        end_char = window[-1][2]
        chunks.append(
            TextChunk(
                chunk_id=f"{document.doc_id}__chunk_{chunk_index:03d}",
                doc_id=document.doc_id,
                title=document.title,
                topic=document.topic,
                chunk_index=chunk_index,
                text=document.text[start_char:end_char],
                tokens=tuple(tok for tok, _, _ in window),
                start_char=start_char,
                end_char=end_char,
                start_token=start,
                end_token=end,
            )
        )
        if end >= total_tokens:
            break
        start += step
        chunk_index += 1

    return chunks


def chunk_corpus(
    documents: Sequence[Document],
    chunk_size: int = 35,
    overlap: int = 10,
    remove_stopwords: bool = False,
) -> list[TextChunk]:
    """Chunk a sequence of documents into a flat list of TextChunk objects."""
    _validate_chunk_params(chunk_size, overlap)
    seen_ids: set[str] = set()
    all_chunks: list[TextChunk] = []
    for document in documents:
        if document.doc_id in seen_ids:
            raise ValueError(f"Duplicate doc_id found: {document.doc_id!r}")
        seen_ids.add(document.doc_id)
        all_chunks.extend(
            chunk_document(
                document,
                chunk_size=chunk_size,
                overlap=overlap,
                remove_stopwords=remove_stopwords,
            )
        )
    return all_chunks

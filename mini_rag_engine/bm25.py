"""Okapi BM25 inverted-index keyword retriever for TextChunk scoring."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
import math

from mini_rag_engine.chunker import STOPWORDS, TextChunk, tokenize


@dataclass(frozen=True)
class ScoredChunk:
    """A retrieved text chunk paired with its BM25 score and 1-based rank."""

    chunk: TextChunk
    score: float
    rank: int


def _validate_bm25_params(k1: float, b: float) -> tuple[float, float]:
    """Validate Okapi BM25 saturation and length-normalization parameters."""
    if isinstance(k1, bool) or not isinstance(k1, (int, float)) or math.isnan(k1) or k1 < 0:
        raise ValueError("k1 must be a non-negative number")
    if isinstance(b, bool) or not isinstance(b, (int, float)) or math.isnan(b) or not 0.0 <= b <= 1.0:
        raise ValueError("b must be a number in [0.0, 1.0]")
    return float(k1), float(b)


class BM25Retriever:
    """Okapi BM25 inverted-index retriever over TextChunk sequences."""

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        remove_stopwords: bool = False,
        chunks: Sequence[TextChunk] | None = None,
    ) -> None:
        self.k1, self.b = _validate_bm25_params(k1, b)
        if not isinstance(remove_stopwords, bool):
            raise TypeError("remove_stopwords must be a bool")
        self.remove_stopwords = remove_stopwords

        self._chunks: list[TextChunk] = []
        self._chunk_lengths: list[int] = []
        self._avgdl: float = 0.0
        self._idf: dict[str, float] = {}
        self._postings: dict[str, list[tuple[int, int]]] = {}
        self._fitted: bool = False

        if chunks is not None:
            self.fit(chunks)

    @property
    def is_fitted(self) -> bool:
        """Return whether the inverted index has been built."""
        return self._fitted

    @property
    def num_chunks(self) -> int:
        """Return the number of indexed chunks."""
        return len(self._chunks)

    def fit(self, chunks: Sequence[TextChunk]) -> BM25Retriever:
        """Build the inverted index and IDF table from a sequence of chunks."""
        chunk_list = list(chunks)
        if not chunk_list:
            raise ValueError("chunks must not be empty")

        seen_ids: set[str] = set()
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        doc_freqs: Counter[str] = Counter()
        chunk_lengths: list[int] = []

        for idx, chunk in enumerate(chunk_list):
            if not isinstance(chunk, TextChunk):
                raise TypeError("all items in chunks must be TextChunk instances")
            if chunk.chunk_id in seen_ids:
                raise ValueError(f"Duplicate chunk_id found: {chunk.chunk_id!r}")
            seen_ids.add(chunk.chunk_id)

            tokens = (
                tuple(tok for tok in chunk.tokens if tok not in STOPWORDS)
                if self.remove_stopwords
                else chunk.tokens
            )
            chunk_lengths.append(len(tokens))
            term_counts = Counter(tokens)
            for term, tf in term_counts.items():
                postings[term].append((idx, tf))
                doc_freqs[term] += 1

        num_docs = len(chunk_list)
        avgdl = sum(chunk_lengths) / num_docs
        idf = {
            term: math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5))
            for term, df in doc_freqs.items()
        }

        self._chunks = chunk_list
        self._chunk_lengths = chunk_lengths
        self._avgdl = avgdl
        self._idf = idf
        self._postings = dict(postings)
        self._fitted = True
        return self

    def get_idf(self, term: str) -> float:
        """Return the BM25 IDF weight for a term, or 0.0 if unseen."""
        if not self._fitted:
            raise RuntimeError("BM25Retriever must be fitted before querying IDF values")
        if not isinstance(term, str):
            raise TypeError("term must be a string")
        return self._idf.get(term, 0.0)

    def _score_tokens(self, query_tokens: Sequence[str]) -> dict[int, float]:
        """Accumulate BM25 scores across postings matching query_tokens."""
        scores: dict[int, float] = defaultdict(float)
        if not query_tokens or self._avgdl == 0.0:
            return scores

        for term in query_tokens:
            idf = self._idf.get(term)
            if idf is None:
                continue
            for chunk_idx, tf in self._postings[term]:
                dl = self._chunk_lengths[chunk_idx]
                norm = 1.0 - self.b + self.b * (dl / self._avgdl)
                denom = tf + self.k1 * norm
                if denom > 0.0:
                    scores[chunk_idx] += idf * (tf * (self.k1 + 1.0)) / denom
        return scores

    def score_all(self, query: str) -> dict[str, float]:
        """Return BM25 scores keyed by chunk_id for all indexed chunks."""
        if not self._fitted:
            raise RuntimeError("BM25Retriever must be fitted before scoring")
        if not isinstance(query, str):
            raise TypeError("query must be a string")

        query_tokens = tokenize(query, remove_stopwords=self.remove_stopwords)
        raw_scores = self._score_tokens(query_tokens)
        return {
            chunk.chunk_id: raw_scores.get(idx, 0.0)
            for idx, chunk in enumerate(self._chunks)
        }

    def search(self, query: str, top_k: int = 5) -> list[ScoredChunk]:
        """Return the top-k matching chunks ranked by descending BM25 score."""
        if not self._fitted:
            raise RuntimeError("BM25Retriever must be fitted before searching")
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        query_tokens = tokenize(query, remove_stopwords=self.remove_stopwords)
        raw_scores = self._score_tokens(query_tokens)
        ranked = sorted(
            raw_scores.items(),
            key=lambda item: (-item[1], self._chunks[item[0]].chunk_id),
        )[:top_k]
        return [
            ScoredChunk(chunk=self._chunks[idx], score=score, rank=rank)
            for rank, (idx, score) in enumerate(ranked, start=1)
        ]

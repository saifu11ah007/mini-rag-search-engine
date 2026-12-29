"""TF-IDF and truncated SVD latent semantic analysis dense retriever."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import math

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import svds

from mini_rag_engine.bm25 import ScoredChunk
from mini_rag_engine.chunker import STOPWORDS, TextChunk, tokenize


def _validate_lsa_params(
    n_components: int,
    remove_stopwords: bool,
    sublinear_tf: bool,
    random_state: int,
) -> None:
    """Validate LSARetriever configuration parameters."""
    if isinstance(n_components, bool) or not isinstance(n_components, int) or n_components <= 0:
        raise ValueError("n_components must be a positive integer")
    if not isinstance(remove_stopwords, bool):
        raise TypeError("remove_stopwords must be a bool")
    if not isinstance(sublinear_tf, bool):
        raise TypeError("sublinear_tf must be a bool")
    if isinstance(random_state, bool) or not isinstance(random_state, int):
        raise ValueError("random_state must be an integer")


class LSARetriever:
    """Dense cosine-similarity retriever using TF-IDF and truncated SVD."""

    def __init__(
        self,
        n_components: int = 16,
        remove_stopwords: bool = True,
        sublinear_tf: bool = True,
        random_state: int = 42,
        chunks: Sequence[TextChunk] | None = None,
    ) -> None:
        _validate_lsa_params(n_components, remove_stopwords, sublinear_tf, random_state)
        self.n_components = n_components
        self.remove_stopwords = remove_stopwords
        self.sublinear_tf = sublinear_tf
        self.random_state = random_state

        self._chunks: list[TextChunk] = []
        self._vocab: dict[str, int] = {}
        self._idf: np.ndarray = np.empty(0, dtype=np.float64)
        self._vt: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._singular_values: np.ndarray = np.empty(0, dtype=np.float64)
        self._normalized_embeddings: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._fitted = False

        if chunks is not None:
            self.fit(chunks)

    @property
    def is_fitted(self) -> bool:
        """Return whether the TF-IDF matrix and SVD decomposition are fitted."""
        return self._fitted

    @property
    def num_chunks(self) -> int:
        """Return the number of indexed chunks."""
        return len(self._chunks)

    @property
    def vocab_size(self) -> int:
        """Return the size of the fitted term vocabulary."""
        return len(self._vocab)

    @property
    def effective_components(self) -> int:
        """Return the actual number of retained SVD latent dimensions."""
        return int(self._singular_values.shape[0])

    @property
    def singular_values(self) -> np.ndarray:
        """Return a copy of the fitted singular values in descending order."""
        if not self._fitted:
            raise RuntimeError("LSARetriever must be fitted before accessing singular_values")
        return self._singular_values.copy()

    def _build_tfidf_matrix(self, tokenized_chunks: list[tuple[str, ...]]) -> csr_matrix:
        """Construct an L2-normalized TF-IDF CSR matrix over tokenized chunks."""
        num_chunks = len(tokenized_chunks)
        doc_freqs: Counter[str] = Counter()
        for tokens in tokenized_chunks:
            doc_freqs.update(set(tokens))
        if not doc_freqs:
            raise ValueError("Vocabulary is empty after tokenization")

        vocab = {term: idx for idx, term in enumerate(sorted(doc_freqs))}
        idf = np.array(
            [math.log((1.0 + num_chunks) / (1.0 + doc_freqs[term])) + 1.0 for term in vocab],
            dtype=np.float64,
        )

        rows: list[int] = []
        cols: list[int] = []
        data: list[float] = []
        for row_idx, tokens in enumerate(tokenized_chunks):
            for term, count in Counter(tokens).items():
                col_idx = vocab[term]
                tf = 1.0 + math.log(count) if self.sublinear_tf else float(count)
                rows.append(row_idx)
                cols.append(col_idx)
                data.append(tf * idf[col_idx])

        matrix = csr_matrix((data, (rows, cols)), shape=(num_chunks, len(vocab)), dtype=np.float64)
        norms = np.sqrt(matrix.multiply(matrix).sum(axis=1)).A1
        inv_norms = np.where(norms > 0.0, 1.0 / np.where(norms > 0.0, norms, 1.0), 0.0)
        normalized = diags(inv_norms) @ matrix

        self._vocab = vocab
        self._idf = idf
        return normalized.tocsr()

    def fit(self, chunks: Sequence[TextChunk]) -> LSARetriever:
        """Fit the TF-IDF vectorizer and truncated SVD projection on chunks."""
        chunk_list = list(chunks)
        if not chunk_list:
            raise ValueError("chunks must not be empty")

        seen_ids: set[str] = set()
        tokenized_chunks: list[tuple[str, ...]] = []
        for chunk in chunk_list:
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
            tokenized_chunks.append(tokens)

        tfidf = self._build_tfidf_matrix(tokenized_chunks)
        min_dim = min(tfidf.shape)
        k = min(self.n_components, min_dim)

        if k < min_dim:
            rng = np.random.default_rng(self.random_state)
            v0 = rng.standard_normal(min_dim)
            u, s, vt = svds(tfidf, k=k, v0=v0)
            order = np.argsort(s)[::-1]
            u, s, vt = u[:, order], s[order], vt[order, :]
        else:
            u, s, vt = np.linalg.svd(tfidf.toarray(), full_matrices=False)
            u, s, vt = u[:, :k], s[:k], vt[:k, :]

        embeddings = u * s
        emb_norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        safe_norms = np.where(emb_norms > 0.0, emb_norms, 1.0)

        self._chunks = chunk_list
        self._vt = vt
        self._singular_values = s
        self._normalized_embeddings = embeddings / safe_norms
        self._fitted = True
        return self

    def transform_query(self, query: str) -> np.ndarray:
        """Project a query into the L2-normalized latent semantic space."""
        if not self._fitted:
            raise RuntimeError("LSARetriever must be fitted before transforming queries")
        if not isinstance(query, str):
            raise TypeError("query must be a string")

        tokens = tokenize(query, remove_stopwords=self.remove_stopwords)
        q_vec = np.zeros(len(self._vocab), dtype=np.float64)
        for term, count in Counter(tokens).items():
            idx = self._vocab.get(term)
            if idx is not None:
                tf = 1.0 + math.log(count) if self.sublinear_tf else float(count)
                q_vec[idx] = tf * self._idf[idx]

        q_norm = float(np.linalg.norm(q_vec))
        if q_norm == 0.0:
            return np.zeros(self.effective_components, dtype=np.float64)

        q_lsa = (q_vec / q_norm) @ self._vt.T
        lsa_norm = float(np.linalg.norm(q_lsa))
        if lsa_norm == 0.0:
            return np.zeros(self.effective_components, dtype=np.float64)
        return q_lsa / lsa_norm

    def _compute_scores(self, query: str) -> tuple[np.ndarray, bool]:
        """Compute cosine similarities for query across all indexed chunks."""
        q_lsa = self.transform_query(query)
        if not np.any(q_lsa):
            return np.zeros(len(self._chunks), dtype=np.float64), False
        scores = np.clip(self._normalized_embeddings @ q_lsa, -1.0, 1.0)
        return scores, True

    def score_all(self, query: str) -> dict[str, float]:
        """Return cosine similarity scores keyed by chunk_id for all chunks."""
        scores, _ = self._compute_scores(query)
        return {
            chunk.chunk_id: float(scores[idx])
            for idx, chunk in enumerate(self._chunks)
        }

    def search(self, query: str, top_k: int = 5) -> list[ScoredChunk]:
        """Return the top-k chunks ranked by descending LSA cosine similarity."""
        if not self._fitted:
            raise RuntimeError("LSARetriever must be fitted before searching")
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        scores, has_signal = self._compute_scores(query)
        if not has_signal:
            return []

        ranked_indices = sorted(
            range(len(self._chunks)),
            key=lambda idx: (-float(scores[idx]), self._chunks[idx].chunk_id),
        )[:top_k]
        return [
            ScoredChunk(chunk=self._chunks[idx], score=float(scores[idx]), rank=rank)
            for rank, idx in enumerate(ranked_indices, start=1)
        ]

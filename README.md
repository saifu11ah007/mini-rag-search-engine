# Mini RAG Search Engine

Mini RAG Search Engine is a self-contained, offline retrieval engine for question answering built from scratch in Python using only the standard library, NumPy, and SciPy. It combines overlapping text chunking, Okapi BM25 keyword search, latent semantic analysis dense vector search, hybrid rank fusion, and lightweight feature-based reranking. An integrated evaluation suite benchmarks each retrieval stage with Recall@k, MRR, and nDCG@k on a built-in synthetic QA corpus.

| Module | What it does | Status |
| --- | --- | --- |
| `corpus` | Generates a built-in synthetic multi-topic document corpus and labeled QA queries with graded relevance judgments for offline evaluation. | Done |
| `chunker` | Provides text normalization, tokenization, and sliding-window overlapping chunking with parent document and span metadata. | Planned |
| `bm25` | Implements an Okapi BM25 inverted-index keyword retriever from scratch with configurable k1 and b parameters for top-k chunk scoring. | Planned |
| `lsa_retriever` | Constructs a TF-IDF term-chunk matrix and applies truncated SVD latent semantic analysis using NumPy and SciPy for dense cosine-similarity retrieval. | Planned |
| `fusion` | Merges ranked candidate lists from heterogeneous retrievers via reciprocal rank fusion (RRF) and min-max normalized weighted score blending. | Planned |
| `reranker` | Rescores top candidate chunks using a feature-based scorer combining exact phrase matches, query-term coverage, term proximity, and upstream retriever scores. | Planned |
| `metrics` | Computes Recall@k, Mean Reciprocal Rank (MRR), and Normalized Discounted Cumulative Gain (nDCG@k) per query and aggregates mean evaluation reports. | Planned |
| `pipeline` | Connects corpus generation, chunking, BM25, LSA, hybrid fusion, reranking, and evaluation into an end-to-end retriever with a runnable main() demo comparing each stage. | Planned |

## Run the tests

```
pip install -r requirements.txt
python -m pytest
```

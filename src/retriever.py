"""Step 5: Retrieval. Embed a question and find the most similar stored chunks."""

from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np

from src import config
from src.embedder import embed_query
from src.vector_store import get_collection

RETRIEVAL_MODES = ("dense", "hybrid")
RERANKERS = ("none", *config.RERANKER_MODELS)   # ("none", "minilm", "bge")


def _similarity_pct(distance: float, space: str) -> float:
    """Convert a Chroma distance into cosine similarity as a 0–100 percentage.

    Valid because the embedding model normalizes its vectors to unit length:
      - "l2" (Chroma's default) is SQUARED Euclidean, and for unit vectors
        d = 2 - 2·cos, so cos = 1 - d/2.
      - "cosine" and "ip" distances are both 1 - cos for unit vectors.
    Clamped at 0, since unrelated text can score slightly negative.
    """
    cosine = 1 - distance / 2 if space == "l2" else 1 - distance
    return round(max(0.0, cosine) * 100, 1)


class IndexNotBuiltError(RuntimeError):
    """The vector store is empty, so there is nothing to ground an answer in."""


def _hybrid_ids(collection, question: str, query_embedding: List[float], top_k: int) -> List[str]:
    """Fuse the dense and BM25 rankings with weighted reciprocal rank fusion (RRF).

    Each list gives a chunk weight / (RRF_K + rank); a chunk in both lists gets both.
    Only ranks are used, because cosine and BM25 scores are on different scales.
    """
    from src.keyword_index import keyword_search  # only hybrid mode needs rank_bm25

    n = min(config.HYBRID_CANDIDATES, collection.count())
    dense = collection.query(query_embeddings=[query_embedding], n_results=n)["ids"][0]
    sparse = keyword_search(question, n)

    scores: Dict[str, float] = defaultdict(float)
    for ranking, weight in ((dense, 1.0), (sparse, config.HYBRID_BM25_WEIGHT)):
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] += weight / (config.RRF_K + rank)
    return sorted(scores, key=scores.get, reverse=True)[:top_k]


def _rows_for_ids(collection, ids: List[str], query_embedding: List[float]):
    """(text, metadata, cosine distance) for each id, in the order given."""
    got = collection.get(ids=ids, include=["documents", "metadatas", "embeddings"])
    # collection.get returns rows in storage order, not the order of `ids`.
    by_id = {
        chunk_id: (doc, meta, emb)
        for chunk_id, doc, meta, emb in zip(
            got["ids"], got["documents"], got["metadatas"], got["embeddings"]
        )
    }
    query = np.asarray(query_embedding)
    rows = []
    for chunk_id in ids:
        doc, meta, emb = by_id[chunk_id]
        # Fused and rerank scores aren't similarities, so report each chunk's real
        # cosine distance (vectors are unit length, so 1 - dot product).
        rows.append((doc, meta, float(1 - np.dot(query, emb))))
    return rows


def retrieve(
    question: str,
    top_k: Optional[int] = None,
    mode: Optional[str] = None,
    reranker: Optional[str] = None,
) -> List[Dict]:
    top_k = top_k or config.TOP_K
    mode = mode or config.RETRIEVAL_MODE
    reranker = reranker or config.RERANKER
    if mode not in RETRIEVAL_MODES:
        raise ValueError(f"Unknown retrieval mode {mode!r}; use one of {RETRIEVAL_MODES}.")
    if reranker not in RERANKERS:
        raise ValueError(f"Unknown reranker {reranker!r}; use one of {RERANKERS}.")
    collection = get_collection()
    if collection.count() == 0:
        raise IndexNotBuiltError("The index is empty. Run `python main.py index` first.")
    query_embedding = embed_query(question)

    if mode == "hybrid" or reranker != "none":
        # First stage: a longer list when a reranker will choose from it.
        n = min(config.RERANK_CANDIDATES if reranker != "none" else top_k, collection.count())
        if mode == "hybrid":
            ids = _hybrid_ids(collection, question, query_embedding, n)
        else:
            ids = collection.query(query_embeddings=[query_embedding], n_results=n)["ids"][0]
        rows = _rows_for_ids(collection, ids, query_embedding)
        if reranker != "none":
            from src.reranker import rerank  # only reranking needs the cross-encoder

            rows = [rows[i] for i in rerank(question, [r[0] for r in rows], reranker)]
        rows = rows[:top_k]
        space = "cosine"  # _rows_for_ids computes cosine distance itself
    else:
        results = collection.query(query_embeddings=[query_embedding], n_results=top_k)
        rows = zip(results["documents"][0], results["metadatas"][0], results["distances"][0])
        # Read the metric from the collection itself, not config, so the conversion stays
        # correct for an index built before DISTANCE_METRIC changed. Chroma's default is "l2".
        space = (collection.metadata or {}).get("hnsw:space", "l2")

    chunks: List[Dict] = []
    for doc, meta, dist in rows:
        chunks.append({
            "text": doc,
            "source": meta["source"],
            "page": meta["page"],
            "section": meta.get("section", ""),  # "" unless indexed with CHUNK_STRATEGY=structural
            "distance": dist,
            "similarity": _similarity_pct(dist, space),
        })
    return chunks

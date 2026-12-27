"""Optional second-stage reranking with a cross-encoder.

A cross-encoder reads the question and one chunk together and scores how well the
chunk answers the question. That's more accurate than comparing two separately
computed vectors, but nothing can be precomputed, so it only reorders the first
RERANK_CANDIDATES results of dense or hybrid search.

The model downloads on first use (MiniLM ~90 MB, BGE ~1.1 GB) and stays loaded for
the life of the process.
"""

from functools import lru_cache
from typing import List

from src import config


@lru_cache(maxsize=None)
def _model(name: str):
    from sentence_transformers import CrossEncoder  # heavy import; only when reranking

    return CrossEncoder(name, max_length=512)


def rerank(question: str, docs: List[str], reranker: str) -> List[int]:
    """Indices into `docs`, ordered by cross-encoder score, best first."""
    model = _model(config.RERANKER_MODELS[reranker])
    scores = model.predict([(question, doc) for doc in docs])
    return sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)

"""Keyword (BM25) search over the chunks already stored in Chroma, for hybrid retrieval.

Nothing extra is saved to disk: the BM25 index is built from Chroma's stored chunk
text on the first hybrid question of a process and cached until the collection
changes (re-index or `add`). Building takes about 0.25 s for 2,340 chunks; each
search after that takes a few milliseconds.
"""

import re
from typing import Dict, List, Tuple

from rank_bm25 import BM25Okapi

from src.vector_store import get_collection

_TOKEN = re.compile(r"[a-z0-9_]+")
# Question words that would match almost every chunk. "python" is here because every
# Think Python question contains it, so it only rewards chunks that repeat the word.
_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i if in into is it its of on or "
    "the this that to was what when where which who why with you your python".split()
)

# (collection id, chunk count) -> (BM25 index, chunk ids in the same order)
_cache: Dict[Tuple[str, int], Tuple[BM25Okapi, List[str]]] = {}


def tokenize(text: str) -> List[str]:
    """Lowercase words and numbers, without stopwords. No stemming: "tuples" != "tuple"."""
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


def _index() -> Tuple[BM25Okapi, List[str]]:
    collection = get_collection()
    key = (str(collection.id), collection.count())
    if key not in _cache:
        _cache.clear()  # an older index of the same collection is now stale
        data = collection.get(include=["documents"])
        bm25 = BM25Okapi([tokenize(doc) for doc in data["documents"]])
        _cache[key] = (bm25, data["ids"])
    return _cache[key]


def keyword_search(question: str, n: int) -> List[str]:
    """Ids of the n chunks with the highest BM25 score, best first.

    Chunks sharing no word with the question score 0 and are left out, so this can
    return fewer than n ids (or none, for a question made only of stopwords).
    """
    terms = tokenize(question)
    if not terms:
        return []
    bm25, ids = _index()
    scores = bm25.get_scores(terms)
    ranked = sorted(range(len(ids)), key=lambda i: scores[i], reverse=True)[:n]
    return [ids[i] for i in ranked if scores[i] > 0]

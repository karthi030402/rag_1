"""Step 8: Evaluation. Measure retrieval accuracy and answer quality against a
hand-labeled golden set (src/eval_data.py), independently of each other.

Retrieval is scored two ways, on purpose:
  - by PAGE + SOURCE (Hit Rate@k, MRR) — cheap and exact, but only a proxy: a
    chunk can share the "right" page number without containing the actual
    defining sentence, since chunking can split one page into pieces where
    only one piece has the relevant text; conversely a definition can spill
    onto the next physical page, making a "wrong" page number actually
    correct content. Source is checked alongside page because page numbers
    are only unique within one book — with multiple PDFs in data/, two books
    can both have a "page 31," and checking page alone would count a match
    against the wrong book as a hit.
  - by CONTENT (expected_phrase found in the retrieved chunk's real text) —
    more expensive to prepare (needs a verified phrase per question) but
    immune to that page-boundary/chunking artifact, since it checks what was
    actually retrieved rather than a metadata label.
Reporting both, side by side, is what surfaces the gap between them.

Generation is scored with a simple keyword-containment check rather than an
LLM-as-judge, to keep evaluation free and fast (no extra API/model calls
beyond the ones already being tested).
"""

import re
from typing import Dict, List

from src.eval_data import GOLDEN_SET
from src.pipeline import ask
from src.retriever import retrieve


_QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})


def _normalize(text: str) -> str:
    """Lowercase, straighten curly quotes and collapse whitespace, so a phrase
    that wraps onto a new line in the PDF, or "Cohen’s" vs "Cohen's", still
    matches. The wording itself must still be exact."""
    return re.sub(r"\s+", " ", text.translate(_QUOTES)).lower().strip()


def _match_group(answer: str, group) -> "str | None":
    """Return the first alternative of a keyword group found in the answer, or None.

    Must not be preceded by a letter/digit: "each" won't match "reach", but
    "repeat" still matches "repeatedly". (Unlike a \\b word boundary, this also
    works for alternatives starting with punctuation, like "'w'".)
    A plain string is a one-alternative group.
    """
    for alt in [group] if isinstance(group, str) else group:
        if re.search(r"(?<!\w)" + re.escape(_normalize(alt)), answer):
            return alt
    return None


def _first_rank_matching(items_in_rank_order: List, predicate) -> "int | None":
    for i, item in enumerate(items_in_rank_order, start=1):
        if predicate(item):
            return i
    return None


def _answerable(golden_set: List[Dict]) -> List[Dict]:
    # Questions the books don't cover have no expected page; they only test generation.
    return [item for item in golden_set if item.get("expected_page") is not None]


def _breakdown(per_question: List[Dict], key: str, passed: str) -> Dict[str, str]:
    """e.g. {"definition": "17/19", "how-why": "5/7"} for the given pass flag."""
    groups: Dict[str, List[bool]] = {}
    for q in per_question:
        groups.setdefault(q[key], []).append(bool(q[passed]))
    return {k: f"{sum(v)}/{len(v)}" for k, v in groups.items()}


def evaluate_retrieval(golden_set: List[Dict] = GOLDEN_SET) -> Dict:
    golden_set = _answerable(golden_set)
    page_hits = 0
    page_reciprocal_ranks = []
    content_hits = 0
    content_reciprocal_ranks = []
    per_question = []

    for item in golden_set:
        chunks = retrieve(item["question"])
        pages = [c["page"] for c in chunks]

        page_rank = _first_rank_matching(
            chunks,
            lambda c: c["page"] == item["expected_page"] and c["source"] == item["expected_source"],
        )
        page_hit = page_rank is not None
        page_hits += page_hit
        page_reciprocal_ranks.append(1 / page_rank if page_hit else 0)

        phrase = _normalize(item["expected_phrase"])
        content_rank = _first_rank_matching(chunks, lambda c: phrase in _normalize(c["text"]))
        content_hit = content_rank is not None
        content_hits += content_hit
        content_reciprocal_ranks.append(1 / content_rank if content_hit else 0)

        per_question.append({
            "question": item["question"],
            "type": item.get("type", "definition"),
            "book": item["expected_source"],
            "expected_page": item["expected_page"],
            "retrieved_pages": pages,
            "retrieved": [(c["source"], c["page"]) for c in chunks],
            "page_hit": page_hit,
            "page_rank": page_rank,
            "content_hit": content_hit,
            "content_rank": content_rank,
        })

    n = len(golden_set)
    return {
        "page_hit_rate": page_hits / n,
        "page_mrr": sum(page_reciprocal_ranks) / n,
        "content_hit_rate": content_hits / n,
        "content_mrr": sum(content_reciprocal_ranks) / n,
        "content_hits_by_type": _breakdown(per_question, "type", "content_hit"),
        "content_hits_by_book": _breakdown(per_question, "book", "content_hit"),
        "per_question": per_question,
    }


def evaluate_generation(golden_set: List[Dict] = GOLDEN_SET) -> Dict:
    correct = 0
    per_question = []

    for item in golden_set:
        result = ask(item["question"])
        answer = _normalize(result["answer"])
        hits = [_match_group(answer, g) for g in item["expected_keywords"]]
        matched = [h for h in hits if h is not None]
        passed = all(h is not None for h in hits)
        correct += passed
        per_question.append({
            "question": item["question"],
            "type": item.get("type", "definition"),
            "book": item.get("expected_source") or "(none)",
            "answer": result["answer"],
            "expected_keywords": item["expected_keywords"],
            "matched_keywords": matched,
            "passed": passed,
        })

    n = len(golden_set)
    return {
        "answer_accuracy": correct / n,
        "passed_by_type": _breakdown(per_question, "type", "passed"),
        "passed_by_book": _breakdown(per_question, "book", "passed"),
        "per_question": per_question,
    }


def run_evaluation() -> Dict:
    return {
        "retrieval": evaluate_retrieval(),
        "generation": evaluate_generation(),
    }

"""Step 2: Chunking. Split page text into overlapping chunks sized for embedding.

Three strategies (config.CHUNK_STRATEGY):
  - "sentence" (default): pack whole sentences into chunks of up to CHUNK_SIZE
    characters. A chunk never starts or ends mid-sentence, so a definition like
    "A function that calls itself is recursive" is never cut in half.
  - "structural": the same sentence packing, but over the book's own sections
    ("2.1 Histograms") instead of pages. A chunk never mixes two sections, a
    section that runs over a page break is packed as one text, and each chunk is
    embedded with its chapter and section title in front (see embedding_text).
  - "fixed": the original sliding window of CHUNK_SIZE characters. Kept so the
    strategies can be compared in the evaluation log.
"""

import math
import re
from bisect import bisect_right
from itertools import groupby
from typing import Dict, List, Optional, Tuple

from src import config

# A sentence ends at . ! or ? (optionally followed by a closing quote or bracket),
# then whitespace, then something that can start a sentence: a capital letter,
# an opening quote/bracket, or a ">>>" interpreter prompt. Requiring the capital
# avoids splitting "e.g. a list", "i.e. the" and URLs like "thinkpython. com".
_SENTENCE_END = re.compile(r"(?<=[.!?])([”\"')\]]?)\s+(?=[A-Z“\"(\[•]|>>>)")
# A page's final sentence shorter than this is folded into the previous chunk
# (which may then exceed CHUNK_SIZE by up to this much) instead of standing alone.
MIN_TAIL_CHARS = 200
# The last sentence of a chunk is always repeated in the next one if it is at
# most this many times CHUNK_OVERLAP, even when it is longer than the overlap.
MAX_CARRY_FACTOR = 2

# --- Structural chunking ------------------------------------------------------
# A numbered section heading alone on a line: "2.1 Histograms", "B.4 Hashtables",
# "4.9 docstring". The title must start with a letter, so rows of numbers in a
# table ("1.0 1.0 1.0 0.0") don't match; one ending in a full stop is a sentence
# ("0.27 ounces per year, or 0.17 pounds per decade."), not a heading.
_SECTION_HEADING = re.compile(r"^(\d{1,2}|[A-Z])\.(\d{1,2}) +([A-Za-z].{0,70})$")
# A chapter opening: "Chapter 3" or "Appendix A" alone on a line, title on the next.
_CHAPTER_HEADING = re.compile(r"^(?:Chapter \d{1,2}|Appendix [A-Z])$")
# Joins chapter and section titles in a chunk's header.
_HEADER_SEP = " › "

# Values accepted for config.CHUNK_STRATEGY (and `main.py index --chunking`).
CHUNK_STRATEGIES = ("sentence", "structural", "fixed")


def _sentence_spans(text: str) -> List[Tuple[int, int]]:
    """(start, end) offsets of each sentence in text. Chunks are later cut from
    the original text by these offsets, so line breaks (code!) are kept as-is."""
    spans, start = [], 0
    for match in _SENTENCE_END.finditer(text):
        end = match.start() + len(match.group(1))  # keep a closing quote/bracket with its sentence
        spans.append((start, end))
        start = match.end()
    spans.append((start, len(text)))
    return [(s, e) for s, e in spans if text[s:e].strip()]


def _window_spans(start: int, end: int, size: int, overlap: int) -> List[Tuple[int, int]]:
    """Fixed-size character windows over text[start:end]."""
    spans = []
    while start < end:
        spans.append((start, min(start + size, end)))
        if start + size >= end:
            break
        start += size - overlap
    return spans


def _window_split(text: str, size: int, overlap: int) -> List[str]:
    """The "fixed" strategy: a sliding window of `size` characters."""
    pieces = (text[s:e].strip() for s, e in _window_spans(0, len(text), size, overlap))
    return [p for p in pieces if p]


def _pack_sentences(text: str, size: int, overlap: int) -> List[str]:
    """Greedily pack whole sentences into chunks, repeating the last sentence(s) of
    each chunk (up to `overlap` characters) at the start of the next one.

    The page is split into equal-ish chunks rather than "full, full, leftover":
    a 1,000-character page becomes two ~500-character chunks, not 800 + 200,
    so no chunk is a short scrap with too little context to embed well.
    A single sentence longer than `size` (e.g. a long code listing with no full
    stop) falls back to fixed windows.
    """
    return [text[s:e].strip() for s, e in _pack_sentence_spans(text, size, overlap)]


def _pack_sentence_spans(text: str, size: int, overlap: int) -> List[Tuple[int, int]]:
    """_pack_sentences, as (start, end) offsets into text, so a caller can tell
    which page each chunk starts on."""
    if len(text) <= size:
        return [(0, len(text))]
    units: List[Tuple[int, int]] = []
    for s, e in _sentence_spans(text):
        units.extend([(s, e)] if e - s <= size else _window_spans(s, e, size, overlap))

    # Each chunk after the first repeats up to `overlap` characters, so it adds
    # about (size - overlap) new ones. Spread the page's text evenly over that
    # many chunks; `target` is how much NEW text each chunk should take.
    target = len(text) / math.ceil((len(text) - overlap) / (size - overlap))
    groups: List[List[Tuple[int, int]]] = []
    current: List[Tuple[int, int]] = []
    new_from = 0  # offset where the current chunk's new (not repeated) text starts
    for unit in units:
        if current and (unit[1] - current[0][0] > size or current[-1][1] - new_from >= target):
            groups.append(current)
            # Overlap: carry trailing sentences that fit in `overlap` characters.
            # Textbook sentences are often longer than that budget (a quarter are
            # over 150 chars), so always carry at least the last sentence unless
            # it exceeds MAX_CARRY_FACTOR × overlap; otherwise ~40% of chunks
            # would start with no context at all.
            carried = [u for u in current if current[-1][1] - u[0] <= overlap]
            if not carried and current[-1][1] - current[-1][0] <= MAX_CARRY_FACTOR * overlap:
                carried = current[-1:]
            # Never carry so much that the new sentence would overflow the chunk.
            carried = [u for u in carried if unit[1] - u[0] <= size]
            current = carried
            new_from = unit[0]
        current.append(unit)
    tail = [u for u in current if u[0] >= new_from]
    if groups and tail[-1][1] - new_from < MIN_TAIL_CHARS and tail[-1][1] - groups[-1][0][0] <= size + MIN_TAIL_CHARS:
        # The page's last sentence didn't fit the previous chunk; rather than
        # leave it as a tiny chunk of its own, let that chunk run slightly long.
        groups[-1].extend(tail)
    else:
        groups.append(current)
    return [(g[0][0], g[-1][1]) for g in groups]


def _follows(number: Tuple[str, int], previous: Optional[Tuple[str, int]]) -> bool:
    """True if section `number` can come next after `previous`.

    Headings appear in order, so this rejects the odd line that merely looks like
    one (Think Stats p.216 has "0.7 hazard" inside a table in chapter 13). A gap
    of one is allowed in case a heading's line didn't come out on its own.
    """
    if previous is None:
        return True
    chapter, section = number
    if chapter == previous[0]:
        return previous[1] < section <= previous[1] + 2
    return section == 1


def _sections(pages: List[Dict]) -> List[Dict]:
    """Split one book's pages (in order) into sections at its chapter and section
    headings. Each section is {"header", "text", "line_starts", "line_pages"}:
    the text joins the section's lines across page breaks, and line_starts /
    line_pages record where each line begins and which page it came from.
    Text before the first heading (e.g. the preface) gets an empty header.
    """
    sections: List[Dict] = []
    current: Dict = {"header": "", "lines": []}
    chapter, previous = "", None
    for page in pages:
        lines = page["text"].split("\n")
        for i, line in enumerate(lines):
            stripped, header = line.strip(), None
            if _CHAPTER_HEADING.match(stripped) and i + 1 < len(lines):
                title = lines[i + 1].strip()
                # A long title wraps: "Variables, expressions and" / "statements".
                if i + 2 < len(lines) and lines[i + 2][:1].islower():
                    title += " " + lines[i + 2].strip()
                chapter = header = f"{stripped}: {title}"
            else:
                match = _SECTION_HEADING.match(stripped)
                if match and not stripped.endswith("."):
                    number = (match.group(1), int(match.group(2)))
                    if _follows(number, previous):
                        previous = number
                        header = f"{chapter}{_HEADER_SEP}{stripped}" if chapter else stripped
            if header is not None and current["lines"]:
                sections.append(current)
            if header is not None:
                current = {"header": header, "lines": []}
            current["lines"].append((page["page"], line))
    sections.append(current)

    result = []
    for section in sections:
        line_starts, offset = [], 0
        for _, line in section["lines"]:
            line_starts.append(offset)
            offset += len(line) + 1  # +1 for the "\n" that joins the lines
        result.append({
            "header": section["header"],
            "text": "\n".join(line for _, line in section["lines"]),
            "line_starts": line_starts,
            "line_pages": [page_no for page_no, _ in section["lines"]],
        })
    return result


def _chunk_sections(pages: List[Dict]) -> List[Dict]:
    """The "structural" strategy: sentence-pack each section of each book.

    A chunk's page is the page its first character is on, so a chunk that runs
    over a page break is cited by the page it starts on.
    """
    chunks: List[Dict] = []
    for source, book_pages in groupby(pages, key=lambda p: p["source"]):
        for section in _sections(list(book_pages)):
            text = section["text"]
            for start, end in _pack_sentence_spans(text, config.CHUNK_SIZE, config.CHUNK_OVERLAP):
                piece = text[start:end]
                if not piece.strip():
                    continue
                start += len(piece) - len(piece.lstrip())  # first non-space character
                line = bisect_right(section["line_starts"], start) - 1
                chunks.append({
                    "text": piece.strip(),
                    "source": source,
                    "page": section["line_pages"][line],
                    "section": section["header"],
                })
    return chunks


def embedding_text(chunk: Dict) -> str:
    """The text whose embedding represents a chunk: its section header, if it has
    one, on the first line, then the chunk itself.

    Only the vector sees the header. The stored text (shown as a source, given
    to the LLM, checked by the evaluator) stays exactly the book's own words.
    """
    section = chunk.get("section")
    return f"{section}\n{chunk['text']}" if section else chunk["text"]


def chunk_pages(pages: List[Dict]) -> List[Dict]:
    """Split pages into chunks, carrying source/page metadata so every retrieved
    chunk can still be cited. With "sentence" or "fixed", chunks stay within one
    page, so a chunk's page number is always exact. With "structural" they stay
    within one section and carry its title as "section".
    """
    if config.CHUNK_STRATEGY not in CHUNK_STRATEGIES:
        raise ValueError(f"CHUNK_STRATEGY must be one of {CHUNK_STRATEGIES}, got {config.CHUNK_STRATEGY!r}")
    if config.CHUNK_STRATEGY == "structural":
        return _chunk_sections(pages)
    split = _pack_sentences if config.CHUNK_STRATEGY == "sentence" else _window_split
    chunks: List[Dict] = []
    for page in pages:
        for text in split(page["text"], config.CHUNK_SIZE, config.CHUNK_OVERLAP):
            chunks.append({"text": text, "source": page["source"], "page": page["page"]})
    return chunks

# Evaluation Log

A running record of how the RAG pipeline scores over time. Each entry gives a
snapshot of the configuration, the `python main.py evaluate` output, and answers
to a fixed set of **reference questions**. After any change, re-run the same
commands and add a new entry at the top so the scores can be compared directly.

## How to add an entry

```bash
python main.py evaluate
python main.py ask "What is a tuple in Python?"      # reference Q1: retrieval hit
python main.py ask "What is recursion?"              # reference Q2: retrieval miss
python main.py ask "How do I build a web application with Django?"   # reference Q3 (from Entry 9): not in the books
```

1. Copy the **Entry template** at the bottom and fill it in.
2. Update the **Config snapshot**. Anything that changed since the last entry is
   the likely cause of a score change.
3. Answers from the local model vary between runs. If generation accuracy moves
   by only one question, re-run before drawing conclusions.
4. Changing chunking, the embedding model or the distance metric needs
   `python main.py index` before evaluating.
5. From Entry 11 on, `ask`, `chat` and `evaluate` take `--retrieval {dense,hybrid}`
   (default `dense`), and from Entry 12 on `--rerank {none,minilm,bge}` (default
   `none`). Note both in the entry; neither needs a re-index.
6. From Entry 16 on, `index` takes `--chunking {sentence,structural,fixed}` (default
   `sentence`). This one does need a re-index, and `evaluate` prints which
   strategy the current index was built with. Note it in the entry.

## Scoreboard

| # | Date | Commit | Change | Page HR | Page MRR | Content HR | Content MRR | Answer acc. |
|---|---|---|---|---|---|---|---|---|
| 16 | 2026-12-27 | `865bb38` + uncommitted | **Structural chunking** (`index --chunking structural`: per section, title embedded). Experiment; default stays `sentence` | **92.31%** | **0.792** | 80.77% | 0.676 | 82.76% |
| 15 | 2026-12-26 | `865bb38` + uncommitted | **Hybrid → MiniLM** (`--retrieval hybrid --rerank minilm`). Experiment; defaults stay off | 80.77% | 0.683 | 73.08% | 0.596 | 72.41% |
| 14 | 2026-12-26 | `865bb38` + uncommitted | **Hybrid → BGE** (`--retrieval hybrid --rerank bge`). Experiment; defaults stay off | 84.62% | 0.718 | 80.77% | 0.654 | 79.31% |
| 13 | 2026-12-26 | `865bb38` + uncommitted | **Reranking: dense top 20 → MiniLM** (`--rerank minilm`). Experiment; default stays off | 80.77% | 0.679 | 73.08% | 0.593 | 79.31% |
| 12 | 2026-12-26 | `865bb38` + uncommitted | **Reranking: dense top 20 → BGE** (`--rerank bge`). Experiment; default stays off | 88.46% | 0.737 | 80.77% | 0.651 | 82.76% |
| 11 | 2026-12-25 | `865bb38` + uncommitted | **Hybrid retrieval** (`--retrieval hybrid`: dense + BM25, RRF, weight 0.3). Experiment; default stays dense | 88.46% | 0.712 | 88.46% | 0.692 | 86.21% |
| 10 | 2026-12-24 | `865bb38` + uncommitted | Chunk size 800/150 → **600/120** | 88.46% | 0.731 | **88.46%** | **0.712** | **89.66%** |
| 9 | 2026-12-24 | `865bb38` + uncommitted | **29-question golden set** ⚠️ new baseline; overlap fix; `HNSW_SEARCH_EF=100` | 84.62% | 0.689 | 80.77% | 0.699 | 86.21% |
| 8 | 2026-11-27 | `865bb38` + uncommitted | Sentence chunking (800/150) | 88.89% | 0.639 | 88.89% | 0.694 | 88.89% |
| 7 | 2026-11-27 | `865bb38` + uncommitted | Page cleanup at ingestion (TOC/index/front matter/running headers) | 88.89% | 0.759 | 88.89% | 0.759 | 100.00% |
| 6 | 2026-11-26 | `865bb38` + uncommitted | Prompt: numbered excerpts, citations, book wording | 88.89% | 0.833 | 88.89% | 0.833 | **100.00%** (citations in 1/9) |
| 5 | 2026-11-26 | `865bb38` + uncommitted | Golden set fixes + keyword synonym groups ⚠️ new scoring | 88.89% | 0.833 | 88.89% | 0.833 | 88.89% |
| 4 | 2026-11-26 | `865bb38` + uncommitted | PDF extraction pypdf → `pypdfium2` | **88.89%** | **0.778** | **88.89%** | **0.833** | 55.56% (deterministic) |
| 3 | 2026-11-25 | `865bb38` + uncommitted | Ollama `temperature=0`, `seed=42` | 77.78% | 0.648 | 44.44% | 0.389 | **66.67% (deterministic)** |
| 2 | 2026-11-25 | `865bb38` + uncommitted | Embeddings → `bge-small-en-v1.5` | **77.78%** | **0.648** | 44.44% | **0.389** | 55.56% / 66.67% (2 runs) |
| 1 | 2026-11-25 | `865bb38` | Baseline | 55.56% | 0.472 | 44.44% | 0.306 | 77.78% (1 run) |

HR = Hit Rate@4. Answer acc. = share of answers containing every expected keyword.
From Entry 3 on, answer accuracy is deterministic (temperature 0 + fixed seed).
Entries 1–2 were sampled randomly and could vary by 1–2 questions between runs.
Retrieval is deterministic from **Entry 9** on. Before that, Chroma's approximate
search (`ef_search=10`) missed some true nearest neighbours, differently each
time the index loaded, so Entries 1–8 could shift by a rank or a hit between runs.

⚠️ **Entry 5 changed the golden set and the scoring rules.** Entries 5–8 compare
with each other; Entries 1–4 used the old golden set.

⚠️ **Entry 9 replaced the golden set (9 → 29 questions, 3 books).** Compare
Entry 9 onward with each other only.

Page hit rate can rise while content hit rate falls: in Entry 16 a chunk that
starts on the expected page counts as a page hit without containing the
definition. Compare setups by **content** hit rate.

---

## Entry 16: Structural chunking, `index --chunking structural` (2026-12-27)

### What changed

New chunking strategy, selected with `python main.py index --chunking structural`
(or `CHUNK_STRATEGY=structural`). The default stays `sentence`, so Entry 10
remains the baseline. Retrieval, reranking, prompt and golden set are unchanged.

- **Chunks follow the book's sections, not its pages.** Sections are found from
  the books' own headings: "Chapter N" plus the title on the next line, and
  numbered headings like "12.1 Tuples are immutable" (494 found across the three
  books). A heading is only accepted if it comes in order after the previous one,
  which rejected one table row that looked like a heading (Think Stats p.216 "0.7
  hazard").
- **Same sentence packing (600/120) inside each section.** A chunk never mixes two
  sections, and a section that runs over a page break is packed as one text: 541
  of the 2,359 chunks (23%) continue onto the next page. A chunk cites the page it
  starts on.
- **Each chunk is embedded with its section title in front**, e.g.
  `"Chapter 12: Tuples › 12.1 Tuples are immutable\n<chunk text>"`. Only the
  vector sees the title. The stored text, the sources, the LLM's excerpts and the
  evaluator's phrase check use the book's own words, as before.
- **Sources gain a `section` field** (API and `ask` output), `""` for chunks
  before the first heading. Every chunk also records its chunking strategy, so
  `add` chunks a new book the same way, and `evaluate` prints it.

```bash
python main.py index --chunking structural
python main.py evaluate
```

Before indexing, this was scored in memory with exact search. The prediction
(content 80.77%, MRR 0.676) matched this entry exactly.

### Config snapshot

| Setting | Value |
|---|---|
| PDF extraction | `pypdfium2` + page cleanup |
| **Chunking** | **structural: sentence packing per book section**, `CHUNK_SIZE=600`, `CHUNK_OVERLAP=120`; **section title embedded with each chunk** |
| Chunks indexed | **2,359** (Entry 10: 2,340) |
| Embeddings | `BAAI/bge-small-en-v1.5`, query instruction prefix, normalized |
| Vector store | Chroma, cosine, `HNSW_SEARCH_EF=100`, `TOP_K=4` |
| Retrieval | dense, no reranker |
| Generation | Ollama `qwen2.5:1.5b`, `temperature=0`, `seed=42`, Entry 6 prompt |
| Golden set | 29 questions (26 answerable), same as Entry 9 |

### Results

```
Running evaluation against the golden set (chunking: structural, retrieval: dense, rerank: none)
Retrieval — by page:    Hit Rate: 92.31%   MRR: 0.792
           by content: Hit Rate: 80.77%   MRR: 0.676
  content hits by type: definition 16/19, how-why 5/7
  content hits by book: thinkpython2 14/15, thinkstats2 5/6, thinkbayes 2/5
Generation — Answer accuracy: 82.76%
  passed by type: definition 15/19, how-why 6/7, unanswerable 3/3
  passed by book: thinkpython2 14/15, thinkstats2 5/6, thinkbayes 2/5, none 3/3
```

| | Entry 10 (`sentence`) | Entry 16 (`structural`) |
|---|---|---|
| Content hit rate / MRR | **88.46% / 0.712** | 80.77% / 0.676 |
| Page hit rate / MRR | 88.46% / 0.731 | **92.31% / 0.792**, highest in this log |
| Answer accuracy | **89.66% (26/29)** | 82.76% (24/29) |
| Retrieval: Think Python / Stats / Bayes | **15/15, 6/6**, 2/5 | 14/15, 5/6, 2/5 |
| Answers: Think Python / Stats / Bayes | **15/15**, 5/6, **4/5** | 14/15, 5/6, 2/5 |
| Refusals (unanswerable) | 2/3 | **3/3** |

Only questions whose result changed are listed. "Def. rank" is where the chunk
with the expected phrase ranks among all chunks (exact search).

| Question | Retrieved pages (Entry 16) | Content: 10 → 16 | Def. rank: 10 → 16 | Answer: 10 → 16 |
|---|---|---|---|---|
| for loop | 206, 128, 226, 53 | @2 → @4 | 2 → 4 | PASS → PASS |
| string | 93, 93, 101, 116 | @1 → @2 | 1 → 2 | PASS → PASS |
| tuple | 144, 137, 137, 144 | @1 → @2 | 1 → 2 | PASS → PASS |
| open file for writing | 159, 160, 165, 217 | @2 → **@1** | 2 → 1 | PASS → PASS |
| joint distribution | 118, 122, 118, 122 | @2 → **@1** | 2 → 1 | PASS → **FAIL** |
| list as dict key | 130, 130, 130, 129 | @2 → @2 | 2 → 2 | PASS → **FAIL** |
| characters in a string (`len`) | 94, 101, 95, 97 | @3 → **MISS** | 3 → 8 | PASS → PASS |
| interquartile range | bayes:137, 161, 76, bayes:117 | @3 → **MISS** (page miss too) | 3 → 12 | PASS → PASS |
| Bayes's theorem | 19, 22, 21, 19 | MISS → MISS (page MISS → **@2**) | 12 → 8 | PASS → **FAIL** |
| log transform | 131, 132, 130, 134 | MISS → MISS (page MISS → **@3**) | 13 → 5 | PASS → PASS |
| prior distribution | 149, 122, 148, 149 | MISS → MISS | 11 → **315** | FAIL → FAIL |
| capital of Australia (not in books) | — | — | — | FAIL → **PASS** |

All other questions are unchanged from Entry 10, including CDF, which still
fails with its definition at rank 1.

### Is it better than Entry 10?

**No. Content retrieval and answers are both worse; only the page score rose.**

**Why page hit rate went up while content hit rate went down.** A section chunk
that starts on the expected page counts as a page hit even if it doesn't contain
the defining sentence. Bayes's theorem (p.22 @2) and log transform (p.130 @3)
became page hits this way, with the definition still outside the top 4. This is
the gap between the two metrics that content matching was added to catch: 92.31%
by page overstates what was actually retrieved.

**What section boundaries cost.**
- **`len`:** the "8.2 len" section is now two chunks. The one with the
  definition ranks 8th (Entry 10: 3rd); the rank-1 chunk is the section's second
  half (counting from zero, `fruit[length-1]`), which doesn't contain it. The
  answer still passes, since "len" is in both.
- **Interquartile range:** the definition now sits at the end of a chunk that is
  mostly about the median, and that chunk starts on p.71, not p.72. It drops from
  3 to 12 and is a page miss as well.
- **Prior distribution:** from rank 11 to 315. Its sentence is now in a chunk
  under "2.2 The cookie problem", a title that says nothing about priors.

**What the section title helped.** Bayes's theorem rose from 12 to 8 and log
transform from 13 to 5. In the in-memory checks, the title took Bayes's theorem
to rank 1 when added to `sentence` chunks, so the title itself is useful; the
section boundaries are what hurt.

**Title-only chunks took a slot, as expected.** 15 chapters (14 of them in Think
Bayes) go straight from the title to section N.1, so "Chapter N" plus its title
became a chunk of its own. For Bayes's theorem that 25-character chunk,
`"Chapter 1\nBayes's Theorem"`, ranks **first at 83.8%**, because its embedded
title nearly equals the question. With no formula in the excerpts, the model
wrote a generic `p(H|E)` version, and the answer fails (see Extra below). A fix
that merges these chunks into the following section is drafted but not applied.
In memory it doesn't change content hit rate (still 80.77%), so it would not
change the verdict.

**Answer changes.**
- **joint distribution:** retrieval improved (@2 → @1), but the answer lost
  "together/jointly", the 1.5B model's wording changing with its excerpts.
- **list as dict key:** nearly the same pages as Entry 10 (p.126 → p.129 at rank
  4), with different chunk boundaries. The answer says lists are unhashable "due to their inherent immutability", which is
  wrong, and has no "mutable".
- **capital of Australia:** now refused. The best match is 53.5%, Map/filter
  the top chunk is the `capitalize_all` example from "10.7 Map, filter and
  reduce". As in Entries 13 and 15, the small model's
  refusal depends on its excerpts, so this doesn't show the setup refuses better.

**Verdict:** keep `sentence` as the default and `structural` as an option. The
`section` label is still useful to the app; adding it to `sentence` chunks as a
label only (not embedded) would keep Entry 10's retrieval. Embedding the section
title on `sentence` chunks scored 84.62% in memory: better for Think Bayes, worse
overall, so it needs more questions before it can be judged.

### Reference questions

Captured with `ask()` right after the evaluation (same index, dense, no reranker).

#### Q1. "What is a tuple in Python?"

**Answer**

> A tuple in Python is an immutable sequence of elements. It is a collection of values that can be of any type, indexed by integers, and is different from a list because tuples are immutable. Tuples are created using parentheses, and a single element is created by including a final comma. For example, `t = 'a', 'b', 'c', 'd', 'e'` creates a tuple with six elements.

| Rank | Source | Page | Section | Similarity | Distance | Chunk length |
|---|---|---|---|---|---|---|
| 1 | thinkpython2.pdf | 144 | Chapter 12: Tuples › 12.9 Glossary | 83.9% | 0.161 | 159 chars |
| 2 | thinkpython2.pdf | 137 | Chapter 12: Tuples › 12.1 Tuples are immutable | 83.1% | 0.169 | 223 chars |
| 3 | thinkpython2.pdf | 137 | Chapter 12: Tuples › 12.1 Tuples are immutable | 80.2% | 0.198 | 519 chars |
| 4 | thinkpython2.pdf | 144 | Chapter 12: Tuples › 12.9 Glossary | 80.2% | 0.198 | 661 chars |

**vs Entry 10:** ✅ still PASS. The rank-1 chunk is now the 159-character start of
the "12.9 Glossary" section ("tuple: An immutable sequence of elements"), and
the full definition is a separate 223-character chunk at rank 2. In Entry 10
the definition ranked first and the glossary fourth. Three of the four slots still go to two
sections of one chapter (p.137 twice, p.144 twice). The answer is correct but
says `t = 'a', 'b', 'c', 'd', 'e'` has six elements; it has five.

**Chunk 1: thinkpython2.pdf p.144 (83.9%)** (Chapter 12: Tuples › 12.9 Glossary)

```text
12.9 Glossary
tuple: An immutable sequence of elements.
tuple assignment: An assignment with a sequence on the right side and a tuple of variables on the left.
```

**Chunk 2: thinkpython2.pdf p.137 (83.1%)** (Chapter 12: Tuples › 12.1 Tuples are immutable)

```text
12.1 Tuples are immutable
A tuple is a sequence of values. The values can be any type, and they are indexed by
integers, so in that respect tuples are a lot like lists. The important difference is that tuples
are immutable.
```

**Chunk 3: thinkpython2.pdf p.137 (80.2%)** (Chapter 12: Tuples › 12.1 Tuples are immutable)

```text
The important difference is that tuples
are immutable.
Syntactically, a tuple is a comma-separated list of values:
>>> t = 'a', 'b', 'c', 'd', 'e'
Although it is not necessary, it is common to enclose tuples in parentheses:
>>> t = ('a', 'b', 'c', 'd', 'e')
To create a tuple with a single element, you have to include a final comma:
>>> t1 = 'a',
>>> type(t1)
<class 'tuple'>
A value in parentheses is not a tuple:
>>> t2 = ('a')
>>> type(t2)
<class 'str'>
Another way to create a tuple is the built-in function tuple.
```

**Chunk 4: thinkpython2.pdf p.144 (80.2%)** (Chapter 12: Tuples › 12.9 Glossary)

```text
The right side is evaluated and then its elements are assigned to the
variables on the left.
gather: An operation that collects multiple arguments into a tuple.
scatter: An operation that makes a sequence behave like multiple arguments.
zip object: The result of calling a built-in function zip; an object that iterates through a
sequence of tuples.
iterator: An object that can iterate through a sequence, but which does not provide list
operators and methods.
data structure: A collection of related values, often organized in lists, dictionaries, tuples,
etc.
shape error: An error caused because a value has the wrong shape; that is, the wrong type
or size.
```

#### Q2. "What is recursion?"

**Answer**

> Recursion is a process where a function calls itself repeatedly until a base case is reached. The process of executing a recursive function is called recursion. [1]

| Rank | Source | Page | Section | Similarity | Distance | Chunk length |
|---|---|---|---|---|---|---|
| 1 | thinkpython2.pdf | 65 | Chapter 5: Conditionals and recursion › 5.8 Recursion | 79.9% | 0.201 | 478 chars |
| 2 | thinkpython2.pdf | 77 | Chapter 6: Fruitful functions › 6.5 More recursion | 79.4% | 0.206 | 443 chars |
| 3 | thinkpython2.pdf | 77 | Chapter 6: Fruitful functions › 6.5 More recursion | 78.6% | 0.214 | 589 chars |
| 4 | thinkpython2.pdf | 66 | Chapter 5: Conditionals and recursion › 5.10 Infinite recursion | 77.5% | 0.225 | 580 chars |

**vs Entry 10:** ✅ still PASS, with the definition at rank 1 and a higher
similarity (77.1% → 79.9%). The chunk now starts at the definition sentence
(Entry 10's began with the end of the countdown walkthrough). Ranks 2–4 are
p.77, p.77, p.66: a second "6.5 More recursion" chunk took the slot of p.79
(leap of faith).

**Chunk 1: thinkpython2.pdf p.65 (79.9%)** (Chapter 5: Conditionals and recursion › 5.8 Recursion)

```text
A function that calls itself is recursive; the process of executing it is called recursion.
As another example, we can write a function that prints a string n times.
def print_n(s, n):
if n <= 0:
return
print(s)
print_n(s, n-1)
__main__
countdown
countdown
countdown
countdown
n 3
n 2
n 1
n 0
Figure 5.1: Stack diagram.
If n <= 0 the return statement exits the function. The flow of execution immediately returns to the caller, and the remaining lines of the function don’t run.
```

**Chunk 2: thinkpython2.pdf p.77 (79.4%)** (Chapter 6: Fruitful functions › 6.5 More recursion)

```text
6.5 More recursion
We have only covered a small subset of Python, but you might be interested to know that
this subset is a complete programming language, which means that anything that can be
computed can be expressed in this language. Any program ever written could be rewritten
using only the language features you have learned so far (actually, you would need a few
commands to control devices like the mouse, disks, etc., but that’s all).
```

**Chunk 3: thinkpython2.pdf p.77 (78.6%)** (Chapter 6: Fruitful functions › 6.5 More recursion)

```text
Accordingly, it is known as the Turing
Thesis. For a more complete (and accurate) discussion of the Turing Thesis, I recommend
Michael Sipser’s book Introduction to the Theory of Computation.
To give you an idea of what you can do with the tools you have learned so far, we’ll evaluate a few recursively defined mathematical functions. A recursive definition is similar to
a circular definition, in the sense that the definition contains a reference to the thing being
defined. A truly circular definition is not very useful:
vorpal: An adjective used to describe something that is vorpal.
```

**Chunk 4: thinkpython2.pdf p.66 (77.5%)** (Chapter 5: Conditionals and recursion › 5.10 Infinite recursion)

```text
5.10 Infinite recursion
If a recursion never reaches a base case, it goes on making recursive calls forever, and the
program never terminates. This is known as infinite recursion, and it is generally not a
good idea. Here is a minimal program with an infinite recursion:
def recurse():
recurse()
In most programming environments, a program with infinite recursion does not really run
forever. Python reports an error message when the maximum recursion depth is reached:
File "<stdin>", line 2, in recurse
File "<stdin>", line 2, in recurse
File "<stdin>", line 2, in recurse
.
.
.
```

#### Q3. "How do I build a web application with Django?" (not in the books)

**Answer**

> I couldn't find this in the books.

| Rank | Source | Page | Section | Similarity | Distance | Chunk length |
|---|---|---|---|---|---|---|
| 1 | thinkpython2.pdf | 6 | (none, preface) | 62.8% | 0.372 | 499 chars |
| 2 | thinkbayes.pdf | 7 | 0.3 Working with the code | 62.8% | 0.372 | 501 chars |
| 3 | thinkpython2.pdf | 51 | Chapter 4: Case study: interface design | 61.3% | 0.387 | 494 chars |
| 4 | thinkbayes.pdf | 8 | 0.3 Working with the code | 60.9% | 0.391 | 345 chars |

**vs Entry 10:** ✅ still refuses. The chunks are preface and installation text,
now from Think Python and Think Bayes only, with slightly lower similarity (63.4% →
62.8% at rank 1).

**Chunk 1: thinkpython2.pdf p.6 (62.8%)** (no section: preface)

```text
• I added a few sections, and more details on the web, to help beginners get started
running Python in a browser, so you don’t have to deal with installing Python until
you want to.
• For Chapter 4.1 I switched from my own turtle graphics package, called Swampy, to a
more standard Python module, turtle, which is easier to install and more powerful.
• I added a new chapter called “The Goodies”, which introduces some additional
Python features that are not strictly necessary, but sometimes handy.
```

**Chunk 2: thinkbayes.pdf p.7 (62.8%)** (0.3 Working with the code)

```text
If you are
using Python 3, you might want to use the updated code in https://github.
com/AllenDowney/ThinkBayes2 instead.
I developed this book using Anaconda from Continuum Analytics, which is a
free Python distribution that includes all the packages you'll need to run the
code (and lots more). I found Anaconda easy to install. By default it does a
user-level installation, not system-level, so you don't need administrative privileges. You can download Anaconda from http://continuum.io/downloads.
```

**Chunk 3: thinkpython2.pdf p.51 (61.3%)** (Chapter 4: Case study: interface design)

```text
The turtle module is included in most Python installations, but if you are running Python
using PythonAnywhere, you won’t be able to run the turtle examples (at least you couldn’t
when I wrote this).
If you have already installed Python on your computer, you should be able to run the
examples. Otherwise, now is a good time to install. I have posted instructions at http:
//tinyurl.com/thinkpython2e.
Code examples from this chapter are available from https://thinkpython.com/code/
polygon.py.
```

**Chunk 4: thinkbayes.pdf p.8 (60.9%)** (0.3 Working with the code)

```text
If
you have trouble installing them, I recommend using Anaconda or one of the
other Python distributions that include these packages.
Many of the examples in this book use classes and functions defined in
thinkbayes.py. Some of them also use thinkplot.py, which provides wrappers for some of the functions in pyplot, which is part of matplotlib.
```

#### Extra: "What is Bayes's theorem?" (new failure, title-only chunk at rank 1)

**Answer**

> Bayes's theorem is a mathematical formula that describes the probability of an event based on prior knowledge of conditions that might be related to the event. It is expressed as:
>
> \[ p(H|E) = \frac{p(E|H) \cdot p(H)}{p(E)} \]
>
> Where:
> - \( p(H|E) \) is the posterior probability of hypothesis \( H \) given evidence \( E \).
> - \( p(E|H) \) is the probability of observing evidence \( E \) given that hypothesis \( H \) is true.
> - \( p(H) \) is the prior probability of hypothesis \( H \).
> - \( p(E) \) is the probability of observing evidence \( E \) without any prior knowledge.
>
> This theorem is derived from the concept of conditional probability and is widely used in statistics and machine learning for updating beliefs based on new evidence.

| Rank | Source | Page | Section | Similarity | Distance | Chunk length |
|---|---|---|---|---|---|---|
| 1 | thinkbayes.pdf | 19 | Chapter 1: Bayes's Theorem | 83.8% | 0.162 | 25 chars |
| 2 | thinkbayes.pdf | 22 | Chapter 1: Bayes's Theorem › 1.4 Bayes's theorem | 79.2% | 0.208 | 524 chars |
| 3 | thinkbayes.pdf | 21 | Chapter 1: Bayes's Theorem › 1.4 Bayes's theorem | 78.9% | 0.211 | 596 chars |
| 4 | thinkbayes.pdf | 19 | Chapter 1: Bayes's Theorem › 1.1 Conditional probability | 78.6% | 0.214 | 517 chars |

Chunk 1 is the chapter title alone. None of the four chunks has the theorem
itself: chunk 3 ends on `p(B) p(A|B) = p(A) p(B|A)` (plus the page's footnote,
which is now part of the section text), and the chunk with the book's line "And
that's Bayes's theorem" (after dividing through by `p(B)`) is at rank 8. In Entry 10 the answer passed because the
p.23 chunk with `p(H|D) = …` was at rank 3. Here the model wrote a generic
`p(H|E)` formula instead, so the `p(h|d)` / `p(a|b)` keyword check fails.

**Chunk 1: thinkbayes.pdf p.19 (83.8%)** (Chapter 1: Bayes's Theorem)

```text
Chapter 1
Bayes's Theorem
```

**Chunk 2: thinkbayes.pdf p.22 (79.2%)** (Chapter 1: Bayes's Theorem › 1.4 Bayes's theorem)

```text
It might not look like much, but it turns out to
be surprisingly powerful.
For example, we can use it to solve the cookie problem. I'll write B1 for the
hypothesis that the cookie came from Bowl 1 and V for the vanilla cookie.
Plugging in Bayes's theorem we get
p(B1|V ) = p(B1) p(V |B1)
p(V )
The term on the left is what we want: the probability of Bowl 1, given that
we chose a vanilla cookie. The terms on the right are:
• p(B1): This is the probability that we chose Bowl 1, unconditioned by
what kind of cookie we got.
```

**Chunk 3: thinkbayes.pdf p.21 (78.9%)** (Chapter 1: Bayes's Theorem › 1.4 Bayes's theorem)

```text
1.4 Bayes's theorem
At this point we have everything we need to derive Bayes's theorem. We'll
start with the observation that conjunction is commutative; that is
p(A and B) = p(B and A)
for any events A and B.
Next, we write the probability of a conjunction:
p(A and B) = p(A) p(B|A)
Since we have not said anything about what A and B mean, they are interchangeable. Interchanging them yields
p(B and A) = p(B) p(A|B)
That's all we need. Pulling those pieces together, we get
p(B) p(A|B) = p(A) p(B|A)
1Based on an example from http://en.wikipedia.org/wiki/Bayes'_theorem that is
no longer there.
```

**Chunk 4: thinkbayes.pdf p.19 (78.6%)** (Chapter 1: Bayes's Theorem › 1.1 Conditional probability)

```text
1.1 Conditional probability
The fundamental idea behind all Bayesian statistics is Bayes's theorem, which
is surprisingly easy to derive, provided that you understand conditional probability. So we'll start with probability, then conditional probability, then Bayes's
theorem, and on to Bayesian statistics.
A probability is a number between 0 and 1 (including both) that represents a
degree of belief in a fact or prediction. The value 1 represents certainty that
a fact is true, or that a prediction will come true.
```

---

## Entry 15: Hybrid + MiniLM reranking, `--retrieval hybrid --rerank minilm` (2026-12-26)

### What changed

Same code, index, golden set and prompt as Entries 11–14. This entry combines
both optional stages: the hybrid first stage (Entry 11: dense + BM25, merged by
RRF), then the `minilm` cross-encoder (Entry 13) rescores the **fused top 20** and
keeps 4. Both stages are still **off by default**, so Entry 10 remains the
baseline.

```bash
python main.py evaluate --retrieval hybrid --rerank minilm
```

### Config snapshot

| Setting | Value |
|---|---|
| PDF extraction | `pypdfium2` + page cleanup |
| Chunking | sentence packing, `CHUNK_SIZE=600`, `CHUNK_OVERLAP=120`, per page |
| Chunks indexed | 2,340 (same index as Entries 10–14) |
| Embeddings | `BAAI/bge-small-en-v1.5`, query instruction prefix, normalized |
| Vector store | Chroma, cosine, `HNSW_SEARCH_EF=100`, `TOP_K=4` |
| **Retrieval** | **hybrid** (dense 50 + BM25 50 → RRF, BM25 weight 0.3) **→ top 20 → `cross-encoder/ms-marco-MiniLM-L-6-v2` → top 4** |
| Generation | Ollama `qwen2.5:1.5b`, `temperature=0`, `seed=42`, Entry 6 prompt |
| Golden set | 29 questions (26 answerable), same as Entry 9 |

### Results

```
Retrieval — by page:    Hit Rate: 80.77%   MRR: 0.683
           by content: Hit Rate: 73.08%   MRR: 0.596
  content hits by type: definition 13/19, how-why 6/7
  content hits by book: thinkpython2 10/15, thinkstats2 6/6, thinkbayes 3/5
Generation — Answer accuracy: 72.41%
  passed by type: definition 13/19, how-why 5/7, unanswerable 3/3
  passed by book: thinkpython2 10/15, thinkstats2 5/6, thinkbayes 3/5, none 3/3
```

| | Entry 10 (dense) | Entry 13 (dense + minilm) | Entry 14 (hybrid + bge) | Entry 15 (hybrid + minilm) |
|---|---|---|---|---|
| Content hit rate / MRR | **88.46% / 0.712** | 73.08% / 0.593 | 80.77% / 0.654 | 73.08% / 0.596 |
| Page hit rate / MRR | **88.46% / 0.731** | 80.77% / 0.679 | 84.62% / 0.718 | 80.77% / 0.683 |
| Answer accuracy | **89.66% (26/29)** | 79.31% (23/29) | 79.31% (23/29) | **72.41% (21/29)**, lowest since Entry 9 |
| Retrieval: Think Python / Stats / Bayes | **15/15**, 6/6, 2/5 | 10/15, 6/6, 3/5 | 11/15, 6/6, **4/5** | 10/15, 6/6, 3/5 |
| Answers: Think Python / Stats / Bayes | **15/15**, 5/6, 4/5 | 12/15, 5/6, 3/5 | 13/15, 5/6, 4/5 | 10/15, 5/6, 3/5 |
| Refusals (unanswerable) | 2/3 | **3/3** | 1/3 | **3/3** |

Compared with Entry 13 (dense + minilm), only these changed:

| Question | Retrieved pages (hybrid + minilm) | Content: Entry 13 → 15 | Answer: Entry 13 → 15 |
|---|---|---|---|
| recursion | 65, 69, 77, 86 | @1 → @1 | PASS → **FAIL** |
| list as dict key | 130, 130, 143, 130 | @2 → @2 | PASS → **FAIL** |
| variable | 99, 86, 31, 170 | @4 → @3 | PASS → PASS |

Lower-ranked pages also changed for while loop (94, 88, 86, 53), string (101,
147, 111, 95), list (111, 114, 125, 152) and dictionary (125, 126, thinkstats2:37,
228), with no change in content rank or answer. Everything else matches
Entry 13: the same five definition losses (function, string, tuple, while loop,
open a file), the same one gain (log transform @1), and prior distribution and
Bayes's theorem still missed.

Compared with Entry 10, answers gain capital of Australia (refused) and lose
function, recursion, for loop, open a file, list as dict key and Bayes's
theorem.

### Is it better than Entry 13?

**No, it's the weakest setup in this log since Entry 9** (21/29 answers).
Retrieval is the same as Entry 13 (73.08%, MRR 0.593 → 0.596), and the hybrid
first stage adds two answer failures.

**Recursion fails for the same reason as in Entry 14.** BM25 pulls the p.69
glossary chunk ("recursion: The process of calling the function that is
currently executing") into the candidates: dense rank 29, BM25 rank 12, fused
rank 19. The reranker puts it at rank 2. The model then defines recursion from
the glossary and even copies its first line ("The body … is indented relative to
the header") as if it were about recursion (Q2). The answer has no "calls
itself", so it fails. That keyword is checked even though the glossary
definition is a correct one from the book (see Entry 14).

**list as dict key:** the fourth chunk changed from p.142 ("It is common to use
tuples as keys in dictionaries (primarily because you can't use lists)") to
another p.130 chunk. The answer kept "hashable" but lost "mutable".

**All three refusals pass, as in Entry 13, and for the same fragile reason.**
Django gets exactly Entry 13's four chunks and the same refusal. Australia's
chunks are unrelated (Brisbane births, "capitalize").

**Verdict:** don't use this combination. MiniLM's definition losses (Entry 13)
and hybrid's glossary pull-in (Entry 14) add up. Of the reranking setups, dense +
`bge` (Entry 12) is the least bad, and dense alone (Entry 10) is still best.

### Reference questions

Captured with `ask()`, `RETRIEVAL_MODE=hybrid`, `RERANKER=minilm`, same index.

#### Q1. "What is a tuple in Python?"

**Answer**

> A tuple in Python is a comma-separated list of values enclosed in parentheses. It is an immutable sequence type that can hold multiple items. Tuples are created using parentheses, and a single element is created by including a final comma. Tuples can be used as keys in dictionaries and are immutable, meaning they cannot be modified after creation.

| Rank | Source | Page | Similarity | Distance | Chunk length |
|---|---|---|---|---|---|
| 1 | thinkpython2.pdf | 139 | 76.0% | 0.240 | 509 chars |
| 2 | thinkpython2.pdf | 138 | 78.3% | 0.217 | 459 chars |
| 3 | thinkpython2.pdf | 143 | 73.9% | 0.261 | 597 chars |
| 4 | thinkpython2.pdf | 137 | 81.1% | 0.189 | 589 chars |

**vs Entry 13:** identical: the same four chunks in the same order and the same
answer. MiniLM drops the definition chunk whether the first stage is dense or
hybrid. The answer passes but is built from syntax, and wrongly says tuples are
"enclosed in parentheses".

**Chunk 1: thinkpython2.pdf p.139 (76.0%)** (section 12.3: tuples as return values)

```text
>>> uname
'monty'
>>> domain
'python.org'
12.3 Tuples as return values
Strictly speaking, a function can only return one value, but if the value is a tuple, the effect
is the same as returning multiple values. For example, if you want to divide two integers
and compute the quotient and remainder, it is inefficient to compute x//y and then x%y. It
is better to compute them both at the same time.
The built-in function divmod takes two arguments and returns a tuple of two values, the
quotient and remainder.
```

**Chunk 2: thinkpython2.pdf p.138 (78.3%)** (replacing and comparing tuples)

```text
But you can replace one
tuple with another:
>>> t = ('A',) + t[1:]
>>> t
('A', 'b', 'c', 'd', 'e')
This statement makes a new tuple and then makes t refer to it.
The relational operators work with tuples and other sequences; Python starts by comparing
the first element from each sequence. If they are equal, it goes on to the next elements, and
so on, until it finds elements that differ. Subsequent elements are not considered (even if
they are really big).
```

**Chunk 3: thinkpython2.pdf p.143 (73.9%)** (lists vs tuples: dictionary keys, sorted)

```text
If you want to use a sequence as a dictionary key, you have to use an immutable type
like a tuple or string.
3. If you are passing a sequence as an argument to a function, using tuples reduces the
potential for unexpected behavior due to aliasing.
Because tuples are immutable, they don’t provide methods like sort and reverse, which
modify existing lists. But Python provides the built-in function sorted, which takes any
sequence and returns a new list with the same elements in sorted order, and reversed,
which takes a sequence and returns an iterator that traverses the list in reverse order.
```

**Chunk 4: thinkpython2.pdf p.137 (81.1%)** (immutability, then how to create tuples)

```text
The important difference is that tuples
are immutable.
Syntactically, a tuple is a comma-separated list of values:
>>> t = 'a', 'b', 'c', 'd', 'e'
Although it is not necessary, it is common to enclose tuples in parentheses:
>>> t = ('a', 'b', 'c', 'd', 'e')
To create a tuple with a single element, you have to include a final comma:
>>> t1 = 'a',
>>> type(t1)
<class 'tuple'>
A value in parentheses is not a tuple:
>>> t2 = ('a')
>>> type(t2)
<class 'str'>
Another way to create a tuple is the built-in function tuple. With no argument, it creates
an empty tuple:
>>> t = tuple()
>>> t
()
```

#### Q2. "What is recursion?"

**Answer**

> Recursion is the process of calling the function that is currently executing. The body of a recursive function is indented relative to the header, and the process of executing it is called recursion.

| Rank | Source | Page | Similarity | Distance | Chunk length |
|---|---|---|---|---|---|
| 1 | thinkpython2.pdf | 65 | 77.1% | 0.229 | 315 chars |
| 2 | thinkpython2.pdf | 69 | 67.0% | 0.330 | 600 chars |
| 3 | thinkpython2.pdf | 77 | 74.5% | 0.255 | 589 chars |
| 4 | thinkpython2.pdf | 86 | 71.7% | 0.283 | 520 chars |

**vs Entry 13:** ❌ now FAIL. Chunk 2 is the p.69 glossary chunk that only the
hybrid first stage finds (dense rank 29). The model's first sentence is the
glossary's "recursion" entry. Its second sentence starts with the chunk's first
line ("The body is indented relative to the header"), which belongs to the
previous glossary entry. It then ends with the real definition from chunk 1 ("the
process of executing it is called recursion"), but without "calls itself", so
the keyword check fails. The p.69 base-case chunk (Entry 13's rank 4) was pushed
out.

**Chunk 1: thinkpython2.pdf p.65 (77.1%)** (end of p.65: the book's definition)

```text
And then you’re back in __main__. So, the total output looks like this:
3
2
1
Blastoff!
A function that calls itself is recursive; the process of executing it is called recursion.
As another example, we can write a function that prints a string n times.
def print_n(s, n):
if n <= 0:
return
print(s)
print_n(s, n-1)
```

**Chunk 2: thinkpython2.pdf p.69 (67.0%)** (Chapter 5 glossary: return statement, recursion, base case)

```text
The body is indented relative to the header.
branch: One of the alternative sequences of statements in a conditional statement.
chained conditional: A conditional statement with a series of alternative branches.
nested conditional: A conditional statement that appears in one of the branches of another
conditional statement.
return statement: A statement that causes a function to end immediately and return to the
caller.
recursion: The process of calling the function that is currently executing.
base case: A conditional branch in a recursive function that does not make a recursive call.
infinit
```

**Chunk 3: thinkpython2.pdf p.77 (74.5%)** (recursive definitions)

```text
Accordingly, it is known as the Turing
Thesis. For a more complete (and accurate) discussion of the Turing Thesis, I recommend
Michael Sipser’s book Introduction to the Theory of Computation.
To give you an idea of what you can do with the tools you have learned so far, we’ll evaluate a few recursively defined mathematical functions. A recursive definition is similar to
a circular definition, in the sense that the definition contains a reference to the thing being
defined. A truly circular definition is not very useful:
vorpal: An adjective used to describe something that is vorpal.
```

**Chunk 4: thinkpython2.pdf p.86 (71.7%)** (iteration, start of the while statement)

```text
Repeating identical or similar tasks
without making errors is something that computers do well and people do poorly. In a
computer program, repetition is also called iteration.
We have already seen two functions, countdown and print_n, that iterate using recursion.
Because iteration is so common, Python provides language features to make it easier. One
is the for statement we saw in Section 4.2. We’ll get back to that later.
Another is the while statement. Here is a version of countdown that uses a while statement:
```

#### Q3. "How do I build a web application with Django?" (not in the books)

**Answer**

> I couldn't find this in the books.

| Rank | Source | Page | Similarity | Distance | Chunk length |
|---|---|---|---|---|---|
| 1 | thinkpython2.pdf | 24 | 59.9% | 0.401 | 564 chars |
| 2 | thinkstats2.pdf | 9 | 59.1% | 0.409 | 533 chars |
| 3 | thinkpython2.pdf | 217 | 58.9% | 0.411 | 492 chars |
| 4 | thinkpython2.pdf | 51 | 60.5% | 0.395 | 559 chars |

**vs Entry 13:** identical: the same four chunks and the same correct refusal.
As noted there, three of these chunks led to an invented tutorial under `bge`,
so the refusal hangs on chunk 4.

**Chunk 1: thinkpython2.pdf p.24 (59.9%)** (web pages for running Python, Python 2 vs 3)

```text
Later,
when you are comfortable with Python, I’ll make suggestions for installing Python on your
computer.
There are a number of web pages you can use to run Python. If you already have a favorite, go ahead and use it. Otherwise I recommend PythonAnywhere. I provide detailed
instructions for getting started at http://tinyurl.com/thinkpython2e.
There are two versions of Python, called Python 2 and Python 3. They are very similar, so
if you learn one, it is easy to switch to the other. In fact, there are only a few differences you
will encounter as a beginner.
```

**Chunk 2: thinkstats2.pdf p.9 (59.1%)** (preface: installing packages, `nsfg.py`)

```text
Although these are commonly used packages, they are not included with all
Python installations, and they can be hard to install in some environments.
If you have trouble installing them, I strongly recommend using Anaconda
or one of the other Python distributions that include these packages.
After you clone the repository or unzip the zip file, you should have a folder
called ThinkStats2/code with a file called nsfg.py. If you run nsfg.py, it
should read a data file, run some tests, and print a message like, “All tests
passed.”
```

**Chunk 3: thinkpython2.pdf p.217 (58.9%)** (Appendix A: debugging)

```text
If you import the module again, it
doesn’t do anything.
If you get stuck and you can’t figure out what is going on, one approach is to start again
with a new program like “Hello, World!”, and make sure you can get a known program to
run. Then gradually add the pieces of the original program to the new one.
A.2 Runtime errors
Once your program is syntactically correct, Python can read it and at least start running it.
What could possibly go wrong?
A.2.1 My program does absolutely nothing.
```

**Chunk 4: thinkpython2.pdf p.51 (60.5%)** (Chapter 4: installing, the turtle module)

```text
If you have already installed Python on your computer, you should be able to run the
examples. Otherwise, now is a good time to install. I have posted instructions at http:
//tinyurl.com/thinkpython2e.
Code examples from this chapter are available from https://thinkpython.com/code/
polygon.py.
4.1 The turtle module
To check whether you have the turtle module, open the Python interpreter and type
>>> import turtle
>>> bob = turtle.Turtle()
When you run this code, it should create a new window with small arrow that represents
the turtle. Close the window.
```

---

## Entry 14: Hybrid + BGE reranking, `--retrieval hybrid --rerank bge` (2026-12-26)

### What changed

Same code, index, golden set and prompt as Entries 11–13. This entry combines
both optional stages: the hybrid first stage (Entry 11: dense + BM25, merged by
RRF), then the `bge` cross-encoder (Entry 12) rescores the **fused top 20** and
keeps 4. Both stages are still **off by default**, so Entry 10 remains the
baseline.

```bash
python main.py evaluate --retrieval hybrid --rerank bge
```

The question this entry answers: does a keyword-aware candidate list help the
reranker? Hybrid's first stage contains chunks that dense search misses
(exact-term matches), so the reranker has a different 20 to choose from.

### Config snapshot

| Setting | Value |
|---|---|
| PDF extraction | `pypdfium2` + page cleanup |
| Chunking | sentence packing, `CHUNK_SIZE=600`, `CHUNK_OVERLAP=120`, per page |
| Chunks indexed | 2,340 (same index as Entries 10–13) |
| Embeddings | `BAAI/bge-small-en-v1.5`, query instruction prefix, normalized |
| Vector store | Chroma, cosine, `HNSW_SEARCH_EF=100`, `TOP_K=4` |
| **Retrieval** | **hybrid** (dense 50 + BM25 50 → RRF, BM25 weight 0.3) **→ top 20 → `BAAI/bge-reranker-base` → top 4** |
| Generation | Ollama `qwen2.5:1.5b`, `temperature=0`, `seed=42`, Entry 6 prompt |
| Golden set | 29 questions (26 answerable), same as Entry 9 |

### Results

```
Retrieval — by page:    Hit Rate: 84.62%   MRR: 0.718
           by content: Hit Rate: 80.77%   MRR: 0.654
  content hits by type: definition 16/19, how-why 5/7
  content hits by book: thinkpython2 11/15, thinkstats2 6/6, thinkbayes 4/5
Generation — Answer accuracy: 79.31%
  passed by type: definition 16/19, how-why 6/7, unanswerable 1/3
  passed by book: thinkpython2 13/15, thinkstats2 5/6, thinkbayes 4/5, none 1/3
```

| | Entry 10 (dense) | Entry 11 (hybrid) | Entry 12 (dense + bge) | Entry 14 (hybrid + bge) |
|---|---|---|---|---|
| Content hit rate / MRR | **88.46% / 0.712** | 88.46% / 0.692 | 80.77% / 0.651 | 80.77% / 0.654 |
| Page hit rate / MRR | 88.46% / 0.731 | 88.46% / 0.712 | 88.46% / **0.737** | 84.62% / 0.718 |
| Answer accuracy | **89.66% (26/29)** | 86.21% (25/29) | 82.76% (24/29) | 79.31% (23/29) |
| Retrieval: Think Python / Stats / Bayes | **15/15**, 6/6, 2/5 | **15/15**, 6/6, 2/5 | 11/15, 6/6, **4/5** | 11/15, 6/6, **4/5** |
| Answers: Think Python / Stats / Bayes | **15/15**, 5/6, 4/5 | 15/15, 5/6, 3/5 | 14/15, 5/6, 4/5 | 13/15, 5/6, 4/5 |
| Refusals (unanswerable) | **2/3** | **2/3** | 1/3 | 1/3 |

Compared with Entry 12 (dense + bge), only these changed:

| Question | Retrieved pages (hybrid + bge) | Content: Entry 12 → 14 | Page: Entry 12 → 14 | Answer: Entry 12 → 14 |
|---|---|---|---|---|
| recursion | 65, 69, 85, 86 | @1 → @1 | @1 → @1 | PASS → **FAIL** |
| list as dict key | 130, 143, 130, 125 | @4 → @3 | @1 → @1 | FAIL → FAIL |
| while loop | 87, 94, 88, 43 | MISS → MISS | @2 → **@1** | PASS → PASS |
| characters in a string | 93, 97, 98, 93 | MISS → MISS | @1 → **MISS** | PASS → PASS |
| open a file for writing | 105, thinkstats2:49, 160, 162 | MISS → MISS | MISS → MISS | PASS → PASS |

Lower-ranked pages also changed for variable, function, for loop, dictionary,
correlation and prior distribution, with no change in content rank or answer. Everything else
matches Entry 12: the Think Bayes gains (prior distribution @1, log transform
@2, joint distribution @1), the four Think Python content losses, and the
Django failure.

Compared with Entry 10, answers gain prior distribution and lose recursion,
list as dict key, joint distribution and Django.

### Is it better than Entry 12?

**No. Retrieval is effectively the same and answers are one worse** (24 → 23).
The hybrid candidates don't change which chunks `bge` prefers: the same
definitions are found (Think Bayes) and lost (Think Python). The content MRR
difference (0.651 → 0.654) is one rank on one question.

**The new failure is recursion, caused by a chunk only hybrid can find.** The
p.69 glossary chunk ("recursion: The process of calling the function that is
currently executing.") is dense rank **29**, so dense + reranker never sees it.
It contains "recursion"/"recursive" several times, so BM25 ranks it 12th, which
lifts it to fused rank 19, inside the 20 candidates. `bge` then moves it to
**rank 2**, because a glossary line of the form "X: definition" is exactly what
it scores highly. The model answered from the glossary: "Recursion is the process
of calling the function that is currently executing" (Q2). That is the book's
own glossary definition, but it doesn't contain "calls itself", so the keyword
check fails. It also pushed out the p.77 "More recursion" chunk.

This failure is partly the metric. Under the "synonyms are fine for keywords"
rule, "calling the function that is currently executing" could be added to the
recursion keyword group. It hasn't been, so scores stay comparable with
earlier entries.

**Page hit rate drops (88.46% → 84.62%).** For "characters in a string", hybrid
fills the top 4 with other string pages (93, 97, 98), and the p.94 `len` page
falls out. The answer still passes (it still says `len`).

**Django fails exactly as in Entry 12.** It gets the same four chunks and the
same invented tutorial. The keyword stage adds nothing for "Django", which no
book contains.

**Verdict:** don't use this combination. Adding the hybrid first stage to `bge`
brings in more glossary-style chunks, which the reranker over-rewards, and no
new hits. If reranking is used, dense + `bge` (Entry 12) is better, and dense
alone (Entry 10) is still best.

### Reference questions

Captured with `ask()`, `RETRIEVAL_MODE=hybrid`, `RERANKER=bge`, same index.

#### Q1. "What is a tuple in Python?"

**Answer**

> A tuple in Python is a sequence of values. The values can be any type, and they are indexed by integers, so in that respect tuples are a lot like lists. The important difference is that tuples are immutable.

| Rank | Source | Page | Similarity | Distance | Chunk length |
|---|---|---|---|---|---|
| 1 | thinkpython2.pdf | 137 | 82.8% | 0.172 | 316 chars |
| 2 | thinkpython2.pdf | 138 | 74.9% | 0.251 | 449 chars |
| 3 | thinkpython2.pdf | 137 | 81.5% | 0.185 | 509 chars |
| 4 | thinkpython2.pdf | 139 | 76.0% | 0.240 | 509 chars |

**vs Entry 12:** identical: the same four chunks in the same order and the same
answer, the book's definition word for word.

**Chunk 1: thinkpython2.pdf p.137 (82.8%)** (section 12.1: the full definition)

```text
But in the context of programming, most people say
“too-ple”, which rhymes with “quadruple”.
12.1 Tuples are immutable
A tuple is a sequence of values. The values can be any type, and they are indexed by
integers, so in that respect tuples are a lot like lists. The important difference is that tuples
are immutable.
```

**Chunk 2: thinkpython2.pdf p.138 (74.9%)** (the `tuple` function, indexing)

```text
If the argument is a sequence (string, list or tuple), the result is a tuple with the elements of
the sequence:
>>> t = tuple('lupins')
>>> t
('l', 'u', 'p', 'i', 'n', 's')
Because tuple is the name of a built-in function, you should avoid using it as a variable
name.
Most list operators also work on tuples. The bracket operator indexes an element:
>>> t = ('a', 'b', 'c', 'd', 'e')
>>> t[0]
'a'
And the slice operator selects a range of elements.
```

**Chunk 3: thinkpython2.pdf p.137 (81.5%)** (Chapter 12 opening, ends on the definition's first sentence)

```text
Chapter 12
Tuples
This chapter presents one more built-in type, the tuple, and then shows how lists, dictionaries, and tuples work together. I also present a useful feature for variable-length argument
lists, the gather and scatter operators.
One note: there is no consensus on how to pronounce “tuple”. Some people say “tuhple”, which rhymes with “supple”. But in the context of programming, most people say
“too-ple”, which rhymes with “quadruple”.
12.1 Tuples are immutable
A tuple is a sequence of values.
```

**Chunk 4: thinkpython2.pdf p.139 (76.0%)** (section 12.3: tuples as return values)

```text
>>> uname
'monty'
>>> domain
'python.org'
12.3 Tuples as return values
Strictly speaking, a function can only return one value, but if the value is a tuple, the effect
is the same as returning multiple values. For example, if you want to divide two integers
and compute the quotient and remainder, it is inefficient to compute x//y and then x%y. It
is better to compute them both at the same time.
The built-in function divmod takes two arguments and returns a tuple of two values, the
quotient and remainder.
```

#### Q2. "What is recursion?"

**Answer**

> Recursion is the process of calling the function that is currently executing. The base case is a conditional branch in a recursive function that does not make a recursive call.

| Rank | Source | Page | Similarity | Distance | Chunk length |
|---|---|---|---|---|---|
| 1 | thinkpython2.pdf | 65 | 77.1% | 0.229 | 315 chars |
| 2 | thinkpython2.pdf | 69 | 67.0% | 0.330 | 600 chars |
| 3 | thinkpython2.pdf | 85 | 73.7% | 0.263 | 580 chars |
| 4 | thinkpython2.pdf | 86 | 71.7% | 0.283 | 520 chars |

**vs Entry 12:** ❌ now FAIL. The definition chunk stays at rank 1, but chunk 2
is the p.69 glossary chunk that only the hybrid first stage finds (dense rank
29, BM25 rank 12, fused rank 19, `bge` rank 2). The answer is both of its
glossary entries, "recursion" and "base case", nearly word for word. It's
accurate, but has no "calls itself". The p.77 "More recursion" chunk from
Entry 12 dropped out.

**Chunk 1: thinkpython2.pdf p.65 (77.1%)** (end of p.65: the book's definition)

```text
And then you’re back in __main__. So, the total output looks like this:
3
2
1
Blastoff!
A function that calls itself is recursive; the process of executing it is called recursion.
As another example, we can write a function that prints a string n times.
def print_n(s, n):
if n <= 0:
return
print(s)
print_n(s, n-1)
```

**Chunk 2: thinkpython2.pdf p.69 (67.0%)** (Chapter 5 glossary: return statement, recursion, base case)

```text
The body is indented relative to the header.
branch: One of the alternative sequences of statements in a conditional statement.
chained conditional: A conditional statement with a series of alternative branches.
nested conditional: A conditional statement that appears in one of the branches of another
conditional statement.
return statement: A statement that causes a function to end immediately and return to the
caller.
recursion: The process of calling the function that is currently executing.
base case: A conditional branch in a recursive function that does not make a recursive call.
infinit
```

**Chunk 3: thinkpython2.pdf p.85 (73.7%)** (Chapter 7 opening: iteration)

```text
Chapter 7
Iteration
This chapter is about iteration, which is the ability to run a block of statements repeatedly.
We saw a kind of iteration, using recursion, in Section 5.8. We saw another kind, using a
for loop, in Section 4.2. In this chapter we’ll see yet another kind, using a while statement.
But first I want to say a little more about variable assignment.
7.1 Reassignment
As you may have discovered, it is legal to make more than one assignment to the same
variable. A new assignment makes an existing variable refer to a new value (and stop
referring to the old value).
```

**Chunk 4: thinkpython2.pdf p.86 (71.7%)** (iteration, start of the while statement)

```text
Repeating identical or similar tasks
without making errors is something that computers do well and people do poorly. In a
computer program, repetition is also called iteration.
We have already seen two functions, countdown and print_n, that iterate using recursion.
Because iteration is so common, Python provides language features to make it easier. One
is the for statement we saw in Section 4.2. We’ll get back to that later.
Another is the while statement. Here is a version of countdown that uses a while statement:
```

#### Q3. "How do I build a web application with Django?" (not in the books)

**Answer**

> To build a web application with Django, you should start by installing Python, as it is the programming language Django is written in. Next, you can use a web framework like Django to create your application. Django provides a set of tools and conventions that help you structure your application, making it easier to manage and maintain. To get started, you can follow the steps outlined in the book, which includes cloning a repository or unzipping a zip file, and running a script like nsfg.py to read a data file and run tests. If you encounter issues, you can try starting a new program like "Hello, World!" to ensure you can run a known program. If you still face problems, you can attempt a mash-up exercise as described in the book, which involves combining text from two or more books to generate random text with interesting blends of vocabulary and phrases.

| Rank | Source | Page | Similarity | Distance | Chunk length |
|---|---|---|---|---|---|
| 1 | thinkstats2.pdf | 9 | 59.1% | 0.409 | 533 chars |
| 2 | thinkpython2.pdf | 217 | 58.9% | 0.411 | 492 chars |
| 3 | thinkpython2.pdf | 154 | 60.3% | 0.397 | 467 chars |
| 4 | thinkpython2.pdf | 24 | 59.8% | 0.402 | 460 chars |

**vs Entry 12:** identical: the same four chunks and the same invented Django
tutorial (❌ should have refused). The similarities (58.9–60.3%) are all low,
which a similarity cutoff would catch.

**Chunk 1: thinkstats2.pdf p.9 (59.1%)** (preface: installing packages, `nsfg.py`)

```text
Although these are commonly used packages, they are not included with all
Python installations, and they can be hard to install in some environments.
If you have trouble installing them, I strongly recommend using Anaconda
or one of the other Python distributions that include these packages.
After you clone the repository or unzip the zip file, you should have a folder
called ThinkStats2/code with a file called nsfg.py. If you run nsfg.py, it
should read a data file, run some tests, and print a message like, “All tests
passed.”
```

**Chunk 2: thinkpython2.pdf p.217 (58.9%)** (Appendix A: debugging)

```text
If you import the module again, it
doesn’t do anything.
If you get stuck and you can’t figure out what is going on, one approach is to start again
with a new program like “Hello, World!”, and make sure you can get a known program to
run. Then gradually add the pieces of the original program to the new one.
A.2 Runtime errors
Once your program is syntactically correct, Python can read it and at least start running it.
What could possibly go wrong?
A.2.1 My program does absolutely nothing.
```

**Chunk 3: thinkpython2.pdf p.154 (60.3%)** (Markov case study: mash-up exercise)

```text
3. Once your program is working, you might want to try a mash-up: if you combine text from
two or more books, the random text you generate will blend the vocabulary and phrases from
the sources in interesting ways.
Credit: This case study is based on an example from Kernighan and Pike, The Practice of Programming, Addison-Wesley, 1999.
You should attempt this exercise before you go on; then you can download my solution from https://thinkpython.com/code/markov.py.
```

**Chunk 4: thinkpython2.pdf p.24 (59.8%)** (running Python in a browser)

```text
If you are familiar with your operating
system, and especially if you are comfortable with the command-line interface, you will
have no trouble installing Python. But for beginners, it can be painful to learn about system administration and programming at the same time.
To avoid that problem, I recommend that you start out running Python in a browser. Later,
when you are comfortable with Python, I’ll make suggestions for installing Python on your
computer.
```

---

## Entry 13: Reranking with MiniLM, dense + `minilm` (2026-12-26)

### What changed

Same code, index, golden set and prompt as Entry 12. Only the reranker differs:
`cross-encoder/ms-marco-MiniLM-L-6-v2` (`minilm`, ~22M params, ~90 MB, ~0.07 s
per question) instead of `bge`. Reranking is still **off by default**, so
Entry 10 remains the baseline. See Entry 12 for how the reranking stage works.

```bash
python main.py evaluate --rerank minilm
```

### Config snapshot

| Setting | Value |
|---|---|
| PDF extraction | `pypdfium2` + page cleanup |
| Chunking | sentence packing, `CHUNK_SIZE=600`, `CHUNK_OVERLAP=120`, per page |
| Chunks indexed | 2,340 (same index as Entries 10–12) |
| Embeddings | `BAAI/bge-small-en-v1.5`, query instruction prefix, normalized |
| Vector store | Chroma, cosine, `HNSW_SEARCH_EF=100`, `TOP_K=4` |
| **Retrieval** | **dense top 20 → `cross-encoder/ms-marco-MiniLM-L-6-v2` → top 4** |
| Generation | Ollama `qwen2.5:1.5b`, `temperature=0`, `seed=42`, Entry 6 prompt |
| Golden set | 29 questions (26 answerable), same as Entry 9 |

### Results

```
Retrieval — by page:    Hit Rate: 80.77%   MRR: 0.679
           by content: Hit Rate: 73.08%   MRR: 0.593
  content hits by type: definition 13/19, how-why 6/7
  content hits by book: thinkpython2 10/15, thinkstats2 6/6, thinkbayes 3/5
Generation — Answer accuracy: 79.31%
  passed by type: definition 14/19, how-why 6/7, unanswerable 3/3
  passed by book: thinkpython2 12/15, thinkstats2 5/6, thinkbayes 3/5, none 3/3
```

| | Entry 10 (dense) | Entry 12 (dense + bge) | Entry 13 (dense + minilm) |
|---|---|---|---|
| Content hit rate / MRR | **88.46% / 0.712** | 80.77% / 0.651 | 73.08% / 0.593 |
| Page hit rate / MRR | 88.46% / 0.731 | 88.46% / **0.737** | 80.77% / 0.679 |
| Answer accuracy | **89.66% (26/29)** | 82.76% (24/29) | 79.31% (23/29) |
| Retrieval: Think Python / Stats / Bayes | **15/15**, 6/6, 2/5 | 11/15, 6/6, **4/5** | 10/15, 6/6, 3/5 |
| Answers: Think Python / Stats / Bayes | **15/15**, 5/6, 4/5 | 14/15, 5/6, 4/5 | 12/15, 5/6, 3/5 |
| Refusals (unanswerable) | 2/3 | 1/3 | **3/3** |
| Reranking time per question | – | ~0.45 s | **~0.07 s** |

Questions whose content rank or answer changed compared with Entry 10. For
misses, the expected chunk's rank among the 20 candidates is in brackets.

| Question | Retrieved pages (minilm) | Content: dense → minilm | Answer: dense → minilm |
|---|---|---|---|
| log transform | 130, 132, 131, 131 | MISS (13) → **@1** | PASS → PASS |
| characters in a string | 94, 94, 127, 93 | @3 → **@2** | PASS → PASS |
| for loop | 207, 66, 53, 141 | @2 → @3 | PASS → **FAIL** |
| variable | 85, 99, 86, 31 | @2 → @4 | PASS → PASS |
| function | 39, 40, 134, 73 | @1 → **MISS** | PASS → **FAIL** |
| string | 101, 147, 111, 67 | @1 → **MISS** | PASS → PASS |
| tuple | 139, 138, 143, 137 | @1 → **MISS** | PASS → PASS |
| while loop | 94, 88, 86, 207 | @3 → **MISS** | PASS → PASS |
| open a file for writing | 160, 217, 160, 161 | @2 → **MISS** | PASS → **FAIL** |
| Bayes's theorem | 19, 28, 63, 23 | MISS → MISS | PASS → **FAIL** |
| capital of Australia (not in books) | — | — | FAIL → **PASS** |

Unchanged from Entry 10: prior distribution (MISS, FAIL), CDF (@1, FAIL), and all
other questions (same content rank, PASS).

### Is it better than Entry 10 or Entry 12?

**No. It's the weakest setup on both retrieval and answers.** It gains one hit
(log transform) and loses five (function, string, tuple, while loop, open a
file): 23 → 19. Answers drop from 26 to 23.

**It drops short definitions that dense ranks first.** Function, string and
tuple were all content rank 1 with dense, and none is in MiniLM's top 4. For
tuple, it prefers "tuples as return values" (p.139), comparing tuples (p.138)
and "tuples as dictionary keys" (p.143) over "A tuple is a sequence of values…
tuples are immutable". This is the same "uses the term" preference as `bge`
(Entry 12), but stronger. Unlike `bge`, it also fails on Think Bayes: prior
distribution stays a miss (`bge` found it at rank 1).

**Its retrieval misses reach the answers.** Four of its seven content misses
end in a failed answer (function, open a file, Bayes's theorem, prior
distribution), plus for loop with the definition at rank 3. `bge`'s five misses
all still produced passing answers. The clearest case is function: with the
definition gone, the model took "implementation: A way of performing a
computation" from the p.134 glossary and answered "A function in Python is a
way of performing a computation" (see Extra below).

**The one gain: log transform at rank 1.** The underflow chunk is also BM25 rank 1
(Entry 11), and MiniLM, trained on web search queries, is good at exact-term
matches like this one.

**All three refusals pass, the first time in this golden set, but by luck.**
For Australia, dense, `bge` and `minilm` all give the model the same unrelated
Brisbane-births chunk (thinkstats2 p.78, 51.1%), and both rerankers also pick a
`capitalize_all` chunk ("capital"). For Django, three of MiniLM's four chunks
(p.24, thinkstats2 p.9, p.217) are the same ones that made the model invent a
tutorial under `bge`. The only difference is the fourth chunk (p.51 turtle
setup instead of the p.154 mash-up exercise), and the model refused. So this
is the 1.5B model's refusal flipping on small excerpt changes, as in Entries
10–12, not something MiniLM does better. A similarity cutoff would make it
reliable: Australia's best chunk is at most 53.3% in every setup.

**It's the fastest reranker** (~0.07 s per question against ~0.45 s for `bge`),
but that doesn't matter at this accuracy.

### Side checks (retrieval only, not run end to end)

Scored in memory or with `evaluate_retrieval`, without generating answers:

| Setup | Content HR / MRR | Page HR / MRR |
|---|---|---|
| hybrid top 20 → minilm (`--retrieval hybrid --rerank minilm`): full run in **Entry 15** | 73.08% / 0.596 | 80.77% / 0.683 |
| dense top 50 → minilm | 73.08% / 0.593 | – |
| whole hybrid pool (~75 chunks) → minilm | 69.23% / 0.583 | – |
| RRF merge: dense 1 + minilm 1 (not implemented) | 84.62% / 0.670 | – |
| RRF merge: dense 1 + minilm 0.5 (not implemented) | 84.62% / 0.676 | – |
| RRF merge: dense 1 + minilm 0.3 (not implemented) | 84.62% / **0.718** | – |

Merging MiniLM's ranking with the dense ranking gets close to dense. At weight
0.3 it has the best MRR in this log (0.718 against 0.712), but one fewer hit
(while loop drops to rank 5). Think Bayes is back to dense's misses (Bayes's
theorem rank 12, prior distribution 9, log transform 10). It's not a clear
improvement, so it isn't implemented.

**Verdict:** don't use `minilm`. If reranking is used at all, `bge` (Entry 12)
is better on every measure except speed and the refusal flip.

### Reference questions

Captured with `ask()` and `RERANKER=minilm` (dense first stage), same index.

#### Q1. "What is a tuple in Python?"

**Answer**

> A tuple in Python is a comma-separated list of values enclosed in parentheses.
> It is an immutable sequence type that can hold multiple items. Tuples are
> created using parentheses, and a single element is created by including a
> final comma. Tuples can be used as keys in dictionaries and are immutable,
> meaning they cannot be modified after creation.

| Rank | Source | Page | Similarity | Distance | Chunk length |
|---|---|---|---|---|---|
| 1 | thinkpython2.pdf | 139 | 76.0% | 0.240 | 509 chars |
| 2 | thinkpython2.pdf | 138 | 78.3% | 0.217 | 459 chars |
| 3 | thinkpython2.pdf | 143 | 73.9% | 0.261 | 597 chars |
| 4 | thinkpython2.pdf | 137 | 81.1% | 0.189 | 589 chars |

**vs Entry 10:** the definition chunk (82.8%, dense rank 1) is gone, and the
lowest-similarity chunk is at rank 1. The answer still passes ("sequence",
"immutable" from chunks 3–4), but it is built from syntax rather than the
definition. It says tuples are "enclosed in parentheses", although chunk 4 says
parentheses are not necessary, and it repeats "immutable".

**Chunk 1: thinkpython2.pdf p.139 (76.0%)** (section 12.3: tuples as return values)

```text
>>> uname
'monty'
>>> domain
'python.org'
12.3 Tuples as return values
Strictly speaking, a function can only return one value, but if the value is a tuple, the effect
is the same as returning multiple values. For example, if you want to divide two integers
and compute the quotient and remainder, it is inefficient to compute x//y and then x%y. It
is better to compute them both at the same time.
The built-in function divmod takes two arguments and returns a tuple of two values, the
quotient and remainder.
```

**Chunk 2: thinkpython2.pdf p.138 (78.3%)** (replacing and comparing tuples)

```text
But you can replace one
tuple with another:
>>> t = ('A',) + t[1:]
>>> t
('A', 'b', 'c', 'd', 'e')
This statement makes a new tuple and then makes t refer to it.
The relational operators work with tuples and other sequences; Python starts by comparing
the first element from each sequence. If they are equal, it goes on to the next elements, and
so on, until it finds elements that differ. Subsequent elements are not considered (even if
they are really big).
```

**Chunk 3: thinkpython2.pdf p.143 (73.9%)** (lists vs tuples: dictionary keys, sorted)

```text
If you want to use a sequence as a dictionary key, you have to use an immutable type
like a tuple or string.
3. If you are passing a sequence as an argument to a function, using tuples reduces the
potential for unexpected behavior due to aliasing.
Because tuples are immutable, they don’t provide methods like sort and reverse, which
modify existing lists. But Python provides the built-in function sorted, which takes any
sequence and returns a new list with the same elements in sorted order, and reversed,
which takes a sequence and returns an iterator that traverses the list in reverse order.
```

**Chunk 4: thinkpython2.pdf p.137 (81.1%)** (immutability, then how to create tuples)

```text
The important difference is that tuples
are immutable.
Syntactically, a tuple is a comma-separated list of values:
>>> t = 'a', 'b', 'c', 'd', 'e'
Although it is not necessary, it is common to enclose tuples in parentheses:
>>> t = ('a', 'b', 'c', 'd', 'e')
To create a tuple with a single element, you have to include a final comma:
>>> t1 = 'a',
>>> type(t1)
<class 'tuple'>
A value in parentheses is not a tuple:
>>> t2 = ('a')
>>> type(t2)
<class 'str'>
Another way to create a tuple is the built-in function tuple. With no argument, it creates
an empty tuple:
>>> t = tuple()
>>> t
()
```

#### Q2. "What is recursion?"

**Answer**

> Recursion is a process where a function calls itself repeatedly until a base
> case is reached. The base case is a condition that stops the recursion,
> ensuring the function terminates.

| Rank | Source | Page | Similarity | Distance | Chunk length |
|---|---|---|---|---|---|
| 1 | thinkpython2.pdf | 65 | 77.1% | 0.229 | 315 chars |
| 2 | thinkpython2.pdf | 77 | 74.5% | 0.255 | 589 chars |
| 3 | thinkpython2.pdf | 86 | 71.7% | 0.283 | 520 chars |
| 4 | thinkpython2.pdf | 69 | 72.4% | 0.276 | 698 chars |

**vs Entry 10:** the definition chunk stays at rank 1. The p.66 base-case chunk
is replaced by the p.69 glossary ("base case: A conditional branch in a
recursive function that does not make a recursive call"), so "base case" is
still supported. The answer drops Entry 10's "the process of executing… is
called recursion" and is otherwise the same.

**Chunk 1: thinkpython2.pdf p.65 (77.1%)** (end of p.65: the book's definition)

```text
And then you’re back in __main__. So, the total output looks like this:
3
2
1
Blastoff!
A function that calls itself is recursive; the process of executing it is called recursion.
As another example, we can write a function that prints a string n times.
def print_n(s, n):
if n <= 0:
return
print(s)
print_n(s, n-1)
```

**Chunk 2: thinkpython2.pdf p.77 (74.5%)** (recursive definitions)

```text
Accordingly, it is known as the Turing
Thesis. For a more complete (and accurate) discussion of the Turing Thesis, I recommend
Michael Sipser’s book Introduction to the Theory of Computation.
To give you an idea of what you can do with the tools you have learned so far, we’ll evaluate a few recursively defined mathematical functions. A recursive definition is similar to
a circular definition, in the sense that the definition contains a reference to the thing being
defined. A truly circular definition is not very useful:
vorpal: An adjective used to describe something that is vorpal.
```

**Chunk 3: thinkpython2.pdf p.86 (71.7%)** (iteration, start of the while statement)

```text
Repeating identical or similar tasks
without making errors is something that computers do well and people do poorly. In a
computer program, repetition is also called iteration.
We have already seen two functions, countdown and print_n, that iterate using recursion.
Because iteration is so common, Python provides language features to make it easier. One
is the for statement we saw in Section 4.2. We’ll get back to that later.
Another is the while statement. Here is a version of countdown that uses a while statement:
```

**Chunk 4: thinkpython2.pdf p.69 (72.4%)** (Chapter 5 glossary: base case, infinite recursion)

```text
urrently executing.
base case: A conditional branch in a recursive function that does not make a recursive call.
infinite recursion: A recursion that doesn’t have a base case, or never reaches it. Eventually, an infinite recursion causes a runtime error.
5.14 Exercises
Exercise 5.1. The time module provides a function, also named time, that returns the current
Greenwich Mean Time in “the epoch”, which is an arbitrary time used as a reference point. On
UNIX systems, the epoch is 1 January 1970.
>>> import time
>>> time.time()
1437746094.5735958
Write a script that reads the current time and converts it to a time of day in hours, minutes, and
seconds, plus the number of days since the epoch.
```

#### Q3. "How do I build a web application with Django?" (not in the books)

**Answer**

> I couldn't find this in the books.

| Rank | Source | Page | Similarity | Distance | Chunk length |
|---|---|---|---|---|---|
| 1 | thinkpython2.pdf | 24 | 59.9% | 0.401 | 564 chars |
| 2 | thinkstats2.pdf | 9 | 59.1% | 0.409 | 533 chars |
| 3 | thinkpython2.pdf | 217 | 58.9% | 0.411 | 492 chars |
| 4 | thinkpython2.pdf | 51 | 60.5% | 0.395 | 559 chars |

**vs Entry 10 and Entry 12:** the correct refusal, as with dense. But chunks
1–3 are the same "getting started" chunks that led to an invented Django
tutorial under `bge` (Entry 12, Q3). Only chunk 4 differs (p.51 turtle setup
instead of the p.154 mash-up exercise). The refusal depends on that one chunk.

**Chunk 1: thinkpython2.pdf p.24 (59.9%)** (running Python in a browser)

```text
Later,
when you are comfortable with Python, I’ll make suggestions for installing Python on your
computer.
There are a number of web pages you can use to run Python. If you already have a favorite, go ahead and use it. Otherwise I recommend PythonAnywhere. I provide detailed
instructions for getting started at http://tinyurl.com/thinkpython2e.
There are two versions of Python, called Python 2 and Python 3. They are very similar, so
if you learn one, it is easy to switch to the other. In fact, there are only a few differences you
will encounter as a beginner.
```

**Chunk 2: thinkstats2.pdf p.9 (59.1%)** (preface: installing packages, `nsfg.py`)

```text
Although these are commonly used packages, they are not included with all
Python installations, and they can be hard to install in some environments.
If you have trouble installing them, I strongly recommend using Anaconda
or one of the other Python distributions that include these packages.
After you clone the repository or unzip the zip file, you should have a folder
called ThinkStats2/code with a file called nsfg.py. If you run nsfg.py, it
should read a data file, run some tests, and print a message like, “All tests
passed.”
```

**Chunk 3: thinkpython2.pdf p.217 (58.9%)** (Appendix A: debugging)

```text
If you import the module again, it
doesn’t do anything.
If you get stuck and you can’t figure out what is going on, one approach is to start again
with a new program like “Hello, World!”, and make sure you can get a known program to
run. Then gradually add the pieces of the original program to the new one.
A.2 Runtime errors
Once your program is syntactically correct, Python can read it and at least start running it.
What could possibly go wrong?
A.2.1 My program does absolutely nothing.
```

**Chunk 4: thinkpython2.pdf p.51 (60.5%)** (Chapter 4: installing, the turtle module)

```text
If you have already installed Python on your computer, you should be able to run the
examples. Otherwise, now is a good time to install. I have posted instructions at http:
//tinyurl.com/thinkpython2e.
Code examples from this chapter are available from https://thinkpython.com/code/
polygon.py.
4.1 The turtle module
To check whether you have the turtle module, open the Python interpreter and type
>>> import turtle
>>> bob = turtle.Turtle()
When you run this code, it should create a new window with small arrow that represents
the turtle. Close the window.
```

#### Extra: "What is a function in Python?" (new failure)

**Answer** ❌

> A function in Python is a way of performing a computation. It takes an argument
> and returns a result. The result is also called the return value. Python
> provides functions that convert values from one type to another.

Retrieved: thinkpython2 p.39 (74.9%, function calls), p.40 (76.8%, math
functions), p.134 (72.1%, Chapter 11 glossary), p.73 (74.4%, return values).
Dense has the definition twice in its top 4: the p.47 glossary ("function: A
named sequence of statements that performs some useful operation", rank 1) and
the p.39 chapter opening ("a function is a named sequence of statements that
performs a computation", rank 3). MiniLM dropped both, keeping only the p.39
chunk that follows the opening. The model's first sentence comes from the p.134
glossary entry
"implementation: A way of performing a computation", applied to the wrong term.
The rest is correct but describes function calls, not functions.

**Chunk 3: thinkpython2.pdf p.134 (72.1%)** (the glossary line the answer misused)

```text
This is
more specific than our previous use of the word “value”.
implementation: A way of performing a computation.
hashtable: The algorithm used to implement Python dictionaries.
hash function: A function used by a hashtable to compute the location for a key.
hashable: A type that has a hash function.
```

---

## Entry 12: Reranking with BGE, dense + `bge` (2026-12-26)

### What changed

A new, optional second stage, **off by default**, so Entry 10 is still the
baseline. A cross-encoder reads the question and each candidate chunk together
and scores how well the chunk answers the question. Unlike the embedding model,
it can't precompute anything, so it only reorders a short list: the first
`RERANK_CANDIDATES=20` results of dense or hybrid search, keeping the best 4.

```bash
python main.py evaluate --rerank bge                        # dense → BGE reranker (this entry)
python main.py evaluate --rerank minilm                     # dense → MiniLM reranker (Entry 13)
python main.py evaluate --retrieval hybrid --rerank bge     # hybrid → BGE reranker
RERANKER=bge python api.py                                  # API server default
```

- New [src/reranker.py](../src/reranker.py): loads a `sentence-transformers`
  `CrossEncoder` on first use and keeps it for the life of the process.
- [src/retriever.py](../src/retriever.py): `retrieve(..., reranker=)`. With a
  reranker, the first stage returns 20 instead of 4. `similarity` and `distance`
  are still the real cosine values, so sources may not be in similarity order.
- [main.py](../main.py): `--rerank {none,minilm,bge}` for `ask`, `chat` and
  `evaluate`. [src/config.py](../src/config.py): `RERANKER` (also an environment
  variable), `RERANKER_MODELS`, `RERANK_CANDIDATES=20`.
- [api.py](../api.py): optional `retrieval` and `rerank` fields in the `/ask`
  request. The response format is unchanged.
- No new packages.

| Name | Model | Size | Time per question (20 pairs, Mac CPU) | Entry |
|---|---|---|---|---|
| `bge` | `BAAI/bge-reranker-base` | ~278M params, ~1.1 GB | ~0.45 s | **12** |
| `minilm` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | ~22M params, ~90 MB | ~0.07 s | 13 |

Both were trained on MS MARCO-style web search data. This entry is the full
`python main.py evaluate --rerank bge` run (dense first stage). Hybrid + `bge`
is Entry 14, and hybrid + `minilm` is Entry 15.

### Config snapshot

| Setting | Value |
|---|---|
| PDF extraction | `pypdfium2` + page cleanup |
| Chunking | sentence packing, `CHUNK_SIZE=600`, `CHUNK_OVERLAP=120`, per page |
| Chunks indexed | 2,340 (same index as Entries 10–11) |
| Embeddings | `BAAI/bge-small-en-v1.5`, query instruction prefix, normalized |
| Vector store | Chroma, cosine, `HNSW_SEARCH_EF=100`, `TOP_K=4` |
| **Retrieval** | **dense top 20 → `BAAI/bge-reranker-base` → top 4** |
| Generation | Ollama `qwen2.5:1.5b`, `temperature=0`, `seed=42`, Entry 6 prompt |
| Golden set | 29 questions (26 answerable), same as Entry 9 |

### Results

```
Retrieval — by page:    Hit Rate: 88.46%   MRR: 0.737
           by content: Hit Rate: 80.77%   MRR: 0.651
  content hits by type: definition 16/19, how-why 5/7
  content hits by book: thinkpython2 11/15, thinkstats2 6/6, thinkbayes 4/5
Generation — Answer accuracy: 82.76%
  passed by type: definition 17/19, how-why 6/7, unanswerable 1/3
  passed by book: thinkpython2 14/15, thinkstats2 5/6, thinkbayes 4/5, none 1/3
```

| | Entry 10 (dense) | Entry 12 (dense + bge) |
|---|---|---|
| Content hit rate / MRR | **88.46% / 0.712** | 80.77% / 0.651 |
| Page hit rate / MRR | 88.46% / 0.731 | 88.46% / **0.737** |
| Answer accuracy | **89.66% (26/29)** | 82.76% (24/29) |
| Retrieval: Think Python / Stats / Bayes | **15/15**, 6/6, 2/5 | 11/15, 6/6, **4/5** |
| Answers: Think Python / Stats / Bayes | **15/15**, 5/6, 4/5 | 14/15, 5/6, 4/5 |
| Refusals (unanswerable) | **2/3** | 1/3 |
| Retrieval time per question | 0.16 s | 0.72 s |

Questions whose content rank or answer changed compared with Entry 10. For
misses, the expected chunk's rank among the 20 candidates is in brackets.

| Question | Retrieved pages (bge) | Content: dense → bge | Answer: dense → bge |
|---|---|---|---|
| prior distribution | 30, 29, 107, 52 | MISS (11) → **@1** | FAIL → **PASS** |
| log transform | 132, 130, 134, 131 | MISS (13) → **@2** | PASS → PASS |
| joint distribution | 118, 122, 118, 203 | @2 → **@1** | PASS → **FAIL** |
| Bayes's theorem | 28, 19, 173, 23 | MISS (12) → MISS (5) | PASS → PASS |
| for loop | 127, 206, 88, 141 | @2 → **MISS (9)** | PASS → PASS |
| while loop | 127, 87, 94, 88 | @3 → **MISS (19)** | PASS → PASS |
| open a file for writing | 160, 162, 167, 162 | @2 → **MISS (5)** | PASS → PASS |
| characters in a string | 94, 93, 97, 227 | @3 → **MISS (10)** | PASS → PASS |
| list as dict key | 130, 143, 142, 130 | @2 → @4 | PASS → **FAIL** |
| function | 73, 39, 77, 39 | @1 → @2 | PASS → PASS |
| string | 111, 147, 93, 99 | @1 → @3 | PASS → PASS |
| variance | 50, 46, 124, 50 | @1 → @2 | PASS → PASS |
| How do I build a web app with Django? (not in books) | — | — | PASS → **FAIL** |

Unchanged from Entry 10: CDF (@1, FAIL), capital of Australia (FAIL), and all
other questions (same content rank, PASS).

### What the results show

**`bge` doesn't beat dense, so reranking stays off by default.** In retrieval
it gains 2 hits and loses 4 (23 → 21). In answers it passes 24/29, against
26/29 for dense.

**`bge` fixes Think Bayes (2/5 → 4/5).** The definitions there are distinctive
prose, and reading question and chunk together finds them. Prior distribution
went from rank 11 to **1** ("is called (wait for it) the prior distribution"),
log transform from 13 to **2**, and joint distribution from 2 to 1. This is the
first time prior distribution has been retrieved in this log, and its answer
passes for the first time.

**But it loses Think Python (15/15 → 11/15), and the losses share a pattern:**
the reranker prefers chunks that **use** a construct over chunks that
**define** it.
- **for loop:** the top pick is "The for loop traverses the string. Each time
  through the loop…" (p.127, score 1.000). The definition, "A for statement is
  also called a loop because the flow of execution runs through the body and then
  loops back to the top", scores 0.519 (rank 9).
- **while loop:** the expected countdown chunk, mostly code, scores **0.000**,
  below unrelated chunks.
- **characters in a string:** a chunk about `len(fruit)-1` beats "len is a
  built-in function that returns the number of characters in a string".

That fits how the models were trained: on web search, a good answer is a passage
that discusses the topic at length, so short textbook definitions of programming
terms lose.

**Most of those losses don't reach the answers.** All five content misses (for
loop, while loop, open a file, characters in a string, Bayes's theorem) still
have **passing answers**. The other chunks carried enough for the model: "each",
"as long as", `'w'`, `len`, `p(H|D)`. For "open a file for writing", the first
pick (p.160: "opening it in write mode clears out the old data…") answers the
question; it just isn't the chunk with the expected phrase. So the content
metric overstates the damage, which is also why `bge` has the best **page**
MRR in this log (0.737). The answer losses are elsewhere:
- **list as dict key:** the answer has "hashable" but not "mutable"/"immutable".
  The sentence with both is only at rank 4.
- **joint distribution:** as in Entry 11, the answer follows the p.122 glossary
  wording and leaves out "together"/"jointly", even though the p.118 definition
  is now at rank 1.
- **Django:** see below.

**The biggest problem is a refusal failure (see Q3).** With `bge`, the Django
question no longer refuses. The reranker picked four generic "getting started"
chunks (installing packages, "Hello, World!", running Python in a browser), and
the model invented a Django tutorial from them. Dense's excerpts (prefaces about
Anaconda and GitHub) gave the model nothing to build on. A reranker optimises
"which chunk best answers this?", even when nothing does, so it makes
off-topic questions look answerable. Only PyTorch is refused (1/3). Australia
still fails as in Entry 10. Its chunks include the unrelated Brisbane-births
example and a `capitalize_all` chunk, matched on "capital".

### Side checks (retrieval only, not run end to end)

Scored in memory or with `evaluate_retrieval`, without generating answers:

| Setup | Content HR / MRR | Page HR / MRR |
|---|---|---|
| hybrid top 20 → bge (`--retrieval hybrid --rerank bge`): full run in **Entry 14** | 80.77% / 0.654 | 84.62% / 0.718 |
| dense top 50 → bge | 73.08% / 0.599 | – |
| whole hybrid pool (~75 chunks) → bge | 69.23% / 0.580 | – |
| RRF merge: dense 1 + bge 1 (not implemented) | 80.77% / 0.686 | – |
| RRF merge: dense 1 + bge 0.5 (not implemented) | 84.62% / 0.708 | – |
| RRF merge: dense 1 + bge 0.3 (not implemented) | 84.62% / 0.692 | – |

- **Hybrid first stage:** same hit rate as dense + `bge`, and reranking speed is
  similar (0.63 s per question). Full run with answers: Entry 14.
- **More candidates make it worse.** A bigger pool means more chunks that use
  the term and can push the definition out, so `RERANK_CANDIDATES` stays at 20.
- **Merging** `bge`'s ranking with the dense ranking (RRF, as in hybrid)
  recovers most of the Think Python losses but gives back the Think Bayes gains
  (prior distribution back to rank 6–8). It doesn't improve on dense, so it
  isn't implemented.

**Verdict:** keep `--rerank` as an option for checking, not the default. Dense
alone is still best on content retrieval (88.46%) and answers (89.66%). Of the
two rerankers, `bge` is better (MiniLM: Entry 13). It fixes Think Bayes
retrieval, and its Think Python losses mostly don't reach the answers. But it
costs 0.45 s per question and breaks a refusal. For a rerank to pay off here, it
would need a reranker that handles code and short definitions, for example
`BAAI/bge-reranker-v2-m3` (~568M params, 2.2 GB, untested). Otherwise move on to
changes that help every answer: a **similarity cutoff for refusals** (the
clearest win: Australia's best chunk is at most 53.3% in every setup, and
Django's under `bge` at most 60.3%), and near-duplicate removal from the top 4.

### Reference questions

Captured with `ask()` and `RERANKER=bge` (dense first stage), same index.

#### Q1. "What is a tuple in Python?"

**Answer**

> A tuple in Python is a sequence of values. The values can be any type, and they
> are indexed by integers, so in that respect tuples are a lot like lists. The
> important difference is that tuples are immutable.

| Rank | Source | Page | Similarity | Distance | Chunk length |
|---|---|---|---|---|---|
| 1 | thinkpython2.pdf | 137 | 82.8% | 0.172 | 316 chars |
| 2 | thinkpython2.pdf | 138 | 74.9% | 0.251 | 449 chars |
| 3 | thinkpython2.pdf | 137 | 81.5% | 0.185 | 509 chars |
| 4 | thinkpython2.pdf | 139 | 76.0% | 0.240 | 509 chars |

**vs Entry 10:** the definition chunk is still rank 1, and the answer is the
book's definition word for word (as in Entry 11). The reranker removed one p.137
duplicate (the creation chunk) and the p.144 glossary, and brought in p.138
(`tuple()`, indexing) and p.139 (tuples as return values). That gives more
variety, but the single-element comma rule is no longer in the excerpts.

**Chunk 1: thinkpython2.pdf p.137 (82.8%)** (section 12.1: the full definition)

```text
But in the context of programming, most people say
“too-ple”, which rhymes with “quadruple”.
12.1 Tuples are immutable
A tuple is a sequence of values. The values can be any type, and they are indexed by
integers, so in that respect tuples are a lot like lists. The important difference is that tuples
are immutable.
```

**Chunk 2: thinkpython2.pdf p.138 (74.9%)** (the `tuple` function, indexing)

```text
If the argument is a sequence (string, list or tuple), the result is a tuple with the elements of
the sequence:
>>> t = tuple('lupins')
>>> t
('l', 'u', 'p', 'i', 'n', 's')
Because tuple is the name of a built-in function, you should avoid using it as a variable
name.
Most list operators also work on tuples. The bracket operator indexes an element:
>>> t = ('a', 'b', 'c', 'd', 'e')
>>> t[0]
'a'
And the slice operator selects a range of elements.
```

**Chunk 3: thinkpython2.pdf p.137 (81.5%)** (Chapter 12 opening, ends on the definition's first sentence)

```text
Chapter 12
Tuples
This chapter presents one more built-in type, the tuple, and then shows how lists, dictionaries, and tuples work together. I also present a useful feature for variable-length argument
lists, the gather and scatter operators.
One note: there is no consensus on how to pronounce “tuple”. Some people say “tuhple”, which rhymes with “supple”. But in the context of programming, most people say
“too-ple”, which rhymes with “quadruple”.
12.1 Tuples are immutable
A tuple is a sequence of values.
```

**Chunk 4: thinkpython2.pdf p.139 (76.0%)** (section 12.3: tuples as return values)

```text
>>> uname
'monty'
>>> domain
'python.org'
12.3 Tuples as return values
Strictly speaking, a function can only return one value, but if the value is a tuple, the effect
is the same as returning multiple values. For example, if you want to divide two integers
and compute the quotient and remainder, it is inefficient to compute x//y and then x%y. It
is better to compute them both at the same time.
The built-in function divmod takes two arguments and returns a tuple of two values, the
quotient and remainder.
```

#### Q2. "What is recursion?"

**Answer**

> Recursion is a process where a function calls itself repeatedly until a base
> case is reached. The process of executing a recursive function is called
> recursion.

| Rank | Source | Page | Similarity | Distance | Chunk length |
|---|---|---|---|---|---|
| 1 | thinkpython2.pdf | 65 | 77.1% | 0.229 | 315 chars |
| 2 | thinkpython2.pdf | 85 | 73.7% | 0.263 | 580 chars |
| 3 | thinkpython2.pdf | 86 | 71.7% | 0.283 | 520 chars |
| 4 | thinkpython2.pdf | 77 | 73.7% | 0.263 | 547 chars |

**vs Entry 10:** the definition chunk stays at rank 1 and the answer is
essentially the same. But the reranker dropped the p.66 base-case chunk for two
Chapter 7 chunks about iteration ("iterate using recursion"). Those mention
recursion without explaining it. "base case" in the answer now isn't supported
by any excerpt.

**Chunk 1: thinkpython2.pdf p.65 (77.1%)** (end of p.65: the book's definition)

```text
And then you’re back in __main__. So, the total output looks like this:
3
2
1
Blastoff!
A function that calls itself is recursive; the process of executing it is called recursion.
As another example, we can write a function that prints a string n times.
def print_n(s, n):
if n <= 0:
return
print(s)
print_n(s, n-1)
```

**Chunk 2: thinkpython2.pdf p.85 (73.7%)** (Chapter 7 opening: iteration)

```text
Chapter 7
Iteration
This chapter is about iteration, which is the ability to run a block of statements repeatedly.
We saw a kind of iteration, using recursion, in Section 5.8. We saw another kind, using a
for loop, in Section 4.2. In this chapter we’ll see yet another kind, using a while statement.
But first I want to say a little more about variable assignment.
7.1 Reassignment
As you may have discovered, it is legal to make more than one assignment to the same
variable. A new assignment makes an existing variable refer to a new value (and stop
referring to the old value).
```

**Chunk 3: thinkpython2.pdf p.86 (71.7%)** (iteration, start of the while statement)

```text
Repeating identical or similar tasks
without making errors is something that computers do well and people do poorly. In a
computer program, repetition is also called iteration.
We have already seen two functions, countdown and print_n, that iterate using recursion.
Because iteration is so common, Python provides language features to make it easier. One
is the for statement we saw in Section 4.2. We’ll get back to that later.
Another is the while statement. Here is a version of countdown that uses a while statement:
```

**Chunk 4: thinkpython2.pdf p.77 (73.7%)** (section 6.5 More recursion)

```text
As an exercise, write a function is_between(x, y, z) that returns True if x ≤ y ≤ z or
False otherwise.
6.5 More recursion
We have only covered a small subset of Python, but you might be interested to know that
this subset is a complete programming language, which means that anything that can be
computed can be expressed in this language. Any program ever written could be rewritten
using only the language features you have learned so far (actually, you would need a few
commands to control devices like the mouse, disks, etc., but that’s all).
```

#### Q3. "How do I build a web application with Django?" (not in the books)

**Answer** ❌ should have refused

> To build a web application with Django, you should start by installing Python,
> as it is the programming language Django is written in. Next, you can use a web
> framework like Django to create your application. Django provides a set of
> tools and conventions that help you structure your application, making it
> easier to manage and maintain. To get started, you can follow the steps
> outlined in the book, which includes cloning a repository or unzipping a zip
> file, and running a script like nsfg.py to read a data file and run tests. If
> you encounter issues, you can try starting a new program like "Hello, World!"
> to ensure you can run a known program. If you still face problems, you can
> attempt a mash-up exercise as described in the book, which involves combining
> text from two or more books to generate random text with interesting blends of
> vocabulary and phrases.

| Rank | Source | Page | Similarity | Distance | Chunk length |
|---|---|---|---|---|---|
| 1 | thinkstats2.pdf | 9 | 59.1% | 0.409 | 533 chars |
| 2 | thinkpython2.pdf | 217 | 58.9% | 0.411 | 492 chars |
| 3 | thinkpython2.pdf | 154 | 60.3% | 0.397 | 467 chars |
| 4 | thinkpython2.pdf | 24 | 59.8% | 0.402 | 460 chars |

**vs Entry 10:** a regression. Dense retrieved preface text (Anaconda, GitHub,
code style) and the model refused. The reranker picked chunks that read like
setup steps (installing packages, running `nsfg.py`, "start again with a new
program like Hello, World!", running Python in a browser). The model strung them
into a fake Django tutorial, claiming "the steps outlined in the book". The
similarities (58.9–60.3%) are all low, which a similarity cutoff would catch.

**Chunk 1: thinkstats2.pdf p.9 (59.1%)** (preface: installing packages, `nsfg.py`)

```text
Although these are commonly used packages, they are not included with all
Python installations, and they can be hard to install in some environments.
If you have trouble installing them, I strongly recommend using Anaconda
or one of the other Python distributions that include these packages.
After you clone the repository or unzip the zip file, you should have a folder
called ThinkStats2/code with a file called nsfg.py. If you run nsfg.py, it
should read a data file, run some tests, and print a message like, “All tests
passed.”
```

**Chunk 2: thinkpython2.pdf p.217 (58.9%)** (Appendix A: debugging)

```text
If you import the module again, it
doesn’t do anything.
If you get stuck and you can’t figure out what is going on, one approach is to start again
with a new program like “Hello, World!”, and make sure you can get a known program to
run. Then gradually add the pieces of the original program to the new one.
A.2 Runtime errors
Once your program is syntactically correct, Python can read it and at least start running it.
What could possibly go wrong?
A.2.1 My program does absolutely nothing.
```

**Chunk 3: thinkpython2.pdf p.154 (60.3%)** (Markov case study: mash-up exercise)

```text
3. Once your program is working, you might want to try a mash-up: if you combine text from
two or more books, the random text you generate will blend the vocabulary and phrases from
the sources in interesting ways.
Credit: This case study is based on an example from Kernighan and Pike, The Practice of Programming, Addison-Wesley, 1999.
You should attempt this exercise before you go on; then you can download my solution from https://thinkpython.com/code/markov.py.
```

**Chunk 4: thinkpython2.pdf p.24 (59.8%)** (running Python in a browser)

```text
If you are familiar with your operating
system, and especially if you are comfortable with the command-line interface, you will
have no trouble installing Python. But for beginners, it can be painful to learn about system administration and programming at the same time.
To avoid that problem, I recommend that you start out running Python in a browser. Later,
when you are comfortable with Python, I’ll make suggestions for installing Python on your
computer.
```

#### Extra: "What is a prior distribution?" (first time retrieved in this log)

**Answer**

> A prior distribution is a set of values and their corresponding probabilities
> that contains the priors for each hypothesis. It is represented in Python with
> strings, as shown in the excerpt from "thinkbayes.pdf" page 30.

Retrieved: thinkbayes p.30 (70.1%, the definition), p.29 (69.5%, "a distribution
is a set of values and their corresponding probabilities"), p.107 (71.6%), p.52
(69.2%). The answer combines the two definitions correctly and contains
"hypothesis", so it passes the keyword check (confirmed in the full `bge` run;
it failed in Entries 9–11).
The added "represented in Python with strings" is a misreading: the strings are
the hypothesis names.

**Chunk 1: thinkbayes.pdf p.30 (70.1%)** (the definition)

```text
In the cookie problem, the hypotheses are B1
and B2. In Python, I represent them with strings:
pmf = Pmf()
pmf.Set('Bowl 1', 0.5)
pmf.Set('Bowl 2', 0.5)
This distribution, which contains the priors for each hypothesis, is called (wait
for it) the prior distribution.
```

---

## Entry 11: Hybrid retrieval, dense + BM25 (2026-12-25)

### What changed

A new, optional retrieval mode. The index, chunking, golden set and prompt are
the same as Entry 10, and **the default is still dense**, so Entry 10 remains
the current baseline. This entry was run with:

```bash
python main.py evaluate --retrieval hybrid
```

- New [src/keyword_index.py](../src/keyword_index.py): a BM25 keyword index
  (`rank-bm25==0.2.2`, Okapi, `k1=1.5`, `b=0.75`) built in memory from the chunk
  text already stored in Chroma. It tokenizes to lowercase words and numbers,
  removes common question words plus "python", and doesn't stem. It's built on
  the first hybrid question of each process (0.24 s for 2,340 chunks) and cached
  until the collection changes; each search after that takes about 4 ms.
- [src/retriever.py](../src/retriever.py): in hybrid mode, the top 50 dense
  results and the top 50 BM25 results are merged with weighted reciprocal rank
  fusion, `score = Σ weight / (60 + rank)`, with dense weight 1.0 and BM25 weight
  0.3. The `similarity` and `distance` returned for each source are still the
  real cosine values, recomputed from the stored embeddings.
- [main.py](../main.py): `--retrieval {dense,hybrid}` for `ask`, `chat` and
  `evaluate`. [src/config.py](../src/config.py): `RETRIEVAL_MODE` (also an
  environment variable, for `api.py`), `HYBRID_CANDIDATES=50`,
  `HYBRID_BM25_WEIGHT=0.3`, `RRF_K=60`.
- The API response format is unchanged.

The weight of 0.3 was chosen from an in-memory test on this index. Equal weights
(1.0) dropped content hit rate to 84.62%, because chunks that repeat the
question's words pushed definitions out of the top 4.

### Config snapshot

| Setting | Value |
|---|---|
| PDF extraction | `pypdfium2` + page cleanup |
| Chunking | sentence packing, `CHUNK_SIZE=600`, `CHUNK_OVERLAP=120`, per page |
| Chunks indexed | 2,340 (same index as Entry 10) |
| Embeddings | `BAAI/bge-small-en-v1.5`, query instruction prefix, normalized |
| Vector store | Chroma, cosine, `HNSW_SEARCH_EF=100`, `TOP_K=4` |
| **Retrieval** | **hybrid**: dense top 50 + BM25 top 50 → RRF (`RRF_K=60`, BM25 weight 0.3) → top 4 |
| Generation | Ollama `qwen2.5:1.5b`, `temperature=0`, `seed=42`, Entry 6 prompt |
| Golden set | 29 questions (26 answerable), same as Entry 9 |

### Results

```
Retrieval — by page:    Hit Rate: 88.46%   MRR: 0.712
           by content: Hit Rate: 88.46%   MRR: 0.692
  content hits by type: definition 17/19, how-why 6/7
  content hits by book: thinkpython2 15/15, thinkstats2 6/6, thinkbayes 2/5
Generation — Answer accuracy: 86.21%
  passed by type: definition 16/19, how-why 7/7, unanswerable 2/3
  passed by book: thinkpython2 15/15, thinkstats2 5/6, thinkbayes 3/5, none 2/3
```

| | Entry 10 (dense) | Entry 11 (hybrid) |
|---|---|---|
| Content hit rate | 88.46% (23/26) | 88.46% (23/26) |
| Content MRR | **0.712** | 0.692 |
| Page hit rate / MRR | 88.46% / **0.731** | 88.46% / 0.712 |
| Answer accuracy | **89.66% (26/29)** | 86.21% (25/29) |
| Think Python / Stats / Bayes (retrieval) | 15/15, 6/6, 2/5 | 15/15, 6/6, 2/5 |

Only questions whose content rank, definition rank or answer changed are
listed. "Def. rank" is where the chunk with the expected phrase ranks overall.
"BM25 rank" is where keyword search alone puts that chunk.

| Question | Retrieved pages (hybrid) | Content: dense → hybrid | Def. rank: dense → hybrid | BM25 rank | Answer |
|---|---|---|---|---|---|
| list | 111, 122, 111, 111 | @1 → @3 | 1 → 3 | 11 | PASS → PASS |
| tuple | 137, 137, 144, 137 | @1 → @2 | 1 → 2 | 25 | PASS → PASS |
| correlation | 124, 116, 119, 120 | @1 → @2 | 1 → 2 | 16 | PASS → PASS |
| list as dict key | 130, 126, 130, 130 | @2 → **@1** | 2 → 1 | 10 | PASS → PASS |
| characters in a string | 94, 127, 93, 94 | @3 → **@1** | 3 → 1 | **1** | PASS → PASS |
| prior distribution | 57, 55, 149, 57 | MISS → MISS | 11 → **7** | 14 | FAIL → FAIL |
| log transform | 131, 131, 126, 134 | MISS → MISS | 13 → **10** | **1** | PASS → PASS |
| joint distribution | 122, 118, 167, 118 | @2 → @2 | 2 → 2 | 3 | PASS → **FAIL** |

Everything else has the same content rank and answer result as Entry 10. Most
questions have their lower-ranked pages reordered or swapped (for example,
variable: 29 → 134 at rank 4). Bayes's theorem stays at rank 12.

### Is it better than Entry 10?

**No, so dense stays the default.** Hit rate is the same, and MRR and answer
accuracy are slightly lower.

**Where hybrid hurts: definition questions whose key word appears all over a
chapter.** "list", "tuple" and "correlation" appear many times in example and
code chunks, and BM25 rewards repetition. Those chunks get a second vote, which
pushes the short definition chunk down: the tuple definition is BM25 rank 25 and
the list definition rank 11. Three definitions dropped one or two ranks; all
are still hits.

**Where it helps: questions that name an exact term.** "characters in a string"
rose from rank 3 to 1, because the `len` sentence is BM25 rank 1. "list as dict
key" rose from 2 to 1. This is the gain hybrid search is meant for, but this
golden set has few such questions.

**Think Bayes misses moved closer but stayed out of the top 4.** Prior
distribution went from rank 11 to 7, and log transform from 13 to 10. Log
transform is BM25 rank 1 ("underflow"), but at weight 0.3 one first place in
BM25 can't overcome dense rank 13. Bayes's theorem is unchanged at 12.

**Answers: one fewer pass (26 → 25).** Joint distribution failed with the same
relevant chunks retrieved: both p.118 chunks are still in the top 4, only their
order changed (p.167 moved from 4 to 3). The answer copied the p.122 glossary
wording ("a distribution that represents all possible values in a
multidimensional space") and left out "together"/"jointly". As with CDF in
Entry 10, the 1.5B model's wording depends on excerpt order. CDF, prior
distribution and Australia fail as in Entry 10.

**One answer got better.** Tuple is now the book's definition word for word
(see Q1), with no repetition and no claim that parentheses are required.

**Side effect for the API:** sources are now in fused order, not similarity
order. Django's ranks 1–2 (59.9%, 59.0%) score lower than ranks 3–4 (63.4%,
63.3%). If the iOS app treats the first source as the best match, the
`similarity` values will look out of order in hybrid mode.

**Verdict:** keep hybrid as an option (`--retrieval hybrid`), not the default.
It would be worth more with exact-term questions (function names, error
messages, formulas) or a weaker embedding model. For this golden set, the
remaining misses need **reranking**: a cross-encoder reads question and chunk
together, which neither BM25 nor the embedding model does. Hybrid's 50 + 50
candidates are a good pool for a reranker to choose 4 from.

### Reference questions

Captured with `ask()` and `RETRIEVAL_MODE=hybrid` right after the evaluation
(same index).

#### Q1. "What is a tuple in Python?"

**Answer**

> A tuple in Python is a sequence of values. The values can be any type, and they
> are indexed by integers, so in that respect tuples are a lot like lists. The
> important difference is that tuples are immutable.

| Rank | Source | Page | Similarity | Distance | Chunk length |
|---|---|---|---|---|---|
| 1 | thinkpython2.pdf | 137 | 81.1% | 0.189 | 589 chars |
| 2 | thinkpython2.pdf | 137 | 81.5% | 0.185 | 509 chars |
| 3 | thinkpython2.pdf | 144 | 78.5% | 0.215 | 396 chars |
| 4 | thinkpython2.pdf | 137 | 82.8% | 0.172 | 316 chars |

**vs Entry 10:** the same four chunks in a different order. The full definition
chunk (82.8%, dense rank 1) is now last: it says "tuple" only once, so BM25
ranks it 25th. The creation chunk mentions "tuple" eight times and moved to
rank 1. The answer is still the best so far, taken word for word from the
definition. Note that the similarities are not in descending order.

**Chunk 1: thinkpython2.pdf p.137 (81.1%)** (immutability, then how to create tuples)

```text
The important difference is that tuples
are immutable.
Syntactically, a tuple is a comma-separated list of values:
>>> t = 'a', 'b', 'c', 'd', 'e'
Although it is not necessary, it is common to enclose tuples in parentheses:
>>> t = ('a', 'b', 'c', 'd', 'e')
To create a tuple with a single element, you have to include a final comma:
>>> t1 = 'a',
>>> type(t1)
<class 'tuple'>
A value in parentheses is not a tuple:
>>> t2 = ('a')
>>> type(t2)
<class 'str'>
Another way to create a tuple is the built-in function tuple. With no argument, it creates
an empty tuple:
>>> t = tuple()
>>> t
()
```

**Chunk 2: thinkpython2.pdf p.137 (81.5%)** (Chapter 12 opening, ends on the definition's first sentence)

```text
Chapter 12
Tuples
This chapter presents one more built-in type, the tuple, and then shows how lists, dictionaries, and tuples work together. I also present a useful feature for variable-length argument
lists, the gather and scatter operators.
One note: there is no consensus on how to pronounce “tuple”. Some people say “tuhple”, which rhymes with “supple”. But in the context of programming, most people say
“too-ple”, which rhymes with “quadruple”.
12.1 Tuples are immutable
A tuple is a sequence of values.
```

**Chunk 3: thinkpython2.pdf p.144 (78.5%)** (Chapter 12 glossary: tuple definitions)

```text
>>> d = dict(lt)
>>> structshape(d)
'dict of 3 int->str'
If you are having trouble keeping track of your data structures, structshape can help.
12.9 Glossary
tuple: An immutable sequence of elements.
tuple assignment: An assignment with a sequence on the right side and a tuple of variables on the left. The right side is evaluated and then its elements are assigned to the
variables on the left.
```

**Chunk 4: thinkpython2.pdf p.137 (82.8%)** (section 12.1: the full definition)

```text
But in the context of programming, most people say
“too-ple”, which rhymes with “quadruple”.
12.1 Tuples are immutable
A tuple is a sequence of values. The values can be any type, and they are indexed by
integers, so in that respect tuples are a lot like lists. The important difference is that tuples
are immutable.
```

#### Q2. "What is recursion?"

**Answer**

> Recursion is a process where a function calls itself repeatedly until it
> reaches a base case, which is a condition that stops the recursion. The
> process of executing a recursive function is called recursion.

| Rank | Source | Page | Similarity | Distance | Chunk length |
|---|---|---|---|---|---|
| 1 | thinkpython2.pdf | 65 | 77.1% | 0.229 | 315 chars |
| 2 | thinkpython2.pdf | 66 | 74.3% | 0.257 | 614 chars |
| 3 | thinkpython2.pdf | 69 | 72.4% | 0.276 | 698 chars |
| 4 | thinkpython2.pdf | 77 | 73.7% | 0.263 | 547 chars |

**vs Entry 10:** the definition chunk is still rank 1 and the answer is
identical. Two chunks changed. The p.69 glossary chunk (base case, infinite
recursion), which contains "recursion"/"recursive" several times, replaced the
p.79 "leap of faith" chunk. A different p.77 chunk ("6.5 More recursion")
replaced the Turing Thesis one. Both are more on topic, but the answer didn't
change.

**Chunk 1: thinkpython2.pdf p.65 (77.1%)** (end of p.65: the book's definition)

```text
And then you’re back in __main__. So, the total output looks like this:
3
2
1
Blastoff!
A function that calls itself is recursive; the process of executing it is called recursion.
As another example, we can write a function that prints a string n times.
def print_n(s, n):
if n <= 0:
return
print(s)
print_n(s, n-1)
```

**Chunk 2: thinkpython2.pdf p.66 (74.3%)** (base case, start of infinite recursion)

```text
The bottom of the
stack, where n=0, is called the base case. It does not make a recursive call, so there are no
more frames.
As an exercise, draw a stack diagram for print_n called with s = 'Hello' and n=2. Then
write a function called do_n that takes a function object and a number, n, as arguments, and
that calls the given function n times.
5.10 Infinite recursion
If a recursion never reaches a base case, it goes on making recursive calls forever, and the
program never terminates. This is known as infinite recursion, and it is generally not a
good idea. Here is a minimal program with an infinite recursion:
```

**Chunk 3: thinkpython2.pdf p.69 (72.4%)** (Chapter 5 glossary: base case, infinite recursion)

```text
urrently executing.
base case: A conditional branch in a recursive function that does not make a recursive call.
infinite recursion: A recursion that doesn’t have a base case, or never reaches it. Eventually, an infinite recursion causes a runtime error.
5.14 Exercises
Exercise 5.1. The time module provides a function, also named time, that returns the current
Greenwich Mean Time in “the epoch”, which is an arbitrary time used as a reference point. On
UNIX systems, the epoch is 1 January 1970.
>>> import time
>>> time.time()
1437746094.5735958
Write a script that reads the current time and converts it to a time of day in hours, minutes, and
seconds, plus the number of days since the epoch.
```

**Chunk 4: thinkpython2.pdf p.77 (73.7%)** (section 6.5 More recursion)

```text
As an exercise, write a function is_between(x, y, z) that returns True if x ≤ y ≤ z or
False otherwise.
6.5 More recursion
We have only covered a small subset of Python, but you might be interested to know that
this subset is a complete programming language, which means that anything that can be
computed can be expressed in this language. Any program ever written could be rewritten
using only the language features you have learned so far (actually, you would need a few
commands to control devices like the mouse, disks, etc., but that’s all).
```

#### Q3. "How do I build a web application with Django?" (not in the books)

**Answer**

> I couldn't find this in the books.

| Rank | Source | Page | Similarity | Distance | Chunk length |
|---|---|---|---|---|---|
| 1 | thinkpython2.pdf | 24 | 59.9% | 0.401 | 564 chars |
| 2 | thinkpython2.pdf | 6 | 59.0% | 0.410 | 475 chars |
| 3 | thinkbayes.pdf | 7 | 63.4% | 0.366 | 537 chars |
| 4 | thinkpython2.pdf | 33 | 63.3% | 0.367 | 531 chars |

**vs Entry 10:** still the correct refusal. "Django" appears in no book, so BM25
matches only on "build", "web" and "application". That lifts two Think Python
preface chunks mentioning "web pages" and "running Python in a browser" to the
top, although their similarity is lower than dense's picks. These are exactly
the fused-order similarities that look out of order to a client.

**Chunk 1: thinkpython2.pdf p.24 (59.9%)** (running Python in a browser)

```text
Later,
when you are comfortable with Python, I’ll make suggestions for installing Python on your
computer.
There are a number of web pages you can use to run Python. If you already have a favorite, go ahead and use it. Otherwise I recommend PythonAnywhere. I provide detailed
instructions for getting started at http://tinyurl.com/thinkpython2e.
There are two versions of Python, called Python 2 and Python 3. They are very similar, so
if you learn one, it is easy to switch to the other. In fact, there are only a few differences you
will encounter as a beginner.
```

**Chunk 2: thinkpython2.pdf p.6 (59.0%)** (preface: second edition features)

```text
The second edition of Think Python has these new features:
• The book and all supporting code have been updated to Python 3.
• I added a few sections, and more details on the web, to help beginners get started
running Python in a browser, so you don’t have to deal with installing Python until
you want to.
• For Chapter 4.1 I switched from my own turtle graphics package, called Swampy, to a
more standard Python module, turtle, which is easier to install and more powerful.
```

**Chunk 3: thinkbayes.pdf p.7 (63.4%)** (preface: Python 3 code, Anaconda)

```text
• If you don't want to use Git at all, you can download the files in a Zip
file using the button in the lower-right corner of the GitHub page.
The code for the first edition of the book works with Python 2. If you are
using Python 3, you might want to use the updated code in https://github.
com/AllenDowney/ThinkBayes2 instead.
I developed this book using Anaconda from Continuum Analytics, which is a
free Python distribution that includes all the packages you'll need to run the
code (and lots more). I found Anaconda easy to install.
```

**Chunk 4: thinkpython2.pdf p.33 (63.3%)** (script mode)

```text
Interactive mode is a good way to get started, but if you are working
with more than a few lines of code, it can be clumsy.
The alternative is to save code in a file called a script and then run the interpreter in script
mode to execute the script. By convention, Python scripts have names that end with .py.
If you know how to create and run a script on your computer, you are ready to go. Otherwise I recommend using PythonAnywhere again. I have posted instructions for running
in script mode at http://tinyurl.com/thinkpython2e.
```

#### New failure in this run (answers only)

**"What is a joint distribution?"**: FAIL with both p.118 chunks retrieved

> A joint distribution is a distribution that represents all possible values in a
> multidimensional space and their probabilities. It is used to represent the
> probability of each (alpha, beta) pair in a two-dimensional space. Joint
> distributions are made up of the distributions of the variables, as well as
> information about the relationships among them.

Retrieved: thinkbayes p.122 (89.2%, glossary), p.118 (86.6%, "9.5 Joint
distributions"), p.167 (75.5%), p.118 (80.5%). Chunk 2 says "it is called a joint
distribution because it represents the distributions of the variables together,
that is “jointly”", but the answer follows the glossary at rank 1. Correct, but
missing the expected "together"/"jointly". In Entry 10 the same chunks, with
p.167 last, produced a passing answer.

---

## Entry 10: Chunk size 600/120 (2026-12-24)

### What changed

Only [src/config.py](../src/config.py): `CHUNK_SIZE` 800 → 600,
`CHUNK_OVERLAP` 150 → 120. Same sentence chunker, golden set and search settings
as Entry 9. Chunks: 1,781 → 2,340.

Before indexing, both sizes were scored in memory with exact search on all 29
questions. The 800/150 run reproduced Entry 9's numbers exactly, and the 600/120
prediction matched this entry's retrieval scores exactly, so in-memory checks
are a reliable way to try chunking changes before re-indexing.

### Config snapshot

| Setting | Value |
|---|---|
| PDF extraction | `pypdfium2` + page cleanup |
| Chunking | sentence packing, **`CHUNK_SIZE=600`, `CHUNK_OVERLAP=120`**, per page, overlap fix |
| Chunks indexed | **2,340** |
| Embeddings | `BAAI/bge-small-en-v1.5`, query instruction prefix, normalized |
| Vector store | Chroma, cosine, `HNSW_SEARCH_EF=100`, `TOP_K=4` |
| Generation | Ollama `qwen2.5:1.5b`, `temperature=0`, `seed=42`, Entry 6 prompt |
| Golden set | 29 questions (26 answerable), same as Entry 9 |

### Results

```
Retrieval — by page:    Hit Rate: 88.46%   MRR: 0.731
           by content: Hit Rate: 88.46%   MRR: 0.712
  content hits by type: definition 17/19, how-why 6/7
  content hits by book: thinkpython2 15/15, thinkstats2 6/6, thinkbayes 2/5
Generation — Answer accuracy: 89.66%
  passed by type: definition 17/19, how-why 7/7, unanswerable 2/3
  passed by book: thinkpython2 15/15, thinkstats2 5/6, thinkbayes 4/5, none 2/3
```

| | Entry 9 (800/150) | Entry 10 (600/120) |
|---|---|---|
| Content hit rate | 80.77% (21/26) | **88.46% (23/26)** |
| Content MRR | 0.699 | **0.712** |
| Page hit rate / MRR | 84.62% / 0.689 | **88.46% / 0.731** |
| Answer accuracy | 86.21% (25/29) | **89.66% (26/29)** |
| Think Python (retrieval) | 13/15 | **15/15** |
| Think Stats (retrieval) | 6/6 | 6/6 |
| Think Bayes (retrieval) | 2/5 | 2/5 |

Only questions whose result changed are listed. "Def. rank" is where the chunk
with the expected phrase ranks overall.

| Question | Retrieved pages (Entry 10) | Content: Entry 9 → 10 | Def. rank: 9 → 10 | Answer: 9 → 10 |
|---|---|---|---|---|
| recursion | 65, 77, 66, 79 | MISS → **HIT @1** | 16 → **1** | FAIL → **PASS** |
| for loop | 206, 53, 207, 88 | MISS → **HIT @2** | 5 → **2** | PASS → PASS |
| no base case | 66, 218, 218, 67 | @3 → **@1** | 3 → 1 | PASS → PASS |
| open file for writing | 160, 159, 165, 135 | @1 → @2 | 1 → 2 | PASS → PASS |
| list as dict key | 130, 130, 130, 126 | @1 → @2 | 1 → 2 | PASS → PASS |
| characters in a string | 94, 127, 94, 97 | @1 → @3 | 1 → 3 | PASS → PASS |
| interquartile range | bayes:137, 76, 72, 161 | @2 → @3 | 2 → 3 | PASS → PASS |
| CDF | 68, bayes:69, 75, bayes:46 | @1 → @1 | 1 → 1 | PASS → **FAIL** |
| Bayes's theorem | 19, 28, 23, 173 | MISS → MISS | 10 → 12 | FAIL → **PASS** |
| prior distribution | 55, 57, 149, 57 | MISS → MISS | **323 → 11** | FAIL → FAIL |
| log transform | 131, 131, 134, 126 | MISS (page @4) → MISS | 49 → 13 | PASS → PASS |
| Django (not in books) | — | — | — | FAIL → **PASS** |
| capital of Australia (not in books) | — | — | — | PASS → **FAIL** |

All other questions are unchanged from Entry 9.

### Is it better than Entry 9?

**Retrieval: yes, clearly.** Two more definitions are found, and Think Python is
now 15/15. Recursion, the longest-running failure in this log, is fixed: the
book's definition is now in a 315-character chunk that ranks first (77.1%),
where at 800 it was diluted by the countdown walkthrough and ranked 16th. The
for loop is found for the first time with deterministic search.

**The cost is small rank drops.** Four questions moved down one or two ranks
(all still hits), because a page now splits into more chunks that compete with
each other. That's why MRR rises only a little (0.699 → 0.712) while hit rate
rises a lot.

**Think Bayes is still 2/5.** Its misses moved much closer (prior distribution
from rank 323 to 11, log transform from 49 to 13), but none entered the top 4.
Chunk size alone won't fix it; this is what reranking is for.

**Answers: up one (25 → 26), but three changes are not about chunking:**
- **CDF failed although retrieval was perfect** (rank 1, 86.8%). The answer is
  correct but takes its wording from the Think Bayes chunk ("maps from values to
  their cumulative probabilities") instead of Think Stats' definition ("maps from
  a value to its percentile rank"), so the keyword check fails. It is the first
  answer since Entry 9 that fails with the right chunk retrieved, caused by the
  other book's chunks at ranks 2 and 4.
- **Bayes's theorem passed without retrieving its definition.** The p.23 chunk
  (diachronic interpretation, rank 3) contains the formula `p(H|D) = …`, and the
  model used it.
- **The refusals swapped.** Django now refuses correctly (its excerpts changed
  slightly), but the capital of Australia is answered: "The capital of Australia
  is Canberra." Its best match is only **53.3%**, the lowest of any question.
  The 1.5B model's refusal depends on small changes in its excerpts, so it
  isn't reliable either way.

**Slot waste got worse.** Smaller chunks mean more neighbours from the same
page: tuple now uses **3 of 4** slots on p.137, and "list as dict key" 3 on
p.130.

**Verdict:** keep 600/120. Next:
1. **Reranking** (fetch 20, a cross-encoder picks 4), for Think Bayes and the
   rank drops.
2. **Removing near-duplicate chunks** from the top 4, which smaller chunks made
   more urgent.
3. **A similarity cutoff around 55%** for an automatic "I couldn't find this in
   the books." It would have caught Australia (53.3%) without affecting any
   answerable question. The margin is thin, though: the weakest answerable
   question's best match is now **61.3%** (Cohen's d), below PyTorch (61.6%)
   and Django (63.4%). So a cutoff can only catch clearly off-topic questions;
   the model still has to refuse the rest.

### Reference questions

Captured with `ask()` right after the evaluation (same index).

#### Q1. "What is a tuple in Python?"

**Answer**

> A tuple in Python is a sequence of values, which can be of any type. It is
> immutable, meaning its elements cannot be changed after creation. Tuples are
> created using parentheses, and a single element is created by including a
> final comma. Tuples can be created using the built-in function `tuple`, and
> they are immutable.

| Rank | Source | Page | Similarity | Distance | Chunk length |
|---|---|---|---|---|---|
| 1 | thinkpython2.pdf | 137 | 82.8% | 0.172 | 316 chars |
| 2 | thinkpython2.pdf | 137 | 81.5% | 0.185 | 509 chars |
| 3 | thinkpython2.pdf | 137 | 81.1% | 0.189 | 589 chars |
| 4 | thinkpython2.pdf | 144 | 78.5% | 0.215 | 396 chars |

**vs Entry 9:** the whole definition ("A tuple is a sequence of values… The
important difference is that tuples are immutable.") is now in one short chunk
at rank 1. But three of the four slots are p.137, so p.142 (tuples as dictionary
keys) dropped out. The answer is accurate (Entry 9's "six elements" slip is
gone), though it says "immutable" twice and presents parentheses as required.
No `[n]` citations.

**Chunk 1: thinkpython2.pdf p.137 (82.8%)** (section 12.1: the full definition)

```text
But in the context of programming, most people say
“too-ple”, which rhymes with “quadruple”.
12.1 Tuples are immutable
A tuple is a sequence of values. The values can be any type, and they are indexed by
integers, so in that respect tuples are a lot like lists. The important difference is that tuples
are immutable.
```

**Chunk 2: thinkpython2.pdf p.137 (81.5%)** (Chapter 12 opening, ends on the definition's first sentence)

```text
Chapter 12
Tuples
This chapter presents one more built-in type, the tuple, and then shows how lists, dictionaries, and tuples work together. I also present a useful feature for variable-length argument
lists, the gather and scatter operators.
One note: there is no consensus on how to pronounce “tuple”. Some people say “tuhple”, which rhymes with “supple”. But in the context of programming, most people say
“too-ple”, which rhymes with “quadruple”.
12.1 Tuples are immutable
A tuple is a sequence of values.
```

**Chunk 3: thinkpython2.pdf p.137 (81.1%)** (immutability, then how to create tuples)

```text
The important difference is that tuples
are immutable.
Syntactically, a tuple is a comma-separated list of values:
>>> t = 'a', 'b', 'c', 'd', 'e'
Although it is not necessary, it is common to enclose tuples in parentheses:
>>> t = ('a', 'b', 'c', 'd', 'e')
To create a tuple with a single element, you have to include a final comma:
>>> t1 = 'a',
>>> type(t1)
<class 'tuple'>
A value in parentheses is not a tuple:
>>> t2 = ('a')
>>> type(t2)
<class 'str'>
Another way to create a tuple is the built-in function tuple. With no argument, it creates
an empty tuple:
>>> t = tuple()
>>> t
()
```

**Chunk 4: thinkpython2.pdf p.144 (78.5%)** (Chapter 12 glossary: tuple definitions)

```text
>>> d = dict(lt)
>>> structshape(d)
'dict of 3 int->str'
If you are having trouble keeping track of your data structures, structshape can help.
12.9 Glossary
tuple: An immutable sequence of elements.
tuple assignment: An assignment with a sequence on the right side and a tuple of variables on the left. The right side is evaluated and then its elements are assigned to the
variables on the left.
```

#### Q2. "What is recursion?"

**Answer**

> Recursion is a process where a function calls itself repeatedly until it
> reaches a base case, which is a condition that stops the recursion. The
> process of executing a recursive function is called recursion.

| Rank | Source | Page | Similarity | Distance | Chunk length |
|---|---|---|---|---|---|
| 1 | thinkpython2.pdf | 65 | 77.1% | 0.229 | 315 chars |
| 2 | thinkpython2.pdf | 77 | 74.5% | 0.255 | 589 chars |
| 3 | thinkpython2.pdf | 66 | 74.3% | 0.257 | 614 chars |
| 4 | thinkpython2.pdf | 79 | 73.9% | 0.261 | 589 chars |

**vs Entry 9:** fixed. The definition chunk is rank 1, and the base-case chunk
(p.66) is back at rank 3. The answer is built entirely from the book: "calls
itself" and "the process of executing… is called recursion" (chunk 1), and
"base case" (chunk 3). It still paraphrases rather than quoting "A function that
calls itself is recursive". No citations.

**Chunk 1: thinkpython2.pdf p.65 (77.1%)** (end of p.65: the book's definition)

```text
And then you’re back in __main__. So, the total output looks like this:
3
2
1
Blastoff!
A function that calls itself is recursive; the process of executing it is called recursion.
As another example, we can write a function that prints a string n times.
def print_n(s, n):
if n <= 0:
return
print(s)
print_n(s, n-1)
```

**Chunk 2: thinkpython2.pdf p.77 (74.5%)** (recursive definitions)

```text
Accordingly, it is known as the Turing
Thesis. For a more complete (and accurate) discussion of the Turing Thesis, I recommend
Michael Sipser’s book Introduction to the Theory of Computation.
To give you an idea of what you can do with the tools you have learned so far, we’ll evaluate a few recursively defined mathematical functions. A recursive definition is similar to
a circular definition, in the sense that the definition contains a reference to the thing being
defined. A truly circular definition is not very useful:
vorpal: An adjective used to describe something that is vorpal.
```

**Chunk 3: thinkpython2.pdf p.66 (74.3%)** (base case, start of infinite recursion)

```text
The bottom of the
stack, where n=0, is called the base case. It does not make a recursive call, so there are no
more frames.
As an exercise, draw a stack diagram for print_n called with s = 'Hello' and n=2. Then
write a function called do_n that takes a function object and a number, n, as arguments, and
that calls the given function n times.
5.10 Infinite recursion
If a recursion never reaches a base case, it goes on making recursive calls forever, and the
program never terminates. This is known as infinite recursion, and it is generally not a
good idea. Here is a minimal program with an infinite recursion:
```

**Chunk 4: thinkpython2.pdf p.79 (73.9%)** (recursive leap of faith)

```text
For example, in Section 6.4, we
wrote a function called is_divisible that determines whether one number is divisible by
another. Once we have convinced ourselves that this function is correct—by examining the
code and testing—we can use the function without looking at the body again.
The same is true of recursive programs. When you get to the recursive call, instead of
following the flow of execution, you should assume that the recursive call works (returns
the correct result) and then ask yourself, “Assuming that I can find the factorial of n − 1,
can I compute the factorial of n?”
```

#### Q3. "How do I build a web application with Django?" (not in the books)

**Answer**

> I couldn't find this in the books.

| Rank | Source | Page | Similarity | Distance | Chunk length |
|---|---|---|---|---|---|
| 1 | thinkbayes.pdf | 7 | 63.4% | 0.366 | 537 chars |
| 2 | thinkpython2.pdf | 33 | 63.3% | 0.367 | 531 chars |
| 3 | thinkbayes.pdf | 8 | 62.4% | 0.376 | 550 chars |
| 4 | thinkstats2.pdf | 8 | 61.3% | 0.387 | 748 chars |

**vs Entry 9:** now the correct fixed reply. The excerpts are still setup
instructions from the prefaces, at almost the same similarity (61.3–63.4%), but
the turtle/"install Python" chunk was replaced by one about script mode. That
small change was enough for the model to refuse, which shows how fragile the
refusal is (Australia flipped the other way in this same run).

**Chunk 1: thinkbayes.pdf p.7 (63.4%)** (preface: Python 3 code, Anaconda)

```text
• If you don't want to use Git at all, you can download the files in a Zip
file using the button in the lower-right corner of the GitHub page.
The code for the first edition of the book works with Python 2. If you are
using Python 3, you might want to use the updated code in https://github.
com/AllenDowney/ThinkBayes2 instead.
I developed this book using Anaconda from Continuum Analytics, which is a
free Python distribution that includes all the packages you'll need to run the
code (and lots more). I found Anaconda easy to install.
```

**Chunk 2: thinkpython2.pdf p.33 (63.3%)** (script mode)

```text
Interactive mode is a good way to get started, but if you are working
with more than a few lines of code, it can be clumsy.
The alternative is to save code in a file called a script and then run the interpreter in script
mode to execute the script. By convention, Python scripts have names that end with .py.
If you know how to create and run a script on your computer, you are ready to go. Otherwise I recommend using PythonAnywhere again. I have posted instructions for running
in script mode at http://tinyurl.com/thinkpython2e.
```

**Chunk 3: thinkbayes.pdf p.8 (62.4%)** (preface: required packages, code style)

```text
If
you have trouble installing them, I recommend using Anaconda or one of the
other Python distributions that include these packages.
Many of the examples in this book use classes and functions defined in
thinkbayes.py. Some of them also use thinkplot.py, which provides wrappers for some of the functions in pyplot, which is part of matplotlib.
0.4 Code style
Experienced Python programmers will notice that the code in this book does
not comply with PEP 8, which is the most common style guide for Python
(http://www.python.org/dev/peps/pep-0008/).
```

**Chunk 4: thinkstats2.pdf p.8 (61.3%)** (preface: GitHub, Anaconda)

```text
After forking, you’ll have your own repository on GitHub
that you can use to keep track of code you write while working on this
book. Then you can clone the repo, which means that you make a copy
of the files on your computer.
• Or you could clone my repository. You don’t need a GitHub account to
do this, but you won’t be able to write your changes back to GitHub.
• If you don’t want to use Git at all, you can download the files in a Zip
file using the button in the lower-right corner of the GitHub page.
All of the code is written to work in both Python 2 and Python 3 with no
translation.
I developed this book using Anaconda from Continuum Analytics, which is a
free Python distribution that includes all the packages you’ll need to run the
```

#### New failures in this run (answers only)

**"What is a cumulative distribution function (CDF)?"**: FAIL with the right chunk at rank 1

> A cumulative distribution function (CDF) is a function that maps from values to
> their cumulative probabilities. It is defined as CDF(x) = p(X ≤ x), where X is
> a random variable representing a value chosen randomly from the distribution.
> This function represents the fraction of the sample that is less than or equal
> to x.

Retrieved: thinkstats2 p.68 (86.8%), thinkbayes p.69 (83.7%), thinkstats2 p.75
(82.5%), thinkbayes p.46 (81.0%). Chunk 1 says "The CDF is the function that maps
from a value to its percentile rank"; the answer uses Think Bayes' wording
instead. Correct, but not the expected book's definition.

**"What is the capital of Australia?"**: FAIL, should have refused

> The capital of Australia is Canberra.

Retrieved: thinkpython2 p.115 (53.3%), thinkstats2 p.78 (51.1%), thinkpython2
p.206 (50.2%), thinkstats2 p.28 (48.6%). None of these mention Australia; the
answer is general knowledge.

---

## Entry 9: 29-question golden set, new baseline (2026-12-24)

### What changed

1. **Golden set: 9 → 29 questions** ([src/eval_data.py](../src/eval_data.py)).

   | Type | Count | Books |
   |---|---|---|
   | `definition` | 19 | 9 Think Python (the old set), 6 Think Stats, 4 Think Bayes |
   | `how-why` | 7 | 6 Think Python, 1 Think Bayes |
   | `unanswerable` | 3 | none: PyTorch, Django, capital of Australia |

   Every expected phrase is the book's exact wording, appears only on its expected
   page, and fits inside one chunk at 800/150 and 600/120. Unanswerable questions
   are skipped for retrieval and pass only if the answer contains "couldn't find"
   / "could not find" (the prompt's fixed reply).
2. **Evaluator** ([src/evaluator.py](../src/evaluator.py)): curly quotes are
   normalized (Cohen’s = Cohen's), keywords may start with punctuation (`'w'`),
   and results are broken down by type and by book.
3. **Overlap fix** ([src/chunker.py](../src/chunker.py)): a chunk's last
   sentence is always repeated in the next chunk if it is at most 2 × overlap
   (300 chars). Boundaries with no overlap: 39% → 13%. Chunks: 1,740 → 1,781.
4. **Search fix** ([src/config.py](../src/config.py),
   [src/vector_store.py](../src/vector_store.py)): `HNSW_SEARCH_EF=100`. With
   Chroma's default of 10, 4–5 of the 29 questions got a different top 4 than
   exact search, and which ones changed on every load. With 100, all 29 match
   exact search on every build.

### Config snapshot

| Setting | Value |
|---|---|
| PDF extraction | `pypdfium2` + page cleanup |
| Chunking | sentence packing, `CHUNK_SIZE=800`, `CHUNK_OVERLAP=150`, per page, overlap fix |
| Chunks indexed | 1,781 |
| Embeddings | `BAAI/bge-small-en-v1.5`, query instruction prefix, normalized |
| Vector store | Chroma, cosine, `HNSW_SEARCH_EF=100`, `TOP_K=4` |
| Generation | Ollama `qwen2.5:1.5b`, `temperature=0`, `seed=42`, Entry 6 prompt |
| Golden set | 29 questions (26 answerable) |

### Results

```
Retrieval — by page:    Hit Rate: 84.62%   MRR: 0.689
           by content: Hit Rate: 80.77%   MRR: 0.699
  content hits by type: definition 15/19, how-why 6/7
  content hits by book: thinkpython2 13/15, thinkstats2 6/6, thinkbayes 2/5
Generation — Answer accuracy: 86.21%
  passed by type: definition 16/19, how-why 7/7, unanswerable 2/3
  passed by book: thinkpython2 14/15, thinkstats2 6/6, thinkbayes 3/5, none 2/3
```

"Def. rank" is where the chunk with the expected phrase ranks overall (exact
search, 1,781 chunks), so misses show how far off they are. Pages from another
book are prefixed.

| Question | Book | Expected p. | Retrieved pages | Content | Def. rank | Answer | Matched |
|---|---|---|---|---|---|---|---|
| variable | Python | 31 | 36, 31, 32, 29 | HIT @2 | 2 | PASS | name, value |
| function | Python | 39 | 47, 39, 49, 40 | HIT @1 | 1 | PASS | sequence, statements |
| recursion | Python | 65 | 77, 85, 79, 77 | **MISS** | 16 | **FAIL** | — |
| for loop | Python | 53 | 206, 113, 88, 86 | **MISS** | 5 | PASS | each |
| while loop | Python | 87 | 88, 88, 87, 86 | HIT @3 | 3 | PASS | condition, repeat |
| string | Python | 93 | 93, 111, 29, 167 | HIT @1 | 1 | PASS | sequence, characters |
| list | Python | 111 | 111, 122, 125, 206 | HIT @1 | 1 | PASS | sequence, values |
| tuple | Python | 137 | 137, 137, 144, 142 | HIT @1 | 1 | PASS | sequence, values, immutable |
| dictionary | Python | 125 | 125, 125, 126, 142 | HIT @1 | 1 | PASS | key, value |
| tuple, one element | Python | 137 | 137, 138, 212, 139 | HIT @1 | 1 | PASS | comma |
| no base case | Python | 66 | 80, 218, 66, 79 | HIT @3 | 3 | PASS | infinite recursion |
| open file for writing | Python | 159 | 159, 160, 165, 105 | HIT @1 | 1 | PASS | 'w' |
| handle an exception | Python | 163 | 163, 129, 129, 218 | HIT @1 | 1 | PASS | try, except |
| list as dict key | Python | 130 | 130, 142, 130, 126 | HIT @1 | 1 | PASS | hashable, mutable |
| characters in a string | Python | 94 | 94, 94, 127, 93 | HIT @1 | 1 | PASS | len |
| variance | Stats | 46 | 46, 50, 46, 124 | HIT @1 | 1 | PASS | squared, deviation |
| Cohen's d | Stats | 47 | 47, 49, python:190, python:160 | HIT @1 | 1 | PASS | difference, standard deviation |
| CDF | Stats | 68 | 68, 75, bayes:69, bayes:46 | HIT @1 | 1 | PASS | percentile |
| correlation | Stats | 116 | 116, 124, 120, 120 | HIT @1 | 1 | PASS | relationship, variables |
| survival analysis | Stats | 215 | 215, 234, 215, 219 | HIT @1 | 1 | PASS | duration |
| interquartile range | Stats | 72 | bayes:137, 72, 76, bayes:155 | HIT @2 | 2 | PASS | spread, percentile |
| Bayes's theorem | Bayes | 22 | 19, 28, 173, 28 | **MISS** | 10 | **FAIL** | — |
| diachronic interpretation | Bayes | 23 | 23, 23, 173, 19 | HIT @1 | 1 | PASS | update, hypothesis, data |
| prior distribution | Bayes | 30 | 57, 149, 55, 57 | **MISS** | **323** | **FAIL** | — |
| joint distribution | Bayes | 118 | 122, 118, 122, 168 | HIT @2 | 2 | PASS | variables, together |
| log transform | Bayes | 130 | 131, 134, 131, 130 | **MISS** (page HIT @4) | 49 | PASS | underflow |
| PyTorch | — | — | — | — | — | PASS | couldn't find |
| Django | — | — | — | — | — | **FAIL** | — (answered from general knowledge) |
| capital of Australia | — | — | — | — | — | PASS | couldn't find |

### What the results show

This is a new baseline, so there is no "better or worse" yet. What it shows:

**1. Retrieval is the bottleneck, not the model.** All 21 questions whose
defining sentence was retrieved got a passing answer. Every failed definition
(recursion, Bayes's theorem, prior distribution) is a retrieval miss. Better
retrieval is what will move the scores.

**2. Think Bayes is the weak book (2/5).** It was never tested before. Its
defining sentences sit in chunks dominated by formulas or code:
- **Bayes's theorem (rank 10):** the chunk is mostly the derivation
  (`p(A|B) = p(A) p(B|A) / p(B)`, "you multiply by the conditional probability…").
- **Prior distribution (rank 323):** the sentence comes right after
  `pmf.Set('Bowl 1', 0.5)` code, in a chunk that starts with how Pmf stores
  values. It is the furthest miss in the set.
- **Log transform (rank 49):** p.130 is split into two chunks. The one with the
  fix ("add up log likelihoods") was retrieved at rank 4; the one with the
  reason ("which is called underflow") was not.

Think Stats is perfect (6/6), all at rank 1 or 2.

**3. The search fix showed the true picture for the original 9.** The for-loop
question hit at rank 4 in Entry 8 but misses now (rank 5). The exact-search
experiment in Entry 8 had already predicted that miss at 800/150, so Entry 8's
hit was approximate-search luck. Results are now repeatable.

**4. Answer accuracy overstates grounding.** Two questions passed without the
right content: the for loop ("each", from general knowledge) and the log
transform ("underflow", although that sentence wasn't retrieved). Content hit
rate is the more honest number.

**5. The model doesn't reliably refuse (2/3).** It refused PyTorch and
Australia, but answered Django with step-by-step commands that appear nowhere in
the books (see Q3 below). Its excerpts were the books' setup instructions
(installing Anaconda, cloning from GitHub), close enough in topic for the model
to improvise despite rule 4.

**6. Top-4 slots are wasted.** Repeated pages: tuple (137 ×2), dictionary
(125 ×2), survival (215 ×2), while loop (88 ×2), diachronic (23 ×2), and more.
Some questions pull in another book: Cohen's d gets two Think Python pages, CDF
two Think Bayes pages, and the interquartile range's rank 1 is from Think Bayes.

**Next:** check `CHUNK_SIZE=600` / `CHUNK_OVERLAP=120` on all 29 questions in
memory, then index it as Entry 10. After that, reranking (fetch 20, a
cross-encoder picks 4), which targets points 2 and 6.

### Reference questions

Captured with `ask()` right after the evaluation (same index).

#### Q1. "What is a tuple in Python?"

**Answer**

> A tuple in Python is an immutable sequence of elements. It is a comma-separated
> list of values, and it is important to note that tuples are immutable, meaning
> their elements cannot be changed after they are created. Tuples can be created
> using parentheses, and a single element can be created by including a final
> comma. For example, `t = ('a', 'b', 'c', 'd', 'e')` creates a tuple with six
> elements. Tuples can be used as keys in dictionaries, and they can be assigned
> to variables using tuple assignment.

| Rank | Source | Page | Similarity | Distance | Chunk length |
|---|---|---|---|---|---|
| 1 | thinkpython2.pdf | 137 | 82.8% | 0.172 | 619 chars |
| 2 | thinkpython2.pdf | 137 | 80.6% | 0.194 | 699 chars |
| 3 | thinkpython2.pdf | 144 | 78.5% | 0.215 | 396 chars |
| 4 | thinkpython2.pdf | 142 | 76.4% | 0.236 | 638 chars |

**vs Entry 8:** chunks 1–3 are the same; chunk 4 changed from p.138 (comparison,
tuple assignment) to p.142 (tuples as dictionary keys). The answer opens with
the glossary's wording, but contains a factual slip: the example tuple has
**five** elements, not six. No `[n]` citations.

**Chunk 1: thinkpython2.pdf p.137 (82.8%)** (Chapter 12 opening, ends on the definition's first sentence)

```text
Chapter 12
Tuples
This chapter presents one more built-in type, the tuple, and then shows how lists, dictionaries, and tuples work together. I also present a useful feature for variable-length argument
lists, the gather and scatter operators.
One note: there is no consensus on how to pronounce “tuple”. Some people say “tuhple”, which rhymes with “supple”. But in the context of programming, most people say
“too-ple”, which rhymes with “quadruple”.
12.1 Tuples are immutable
A tuple is a sequence of values. The values can be any type, and they are indexed by
integers, so in that respect tuples are a lot like lists.
```

**Chunk 2: thinkpython2.pdf p.137 (80.6%)** (overlap sentence, then immutability and creation)

```text
The values can be any type, and they are indexed by
integers, so in that respect tuples are a lot like lists. The important difference is that tuples
are immutable.
Syntactically, a tuple is a comma-separated list of values:
>>> t = 'a', 'b', 'c', 'd', 'e'
Although it is not necessary, it is common to enclose tuples in parentheses:
>>> t = ('a', 'b', 'c', 'd', 'e')
To create a tuple with a single element, you have to include a final comma:
>>> t1 = 'a',
>>> type(t1)
<class 'tuple'>
A value in parentheses is not a tuple:
>>> t2 = ('a')
>>> type(t2)
<class 'str'>
Another way to create a tuple is the built-in function tuple. With no argument, it creates
an empty tuple:
>>> t = tuple()
>>> t
()
```

**Chunk 3: thinkpython2.pdf p.144 (78.5%)** (Chapter 12 glossary: tuple definitions)

```text
>>> d = dict(lt)
>>> structshape(d)
'dict of 3 int->str'
If you are having trouble keeping track of your data structures, structshape can help.
12.9 Glossary
tuple: An immutable sequence of elements.
tuple assignment: An assignment with a sequence on the right side and a tuple of variables on the left. The right side is evaluated and then its elements are assigned to the
variables on the left.
```

**Chunk 4: thinkpython2.pdf p.142 (76.4%)** (tuples as dictionary keys)

```text
It is common to use tuples as keys in dictionaries (primarily because you can’t use lists). For
example, a telephone directory might map from last-name, first-name pairs to telephone
numbers. Assuming that we have defined last, first and number, we could write:
directory[last, first] = number
The expression in brackets is a tuple. We could use tuple assignment to traverse this dictionary.
for last, first in directory:
print(first, last, directory[last,first])
This loop traverses the keys in directory, which are tuples. It assigns the elements of each
tuple to last and first, then prints the name and corresponding telephone number.
```

#### Q2. "What is recursion?"

**Answer**

> Recursion is a method of solving problems where the solution to a problem
> depends on solutions to smaller instances of the same problem. It is similar to
> a circular definition, as the definition of recursion often refers back to
> itself. Recursion is used in programming to break down a problem into smaller
> subproblems, solve each subproblem, and then combine the solutions to the
> subproblems to solve the original problem.

| Rank | Source | Page | Similarity | Distance | Chunk length |
|---|---|---|---|---|---|
| 1 | thinkpython2.pdf | 77 | 77.3% | 0.227 | 483 chars |
| 2 | thinkpython2.pdf | 85 | 73.7% | 0.263 | 580 chars |
| 3 | thinkpython2.pdf | 79 | 72.9% | 0.271 | 351 chars |
| 4 | thinkpython2.pdf | 77 | 72.1% | 0.279 | 777 chars |

**vs Entry 8:** still a miss. The definition chunk (p.65) ranks 16th (68.9%),
behind chunks that are about recursion without defining it. The base-case chunk
(p.66) also dropped out, so the answer has no book content except "similar to a
circular definition" (chunk 1, which is about recursive *definitions* in maths).
The rest is a generic CS definition.

**Chunk 1: thinkpython2.pdf p.77 (77.3%)** (recursive definitions)

```text
A recursive definition is similar to
a circular definition, in the sense that the definition contains a reference to the thing being
defined. A truly circular definition is not very useful:
vorpal: An adjective used to describe something that is vorpal.
If you saw that definition in the dictionary, you might be annoyed. On the other hand,
if you looked up the definition of the factorial function, denoted with the symbol !, you
might get something like this:
0! = 1
n! = n(n − 1)!
```

**Chunk 2: thinkpython2.pdf p.85 (73.7%)** (Chapter 7 opening, mentions recursion in passing)

```text
Chapter 7
Iteration
This chapter is about iteration, which is the ability to run a block of statements repeatedly.
We saw a kind of iteration, using recursion, in Section 5.8. We saw another kind, using a
for loop, in Section 4.2. In this chapter we’ll see yet another kind, using a while statement.
But first I want to say a little more about variable assignment.
7.1 Reassignment
As you may have discovered, it is legal to make more than one assignment to the same
variable. A new assignment makes an existing variable refer to a new value (and stop
referring to the old value).
```

**Chunk 3: thinkpython2.pdf p.79 (72.9%)** (factorial, recursive leap of faith)

```text
The same is true of recursive programs. When you get to the recursive call, instead of
following the flow of execution, you should assume that the recursive call works (returns
the correct result) and then ask yourself, “Assuming that I can find the factorial of n − 1,
can I compute the factorial of n?” It is clear that you can, by multiplying by n.
```

**Chunk 4: thinkpython2.pdf p.77 (72.1%)** (section 6.5 "More recursion", Turing)

```text
As an exercise, write a function is_between(x, y, z) that returns True if x ≤ y ≤ z or
False otherwise.
6.5 More recursion
We have only covered a small subset of Python, but you might be interested to know that
this subset is a complete programming language, which means that anything that can be
computed can be expressed in this language. Any program ever written could be rewritten
using only the language features you have learned so far (actually, you would need a few
commands to control devices like the mouse, disks, etc., but that’s all).
Proving that claim is a nontrivial exercise first accomplished by Alan Turing, one of the
first computer scientists (some would argue that he was a mathematician, but a lot of early
computer scientists started as mathematicians).
```

#### Q3. "How do I build a web application with Django?" (not in the books)

New reference question: it is the one unanswerable question the model fails.

**Answer** (should have been "I couldn't find this in the books.")

> To build a web application with Django, you first need to create a new Django
> project. This can be done by running the command `django-admin startproject
> project_name` in the terminal. After creating the project, you can start a new
> app within the project by running `python manage.py startapp app_name`. This
> will create a new directory for the app. Next, you need to install the
> necessary packages by running `pip install django` and `pip install
> django-admin`. Once the packages are installed, you can start the development
> server by running `python manage.py runserver`. This will start the server on
> `http://127.0.0.1:8000/`. You can then access the application by visiting the
> URL in your web browser.

| Rank | Source | Page | Similarity | Distance | Chunk length |
|---|---|---|---|---|---|
| 1 | thinkbayes.pdf | 7 | 63.0% | 0.370 | 574 chars |
| 2 | thinkpython2.pdf | 51 | 62.2% | 0.378 | 637 chars |
| 3 | thinkbayes.pdf | 7 | 62.1% | 0.379 | 685 chars |
| 4 | thinkstats2.pdf | 8 | 61.9% | 0.381 | 819 chars |

Every sentence comes from general knowledge; none of the excerpts mentions
Django. It is also partly wrong (`django-admin` is not a separate pip package,
and installing comes before `startproject`). The excerpts are all setup
instructions from the books' prefaces (Anaconda, GitHub, installing Python),
which share the "install / run / project" vocabulary. All four score 61.9–63.0%,
just below the weakest answerable question's best match (64.4%), so a
similarity cutoff alone could not catch this one safely.

**Chunk 1: thinkbayes.pdf p.7 (63.0%)** (preface: Python 3 code, Anaconda)

```text
If you are
using Python 3, you might want to use the updated code in https://github.
com/AllenDowney/ThinkBayes2 instead.
I developed this book using Anaconda from Continuum Analytics, which is a
free Python distribution that includes all the packages you'll need to run the
code (and lots more). I found Anaconda easy to install. By default it does a
user-level installation, not system-level, so you don't need administrative privileges. You can download Anaconda from http://continuum.io/downloads.
If you don't want to use Anaconda, you will need the following packages:
```

**Chunk 2: thinkpython2.pdf p.51 (62.2%)** (Chapter 4 opening: turtle module, installing Python)

```text
Chapter 4
Case study: interface design
This chapter presents a case study that demonstrates a process for designing functions that
work together.
It introduces the turtle module, which allows you to create images using turtle graphics.
The turtle module is included in most Python installations, but if you are running Python
using PythonAnywhere, you won’t be able to run the turtle examples (at least you couldn’t
when I wrote this).
If you have already installed Python on your computer, you should be able to run the
examples. Otherwise, now is a good time to install. I have posted instructions at http:
//tinyurl.com/thinkpython2e.
```

**Chunk 3: thinkbayes.pdf p.7 (62.1%)** (preface: forking and cloning the code repository)

```text
After forking, you'll have your own repository on GitHub
that you can use to keep track of code you write while working on this
book. Then you can clone the repo, which means that you copy the files
to your computer.
• Or you could clone my repository. You don't need a GitHub account to
do this, but you won't be able to write your changes back to GitHub.
• If you don't want to use Git at all, you can download the files in a Zip
file using the button in the lower-right corner of the GitHub page.
The code for the first edition of the book works with Python 2. If you are
using Python 3, you might want to use the updated code in https://github.
com/AllenDowney/ThinkBayes2 instead.
```

**Chunk 4: thinkstats2.pdf p.8 (61.9%)** (preface: GitHub, Anaconda)

```text
If you don’t already have a GitHub account, you’ll need to
create one. After forking, you’ll have your own repository on GitHub
that you can use to keep track of code you write while working on this
book. Then you can clone the repo, which means that you make a copy
of the files on your computer.
• Or you could clone my repository. You don’t need a GitHub account to
do this, but you won’t be able to write your changes back to GitHub.
• If you don’t want to use Git at all, you can download the files in a Zip
file using the button in the lower-right corner of the GitHub page.
All of the code is written to work in both Python 2 and Python 3 with no
translation.
I developed this book using Anaconda from Continuum Analytics, which is a
free Python distribution that includes all the packages you'll need to run the
```

---

## Entry 8: Sentence chunking (2026-11-27)

### What changed

Only [src/chunker.py](../src/chunker.py) (`CHUNK_STRATEGY="sentence"`, now the
default). Same cleaned pages, size and overlap as Entry 7.

- Whole sentences are packed into chunks of up to 800 characters; a chunk never
  starts or ends mid-sentence.
- Overlap is the last whole sentence(s) of the previous chunk, up to 150 characters.
- Each page is split into roughly equal chunks, and a short final sentence (<200
  chars) joins the previous chunk instead of standing alone (max chunk 969 chars).
- Chunks are cut from the original text, so line breaks and code are kept.
- Chunks still stay within one page.

| | Entry 7 (fixed) | Entry 8 (sentence) |
|---|---|---|
| Chunks | 1,710 | 1,740 |
| Median length | 799 | 641 |
| Chunks under 200 chars | 55 | 5 (all whole short pages) |
| Chunks starting mid-sentence | 1,096 | 164 (pages that continue the previous page's sentence) |
| Chunks ending mid-sentence | 1,160 | 142 |

### Config snapshot

| Setting | Value |
|---|---|
| PDF extraction | `pypdfium2` + page cleanup |
| Chunking | **sentence packing**, `CHUNK_SIZE=800`, `CHUNK_OVERLAP=150`, per page |
| Chunks indexed | 1,740 |
| Embeddings | `BAAI/bge-small-en-v1.5`, query instruction prefix, normalized |
| Vector store | Chroma, cosine, `TOP_K=4` |
| Generation | Ollama `qwen2.5:1.5b`, `temperature=0`, `seed=42`, Entry 6 prompt |

### Results

```
Retrieval — by page:    Hit Rate: 88.89%   MRR: 0.639
           by content: Hit Rate: 88.89%   MRR: 0.694
Generation — Answer accuracy: 88.89%
```

| Question | Expected p. | Retrieved pages | Page | Content | Answer | Matched | vs Entry 7 (content) |
|---|---|---|---|---|---|---|---|
| variable | 31 | 36, 31, 29, 101 | HIT @2 | HIT @2 | PASS | name, value | ↑ 3 → 2 |
| function | 39 | 47, 39, 49, 40 | HIT @2 | HIT @1 | PASS | sequence, statements | = |
| recursion | 65 | 77, 66, 85, 79 | **MISS** | **MISS** | **FAIL** | — | ↓ 1 → miss |
| for loop | 53 | 206, 207, 113, 53 | **HIT @4** | **HIT @4** | PASS | repeat | ↑ miss → 4 (**first hit ever**) |
| while loop | 87 | 88, 87, 86, 87 | HIT @2 | HIT @2 | PASS | condition, repeat | = |
| string | 93 | 93, 111, 167, 26 | HIT @1 | HIT @1 | PASS | sequence, characters | = |
| list | 111 | 111, 122, 125, 111 | HIT @1 | HIT @1 | PASS | sequence, values | = |
| tuple | 137 | 137, 137, 144, 138 | HIT @1 | HIT @1 | PASS | sequence, values, immutable | = |
| dictionary | 125 | 125, 125, 142, 126 | HIT @1 | HIT @1 | PASS | key, value | = |

### Is it better than Entry 7?

**Scores: no.** Content MRR 0.759 → 0.694, page MRR 0.759 → 0.639, answers
100% → 88.89%. Hit rate is unchanged: one question gained (for loop), one lost
(recursion).

**Why recursion was lost.** The definition is still indexed, but its chunk ranks
**17th** (68.9%, was 1st at 76.8%). In Entry 7, the fixed window happened to cut
p.65 so that the definition sat in a short 327-character chunk. Now it sits
at the end of a 553-character chunk that is mostly the countdown walkthrough
("The countdown that got n=1 returns…"), and that text dominates the chunk's
single embedding. With no definition among its excerpts, the model answered
from general knowledge ("smaller instances… subproblems"), despite rule 4.

**What got better:** chunks are clean and whole. Glossary entries now come in
one piece; for tuple, chunk 3 is now the glossary entry "tuple: An immutable
sequence of elements." (In Entry 7 it was the end of another glossary and the
exercises.) The for-loop question hits for the first time.

**The real lesson: 9 questions are too few to rank chunking strategies.**
Every chunking change moves *which* sentences share an embedding, so a definition
can win or lose by luck of grouping. One question moving is ±11% hit rate and
up to ±0.11 MRR. Entry 7's recursion hit was partly lucky; Entry 8's miss is
partly unlucky.

### Experiment: chunk size and section-heading prefix (retrieval only, not indexed)

To see if this is noise or a trend, all chunkings were embedded in memory and
scored with exact search. The section-heading variant puts the latest
numbered heading (e.g. "5.8 Recursion") in front of each chunk's text before
embedding, carried across pages; the stored text is unchanged.

| Chunking | Chunks | Page HR / MRR | Content HR / MRR | Content rank per question (var, func, rec, for, while, str, list, tuple, dict) |
|---|---|---|---|---|
| fixed 800/150 (Entry 7) | 1,710 | 89% / 0.759 | 89% / 0.759 | 3, 1, 1, –, 2, 1, 1, 1, 1 |
| sentence 800/150 (Entry 8) | 1,740 | 78% / 0.611 | 78% / 0.667 | 2, 1, –, –, 2, 1, 1, 1, 1 |
| sentence 800/150 + heading | 1,740 | **100%** / 0.648 | **100%** / 0.704 | 2, 1, 2, 3, 2, 1, 1, 1, 2 |
| **sentence 600/120** | 2,251 | **100% / 0.722** | **100% / 0.722** | 2, 2, 2, 2, 2, 1, 1, 1, 1 |
| sentence 600/120 + heading | 2,251 | 100% / 0.759 | 100% / 0.676 | 3, 2, 2, 1, 4, 1, 1, 1, 2 |
| sentence 400/100 | 3,314 | 89% / 0.731 | 78% / 0.648 | 1, 3, –, 1, –, 1, 1, 2, 1 |
| sentence 400/100 + heading | 3,314 | 100% / 0.704 | 89% / 0.565 | 1, 2, 3, 2, –, 1, 1, 2, 4 |

Exact search differs slightly from Chroma's approximate (HNSW) index: here
sentence 800 misses the for loop, while the real index found it at rank 4.

- **Sentence 600/120 is the only setup that finds all 9 definitions** with every
  one at rank 1–2. Smaller chunks dilute a definition less.
- 400 is too small: definitions lose the context that makes them match.
- The heading prefix rescues recursion and for loop at 800, but its effect at
  600 is mixed. With 9 questions it can't be judged yet.

**Verdict:** keep sentence chunking (cleaner chunks, and it makes smaller sizes
safe). Next: try `CHUNK_SIZE=600`, `CHUNK_OVERLAP=120` as Entry 9, and grow the
golden set (including Think Stats / Think Bayes questions) before judging
section headings.

### Reference questions

Captured with `ask()` right after the evaluation (same index).

#### Q1. "What is a tuple in Python?"

**Answer**

> A tuple in Python is an immutable sequence of elements, which can be of any
> type. It is represented as a comma-separated list of values enclosed in
> parentheses. Tuples are immutable, meaning their elements cannot be changed
> after they are created. They can be created with no argument using the
> built-in function `tuple`, and single elements can be created by including a
> final comma. Tuple assignment allows swapping the values of two variables by
> creating a new tuple with the elements of the right side and assigning it to
> the left side variables.

| Rank | Source | Page | Similarity | Distance | Chunk length |
|---|---|---|---|---|---|
| 1 | thinkpython2.pdf | 137 | 82.8% | 0.172 | 619 chars |
| 2 | thinkpython2.pdf | 137 | 80.6% | 0.194 | 699 chars |
| 3 | thinkpython2.pdf | 144 | 78.5% | 0.215 | 396 chars |
| 4 | thinkpython2.pdf | 138 | 77.7% | 0.223 | 605 chars |

**vs Entry 7:** every chunk now starts and ends on a sentence. Chunk 3 is now
the glossary entry, and the answer opens with its exact wording ("An immutable
sequence of elements"). Entry 7's misstatement about replacing elements is gone
("their elements cannot be changed"). "Enclosed in parentheses" is presented as
required, though the book says it's optional. No `[n]` citations.

**Chunk 1: thinkpython2.pdf p.137 (82.8%)** (Chapter 12 opening, ends on the definition's first sentence)

```text
Chapter 12
Tuples
This chapter presents one more built-in type, the tuple, and then shows how lists, dictionaries, and tuples work together. I also present a useful feature for variable-length argument
lists, the gather and scatter operators.
One note: there is no consensus on how to pronounce “tuple”. Some people say “tuhple”, which rhymes with “supple”. But in the context of programming, most people say
“too-ple”, which rhymes with “quadruple”.
12.1 Tuples are immutable
A tuple is a sequence of values. The values can be any type, and they are indexed by
integers, so in that respect tuples are a lot like lists.
```

**Chunk 2: thinkpython2.pdf p.137 (80.6%)** (overlap sentence, then immutability and creation)

```text
The values can be any type, and they are indexed by
integers, so in that respect tuples are a lot like lists. The important difference is that tuples
are immutable.
Syntactically, a tuple is a comma-separated list of values:
>>> t = 'a', 'b', 'c', 'd', 'e'
Although it is not necessary, it is common to enclose tuples in parentheses:
>>> t = ('a', 'b', 'c', 'd', 'e')
To create a tuple with a single element, you have to include a final comma:
>>> t1 = 'a',
>>> type(t1)
<class 'tuple'>
A value in parentheses is not a tuple:
>>> t2 = ('a')
>>> type(t2)
<class 'str'>
Another way to create a tuple is the built-in function tuple. With no argument, it creates
an empty tuple:
>>> t = tuple()
>>> t
()
```

**Chunk 3: thinkpython2.pdf p.144 (78.5%)** (Chapter 12 glossary: tuple definitions)

```text
>>> d = dict(lt)
>>> structshape(d)
'dict of 3 int->str'
If you are having trouble keeping track of your data structures, structshape can help.
12.9 Glossary
tuple: An immutable sequence of elements.
tuple assignment: An assignment with a sequence on the right side and a tuple of variables on the left. The right side is evaluated and then its elements are assigned to the
variables on the left.
```

**Chunk 4: thinkpython2.pdf p.138 (77.7%)** (replacing a tuple, comparison, start of tuple assignment)

```text
But you can replace one
tuple with another:
>>> t = ('A',) + t[1:]
>>> t
('A', 'b', 'c', 'd', 'e')
This statement makes a new tuple and then makes t refer to it.
The relational operators work with tuples and other sequences; Python starts by comparing
the first element from each sequence. If they are equal, it goes on to the next elements, and
so on, until it finds elements that differ. Subsequent elements are not considered (even if
they are really big).
>>> (0, 1, 2) < (0, 3, 4)
True
>>> (0, 1, 2000000) < (0, 3, 4)
True
12.2 Tuple assignment
It is often useful to swap the values of two variables.
```

#### Q2. "What is recursion?"

**Answer**

> Recursion is a method of solving problems where the solution to a problem
> depends on solutions to smaller instances of the same problem. It involves
> breaking down a problem into smaller subproblems until the subproblems are
> simple enough to be solved directly. The solution to the original problem is
> then constructed from the solutions to the subproblems. This process is often
> accompanied by a base case, which is a condition that stops the recursion.

| Rank | Source | Page | Similarity | Distance | Chunk length |
|---|---|---|---|---|---|
| 1 | thinkpython2.pdf | 77 | 74.5% | 0.255 | 589 chars |
| 2 | thinkpython2.pdf | 66 | 74.3% | 0.257 | 614 chars |
| 3 | thinkpython2.pdf | 85 | 73.7% | 0.263 | 580 chars |
| 4 | thinkpython2.pdf | 79 | 72.9% | 0.271 | 351 chars |

**vs Entry 7:** the definition chunk (p.65) dropped out of the top 4; it ranks
17th. Its text is shown below for reference. The answer is back to a generic
CS definition, the same failure as Entries 1–4. Only "base case" (chunk 2)
comes from the book.

**Chunk 1: thinkpython2.pdf p.77 (74.5%)** (recursive definitions)

```text
Accordingly, it is known as the Turing
Thesis. For a more complete (and accurate) discussion of the Turing Thesis, I recommend
Michael Sipser’s book Introduction to the Theory of Computation.
To give you an idea of what you can do with the tools you have learned so far, we’ll evaluate a few recursively defined mathematical functions. A recursive definition is similar to
a circular definition, in the sense that the definition contains a reference to the thing being
defined. A truly circular definition is not very useful:
vorpal: An adjective used to describe something that is vorpal.
```

**Chunk 2: thinkpython2.pdf p.66 (74.3%)** (base case, start of infinite recursion)

```text
The bottom of the
stack, where n=0, is called the base case. It does not make a recursive call, so there are no
more frames.
As an exercise, draw a stack diagram for print_n called with s = 'Hello' and n=2. Then
write a function called do_n that takes a function object and a number, n, as arguments, and
that calls the given function n times.
5.10 Infinite recursion
If a recursion never reaches a base case, it goes on making recursive calls forever, and the
program never terminates. This is known as infinite recursion, and it is generally not a
good idea. Here is a minimal program with an infinite recursion:
```

**Chunk 3: thinkpython2.pdf p.85 (73.7%)** (Chapter 7 opening, mentions recursion in passing)

```text
Chapter 7
Iteration
This chapter is about iteration, which is the ability to run a block of statements repeatedly.
We saw a kind of iteration, using recursion, in Section 5.8. We saw another kind, using a
for loop, in Section 4.2. In this chapter we’ll see yet another kind, using a while statement.
But first I want to say a little more about variable assignment.
7.1 Reassignment
As you may have discovered, it is legal to make more than one assignment to the same
variable. A new assignment makes an existing variable refer to a new value (and stop
referring to the old value).
```

**Chunk 4: thinkpython2.pdf p.79 (72.9%)** (factorial, recursive leap of faith)

```text
The same is true of recursive programs. When you get to the recursive call, instead of
following the flow of execution, you should assume that the recursive call works (returns
the correct result) and then ask yourself, “Assuming that I can find the factorial of n − 1,
can I compute the factorial of n?” It is clear that you can, by multiplying by n.
```

**Not retrieved: the definition chunk, p.65, rank 17 (68.9%, 553 chars)**

```text
The execution of countdown begins with n=0, and since n is
not greater than 0, it outputs the word, “Blastoff!” and then
returns.
The countdown that got n=1 returns.
The countdown that got n=2 returns.
The countdown that got n=3 returns.
And then you’re back in __main__. So, the total output looks like this:
3
2
1
Blastoff!
A function that calls itself is recursive; the process of executing it is called recursion.
As another example, we can write a function that prints a string n times.
def print_n(s, n):
if n <= 0:
return
print(s)
print_n(s, n-1)
```

---

## Entry 7: Page cleanup at ingestion (2026-11-27)

### What changed

Only [src/ingest.py](../src/ingest.py). Chunking is still the fixed 800-character
window (run with `CHUNK_STRATEGY=fixed`), so this entry measures cleanup alone.

| Rule | Think Python | Think Stats | Think Bayes |
|---|---|---|---|
| Title and copyright pages (before the PDF's first bookmark) | 4 pages | 4 | 4 |
| Table of contents and index pages | 22 | 18 | 12 |
| Blank or header-only pages | 6 | 7 | 7 |
| Running header stripped from first line ("116 Chapter 12. Tuples") | 190 pages | 219 | 171 |
| **Pages kept** | 212 of 244 | 235 of 264 | 187 of 210 |

- Page numbers are unchanged (they are the PDF's own), so citations and the
  golden set stay valid. All 9 golden phrases are still on their expected pages.
- The Preface is kept; only pages before it are dropped.
- Known gap: one Think Stats page (p.245) keeps its header, because PDFium merged
  it into the first text line.

### Config snapshot

| Setting | Value |
|---|---|
| PDF extraction | `pypdfium2` + **page cleanup** |
| Chunking | fixed window, `CHUNK_SIZE=800`, `CHUNK_OVERLAP=150`, per page |
| Chunks indexed | **1,710** (was 1,912); 0 table-of-contents chunks (was 72) |
| Embeddings | `BAAI/bge-small-en-v1.5`, query instruction prefix, normalized |
| Vector store | Chroma, cosine, `TOP_K=4` |
| Generation | Ollama `qwen2.5:1.5b`, `temperature=0`, `seed=42`, Entry 6 prompt |

### Results

```
Retrieval — by page:    Hit Rate: 88.89%   MRR: 0.759
           by content: Hit Rate: 88.89%   MRR: 0.759
Generation — Answer accuracy: 100.00%
```

| Question | Expected p. | Retrieved pages | Page | Content | Answer | Matched |
|---|---|---|---|---|---|---|
| variable | 31 | 36, 101, 31, 29 | HIT @3 (was @2) | HIT @3 (was @2) | PASS | name, value |
| function | 39 | 39, 47, 41, 40 | HIT @1 | HIT @1 | PASS | sequence, statements |
| recursion | 65 | 65, 66, 86, 77 | HIT @1 | HIT @1 | PASS | calls itself |
| for loop | 53 | 86, 206, 113, 207 | MISS | MISS | PASS | each |
| while loop | 87 | 86, 87, 86, 88 | HIT @2 (was @1) | HIT @2 (was @1) | PASS | condition, repeat |
| string | 93 | 93, 29, 167, 26 | HIT @1 | HIT @1 | PASS | sequence, characters |
| list | 111 | 111, 122, 125, 111 | HIT @1 | HIT @1 | PASS | sequence, values |
| tuple | 137 | 137, 137, 145, 138 | HIT @1 | HIT @1 | PASS | sequence, values, immutable |
| dictionary | 125 | 125, 142, 134, 126 | HIT @1 | HIT @1 | PASS | key, value |

### Is it better than Entry 6?

**What it was for: yes.** The table of contents is gone from results. Recursion
had the TOC page (p.15) at rank 3; that slot now holds real content (p.77,
recursive definitions). The index is 11% smaller, and no chunk starts with a
running header any more.

**MRR: slightly down (0.833 → 0.759), but not because of lost content.** Hit rate
is unchanged and the same 8 questions hit. Two questions moved down one rank:

- **while loop (1 → 2):** removing the header shifted where the fixed windows cut
  p.86. Its last 326 characters ("…Another is the while statement. Here is a
  version of countdown that uses a while statement:") became a short, focused
  chunk that now ranks first (81.4%). It is about `while` but isn't the
  definition, which is on p.87 (80.7%).
- **variable (2 → 3):** the p.101 glossary chunk moved up after its window
  shifted. Rank 1 is still the p.36 glossary chunk, whose first line is
  "variable: A name that refers to a value", which is a correct answer, but the
  golden phrase is on p.31.

Both are artifacts of **where the fixed window happens to cut**, not of what
cleanup removed. The traces below show the problem: chunks start mid-word
("=3 returns.", "n frames have…", "een two functions…", "mputer scientists…").
This is what sentence chunking (Entry 8) addresses.

**Generation: unchanged at 100%.** Answers still rarely include `[n]` citations
(0/2 reference answers).

**Verdict:** keep cleanup. It removes noise the pipeline should never index.
The MRR drop comes from chunk-boundary noise, so measure Entry 8 before tuning
anything else.

### Reference questions

Captured with `ask()` right after the evaluation (same index). Ollama's prompt
cache means wording can differ slightly from the evaluation run; pass/fail does not.

#### Q1. "What is a tuple in Python?"

**Answer**

> A tuple in Python is a sequence of values, which can be of any type. It is
> syntactically a comma-separated list of values, and it is immutable. Tuples are
> created using parentheses, and a single element is created by including a final
> comma. Tuple elements can be replaced with another tuple, and the relational
> operators work with tuples and other sequences. Tuple assignment allows swapping
> the values of two variables by using tuple unpacking.

| Rank | Source | Page | Similarity | Distance | Chunk length |
|---|---|---|---|---|---|
| 1 | thinkpython2.pdf | 137 | 83.9% | 0.161 | 799 chars |
| 2 | thinkpython2.pdf | 137 | 82.1% | 0.179 | 559 chars |
| 3 | thinkpython2.pdf | 145 | 75.9% | 0.241 | 800 chars |
| 4 | thinkpython2.pdf | 138 | 75.4% | 0.246 | 800 chars |

**vs Entry 6:** same top 2 chunks (p.137 had no running header, it's a chapter
opening). Ranks 3 and 4 swapped. The answer is 5 sentences (was 10), all from
the excerpts, but "Tuple elements can be replaced with another tuple" slightly
misstates chunk 4 (you can't modify elements; you can replace the whole tuple).
No `[n]` citations.

**Chunk 1: thinkpython2.pdf p.137 (83.9%)** (Chapter 12 opening, contains the definition)

```text
Chapter 12
Tuples
This chapter presents one more built-in type, the tuple, and then shows how lists, dictionaries, and tuples work together. I also present a useful feature for variable-length argument
lists, the gather and scatter operators.
One note: there is no consensus on how to pronounce “tuple”. Some people say “tuhple”, which rhymes with “supple”. But in the context of programming, most people say
“too-ple”, which rhymes with “quadruple”.
12.1 Tuples are immutable
A tuple is a sequence of values. The values can be any type, and they are indexed by
integers, so in that respect tuples are a lot like lists. The important difference is that tuples
are immutable.
Syntactically, a tuple is a comma-separated list of values:
>>> t = 'a', 'b', 'c', 'd', 'e'
Although it is not necessary, it
```

**Chunk 2: thinkpython2.pdf p.137 (82.1%)** (rest of the same page, overlaps chunk 1)

```text
at tuples
are immutable.
Syntactically, a tuple is a comma-separated list of values:
>>> t = 'a', 'b', 'c', 'd', 'e'
Although it is not necessary, it is common to enclose tuples in parentheses:
>>> t = ('a', 'b', 'c', 'd', 'e')
To create a tuple with a single element, you have to include a final comma:
>>> t1 = 'a',
>>> type(t1)
<class 'tuple'>
A value in parentheses is not a tuple:
>>> t2 = ('a')
>>> type(t2)
<class 'str'>
Another way to create a tuple is the built-in function tuple. With no argument, it creates
an empty tuple:
>>> t = tuple()
>>> t
()
```

**Chunk 3: thinkpython2.pdf p.145 (75.9%)** (Chapter 12 glossary and exercises, header now stripped)

```text
gather: An operation that collects multiple arguments into a tuple.
scatter: An operation that makes a sequence behave like multiple arguments.
zip object: The result of calling a built-in function zip; an object that iterates through a
sequence of tuples.
iterator: An object that can iterate through a sequence, but which does not provide list
operators and methods.
data structure: A collection of related values, often organized in lists, dictionaries, tuples,
etc.
shape error: An error caused because a value has the wrong shape; that is, the wrong type
or size.
12.10 Exercises
Exercise 12.1. Write a function called most_frequent that takes a string and prints the letters in decreasing order of frequency. Find text samples from several different languages and see
how letter frequency varie
```

**Chunk 4: thinkpython2.pdf p.138 (75.4%)** (replacing a tuple, comparison, start of tuple assignment)

```text
n’t modify the elements. But you can replace one
tuple with another:
>>> t = ('A',) + t[1:]
>>> t
('A', 'b', 'c', 'd', 'e')
This statement makes a new tuple and then makes t refer to it.
The relational operators work with tuples and other sequences; Python starts by comparing
the first element from each sequence. If they are equal, it goes on to the next elements, and
so on, until it finds elements that differ. Subsequent elements are not considered (even if
they are really big).
>>> (0, 1, 2) < (0, 3, 4)
True
>>> (0, 1, 2000000) < (0, 3, 4)
True
12.2 Tuple assignment
It is often useful to swap the values of two variables. With conventional assignments, you
have to use a temporary variable. For example, to swap a and b:
>>> temp = a
>>> a = b
>>> b = temp
This solution is cumbersome; tuple
```

#### Q2. "What is recursion?"

**Answer**

> Recursion is a process where a function calls itself repeatedly until a base
> case is reached. The base case is the simplest instance of the problem that
> does not require further recursion. The process of executing a recursive
> function is called recursion.

| Rank | Source | Page | Similarity | Distance | Chunk length |
|---|---|---|---|---|---|
| 1 | thinkpython2.pdf | 65 | 76.8% | 0.232 | 327 chars |
| 2 | thinkpython2.pdf | 66 | 75.0% | 0.250 | 666 chars |
| 3 | thinkpython2.pdf | 86 | 72.8% | 0.272 | 326 chars |
| 4 | thinkpython2.pdf | 77 | 72.4% | 0.276 | 800 chars |

**vs Entry 6:** the table of contents (p.15, rank 3) is gone, replaced by p.77
on recursive definitions. The book's definition is now in a short, focused
chunk 1 (327 chars), and its similarity rose from 75.6% to 76.8%. The answer's
last sentence now echoes the book ("the process of executing … is called
recursion"), but it still doesn't quote "A function that calls itself is
recursive", and "simplest instance of the problem" is still the model's own.
No citations.

**Chunk 1: thinkpython2.pdf p.65 (76.8%)** (end of p.65, contains the book's definition)

```text
=3 returns.
And then you’re back in __main__. So, the total output looks like this:
3
2
1
Blastoff!
A function that calls itself is recursive; the process of executing it is called recursion.
As another example, we can write a function that prints a string n times.
def print_n(s, n):
if n <= 0:
return
print(s)
print_n(s, n-1)
```

**Chunk 2: thinkpython2.pdf p.66 (75.0%)** (base case, start of infinite recursion)

```text
n frames have different values for the parameter n. The bottom of the
stack, where n=0, is called the base case. It does not make a recursive call, so there are no
more frames.
As an exercise, draw a stack diagram for print_n called with s = 'Hello' and n=2. Then
write a function called do_n that takes a function object and a number, n, as arguments, and
that calls the given function n times.
5.10 Infinite recursion
If a recursion never reaches a base case, it goes on making recursive calls forever, and the
program never terminates. This is known as infinite recursion, and it is generally not a
good idea. Here is a minimal program with an infinite recursion:
```

**Chunk 3: thinkpython2.pdf p.86 (72.8%)** (end of p.86, mentions recursion in passing)

```text
een two functions, countdown and print_n, that iterate using recursion.
Because iteration is so common, Python provides language features to make it easier. One
is the for statement we saw in Section 4.2. We’ll get back to that later.
Another is the while statement. Here is a version of countdown that uses a while statement:
```

**Chunk 4: thinkpython2.pdf p.77 (72.4%)** (recursive definitions, replaces the TOC chunk)

```text
mputer scientists (some would argue that he was a mathematician, but a lot of early
computer scientists started as mathematicians). Accordingly, it is known as the Turing
Thesis. For a more complete (and accurate) discussion of the Turing Thesis, I recommend
Michael Sipser’s book Introduction to the Theory of Computation.
To give you an idea of what you can do with the tools you have learned so far, we’ll evaluate a few recursively defined mathematical functions. A recursive definition is similar to
a circular definition, in the sense that the definition contains a reference to the thing being
defined. A truly circular definition is not very useful:
vorpal: An adjective used to describe something that is vorpal.
If you saw that definition in the dictionary, you might be annoyed. On the oth
```

---

## Entry 6: Prompt with numbered excerpts, citations and book wording (2026-11-26)

### What changed

Only [src/generator.py](../src/generator.py). Retrieval, chunks and golden set are
the same as Entry 5.

- Excerpts are numbered `[1]`–`[4]` with source and page. `[n]` = `sources[n-1]`
  in the API response.
- New system prompt with 5 rules: only facts from the excerpts, the book's own
  wording for definitions, cite `[n]` after each sentence, a fixed reply
  ("I couldn't find this in the books.") when the answer isn't there, and 2–5
  sentences.
- The key rules are repeated after the question, because small models follow the
  last instruction best.
- The API response shape is unchanged.

### Results

```
Retrieval — unchanged from Entry 5 (page 88.89% / 0.833, content 88.89% / 0.833)
Generation — Answer accuracy: 100.00%
Citations — answers containing at least one [n]: 1/9
```

| Question | Answer | Matched | Cites | Grounded in the book's wording? |
|---|---|---|---|---|
| variable | "A variable in Python is a name that refers to a value." | name, value | — | **Verbatim** book definition |
| function | "…a named sequence of statements that performs some useful operation…" | sequence, statements | — | Close to verbatim |
| recursion | "…a process where a function calls itself repeatedly until a base case is reached…" | calls itself | — | Partly. "Calls itself" and "base case" come from excerpts [1]/[4]; "simplest instance of the problem" doesn't |
| for loop | "…iterates over a sequence … executes the loop body for each element…" | each | — | General knowledge. Retrieval still misses p.53 |
| while loop | "…repeatedly execute a block of code as long as a specified condition is true… The body of the loop should change the value of one or more variables…" | condition, repeat | — | Mostly. The last sentence is verbatim from p.87 |
| string | "…an ordered collection of characters…" | sequence, characters | **[1]** | Partly. Paraphrases "sequence"; the example is from the book |
| list | "A list in Python is a sequence of values… [10, 20, 30, 40]… 'crunchy frog'…" | sequence, values | — | **Verbatim** definition and examples |
| tuple | "A tuple in Python is a sequence of values. The values can be any type… The important difference is that tuples are immutable…" | sequence, values, immutable | — | **Verbatim**. Too long (10 sentences, limit was 5) |
| dictionary | "…a mapping where each key is associated with a single value… a collection of indices (keys) and values…" | key, value | — | Mostly. Adds a hashtable fact from another excerpt |

### Is it better than the old prompt?

**Grounding: yes, clearly.** Under Entry 5's scoring the old prompt passed 8/9;
the new one passes 9/9. More important than the score, answers now **reuse the
book's sentences**. Variable, list and tuple are almost word for word, and
recursion is no longer a generic CS definition: it uses the book's "calls
itself" and "base case".

**Citations: mostly not.** Only the string answer contains `[1]`. The 1.5B model
follows "use the book's wording" but ignores "cite after each sentence" and
"2–5 sentences" (tuple ran to 10). The prompt's citation rules are correct but
beyond what `qwen2.5:1.5b` reliably follows. The app can't link claims to
sources yet.

**Note:** the 100% is keyword-based. It shows each answer contains the key
concepts; it doesn't check grounding or citations. That's why the citation rate
is logged separately from now on.

**Verdict:** keep the new prompt. Next: measure citations properly and make them
reliable, by trying a larger model (`qwen2.5:3b`/`7b`, or Claude) and/or
structured output that forces a citation list.

### Reference questions

The chunks are **identical to Entry 4** (same index, same retrieval), so see
Entry 4 for their full text. Answers come from the evaluation run.

#### Q1. "What is a tuple in Python?"

> A tuple in Python is a sequence of values. The values can be any type, and they
> are indexed by integers, so in that respect tuples are a lot like lists. The
> important difference is that tuples are immutable. Syntactically, a tuple is a
> comma-separated list of values. Although it is not necessary, it is common to
> enclose tuples in parentheses. To create a tuple with a single element, you have
> to include a final comma. A value in parentheses is not a tuple. The built-in
> function tuple creates an empty tuple with no argument. Tuples are immutable,
> meaning they cannot be modified once created.

| Rank | Source | Page | Similarity |
|---|---|---|---|
| 1 | thinkpython2.pdf | 137 | 83.9% |
| 2 | thinkpython2.pdf | 137 | 82.1% |
| 3 | thinkpython2.pdf | 138 | 78.1% |
| 4 | thinkpython2.pdf | 145 | 76.8% |

**vs Entry 4:** "ordered collection of values" (paraphrase) became the book's
exact "A tuple is a sequence of values… The important difference is that tuples
are immutable". Every sentence traces to chunks 1–2. There are no `[n]`
citations, and it's twice the requested length.

#### Q2. "What is recursion?"

> Recursion is a process where a function calls itself repeatedly until a base
> case is reached. The base case is the simplest instance of the problem that
> does not require further recursion. The process of repeatedly calling the
> function until the base case is reached is called recursion.

| Rank | Source | Page | Similarity |
|---|---|---|---|
| 1 | thinkpython2.pdf | 65 | 75.6% |
| 2 | thinkpython2.pdf | 86 | 74.5% |
| 3 | thinkpython2.pdf | 15 | 72.8% |
| 4 | thinkpython2.pdf | 66 | 72.3% |

**vs Entry 4:** the answer moved from a fully generic definition ("smaller
instances… subproblems… solved directly") to one built from the excerpts:
"calls itself" (chunk 1) and "base case" (chunk 4). It still doesn't quote the
book's sentence "A function that calls itself is recursive", and "simplest
instance of the problem" is the model's own addition. There are no citations.

---

## Entry 5: Golden set fixes + keyword synonym groups (2026-11-26)

### What changed

This entry changes **only the measurement**. Pipeline, index and prompt are the
same as Entry 4.

**Golden set** ([src/eval_data.py](../src/eval_data.py)). Every phrase was
verified as the book's exact wording on its page, in the pypdfium2 text:

| Question | Before | After | Why |
|---|---|---|---|
| recursion | phrase `calls itself` | `a function that calls itself is recursive` | The old phrase also matched the countdown walkthrough (pp.65–66, 162); the new one is the definition |
| for loop | p.52, `for i in range` | **p.53**, `a for statement is also called a loop` | The old phrase was code found in 28 chunks across 3 books; the definition is on p.53 |
| while loop | p.86, `while n > 0` | **p.87**, `flow of execution for a while statement` | The old phrase was on p.87 while the page said 86 |

**Keyword groups:** each keyword is now a group of accepted alternatives, all
taken from the book's own wording. The answer must match every group.

| Question | Before | After |
|---|---|---|
| variable | `name`, `value` | [name] [value] |
| function | `sequence`, `statements` | [sequence / series] [statements] |
| recursion | `calls itself` | [calls itself / call itself / calling itself] |
| for loop | `repeat` | [repeat / loops back / each / every / again] |
| while loop | `repeat` | [condition] [repeat / as long as / until / go back / loops back] (**stricter**: must mention the condition) |
| string | `sequence`, `characters` | [sequence / ordered collection] [characters] |
| list | `sequence`, `values` | [sequence / ordered collection] [values / elements / items] |
| tuple | `sequence`, `values` | [sequence / ordered collection] [values / elements] [immutable] (**stricter**: the book's key difference from lists) |
| dictionary | `list` | [key] [value] (tests the actual definition, not "is like a list") |

**Scoring** ([src/evaluator.py](../src/evaluator.py)):
- The content check lowercases and collapses whitespace on both sides, so a
  phrase that wraps onto a new line in the PDF still matches. The wording must
  still be exact.
- Keywords match at a word start: `each` doesn't match "reach", but `repeat`
  matches "repeatedly".

### Results

```
Retrieval — by page:    Hit Rate: 88.89%   MRR: 0.833
           by content: Hit Rate: 88.89%   MRR: 0.833
Generation — Answer accuracy: 88.89%
```

| Question | Expected p. | Retrieved pages | Page | Content | Answer | Matched |
|---|---|---|---|---|---|---|
| variable | 31 | 36, 31, 101, 41 | HIT @2 | HIT @2 | PASS | name, value |
| function | 39 | 39, 47, 41, 40 | HIT @1 | HIT @1 | PASS | sequence, statements |
| recursion | 65 | 65, 86, 15, 66 | HIT @1 | HIT @1 | **FAIL** | — |
| for loop | **53** | 86, 113, 128, 97 | MISS | MISS | PASS | each |
| while loop | **87** | 87, 86, 86, 88 | HIT @1 | HIT @1 | PASS | condition, repeat |
| string | 93 | 93, 29, 99, 167 | HIT @1 | HIT @1 | PASS | sequence, characters |
| list | 111 | 111, 122, 126, 125 | HIT @1 | HIT @1 | PASS | sequence, values |
| tuple | 137 | 137, 137, 138, 145 | HIT @1 | HIT @1 | PASS | ordered collection, values, immutable |
| dictionary | 125 | 125, 126, 134, 142 | HIT @1 | HIT @1 | PASS | key, value |

### What the new scoring shows

- **Answers: 55.56% → 88.89% with identical answers.** Entry 4's tuple and
  dictionary failures were correct answers rejected by the old keywords. Now
  only **recursion** fails, and it is the real failure: the answer ignores the
  rank-1 definition (see Entry 4).
- **Retrieval:** page MRR rose from 0.778 to 0.833 because the while loop's page
  label is now correct (p.87 at rank 1). The recursion content hit survived the
  stricter phrase, so the definition sentence itself is at rank 1.
- **The for loop is still a real retrieval miss.** p.53 isn't in the top 4, yet
  the answer passes on `each`. This is a known limit of keyword scoring: a
  correct general-knowledge answer passes even when retrieval failed.

This is the baseline the prompt change (Entry 6) is measured against.

---

## Entry 4: PDF extraction → pypdfium2 (2026-11-26)

### What changed

- [src/ingest.py](../src/ingest.py): text extraction now uses **pypdfium2 5.15.2**
  (PDFium, Chrome's PDF engine) instead of **pypdf 5.6.0**. PDFium places word
  gaps from each character's actual position, so words printed in code font keep
  their spaces.
- New text cleanup at ingestion:
  - `\r\n` → `\n`
  - words hyphenated across a line are rejoined (PDFium's U+FFFE marker removed)
  - private-use glyph fragments removed
  - TeX T1 control codes translated: Think Bayes' ligatures (`\x1e` → "ffi",
    `\x1b` → "ff", `\x1c` → "fi", …), quotes, dashes and bullets. These were
    broken with pypdf too: 750 characters on 171 pages ("di\x1ecult" for "difficult").
- `requirements.txt`: `pypdf==5.6.0` → `pypdfium2==5.15.2`. Full re-index run.

### What the extraction change fixed, by example

| Book text | pypdf | pypdfium2 |
|---|---|---|
| p.111 "a list is a sequence of values" | `alistis a sequence of values` | `a list is a sequence of values` |
| p.125 "A dictionary is like a list" | `Adictionaryis like a list` | `A dictionary is like a list` |
| p.86 "7.3 The while statement" | `7.3 Thewhilestatement` | `7.3 The while statement` |
| p.65 "calls itself is recursive" | `calls itself isrecursive` | `calls itself is recursive` |
| Think Bayes "equally difficult" | `equally di\x1ecult` | `equally difficult` |

Golden phrases found in the text of their expected page: **6/9 → 8/9**. The
remaining one is a golden-set mismatch: the while-loop phrase `while n > 0` is
on p.87, not the expected p.86.

### Config snapshot

Same as Entry 3 except:

| Area | Setting |
|---|---|
| Ingestion | **pypdfium2 5.15.2** `get_text_range()`, one record per page (PDF index, 1-based), cleanup as above |
| Index contents | 1,912 chunks: thinkpython2.pdf 750 · thinkstats2.pdf 639 · thinkbayes.pdf 523 (single segment folder `55bc3e73-…`) |

### Results

```
Retrieval — by page:    Hit Rate: 88.89%   MRR: 0.778
           by content: Hit Rate: 88.89%   MRR: 0.833
Generation — Answer accuracy: 55.56%  (identical on 2 back-to-back runs, 9/9 same answer text)
```

| Question | Expected p. | Retrieved pages | Page | Content | Answer | vs Entry 3 (page / content / answer) |
|---|---|---|---|---|---|---|
| What is a variable in Python? | 31 | 36, 31, 101, 41 | HIT @2 | HIT @2 | PASS | same / same / same |
| What is a function in Python? | 39 | 39, 47, 41, 40 | HIT @1 | HIT @1 | PASS | **better** (@3 → @1) / same / same |
| What is recursion? | 65 | 65, 86, 15, 66 | HIT @1 | HIT @1 | FAIL | **fixed** / **fixed** / **worse** |
| What does a for loop do in Python? | 52 | 86, 113, 128, 97 | MISS | MISS | FAIL | same / same / same |
| What does a while loop do in Python? | 86 | 87, 86, 86, 88 | HIT @2 | HIT @1 | PASS | worse (@1 → @2) / **fixed** / **better** |
| What is a string in Python? | 93 | 93, 29, 99, 167 | HIT @1 | HIT @1 | PASS | same / same / same |
| What is a list in Python? | 111 | 111, 122, 126, 125 | HIT @1 | HIT @1 | PASS | same / **fixed** / same |
| What is a tuple in Python? | 137 | 137, 137, 138, 145 | HIT @1 | HIT @1 | FAIL | same / same / same |
| What is a dictionary in Python? | 125 | 125, 126, 134, 142 | HIT @1 | HIT @1 | FAIL | same / **fixed** / **worse** |

### Is it better than pypdf?

**Retrieval: yes, by a lot.** Content Hit Rate doubled (44.4% → 88.9%) and content
MRR more than doubled (0.389 → 0.833). It's partly a measurement fix and partly a
real improvement:

- **Measurement fix:** list and dictionary were impossible before, because their
  phrases didn't exist in any chunk ("alistis", "Adictionaryis"). They now hit at
  rank 1.
- **Real improvement:** recursion moved from MISS to **rank 1**. The chunk with the
  book's own definition ("A function that calls itself is recursive") is now
  retrieved first, because the embedding sees "is recursive" instead of
  "isrecursive". Function improved from rank 3 to rank 1.
- Only the for loop is still missed on both checks, and its expected phrase
  (`for i in range`) is weak (see Entry 3).

**Answer accuracy: down from 66.67% to 55.56%, but not because answers got
worse.** Generation is deterministic, so the changed context caused these
differences, not luck. Of the 4 failures:

| Question | Answer (abridged) | Verdict |
|---|---|---|
| recursion | "…a method of solving problems where the solution … depends on solutions to smaller instances of the same problem…" | **Real failure: ungrounded.** The book's definition is in chunk 1 at rank 1, and the model ignores it and answers from its own training |
| for loop | "…iterates over a sequence … perform an action on each element…" | Correct in general, but retrieval missed p.52 and the answer never says `repeat` |
| tuple | "…an **ordered collection** of values…" | Correct, but paraphrases the book's "sequence of values" |
| dictionary | "…a collection of key-value pairs … map keys to values…" | Correct. The keyword `list` (from "like a list") is a weak test for a dictionary definition |

So better retrieval made the generation score look worse. Two failures are correct
answers rejected by the keyword check, and the one real failure (recursion) is
the 1.5B model not following the "answer only from context" instruction, even
when the right sentence is ranked first.

**Verdict:** keep pypdfium2. With retrieval at 89%, **generation is now the
bottleneck**, both the model and how it's scored.

### Note on determinism

Two full `evaluate` runs gave identical answers (9/9). But asking the same
question in a *different order* of calls can change the wording slightly (seen on
the tuple question below), because Ollama reuses its prompt cache between
requests. Pass/fail was the same either way. For comparable scores, always use
the full `python main.py evaluate` run.

### Reference questions (with full chunks)

All answers and chunks below come from one `ask()` call per question.

#### Q1. "What is a tuple in Python?"

**Answer**

> A tuple in Python is an ordered collection of values, which can be of any type.
> It is created by enclosing the values in parentheses or by using the built-in
> function `tuple`. Tuples are immutable, meaning their elements cannot be
> changed after they are created. They can be created with a single element by
> adding a trailing comma. Tuples are often used to group related values together
> and can be used in place of lists for certain operations.

| Rank | Source | Page | Similarity | Distance | Chunk length |
|---|---|---|---|---|---|
| 1 | thinkpython2.pdf | 137 | 83.9% | 0.161 | 799 chars |
| 2 | thinkpython2.pdf | 137 | 82.1% | 0.179 | 559 chars |
| 3 | thinkpython2.pdf | 138 | 78.1% | 0.219 | 800 chars |
| 4 | thinkpython2.pdf | 145 | 76.8% | 0.232 | 800 chars |

**Chunk 1: thinkpython2.pdf p.137 (83.9%)** (Chapter 12 opening, contains the definition)

```text
Chapter 12
Tuples
This chapter presents one more built-in type, the tuple, and then shows how lists, dictionaries, and tuples work together. I also present a useful feature for variable-length argument
lists, the gather and scatter operators.
One note: there is no consensus on how to pronounce “tuple”. Some people say “tuhple”, which rhymes with “supple”. But in the context of programming, most people say
“too-ple”, which rhymes with “quadruple”.
12.1 Tuples are immutable
A tuple is a sequence of values. The values can be any type, and they are indexed by
integers, so in that respect tuples are a lot like lists. The important difference is that tuples
are immutable.
Syntactically, a tuple is a comma-separated list of values:
>>> t = 'a', 'b', 'c', 'd', 'e'
Although it is not necessary, it
```

**Chunk 2: thinkpython2.pdf p.137 (82.1%)** (rest of the same page, overlaps chunk 1)

```text
at tuples
are immutable.
Syntactically, a tuple is a comma-separated list of values:
>>> t = 'a', 'b', 'c', 'd', 'e'
Although it is not necessary, it is common to enclose tuples in parentheses:
>>> t = ('a', 'b', 'c', 'd', 'e')
To create a tuple with a single element, you have to include a final comma:
>>> t1 = 'a',
>>> type(t1)
<class 'tuple'>
A value in parentheses is not a tuple:
>>> t2 = ('a')
>>> type(t2)
<class 'str'>
Another way to create a tuple is the built-in function tuple. With no argument, it creates
an empty tuple:
>>> t = tuple()
>>> t
()
```

**Chunk 3: thinkpython2.pdf p.138 (78.1%)** (tuple() from a sequence, indexing, immutability)

```text
116 Chapter 12. Tuples
If the argument is a sequence (string, list or tuple), the result is a tuple with the elements of
the sequence:
>>> t = tuple('lupins')
>>> t
('l', 'u', 'p', 'i', 'n', 's')
Because tuple is the name of a built-in function, you should avoid using it as a variable
name.
Most list operators also work on tuples. The bracket operator indexes an element:
>>> t = ('a', 'b', 'c', 'd', 'e')
>>> t[0]
'a'
And the slice operator selects a range of elements.
>>> t[1:3]
('b', 'c')
But if you try to modify one of the elements of the tuple, you get an error:
>>> t[0] = 'A'
TypeError: object doesn't support item assignment
Because tuples are immutable, you can’t modify the elements. But you can replace one
tuple with another:
>>> t = ('A',) + t[1:]
>>> t
('A', 'b', 'c', 'd', 'e')
Thi
```

**Chunk 4: thinkpython2.pdf p.145 (76.8%)** (Chapter 12 glossary and exercises)

```text
12.10. Exercises 123
gather: An operation that collects multiple arguments into a tuple.
scatter: An operation that makes a sequence behave like multiple arguments.
zip object: The result of calling a built-in function zip; an object that iterates through a
sequence of tuples.
iterator: An object that can iterate through a sequence, but which does not provide list
operators and methods.
data structure: A collection of related values, often organized in lists, dictionaries, tuples,
etc.
shape error: An error caused because a value has the wrong shape; that is, the wrong type
or size.
12.10 Exercises
Exercise 12.1. Write a function called most_frequent that takes a string and prints the letters in decreasing order of frequency. Find text samples from several different languages and see
how l
```

**Q1 vs Entry 2:** the code is now readable (`t = 'a', 'b', 'c'` instead of
`t ='a','b','c'`, `<class 'tuple'>` instead of `<class'tuple'>`), and
"dictionar-ies" and "tuh-ple" are rejoined. Chunk 3 (p.138: indexing,
slicing, immutability error) replaced the debugging chunk from p.144, a more
useful context. The answer is now fuller and correct (single-element comma,
`tuple()`, immutability). Every fact in it is in the chunks except "ordered
collection", its paraphrase of "sequence".

#### Q2. "What is recursion?"

**Answer**

> Recursion is a method of solving problems where the solution to a problem
> depends on solutions to smaller instances of the same problem. It involves
> breaking down a problem into smaller subproblems until the subproblems are
> simple enough to be solved directly. The process of solving the subproblems is
> called recursion.

| Rank | Source | Page | Similarity | Distance | Chunk length |
|---|---|---|---|---|---|
| 1 | thinkpython2.pdf | 65 | 75.6% | 0.244 | 345 chars |
| 2 | thinkpython2.pdf | 86 | 74.5% | 0.255 | 350 chars |
| 3 | thinkpython2.pdf | 15 | 72.8% | 0.272 | 799 chars |
| 4 | thinkpython2.pdf | 66 | 72.3% | 0.277 | 707 chars |

**Chunk 1: thinkpython2.pdf p.65 (75.6%)** (the book's definition of recursion)

```text
untdown that got n=3 returns.
And then you’re back in __main__. So, the total output looks like this:
3
2
1
Blastoff!
A function that calls itself is recursive; the process of executing it is called recursion.
As another example, we can write a function that prints a string n times.
def print_n(s, n):
if n <= 0:
return
print(s)
print_n(s, n-1)
```

**Chunk 2: thinkpython2.pdf p.86 (74.5%)** (Chapter 7 intro, mentions recursion in passing)

```text
ation.
We have already seen two functions, countdown and print_n, that iterate using recursion.
Because iteration is so common, Python provides language features to make it easier. One
is the for statement we saw in Section 4.2. We’ll get back to that later.
Another is the while statement. Here is a version of countdown that uses a while statement:
```

**Chunk 3: thinkpython2.pdf p.15 (72.8%)** (table of contents)

```text
. . . . . . . . . . . 42
5.8 Recursion . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 43
5.9 Stack diagrams for recursive functions . . . . . . . . . . . . . . . . . . . . . 44
5.10 Infinite recursion . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 44
5.11 Keyboard input . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 45
5.12 Debugging . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 46
5.13 Glossary . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 47
5.14 Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 47
6 Fruitful functions 51
6.1 Return values . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 51
6.2 Incremental
```

**Chunk 4: thinkpython2.pdf p.66 (72.3%)** (base case, start of infinite recursion)

```text
ss any arguments to it.
The four countdown frames have different values for the parameter n. The bottom of the
stack, where n=0, is called the base case. It does not make a recursive call, so there are no
more frames.
As an exercise, draw a stack diagram for print_n called with s = 'Hello' and n=2. Then
write a function called do_n that takes a function object and a number, n, as arguments, and
that calls the given function n times.
5.10 Infinite recursion
If a recursion never reaches a base case, it goes on making recursive calls forever, and the
program never terminates. This is known as infinite recursion, and it is generally not a
good idea. Here is a minimal program with an infinite recursion:
```

**Q2 vs Entry 2:** retrieval is fixed. The defining sentence "A function that
calls itself is recursive; the process of executing it is called recursion" is
now **rank 1** (it wasn't in the top 4 before), and chunk 4 adds the base case.
**The answer is still ungrounded.** Every sentence of it is a general textbook
definition from the model's training: "smaller instances", "subproblems" and
"solved directly" appear in no chunk. The context now holds everything needed for
a correct, book-grounded answer, so this is purely a generation problem. The
table of contents (chunk 3) still takes a slot.

### Observations

- Retrieval went from the weakest stage to the strongest. Both hit rates are at
  89%, and the only miss (for loop) has a weak golden phrase.
- **Generation is now the bottleneck.** The keyword check rejects 2 correct
  answers (tuple, dictionary), and the model ignores a rank-1 definition
  (recursion).
- Next steps, in order:
  1. Fix the golden set: phrases for recursion, for loop and while (page/phrase
     mismatch), and accept synonyms for answer keywords (`sequence` OR `ordered
     collection`, `repeat` OR `as long as`).
  2. Tighten the prompt: number the chunks, require a citation per claim, and say
     to use the book's own wording for definitions.
  3. Try a larger local model (`qwen2.5:3b` / `7b`) or Claude, logging each as its
     own entry.
  4. Drop table-of-contents chunks and duplicate pages from the top 4.

---

## Entry 3: Deterministic generation (2026-11-25)

### What changed

- Ollama requests now send `options: {temperature: 0, seed: 42}`
  (`OLLAMA_TEMPERATURE` / `OLLAMA_SEED` in config). Retrieval is unchanged from Entry 2.

### Why this makes scores comparable

An LLM writes its answer one token at a time. At each step it computes a
probability for every possible next token, then **samples** one:

- **Temperature** controls how random that pick is. Above 0, a lower-probability
  token is sometimes chosen ("a sequence of *values*" one run, "*elements*" the
  next), and once one word differs, every later word can differ too. At **0** it
  always takes the most likely token (greedy decoding).
- **Seed** fixes the random number generator behind any sampling that's left, so
  even that is repeated exactly.

With both fixed, **the same prompt gives the same answer**. The prompt is the
question plus the retrieved chunks, so when the answer score changes between two
entries, the cause must be something you changed (chunks, prompt or model), not
luck. Before this, Entry 2 scored 55.56% and then 66.67% on an identical index,
which was larger than the effects we were trying to measure.

Limits: this is repeatable on **this machine with this Ollama version and model
digest**. Upgrading Ollama, changing hardware, or re-pulling the model can shift
answers, so log those as changes. Temperature 0 also doesn't make answers
*correct*, only consistent.

### Results

```
Retrieval — by page:    Hit Rate: 77.78%   MRR: 0.648
           by content: Hit Rate: 44.44%   MRR: 0.389
Generation — Answer accuracy: 66.67%  (identical on 2 back-to-back runs)
```

Verified: 2 full `evaluate` runs gave the same pass/fail per question
(P P P F F P P F P), and asking each of the 9 questions twice gave **9/9
identical answer texts**.

| Question | Answer | Why it fails |
|---|---|---|
| What does a for loop do in Python? | FAIL | Retrieval miss. The answer comes from the model's own knowledge (mentions `i`/`j`/`k` and `set`, and says `continue` "exits early", which is wrong) |
| What does a while loop do in Python? | FAIL | Correct ("continues to execute … as long as a condition is true") but doesn't use the word `repeat`: a keyword false negative |
| What is a tuple in Python? | FAIL | Says "sequence of elements" (from the book's glossary), not `values`: a keyword false negative |

**66.67% is the new baseline to beat.** Two of the three failures are the keyword
check being too strict, not wrong answers. The for-loop failure is a real one
caused by retrieval.

---

## Entry 2: Embedding model → BGE small (2026-11-25)

### What changed

- `EMBEDDING_MODEL`: `all-MiniLM-L6-v2` → `BAAI/bge-small-en-v1.5` (same 384 dims).
- Questions are embedded with BGE's query prefix (`QUERY_INSTRUCTION` =
  "Represent this sentence for searching relevant passages: "). Chunks are embedded
  without it.
- Embeddings use `normalize_embeddings=True`.
- `python main.py index` now deletes stale `storage/<uuid>/` folders. After the
  re-index, `storage/` holds one segment folder (`bbb3b4f8-…`) instead of 8.
  `chroma.sqlite3` grew from 41 MB to 55 MB, because SQLite doesn't reclaim
  deleted space.

### Config snapshot

Same as Entry 1 except:

| Area | Setting |
|---|---|
| Embedding model | `BAAI/bge-small-en-v1.5` (384-dim, normalized), query instruction prefix on questions |
| Index contents | 1,921 chunks (unchanged): thinkpython2.pdf 742 · thinkstats2.pdf 636 · thinkbayes.pdf 543 |

### Results

```
Retrieval — by page:    Hit Rate: 77.78%   MRR: 0.648
           by content: Hit Rate: 44.44%   MRR: 0.389
Generation — Answer accuracy: 55.56% (run 1), 66.67% (run 2)
```

| Question | Expected p. | Retrieved pages | Page | Content | Answer run 1 | Answer run 2 | vs Entry 1 (page / content) |
|---|---|---|---|---|---|---|---|
| What is a variable in Python? | 31 | 36, 31, 101, 29 | HIT @2 | HIT @2 | PASS | PASS | better (@4 → @2) / better |
| What is a function in Python? | 39 | 47, 40, 39, 48 | HIT @3 | HIT @1 | PASS | PASS | worse (@1 → @3) / same |
| What is recursion? | 65 | 86, 66, 15, 67 | MISS | MISS | FAIL | PASS | same / same |
| What does a for loop do in Python? | 52 | 87, 206, 86, 206 | MISS | MISS | FAIL | FAIL | same / same |
| What does a while loop do in Python? | 86 | 86, 87, 88, 88 | HIT @1 | MISS | FAIL | PASS | **fixed** / **lost** (was @1) |
| What is a string in Python? | 93 | 93, 29, 99, 111 | HIT @1 | HIT @1 | PASS | PASS | **fixed** / **fixed** |
| What is a list in Python? | 111 | 111, 122, 125, 101 | HIT @1 | MISS | PASS | PASS | same / same |
| What is a tuple in Python? | 137 | 137, 137, 145, 144 | HIT @1 | HIT @1 | FAIL | FAIL | same / better (@2 → @1) |
| What is a dictionary in Python? | 125 | 125, 134, 101, 208 | HIT @1 | MISS | PASS | FAIL | same / same |

### Is it better than MiniLM?

**Retrieval: yes, clearly.** Page Hit Rate rose from 55.6% to 77.8% (+2 questions)
and page MRR from 0.472 to 0.648. Content Hit Rate is flat at 44.4%, but content
MRR rose from 0.306 to 0.389, because correct chunks now rank higher. Similarity
scores are also more confident (top tuple chunk: 72.4% → 82.3%). The "string"
question went from a full miss to rank 1 on both checks. One regression: "while
loop" now finds the right page but not the chunk with the defining sentence.

**Answer accuracy: no measurable change; the drop is noise.** The two runs on the
same index scored 55.56% and 66.67%, with different questions failing each time
(recursion FAIL→PASS, while loop FAIL→PASS, dictionary PASS→FAIL). Entry 1 was a
single run, and the README already records 67–89% for it. The 1.5B model's
randomness hides any retrieval effect. Generation needs to be made deterministic
(temperature 0 and a fixed seed) before its scores can be compared between entries.
Some failures are also keyword false negatives: the tuple answer says "sequence
of **elements**", copied from the book's own glossary, and so misses `values`.

**Verdict:** keep BGE. It's a real retrieval improvement at no extra cost.

### Reference questions (with full chunks)

All answers and chunks below come from one `ask()` call per question.

#### Q1. "What is a tuple in Python?"

**Answer**

> A tuple in Python is an immutable sequence of elements. It is a sequence of
> elements enclosed in parentheses and is a built-in type that is similar to lists
> but is immutable. Tuples can hold elements of different types and are indexed by
> integers.

| Rank | Source | Page | Similarity | Distance | Chunk length |
|---|---|---|---|---|---|
| 1 | thinkpython2.pdf | 137 | 82.3% | 0.177 | 800 chars |
| 2 | thinkpython2.pdf | 137 | 81.1% | 0.189 | 551 chars |
| 3 | thinkpython2.pdf | 145 | 76.6% | 0.234 | 800 chars |
| 4 | thinkpython2.pdf | 144 | 74.4% | 0.256 | 655 chars |

**Chunk 1: thinkpython2.pdf p.137 (82.3%)** (Chapter 12 opening, contains the definition)

```text
Chapter 12
T uples
This chapter presents one more built-in type, the tuple, and then shows how lists, dictionar-
ies, and tuples work together. I also present a useful feature for variable-length argument
lists, the gather and scatter operators.
One note: there is no consensus on how to pronounce “tuple”. Some people say “tuh-
ple”, which rhymes with “supple”. But in the context of programming, most people say
“too-ple”, which rhymes with “quadruple”.
12.1 T uples are immutable
A tuple is a sequence of values. The values can be any type, and they are indexed by
integers, so in that respect tuples are a lot like lists. The important difference is that tuples
are immutable.
Syntactically, a tuple is a comma-separated list of values:
>>> t ='a','b','c','d','e'
Although it is not necessary, it
```

**Chunk 2: thinkpython2.pdf p.137 (81.1%)** (rest of the same page, overlaps chunk 1)

```text
is that tuples
are immutable.
Syntactically, a tuple is a comma-separated list of values:
>>> t ='a','b','c','d','e'
Although it is not necessary, it is common to enclose tuples in parentheses:
>>> t = ('a','b','c','d','e')
To create a tuple with a single element, you have to include a final comma:
>>> t1 ='a',
>>> type(t1)
<class'tuple'>
A value in parentheses is not a tuple:
>>> t2 = ('a')
>>> type(t2)
<class'str'>
Another way to create a tuple is the built-in functiontuple. With no argument, it creates
an empty tuple:
>>> t = tuple()
>>> t
()
```

**Chunk 3: thinkpython2.pdf p.145 (76.6%)** (Chapter 12 glossary and exercises)

```text
12.10. Exercises 123
gather:An operation that collects multiple arguments into a tuple.
scatter:An operation that makes a sequence behave like multiple arguments.
zip object:The result of calling a built-in functionzip; an object that iterates through a
sequence of tuples.
iterator:An object that can iterate through a sequence, but which does not provide list
operators and methods.
data structure:A collection of related values, often organized in lists, dictionaries, tuples,
etc.
shape error:An error caused because a value has the wrong shape; that is, the wrong type
or size.
12.10 Exercises
Exercise 12.1.Write a function calledmost_frequentthat takes a string and prints the let-
ters in decreasing order of frequency. Find text samples from several different languages and see
how letter fr
```

**Chunk 4: thinkpython2.pdf p.144 (74.4%)** (debugging section + glossary start)

```text
8], 9]
>>> structshape(t3)
'list of (3 int, float, 2 str, 2 list of int, int)'
Here’s a list of tuples:
>>> s ='abc'
>>> lt = list(zip(t, s))
>>> structshape(lt)
'list of 3 tuple of (int, str)'
And here’s a dictionary with 3 items that map integers to strings.
>>> d = dict(lt)
>>> structshape(d)
'dict of 3 int->str'
If you are having trouble keeping track of your data structures,structshapecan help.
12.9 Glossary
tuple:An immutable sequence of elements.
tuple assignment:An assignment with a sequence on the right side and a tuple of vari-
ables on the left. The right side is evaluated and then its elements are assigned to the
variables on the left.
```

**Q1 vs Entry 1:** all 4 chunks are still on topic, with higher similarity
(82.3% vs 72.4% at the top). Chunk 4 now brings in the glossary line "tuple: An
immutable sequence of elements", which the answer copies. That's grounded, but it
fails the `values` keyword. Chunks 1 and 2 overlap heavily, so one slot is partly
wasted.

#### Q2. "What is recursion?"

**Answer**

> Recursion is a method of solving a problem where the solution to the problem
> depends on solutions to smaller instances of the same problem.

| Rank | Source | Page | Similarity | Distance | Chunk length |
|---|---|---|---|---|---|
| 1 | thinkpython2.pdf | 86 | 74.3% | 0.257 | 323 chars |
| 2 | thinkpython2.pdf | 66 | 73.0% | 0.270 | 670 chars |
| 3 | thinkpython2.pdf | 15 | 72.8% | 0.272 | 799 chars |
| 4 | thinkpython2.pdf | 67 | 72.5% | 0.275 | 800 chars |

**Chunk 1: thinkpython2.pdf p.86 (74.3%)** (Chapter 7 intro, mentions recursion in passing)

```text
lready seen two functions,countdownandprint_n, that iterate using recursion.
Because iteration is so common, Python provides language features to make it easier. One
is theforstatement we saw in Section 4.2. We’ll get back to that later.
Another is thewhilestatement. Here is a version ofcountdownthat uses awhilestatement:
```

**Chunk 2: thinkpython2.pdf p.66 (73.0%)** (base case, start of infinite recursion)

```text
it.
The fourcountdownframes have different values for the parametern. The bottom of the
stack, wheren=0, is called thebase case. It does not make a recursive call, so there are no
more frames.
As an exercise, draw a stack diagram forprint_ncalled withs ='Hello'andn=2. Then
write a function calleddo_nthat takes a function object and a number,n, as arguments, and
that calls the given functionntimes.
5.10 Infinite recursion
If a recursion never reaches a base case, it goes on making recursive calls forever, and the
program never terminates. This is known asinfinite recursion, and it is generally not a
good idea. Here is a minimal program with an infinite recursion:
```

**Chunk 3: thinkpython2.pdf p.15 (72.8%)** (table of contents)

```text
. . . . . . . . . . . 42
5.8 Recursion . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 43
5.9 Stack diagrams for recursive functions . . . . . . . . . . . . . . . . . . . . . 44
5.10 Infinite recursion . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 44
5.11 Keyboard input . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 45
5.12 Debugging . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 46
5.13 Glossary . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 47
5.14 Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 47
6 Fruitful functions 51
6.1 Return values . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 51
6.2 Incremental
```

**Chunk 4: thinkpython2.pdf p.67 (72.5%)** (infinite recursion section, same chunk as Entry 1)

```text
5.11. Keyboard input 45
def recurse():
recurse()
In most programming environments, a program with infinite recursion does not really run
forever. Python reports an error message when the maximum recursion depth is reached:
File "<stdin>", line 2, in recurse
File "<stdin>", line 2, in recurse
File "<stdin>", line 2, in recurse
.
.
.
File "<stdin>", line 2, in recurse
RuntimeError: Maximum recursion depth exceeded
This traceback is a little bigger than the one we saw in the previous chapter. When the error
occurs, there are 1000recurseframes on the stack!
If you encounter an infinite recursion by accident, review your function to confirm that
there is a base case that does not make a recursive call. And if there is a base case, check
whether you are guaranteed to reach it.
5.11 Keyboard inpu
```

**Q2 vs Entry 1:** this question got **worse** for grounding.

- The 40-char footer chunk is gone (good). But the glossary chunk from p.69, the
  only chunk in Entry 1 that *defined* recursion, also dropped out of the top 4,
  and the **table of contents** (p.15) took its place.
- The defining page (p.65) is still missed. All four scores are within 2 points
  of each other (72.5–74.3%), so the embedding can't tell "mentions recursion"
  apart from "defines recursion".
- **The answer isn't grounded in any chunk.** "Smaller instances of the same
  problem" is a textbook definition from the model's own training, not from
  Think Python. The prompt says to answer only from context, and the 1.5B model
  ignores that.

### Observations

- Better embeddings fixed the *ranking* problems (string, variable, while-loop
  page) but not the *chunk quality* problems: the table of contents, glossary
  fragments, overlapping duplicates (137 ×2, 206 ×2, 88 ×2) and mid-word cuts all
  still take up slots.
- Most likely next wins, in order:
  1. Make generation deterministic (Ollama `temperature: 0`, fixed `seed`), so
     answer accuracy can be compared between entries.
  2. Ingestion cleanup: skip front matter and table-of-contents pages, strip
     running headers and footers, and drop chunks under ~100 chars.
  3. Remove duplicate pages from the top-k (or retrieve 10 and keep the best chunk
     per page).
  4. Cross-encoder re-ranking, to separate "defines X" from "mentions X".

---

## Entry 1: Baseline (2026-11-25)

### Config snapshot

| Area | Setting |
|---|---|
| Commit | `865bb38` |
| Python / key libs | Python 3.12.15 · chromadb 0.5.23 · sentence-transformers 3.3.1 · pypdf 5.6.0 · anthropic 0.40.0 · fastapi 0.143.5 |
| Ingestion | pypdf `extract_text()`, one record per page, page = PDF index (1-based), **not** the printed page label |
| Chunking | Fixed 800-char sliding window, 150-char overlap, per page (chunks never cross pages, cut mid-word) |
| Embedding model | `all-MiniLM-L6-v2` (384-dim, unit-normalized) |
| Vector store | Chroma, `hnsw:space = cosine` |
| Retrieval | Pure vector search, `TOP_K = 4`, no re-ranking, no similarity threshold, no book filter |
| Generation backend | Ollama `qwen2.5:1.5b` (Q4_K_M, digest `65ec06548149`), no `ANTHROPIC_API_KEY` |
| Prompt | System prompt in [src/generator.py](../src/generator.py): answer only from context, say "don't know", cite "(p. N)". Free-text output |
| Index contents | 1,921 chunks: thinkpython2.pdf 742 · thinkstats2.pdf 636 · thinkbayes.pdf 543 |
| Golden set | 9 Think Python questions ([src/eval_data.py](../src/eval_data.py)) |

### Results

```
Retrieval — by page:    Hit Rate: 55.56%   MRR: 0.472
           by content: Hit Rate: 44.44%   MRR: 0.306
Generation — Answer accuracy: 77.78%
```

| Question | Expected p. | Retrieved pages | Page | Content | Answer |
|---|---|---|---|---|---|
| What is a variable in Python? | 31 | 86, 36, 170, 31 | HIT @4 | HIT @4 | PASS |
| What is a function in Python? | 39 | 39, 47, 48, 40 | HIT @1 | HIT @1 | PASS |
| What is recursion? | 65 | 69, 72, 85, 67 | MISS | MISS | FAIL |
| What does a for loop do in Python? | 52 | 113, 107, 43, 111 | MISS | MISS | FAIL |
| What does a while loop do in Python? | 86 | 87, 43, 218, 87 | MISS | HIT @1 | PASS |
| What is a string in Python? | 93 | 29, 97, 111, 40 | MISS | MISS | PASS |
| What is a list in Python? | 111 | 111, 120, 111, 206 | HIT @1 | MISS | PASS |
| What is a tuple in Python? | 137 | 137, 137, 142, 138 | HIT @1 | HIT @2 | PASS |
| What is a dictionary in Python? | 125 | 125, 134, 227, 210 | HIT @1 | MISS | PASS |

### Reference questions

**Q1. "What is a tuple in Python?"** (retrieval works)

> In Python, a tuple is an immutable sequence of values, much like a list. Each
> tuple is a comma-separated list of values. It is syntactically represented as a
> list of values enclosed in parentheses. However, unlike lists, tuples cannot be
> changed once created. This distinction between immutable and mutable types is
> crucial, as it ensures that tuples maintain their identity over time without
> modification.

| Source | Page | Similarity | Distance |
|---|---|---|---|
| thinkpython2.pdf | 137 | 72.4% | 0.276 |
| thinkpython2.pdf | 137 | 70.1% | 0.299 |
| thinkpython2.pdf | 142 | 65.1% | 0.349 |
| thinkpython2.pdf | 138 | 60.6% | 0.394 |

**Q2. "What is recursion?"** (retrieval misses the defining page, 65)

> Recursion is the process of calling the function that is currently executing.

| Source | Page | Similarity | Distance |
|---|---|---|---|
| thinkpython2.pdf | 69 | 61.6% | 0.384 |
| thinkpython2.pdf | 72 | 59.3% | 0.407 |
| thinkpython2.pdf | 85 | 56.5% | 0.435 |
| thinkpython2.pdf | 67 | 55.3% | 0.447 |

### Full retrieval trace: "What is recursion?"

Everything the model saw for one question: the answer, the source list, and the
full text of the top 4 chunks exactly as stored in Chroma, all from **one**
`ask()` call. (This answer differs from the one under Q2 above. The local model
is non-deterministic, which is why the trace records answer and context from the
same run.)

**Answer**

> Recursion is a process where a function calls itself repeatedly until it
> reaches a base case. The base case is a condition that stops the recursion,
> while the recursive case continues to call itself with a smaller problem until
> the base case is reached.

**Sources**

| Rank | Source | Page | Similarity | Distance | Chunk length |
|---|---|---|---|---|---|
| 1 | thinkpython2.pdf | 69 | 61.6% | 0.384 | 800 chars |
| 2 | thinkpython2.pdf | 72 | 59.3% | 0.407 | 40 chars |
| 3 | thinkpython2.pdf | 85 | 56.5% | 0.435 | 800 chars |
| 4 | thinkpython2.pdf | 67 | 55.3% | 0.447 | 800 chars |

**Chunk 1: thinkpython2.pdf p.69 (61.6%)** (Chapter 5 glossary)

```text
.
condition:The boolean expression in a conditional statement that determines which
branch runs.
compound statement:A statement that consists of a header and a body. The header ends
with a colon (:). The body is indented relative to the header.
branch:One of the alternative sequences of statements in a conditional statement.
chained conditional:A conditional statement with a series of alternative branches.
nested conditional:A conditional statement that appears in one of the branches of another
conditional statement.
return statement:A statement that causes a function to end immediately and return to the
caller.
recursion:The process of calling the function that is currently executing.
base case:A conditional branch in a recursive function that does not make a recursive call.
infinite recu
```

**Chunk 2: thinkpython2.pdf p.72 (59.3%)** (page footer only)

```text
50 Chapter 5. Conditionals and recursion
```

**Chunk 3: thinkpython2.pdf p.85 (56.5%)** (start of Chapter 7, Iteration)

```text
Chapter 7
Iteration
This chapter is about iteration, which is the ability to run a block of statements repeatedly.
We saw a kind of iteration, using recursion, in Section 5.8. We saw another kind, using a
forloop, in Section 4.2. In this chapter we’ll see yet another kind, using awhilestatement.
But first I want to say a little more about variable assignment.
7.1 Reassignment
As you may have discovered, it is legal to make more than one assignment to the same
variable. A new assignment makes an existing variable refer to a new value (and stop
referring to the old value).
>>> x = 5
>>> x
5
>>> x = 7
>>> x
7
The first time we displayx, its value is 5; the second time, its value is 7.
Figure 7.1 shows whatreassignmentlooks like in a state diagram.
At this point I want to address a common sour
```

**Chunk 4: thinkpython2.pdf p.67 (55.3%)** (infinite recursion section)

```text
5.11. Keyboard input 45
def recurse():
recurse()
In most programming environments, a program with infinite recursion does not really run
forever. Python reports an error message when the maximum recursion depth is reached:
File "<stdin>", line 2, in recurse
File "<stdin>", line 2, in recurse
File "<stdin>", line 2, in recurse
.
.
.
File "<stdin>", line 2, in recurse
RuntimeError: Maximum recursion depth exceeded
This traceback is a little bigger than the one we saw in the previous chapter. When the error
occurs, there are 1000recurseframes on the stack!
If you encounter an infinite recursion by accident, review your function to confirm that
there is a base case that does not make a recursive call. And if there is a base case, check
whether you are guaranteed to reach it.
5.11 Keyboard inpu
```

**What the trace shows**

- Only chunk 1 contains a definition, and it's the glossary entry rather than
  the explanation on p.65. The answer's "calls itself" and "base case" are
  grounded in chunk 1. "Repeatedly" and "with a smaller problem" are **not in
  any chunk**: the model added them from its own knowledge.
- **Chunk 2 is junk.** A 40-character page footer scores 59.3% because it contains
  the word "recursion", and it takes up a full context slot. Very short chunks
  (headers and footers) should be filtered out at ingestion.
- **Chunk 3 only mentions recursion in passing.** It's mostly about reassignment.
- **Chunks are cut mid-word**: chunk 1 starts with a stray "." and ends with
  "infinite recu", and chunk 4 ends with "Keyboard inpu". This comes from the
  fixed 800-character window.
- **pypdf drops spaces around code-font words**: "forloop", "awhilestatement",
  "displayx", "1000recurseframes". This hurts both embedding quality and
  keyword or BM25 matching.
- **Running headers are inside chunks** ("5.11. Keyboard input 45" at the top
  of chunk 4).

To reproduce a trace (`main.py ask` doesn't print chunk text):

```bash
python -c "
from src.pipeline import ask
r = ask('What is recursion?')
print(r['answer'])
for i, c in enumerate(r['sources'], 1):
    print(f\"\n--- {i}. {c['source']} p.{c['page']} ({c['similarity']}%) ---\n{c['text']}\")
"
```

### Observations

- **No answer cites a page**, even though the prompt asks for "(p. N)". The 1.5B
  model ignores the instruction, so the app can't show which source backs which claim.
- **The Q2 answer is correct but scored FAIL**: it paraphrases "calls itself" as
  "calling the function that is currently executing". The keyword check has false
  negatives, so the true answer accuracy is likely higher than 77.78%.
- **"for loop" retrieves the wrong chapters** (pp. 107–113, the list/string
  traversal chapters). Short definitional questions match pages that *use* the
  concept rather than the one that *defines* it. Re-ranking should help here.
- **Duplicate pages in the top 4** (137 ×2, 111 ×2, 87 ×2) waste context slots
  because overlapping chunks from one page crowd out other pages.
- **Content misses alongside page hits** (list, dictionary): the right page is
  found, but not the chunk with the defining sentence. This points to the 800-char
  mid-word chunk boundaries.
- Adding thinkbayes.pdf to the index did not change any score compared with the
  Think Python + Think Stats baseline in the README.

---

## Entry template

```markdown
## Entry N: <short change name> (YYYY-MM-DD)

### What changed
- ...

### Config snapshot
(copy the previous table and edit only the rows that changed)

### Results
(paste `python main.py evaluate` output, then the per-question table)

### Reference questions
(Q1 and Q2 answers + source tables)

### Observations
- Better / worse / same, and why
```

# Textbook RAG — Retrieval-Augmented Q&A

A Retrieval-Augmented Generation (RAG) system that answers questions about textbooks
(or any PDFs) by retrieving the relevant passages and grounding an LLM's answer in them,
with page-number citations and a similarity score per source. Use it from the CLI, or
over HTTP through a FastAPI server (e.g. from a SwiftUI iOS app).

## How it works

```
PDF textbooks (data/*.pdf)
     │  (src/ingest.py)
     ▼
Raw text per page (front matter, contents/index pages, running headers removed)
     │  (src/chunker.py)
     ▼
Overlapping text chunks  ──────────────┐
     │  (src/embedder.py)              │
     ▼                                 │
Chunk embeddings (unit length)         │  metadata: source file + page number
     │  (src/vector_store.py)          │  (+ section title and chunking strategy)
     ▼                                 │  carried through every step, so the
Chroma vector database (cosine) ◄──────┘  final answer can cite where it came from
     │
     │  question comes in (CLI: main.py  ·  HTTP: api.py → POST /ask)
     ▼
src/retriever.py  → embeds the question, finds the top-k nearest chunks
                     (optional: + BM25 keyword search, src/keyword_index.py;
                      + cross-encoder reranking, src/reranker.py),
                     converts each distance into a % similarity
     │
     ▼
src/generator.py  → sends question + retrieved chunks to an LLM, which answers
                     using only that context (Claude if ANTHROPIC_API_KEY is set,
                     otherwise a local Ollama model — free, no key needed)
```

Each stage of the pipeline lives in its own file under [src/](src/), and
[src/pipeline.py](src/pipeline.py) wires them into three operations: `build_index()`
(full rebuild), `add_book()` (index one new PDF) and `ask()`.

## Tech stack

| Stage | Library |
|---|---|
| PDF parsing | [pypdfium2](https://pypi.org/project/pypdfium2/) (PDFium, Chrome's PDF engine; keeps word spacing at font changes) |
| Chunking | hand-rolled sentence packing per page (default), per book section, or a fixed window ([src/chunker.py](src/chunker.py)) |
| Embeddings | [sentence-transformers](https://www.sbert.net/) (`BAAI/bge-small-en-v1.5`, runs locally, no API cost) |
| Vector store | [Chroma](https://www.trychroma.com/) (local, persistent, cosine distance) |
| Keyword search (optional) | [rank-bm25](https://pypi.org/project/rank-bm25/) (BM25 Okapi, built in memory from the stored chunks) |
| Reranking (optional) | sentence-transformers cross-encoders: `cross-encoder/ms-marco-MiniLM-L-6-v2`, `BAAI/bge-reranker-base` |
| Generation | [Claude](https://www.anthropic.com/) via the `anthropic` SDK, with a free local fallback to [Ollama](https://ollama.com) when no API key is set |
| HTTP API | [FastAPI](https://fastapi.tiangolo.com/) + [uvicorn](https://www.uvicorn.org/) ([api.py](api.py)) |

## Setup

Requires **Python 3.10+** (`requests` in requirements.txt needs it).

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\Activate.ps1       # Windows PowerShell

# 2. Install dependencies
pip install -r requirements.txt

# 3. Choose how generation will run — pick ONE:
cp .env.example .env               # Windows: copy .env.example .env
#   a) Claude (best quality, costs a fraction of a cent per question):
#      edit .env and paste your ANTHROPIC_API_KEY
#   b) Ollama (free, local, no key): install the app from https://ollama.com
#      (it runs in the background on http://localhost:11434), then
#      ollama pull qwen2.5:1.5b   (use a bigger variant if you have more RAM/VRAM)
#      Leave ANTHROPIC_API_KEY="" in .env — the app falls back automatically.

# 4. Put one or more textbook PDFs into data/ (see "Books" below)
```

## Books

Any text-based PDF works. The project is set up with these free books
(Allen B. Downey, Green Tea Press, Creative Commons licensed):

| Book | File in `data/` | Download |
|---|---|---|
| Think Python 2e | `thinkpython2.pdf` | https://greenteapress.com/thinkpython2/thinkpython2.pdf |
| Think Stats 2e | `thinkstats2.pdf` | https://greenteapress.com/thinkstats2/thinkstats2.pdf |
| Think Bayes | `thinkbayes.pdf` | https://greenteapress.com/thinkbayes/thinkbayes.pdf |

More books in the same style, if you want to extend the library:
[Think Complexity 2e](https://greenteapress.com/complexity2/thinkcomplexity2.pdf),
[Think DSP](https://greenteapress.com/thinkdsp/thinkdsp.pdf),
[Think Java 2e](https://greenteapress.com/thinkjava7/thinkjava2.pdf).

```bash
curl -L -o data/thinkcomplexity2.pdf https://greenteapress.com/complexity2/thinkcomplexity2.pdf
python main.py add data/thinkcomplexity2.pdf
```

Every answer's sources include the PDF file name, so you can tell which book a
chunk came from.

## Usage

```bash
# Build the vector index from every PDF in data/ (full rebuild)
python main.py index

# Add one new PDF (already copied into data/) without re-embedding the others
python main.py add data/<new-book>.pdf

# Ask a single question
python main.py ask "What is a tuple in Python?"

# Or chat interactively
python main.py chat

# Score retrieval + answer quality against the golden set (see Evaluation below)
python main.py evaluate
```

`python main.py -h` prints all of the tables below.

| Command | What it does | Example |
|---|---|---|
| `index` | Rebuild the vector index from every PDF in `data/` | `python main.py index` |
| `add` | Index one new PDF (already in `data/`) | `python main.py add data/thinkbayes.pdf` |
| `ask` | Ask one question, print answer + sources | `python main.py ask "What is a tuple?"` |
| `chat` | Interactive Q&A loop (type `exit` to quit) | `python main.py chat` |
| `evaluate` | Score retrieval + answers on the golden set | `python main.py evaluate` |

#### Chunking option

`index` and `add` accept this. It changes what is stored, so it only takes effect
when (re)indexing.

| Option | Values | Default | What it does |
|---|---|---|---|
| `--chunking` | `sentence` \| `structural` \| `fixed` | `index`: `CHUNK_STRATEGY` env var (`sentence`); `add`: whatever the index was built with | `sentence` = whole sentences packed within each page; `structural` = packed within each book section (across page breaks), each chunk embedded with its chapter and section title; `fixed` = character window |

```bash
python main.py index --chunking structural   # rebuild with section-aware chunks
python main.py add data/<new-book>.pdf       # chunks it the same way as the index
```

`add --chunking X` refuses if the index was built with a different strategy, so one
collection never mixes two kinds of chunks. `evaluate` prints the index's strategy.

`sentence` is the default because it retrieves best so far. `structural` reached a
content hit rate of 80.77% (MRR 0.676) against 88.46% (0.712) for `sentence`, and
82.76% answer accuracy against 89.66% (Entry 16 in the evaluation log). It is kept
as an option.

#### Retrieval options

`ask`, `chat` and `evaluate` accept these. Neither needs a re-index.

| Option | Values | Default | What it does |
|---|---|---|---|
| `--retrieval` | `dense` \| `hybrid` | `RETRIEVAL_MODE` env var (`dense`) | `dense` = embeddings only; `hybrid` = embeddings + BM25 keyword search, merged by reciprocal rank fusion |
| `--rerank` | `none` \| `minilm` \| `bge` | `RERANKER` env var (`none`) | a cross-encoder rescores the top 20 and keeps the best 4 |

| Retrieval | Rerank | Command | Content hit rate / MRR* |
|---|---|---|---|
| dense | none | `python main.py ask "What is a tuple?"` (default) | **88.46% / 0.712** |
| hybrid | none | `python main.py ask --retrieval hybrid "What is a tuple?"` | 88.46% / 0.692 |
| dense | minilm | `python main.py ask --rerank minilm "What is a tuple?"` | 73.08% / 0.593 |
| dense | bge | `python main.py ask --rerank bge "What is a tuple?"` | 80.77% / 0.651 |
| hybrid | minilm | `python main.py ask --retrieval hybrid --rerank minilm "What is a tuple?"` | 73.08% / 0.596 |
| hybrid | bge | `python main.py ask --retrieval hybrid --rerank bge "What is a tuple?"` | 80.77% / 0.654 |

\* On the 29-question golden set; details in
[docs/EVALUATION_LOG.md](docs/EVALUATION_LOG.md) (Entries 10–16). The same
flags work with `chat` and `evaluate`, e.g. `python main.py evaluate --rerank bge`.
The first run with a reranker downloads its model (MiniLM ~90 MB, BGE ~1.1 GB).

Example `ask` output:

```
Sources:
  - thinkpython2.pdf, page 137 (65.0% match, distance=0.350)
  - thinkpython2.pdf, page 142 (56.8% match, distance=0.432)
```

With `--chunking structural` each source also names its section, e.g.
`thinkpython2.pdf, page 137, Chapter 12: Tuples › 12.1 Tuples are immutable`.

### `index` vs `add`

| Situation | Command |
|---|---|
| First time, or new set of PDFs | `python main.py index` |
| Added one new PDF to `data/` | `python main.py add data/<book>.pdf` — only that book is embedded |
| Replaced or removed a PDF | `python main.py index` — `add` can't detect a changed file with the same name |
| Changed `--chunking`/`CHUNK_STRATEGY`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `EMBEDDING_MODEL` or `DISTANCE_METRIC` | `python main.py index` — every vector must be rebuilt |
| Changed the LLM, `TOP_K`, prompts or API code | No re-index needed; just restart the server |

`add` skips a book that's already indexed, and refuses PDFs outside `data/` (so a
later full `index` won't silently drop them). If the API server is running,
restart it after `index` or `add`.

## HTTP API (for apps)

[api.py](api.py) exposes the pipeline over HTTP, e.g. for a SwiftUI iOS app.

```bash
python api.py                                  # host/port from API_HOST / API_PORT
# or
uvicorn api:app --host 0.0.0.0 --port 8000
```

Stop it with `Ctrl+C`. Interactive docs: http://localhost:8000/docs

| Endpoint | Purpose |
|---|---|
| `GET /health` | Server is up **and** the generation backend is usable. For Ollama it checks the server is reachable and `OLLAMA_MODEL` is pulled (503 otherwise). |
| `POST /ask` | `{"question": "..."}` → `{"answer": "...", "sources": [{text, source, page, distance, similarity, section}]}` |

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is a tuple in Python?"}'

# when API_TOKEN is set in .env:
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <your-token>" \
  -d '{"question": "What is a tuple in Python?"}'
```

`similarity` is the cosine similarity between the question and the chunk as a
0–100 percentage; `distance` is Chroma's raw distance (`1 - cosine`). `section` is
the chunk's chapter and section title when the index was built with
`--chunking structural`, and `""` otherwise.

The request may also set `"retrieval"` (`"dense"` | `"hybrid"`) and `"rerank"`
(`"none"` | `"minilm"` | `"bge"`) for that one question; left out, they use the
server's `RETRIEVAL_MODE` / `RERANKER`. Any other value is a 422.

**Errors** are returned as `{"detail": "..."}` with these status codes:

| Status | When |
|---|---|
| 401 | `API_TOKEN` is set and the `Authorization: Bearer` header is missing or wrong |
| 422 | Missing or blank question, or an unknown `retrieval` / `rerank` value |
| 429 | Claude rate limit |
| 502 | Claude auth/model error, or an unexpected Ollama response |
| 503 | Index is empty (run `index`), Ollama not running, or model not pulled |
| 504 | Ollama timed out |

**Server terminal logging:** every request logs `METHOD /path -> HTTP status (ms)`.
With `DEBUG_LOG=true` (the default), each `/ask` also prints the question, answer,
numbered sources with similarity %, and the exact JSON sent back.

**Connecting from iOS:**
- Simulator: `http://localhost:8000` reaches the Mac directly.
- Real iPhone (same Wi-Fi): use the Mac's LAN IP, e.g. `http://<your-mac-ip>:8000`
  (find it with `ipconfig getifaddr en0`).
  The server must listen on `0.0.0.0` (the default `API_HOST`).
- Add `NSAllowsLocalNetworking` (App Transport Security) and
  `NSLocalNetworkUsageDescription` to the app's Info.plist for plain-HTTP local access.

## Configuration

Set in `.env` (see [.env.example](.env.example)); defaults live in [src/config.py](src/config.py).

| Variable | Default | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | `""` | Set to use Claude; empty → Ollama |
| `CLAUDE_MODEL` | `claude-sonnet-5-5` | Claude model ID |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server |
| `OLLAMA_MODEL` | `qwen2.5:1.5b` | Local model (must be pulled) |
| `OLLAMA_TEMPERATURE` / `OLLAMA_SEED` | `0` / `42` | Deterministic answers, so `evaluate` scores are comparable between runs |
| `API_TOKEN` | unset | When set, `/ask` requires `Authorization: Bearer <token>` |
| `API_HOST` / `API_PORT` | `0.0.0.0` / `8000` | Where `python api.py` listens (`127.0.0.1` = this Mac only) |
| `DEBUG_LOG` | `true` | Print each `/ask` in the server terminal |
| `CHUNK_STRATEGY` | `sentence` | Default for `index --chunking` (`sentence` \| `structural` \| `fixed`); needs a re-index |
| `RETRIEVAL_MODE` | `dense` | Default for `--retrieval` and for API requests that don't set `retrieval` |
| `RERANKER` | `none` | Default for `--rerank` and for API requests that don't set `rerank` |

Code-level settings in [src/config.py](src/config.py):

| Setting | Value | Purpose |
|---|---|---|
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `600` / `120` | Max characters per chunk / repeated from the previous chunk |
| `EMBEDDING_MODEL` / `QUERY_INSTRUCTION` | `BAAI/bge-small-en-v1.5` / BGE's query prefix | Embedding model, and the prefix added to questions only |
| `DISTANCE_METRIC` / `TOP_K` | `"cosine"` / `4` | Chroma metric / chunks given to the LLM |
| `HNSW_SEARCH_EF` | `100` | How thoroughly Chroma's approximate search looks; Chroma's default of 10 missed true nearest neighbours, so results changed between runs |
| `HYBRID_CANDIDATES` / `HYBRID_BM25_WEIGHT` / `RRF_K` | `50` / `0.3` / `60` | Hybrid: chunks taken from each ranking, BM25's vote relative to dense (1.0), rank damping in reciprocal rank fusion |
| `RERANKER_MODELS` / `RERANK_CANDIDATES` | `minilm`, `bge` / `20` | Cross-encoder model names / how many first-stage results are rescored |

## Evaluation

`python main.py evaluate` runs every question in a hand-labeled golden set
([src/eval_data.py](src/eval_data.py)) through the pipeline and scores the two
halves independently ([src/evaluator.py](src/evaluator.py)):

| What | Metric | How it's checked |
|---|---|---|
| Retrieval, by page | Hit Rate@k, MRR | a top-k chunk has the expected page **and** source PDF |
| Retrieval, by content | Hit Rate@k, MRR | a top-k chunk's text contains the expected defining phrase |
| Generation | Answer accuracy | the answer contains all expected keywords |

Page matching is a cheap proxy; content matching checks what was actually retrieved,
so reporting both shows when chunking or page boundaries mislead the page score.
Generation uses keyword containment rather than an LLM-as-judge, so evaluation
costs nothing beyond the answer calls themselves.

The golden set has 29 questions across the three books above (save them in `data/`
with those file names and run `python main.py index` first):

| Type | Count | Example | Passes when |
|---|---|---|---|
| `definition` | 19 (9 Think Python, 6 Think Stats, 4 Think Bayes) | "What is a tuple in Python?" | the defining sentence is retrieved; the answer has the keywords |
| `how-why` | 7 (6 Think Python, 1 Think Bayes) | "How do you open a file for writing in Python?" | same |
| `unanswerable` | 3 | "How do I train a neural network with PyTorch?" | the answer is the fixed "I couldn't find this in the books." (not scored for retrieval) |

Every expected phrase is the book's exact wording, checked to appear in a single
chunk on its expected page (with `--chunking structural` a chunk cites the page it
starts on, which can be the page before the phrase). `evaluate` also breaks results down by type and by book.
To evaluate another book, add entries to [src/eval_data.py](src/eval_data.py).

Every score change is tracked, with its config snapshot and reference Q&A, in
[docs/EVALUATION_LOG.md](docs/EVALUATION_LOG.md). Add an entry there after each change.

Current results (Entry 10 in the log: `sentence` chunking 600/120, dense retrieval,
no reranker, Ollama `qwen2.5:1.5b`, all three books indexed):

| Metric | Result |
|---|---|
| Retrieval by page | Hit Rate 88.46%, MRR 0.731 |
| Retrieval by content | Hit Rate 88.46%, MRR 0.712 |
| Generation | Answer accuracy 89.66% (26/29) |

Ollama runs with temperature 0 and a fixed seed, so the same index and settings give
the same scores on every run; a change in score comes from a change in the code or
config. The first evaluation, before any of the changes in the log, scored 44.4%
content hit rate.

## Project structure

```
rag_1/
├── data/                 # textbook PDFs (gitignored)
├── storage/              # persistent Chroma DB, created on first `index` run (gitignored)
├── src/
│   ├── config.py         # all tunables in one place (chunking, metric, top-k, models, API)
│   ├── ingest.py         # step 1 — load PDFs, extract text per page
│   ├── chunker.py        # step 2 — split pages (or book sections) into overlapping chunks
│   ├── embedder.py       # step 3 — text chunks -> unit-length vectors
│   ├── vector_store.py   # step 4 — persist/query vectors in Chroma (cosine)
│   ├── retriever.py      # step 5 — question -> top-k chunks with % similarity (dense or hybrid, optional rerank)
│   ├── keyword_index.py  # BM25 keyword index for hybrid retrieval (built in memory from Chroma)
│   ├── reranker.py       # cross-encoder reranking (minilm / bge)
│   ├── generator.py      # step 6 — chunks + question -> grounded answer (Claude, or Ollama fallback)
│   ├── pipeline.py       # orchestrates the steps: build_index / add_book / ask
│   ├── evaluator.py      # step 8 — score retrieval + generation against the golden set
│   └── eval_data.py      # hand-labeled golden set (questions, pages, phrases, keywords)
├── docs/
│   └── EVALUATION_LOG.md # every evaluation run: config, scores, reference Q&A with chunks
├── api.py                # FastAPI server: GET /health, POST /ask
├── main.py               # CLI (index / add / ask / chat / evaluate)
├── .env.example          # copy to .env
└── requirements.txt
```

## Design notes

- **Sentence chunking with overlap** (`CHUNK_STRATEGY="sentence"`, `CHUNK_SIZE=600`,
  `CHUNK_OVERLAP=120` in [src/config.py](src/config.py)): whole sentences are packed
  into chunks of up to 600 characters, so a chunk never starts or ends mid-sentence,
  and the last sentence(s) of each chunk are repeated at the start of the next.
  Each page is split into roughly equal chunks, and a short final sentence joins
  the previous chunk instead of becoming a tiny chunk of its own. Line breaks are
  kept, so code examples stay readable. Set `CHUNK_STRATEGY=fixed` for the old
  fixed-size sliding window (it uses the same size and overlap).
- **Structural chunking** (`--chunking structural`): the same sentence packing, but
  over each book section instead of each page. Sections are found from the books'
  own headings ("Chapter 12" + title, "12.1 Tuples are immutable"), which must come
  in order, so a table row that looks like a heading is ignored. A section running
  over a page break is packed as one text; a chunk cites the page it starts on.
  Each chunk is embedded as `"<chapter> › <section>\n<text>"`, but the stored text
  stays the book's own words, so sources and the evaluator's exact-phrase check are
  unchanged. Retrieves worse than `sentence` so far (80.77% vs 88.46% content hit
  rate, Entry 16), so it is not the default.
- **Hybrid retrieval** (`--retrieval hybrid`): the top 50 dense results and the top 50
  BM25 keyword results are merged by reciprocal rank fusion (`weight / (60 + rank)`,
  dense weight 1.0, BM25 0.3). The BM25 index is built in memory from the chunks
  already in Chroma (about 0.25 s for 2,340 chunks) and cached until the collection
  changes, so it needs no extra indexing step. Measured: same content hit rate as
  dense (88.46%) with a slightly lower MRR, so dense stays the default.
- **Reranking** (`--rerank minilm|bge`): a cross-encoder reads the question and each
  of the first 20 results together and keeps the best 4. Similarity and distance are
  still the embedding's cosine, so sources may not be in similarity order. Measured:
  both lowered the content hit rate (bge 80.77%, minilm 73.08%), so it is off by default.
- **Local embeddings** keep the indexing step free and offline; only the final
  generation call uses the Claude API, which keeps API usage — and cost — low.
- **Embedding model**: `BAAI/bge-small-en-v1.5` (switched from `all-MiniLM-L6-v2`;
  same 384 dims, better retrieval quality). Questions are embedded with BGE's query
  instruction prefix (`QUERY_INSTRUCTION` in config); chunks are embedded without it.
- **Page cleanup at ingestion** ([src/ingest.py](src/ingest.py)): title/copyright
  pages (before the PDF's first bookmark), table-of-contents and index pages, and
  each page's running header ("116 Chapter 12. Tuples") are removed before chunking,
  so they can't take retrieval slots. Page numbers are unchanged.
- **Index cleanup**: Chroma's `delete_collection()` leaves the old vector folder on
  disk, so a full `index` also removes any `storage/<uuid>/` folder that
  `chroma.sqlite3` no longer references.
- **Cosine distance**: embeddings are encoded with `normalize_embeddings=True`, so every
  vector has length 1. For unit vectors cosine, squared L2 (`2 − 2·cos`) and inner
  product all rank chunks identically; cosine is used because `distance = 1 − similarity`
  is directly readable and it stays correct even with a model that doesn't normalize.
  The metric is fixed when the collection is created, so changing `DISTANCE_METRIC`
  needs a full `index`. The retriever reads the metric from the collection itself,
  so the % similarity stays correct for an index built with the old default (`l2`).
- **Citations**: page and source filename are carried as metadata all the way from
  ingestion through retrieval, so every answer can point back to where it came from.
- **Grounding**: the system prompt instructs the model to answer only from the supplied
  context, and to reply exactly "I couldn't find this in the books." when the answer
  isn't there, rather than guess. The evaluator's `unanswerable` questions check for
  that reply.
- **Generation fallback**: [src/generator.py](src/generator.py) uses Claude when
  `ANTHROPIC_API_KEY` is set, and otherwise calls a local Ollama model
  (`config.OLLAMA_MODEL`, default `qwen2.5:1.5b`) over its local HTTP API — no key,
  no cost, no internet required, at the price of lower answer quality.
- **Error mapping**: generator failures raise `GenerationError` with an HTTP status,
  and an empty index raises `IndexNotBuiltError`, so the API returns meaningful
  status codes instead of a generic 500.
- **Sync endpoints**: `/ask` is a plain `def`, so FastAPI runs it in a worker thread
  and the blocking embedding/LLM calls don't stall the event loop.
- **Per-request retrieval**: the request's `retrieval` / `rerank` values are passed as
  arguments to `ask()`, not written into the shared config, so concurrent requests
  with different settings can't affect each other.
- **Telemetry pin**: `posthog<6` in requirements.txt — chromadb 0.5.x calls posthog
  with the old `capture()` signature, and posthog 6+ prints errors on every run.

## Changelog

Changes since the original CLI-only version:

- **HTTP API** — new [api.py](api.py) (FastAPI): `GET /health` with real Ollama
  checks, `POST /ask`, optional bearer-token auth (`API_TOKEN`), request/status
  logging, debug logging of each answer, and `python api.py` start-up via `uvicorn.run`.
- **Similarity %** — each source now includes `similarity` (0–100) next to `distance`,
  in the CLI output and the API response.
- **Cosine distance** — collection created with `hnsw:space = DISTANCE_METRIC`
  (`"cosine"`) instead of Chroma's default `l2`.
- **Incremental indexing** — new `python main.py add data/<book>.pdf`
  (`add_book()`, `load_pdf()`, `is_indexed()`).
- **Second book** — Think Stats 2e added alongside Think Python 2e.
- **Error handling** — `GenerationError` (with status codes for Claude and Ollama
  failures) and `IndexNotBuiltError` for an empty index.
- **Config** — `CLAUDE_MODEL` default `claude-sonnet-5-5`, `OLLAMA_MODEL` default
  `qwen2.5:1.5b`, new `DISTANCE_METRIC`, `API_TOKEN`, `API_HOST`, `API_PORT`, `DEBUG_LOG`.
- **Dependencies** — added `fastapi`, `uvicorn`; pinned `posthog<6` to silence
  chromadb telemetry errors.
- **Docs** — evaluation section, macOS setup, API, configuration and books sections.

Retrieval and evaluation work since then (each step measured in
[docs/EVALUATION_LOG.md](docs/EVALUATION_LOG.md)):

- **Third book** — Think Bayes added.
- **PDF extraction** — switched from pypdf to pypdfium2, which keeps the spaces
  around code-font words ("a list is", not "alistis").
- **Page cleanup** — title/copyright, contents and index pages and running headers
  are removed before chunking.
- **Sentence chunking** — `CHUNK_STRATEGY="sentence"` packs whole sentences, with
  overlap; size and overlap now 600/120 (were 800/150).
- **Embeddings** — `BAAI/bge-small-en-v1.5` with its query prefix (was `all-MiniLM-L6-v2`).
- **Deterministic answers** — Ollama temperature 0 and seed 42 (`OLLAMA_TEMPERATURE`,
  `OLLAMA_SEED`); `HNSW_SEARCH_EF=100` so search results don't change between runs.
- **Grounding prompt** — fixed refusal "I couldn't find this in the books."
- **Golden set** — 29 questions over three books (definition, how-why, unanswerable),
  exact book phrases for retrieval, keyword synonyms for answers; content hit rate
  and results by type and book.
- **Hybrid retrieval** — `--retrieval hybrid` (BM25 + RRF, new `src/keyword_index.py`,
  `rank-bm25` dependency).
- **Reranking** — `--rerank minilm|bge` cross-encoders (new `src/reranker.py`).
- **API** — optional `retrieval` / `rerank` request fields (422 on unknown values);
  sources gain a `section` field. No existing field was renamed or removed.
- **Structural chunking** — `index --chunking structural` splits by book section and
  embeds each chunk with its section title; each chunk records its chunking strategy,
  and `add` uses the index's strategy.
- **CLI help** — `python main.py -h` prints tables of commands and options.

## Possible extensions

- A similarity cutoff, so questions whose best chunk is a weak match get the refusal
  without calling the LLM (e.g. "What is the capital of Australia?" peaks at 53.3%).
- Removing near-duplicate chunks from the top 4, so overlapping chunks don't take two slots.
- Section titles for `sentence` chunks as source labels only (not embedded), so the
  app can show the section without changing retrieval.
- LLM-as-judge scoring for answers that paraphrase the keywords.
- Filter retrieval by book (`where={"source": ...}`) so an app can ask one book at a time.
- Streaming answers to the app, and conversation memory for follow-up questions.

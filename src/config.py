"""Central configuration for the RAG pipeline. Every other module reads from here."""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"        # put textbook PDFs here
STORAGE_DIR = BASE_DIR / "storage"  # persistent vector DB lives here

# --- Chunking ---
# "sentence" packs whole sentences into chunks within each page; "structural" packs
# them within each book section (across page breaks) and embeds the section title
# with each chunk; "fixed" is the old character window.
# Re-run `python main.py index` after changing any of these.
CHUNK_STRATEGY = os.getenv("CHUNK_STRATEGY", "sentence")
CHUNK_SIZE = 600       # max characters per chunk (800 until Entry 9)
CHUNK_OVERLAP = 120    # max characters repeated from the end of the previous chunk (150 until Entry 9)

# --- Embedding ---
# Changing the model requires a full `python main.py index` — old vectors aren't comparable.
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"   # 384-dim, local, free (via sentence-transformers)
# BGE is trained to embed *questions* with this instruction prefix (passages get none);
# it noticeably helps short queries like "What is recursion?". Set to "" for models without one.
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

# --- Vector store ---
COLLECTION_NAME = "textbook"
# Chroma distance metric: "cosine", "l2" (squared Euclidean) or "ip". Embeddings are
# unit-normalized, so all three rank results identically; cosine makes
# distance = 1 - cosine similarity directly. Re-run `python main.py index` after changing.
DISTANCE_METRIC = "cosine"
TOP_K = 4               # how many chunks to retrieve per question
# How many candidates Chroma's approximate (HNSW) search explores per query.
# Chroma's default of 10 missed true nearest neighbours for ~1 in 6 golden
# questions, differently on each load; 100 matches exact search here at no
# noticeable cost for a few thousand chunks. Set when the index is built.
HNSW_SEARCH_EF = 100

# --- Retrieval mode ---
# "dense" = embedding search only. "hybrid" = embedding search fused with BM25 keyword
# search (reciprocal rank fusion). Override per run with `python main.py <cmd> --retrieval
# hybrid`, or for the API server with RETRIEVAL_MODE=hybrid. No re-index needed.
RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "dense")
HYBRID_CANDIDATES = 50     # chunks taken from each ranking before fusing
HYBRID_BM25_WEIGHT = 0.3   # BM25's vote relative to dense (1.0); 0.3 kept MRR closest to dense
RRF_K = 60                 # rank damping: higher = rank differences matter less

# --- Reranking (optional) ---
# "none" = keep the dense/hybrid order. Otherwise a cross-encoder rescores the first
# RERANK_CANDIDATES results and keeps the best TOP_K. Works with either retrieval mode.
# Override per run with `--rerank minilm|bge`, or for the API server with RERANKER=bge.
# In-memory test (Entry 11 index): both lowered content hit rate vs dense (bge 80.77%,
# minilm 73.08%); bge fixed Think Bayes misses but lost code-heavy Think Python ones.
RERANKER = os.getenv("RERANKER", "none")
RERANKER_MODELS = {
    "minilm": "cross-encoder/ms-marco-MiniLM-L-6-v2",   # ~22M params, ~0.07 s per question
    "bge": "BAAI/bge-reranker-base",                    # ~278M params, ~0.45 s per question
}
RERANK_CANDIDATES = 20     # how many first-stage results the cross-encoder rescores

# --- Generation ---
# Claude API is used when a key is present; otherwise generation falls back to
# a local Ollama model (free, no key, no internet required).
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
GENERATION_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")
# Temperature 0 = always pick the most likely next token (greedy), and a fixed seed pins
# any remaining sampling randomness. Together they make the same prompt give the same
# answer, so `python main.py evaluate` scores can be compared between changes.
OLLAMA_TEMPERATURE = float(os.getenv("OLLAMA_TEMPERATURE", "0"))
OLLAMA_SEED = int(os.getenv("OLLAMA_SEED", "42"))

# --- API server ---
# When set, /ask requires `Authorization: Bearer <API_TOKEN>`. Leave unset for local-only use.
API_TOKEN = os.getenv("API_TOKEN")
# Used by `python api.py`. 0.0.0.0 lets a real iPhone on the same Wi-Fi connect;
# set API_HOST=127.0.0.1 to accept only connections from this Mac (simulator still works).
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))
# Print each /ask question, answer, sources and response JSON in the server terminal.
DEBUG_LOG = os.getenv("DEBUG_LOG", "true").lower() in ("1", "true", "yes")

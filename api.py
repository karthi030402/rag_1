"""HTTP API for the textbook RAG system, so clients like the SwiftUI app can ask questions.

Run (either works — both start the same server):
    python api.py                                  # host/port from API_HOST / API_PORT
    uvicorn api:app --host 0.0.0.0 --port 8000

Interactive docs at http://localhost:8000/docs

Retrieval defaults come from RETRIEVAL_MODE / RERANKER (env or .env), e.g.
    RETRIEVAL_MODE=hybrid RERANKER=bge python api.py
and a single /ask request can override them with the optional fields
    {"question": "...", "retrieval": "hybrid", "rerank": "bge"}
"""

import logging
import time
from contextlib import asynccontextmanager
from typing import List, Literal, Optional, get_args

import requests
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

from src import config
from src.generator import GenerationError
from src.pipeline import ask
from src.retriever import RERANKERS, RETRIEVAL_MODES, IndexNotBuiltError

# uvicorn configures this logger, so messages show up in the server's terminal.
logger = logging.getLogger("uvicorn.error")

# Allowed values for the optional /ask fields. Written out because type checkers
# need literal values here; the asserts stop them drifting from src/retriever.py.
RetrievalMode = Literal["dense", "hybrid"]
Reranker = Literal["none", "minilm", "bge"]
assert get_args(RetrievalMode) == RETRIEVAL_MODES, RETRIEVAL_MODES
assert get_args(Reranker) == RERANKERS, RERANKERS


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Server-wide defaults (RETRIEVAL_MODE / RERANKER env vars); a request can override them.
    logger.info("Default retrieval: %s, rerank: %s", config.RETRIEVAL_MODE, config.RERANKER)
    yield


app = FastAPI(title="Textbook RAG API", lifespan=lifespan)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log every request's final HTTP status and how long it took."""
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info(
        "%s %s -> HTTP %d (%.0f ms)",
        request.method, request.url.path, response.status_code, elapsed_ms,
    )
    return response


def require_token(authorization: str = Header(default="")) -> None:
    """If API_TOKEN is set, require `Authorization: Bearer <token>`; otherwise stay open (local dev)."""
    if config.API_TOKEN and authorization != f"Bearer {config.API_TOKEN}":
        raise HTTPException(status_code=401, detail="Missing or invalid API token.")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    # Optional overrides, for comparing modes without restarting. Clients that send
    # only `question` get the server's defaults. Invalid values get HTTP 422.
    retrieval: Optional[RetrievalMode] = Field(
        None, description="dense | hybrid. Omit to use the server default (RETRIEVAL_MODE)."
    )
    rerank: Optional[Reranker] = Field(
        None,
        description="none | minilm | bge. Omit to use the server default (RERANKER). "
        "The first request with a reranker loads its model, which takes a few seconds.",
    )


class Source(BaseModel):
    text: str
    source: str
    page: int
    distance: float
    similarity: float = Field(..., description="Cosine similarity to the question, 0–100 (%)")
    section: str = Field(
        "", description='Chapter and section title, e.g. "Chapter 2: Distributions › 2.1 Histograms" '
                        '("" unless indexed with CHUNK_STRATEGY=structural)'
    )


class AskResponse(BaseModel):
    answer: str
    sources: List[Source]


@app.get("/health")
def health() -> dict:
    """Checks the server is up and the configured generation backend is actually usable.

    Any response at all proves uvicorn + FastAPI are running. For Ollama it also
    confirms the server is reachable and the configured model has been pulled;
    for Claude it only reports the configured model (validating the key would
    cost an API call on every health check).
    """
    if config.ANTHROPIC_API_KEY:
        return {"status": "ok", "backend": "claude", "model": config.GENERATION_MODEL}

    try:
        r = requests.get(f"{config.OLLAMA_BASE_URL}/api/tags", timeout=2)
        r.raise_for_status()
        pulled = {m["name"] for m in r.json().get("models", [])}
    except requests.exceptions.RequestException as e:
        raise HTTPException(
            status_code=503, detail=f"Ollama is not reachable at {config.OLLAMA_BASE_URL}."
        ) from e

    if config.OLLAMA_MODEL not in pulled:
        raise HTTPException(
            status_code=503,
            detail=f"Model '{config.OLLAMA_MODEL}' is not pulled. Run: ollama pull {config.OLLAMA_MODEL}",
        )
    return {"status": "ok", "backend": "ollama", "model": config.OLLAMA_MODEL}


# Plain `def` (not async): ask() blocks on embedding + LLM calls, so FastAPI
# runs it in a worker thread instead of stalling the event loop.
@app.post("/ask", response_model=AskResponse, dependencies=[Depends(require_token)])
def ask_endpoint(req: AskRequest) -> AskResponse:
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question must not be blank.")
    mode = req.retrieval or config.RETRIEVAL_MODE
    reranker = req.rerank or config.RERANKER
    try:
        # Passed as arguments, not written to config, so concurrent requests
        # with different modes don't affect each other.
        response = AskResponse(**ask(question, mode=mode, reranker=reranker))
    except IndexNotBuiltError as e:
        logger.warning("/ask failed (503) for %r: %s", question, e)
        raise HTTPException(status_code=503, detail=str(e)) from e
    except GenerationError as e:
        logger.warning("/ask failed (%d) for %r: %s", e.status_code, question, e)
        raise HTTPException(status_code=e.status_code, detail=str(e)) from e

    if config.DEBUG_LOG:
        _log_answer(question, response, f"{mode}, rerank: {reranker}")
    return response


def _log_answer(question: str, response: AskResponse, retrieval: str) -> None:
    """Print the question, answer, sources and the exact JSON body about to be sent."""
    sources = "\n".join(
        f"  {i}. {s.source} p.{s.page} ({s.similarity:.1f}% match, distance {s.distance:.3f})  "
        f"\"{' '.join(s.text.split())[:80]}...\""
        for i, s in enumerate(response.sources, start=1)
    )
    logger.info(
        "\n========== /ask ==========\n"
        "Question: %s\n"
        "Retrieval: %s\n\n"
        "Answer:\n%s\n\n"
        "Sources:\n%s\n\n"
        "Response JSON:\n%s\n"
        "==========================",
        question, retrieval, response.answer, sources, response.model_dump_json(indent=2),
    )


if __name__ == "__main__":
    # Only runs for `python api.py`; when uvicorn imports this module, __name__ is "api".
    import uvicorn

    uvicorn.run("api:app", host=config.API_HOST, port=config.API_PORT)

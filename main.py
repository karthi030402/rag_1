"""CLI entry point for the textbook RAG system.

Commands
  Command    What it does                                      Example
  ---------  ------------------------------------------------  --------------------------------------------
  index      Rebuild the vector index from every PDF in data/  python main.py index
  add        Index one new PDF (already in data/)              python main.py add data/thinkbayes.pdf
  ask        Ask one question, print answer + sources          python main.py ask "What is a tuple?"
  chat       Interactive Q&A loop (type 'exit' to quit)        python main.py chat
  evaluate   Score retrieval + answers on the golden set       python main.py evaluate

Chunking option (index and add only; changes what is stored)
  Option              Values                         Default                    What it does
  ------------------  -----------------------------  -------------------------  ------------------------------------
  --chunking          sentence | structural | fixed  CHUNK_STRATEGY (sentence)  sentence = whole sentences per page;
                                                                                structural = per book section, each
                                                                                chunk embedded with its section title;
                                                                                fixed = character window

  e.g.  python main.py index --chunking structural
        python main.py add data/newbook.pdf    (uses the index's chunking automatically)

Retrieval options (ask, chat and evaluate only; no re-index needed)
  Option              Values               Default                 What it does
  ------------------  -------------------  ----------------------  ----------------------------------------------
  --retrieval         dense | hybrid       RETRIEVAL_MODE (dense)  dense = embeddings only;
                                                                   hybrid = embeddings + BM25 keywords (RRF)
  --rerank            none | minilm | bge  RERANKER (none)         cross-encoder rescores the top 20, keeps 4

Combinations (each works with ask, chat or evaluate)
  Retrieval  Rerank  Command
  ---------  ------  ----------------------------------------------------------------
  dense      none    python main.py ask "What is a tuple?"                    (default)
  hybrid     none    python main.py ask --retrieval hybrid "What is a tuple?"
  dense      minilm  python main.py ask --rerank minilm "What is a tuple?"
  dense      bge     python main.py ask --rerank bge "What is a tuple?"
  hybrid     minilm  python main.py ask --retrieval hybrid --rerank minilm "What is a tuple?"
  hybrid     bge     python main.py ask --retrieval hybrid --rerank bge "What is a tuple?"

  e.g.  python main.py chat --retrieval hybrid
        python main.py evaluate --rerank bge

Defaults come from the RETRIEVAL_MODE / RERANKER environment variables (or .env);
a flag overrides them for that run. Results for each combination: docs/EVALUATION_LOG.md
(Entries 10-16). Run `python main.py <command> -h` for a command's own options.
"""

import argparse
from pathlib import Path

from src import config
from src.chunker import CHUNK_STRATEGIES
from src.pipeline import add_book, ask, build_index
from src.retriever import RERANKERS, RETRIEVAL_MODES
from src.vector_store import get_collection, indexed_chunk_strategy


def cmd_index(args) -> None:
    if args.chunking:
        config.CHUNK_STRATEGY = args.chunking
    print(f"Building index from PDFs in data/ (chunking: {config.CHUNK_STRATEGY}) ...")
    n_chunks = build_index()
    print(f"Done. Indexed {n_chunks} chunks.")


def cmd_add(args) -> None:
    pdf_path = Path(args.pdf).resolve()
    if pdf_path.suffix.lower() != ".pdf" or not pdf_path.is_file():
        raise SystemExit(f"Not a PDF file: {args.pdf}")
    if pdf_path.parent != config.DATA_DIR.resolve():
        raise SystemExit(f"Put the PDF in {config.DATA_DIR} first, so a full `index` keeps it too.")

    # A new book must be chunked like the ones already indexed, or the collection
    # would mix two kinds of chunks (and the evaluation would measure neither).
    stored = indexed_chunk_strategy(get_collection())
    if args.chunking and stored and args.chunking != stored:
        raise SystemExit(
            f"The index was built with --chunking {stored}. To switch, rebuild it: "
            f"python main.py index --chunking {args.chunking}"
        )
    config.CHUNK_STRATEGY = args.chunking or stored or config.CHUNK_STRATEGY

    print(f"Adding {pdf_path.name} (chunking: {config.CHUNK_STRATEGY}) ...")
    n_chunks = add_book(pdf_path)
    if n_chunks is None:
        print(f"{pdf_path.name} is already indexed. To replace it, run `python main.py index`.")
    else:
        print(f"Done. Added {n_chunks} chunks.")


def _print_result(result: dict) -> None:
    print("\nAnswer:\n" + result["answer"])
    print("\nSources:")
    for c in result["sources"]:
        section = f", {c['section']}" if c.get("section") else ""
        print(f"  - {c['source']}, page {c['page']}{section} ({c['similarity']:.1f}% match, distance={c['distance']:.3f})")


def cmd_ask(args) -> None:
    _print_result(ask(args.question))


def cmd_evaluate(_args) -> None:
    from src.evaluator import run_evaluation

    chunking = indexed_chunk_strategy(get_collection()) or "unrecorded"
    print(
        f"Running evaluation against the golden set "
        f"(chunking: {chunking}, retrieval: {config.RETRIEVAL_MODE}, rerank: {config.RERANKER})...\n"
    )
    report = run_evaluation()

    r = report["retrieval"]
    print(
        f"Retrieval — by page:    Hit Rate: {r['page_hit_rate']:.2%}   MRR: {r['page_mrr']:.3f}\n"
        f"           by content: Hit Rate: {r['content_hit_rate']:.2%}   MRR: {r['content_mrr']:.3f}"
    )
    print(f"  content hits by type: {r['content_hits_by_type']}   by book: {r['content_hits_by_book']}")
    for q in r["per_question"]:
        page_status = f"HIT (rank {q['page_rank']})" if q["page_hit"] else "MISS"
        content_status = f"HIT (rank {q['content_rank']})" if q["content_hit"] else "MISS"
        # Pages from the expected book print as plain numbers; others name their book.
        got = ", ".join(
            str(page) if source == q["book"] else f"{Path(source).stem}:{page}"
            for source, page in q["retrieved"]
        )
        print(
            f"  page:[{page_status}] content:[{content_status}] \"{q['question']}\" "
            f"— expected {Path(q['book']).stem} p.{q['expected_page']}, got [{got}]"
        )

    g = report["generation"]
    print(f"\nGeneration — Answer accuracy: {g['answer_accuracy']:.2%}")
    print(f"  passed by type: {g['passed_by_type']}   by book: {g['passed_by_book']}")
    for q in g["per_question"]:
        status = "PASS" if q["passed"] else "FAIL"
        print(f"  [{status}] ({q['type']}) \"{q['question']}\" — matched {q['matched_keywords']} of {q['expected_keywords']}")


def cmd_chat(_args) -> None:
    print("Textbook Q&A chat. Type 'exit' to quit.\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in ("exit", "quit"):
            break
        if not question:
            continue
        result = ask(question)
        pages = ", ".join(f"p.{c['page']}" for c in result["sources"])
        print(f"\nAssistant: {result['answer']}\n(sources: {pages})\n")


def main() -> None:
    # Show the module docstring's tables in `python main.py -h`, line breaks intact.
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Shared by the commands that retrieve. Indexing is the same for both modes:
    # the BM25 index is built from the stored chunks when first needed.
    retrieval = argparse.ArgumentParser(add_help=False)
    retrieval.add_argument(
        "--retrieval",
        choices=RETRIEVAL_MODES,
        default=None,
        help=f"dense = embeddings only; hybrid = embeddings + BM25 keywords "
             f"(default: {config.RETRIEVAL_MODE})",
    )
    retrieval.add_argument(
        "--rerank",
        choices=RERANKERS,
        default=None,
        help=f"rescore the top {config.RERANK_CANDIDATES} with a cross-encoder "
             f"(default: {config.RERANKER})",
    )

    # Shared by the commands that build chunks. Unlike --retrieval, this changes
    # what is stored, so it only takes effect when (re)indexing.
    chunking = argparse.ArgumentParser(add_help=False)
    chunking.add_argument(
        "--chunking",
        choices=CHUNK_STRATEGIES,
        default=None,
        help="sentence = sentences packed within each page; structural = within each "
             "book section, embedded with its title; fixed = character window "
             f"(index default: {config.CHUNK_STRATEGY}; add default: same as the index)",
    )

    subparsers.add_parser(
        "index", parents=[chunking], help="Build the vector index from PDFs in data/"
    ).set_defaults(func=cmd_index)

    add_parser = subparsers.add_parser("add", parents=[chunking], help="Index one new PDF without rebuilding")
    add_parser.add_argument("pdf", type=str)
    add_parser.set_defaults(func=cmd_add)

    ask_parser = subparsers.add_parser("ask", parents=[retrieval], help="Ask a single question")
    ask_parser.add_argument("question", type=str)
    ask_parser.set_defaults(func=cmd_ask)

    subparsers.add_parser("chat", parents=[retrieval], help="Interactive Q&A loop").set_defaults(func=cmd_chat)

    subparsers.add_parser(
        "evaluate", parents=[retrieval], help="Score retrieval + generation against the golden set"
    ).set_defaults(func=cmd_evaluate)

    args = parser.parse_args()
    # retrieve() reads these config values on every call, so setting them here
    # covers everything the command does (including the evaluator).
    if getattr(args, "retrieval", None):
        config.RETRIEVAL_MODE = args.retrieval
    if getattr(args, "rerank", None):
        config.RERANKER = args.rerank
    args.func(args)


if __name__ == "__main__":
    main()

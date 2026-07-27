"""Thin CLI over the ingest / retrieve / generate / eval pipeline.

    python -m src.cli ingest docs/attention-is-all-you-need.pdf
    python -m src.cli query "What are the two main components of the Transformer?"
    python -m src.cli eval synthetic_questions.txt
"""
import argparse
import logging

from src import config, eval as eval_
from src.generate import generate_answer
from src.ingest import run_ingestion_pipeline
from src.retrieve import load_vector_store, retrieve


def _cmd_ingest(args: argparse.Namespace) -> None:
    run_ingestion_pipeline(args.pdf_path, persist_directory=args.persist_dir, strategy=args.strategy)


def _cmd_query(args: argparse.Namespace) -> None:
    vectorstore = load_vector_store(args.persist_dir)
    chunks = retrieve(
        vectorstore, args.question, k=args.k, candidate_k=args.candidates, use_reranker=not args.no_rerank
    )
    answer = generate_answer(chunks, args.question)
    print(answer.format())


def _cmd_eval(args: argparse.Namespace) -> None:
    questions = eval_.load_questions(args.questions_path)
    results = eval_.evaluate(
        questions,
        persist_directory=args.persist_dir,
        k=args.k,
        candidate_k=args.candidates,
        use_reranker=not args.no_rerank,
    )
    eval_.export_results(results, filename=args.output)
    if args.markdown:
        eval_.export_markdown(results, filename=args.markdown)
    print(eval_.summarize(results))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag", description="Multimodal RAG pipeline CLI")
    parser.add_argument("-v", "--verbose", action="store_true", help="enable debug logging")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_ingest = subparsers.add_parser(
        "ingest", help="partition, chunk, summarize, and embed a PDF (re-runnable: skips already-embedded chunks)"
    )
    p_ingest.add_argument("pdf_path", help="path to the source PDF")
    p_ingest.add_argument("--persist-dir", default=config.DEFAULT_PERSIST_DIR, help="Chroma persist directory")
    p_ingest.add_argument(
        "--strategy",
        choices=["fast", "hi_res"],
        default=config.PARTITION_STRATEGY,
        help="fast: text layer only, no OCR/images (quick). hi_res: layout+OCR models, extracts tables/images (slow, default)",
    )
    p_ingest.set_defaults(func=_cmd_ingest)

    p_query = subparsers.add_parser("query", help="retrieve context and generate an answer")
    p_query.add_argument("question")
    p_query.add_argument("--persist-dir", default=config.DEFAULT_PERSIST_DIR, help="Chroma persist directory")
    p_query.add_argument("--k", type=int, default=config.DEFAULT_RETRIEVAL_K, help="number of chunks to keep after reranking")
    p_query.add_argument(
        "--candidates", type=int, default=config.RETRIEVAL_CANDIDATES_K, help="number of chunks to vector-search before reranking"
    )
    p_query.add_argument("--no-rerank", action="store_true", help="skip reranking, use raw vector-search top-k")
    p_query.set_defaults(func=_cmd_query)

    p_eval = subparsers.add_parser("eval", help="run a batch of questions and report answer coverage")
    p_eval.add_argument("questions_path", help="text file with numbered questions, one per line")
    p_eval.add_argument("--persist-dir", default=config.DEFAULT_PERSIST_DIR, help="Chroma persist directory")
    p_eval.add_argument("--k", type=int, default=config.DEFAULT_RETRIEVAL_K, help="number of chunks to keep after reranking")
    p_eval.add_argument(
        "--candidates", type=int, default=config.RETRIEVAL_CANDIDATES_K, help="number of chunks to vector-search before reranking"
    )
    p_eval.add_argument("--no-rerank", action="store_true", help="skip reranking, use raw vector-search top-k (for A/B comparison)")
    p_eval.add_argument("--output", default="eval_results.json", help="where to write results JSON")
    p_eval.add_argument("--markdown", default=None, help="also write a human-readable markdown report here (e.g. results/sample_qa.md)")
    p_eval.set_defaults(func=_cmd_eval)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s")
    args.func(args)


if __name__ == "__main__":
    main()

"""Lightweight end-to-end eval: run a list of questions through
retrieve -> generate and report whether each one produced a grounded,
cited answer.

There's no labeled ground truth for this pipeline yet, so this checks the
one thing we can check automatically: did retrieval return anything, and did
generation produce something other than the "not enough information"
fallback. Treat it as a smoke test, not an accuracy benchmark.
"""
import json
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List

from src import config
from src.generate import NO_ANSWER_MESSAGE, Source, generate_answer
from src.retrieve import load_vector_store, retrieve

logger = logging.getLogger(__name__)

_QUESTION_LINE = re.compile(r"^\s*\d+\.\s*(.+?)\s*$")


@dataclass
class EvalResult:
    question: str
    num_chunks_retrieved: int
    answer: str
    sources: List[Source]
    answered: bool


def load_questions(path: str) -> List[str]:
    """Parse numbered questions ("1. ...") out of a plain-text file."""
    questions = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            match = _QUESTION_LINE.match(line)
            if match:
                questions.append(match.group(1))
    return questions


def evaluate(
    questions: List[str],
    persist_directory: str = config.DEFAULT_PERSIST_DIR,
    k: int = config.DEFAULT_RETRIEVAL_K,
    candidate_k: int = config.RETRIEVAL_CANDIDATES_K,
    use_reranker: bool = True,
) -> List[EvalResult]:
    """Run each question through the pipeline and record whether it was answered.

    Run this once with use_reranker=True and once with False (same
    questions, same persisted store) to compare answer coverage with and
    without reranking.
    """
    vectorstore = load_vector_store(persist_directory)
    results = []

    for question in questions:
        chunks = retrieve(vectorstore, question, k=k, candidate_k=candidate_k, use_reranker=use_reranker)
        answer = generate_answer(chunks, question)
        answered = bool(chunks) and NO_ANSWER_MESSAGE not in answer.text
        results.append(
            EvalResult(
                question=question,
                num_chunks_retrieved=len(chunks),
                answer=answer.text,
                sources=answer.sources,
                answered=answered,
            )
        )
        logger.info("[%s] %s", "OK" if answered else "MISS", question)

    return results


def summarize(results: List[EvalResult]) -> str:
    total = len(results)
    answered = sum(1 for r in results if r.answered)
    return f"{answered}/{total} questions answered"


def export_results(results: List[EvalResult], filename: str = "eval_results.json") -> None:
    with open(filename, "w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in results], f, indent=2, ensure_ascii=False)
    logger.info("Wrote eval results to %s", filename)


def to_markdown(results: List[EvalResult], title: str = "Sample Q&A") -> str:
    lines = [f"# {title}", "", f"**Coverage:** {summarize(results)}", ""]
    for r in results:
        lines.append(f"## {r.question}")
        lines.append("")
        lines.append(r.answer)
        lines.append("")
        if r.sources:
            lines.append("**Sources:**")
            for s in r.sources:
                page = f"p. {s.page_number}" if s.page_number is not None else "page unknown"
                chunk_ref = (s.chunk_hash or "unknown")[:8]
                lines.append(f"- [{s.index}] {page} (chunk `{chunk_ref}`): {s.preview}")
            lines.append("")
    return "\n".join(lines)


def export_markdown(results: List[EvalResult], filename: str = "results/sample_qa.md", title: str = "Sample Q&A") -> None:
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(to_markdown(results, title=title), encoding="utf-8")
    logger.info("Wrote markdown report to %s", filename)

"""Generation: turn retrieved chunks + a query into a grounded, cited answer.

Every chunk sent to the LLM is numbered ("Document 1", "Document 2", ...)
and the model is instructed to cite those numbers inline (e.g. "[1]"). The
Answer returned alongside that text also carries a `sources` list built
directly from chunk metadata (page number, content hash) - not from
anything the model said - so the citation trail doesn't depend on the LLM
getting it right.
"""
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from src import config

logger = logging.getLogger(__name__)

NO_ANSWER_MESSAGE = (
    "I don't have enough information to answer that question based on the "
    "provided documents."
)


@dataclass
class Source:
    index: int
    page_number: Optional[int]
    chunk_hash: Optional[str]
    preview: str


@dataclass
class Answer:
    text: str
    sources: List[Source] = field(default_factory=list)

    def format(self) -> str:
        """Render as plain text with a trailing Sources list."""
        if not self.sources:
            return self.text
        lines = [self.text, "", "Sources:"]
        for s in self.sources:
            page = f"p. {s.page_number}" if s.page_number is not None else "page unknown"
            chunk_ref = s.chunk_hash[:8] if s.chunk_hash else "unknown"
            lines.append(f"  [{s.index}] {page} (chunk {chunk_ref}): {s.preview}")
        return "\n".join(lines)


def _preview(raw_text: str, length: int = 120) -> str:
    text = " ".join(raw_text.split())
    return text[:length] + ("..." if len(text) > length else "")


def _raw_text(chunk: Document) -> str:
    if "original_content" in chunk.metadata:
        return json.loads(chunk.metadata["original_content"]).get("raw_text", chunk.page_content)
    return chunk.page_content


def _build_sources(chunks: List[Document]) -> List[Source]:
    return [
        Source(
            index=i,
            page_number=chunk.metadata.get("page_number"),
            chunk_hash=chunk.metadata.get("chunk_hash"),
            preview=_preview(_raw_text(chunk)),
        )
        for i, chunk in enumerate(chunks, start=1)
    ]


def _build_message_content(chunks: List[Document], query: str) -> List[Dict[str, Any]]:
    prompt_text = (
        f"Based on the following numbered documents, answer this question: {query}\n\n"
        "Cite the document number(s) each claim is drawn from inline, e.g. [1] or [1][2]. "
        "Only cite documents you actually used.\n\nCONTENT TO ANALYZE:\n"
    )

    for i, chunk in enumerate(chunks, start=1):
        prompt_text += f"--- Document {i} ---\n"

        if "original_content" in chunk.metadata:
            original_data = json.loads(chunk.metadata["original_content"])

            raw_text = original_data.get("raw_text", "")
            if raw_text:
                prompt_text += f"TEXT:\n{raw_text}\n\n"

            tables_html = original_data.get("tables_html", [])
            if tables_html:
                prompt_text += "TABLES:\n"
                for j, table in enumerate(tables_html):
                    prompt_text += f"Table {j + 1}:\n{table}\n\n"

        prompt_text += "\n"

    prompt_text += (
        "\nPlease provide a clear, comprehensive answer using the text, tables, and images "
        f'above. If the documents don\'t contain sufficient information, say "{NO_ANSWER_MESSAGE}"'
        "\n\nANSWER:"
    )

    message_content: List[Dict[str, Any]] = [{"type": "text", "text": prompt_text}]

    images_added = 0
    for i, chunk in enumerate(chunks, start=1):
        if images_added >= config.MAX_PROMPT_IMAGES:
            break
        if "original_content" not in chunk.metadata:
            continue

        images_base64 = json.loads(chunk.metadata["original_content"]).get("images_base64", [])
        if not images_base64:
            continue

        message_content.append({"type": "text", "text": f"[Image(s) from Document {i}]"})
        for image_base64 in images_base64:
            if images_added >= config.MAX_PROMPT_IMAGES:
                break
            message_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"},
                }
            )
            images_added += 1

    return message_content


def generate_answer(chunks: List[Document], query: str) -> Answer:
    """Generate a final answer to `query`, grounded in and citing the given chunks."""
    sources = _build_sources(chunks)
    try:
        llm = ChatOpenAI(model=config.LLM_MODEL, temperature=0)
        message = HumanMessage(content=_build_message_content(chunks, query))
        response = llm.invoke([message])
        return Answer(text=response.content, sources=sources)
    except Exception:
        logger.exception("Answer generation failed")
        return Answer(text="Sorry, I encountered an error while generating the answer.", sources=sources)

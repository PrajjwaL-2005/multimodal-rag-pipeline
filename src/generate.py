"""Generation: turn retrieved chunks + a query into a grounded answer."""
import json
import logging
from typing import Any, Dict, List

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from src import config

logger = logging.getLogger(__name__)

NO_ANSWER_MESSAGE = (
    "I don't have enough information to answer that question based on the "
    "provided documents."
)


def _build_message_content(chunks: List[Document], query: str) -> List[Dict[str, Any]]:
    prompt_text = f"Based on the following documents, please answer this question: {query}\n\nCONTENT TO ANALYZE:\n"

    images_base64: List[str] = []
    for i, chunk in enumerate(chunks):
        prompt_text += f"--- Document {i + 1} ---\n"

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

            images_base64.extend(original_data.get("images_base64", []))

        prompt_text += "\n"

    prompt_text += (
        "\nPlease provide a clear, comprehensive answer using the text, tables, "
        f"and images above. If the documents don't contain sufficient information "
        f'to answer the question, say "{NO_ANSWER_MESSAGE}"\n\nANSWER:'
    )

    message_content: List[Dict[str, Any]] = [{"type": "text", "text": prompt_text}]
    for image_base64 in images_base64:
        message_content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"},
            }
        )
    return message_content


def generate_answer(chunks: List[Document], query: str) -> str:
    """Generate a final answer to `query`, grounded in the given chunks."""
    try:
        llm = ChatOpenAI(model=config.LLM_MODEL, temperature=0)
        message = HumanMessage(content=_build_message_content(chunks, query))
        response = llm.invoke([message])
        return response.content
    except Exception:
        logger.exception("Answer generation failed")
        return "Sorry, I encountered an error while generating the answer."

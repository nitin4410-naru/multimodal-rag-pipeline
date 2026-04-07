"""Answer generation using retrieved multimodal context and Groq."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from config import GROQ_API_KEY, GROQ_BASE_URL, GROQ_REQUEST_TIMEOUT, LLM_MODEL, LLM_MODEL_TEXT
from src.summarizer import ChunkSummarizer
from src.utils import setup_logging

logger = setup_logging()

ANSWER_SYSTEM_PROMPT = (
    "You are a research assistant. Answer the question using ONLY the provided context. "
    "Cite your sources by referencing page numbers and section titles. If the context "
    "doesn't contain the answer, say so clearly. Be precise and detailed."
)


class AnswerGenerator:
    """Generate final answers from retrieved context."""

    def __init__(self) -> None:
        self.vision_llm = ChatGroq(
            api_key=GROQ_API_KEY,
            base_url=GROQ_BASE_URL,
            model=LLM_MODEL,
            temperature=0,
            timeout=GROQ_REQUEST_TIMEOUT,
            max_retries=0,
        )
        self.text_llm = ChatGroq(
            api_key=GROQ_API_KEY,
            base_url=GROQ_BASE_URL,
            model=LLM_MODEL_TEXT,
            temperature=0,
            timeout=GROQ_REQUEST_TIMEOUT,
            max_retries=0,
        )
        self.summarizer = ChunkSummarizer()

    @staticmethod
    def _text_context(query: str, results: list[dict[str, Any]]) -> str:
        context_blocks: list[str] = [f"Question: {query}", "", "Context:"]
        for index, result in enumerate(results, start=1):
            context_blocks.extend(
                [
                    f"Chunk {index}",
                    f"Section title: {result.get('title', 'Untitled Section')}",
                    f"Source pages: {result.get('source_pages', [])}",
                    f"Summary: {result.get('summary', '')}",
                    f"Raw text: {result.get('raw_text', '')}",
                    "Raw tables:",
                    "\n\n".join(result.get("raw_tables", [])) or "None",
                    "",
                ]
            )
        return "\n".join(context_blocks).strip()

    def generate_answer(self, query: str, results: list[dict[str, Any]]) -> str:
        """Generate an answer with multimodal context and text-only fallback."""
        multimodal_content: list[dict[str, Any]] = [{"type": "text", "text": self._text_context(query, results)}]
        for result in results:
            for image_base64 in result.get("raw_images_base64", []):
                multimodal_content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{image_base64}"},
                    }
                )

        try:
            return self.summarizer._invoke_with_retries(
                self.vision_llm,
                [
                    SystemMessage(content=ANSWER_SYSTEM_PROMPT),
                    HumanMessage(content=multimodal_content),
                ],
            )
        except Exception as exc:  # pragma: no cover - network/API behavior
            logger.warning("Vision answer generation failed. Retrying with text-only context. Error: %s", exc)
            return self.summarizer._invoke_with_retries(
                self.text_llm,
                [
                    SystemMessage(content=ANSWER_SYSTEM_PROMPT),
                    HumanMessage(content=self._text_context(query, results)),
                ],
            )

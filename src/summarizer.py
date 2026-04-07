"""Chunk summarization using Groq LLMs with multimodal fallback handling."""

from __future__ import annotations

import time
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from config import (
    GROQ_API_KEY,
    GROQ_BASE_URL,
    GROQ_FREE_TIER_DELAY_SECONDS,
    GROQ_MAX_RETRIES,
    GROQ_REQUEST_TIMEOUT,
    GROQ_RETRY_DELAY_SECONDS,
    LLM_MODEL,
    LLM_MODEL_TEXT,
)
from src.utils import format_table_as_markdown, guess_mime_type, setup_logging

logger = setup_logging()

SUMMARY_SYSTEM_PROMPT = (
    "Summarize all content including text, images, and tables into a comprehensive "
    "text summary that captures all key information, data points, and relationships. "
    "Be detailed and preserve numbers, configurations, and specific values."
)


class ChunkSummarizer:
    """Summarizes document chunks with multimodal Groq calls and text-only fallback."""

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

    @staticmethod
    def _collect_raw_content(chunk: dict[str, Any]) -> dict[str, Any]:
        text_parts: list[str] = []
        table_parts: list[str] = []
        image_payloads: list[dict[str, str]] = []
        image_base64s: list[str] = []
        pages = set()

        for element in chunk.get("elements", []):
            metadata = element.get("metadata", {})
            page_number = metadata.get("page_number")
            if isinstance(page_number, int):
                pages.add(page_number)

            element_type = element.get("type")
            if element_type in {"NarrativeText", "Title"} and element.get("text"):
                text_parts.append(element["text"])
            elif element_type == "Table":
                table_markdown = format_table_as_markdown(element.get("table_html", "") or element.get("text", ""))
                if table_markdown:
                    table_parts.append(table_markdown)
            elif element_type == "Image" and element.get("image_base64"):
                image_base64 = element["image_base64"]
                image_base64s.append(image_base64)
                mime_type = guess_mime_type(metadata.get("image_path", ""))
                image_payloads.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime_type};base64,{image_base64}"},
                    }
                )

        return {
            "text": "\n\n".join(text_parts).strip(),
            "tables": table_parts,
            "images": image_payloads,
            "image_base64s": image_base64s,
            "source_pages": sorted(pages),
        }

    def _invoke_with_retries(self, llm: ChatGroq, messages: list[Any]) -> str:
        last_error: Exception | None = None
        for attempt in range(1, GROQ_MAX_RETRIES + 1):
            try:
                response = llm.invoke(messages)
                time.sleep(GROQ_FREE_TIER_DELAY_SECONDS)
                content = response.content
                if isinstance(content, list):
                    return "\n".join(str(item) for item in content)
                return str(content).strip()
            except Exception as exc:  # pragma: no cover - network/API behavior
                last_error = exc
                logger.warning("Groq call failed on attempt %s/%s: %s", attempt, GROQ_MAX_RETRIES, exc)
                if attempt < GROQ_MAX_RETRIES:
                    time.sleep(GROQ_RETRY_DELAY_SECONDS * attempt)
        raise RuntimeError(f"Groq call failed after {GROQ_MAX_RETRIES} attempts: {last_error}") from last_error

    def summarize_chunk(self, chunk: dict[str, Any]) -> dict[str, Any]:
        """Summarize a chunk and return normalized storage-ready payload."""
        raw_content = self._collect_raw_content(chunk)
        chunk_type = chunk.get("chunk_type", "text_only")

        if chunk_type == "text_only":
            summary = raw_content["text"]
            return {
                "title": chunk.get("title", "Untitled Section"),
                "summary": summary,
                "raw_content": raw_content,
                "chunk_type": chunk_type,
                "source_pages": raw_content["source_pages"],
            }

        multimodal_user_content: list[dict[str, Any]] = []
        if raw_content["text"]:
            multimodal_user_content.append({"type": "text", "text": raw_content["text"]})
        if raw_content["tables"]:
            multimodal_user_content.append(
                {
                    "type": "text",
                    "text": "Tables:\n\n" + "\n\n".join(raw_content["tables"]),
                }
            )
        multimodal_user_content.extend(raw_content["images"])

        try:
            summary = self._invoke_with_retries(
                self.vision_llm,
                [
                    SystemMessage(content=SUMMARY_SYSTEM_PROMPT),
                    HumanMessage(content=multimodal_user_content),
                ],
            )
        except Exception as exc:  # pragma: no cover - network/API behavior
            logger.warning(
                "Vision summarization failed for chunk '%s'. Falling back to text-only model. Error: %s",
                chunk.get("title", "Untitled Section"),
                exc,
            )
            fallback_text = raw_content["text"]
            if raw_content["tables"]:
                fallback_text = (
                    f"{fallback_text}\n\nTables:\n" + "\n\n".join(raw_content["tables"])
                    if fallback_text
                    else "Tables:\n" + "\n\n".join(raw_content["tables"])
                )
            fallback_text = (
                f"{fallback_text}\n\nWarning: image content was summarized from surrounding context only."
            )
            summary = self._invoke_with_retries(
                self.text_llm,
                [
                    SystemMessage(content=SUMMARY_SYSTEM_PROMPT),
                    HumanMessage(content=fallback_text),
                ],
            )

        return {
            "title": chunk.get("title", "Untitled Section"),
            "summary": summary,
            "raw_content": raw_content,
            "chunk_type": chunk_type,
            "source_pages": raw_content["source_pages"],
        }

    def summarize_chunks(self, chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Summarize all chunks in sequence."""
        results: list[dict[str, Any]] = []
        for index, chunk in enumerate(chunks, start=1):
            logger.info("Summarizing chunk %s/%s: %s", index, len(chunks), chunk.get("title", "Untitled"))
            results.append(self.summarize_chunk(chunk))
        return results

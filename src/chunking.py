"""Chunking logic for grouping PDF elements by title."""

from __future__ import annotations

from typing import Any

from config import CHUNK_MAX_CHARS


def _element_text_length(element: dict[str, Any]) -> int:
    text = element.get("text", "") or ""
    table_html = element.get("table_html", "") or ""
    return len(text) + len(table_html)


def _chunk_type(elements: list[dict[str, Any]]) -> str:
    return "hybrid" if any(el.get("type") in {"Image", "Table"} for el in elements) else "text_only"


def _build_chunk(title: str, elements: list[dict[str, Any]]) -> dict[str, Any]:
    pages = sorted(
        {
            page
            for element in elements
            for page in [element.get("metadata", {}).get("page_number")]
            if isinstance(page, int)
        }
    )
    return {
        "title": title,
        "elements": elements,
        "chunk_type": _chunk_type(elements),
        "source_pages": pages,
    }


def _split_large_chunk(title: str, elements: list[dict[str, Any]], max_characters: int) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    current_elements: list[dict[str, Any]] = []
    current_length = 0
    part_number = 1

    for element in elements:
        element_length = _element_text_length(element)
        exceeds_limit = current_elements and current_length + element_length > max_characters
        if exceeds_limit:
            chunk_title = f"{title} (Part {part_number})" if len(chunks) or len(elements) > 1 else title
            chunks.append(_build_chunk(chunk_title, current_elements))
            current_elements = []
            current_length = 0
            part_number += 1

        current_elements.append(element)
        current_length += element_length

    if current_elements:
        chunk_title = f"{title} (Part {part_number})" if chunks else title
        chunks.append(_build_chunk(chunk_title, current_elements))

    return chunks


def chunk_by_title(
    elements: list[dict[str, Any]],
    max_characters: int = CHUNK_MAX_CHARS,
) -> list[dict[str, Any]]:
    """Group elements under the nearest title and split large chunks on boundaries."""
    grouped: list[tuple[str, list[dict[str, Any]]]] = []
    current_title = "Introduction"
    current_elements: list[dict[str, Any]] = []

    for element in elements:
        if element.get("type") == "Title":
            if current_elements:
                grouped.append((current_title, current_elements))
            current_title = element.get("text", "").strip() or "Untitled Section"
            current_elements = [element]
            continue
        current_elements.append(element)

    if current_elements:
        grouped.append((current_title, current_elements))

    chunks: list[dict[str, Any]] = []
    for title, section_elements in grouped:
        chunks.extend(_split_large_chunk(title, section_elements, max_characters=max_characters))

    return chunks

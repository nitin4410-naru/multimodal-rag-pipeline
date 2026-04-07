"""Utility helpers shared across the multi-modal RAG pipeline."""

from __future__ import annotations

import base64
import html
import json
import logging
import re
from json import JSONDecoder
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from config import GROQ_API_KEY


LOGGER_NAME = "multimodal_rag"


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure and return the project logger."""
    logger = logging.getLogger(LOGGER_NAME)
    if not logger.handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )
        logger.setLevel(level)
    return logger


def validate_env() -> None:
    """Validate required environment variables."""
    if not GROQ_API_KEY or GROQ_API_KEY == "your_groq_api_key_here":
        raise EnvironmentError(
            "GROQ_API_KEY is missing. Add a valid key to your .env file before running the pipeline."
        )


def encode_image_to_base64(image_path: str | Path) -> str:
    """Read an image from disk and return a base64-encoded string."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")

    return base64.b64encode(path.read_bytes()).decode("utf-8")


def decode_base64_to_image(base64_str: str, output_path: str | Path) -> Path:
    """Decode a base64 image string and write it to disk."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(base64.b64decode(base64_str))
    return output


def guess_mime_type(image_path: str | Path) -> str:
    """Guess the MIME type for a supported image file."""
    suffix = Path(image_path).suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if suffix == ".gif":
        return "image/gif"
    if suffix == ".webp":
        return "image/webp"
    return "image/png"


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


class _TableHTMLParser(HTMLParser):
    """A small HTML table parser that converts table cells into row data."""

    def __init__(self) -> None:
        super().__init__()
        self.in_cell = False
        self.current_cell: list[str] = []
        self.current_row: list[str] = []
        self.rows: list[list[str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"td", "th"}:
            self.in_cell = True
            self.current_cell = []
        elif tag == "tr":
            self.current_row = []

    def handle_endtag(self, tag: str) -> None:
        if tag in {"td", "th"}:
            self.in_cell = False
            self.current_row.append(_normalize_text("".join(self.current_cell)))
        elif tag == "tr" and self.current_row:
            self.rows.append(self.current_row)
            self.current_row = []

    def handle_data(self, data: str) -> None:
        if self.in_cell:
            self.current_cell.append(data)


def format_table_as_markdown(table_html: str) -> str:
    """Convert a simple HTML table into GitHub-flavored markdown."""
    if not table_html:
        return ""

    parser = _TableHTMLParser()
    parser.feed(table_html)
    rows = [row for row in parser.rows if any(cell for cell in row)]
    if not rows:
        cleaned = _normalize_text(re.sub(r"<[^>]+>", " ", html.unescape(table_html)))
        return cleaned

    header = rows[0]
    width = len(header)
    normalized_rows: list[list[str]] = []
    for row in rows:
        padded = row + [""] * max(0, width - len(row))
        normalized_rows.append(padded[:width])

    header_line = "| " + " | ".join(header) + " |"
    separator_line = "| " + " | ".join(["---"] * width) + " |"
    body_lines = ["| " + " | ".join(row) + " |" for row in normalized_rows[1:]]
    return "\n".join([header_line, separator_line, *body_lines]) if body_lines else "\n".join(
        [header_line, separator_line]
    )


def safe_json_dumps(value: Any) -> str:
    """Serialize values for Chroma metadata storage."""
    return json.dumps(value, ensure_ascii=True)


def safe_json_loads(value: str | None, default: Any) -> Any:
    """Deserialize JSON metadata with a safe default."""
    if not value:
        return default
    cleaned = value.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    decoder = JSONDecoder()
    for candidate in (cleaned, *re.findall(r"\{.*?\}|\[.*?\]", cleaned, flags=re.DOTALL)):
        try:
            parsed, _ = decoder.raw_decode(candidate)
            return parsed
        except json.JSONDecodeError:
            continue

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return default

"""PDF partitioning utilities built on Unstructured."""

from __future__ import annotations

import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from unstructured.partition.pdf import partition_pdf

from config import EXTRACTED_IMAGE_DIRNAME
from src.utils import encode_image_to_base64, setup_logging

logger = setup_logging()

SUPPORTED_TYPES = {"NarrativeText", "Title", "Image", "Table"}


def _metadata_to_dict(metadata: Any) -> dict[str, Any]:
    if metadata is None:
        return {}

    if hasattr(metadata, "to_dict"):
        data = metadata.to_dict()
    elif hasattr(metadata, "__dict__"):
        data = {key: value for key, value in vars(metadata).items() if not key.startswith("_")}
    else:
        data = {}

    coordinates = data.get("coordinates")
    if coordinates is not None:
        if hasattr(coordinates, "to_dict"):
            data["coordinates"] = coordinates.to_dict()
        elif hasattr(coordinates, "__dict__"):
            data["coordinates"] = {
                key: value for key, value in vars(coordinates).items() if not key.startswith("_")
            }
    return data


def _resolve_image_path(metadata: dict[str, Any], image_output_dir: Path) -> Path | None:
    candidates = [
        metadata.get("image_path"),
        metadata.get("image_path_uri"),
        metadata.get("filename"),
    ]
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate)
        if not path.is_absolute():
            path = image_output_dir / path.name
        if path.exists() and path.is_file() and path.suffix.lower() in {
            ".png",
            ".jpg",
            ".jpeg",
            ".gif",
            ".webp",
        }:
            return path

    extracted_files = sorted(image_output_dir.glob("*"))
    for path in extracted_files:
        if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".webp"}:
            return path
    return None


def partition_document(pdf_path: str | Path) -> list[dict[str, Any]]:
    """Partition a PDF into structured elements with optional image payloads."""
    pdf_file = Path(pdf_path)
    if not pdf_file.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_file}")

    image_output_dir = pdf_file.parent / EXTRACTED_IMAGE_DIRNAME / pdf_file.stem
    if image_output_dir.exists():
        shutil.rmtree(image_output_dir)
    image_output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Partitioning PDF with hi_res strategy: %s", pdf_file)
    elements = partition_pdf(
        filename=str(pdf_file),
        strategy="hi_res",
        infer_table_structure=True,
        extract_images_in_pdf=True,
        extract_image_block_types=["Image", "Table"],
        extract_image_block_to_payload=False,
        extract_image_block_output_dir=str(image_output_dir),
    )

    parsed_elements: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()

    for element in elements:
        element_type = element.__class__.__name__
        if element_type not in SUPPORTED_TYPES:
            continue

        metadata = _metadata_to_dict(getattr(element, "metadata", None))
        text = str(element).strip()
        item: dict[str, Any] = {
            "type": element_type,
            "text": text,
            "metadata": {
                "page_number": metadata.get("page_number"),
                "coordinates": metadata.get("coordinates"),
                "element_id": metadata.get("element_id"),
                "filename": metadata.get("filename"),
            },
        }

        if element_type == "Image":
            image_path = _resolve_image_path(metadata, image_output_dir)
            if image_path is not None:
                item["metadata"]["image_path"] = str(image_path)
                item["image_base64"] = encode_image_to_base64(image_path)
            else:
                logger.warning("Image element on page %s had no extracted file.", metadata.get("page_number"))

        if element_type == "Table":
            table_html = metadata.get("text_as_html") or text
            item["table_html"] = table_html

        counts[element_type] += 1
        parsed_elements.append(item)

    logger.info("Partitioned %s elements: %s", len(parsed_elements), dict(counts))
    return parsed_elements

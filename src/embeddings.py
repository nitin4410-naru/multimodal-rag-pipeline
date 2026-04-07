"""Embedding and persistence utilities using SentenceTransformers and ChromaDB."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, cast

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from sentence_transformers import SentenceTransformer

from config import CHROMA_COLLECTION_NAME, CHROMA_PERSIST_DIR, EMBEDDING_MODEL
from src.utils import safe_json_dumps, setup_logging

logger = setup_logging()


class SentenceTransformerEmbeddingFunction(EmbeddingFunction[Documents]):
    """Chroma-compatible embedding function backed by SentenceTransformer."""

    def __init__(self, model_name: str = EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def __call__(self, input: Documents) -> Embeddings:
        embeddings = self.model.encode(list(input), normalize_embeddings=True)
        return cast(Embeddings, embeddings.tolist())

    def name(self) -> str:
        return "sentence_transformer_embedding_function"

    def get_config(self) -> dict[str, Any]:
        return {"model_name": self.model_name}

    @classmethod
    def build_from_config(cls, config: dict[str, Any]) -> "SentenceTransformerEmbeddingFunction":
        return cls(model_name=config["model_name"])


class ChromaEmbeddingStore:
    """Persistent ChromaDB store for chunk summaries and raw metadata."""

    def __init__(
        self,
        persist_directory: str = CHROMA_PERSIST_DIR,
        collection_name: str = CHROMA_COLLECTION_NAME,
        embedding_model: str = EMBEDDING_MODEL,
    ) -> None:
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.embedding_function = SentenceTransformerEmbeddingFunction(embedding_model)
        self.client = chromadb.PersistentClient(path=str(self.persist_directory))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_function,
        )

    def clear_collection(self) -> None:
        """Delete and recreate the collection."""
        name = self.collection.name
        self.client.delete_collection(name=name)
        self.collection = self.client.get_or_create_collection(
            name=name,
            embedding_function=self.embedding_function,
        )
        logger.info("Cleared Chroma collection '%s'.", name)

    def add_chunks(self, chunk_summaries: Iterable[dict[str, Any]]) -> None:
        """Add summarized chunks into ChromaDB."""
        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, str | int | float | bool]] = []

        for index, item in enumerate(chunk_summaries):
            raw_content = item.get("raw_content", {})
            ids.append(f"chunk_{index}")
            documents.append(item.get("summary", ""))
            metadatas.append(
                {
                    "title": str(item.get("title", "Untitled Section")),
                    "raw_text": str(raw_content.get("text", "")),
                    "raw_tables": safe_json_dumps(raw_content.get("tables", [])),
                    "raw_images_base64": safe_json_dumps(raw_content.get("image_base64s", [])),
                    "source_pages": safe_json_dumps(item.get("source_pages", [])),
                    "chunk_type": str(item.get("chunk_type", "text_only")),
                }
            )

        if not documents:
            logger.warning("No chunk summaries were provided for embedding.")
            return

        self.collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
        logger.info("Stored %s chunk summaries in ChromaDB.", len(documents))

    def count(self) -> int:
        """Return the number of documents stored in the collection."""
        return self.collection.count()

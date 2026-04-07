"""Semantic retrieval for summarized multimodal document chunks."""

from __future__ import annotations

from typing import Any

from config import CHROMA_COLLECTION_NAME, CHROMA_PERSIST_DIR, EMBEDDING_MODEL
from src.embeddings import ChromaEmbeddingStore
from src.utils import safe_json_loads, setup_logging

logger = setup_logging()


class ChromaRetriever:
    """Retrieve relevant chunks using the same local embedding model."""

    def __init__(
        self,
        persist_directory: str = CHROMA_PERSIST_DIR,
        collection_name: str = CHROMA_COLLECTION_NAME,
        embedding_model: str = EMBEDDING_MODEL,
    ) -> None:
        self.store = ChromaEmbeddingStore(
            persist_directory=persist_directory,
            collection_name=collection_name,
            embedding_model=embedding_model,
        )

    def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Return top-k retrieved chunks with deserialized metadata."""
        if self.store.count() == 0:
            raise ValueError("Vector store is empty. Build embeddings before retrieval.")

        results = self.store.collection.query(query_texts=[query], n_results=top_k)
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        parsed_results: list[dict[str, Any]] = []
        for document, metadata, distance in zip(documents, metadatas, distances):
            metadata = metadata or {}
            parsed_results.append(
                {
                    "summary": document,
                    "raw_text": metadata.get("raw_text", ""),
                    "raw_tables": safe_json_loads(metadata.get("raw_tables"), []),
                    "raw_images_base64": safe_json_loads(metadata.get("raw_images_base64"), []),
                    "source_pages": safe_json_loads(metadata.get("source_pages"), []),
                    "chunk_type": metadata.get("chunk_type", "text_only"),
                    "title": metadata.get("title", "Untitled Section"),
                    "distance": float(distance),
                }
            )

        logger.info("Retrieved %s chunks for query '%s'.", len(parsed_results), query)
        return parsed_results

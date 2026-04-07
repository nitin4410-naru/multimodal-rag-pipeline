"""CLI runner for the multi-modal RAG pipeline."""

from __future__ import annotations

import argparse
from collections import Counter
from src.chunking import chunk_by_title
from src.embeddings import ChromaEmbeddingStore
from src.generator import AnswerGenerator
from src.partition import partition_document
from src.retriever import ChromaRetriever
from src.summarizer import ChunkSummarizer
from src.utils import setup_logging, validate_env

logger = setup_logging()


def run_pipeline(pdf_path: str, query: str, top_k: int = 3, rebuild: bool = False) -> str:
    """Run the end-to-end pipeline and return the final answer."""
    validate_env()
    store = ChromaEmbeddingStore()

    if rebuild or store.count() == 0:
        elements = partition_document(pdf_path)
        type_counts = Counter(element["type"] for element in elements)
        logger.info("Partition counts by type: %s", dict(type_counts))

        chunks = chunk_by_title(elements)
        chunk_type_counts = Counter(chunk["chunk_type"] for chunk in chunks)
        logger.info("Generated %s chunks: %s", len(chunks), dict(chunk_type_counts))

        summarizer = ChunkSummarizer()
        summarized_chunks = summarizer.summarize_chunks(chunks)

        store.clear_collection()
        store.add_chunks(summarized_chunks)
    else:
        logger.info("Existing vectorstore found. Skipping partitioning and embedding.")

    retriever = ChromaRetriever()
    generator = AnswerGenerator()
    results = retriever.retrieve(query=query, top_k=top_k)
    for result in results:
        logger.info(
            "Retrieved chunk '%s' with distance %.4f from pages %s",
            result["title"],
            result["distance"],
            result["source_pages"],
        )

    answer = generator.generate_answer(query, results)
    return answer


def main() -> None:
    """Parse CLI args and run the pipeline."""
    parser = argparse.ArgumentParser(description="Run the multi-modal RAG pipeline on a PDF.")
    parser.add_argument("--pdf_path", required=True, help="Path to the input PDF file.")
    parser.add_argument("--query", required=True, help="Question to ask about the PDF.")
    parser.add_argument("--top_k", type=int, default=3, help="Number of chunks to retrieve.")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force re-partitioning and re-embedding even if the vectorstore already exists.",
    )
    args = parser.parse_args()

    try:
        answer = run_pipeline(
            pdf_path=args.pdf_path,
            query=args.query,
            top_k=args.top_k,
            rebuild=args.rebuild,
        )
        print("\n=== Final Answer ===\n")
        print(answer)
    except Exception as exc:
        logger.exception("Pipeline failed: %s", exc)
        raise SystemExit(f"Error: {exc}") from exc


if __name__ == "__main__":
    main()

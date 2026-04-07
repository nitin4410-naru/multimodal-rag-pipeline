"""Evaluation helpers for retrieval and answer quality."""

from __future__ import annotations

import argparse
import json
from statistics import mean
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from config import GROQ_API_KEY, GROQ_BASE_URL, GROQ_REQUEST_TIMEOUT, LLM_MODEL_TEXT
from src.generator import AnswerGenerator
from src.retriever import ChromaRetriever
from src.summarizer import ChunkSummarizer
from src.utils import safe_json_loads, setup_logging, validate_env

logger = setup_logging()


def _coerce_response_scores(raw_response: dict[str, Any]) -> dict[str, Any]:
    """Normalize evaluator output into a consistent score dictionary."""
    normalized: dict[str, Any] = {
        "relevance": raw_response.get("relevance"),
        "groundedness": raw_response.get("groundedness"),
        "completeness": raw_response.get("completeness"),
        "hallucinations": raw_response.get("hallucinations", []),
    }

    if isinstance(normalized["hallucinations"], str):
        hallucination_text = normalized["hallucinations"]
        extracted = safe_json_loads(hallucination_text, None)
        if isinstance(extracted, dict):
            for key in ("relevance", "groundedness", "completeness", "hallucinations"):
                if normalized.get(key) is None and key in extracted:
                    normalized[key] = extracted[key]

    for key in ("relevance", "groundedness", "completeness"):
        value = normalized.get(key)
        if isinstance(value, str):
            try:
                normalized[key] = float(value) if "." in value else int(value)
            except ValueError:
                normalized[key] = None

    if normalized["hallucinations"] is None:
        normalized["hallucinations"] = []

    return normalized

test_queries = [
    {"query": "What are the key findings?", "expected_pages": [1, 2], "category": "text_retrieval"},
    {
        "query": "What configuration parameters are shown in the table?",
        "expected_pages": [3, 4],
        "category": "table_extraction",
    },
    {"query": "Describe the architecture shown in the figure.", "expected_pages": [2], "category": "image_interpretation"},
]


def evaluate_retrieval(
    query: str,
    expected_pages: list[int],
    retrieved_results: list[dict[str, Any]],
) -> dict[str, float]:
    """Compute a simple page-overlap precision/recall score."""
    del query
    expected_set = set(expected_pages)
    if not expected_set:
        return {"precision": 0.0, "recall": 0.0}

    matched_chunks = 0
    matched_pages: set[int] = set()
    for result in retrieved_results:
        pages = set(result.get("source_pages", []))
        if pages & expected_set:
            matched_chunks += 1
            matched_pages |= pages & expected_set

    precision = matched_chunks / len(retrieved_results) if retrieved_results else 0.0
    recall = len(matched_pages) / len(expected_set)
    return {"precision": precision, "recall": recall}


def evaluate_response(query: str, answer: str, context: list[dict[str, Any]]) -> dict[str, Any]:
    """Ask Groq to score a response for relevance, groundedness, and completeness."""
    llm = ChatGroq(
        api_key=GROQ_API_KEY,
        base_url=GROQ_BASE_URL,
        model=LLM_MODEL_TEXT,
        temperature=0,
        timeout=GROQ_REQUEST_TIMEOUT,
        max_retries=0,
    )
    summarizer = ChunkSummarizer()
    evaluation_prompt = (
        "Rate this answer on: 1) Relevance (1-5), 2) Groundedness (1-5), "
        "3) Completeness (1-5). Identify any hallucinations. "
        "Return JSON with keys relevance, groundedness, completeness, hallucinations."
    )
    context_text = AnswerGenerator._text_context(query, context)
    raw_response = summarizer._invoke_with_retries(
        llm,
        [
            SystemMessage(content=evaluation_prompt),
            HumanMessage(content=f"Question: {query}\n\nAnswer: {answer}\n\nContext:\n{context_text}"),
        ],
    )
    parsed = safe_json_loads(raw_response, {})
    if parsed:
        return _coerce_response_scores(parsed)
    return _coerce_response_scores({
        "relevance": None,
        "groundedness": None,
        "completeness": None,
        "hallucinations": raw_response,
    })


def print_evaluation_report(results: list[dict[str, Any]]) -> None:
    """Print a formatted evaluation report."""
    print("\n=== Evaluation Report ===")
    averages = {
        "precision": mean([item["retrieval"]["precision"] for item in results]) if results else 0.0,
        "recall": mean([item["retrieval"]["recall"] for item in results]) if results else 0.0,
    }
    quality_keys = ["relevance", "groundedness", "completeness"]
    for key in quality_keys:
        numeric_values = [
            float(item["response"].get(key))
            for item in results
            if isinstance(item["response"].get(key), (int, float))
        ]
        averages[key] = mean(numeric_values) if numeric_values else 0.0

    for item in results:
        print(f"\nQuery: {item['query']}")
        print(f"Category: {item['category']}")
        print(
            "Retrieval: "
            f"precision={item['retrieval']['precision']:.2f}, recall={item['retrieval']['recall']:.2f}"
        )
        print(f"Response Scores: {json.dumps(item['response'], ensure_ascii=True)}")

    print("\nAverages:")
    for key, value in averages.items():
        print(f"- {key}: {value:.2f}")


def main() -> None:
    """CLI entrypoint for evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate the multi-modal RAG pipeline.")
    parser.add_argument("--top_k", type=int, default=3, help="Number of chunks to retrieve for each query.")
    args = parser.parse_args()

    validate_env()
    retriever = ChromaRetriever()
    generator = AnswerGenerator()

    evaluation_results: list[dict[str, Any]] = []
    for case in test_queries:
        query = case["query"]
        retrieved = retriever.retrieve(query, top_k=args.top_k)
        answer = generator.generate_answer(query, retrieved)
        retrieval_scores = evaluate_retrieval(query, case["expected_pages"], retrieved)
        response_scores = evaluate_response(query, answer, retrieved)
        evaluation_results.append(
            {
                "query": query,
                "category": case["category"],
                "retrieval": retrieval_scores,
                "response": response_scores,
            }
        )

    print_evaluation_report(evaluation_results)


if __name__ == "__main__":
    main()

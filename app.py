"""Streamlit UI for the multi-modal RAG pipeline."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from config import DATA_DIR
from main import run_pipeline
from src.retriever import ChromaRetriever


st.set_page_config(page_title="Multimodal RAG Pipeline", page_icon="📄", layout="wide")


def _default_pdf() -> str:
    pdfs = sorted(DATA_DIR.glob("*.pdf"))
    return str(pdfs[0]) if pdfs else ""


def _render_results(results: list[dict]) -> None:
    if not results:
        st.info("Retrieved chunks will appear here after you run a query.")
        return

    for index, result in enumerate(results, start=1):
        with st.expander(
            f"{index}. {result.get('title', 'Untitled Section')} | pages {result.get('source_pages', [])}"
        ):
            st.caption(f"Distance: {result.get('distance', 0.0):.4f} | Type: {result.get('chunk_type', 'text_only')}")
            st.markdown("**Summary**")
            st.write(result.get("summary", ""))
            if result.get("raw_tables"):
                st.markdown("**Tables**")
                for table in result["raw_tables"]:
                    st.code(table)
            if result.get("raw_text"):
                st.markdown("**Raw text**")
                st.write(result["raw_text"])


st.title("Multimodal RAG Pipeline")
st.write("Ask questions about PDFs with local embeddings, Chroma retrieval, and Groq-backed summarization.")

with st.sidebar:
    st.header("Run Settings")
    pdf_path = st.text_input("PDF path", value=_default_pdf(), help="Use an absolute path or a file from data/papers.")
    query = st.text_area("Question", value="What are the key findings?", height=120)
    top_k = st.slider("Top-k chunks", min_value=1, max_value=10, value=3)
    rebuild = st.checkbox("Rebuild embeddings", value=False)
    run_button = st.button("Run Pipeline", type="primary", use_container_width=True)

answer_tab, retrieval_tab = st.tabs(["Answer", "Retrieved Chunks"])

if "answer" not in st.session_state:
    st.session_state.answer = ""
if "results" not in st.session_state:
    st.session_state.results = []

if run_button:
    candidate_path = Path(pdf_path).expanduser()
    if not candidate_path.is_absolute():
        candidate_path = (DATA_DIR / candidate_path).resolve()

    if not candidate_path.exists():
        st.error(f"PDF not found: {candidate_path}")
    elif not query.strip():
        st.error("Enter a question before running the pipeline.")
    else:
        with st.spinner("Running partitioning, retrieval, and answer generation..."):
            st.session_state.answer = run_pipeline(
                pdf_path=str(candidate_path),
                query=query.strip(),
                top_k=top_k,
                rebuild=rebuild,
            )
            st.session_state.results = ChromaRetriever().retrieve(query=query.strip(), top_k=top_k)

with answer_tab:
    if st.session_state.answer:
        st.subheader("Final Answer")
        st.write(st.session_state.answer)
    else:
        st.info("Run the pipeline to see the generated answer.")

with retrieval_tab:
    _render_results(st.session_state.results)

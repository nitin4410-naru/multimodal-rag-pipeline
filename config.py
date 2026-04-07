"""Project configuration for the multi-modal RAG pipeline."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "papers"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"
SRC_DIR = BASE_DIR / "src"

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
LLM_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"
LLM_MODEL_TEXT = "llama-3.3-70b-versatile"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CHROMA_PERSIST_DIR = str(BASE_DIR / "vectorstore")
CHROMA_COLLECTION_NAME = "multimodal_rag"
CHUNK_MAX_CHARS = 2000
GROQ_BASE_URL = "https://api.groq.com"
GROQ_REQUEST_TIMEOUT = 120
GROQ_MAX_RETRIES = 3
GROQ_RETRY_DELAY_SECONDS = 2
GROQ_FREE_TIER_DELAY_SECONDS = 2

# Unstructured image extraction directory relative to the current PDF.
EXTRACTED_IMAGE_DIRNAME = "extracted_images"

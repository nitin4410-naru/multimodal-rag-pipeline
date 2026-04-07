# Multi-Modal RAG Pipeline

## A production-grade Retrieval-Augmented Generation system for complex documents

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![LangChain](https://img.shields.io/badge/LangChain-Orchestration-green)
![Groq](https://img.shields.io/badge/Groq-LLM%20Inference-orange)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-purple)

Build a document-aware question answering system for complex PDFs containing narrative text, figures, and tables. The pipeline partitions source PDFs, groups content into semantic sections, summarizes hybrid chunks, stores embeddings locally with SentenceTransformers + ChromaDB, retrieves the best evidence, and generates citation-backed answers with Groq models.

## Architecture

```text
+---------+     +-----------+     +--------+     +-----------+     +----------+
|   PDF   | --> | Partition | --> | Chunk  | --> | Summarize | --> | Embed    |
+---------+     +-----------+     +--------+     +-----------+     +----------+
                                                                      |
                                                                      v
                                                               +--------------+
                                                               |   ChromaDB   |
                                                               +--------------+
                                                                      |
                                                                      v
+--------+     +-----------+     +----------+     +-----------+     +--------+
| Query  | --> | Retrieve  | --> | Context  | --> | Generate  | --> | Answer |
+--------+     +-----------+     +----------+     +-----------+     +--------+
```

## Features

- Multi-modal PDF handling with `unstructured` using `hi_res` partitioning
- Intelligent chunking by document titles with section-aware splitting
- Hybrid summarization for text, images, and tables with Groq fallback behavior
- Free local embeddings via `sentence-transformers/all-MiniLM-L6-v2`
- Persistent semantic retrieval with ChromaDB
- Citation-backed answer generation using retrieved evidence only
- Retrieval and response evaluation with hallucination checks

## Tech Stack

- `unstructured[all-docs]`: robust PDF partitioning, OCR support, and table/image extraction
- `langchain` + `langchain-groq`: clean LLM orchestration with retryable Groq calls
- `groq`: free-tier hosted inference for fast text and multimodal generation
- `sentence-transformers`: local embeddings to keep the stack free and reproducible
- `chromadb`: persistent vector storage for semantic search
- `python-dotenv`: simple environment variable management
- `Pillow`: convenient local image handling
- `jupyter`: iterative experimentation in the walkthrough notebook

## Setup

1. Clone the repository and move into the project directory:

   ```bash
   git clone <your-repo-url>
   cd multimodal-rag-pipeline
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

3. Install Python dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Install system dependencies required by `unstructured`:

   ```bash
   sudo apt-get update
   sudo apt-get install -y poppler-utils tesseract-ocr libmagic-dev
   ```

5. Add your Groq API key to `.env`:

   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```

6. Add one or more PDFs to `data/papers/`.

## Usage

Run the full pipeline:

```bash
python main.py \
  --pdf_path data/papers/sample.pdf \
  --query "What configuration parameters are shown in the table?" \
  --top_k 3 \
  --rebuild
```

Reuse an existing vectorstore:

```bash
python main.py \
  --pdf_path data/papers/sample.pdf \
  --query "Describe the architecture shown in the figure."
```

Run evaluation:

```bash
python evaluate.py --top_k 3
```

Launch the Streamlit UI:

```bash
streamlit run app.py
```

Launch the notebook walkthrough:

```bash
jupyter notebook notebooks/pipeline_walkthrough.ipynb
```

## How It Works

### 1. Partition

`src/partition.py` uses `partition_pdf()` with `strategy="hi_res"` and table inference enabled. It keeps element-level metadata such as page number and coordinates and extracts image payloads for downstream multimodal reasoning.

### 2. Chunk

`src/chunking.py` groups elements by the nearest section title. Large sections split at element boundaries, which preserves table and figure integrity.

### 3. Summarize

`src/summarizer.py` sends hybrid chunks to Groq for multimodal summarization. If the image path fails because of model or provider limitations, it automatically retries with the text-only Groq model and logs the fallback.

### 4. Embed

`src/embeddings.py` generates embeddings locally with `all-MiniLM-L6-v2` and persists summaries plus raw metadata in ChromaDB.

### 5. Retrieve + Generate

`src/retriever.py` finds the most relevant chunks for a query, and `src/generator.py` assembles a grounded answer prompt that cites section titles and page numbers.

### 6. Evaluate

`evaluate.py` measures retrieval overlap and asks Groq to assess groundedness, completeness, and hallucinations.

## Project Structure

```text
multimodal-rag-pipeline/
├── data/papers/
├── notebooks/pipeline_walkthrough.ipynb
├── src/
│   ├── __init__.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── generator.py
│   ├── partition.py
│   ├── retriever.py
│   ├── summarizer.py
│   └── utils.py
├── vectorstore/
├── config.py
├── evaluate.py
├── main.py
├── README.md
├── requirements.txt
└── .env
```

## Evaluation

The evaluation script includes three starter test cases for text retrieval, table extraction, and image interpretation. These are placeholders meant to be updated for the actual PDF collection you use.

## Streamlit UI

The Streamlit app gives you a local interface for uploading a PDF path, choosing a question, toggling rebuilds, and inspecting the retrieved chunks that supported each answer.

## Future Improvements

- Support additional file types such as PowerPoint, DOCX, and HTML
- Improve chunk reranking with cross-encoders
- Fine-tune or swap embedding models for domain-specific corpora

## License

MIT

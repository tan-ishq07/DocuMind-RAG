# DocuMind — Intelligent Document Assistant

DocuMind is an original, local-first retrieval-augmented document question-answering project. Index PDFs, Word files, Markdown, text and CSV documents, search them with three retrieval strategies, and inspect the supporting passages behind each answer.

It runs **without API keys** using a TF-IDF/BM25 retriever and an extractive answer baseline. Enable Ollama for neural embeddings and actual locally generated LLM responses.

## Features

- Document ingestion: PDF (text-based), DOCX, TXT, MD and CSV
- Page-aware citations for PDFs, with passage numbering for text and Word files
- 150-word overlapping chunks, SHA-256 duplicate detection and persistent SQLite storage
- BM25 keyword ranking, TF-IDF vector ranking and reciprocal-rank-fusion hybrid retrieval
- Lightweight relevance reranking and an insufficient-evidence response
- Optional local neural embeddings and LLM answer generation through Ollama
- Responsive document workspace, filters, uploads, evidence inspection and deletion
- FastAPI API, interactive OpenAPI documentation and a Docker deployment configuration
- Repeatable benchmark comparing retrieval strategies, tests and GitHub Actions workflow

## Architecture

```mermaid
flowchart TD
    A[Upload document] --> B[Parse and segment]
    B --> C[SQLite documents and chunks]
    Q[Question and document filter] --> D[BM25 and vector retrieval]
    C --> D
    D --> E[Rank fusion and lightweight reranking]
    E --> F{Answer provider}
    F -->|Offline| G[Extract source sentences]
    F -->|Ollama| H[Local LLM with source context]
    G --> I[Cited answer and evidence]
    H --> I
```

The optional neural vector provider caches embeddings in process memory. The persistent document store is SQLite, not Qdrant or a dedicated external vector database. The default vector representation uses sparse TF-IDF; it is not a neural embedding model.

## Run locally (Windows, macOS or Linux)

Python 3.11 or 3.12 is recommended.

### Windows — PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### Git Bash on Windows

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
cp .env.example .env
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in a browser. Click **Load sample documents**, then choose a suggested question or upload your own files. API documentation is available at **http://127.0.0.1:8000/docs**.

The starter mode is deliberately extractive: it retrieves and quotes relevant source sentences rather than pretending to generate an LLM answer.

## Enable neural RAG using Ollama

Install Ollama from https://ollama.com/ and run it locally. Download these two models using a separate terminal:

```bash
ollama pull nomic-embed-text
ollama pull llama3.2
```

Change the values in your local `.env` file:

```dotenv
DOCUMIND_EMBEDDINGS=ollama
DOCUMIND_ANSWERS=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_EMBED_MODEL=nomic-embed-text
OLLAMA_CHAT_MODEL=llama3.2
```

Stop and restart Uvicorn. The service will use the embedding model for cosine similarity and the chat model for grounded answer generation. Model availability, download size and inference speed depend on your hardware and Ollama installation. The local integration is implemented and adapter-tested with mocked responses, but a real model run is not included in the supplied benchmark.

## Docker (offline mode)

```bash
docker compose up --build
```

Open http://127.0.0.1:8000. Data is kept in the `documind_data` named volume. Docker is configured but has not been executed in the development sandbox. For locally installed Ollama, bare-metal execution is the simplest setup; Docker requires the host Ollama service to be accessible from the container.

## REST endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | /api/status | Provider and index statistics |
| GET | /api/documents | List indexed documents |
| POST | /api/documents | Upload a file (multipart field: file) |
| DELETE | /api/documents/{doc_id} | Remove document and its chunks |
| POST | /api/demo | Index the fictional sample corpus |
| POST | /api/query | Search and answer with citations |

Example:

```bash
curl -X POST http://127.0.0.1:8000/api/demo
curl -X POST http://127.0.0.1:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question":"What is the recovery time objective?","mode":"hybrid","top_k":3}'
```

The response includes the answer, evidence text, filenames, PDF page numbers, normalized relative relevance, retrieval strategy, model modes and measured durations.

## Testing and evaluation

```bash
python -m unittest discover -s tests -v
python -m evaluation.benchmark
```

The checked-in benchmark uses 42 manually authored questions over 12 fictional company policy documents (16 chunks), including paraphrases and multi-document questions. The source labels are manually specified. It measures document retrieval, not answer truthfulness or end-to-end LLM accuracy.

| Retrieval method | Recall@3 | Hit rate@3 | Precision@3 | MRR | Median retrieval time |
|---|---:|---:|---:|---:|---:|
| Keyword | 90.5% | 95.2% | 34.1% | 0.941 | 1.46 ms |
| Vector | 92.9% | 95.2% | 35.7% | 0.941 | 7.17 ms |
| Hybrid | 91.7% | 95.2% | 34.9% | 0.941 | 6.46 ms |

These are measured results from the development environment (offline TF-IDF mode); latency varies by machine. Hybrid retrieval does not automatically outperform either component. On this small dataset, vector-only retrieval achieved the best recall. The per-question results in `evaluation/results.json` make errors inspectable.

19 automated tests passed in the development environment, covering ingestion, isolation, retrieval, citation behavior, duplicate handling, document deletion, API endpoints and mocked model integration.

## Repository structure

```text
DocuMind/
  app/
    core.py            # Parsing, indexing, retrieval, answer providers
    main.py            # FastAPI REST service
    static/            # HTML, CSS, JavaScript workspace
  sample_documents/    # Fictional demonstration documents
  evaluation/
    questions.json     # Labeled benchmark queries
    benchmark.py       # Metric computation
    results.json       # Measured results with per-query diagnostics
  tests/               # Automated unittest suite
  .github/workflows/   # Automated validation
  Dockerfile
  compose.yaml
  requirements.txt
  .env.example
```

## Scope and limitations

- Local-first, single-user application with no authentication. Do not expose it directly to the public internet or ingest sensitive production data. Add authentication, rate limiting and tenant isolation before multi-user deployment.
- File limits: 10 MB per upload, 300 PDF pages, 600,000 extracted characters, 100 documents and 5,000 chunks. Scanned PDFs require OCR before ingestion.
- Neural retrieval uses optional Ollama; offline mode is a lexical vector baseline, not a neural or generative LLM.
- The reranker is a transparent heuristic, not a cross-encoder. Citation formatting is validated in LLM mode but semantic entailment and prompt injection resistance are not guaranteed.
- Earlier chat messages are retained in the browser session for display only, and are not passed back as conversational memory.
- The benchmark is a small synthetic retrieval evaluation; it is not evidence of production-level accuracy or scaling.
- The frontend passed a JavaScript syntax check; browser rendering and interactive UI checks must still be completed on a machine with a functional browser.
- AWS deployment is not performed. For deployment, add authentication and HTTPS, use managed persistent storage, and monitor service cost.

## Suggested next improvements

Implement an external vector store (Qdrant or pgvector), a neural cross-encoder reranker, a larger independently annotated evaluation set, and authenticated per-user document collections. Run the neural backend locally and record answer quality as well as retrieval metrics before adding those claims to a resume.

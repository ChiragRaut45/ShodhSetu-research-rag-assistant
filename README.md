# ShodhSetu — Multimodal RAG Research Paper Assistant (v4)

A cloud-hosted research-paper Q&A assistant built with a custom Retrieval-Augmented Generation (RAG) pipeline, without LangChain or agent frameworks. ShodhSetu helps users explore research papers, compare findings, extract metrics and understand figures through source-grounded answers with page citations.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Azure-blue)](https://shodhsetu.agreeableglacier-b33434fb.uaenorth.azurecontainerapps.io)
![Python](https://img.shields.io/badge/Python-3.10-blue)
![Flask](https://img.shields.io/badge/Backend-Flask-black)
![Supabase](https://img.shields.io/badge/Database-Supabase-green)
![Docker](https://img.shields.io/badge/Container-Docker-blue)

**Live demo:** https://shodhsetu.agreeableglacier-b33434fb.uaenorth.azurecontainerapps.io

## Features

- Multi-PDF upload and research-paper question answering.
- Text extraction with PyMuPDF and table extraction with pdfplumber.
- Figure extraction and Gemini-powered image descriptions.
- Semantic search using 384-dimensional MiniLM embeddings and Supabase pgvector.
- Rule-based query classification and cross-encoder reranking.
- Paper diversity for cross-paper comparisons and targeted figure retrieval.
- Gemini-generated answers with source excerpts and page citations.
- Citation validation that flags page references absent from retrieved context.
- Anonymous sessions without mandatory login or registration.
- Session-scoped retrieval, private PDF storage and scheduled expired-session cleanup.
- Flask web interface with query-type badges, warnings and source references.

## RAG Pipeline

```mermaid
flowchart TD
    A[Upload research PDFs] --> B[Parse PDF]
    B --> C[Text chunks]
    B --> D[Table extraction]
    B --> E[Figure extraction and Gemini captioning]
    C --> F[MiniLM embeddings]
    D --> F
    E --> F
    F --> G[Supabase pgvector]
    A --> H[Private Supabase Storage]
    I[User question] --> J[Query classifier]
    J --> K[Session-scoped vector or figure retrieval]
    G --> K
    K --> L[Cross-encoder reranking]
    L --> M[Paper diversity for comparisons]
    M --> N[Gemini answer generation]
    N --> O[Citation validation]
    O --> P[Answer, sources and warnings]
```

### Retrieval and generation

1. Classify the question as text, table or comparison and handle targeted figure references.
2. Retrieve a wider candidate pool (typically 20–40 chunks) from pgvector, scoped to the current session and selected papers.
3. Rerank candidates with a cross-encoder to improve relevance.
4. Preserve paper diversity for comparisons and prioritize exact figure matches when available.
5. Generate a grounded answer using Google Gemini.
6. Validate cited page numbers and return source excerpts, query type and warnings.

Citation validation checks retrieved page references; it does not guarantee that every generated claim is correct. Figure descriptions and extracted tables can also contain errors.

## What's New in v4

| Previous version | Current version |
|---|---|
| Local Ollama / Llama 3 | Google Gemini API |
| Local ChromaDB | Supabase PostgreSQL + pgvector |
| Local PDF storage | Private Supabase Storage |
| Text-focused ingestion | Text, tables, metadata and figure descriptions |
| Local execution | Azure Container Apps |
| Manual setup | Docker image builds through GitHub Actions |
| Local shared data | Anonymous, session-scoped data |
| Manual data removal | Expiry-based scheduled cleanup |

## Technology Stack

| Layer | Technology |
|---|---|
| Frontend | HTML, CSS, JavaScript |
| Backend | Python 3.10, Flask, Gunicorn |
| PDF processing | PyMuPDF, pdfplumber, Pillow |
| Embeddings | sentence-transformers, all-MiniLM-L6-v2 (384 dimensions) |
| Reranking | Cross-encoder, sentence-transformers |
| ML runtime | CPU-only PyTorch |
| LLM and figure captioning | Google Gemini API, google-genai |
| Vector database | Supabase PostgreSQL, pgvector |
| Object storage | Supabase Storage |
| Cleanup | Supabase Edge Functions, Cron, Vault |
| Containerization | Docker |
| Build automation | GitHub Actions |
| Container registry | GitHub Container Registry (GHCR) |
| Cloud hosting | Microsoft Azure Container Apps |

## Local Setup

Clone the repository:

```bash
git clone https://github.com/ChiragRaut45/ShodhSetu-research-rag-assistant.git
cd ShodhSetu-research-rag-assistant
python -m venv venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### Environment Variables

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_KEY=your_server_side_supabase_secret_key
FLASK_SECRET_KEY=your_random_flask_secret
SESSION_EXPIRY_HOURS=24
PRODUCTION=false
PORT=5000
```

Generate a Flask secret with:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

Never commit `.env` or expose backend credentials to browser JavaScript. Rotate credentials if they were previously committed.

### Supabase Setup

The application requires a configured Supabase project, not just API credentials:

- Enable the `vector` extension and create `sessions`, `documents` and `document_chunks` tables with foreign keys and 384-dimensional embeddings.
- Configure the `match_documents` and `match_figures` RPC functions with session ownership and expiry filters.
- Enable Row Level Security and restrict application tables and RPCs to the backend service role.
- Create a private `research-pdfs` bucket restricted to PDFs, with a 20 MB per-file limit.
- Configure the `cleanup-expired-sessions` Edge Function and hourly Cron invocation using a secret stored in Vault.

The database schema, RPC definitions and cleanup function must be provisioned separately before running the application. This README is not a complete database migration script.

### Run Locally

```bash
python app.py
```

Open http://localhost:5000. Upload a research paper and ask a question. The first request may be slower because embedding and reranking models need to be downloaded or loaded.

## Cloud Deployment

```mermaid
flowchart LR
    A[GitHub repository] --> B[GitHub Actions]
    B --> C[Docker build]
    C --> D[GitHub Container Registry]
    D --> E[Azure Container Apps]
    U[Browser] -->|HTTPS| E
    E --> F[Gemini API]
    E --> G[Supabase pgvector and Storage]
    H[Supabase Cron] --> I[Cleanup Edge Function]
    I --> G
```

### 1. Build and Publish the Docker Image

The workflow `.github/workflows/docker-build.yml` builds the Linux AMD64 image on GitHub-hosted runners and publishes it to GHCR using `GITHUB_TOKEN`. It runs on pushes to `main` and can also be triggered manually.

```text
ghcr.io/chiragraut45/shodhsetu:latest
```

The Dockerfile uses Python 3.10 slim, CPU-only PyTorch, a non-root user and Gunicorn listening on port 7860. No local Docker installation is required for the GitHub Actions build.

The deployed configuration uses a public container image. Ensure `.dockerignore` excludes secrets, private PDFs, local databases and unnecessary files before publishing.

### 2. Azure Container Apps Configuration

| Setting | Value |
|---|---|
| Subscription | Azure for Students |
| Resource group | shodhsetu-rg |
| Container app | shodhsetu |
| Region | UAE North |
| Environment | Existing workload-profiles environment |
| Registry | ghcr.io |
| Image and tag | chiragraut45/shodhsetu:latest |
| Ingress | External HTTP ingress with HTTPS |
| Target port | 7860 |
| Recommended initial resources | 1 vCPU / 2 GiB RAM |
| Recommended scaling | 0–1 replicas |

Reuse an existing compatible Container Apps environment if the subscription has reached its environment quota. Actual resource allocation and scaling should be verified in the Azure portal. Consumption charges and logging costs may apply against student credits.

### 3. Production Environment Variables

Configure the same Gemini, Supabase and Flask settings as local development, with these production overrides:

```env
PRODUCTION=true
PORT=7860
PUBLIC_ORIGIN=https://shodhsetu.agreeableglacier-b33434fb.uaenorth.azurecontainerapps.io
```

Store `GEMINI_API_KEY`, `SUPABASE_KEY` and `FLASK_SECRET_KEY` in Azure Container Apps Secrets and reference them from environment variables. Keep the Flask secret stable across revisions.

### 4. Deploy a New Version

```bash
git add <changed-files>
git commit -m "Update ShodhSetu"
git push origin main
```

Wait for GitHub Actions to publish the new image, then deploy a new Azure revision referencing that image. Publishing an updated `latest` tag alone does not guarantee that an existing Azure revision is updated. Immutable image tags are preferable for reproducible releases.

## Data Privacy and Session Lifecycle

- Each anonymous browser session receives its own session identifier.
- Backend document operations and retrieval are scoped to the active session.
- Uploaded PDFs are stored in a private bucket; credentials remain server-side.
- Sessions expire after 24 hours. An hourly scheduled cleanup removes expired session documents, stored PDFs and associated vector chunks; physical deletion may occur later if cleanup is delayed or fails.
- Relevant content and extracted images may be sent to Google Gemini for processing. Avoid uploading confidential or sensitive documents.

## Project Structure

```text
research-rag-assistant/
├── .github/workflows/docker-build.yml
├── .dockerignore
├── .gitignore
├── Dockerfile
├── requirements.txt
├── app.py
├── templates/index.html
├── static/
│   ├── style.css
│   └── main.js
└── backend/
    ├── config.py
    ├── ingest.py
    ├── ask.py
    ├── ingestion/             # PDF, table, metadata and figure extraction
    ├── embeddings/            # MiniLM embeddings
    ├── captioning/
    │   └── image_captioner.py
    ├── storage/
    │   └── pdf_storage.py
    ├── vectorstore/
    │   └── supabase_client.py
    ├── retrieval/
    │   ├── query_classifier.py
    │   ├── reranker.py
    │   └── retriever.py
    └── generation/
        ├── llm_client.py
        ├── gemini_rate_limiter.py
        └── validator.py
```

## Why No LangChain or Agents?

The application follows a fixed, explainable sequence: classify, retrieve, rerank, generate and validate. A custom Python implementation provides direct control over retrieval, paper diversity, citation checks and session isolation without introducing an unnecessary agent orchestration layer.

## Troubleshooting

| Issue | Suggested action |
|---|---|
| Slow first request | Allow time for model loading and Azure cold starts. |
| Gemini 429 error | Check API quotas and allow rate-limit retries to complete. |
| Supabase permission error | Check backend credentials, RPC grants and session expiry. |
| Azure startup failure | Check Log stream, required environment variables and port 7860. |
| Container runs out of memory | Review memory usage and increase allocation if necessary. |
| New code not visible | Confirm image build succeeded and deploy a new Azure revision. |

## Deployment Status and Future Improvements

The Docker build and Azure frontend deployment have succeeded. Full end-to-end PDF ingestion and question answering on the public deployment still require verification.

- Verify live upload, retrieval, cited answers and cross-session isolation.
- Confirm production secret references, resource allocation and cleanup execution.
- Add a visible privacy notice and update the old local-running UI label.
- Improve figure-to-caption association and extraction quality.
- Optimize cold starts, response latency and concurrent ingestion.
- Strengthen automated tests and deployment automation.

## Author

**Chirag Raut** — [GitHub](https://github.com/ChiragRaut45)

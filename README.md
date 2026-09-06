# Multimodal RAG Research Paper Assistant (v3 — Classifier + Reranker + Validation)

A research-paper Q&A assistant with a custom-built RAG pipeline (no
LangChain/agents) featuring query classification, cross-encoder
reranking, and citation validation on top of the Flask UI.

## Pipeline (Current)
```
PDF Upload (multi-file) -> Parse (PyMuPDF) -> Chunk -> Embed (sentence-transformers)
    -> Store (ChromaDB, local)
    -> [User asks question]
    -> Query Classifier (text / table / comparison)
    -> Vector search (wide candidate pool, 20-40 chunks)
    -> Cross-Encoder Reranking (keeps only the truly relevant few)
    -> [comparison questions: ensure multiple papers represented]
    -> Ollama (llama3) generates detailed, cited answer
    -> Citation Validator (flags any page number the model invented)
    -> Flask serves JSON -> JS renders answer + type badge + warnings + sources
```

## What's New in This Version
- **Query Classifier** (`backend/retrieval/query_classifier.py`) — rule-based,
  detects if a question is asking for a specific metric ("table" type),
  a cross-paper comparison ("comparison" type), or general explanation ("text")
- **Cross-Encoder Reranker** (`backend/retrieval/reranker.py`) — retrieves a
  wider candidate pool from ChromaDB, then rescopes to the most genuinely
  relevant chunks using a cross-encoder model (more accurate than pure
  vector similarity alone)
- **Paper diversity for comparisons** — if a comparison question's top
  results all come from one paper, the retriever swaps in material from
  a second paper so there's actually something to compare
- **Citation Validator** (`backend/generation/validator.py`) — checks that
  every page number the LLM mentions in its answer was actually in the
  retrieved context, flagging a warning if it invented one
- UI now shows a query-type badge and any validation warning

## Setup

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Install Ollama (https://ollama.ai) and pull a model:
```bash
ollama pull llama3
```

## Running It

```bash
python app.py
```
Open **http://localhost:5000**.

First real question will take a little longer than usual — it downloads
the reranker model (~90MB) the first time it runs, same one-time cost as
the embedding model.

## Command-Line Alternative
```bash
cd backend
python ingest.py yourpaper.pdf
python ask.py "your question"
```
This also prints the detected query type and any validation warning.

## Folder Structure
```
research-rag-assistant/
├── app.py
├── templates/index.html
├── static/style.css
├── static/main.js
├── backend/
│   ├── config.py
│   ├── ingest.py
│   ├── ask.py
│   ├── ingestion/            # PDF parsing + chunking
│   ├── embeddings/           # sentence-transformers wrapper
│   ├── vectorstore/          # ChromaDB client
│   ├── retrieval/
│   │   ├── query_classifier.py   # NEW
│   │   ├── reranker.py            # NEW
│   │   └── retriever.py           # updated to use both
│   └── generation/
│       ├── llm_client.py
│       └── validator.py           # NEW
└── data/
```

## Why No LangChain / Agents (Design Decision)
This pipeline is a fixed sequence (classify -> retrieve -> rerank ->
generate -> validate), not a system that needs to dynamically decide
which tool to call next -- so an agent framework would add complexity
without a matching capability gain. Everything here is custom Python so
every step is fully explainable, which matters more for a portfolio
project than framework convenience.

## Next Steps (Not Yet Built)
- [ ] Table extraction (`pdfplumber`) so "table"-classified queries can
      actually pull from real extracted tables, not just text chunks
- [ ] Figure/image captioning (BLIP/LLaVA) for true multimodal support
- [ ] Speed tuning (smaller Ollama model, response streaming, keep_alive)

## Troubleshooting
- **Slow first question** -> downloading the reranker + embedding models, one-time only
- **"Couldn't reach the server"** -> make sure `python app.py` is running
- **Ollama connection refused** -> make sure Ollama is running (`ollama serve`)

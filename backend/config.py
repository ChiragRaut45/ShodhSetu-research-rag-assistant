"""
Central configuration: paths, model names, constants.
Edit these values if you want to change models or storage locations.
"""

import os

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PDF_DIR = os.path.join(BASE_DIR, "data", "raw_pdfs")
CHROMA_DB_DIR = os.path.join(BASE_DIR, "data", "chroma_db")

# --- Chunking ---
CHUNK_SIZE = 1200         # characters per chunk (larger = more context per chunk)
CHUNK_OVERLAP = 200       # overlap between consecutive chunks

# --- Embedding model (runs locally via sentence-transformers) ---
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# --- Vector DB ---
COLLECTION_NAME = "research_papers"
TOP_K_RESULTS = 8         # more retrieved chunks = more complete answers

# --- LLM (Ollama, running locally) ---
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3"

# Make sure required folders exist
os.makedirs(RAW_PDF_DIR, exist_ok=True)
os.makedirs(CHROMA_DB_DIR, exist_ok=True)

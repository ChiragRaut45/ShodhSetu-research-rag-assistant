
"""
Central configuration for ShodhSetu.
"""

import os
from dotenv import load_dotenv

# --- Paths ---
BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

load_dotenv(os.path.join(BASE_DIR, ".env"))

# Temporary local paths during migration
RAW_PDF_DIR = os.path.join(BASE_DIR, "data", "raw_pdfs")
CHROMA_DB_DIR = os.path.join(BASE_DIR, "data", "chroma_db")

# --- Chunking ---
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200

# --- Embedding model ---
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

# --- Vector DB ---
COLLECTION_NAME = "research_papers"
TOP_K_RESULTS = 8

# --- Gemini ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)

# --- Supabase ---
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
SUPABASE_BUCKET = "research-pdfs"

# --- Flask Sessions ---
FLASK_SECRET_KEY = os.getenv("FLASK_SECRET_KEY")
SESSION_EXPIRY_HOURS = int(
    os.getenv("SESSION_EXPIRY_HOURS", "24")
)

# --- Upload Limits ---
MAX_PDF_SIZE = 20 * 1024 * 1024

# --- Local folders during migration ---
os.makedirs(RAW_PDF_DIR, exist_ok=True)
os.makedirs(CHROMA_DB_DIR, exist_ok=True)

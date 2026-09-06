"""
Sets up a local, persistent ChromaDB instance and exposes
simple add/query functions used by the rest of the app.

No server or account needed -- everything is stored in
./data/chroma_db on your own machine.
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CHROMA_DB_DIR, COLLECTION_NAME

import chromadb

_client = None
_collection = None


def get_collection():
    global _client, _collection
    if _collection is None:
        _client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
        _collection = _client.get_or_create_collection(name=COLLECTION_NAME)
    return _collection


def add_chunks(chunks: list[dict], embeddings: list[list[float]]):
    """
    chunks: list of {"id", "text", "metadata"} (from chunker.py / table_extractor.py)
    embeddings: matching list of embedding vectors (from embedder.py)

    Uses upsert (not add) so this is safe to call again on a PDF that was
    already ingested -- e.g. re-ingesting to pick up newly-added table
    chunks won't fail or duplicate the existing text chunks, since chunk
    IDs are deterministic (same paper+page+index always produces the same
    ID). Existing chunks with the same ID get overwritten with identical
    content; new IDs (like new table-row chunks) get added.
    """
    collection = get_collection()
    collection.upsert(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
        embeddings=embeddings
    )


def query(query_embedding: list[float], top_k: int = 5, paper_names: list[str] = None):
    """
    Returns the top_k most similar chunks to the given query embedding.

    paper_names: optional list of specific paper filenames to restrict the
    search to (used for multi-PDF support -- e.g. "only search paper1.pdf
    and paper2.pdf"). If None, searches across every ingested paper.
    """
    collection = get_collection()

    where_filter = None
    if paper_names:
        if len(paper_names) == 1:
            where_filter = {"paper": paper_names[0]}
        else:
            where_filter = {"paper": {"$in": paper_names}}

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=where_filter
    )
    return results


def get_by_metadata(where: dict, limit: int = 10):
    """
    Exact metadata filter lookup -- NOT a vector similarity search.

    Used for cases where we already know precisely what we're looking for
    (e.g. "the type='figure' chunk with figure_number=2 for paper X") and
    want a deterministic match instead of hoping embedding similarity
    happens to rank it highly.

    Returns the raw ChromaDB .get() result: {"documents": [...], "metadatas": [...], ...}
    """
    collection = get_collection()
    return collection.get(where=where, limit=limit, include=["documents", "metadatas"])


def list_papers() -> list[str]:
    """Returns a sorted list of distinct paper filenames currently ingested."""
    collection = get_collection()
    all_items = collection.get(include=["metadatas"])
    papers = {meta["paper"] for meta in all_items["metadatas"] if meta.get("paper")}
    return sorted(papers)


def delete_paper(paper_name: str):
    """Removes all chunks belonging to a specific paper."""
    collection = get_collection()
    collection.delete(where={"paper": paper_name})

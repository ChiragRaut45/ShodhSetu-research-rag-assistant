
"""
Supabase vector database client for ShodhSetu.

Supports session-isolated document management,
vector search and exact figure retrieval.
"""

import uuid
from datetime import datetime, timezone, timedelta

from supabase import create_client

from config import (
    SUPABASE_URL,
    SUPABASE_KEY,
    SUPABASE_BUCKET,
    SESSION_EXPIRY_HOURS
)

_client = None


# ==========================================
# 1. SUPABASE CONNECTION
# ==========================================

def get_client():
    global _client

    if _client is None:
        if not SUPABASE_URL or not SUPABASE_KEY:
            raise RuntimeError(
                "Supabase credentials are missing."
            )

        _client = create_client(
            SUPABASE_URL,
            SUPABASE_KEY
        )

    return _client


# ==========================================
# 2. SESSION MANAGEMENT
# ==========================================

def create_session():

    session_id = str(uuid.uuid4())

    expires_at = datetime.now(timezone.utc) + timedelta(
        hours=SESSION_EXPIRY_HOURS
    )

    get_client().table("sessions").insert({
        "session_id": session_id,
        "expires_at": expires_at.isoformat()
    }).execute()

    return session_id


def is_session_active(session_id):

    if not session_id:
        return False

    response = (
        get_client()
        .table("sessions")
        .select("session_id")
        .eq("session_id", session_id)
        .gt(
            "expires_at",
            datetime.now(timezone.utc).isoformat()
        )
        .limit(1)
        .execute()
    )

    return bool(response.data)


def require_active_session(session_id):

    if not is_session_active(session_id):
        raise PermissionError(
            "Invalid or expired session."
        )


# ==========================================
# 3. DOCUMENT MANAGEMENT
# ==========================================

def create_document(session_id, filename):

    require_active_session(session_id)

    document_id = str(uuid.uuid4())

    storage_path = (
        f"{session_id}/{document_id}/document.pdf"
    )

    document = {
        "document_id": document_id,
        "session_id": session_id,
        "filename": filename,
        "storage_path": storage_path
    }

    get_client().table("documents").insert(
        document
    ).execute()

    return document


def get_document(session_id, document_id):

    require_active_session(session_id)

    response = (
        get_client()
        .table("documents")
        .select("*")
        .eq("session_id", session_id)
        .eq("document_id", document_id)
        .limit(1)
        .execute()
    )

    if not response.data:
        raise PermissionError(
            "Document not found in this session."
        )

    return response.data[0]


# ==========================================
# 4. STORE CHUNKS AND EMBEDDINGS
# ==========================================

def add_chunks(
    chunks,
    embeddings,
    session_id,
    document_id
):

    document = get_document(
        session_id,
        document_id
    )

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Chunks and embeddings count mismatch."
        )

    records = []

    for chunk, embedding in zip(chunks, embeddings):

        if len(embedding) != 384:
            raise ValueError(
                "Expected 384-dimensional embedding."
            )

        metadata = dict(chunk["metadata"])

        # Use the verified document filename
        metadata["paper"] = document["filename"]

        records.append({
            "document_id": document_id,
            "original_chunk_id": str(chunk["id"]),
            "content": chunk["text"],
            "page_number": int(metadata["page"]),
            "embedding": embedding,
            "metadata": metadata
        })

    # Insert in batches to avoid large API requests
    batch_size = 100

    for i in range(0, len(records), batch_size):

        require_active_session(session_id)

        batch = records[i:i + batch_size]

        get_client().table("document_chunks").upsert(
            batch,
            on_conflict="document_id,original_chunk_id"
        ).execute()

    print(f"Stored {len(records)} chunks in Supabase.")


# ==========================================
# 5. VECTOR SIMILARITY SEARCH
# ==========================================

def query(
    query_embedding,
    session_id,
    top_k=5,
    paper_names=None
):

    require_active_session(session_id)

    response = get_client().rpc(
        "match_documents",
        {
            "query_embedding": query_embedding,
            "p_session_id": session_id,
            "match_count": top_k,
            "p_paper_names": paper_names or None
        }
    ).execute()

    results = []

    for row in response.data or []:

        results.append({
            "text": row["text"],
            "paper": row["paper"],
            "page": row["page"],
            "metadata": row["metadata"],
            "similarity": row["similarity"]
        })

    return results


# ==========================================
# 6. EXACT FIGURE SEARCH
# ==========================================

def get_figure_chunks(
    figure_number,
    session_id,
    paper_names=None,
    limit=10
):

    require_active_session(session_id)

    response = get_client().rpc(
        "match_figures",
        {
            "p_session_id": session_id,
            "p_figure_number": figure_number,
            "p_paper_names": paper_names or None,
            "p_limit": limit
        }
    ).execute()

    return [
        {
            "text": row["text"],
            "paper": row["paper"],
            "page": row["page"],
            "metadata": row["metadata"]
        }
        for row in response.data or []
    ]


# ==========================================
# 7. LIST USER PAPERS
# ==========================================

def list_papers(session_id):

    require_active_session(session_id)

    papers = []
    offset = 0
    batch_size = 100

    while True:

        response = (
            get_client()
            .table("documents")
            .select("filename")
            .eq("session_id", session_id)
            .order("filename")
            .range(offset, offset + batch_size - 1)
            .execute()
        )

        rows = response.data or []

        papers.extend(
            row["filename"] for row in rows
        )

        if len(rows) < batch_size:
            break

        offset += batch_size

    return sorted(set(papers))


# ==========================================
# 8. DELETE USER PAPER
# ==========================================

def delete_paper(paper_name, session_id):

    require_active_session(session_id)

    client = get_client()

    response = (
        client.table("documents")
        .select("document_id, storage_path")
        .eq("session_id", session_id)
        .eq("filename", paper_name)
        .execute()
    )

    documents = response.data or []

    if not documents:
        return False

    for document in documents:

        require_active_session(session_id)

        # Delete PDF from private storage
        client.storage.from_(
            SUPABASE_BUCKET
        ).remove([
            document["storage_path"]
        ])

        # Delete document and associated chunks
        client.table("documents").delete().eq(
            "session_id", session_id
        ).eq(
            "document_id",
            document["document_id"]
        ).execute()

    return True

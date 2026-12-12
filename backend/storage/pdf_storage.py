
"""
Private PDF storage using Supabase Storage.
All operations verify document ownership.
"""

from config import SUPABASE_BUCKET, MAX_PDF_SIZE

from vectorstore.supabase_client import (
    get_client,
    get_document
)


def upload_pdf(pdf_path, session_id, document_id):

    document = get_document(session_id, document_id)

    with open(pdf_path, "rb") as file:
        content = file.read(MAX_PDF_SIZE + 1)

    if len(content) > MAX_PDF_SIZE:
        raise ValueError("PDF exceeds the 20 MB limit.")

    if not content.startswith(b"%PDF-"):
        raise ValueError("Invalid PDF file.")

    storage_path = document["storage_path"]

    get_client().storage.from_(
        SUPABASE_BUCKET
    ).upload(
        path=storage_path,
        file=content,
        file_options={
            "content-type": "application/pdf",
            "upsert": "false"
        }
    )

    return storage_path


def download_pdf(session_id, document_id):

    document = get_document(session_id, document_id)

    return get_client().storage.from_(
        SUPABASE_BUCKET
    ).download(
        document["storage_path"]
    )


"""
End-to-end PDF ingestion pipeline.

PDF -> Text extraction -> Chunking
PDF -> Table extraction
PDF -> Publication metadata extraction
PDF -> Figure extraction and Gemini captioning

All chunks -> Embeddings -> Supabase pgvector
"""

import os
import sys

sys.path.append(
    os.path.dirname(os.path.abspath(__file__))
)

from ingestion.pdf_parser import extract_text_by_page
from ingestion.chunker import chunk_pages
from ingestion.table_extractor import extract_table_chunks
from ingestion.metadata_extractor import extract_metadata_chunks
from ingestion.figure_extractor import extract_figure_chunks

from embeddings.embedder import embed_texts

from vectorstore.supabase_client import (
    add_chunks,
    get_document
)


def ingest_pdf(pdf_path, session_id, document_id):

    # Verify document ownership
    document = get_document(session_id, document_id)

    paper_name = document["filename"]

    print(f"Ingesting: {paper_name}")

    # 1. Extract text
    pages = extract_text_by_page(pdf_path)

    print(f"  Extracted {len(pages)} pages")

    # 2. Text chunks
    text_chunks = chunk_pages(pages, paper_name)

    print(f"  Created {len(text_chunks)} text chunks")

    # 3. Table chunks
    table_chunks = extract_table_chunks(
        pdf_path,
        paper_name
    )

    print(f"  Extracted {len(table_chunks)} table chunks")

    # 4. Publication metadata
    metadata_chunks = extract_metadata_chunks(
        pages,
        paper_name
    )

    print(f"  Extracted {len(metadata_chunks)} metadata chunks")

    # 5. Figures and Gemini captions
    print("  Extracting and captioning figures...")

    figure_chunks = extract_figure_chunks(
        pdf_path,
        paper_name,
        pages
    )

    print(f"  Extracted {len(figure_chunks)} figure chunks")

    # Combine all chunks
    all_chunks = (
        text_chunks
        + table_chunks
        + metadata_chunks
        + figure_chunks
    )

    if not all_chunks:
        raise ValueError(
            "No usable content found in the PDF."
        )

    # 6. Generate embeddings
    texts = [chunk["text"] for chunk in all_chunks]

    embeddings = embed_texts(texts)

    print(f"  Generated {len(embeddings)} embeddings")

    # 7. Store in Supabase pgvector
    add_chunks(
        all_chunks,
        embeddings,
        session_id,
        document_id
    )

    print("  Stored in Supabase. Done!")

    return len(all_chunks)

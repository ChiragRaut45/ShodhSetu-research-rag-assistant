"""
End-to-end ingestion pipeline for ONE PDF:

  PDF -> extract text by page -> chunk -> embed -> store in ChromaDB
  PDF -> extract tables -> one chunk per data row -> embed -> store in ChromaDB
  PDF -> extract real publication dates (if any) -> embed -> store in ChromaDB
  PDF -> extract figures -> caption each -> embed -> store in ChromaDB

Run this whenever a new paper is uploaded, before it can be queried.
"""

import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from ingestion.pdf_parser import extract_text_by_page
from ingestion.chunker import chunk_pages
from ingestion.table_extractor import extract_table_chunks
from ingestion.metadata_extractor import extract_metadata_chunks
from ingestion.figure_extractor import extract_figure_chunks
from embeddings.embedder import embed_texts
from vectorstore.chroma_client import add_chunks


def ingest_pdf(pdf_path: str):
    paper_name = os.path.basename(pdf_path)
    print(f"Ingesting: {paper_name}")

    # 1. Extract text page by page (unchanged from before)
    pages = extract_text_by_page(pdf_path)
    print(f"  Extracted {len(pages)} pages")

    # 2. Split into chunks with metadata (unchanged from before)
    text_chunks = chunk_pages(pages, paper_name)
    print(f"  Created {len(text_chunks)} text chunks")

    # 3. Extract tables, one chunk per data row (unchanged from before)
    table_chunks = extract_table_chunks(pdf_path, paper_name)
    print(f"  Extracted {len(table_chunks)} table-row chunks")

    # 4. Extract any real publication date found in front/back matter (unchanged from before)
    metadata_chunks = extract_metadata_chunks(pages, paper_name)
    print(f"  Extracted {len(metadata_chunks)} publication-date chunk(s)")

    # 5. NEW: Extract figures/images and caption each one. This is what
    # makes the pipeline genuinely multimodal -- a question about "what
    # does Figure 3 show" now has something concrete to retrieve.
    # Captioning takes a few seconds per image the first time the model
    # loads, so this step can noticeably slow down ingestion of
    # image-heavy papers -- that's expected, not a bug.
    print(f"  Extracting and captioning figures (this may take a while)...")
    figure_chunks = extract_figure_chunks(pdf_path, paper_name, pages)
    print(f"  Extracted {len(figure_chunks)} figure chunk(s)")

    all_chunks = text_chunks + table_chunks + metadata_chunks + figure_chunks

    if not all_chunks:
        print("  No text, tables, metadata, or figures found -- skipping (is this a scanned/image-only PDF?)")
        return

    # 6. Embed all chunks together
    texts = [c["text"] for c in all_chunks]
    embeddings = embed_texts(texts)
    print(f"  Generated {len(embeddings)} embeddings")

    # 7. Store in ChromaDB
    add_chunks(all_chunks, embeddings)
    print(f"  Stored in vector DB. Done.\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python ingest.py <path_to_pdf>")
    else:
        ingest_pdf(sys.argv[1])

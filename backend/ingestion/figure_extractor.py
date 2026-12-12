
"""
Extracts embedded images (figures, charts, diagrams)
from research paper PDFs using PyMuPDF.

Features:
- Image deduplication using xref and content hash
- Small image and decorative image filtering
- Original research paper caption matching
- Batch image captioning using Gemini API
- Fallback to original captions if Gemini fails
- Compatible with Supabase pgvector metadata
"""

import io
import re
import hashlib
import fitz

from PIL import Image, ImageStat

from captioning.image_captioner import (
    caption_images,
    BATCH_SIZE
)


# ==========================================
# CONFIGURATION
# ==========================================

MIN_WIDTH = 100
MIN_HEIGHT = 100
MIN_STDDEV = 8
MAX_FIGURES_PER_PAPER = 40


_CAPTION_PATTERN = re.compile(
    r"\b(?:Figure|Fig\.)\s*(\d+)\s*[:.]?\s*(.{0,250}?)"
    r"(?=(?:\n\s*\n)|(?:\b(?:Figure|Fig\.)\s*\d)|(?:\bTable\s*\d)|\Z)",
    re.IGNORECASE | re.DOTALL
)


# ==========================================
# CLEAN CAPTION TEXT
# ==========================================

def _clean_caption(text: str) -> str:

    return re.sub(r"\s+", " ", text).strip()


# ==========================================
# EXTRACT ORIGINAL PAPER CAPTIONS
# ==========================================

def _extract_captions_by_page(
    pages: list[dict]
) -> dict[int, list[tuple[int, str]]]:

    """
    Extracts original figure captions from
    the research paper's text.

    Returns:
    {
        page_number: [
            (figure_number, caption_text)
        ]
    }
    """

    captions_by_page = {}

    for page_info in pages:

        page_number = page_info["page"]
        text = page_info["text"]

        if not text:
            continue

        found = []

        for match in _CAPTION_PATTERN.finditer(text):

            fig_num = int(match.group(1))

            caption_text = _clean_caption(
                match.group(2)
            )

            if caption_text:
                found.append(
                    (fig_num, caption_text)
                )

        if found:
            captions_by_page[page_number] = found

    return captions_by_page


# ==========================================
# EXTRACT AND FILTER PDF IMAGES
# ==========================================

def _extract_raw_images(pdf_path: str) -> list[dict]:

    """
    Extracts embedded images from the PDF.

    Filters:
    - Duplicate xrefs
    - Duplicate image bytes
    - Small images
    - Near-solid-color decorative images
    """

    images = []

    seen_xrefs = set()
    seen_hashes = set()

    with fitz.open(pdf_path) as doc:

        for page_number in range(len(doc)):

            page = doc[page_number]

            try:

                image_list = page.get_images(full=True)

            except Exception as e:

                print(
                    f"[figure_extractor] Failed to list "
                    f"images on page {page_number + 1}: {e}"
                )

                continue

            for image_index, img in enumerate(image_list):

                xref = img[0]

                # Skip duplicate image objects
                if xref in seen_xrefs:
                    continue

                seen_xrefs.add(xref)

                # Extract image bytes
                try:

                    base_image = doc.extract_image(xref)

                    image_bytes = base_image["image"]

                except Exception as e:

                    print(
                        f"[figure_extractor] Failed to extract "
                        f"image on page {page_number + 1}: {e}"
                    )

                    continue

                # Skip duplicate image content
                content_hash = hashlib.md5(
                    image_bytes
                ).hexdigest()

                if content_hash in seen_hashes:
                    continue

                seen_hashes.add(content_hash)

                # Convert image to PIL RGB
                try:

                    with Image.open(
                        io.BytesIO(image_bytes)
                    ) as source_image:

                        pil_image = source_image.convert("RGB")

                except Exception as e:

                    print(
                        f"[figure_extractor] Could not decode "
                        f"image on page {page_number + 1}: {e}"
                    )

                    continue

                # Filter small logos and icons
                if (
                    pil_image.width < MIN_WIDTH
                    or pil_image.height < MIN_HEIGHT
                ):
                    pil_image.close()
                    continue

                # Filter decorative solid-color images
                with pil_image.convert("L") as gray_image:

                    stat = ImageStat.Stat(gray_image)

                if stat.stddev[0] < MIN_STDDEV:

                    pil_image.close()
                    continue

                images.append({
                    "page": page_number + 1,
                    "image_index": image_index,
                    "image": pil_image
                })

                # Stop collecting images after the limit
                if len(images) >= MAX_FIGURES_PER_PAPER:

                    print(
                        f"[figure_extractor] Reached maximum "
                        f"{MAX_FIGURES_PER_PAPER} images."
                    )

                    return images

    return images


# ==========================================
# EXTRACT FIGURE CHUNKS
# ==========================================

def extract_figure_chunks(
    pdf_path: str,
    paper_name: str,
    pages: list[dict]
) -> list[dict]:

    """
    Extracts figure chunks using original paper captions
    and Gemini batch-generated visual descriptions.

    Returns chunks compatible with the existing
    embedding and Supabase ingestion pipeline.
    """

    chunks = []

    raw_images = _extract_raw_images(pdf_path)

    print(
        f"[figure_extractor] Found "
        f"{len(raw_images)} valid images."
    )

    if not raw_images:
        return []

    captions_by_page = _extract_captions_by_page(pages)

    caption_cursor = {
        page: 0 for page in captions_by_page
    }

    # ==========================================
    # BATCH IMAGE CAPTIONING USING GEMINI
    # ==========================================

    descriptions = []

    total_batches = (
        len(raw_images) + BATCH_SIZE - 1
    ) // BATCH_SIZE

    try:

        for i in range(
            0,
            len(raw_images),
            BATCH_SIZE
        ):

            batch = raw_images[i:i + BATCH_SIZE]

            batch_number = i // BATCH_SIZE + 1

            print(
                f"[Gemini] Captioning batch "
                f"{batch_number}/{total_batches} "
                f"({len(batch)} images)"
            )

            try:

                batch_descriptions = caption_images(
                    [item["image"] for item in batch]
                )

                if len(batch_descriptions) != len(batch):

                    raise ValueError(
                        "Caption count does not match image count."
                    )

                print(
                    f"[Gemini] Batch {batch_number} "
                    f"completed successfully."
                )

            except Exception as e:

                print(
                    f"[figure_extractor] Batch "
                    f"{batch_number} failed: "
                    f"{type(e).__name__}"
                )

                # Continue using original paper captions
                batch_descriptions = [""] * len(batch)

            descriptions.extend(batch_descriptions)

    finally:

        # Release image memory after captioning
        for img_info in raw_images:

            img_info["image"].close()

    # ==========================================
    # CREATE FIGURE CHUNKS
    # ==========================================

    for img_info, description in zip(
        raw_images,
        descriptions
    ):

        page_number = img_info["page"]
        image_index = img_info["image_index"]

        figure_number = -1
        real_caption = ""

        page_captions = captions_by_page.get(
            page_number,
            []
        )

        cursor = caption_cursor.get(
            page_number,
            0
        )

        # Match original caption to the image
        if cursor < len(page_captions):

            figure_number, real_caption = (
                page_captions[cursor]
            )

            caption_cursor[page_number] = cursor + 1

        # Skip images without useful information
        if not real_caption and not description:
            continue

        # Original caption is the primary text
        if real_caption:

            text = (
                f"Figure {figure_number} "
                f"on page {page_number} "
                f"of {paper_name}: {real_caption}"
            )

            # Gemini description is supplementary
            if description:

                text += (
                    f". Visual description: "
                    f"{description}."
                )

        else:

            text = (
                f"Figure on page {page_number} "
                f"of {paper_name}. "
                f"Visual description: {description}."
            )

        # Preserve existing metadata structure
        chunks.append({

            "id": (
                f"{paper_name}_p{page_number}"
                f"_figure{image_index}"
            ),

            "text": text,

            "metadata": {
                "paper": paper_name,
                "page": page_number,
                "type": "figure",
                "figure_number": figure_number,
                "figure_index": image_index,
                "caption": real_caption,
                "description": description
            }
        })

    successful_captions = sum(
        bool(description)
        for description in descriptions
    )

    print(
        f"[figure_extractor] Gemini captions: "
        f"{successful_captions}/{len(raw_images)}"
    )

    print(
        f"[figure_extractor] Created "
        f"{len(chunks)} figure chunks."
    )

    return chunks


# ==========================================
# STANDALONE TESTING
# ==========================================

if __name__ == "__main__":

    import sys
    import os

    sys.path.insert(
        0,
        os.path.dirname(
            os.path.dirname(os.path.abspath(__file__))
        )
    )

    if len(sys.argv) < 2:

        print(
            "Usage: python -m ingestion.figure_extractor "
            "<path_to_pdf>"
        )

    else:

        from ingestion.pdf_parser import extract_text_by_page

        pdf_path = sys.argv[1]

        paper_name = os.path.basename(pdf_path)

        test_pages = extract_text_by_page(pdf_path)

        result = extract_figure_chunks(
            pdf_path,
            paper_name,
            test_pages
        )

        print(
            f"\nExtracted {len(result)} figure chunks.\n"
        )

        for r in result:

            print(r["text"])
            print("Metadata:", r["metadata"])
            print("-" * 60)

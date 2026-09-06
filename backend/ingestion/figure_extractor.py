"""
Extracts embedded images (figures, charts, diagrams) from each page of a
PDF using PyMuPDF -- the same library already used for text extraction
in pdf_parser.py, so no new PDF-parsing dependency is introduced.

Each surviving image (after de-duplication and junk filtering) is:
  1. Matched to its REAL caption from the paper's own text, if one exists
     nearby (e.g. "Figure 2: Accuracy vs. training epochs") -- this
     becomes the PRIMARY text, since it's the author's own ground truth.
  2. Captioned with BLIP (image_captioner.py) as SUPPLEMENTARY text --
     useful when no real caption is found, or to add visual detail the
     caption text doesn't mention.

Why de-duplication matters:
Research paper PDFs frequently reuse the same embedded image object for
things like a journal logo, a repeated watermark, or a running header
graphic -- PyMuPDF's page.get_images() will report that object again on
every page it appears on. Without de-duplication, a single logo can
produce a "figure chunk" per page, drowning out the small number of
actual, meaningful figures. This is fixed two ways:
  - Same xref (image object) seen again -> skipped.
  - Different xref but pixel-identical bytes (content hash match) -> skipped.
  - Small, size-filtered images (logos/icons) -> skipped, as before.
  - Near-solid-color images (decorative bars/backgrounds, not real
    figures) -> skipped via a low pixel-variance check.
"""

import io
import re
import hashlib
import fitz  # PyMuPDF
from PIL import Image, ImageStat

from captioning.image_captioner import caption_image

MIN_WIDTH = 100
MIN_HEIGHT = 100
MIN_STDDEV = 8          # below this, treat as a near-solid-color decorative image
MAX_FIGURES_PER_PAPER = 40  # safety valve against pathological PDFs

_CAPTION_PATTERN = re.compile(
    r"\b(?:Figure|Fig\.)\s*(\d+)\s*[:.]?\s*(.{0,250}?)"
    r"(?=(?:\n\s*\n)|(?:\b(?:Figure|Fig\.)\s*\d)|(?:\bTable\s*\d)|\Z)",
    re.IGNORECASE | re.DOTALL
)


def _clean_caption(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _extract_captions_by_page(pages: list[dict]) -> dict[int, list[tuple[int, str]]]:
    """
    Scans each page's already-extracted text for "Figure N: ..." /
    "Fig. N ..." patterns.

    Returns: {page_number: [(figure_number, caption_text), ...], ...}
    in the order captions appear on that page.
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
            caption_text = _clean_caption(match.group(2))
            if caption_text:
                found.append((fig_num, caption_text))

        if found:
            captions_by_page[page_number] = found

    return captions_by_page


def _extract_raw_images(pdf_path: str) -> list[dict]:
    """
    Returns: [{"page": int, "image_index": int, "image": PIL.Image}, ...]
    Already de-duplicated (by xref and by content hash) and filtered by
    minimum size and minimum pixel variance.
    """
    images = []
    seen_xrefs = set()
    seen_hashes = set()

    doc = fitz.open(pdf_path)

    for page_number in range(len(doc)):
        page = doc[page_number]
        try:
            image_list = page.get_images(full=True)
        except Exception as e:
            print(f"  [figure_extractor] Warning: failed to list images on page {page_number + 1}: {e}")
            continue

        for image_index, img in enumerate(image_list):
            xref = img[0]

            if xref in seen_xrefs:
                continue  # same image object reused across pages (e.g. logo/watermark)
            seen_xrefs.add(xref)

            try:
                base_image = doc.extract_image(xref)
                image_bytes = base_image["image"]
            except Exception as e:
                print(f"  [figure_extractor] Warning: failed to extract image on page {page_number + 1}: {e}")
                continue

            content_hash = hashlib.md5(image_bytes).hexdigest()
            if content_hash in seen_hashes:
                continue  # pixel-identical image under a different xref
            seen_hashes.add(content_hash)

            try:
                pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            except Exception as e:
                print(f"  [figure_extractor] Warning: could not decode image on page {page_number + 1}: {e}")
                continue

            if pil_image.width < MIN_WIDTH or pil_image.height < MIN_HEIGHT:
                continue  # skip small icons/logos/decorative elements

            stat = ImageStat.Stat(pil_image.convert("L"))
            if stat.stddev[0] < MIN_STDDEV:
                continue  # near-solid-color -- decorative, not a real figure/chart

            images.append({
                "page": page_number + 1,
                "image_index": image_index,
                "image": pil_image
            })

    doc.close()
    return images


def extract_figure_chunks(pdf_path: str, paper_name: str, pages: list[dict]) -> list[dict]:
    """
    pages: the same list already produced by pdf_parser.extract_text_by_page()
           -- reused here so captions can be matched without re-parsing the PDF.

    Returns chunk dicts in the same shape as chunker.py / table_extractor.py
    / metadata_extractor.py, so they flow through the existing add_chunks()
    pipeline with no changes needed elsewhere.
    """
    chunks = []
    raw_images = _extract_raw_images(pdf_path)

    if len(raw_images) > MAX_FIGURES_PER_PAPER:
        print(f"  [figure_extractor] Warning: {len(raw_images)} images found, "
              f"capping at {MAX_FIGURES_PER_PAPER} to avoid runaway extraction")
        raw_images = raw_images[:MAX_FIGURES_PER_PAPER]

    captions_by_page = _extract_captions_by_page(pages)
    # Consume captions in order as we match them to images on the same page,
    # so two images on the same page don't both grab the same caption.
    caption_cursor = {page: 0 for page in captions_by_page}

    for img_info in raw_images:
        page_number = img_info["page"]
        image_index = img_info["image_index"]

        figure_number = -1  # sentinel: "no confidently matched figure number"
        real_caption = ""

        page_captions = captions_by_page.get(page_number, [])
        cursor = caption_cursor.get(page_number, 0)
        if cursor < len(page_captions):
            figure_number, real_caption = page_captions[cursor]
            caption_cursor[page_number] = cursor + 1

        try:
            description = caption_image(img_info["image"])
        except Exception as e:
            print(f"  [figure_extractor] Warning: captioning failed for image on page {page_number}: {e}")
            description = ""

        if not real_caption and not description:
            continue  # nothing useful to say about this image -- skip it

        # Primary text = the paper's OWN caption (ground truth) when available;
        # BLIP's description is supplementary, appended for extra visual detail.
        if real_caption:
            text = f"Figure {figure_number} on page {page_number} of {paper_name}: {real_caption}"
            if description:
                text += f". Visual description: {description}."
        else:
            text = f"Figure on page {page_number} of {paper_name}. Visual description: {description}."

        chunks.append({
            "id": f"{paper_name}_p{page_number}_figure{image_index}",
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

    return chunks


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python figure_extractor.py <path_to_pdf>")
    else:
        from pdf_parser import extract_text_by_page
        test_pages = extract_text_by_page(sys.argv[1])
        result = extract_figure_chunks(sys.argv[1], "test.pdf", test_pages)
        print(f"Extracted {len(result)} figure chunks.\n")
        for r in result:
            print(" ", r["text"])
            print("   metadata:", r["metadata"])

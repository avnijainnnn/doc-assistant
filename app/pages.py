"""Draws a PDF page as an image, with a quote marked the way a highlighter pen would."""
import io
import threading
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image, ImageChops, ImageDraw

from app.graph import find_quote

SCALE = 1.6                # 72 dots per inch x 1.6: sharp enough to read, about 100 KB
MARKER = (232, 255, 79)    # lime
LOCK = threading.Lock()    # the PDF library cannot be used by two threads at once


def draw_page(pdf_path: Path, page_number: int, quote: str = "") -> bytes | None:
    """Return a PNG, or None if the document has no such page."""
    with LOCK, pdfium.PdfDocument(pdf_path) as pdf:
        if not 1 <= page_number <= len(pdf):
            return None
        page = pdf[page_number - 1]
        image = page.render(scale=SCALE).to_pil().convert("RGB")
        if quote:
            marks = Image.new("RGB", image.size, "white")
            pen = ImageDraw.Draw(marks)
            for left, bottom, right, top in quote_boxes(page, quote):
                height = page.get_height()
                pen.rectangle([left * SCALE - 3, (height - top) * SCALE - 3,
                               right * SCALE + 3, (height - bottom) * SCALE + 3], fill=MARKER)
            image = ImageChops.multiply(image, marks)  # black text stays black
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


def quote_boxes(page, quote: str) -> list[tuple[float, float, float, float]]:
    """One box for each line the quote covers."""
    words = page.get_textpage()
    text = words.get_text_range()
    found = find_quote(quote, text)
    if not found:
        return []
    start = text.index(found)
    return [words.get_rect(i) for i in range(words.count_rects(start, len(found)))]

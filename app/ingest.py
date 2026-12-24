"""Step 1: PDFs -> pages -> passages -> a search index on disk.

Run it with:  python -m app.ingest
"""
import json
import re
from pathlib import Path

from pypdf import PdfReader
from qdrant_client import QdrantClient, models

from app import config
from app.embed import Embedder

COLLECTION = "passages"

# Lines repeated on every page (reference numbers, print stamps) and
# table-of-contents rows. They match many questions and answer none.
NOISE = re.compile(r"^(Reference: LIT|Uncontrolled when printed|CONTROLLED CONTENT$)|\.{5,}")


def read_pages(pdf: Path) -> list[tuple[int, str]]:
    """Return (page number, cleaned text). Page 1 is the first page of the file."""
    pages = []
    for number, page in enumerate(PdfReader(pdf).pages, start=1):
        lines = [re.sub(r"\s+", " ", line).strip() for line in (page.extract_text() or "").splitlines()]
        pages.append((number, "\n".join(line for line in lines if line and not NOISE.search(line))))
    return pages


def split_words(text: str, size: int, overlap: int) -> list[str]:
    """Cut text into pieces of about `size` words. Neighbours share `overlap` words."""
    words = list(re.finditer(r"\S+", text))
    pieces, start = [], 0
    while start < len(words):
        end = min(start + size, len(words))
        pieces.append(text[words[start].start():words[end - 1].end()])
        if end == len(words):
            break
        start = end - overlap
    return pieces


def make_chunks(pdf_dir: Path) -> list[dict]:
    """A chunk never crosses a page, so its page number is always exact."""
    chunks = []
    for pdf in sorted(pdf_dir.glob("*.pdf")):
        for page, text in read_pages(pdf):
            for piece in split_words(text, config.CHUNK_WORDS, config.OVERLAP_WORDS):
                chunks.append({"doc_id": pdf.stem, "page": page, "text": piece})
    return chunks


def searchable(chunk: dict) -> str:
    """The text we index: the document name gives a short passage some context."""
    return f"{chunk['doc_id'].replace('-', ' ')}: {chunk['text']}"


def build_index(chunks: list[dict], embedder, index_dir: Path) -> None:
    """Save the passages as JSON and their vectors in a Qdrant database."""
    index_dir.mkdir(parents=True, exist_ok=True)
    vectors = embedder.passages([searchable(c) for c in chunks])
    db = QdrantClient(path=str(index_dir / "qdrant"))
    if db.collection_exists(COLLECTION):
        db.delete_collection(COLLECTION)
    db.create_collection(COLLECTION, vectors_config=models.VectorParams(
        size=len(vectors[0]), distance=models.Distance.COSINE))
    # A point's id is the passage's position in chunks.json
    db.upsert(COLLECTION, points=[
        models.PointStruct(id=i, vector=v, payload={"doc_id": c["doc_id"], "page": c["page"]})
        for i, (c, v) in enumerate(zip(chunks, vectors))])
    db.close()
    # Written last: if this file exists, the index is complete
    (index_dir / "chunks.json").write_text(json.dumps(chunks, indent=1, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    chunks = make_chunks(config.PDF_DIR)
    if not chunks:
        raise SystemExit(f"No text found in the PDFs in {config.PDF_DIR}")
    build_index(chunks, Embedder(), config.INDEX_DIR)
    print(f"Indexed {len(chunks)} passages from {len({c['doc_id'] for c in chunks})} documents")


if __name__ == "__main__":
    main()

"""Step 1-3 of the RAG pipeline: read PDFs and keep document name + page number."""
from dataclasses import dataclass
from pathlib import Path

import pymupdf


@dataclass
class PageText:
    doc_name: str
    page: int      # 1-based page number as printed in a PDF viewer
    text: str


def load_pdf_bytes(data: bytes, doc_name: str) -> list[PageText]:
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # corrupted / not a PDF
        raise ValueError(f"'{doc_name}' could not be opened as a PDF: {exc}") from exc
    pages: list[PageText] = []
    try:
        for number, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append(PageText(doc_name=doc_name, page=number, text=text))
    finally:
        doc.close()
    if not pages:
        raise ValueError(f"'{doc_name}' contains no extractable text (it may be a scanned image PDF).")
    return pages


def load_pdf(path) -> list[PageText]:
    p = Path(path)
    return load_pdf_bytes(p.read_bytes(), p.name)

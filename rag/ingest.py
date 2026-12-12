"""Whole indexing pipeline for one PDF: extract -> chunk -> embed -> store in ChromaDB -> record in SQLite."""
from pathlib import Path

from config import ensure_dirs, settings
from database import db
from rag import vector_store
from rag.embeddings import embed_texts
from rag.pdf_loader import load_pdf_bytes
from rag.text_chunker import chunk_pages


def ingest_bytes(data: bytes, doc_name: str, doc_type: str = "material") -> dict:
    ensure_dirs()
    path = settings.upload_dir / doc_name
    try:
        path.write_bytes(data)
        pages = load_pdf_bytes(data, doc_name)
        chunks = chunk_pages(pages, doc_type)
        if not chunks:
            raise ValueError("No usable text chunks were produced.")
        vector_store.delete_document(doc_name)            # re-upload replaces the old version
        vectors = embed_texts([c.embed_text for c in chunks])
        vector_store.add_chunks(chunks, vectors)
        db.save_document(doc_name, doc_type, len(pages), len(chunks), "Indexed", "", path)
        return {"doc_name": doc_name, "doc_type": doc_type, "status": "Indexed",
                "pages": len(pages), "chunks": len(chunks), "message": ""}
    except Exception as exc:
        db.save_document(doc_name, doc_type, 0, 0, "Error", str(exc), path)
        return {"doc_name": doc_name, "doc_type": doc_type, "status": "Error",
                "pages": 0, "chunks": 0, "message": str(exc)}


def ingest_path(path, doc_type: str = "material") -> dict:
    p = Path(path)
    return ingest_bytes(p.read_bytes(), p.name, doc_type)


SAMPLE_FILES = {"syllabus": "sample_syllabus.pdf", "material": "sample.pdf"}
CONFLICT_FILE = "conflicting_notes.pdf"


def ingest_samples(include_conflict: bool = False) -> list[dict]:
    results = [ingest_path(settings.sample_dir / SAMPLE_FILES["syllabus"], "syllabus"),
               ingest_path(settings.sample_dir / SAMPLE_FILES["material"], "material")]
    if include_conflict:
        results.append(ingest_path(settings.sample_dir / CONFLICT_FILE, "material"))
    return results


def remove_document(doc_name: str) -> None:
    vector_store.delete_document(doc_name)
    db.delete_document_record(doc_name)


def reindex_all() -> list[dict]:
    """Rebuild the index from the stored files (use after switching the embedding model)."""
    results = []
    for rec in db.list_documents():
        p = Path(rec["path"]) if rec.get("path") else None
        if p and p.exists():
            results.append(ingest_path(p, rec["doc_type"]))
    return results

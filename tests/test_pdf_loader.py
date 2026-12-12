import pymupdf
import pytest

from rag.pdf_loader import load_pdf, load_pdf_bytes
from rag.text_chunker import chunk_pages, is_heading


def test_pdf_text_is_extracted(sample_dir):
    pages = load_pdf(sample_dir / "sample.pdf")
    assert len(pages) == 4
    assert all(p.text.strip() for p in pages)
    assert "Machine learning is a branch of artificial intelligence" in pages[0].text


def test_page_numbers_and_document_name_are_preserved(sample_dir):
    pages = load_pdf(sample_dir / "sample.pdf")
    assert [p.page for p in pages] == [1, 2, 3, 4]
    assert {p.doc_name for p in pages} == {"sample.pdf"}
    page_of_kfold = next(p.page for p in pages if "k-fold cross-validation" in p.text)
    assert page_of_kfold == 3                       # known location in the sample PDF


def test_unreadable_pdf_raises_clear_error():
    with pytest.raises(ValueError):
        load_pdf_bytes(b"this is not a pdf", "broken.pdf")


def test_pdf_without_text_is_rejected():
    doc = pymupdf.open()
    doc.new_page()
    with pytest.raises(ValueError, match="no extractable text"):
        load_pdf_bytes(doc.tobytes(), "blank.pdf")


def test_chunks_keep_page_and_section(sample_dir):
    pages = load_pdf(sample_dir / "sample.pdf")
    chunks = chunk_pages(pages, "material", chunk_size=400)
    assert len(chunks) > len(pages)
    by_text = {c.text: c for c in chunks}
    kfold = next(c for t, c in by_text.items() if "k = 10" in t)
    assert kfold.page == 3 and kfold.section == "3.3 Cross-Validation"
    assert all(len(c.text) <= 400 + 120 for c in chunks)           # meaningful, bounded chunks
    assert all(c.doc_name == "sample.pdf" and c.page >= 1 for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_chunks_never_cross_pages(sample_dir):
    pages = {p.page: p.text for p in load_pdf(sample_dir / "sample.pdf")}
    for c in chunk_pages(list(load_pdf(sample_dir / "sample.pdf")), "material"):
        first_words = " ".join(c.text.split()[:6])
        assert first_words in " ".join(pages[c.page].split())


def test_heading_detection():
    assert is_heading("2.1 Linear Regression")
    assert is_heading("Unit 1: Foundations of Machine Learning")
    assert not is_heading("Linear regression is a supervised learning algorithm.")
    assert not is_heading("and the model is trained on the data,")

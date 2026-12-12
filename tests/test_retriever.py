import math

from rag import embeddings, vector_store
from rag.citations import (INSUFFICIENT_MSG, citation_exists_in_index, citations_for, format_citation,
                           validate_citations)
from rag.conflicts import detect_conflicts
from rag.retriever import is_sufficient, retrieve


def test_embeddings_are_deterministic_and_normalised():
    a, b = embeddings.embed_texts(["overfitting and underfitting"] * 2)
    assert a == b and len(a) == embeddings.HASH_DIM
    assert math.isclose(sum(x * x for x in a), 1.0, rel_tol=1e-6)


def test_chunks_are_stored_in_chromadb(indexed):
    assert vector_store.count() >= 10
    docs = {c["doc_name"] for c in vector_store.list_chunks()}
    assert {"sample.pdf", "sample_syllabus.pdf"} <= docs


def test_retrieval_returns_the_right_passage_with_page(indexed):
    ev = retrieve("What is overfitting?", k=3, doc_type="material")
    assert ev[0].doc_name == "sample.pdf" and ev[0].page == 3
    assert "Overfitting is a problem" in ev[0].text
    assert ev[0].eid == "E1" and ev[0].coverage >= 0.5


def test_retrieval_can_filter_by_document_type(indexed):
    assert all(e.doc_type == "syllabus" for e in retrieve("Unit topics", doc_type="syllabus"))


def test_citation_format_contains_document_page_and_section(indexed):
    ev = retrieve("k-fold cross-validation", k=2, doc_type="material")[0]
    assert format_citation(ev.to_dict()) == "sample.pdf, p.3 - 3.3 Cross-Validation"


def test_citations_are_never_invented(indexed):
    evidence = [e.to_dict() for e in retrieve("decision tree entropy", k=3, doc_type="material")]
    valid, invalid = validate_citations(["E1", "E99"], evidence)
    assert valid == ["E1"] and invalid == ["E99"]
    assert citations_for(evidence, ["E99"]) == []
    assert citation_exists_in_index("sample.pdf", 3)
    assert not citation_exists_in_index("sample.pdf", 99)
    assert not citation_exists_in_index("ghost.pdf", 1)


def test_missing_evidence_is_detected(indexed):
    ev = retrieve("What is the capital of France?", doc_type="material")
    ok, reason, _ = is_sufficient("What is the capital of France?", ev)
    assert not ok and "covers only" in reason
    assert "do not contain sufficient information" in INSUFFICIENT_MSG


def test_no_conflict_in_a_single_consistent_document(indexed):
    assert detect_conflicts(retrieve("cross-validation folds", k=6, doc_type="material")) == []


def test_contradictory_documents_are_detected(with_conflict):
    conflicts = detect_conflicts(retrieve("k-fold cross-validation folds", k=6, doc_type="material"))
    assert conflicts, "the k = 10 versus k = 3 contradiction must be found"
    c = conflicts[0]
    assert {c["source_a"].split(",")[0], c["source_b"].split(",")[0]} == {"sample.pdf", "conflicting_notes.pdf"}
    assert "Teacher review required" in c["message"]

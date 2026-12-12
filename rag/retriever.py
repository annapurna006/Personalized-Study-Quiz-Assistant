"""Step 7-8: retrieve relevant chunks (vector similarity + keyword coverage) as Evidence."""
from dataclasses import asdict, dataclass

from config import settings
from rag import embeddings, vector_store
from rag.citations import format_citation
from rag.text_utils import coverage


@dataclass
class Evidence:
    eid: str            # local id used by agents when citing, e.g. "E1"
    chunk_id: str
    text: str
    doc_name: str
    page: int
    section: str
    doc_type: str
    similarity: float
    coverage: float

    def to_dict(self) -> dict:
        d = asdict(self)
        d["citation"] = format_citation(d)
        return d


def _where(doc_type, doc_names):
    conds = []
    if doc_type:
        conds.append({"doc_type": doc_type})
    if doc_names:
        conds.append({"doc_name": {"$in": list(doc_names)}})
    if not conds:
        return None
    return conds[0] if len(conds) == 1 else {"$and": conds}


def retrieve(query: str, k: int | None = None, doc_type: str | None = None,
             doc_names: list[str] | None = None) -> list[Evidence]:
    k = k or settings.top_k
    if not query.strip() or vector_store.count() == 0:
        return []
    qvec = embeddings.embed_texts([query])[0]
    hits = vector_store.query(qvec, n=k * 3, where=_where(doc_type, doc_names))
    scored = []
    for h in hits:
        sim = max(0.0, 1.0 - h["distance"])
        cov = coverage(query, f"{h['section']} {h['text']}")
        sec = coverage(query, h["section"])           # bonus when the section heading matches the query
        scored.append((0.4 * sim + 0.35 * cov + 0.25 * sec, sim, cov, h))
    scored.sort(key=lambda t: t[0], reverse=True)
    return [Evidence(eid=f"E{i}", chunk_id=h["chunk_id"], text=h["text"], doc_name=h["doc_name"],
                     page=int(h["page"]), section=h["section"], doc_type=h["doc_type"],
                     similarity=round(sim, 3), coverage=round(cov, 3))
            for i, (_, sim, cov, h) in enumerate(scored[:k], start=1)]


def is_sufficient(query: str, evidence: list[Evidence]) -> tuple[bool, str, float]:
    """Do the retrieved passages really cover the key terms of the query?"""
    best = max((e.coverage for e in evidence), default=0.0)
    if not evidence:
        return False, "No passages were retrieved from the uploaded documents.", 0.0
    if best < settings.min_coverage:
        return (False, f"Best passage covers only {best:.0%} of the key terms "
                       f"(minimum {settings.min_coverage:.0%}).", best)
    return True, "Sufficient evidence found.", best

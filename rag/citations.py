"""Step 10: citations. Citations are built only from retrieved evidence - never invented."""
from rag import vector_store

INSUFFICIENT_MSG = ("The uploaded documents do not contain sufficient information to answer this. "
                    "Please upload a relevant document or ask the teacher.")


def format_citation(ev) -> str:
    get = ev.get if isinstance(ev, dict) else lambda k, d=None: getattr(ev, k, d)
    text = f"{get('doc_name')}, p.{get('page')}"
    if get("section"):
        text += f" - {get('section')}"
    return text


def citations_for(evidence: list[dict], ids: list[str]) -> list[str]:
    by_id = {e["eid"]: e for e in evidence}
    seen, out = set(), []
    for i in ids:
        if i in by_id:
            c = format_citation(by_id[i])
            if c not in seen:
                seen.add(c)
                out.append(c)
    return out


def validate_citations(cited_ids: list[str], evidence: list[dict]) -> tuple[list[str], list[str]]:
    """Split cited ids into (valid, invalid). Invalid = not among the retrieved evidence."""
    known = {e["eid"] for e in evidence}
    return [i for i in cited_ids if i in known], [i for i in cited_ids if i not in known]


def citation_exists_in_index(doc_name: str, page: int) -> bool:
    """Hard check that a (document, page) really exists in the vector store."""
    return vector_store.has_page(doc_name, page)

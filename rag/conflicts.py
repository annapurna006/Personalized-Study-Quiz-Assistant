"""Scenario 3: find contradictory claims between different uploaded documents.

Two sentences from DIFFERENT documents are flagged when they say almost the same thing
(high key-term overlap) but contain different numbers - e.g. 'k = 10' versus 'k = 3'.
"""
from rag.text_utils import content_stems, extract_numbers, split_sentences


def _words_only(s: str) -> set[str]:
    return {t for t in content_stems(s) if not t.isdigit()}


def detect_conflicts(evidence) -> list[dict]:
    items = []
    for ev in evidence:
        d = ev if isinstance(ev, dict) else ev.to_dict()
        for s in split_sentences(d["text"]):
            if len(s) > 30:
                items.append((d, s))
    found, seen = [], set()
    for i, (da, sa) in enumerate(items):
        for db, sb in items[i + 1:]:
            if da["doc_name"] == db["doc_name"]:
                continue
            na, nb = set(extract_numbers(sa)), set(extract_numbers(sb))
            if not na or not nb or na == nb:
                continue
            wa, wb = _words_only(sa), _words_only(sb)
            if not wa or not wb or len(wa & wb) / len(wa | wb) < 0.6:
                continue
            key = (da["chunk_id"], db["chunk_id"], sa, sb)
            if key in seen:
                continue
            seen.add(key)
            found.append({
                "claim_a": sa, "source_a": f"{da['doc_name']}, p.{da['page']}",
                "claim_b": sb, "source_b": f"{db['doc_name']}, p.{db['page']}",
                "chunk_ids": [da["chunk_id"], db["chunk_id"]],
                "message": (f"CONFLICT: {da['doc_name']} (p.{da['page']}) and {db['doc_name']} "
                            f"(p.{db['page']}) state different values for the same claim. "
                            "Teacher review required - no answer was chosen automatically."),
            })
    return found

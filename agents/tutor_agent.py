"""AGENT 2 - TUTOR AGENT
Receives topics from the Planning Agent, retrieves evidence with RAG, writes grounded study notes,
concept explanations and summaries with citations, detects missing/contradictory evidence and
hands notes + retrieved evidence to the Assessment Agent. It never writes unsupported content."""
import re

from agents import llm
from agents.agent_state import AgentState
from config import settings
from rag.citations import INSUFFICIENT_MSG, citations_for, validate_citations
from rag.conflicts import detect_conflicts
from rag.retriever import is_sufficient, retrieve
from rag.text_utils import coverage, split_sentences

DEF_RE = re.compile(r"^(?:(?:A|An|The)\s+)?(?P<term>[A-Za-z][A-Za-z0-9\- ]{1,40}?)\s+(?:is|are)\s+(?:a|an|the)\s+(?P<defn>.{20,})$")
SYSTEM = ("You are a careful study tutor. Use ONLY the numbered evidence passages provided. "
          "Never add outside facts. Every item must cite evidence ids. Answer with JSON only.")


def _evidence_block(evidence) -> str:
    return "\n".join(f"[{e['eid']}] ({e['doc_name']}, p.{e['page']}) {e['text']}" for e in evidence)


def _grounded(text: str, cites: list[str], ev_by_id: dict) -> bool:
    cited = " ".join(ev_by_id[c]["text"] for c in cites if c in ev_by_id)
    return bool(cited) and coverage(text, cited) >= settings.support_threshold


def _extractive(topic: str, evidence: list[dict], excluded: set[str]) -> dict:
    """Deterministic fallback: assemble notes from the best-matching sentences, quoted from the source."""
    cands = []
    for rank, e in enumerate(evidence):
        if e["chunk_id"] in excluded:
            continue
        for s in split_sentences(e["text"]):
            if 40 <= len(s) <= 300:
                cands.append((coverage(topic, s) + 0.5 * coverage(topic, e["section"]) + (0.15 if DEF_RE.match(s) else 0.0)
                              - rank * 0.01, s, e["eid"]))
    cands.sort(key=lambda t: t[0], reverse=True)
    picked, seen = [], set()
    for _, s, eid in cands:
        if s not in seen and len(picked) < 5:
            picked.append((s, eid))
            seen.add(s)
    picked.sort(key=lambda t: [e["eid"] for e in evidence].index(t[1]))   # keep source order
    concepts = []
    for s, eid in picked:
        m = DEF_RE.match(s)
        if m and len(concepts) < 3:
            term = m.group("term").strip()
            concepts.append({"term": term[0].upper() + term[1:], "explanation": s, "cites": [eid]})
    summary_src = picked[:2]
    return {"summary": " ".join(s for s, _ in summary_src),
            "summary_cites": sorted({e for _, e in summary_src}),
            "study_notes": [{"text": s, "cites": [eid]} for s, eid in picked],
            "concepts": concepts, "mode": "extractive"}


def _llm_notes(topic: str, evidence: list[dict]) -> dict | None:
    data = llm.complete_json(SYSTEM, (
        f"Topic: {topic}\n\nEVIDENCE:\n{_evidence_block(evidence)}\n\n"
        'Return JSON: {"summary": "2-3 simple sentences", "summary_cites": ["E1"], '
        '"study_notes": [{"text": "one clear study point", "cites": ["E1"]}], '
        '"concepts": [{"term": "...", "explanation": "simple explanation", "cites": ["E2"]}]}'))
    if not isinstance(data, dict):
        return None
    ev_by_id = {e["eid"]: e for e in evidence}

    def clean(items):
        kept = []
        for it in items if isinstance(items, list) else []:
            if not isinstance(it, dict):
                continue
            text = it.get("text") or it.get("explanation") or ""
            valid, invalid = validate_citations([str(c) for c in it.get("cites", [])], evidence)
            if text and valid and not invalid and _grounded(text, valid, ev_by_id):
                kept.append({**it, "cites": valid})
        return kept

    notes, concepts = clean(data.get("study_notes")), clean(data.get("concepts"))
    scites, _ = validate_citations([str(c) for c in data.get("summary_cites", [])], evidence)
    summary = data.get("summary", "") if isinstance(data.get("summary"), str) else ""
    if not notes or not summary or not scites or not _grounded(summary, scites, ev_by_id):
        return None
    return {"summary": summary, "summary_cites": scites, "study_notes": notes,
            "concepts": [{"term": c.get("term", ""), "explanation": c["explanation"] if "explanation" in c else c["text"],
                          "cites": c["cites"]} for c in concepts],
            "mode": "llm"}


def build_note(topic: str) -> dict:
    ev = retrieve(topic, k=settings.top_k, doc_type="material")
    ok, reason, best = is_sufficient(topic, ev)
    evidence = [e.to_dict() for e in ev]
    base = {"topic": topic, "evidence": evidence, "conflicts": [], "review": {"decision": "pending", "comment": ""}}
    if not ok:
        return {**base, "status": "insufficient_evidence", "message": INSUFFICIENT_MSG + f" ({reason})",
                "summary": "", "summary_cites": [], "study_notes": [], "concepts": [], "citations": [], "mode": "none"}
    conflicts = detect_conflicts(ev)
    excluded = {cid for c in conflicts for cid in c["chunk_ids"]}
    usable = [e for e in evidence if e["chunk_id"] not in excluded] or []
    gen = (_llm_notes(topic, usable) if usable else None) or _extractive(topic, usable, set())
    all_cites = gen["summary_cites"] + [c for n in gen["study_notes"] for c in n["cites"]]
    note = {**base, **gen, "status": "conflict" if conflicts else "ok", "conflicts": conflicts,
            "message": conflicts[0]["message"] if conflicts else "",
            "citations": citations_for(evidence, all_cites)}
    if not gen["study_notes"]:        # everything relevant was conflicting
        note["message"] = (note["message"] or "") + " No safe notes could be written for this topic."
    return note


def tutor_agent(state: AgentState) -> dict:
    topics = state.get("selected_topics") or state.get("topics") or []
    if not topics:
        return {"error": "No topics to study. Run the Planning Agent first or pick a topic.",
                "messages": [{"from": "Tutor Agent", "to": "-", "content": "Stopped: no topics received."}]}
    notes = [build_note(t) for t in topics]
    ok = sum(n["status"] == "ok" for n in notes)
    msg = {"from": "Tutor Agent", "to": "Assessment Agent",
           "content": f"Hand-off: notes for {len(notes)} topics ({ok} fully grounded, "
                      f"{sum(n['status'] == 'conflict' for n in notes)} with conflicting sources, "
                      f"{sum(n['status'] == 'insufficient_evidence' for n in notes)} with insufficient evidence) "
                      "plus the retrieved evidence passages.",
           "payload": ["notes", "evidence"]}
    return {"notes": notes, "messages": [msg]}


def answer_question(question: str) -> dict:
    """Student Q&A (Scenario 2: missing evidence, Scenario 3: contradictory sources)."""
    ev = retrieve(question, k=settings.top_k, doc_type="material")
    ok, reason, _ = is_sufficient(question, ev)
    evidence = [e.to_dict() for e in ev]
    if not ok:
        return {"status": "insufficient_evidence", "answer": INSUFFICIENT_MSG, "reason": reason,
                "citations": [], "evidence": evidence, "conflicts": []}
    conflicts = detect_conflicts(ev)
    if conflicts:
        return {"status": "conflict", "answer": conflicts[0]["message"], "reason": "Contradictory documents",
                "citations": [conflicts[0]["source_a"], conflicts[0]["source_b"]],
                "evidence": evidence, "conflicts": conflicts}
    answer, cites, mode = None, [], "extractive"
    data = llm.complete_json(SYSTEM, f"Question: {question}\n\nEVIDENCE:\n{_evidence_block(evidence)}\n\n"
                             'Return JSON: {"answer": "short answer using only the evidence", "cites": ["E1"]}')
    if isinstance(data, dict) and isinstance(data.get("answer"), str):
        valid, invalid = validate_citations([str(c) for c in data.get("cites", [])], evidence)
        if valid and not invalid and _grounded(data["answer"], valid, {e["eid"]: e for e in evidence}):
            answer, cites, mode = data["answer"], valid, "llm"
    if answer is None:
        sents = [(coverage(question, s) + 0.5 * coverage(question, e["section"]) + (0.15 if DEF_RE.match(s) else 0.0),
                  coverage(question, s), s, e["eid"])
                 for e in evidence for s in split_sentences(e["text"]) if len(s) >= 40]
        sents.sort(key=lambda t: t[0], reverse=True)
        best = [(raw, s, eid) for _, raw, s, eid in sents[:2] if raw >= settings.min_coverage]
        if not best:
            return {"status": "insufficient_evidence", "answer": INSUFFICIENT_MSG,
                    "reason": "No sentence answers the question.", "citations": [], "evidence": evidence, "conflicts": []}
        answer, cites = " ".join(s for _, s, _ in best), [e for _, _, e in best]
    return {"status": "ok", "answer": answer, "citations": citations_for(evidence, cites),
            "evidence": evidence, "conflicts": [], "mode": mode}

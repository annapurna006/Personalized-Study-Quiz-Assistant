"""AGENT 1 - PLANNING AGENT
Reads the syllabus (and, if there is none, the headings of the study material), identifies
units and topics, orders them, checks which topics the uploaded material really covers, and
hands the plan + ordered topic list to the Tutor Agent."""
import math
import re

from agents import llm
from agents.agent_state import AgentState
from rag import vector_store
from rag.retriever import is_sufficient, retrieve

UNIT_RE = re.compile(r"^(unit|module|chapter)\s+(\d+|[ivxlc]+)\b\s*[:\-\u2013\u2014.]?\s*(.*)$", re.I)
SUBJECT_RE = re.compile(r"^(?:course(?: title)?|subject)\s*[:\-]\s*(.+)$", re.I)
BULLET_RE = re.compile(r"^(?:[\u2022\-*\u00b7\u25aa]|\d+[.)])\s+")
HEADER_ONLY_RE = re.compile(r"^(?:topics?(?: covered)?|contents?)\s*:?\s*$", re.I)
LABEL_RE = re.compile(r"^(?:topics?(?: covered)?|contents?)\s*[:\-]\s*", re.I)


def _split_topics(raw: list[str]) -> list[str]:
    raw = [l for l in raw if not HEADER_ONLY_RE.match(l)]
    bullets = [BULLET_RE.sub("", l).strip() for l in raw if BULLET_RE.match(l)]
    if bullets:
        parts = bullets
    else:
        text = LABEL_RE.sub("", " ".join(raw).strip())
        parts = text.split(";") if ";" in text else text.split(",")
    topics: list[str] = []
    for p in parts:
        p = re.sub(r"^(and|&)\s+", "", p.strip(), flags=re.I).strip(" .")
        if p and p.lower() not in {t.lower() for t in topics}:
            topics.append(p)
    return topics


def parse_syllabus(text: str) -> dict:
    """Rule-based syllabus reader ('Unit N: Title' + 'Topics: a; b; c')."""
    subject, units, cur = None, [], None
    for line in (l.strip() for l in text.splitlines()):
        if not line:
            continue
        m = UNIT_RE.match(line)
        if m:
            cur = {"unit": f"{m.group(1).title()} {m.group(2).upper()}", "title": m.group(3).strip(), "raw": []}
            units.append(cur)
        elif cur is None:
            s = SUBJECT_RE.match(line)
            if s and not subject:
                subject = s.group(1).strip()
        else:
            cur["raw"].append(line)
    out = [{"unit": u["unit"], "title": u["title"], "topics": _split_topics(u["raw"])} for u in units]
    return {"subject": subject, "units": [u for u in out if u["topics"]]}


def _structure_from_materials() -> dict:
    """No syllabus uploaded: derive units/topics from section headings of the study material."""
    topics: list[str] = []
    for c in vector_store.list_chunks(doc_type="material"):
        sec = re.sub(r"^\d+(\.\d+)*\s+", "", c["section"]).strip()
        if sec and sec.lower() not in {t.lower() for t in topics}:
            topics.append(sec)
    return {"subject": None, "units": [{"unit": "Unit 1", "title": "Topics found in the study material",
                                        "topics": topics}] if topics else []}


def _llm_structure(text: str) -> dict | None:
    data = llm.complete_json(
        "You are a curriculum planner. Read the syllabus and answer with JSON only.",
        f"SYLLABUS TEXT:\n{text[:6000]}\n\nReturn JSON: {{\"subject\": str, \"units\": [{{\"unit\": \"Unit 1\", "
        "\"title\": str, \"topics\": [str, ...]}}]}}. List topics in a sensible study order. "
        "Use only topics that appear in the text.")
    if not isinstance(data, dict) or not isinstance(data.get("units"), list):
        return None
    units = []
    for u in data["units"]:
        topics = [t.strip() for t in u.get("topics", []) if isinstance(t, str) and t.strip()]
        if topics:
            units.append({"unit": str(u.get("unit", f"Unit {len(units) + 1}")),
                          "title": str(u.get("title", "")), "topics": topics})
    return {"subject": data.get("subject"), "units": units} if units else None


def planning_agent(state: AgentState) -> dict:
    chunks = vector_store.list_chunks(doc_type="syllabus", doc_name=state.get("syllabus_doc") or None)
    source_docs = sorted({c["doc_name"] for c in chunks})
    structure, mode = None, "rule-based"
    if chunks:
        text = "\n".join(c["text"] for c in chunks)
        structure = _llm_structure(text)
        if structure:
            mode = "llm"
        else:
            structure = parse_syllabus(text)
    if not structure or not structure["units"]:
        structure = _structure_from_materials()
        source_docs = sorted({c["doc_name"] for c in vector_store.list_chunks(doc_type="material")})
        mode = "headings-of-material"
    if not structure["units"]:
        return {"error": "No documents are indexed yet. Upload a syllabus and study material first.",
                "messages": [{"from": "Planning Agent", "to": "-", "content": "Stopped: no indexed documents."}]}

    order, units_out, covered_topics = 0, [], []
    for u in structure["units"]:
        topics_out = []
        for t in u["topics"]:
            order += 1
            ev = retrieve(t, k=4, doc_type="material")
            ok, _, _ = is_sufficient(t, ev)
            n_chunks = sum(1 for e in ev if e.coverage >= 0.5)
            topics_out.append({
                "order": order, "topic": t, "day": math.ceil(order / 2),
                "est_minutes": 20 + 10 * min(n_chunks, 4) if ok else 0,
                "covered": ok,
                "sources": sorted({f"{e.doc_name}, p.{e.page}" for e in ev if e.coverage >= 0.5})[:3] if ok else [],
            })
            if ok:
                covered_topics.append(t)
        units_out.append({"unit": u["unit"], "title": u["title"], "topics": topics_out})

    subject = state.get("subject") or structure.get("subject") or "Study Plan"
    plan = {"subject": subject, "source_docs": source_docs, "units": units_out, "generation_mode": mode}
    total = sum(len(u["topics"]) for u in units_out)
    msg = {"from": "Planning Agent", "to": "Tutor Agent",
           "content": f"Hand-off: {len(units_out)} units, {total} topics ({len(covered_topics)} covered by the "
                      f"uploaded material). Plan + ordered topic list passed to the Tutor Agent.",
           "payload": ["plan", "topics"]}
    return {"plan": plan, "topics": covered_topics, "subject": subject, "messages": [msg]}

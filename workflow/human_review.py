"""Human-in-the-loop: the LangGraph workflow ends at this gate, which saves a PENDING learning
package. A teacher then approves / revises / rejects it; only then is a final package produced."""
import copy
from datetime import datetime, timezone

from agents.agent_state import AgentState
from database import db
from database.models import APPROVED, FINAL_STATUSES, PENDING, REJECTED, REVISED
from rag.citations import citations_for


# ---------------------------------------------------------------- LangGraph node
def human_review_gate(state: AgentState) -> dict:
    subject = state.get("subject") or (state.get("plan") or {}).get("subject") or \
        ", ".join(state.get("selected_topics", [])[:3]) or "Learning package"
    data = {"subject": subject, "plan": state.get("plan") or {}, "notes": state.get("notes", []),
            "quiz": state.get("quiz", []), "flags": state.get("flags", []),
            "messages": list(state.get("messages", []))}
    pid = db.create_package(subject, data, PENDING)
    msg = {"from": "Human Review", "to": "Teacher",
           "content": f"Learning package #{pid} saved with status '{PENDING}'. "
                      f"{len(data['flags'])} flagged item(s) wait for the teacher's decision.",
           "payload": ["package_id"]}
    return {"package_id": pid, "status": PENDING, "messages": [msg]}


# ---------------------------------------------------------------- review logic
def _agent_ok_note(n: dict) -> bool:
    return n.get("status") == "ok"


def _agent_ok_question(q: dict) -> bool:
    return q.get("verification", {}).get("status") == "verified"


def item_included(decision: str, agent_ok: bool) -> tuple[bool, str]:
    if decision in ("approved", "edited"):
        return True, ""
    if decision == "rejected":
        return False, "rejected by teacher"
    if agent_ok:
        return True, ""
    return False, "flagged by the agents and not approved by the teacher"


def has_edits(data: dict) -> bool:
    """True when the teacher changed the generated content (edited anything, or removed agent-verified items)."""
    for n in data.get("notes", []):
        d = n["review"]["decision"]
        if d == "edited" or (d == "rejected" and _agent_ok_note(n)):
            return True
    for q in data.get("quiz", []):
        d = q["review"]["decision"]
        if d == "edited" or (d == "rejected" and _agent_ok_question(q)):
            return True
    return False


def build_final_package(package_id: int, data: dict, status: str, comment: str) -> dict:
    notes, quiz, excluded = [], [], []
    for n in data.get("notes", []):
        inc, why = item_included(n["review"]["decision"], _agent_ok_note(n))
        if not inc:
            excluded.append({"type": "notes", "id": n["topic"], "reason": why})
            continue
        notes.append({"topic": n["topic"], "summary": n["summary"], "study_notes": n["study_notes"],
                      "concepts": n["concepts"], "citations": n["citations"],
                      "review_status": n["review"]["decision"], "teacher_comment": n["review"].get("comment", "")})
    notes_by_topic = {n["topic"]: n for n in data.get("notes", [])}
    for q in data.get("quiz", []):
        inc, why = item_included(q["review"]["decision"], _agent_ok_question(q))
        if not inc:
            excluded.append({"type": "question", "id": q["id"], "reason": why, "question": q["question"]})
            continue
        ev = notes_by_topic.get(q["topic"], {}).get("evidence", [])
        quiz.append({"id": q["id"], "topic": q["topic"], "question": q["question"], "options": q["options"],
                     "correct": q["correct"], "explanation": q["explanation"],
                     "citations": q.get("citations") or citations_for(ev, q.get("evidence_ids", [])),
                     "review_status": q["review"]["decision"], "teacher_comment": q["review"].get("comment", "")})
    return {"package_id": package_id, "subject": data.get("subject", ""), "status": status,
            "teacher_comment": comment, "reviewed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "study_plan": data.get("plan", {}), "notes": notes, "quiz": quiz, "excluded_items": excluded}


def apply_review(package_id: int, decision: str, comment: str, data: dict) -> dict:
    """decision: 'approve' | 'revise' | 'reject'. `data` is the package content with the teacher's
    per-item decisions and edits already applied. Returns the stored package."""
    pkg = db.get_package(package_id)
    if pkg is None:
        raise ValueError(f"Package {package_id} does not exist.")
    if pkg["status"] != PENDING:
        raise ValueError(f"Package {package_id} was already reviewed (status: {pkg['status']}).")
    if decision not in ("approve", "revise", "reject"):
        raise ValueError("decision must be approve, revise or reject")
    data = copy.deepcopy(data)
    if decision == "reject":
        status, final = REJECTED, None
    else:
        status = REVISED if (decision == "revise" or has_edits(data)) else APPROVED
        final = build_final_package(package_id, data, status, comment)
    db.update_package(package_id, data, status, final, comment)
    db.add_review_log(package_id, decision, status, comment)
    return db.get_package(package_id)


def package_to_markdown(final: dict) -> str:
    L = [f"# {final['subject']} - Learning Package #{final['package_id']}",
         f"**Review status:** {final['status']}  |  **Reviewed:** {final['reviewed_at']}"]
    if final.get("teacher_comment"):
        L.append(f"**Teacher comment:** {final['teacher_comment']}")
    L.append("\n## Study plan")
    for u in final.get("study_plan", {}).get("units", []):
        L.append(f"- **{u['unit']}: {u['title']}**")
        for t in u["topics"]:
            L.append(f"  - Day {t['day']}: {t['topic']} (~{t['est_minutes']} min)")
    L.append("\n## Study notes")
    for n in final["notes"]:
        L += [f"### {n['topic']}", n["summary"], ""]
        L += [f"- {p['text']}" for p in n["study_notes"]]
        L.append("\n*Sources:* " + "; ".join(n["citations"]))
    L.append("\n## Quiz")
    for i, q in enumerate(final["quiz"], 1):
        L.append(f"\n**{i}. {q['question']}**")
        L += [f"   - {k}) {v}" for k, v in q["options"].items()]
        L.append(f"   - *Answer:* {q['correct']} - {q['explanation']}")
        L.append(f"   - *Sources:* {'; '.join(q['citations'])}  (review: {q['review_status']})")
    if final["excluded_items"]:
        L.append("\n## Excluded after review")
        L += [f"- {e['type']} {e['id']}: {e['reason']}" for e in final["excluded_items"]]
    return "\n".join(L)

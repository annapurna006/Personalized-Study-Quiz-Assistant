import copy

import pandas as pd
import streamlit as st

from database import db
from database.models import PENDING
from ui import components as c
from workflow import human_review as hr

CHOICES = ["Pending", "Approve", "Edit", "Reject"]
MAP = {"Pending": "pending", "Approve": "approved", "Edit": "edited", "Reject": "rejected"}


def _collect(pid: int, data: dict) -> dict:
    """Read the teacher's widget values and apply them to a copy of the package data."""
    ss, out = st.session_state, copy.deepcopy(data)
    for i, n in enumerate(out["notes"]):
        dec = MAP[ss.get(f"{pid}-n{i}-dec", "Pending")]
        n["review"] = {"decision": dec, "comment": ss.get(f"{pid}-n{i}-com", "")}
        if dec == "edited":
            n.setdefault("original", {"summary": n["summary"], "study_notes": copy.deepcopy(n["study_notes"])})
            n["summary"] = ss.get(f"{pid}-n{i}-sum", n["summary"])
            for j, p in enumerate(n["study_notes"]):
                p["text"] = ss.get(f"{pid}-n{i}-p{j}", p["text"])
    for i, q in enumerate(out["quiz"]):
        dec = MAP[ss.get(f"{pid}-q{i}-dec", "Pending")]
        q["review"] = {"decision": dec, "comment": ss.get(f"{pid}-q{i}-com", "")}
        if dec == "edited":
            q.setdefault("original", {k: copy.deepcopy(q[k]) for k in ("question", "options", "correct", "explanation")})
            q["question"] = ss.get(f"{pid}-q{i}-text", q["question"])
            q["options"] = {k: ss.get(f"{pid}-q{i}-o{k}", v) for k, v in q["options"].items()}
            q["correct"] = ss.get(f"{pid}-q{i}-cor", q["correct"])
            q["explanation"] = ss.get(f"{pid}-q{i}-exp", q["explanation"])
    return out


def _note_editor(pid, i, n):
    c.render_note(n, show_evidence=False)
    with st.expander("✏️ Edit this note"):
        st.text_area("Summary", n["summary"], key=f"{pid}-n{i}-sum")
        for j, p in enumerate(n["study_notes"]):
            st.text_input(f"Point {j + 1}", p["text"], key=f"{pid}-n{i}-p{j}")
    st.radio("Decision", CHOICES, horizontal=True, key=f"{pid}-n{i}-dec",
             help="Pending notes are included only if the agents verified them. Flagged notes need an explicit Approve or Edit.")
    st.text_input("Comment / correction note", key=f"{pid}-n{i}-com")


def _question_editor(pid, i, q):
    c.render_question(q, reveal=True)
    with st.expander("✏️ Edit this question"):
        st.text_area("Question", q["question"], key=f"{pid}-q{i}-text")
        for k, v in q["options"].items():
            st.text_input(f"Option {k}", v, key=f"{pid}-q{i}-o{k}")
        st.selectbox("Correct option", list(q["options"]), index=list(q["options"]).index(q["correct"]),
                     key=f"{pid}-q{i}-cor")
        st.text_area("Explanation", q["explanation"], key=f"{pid}-q{i}-exp")
    st.radio("Decision", CHOICES, horizontal=True, key=f"{pid}-q{i}-dec",
             help="Flagged (unsupported) questions are excluded from the final package unless you Approve or Edit them.")
    st.text_input("Comment / correction note", key=f"{pid}-q{i}-com")


def _history():
    pk = db.list_packages()
    if pk:
        st.subheader("All packages")
        st.dataframe(pd.DataFrame([{"id": p["id"], "subject": p["subject"], "status": p["status"],
                                    "updated": p["updated_at"], "teacher comment": p["teacher_comment"]} for p in pk]),
                     hide_index=True)


def render():
    st.header("Teacher Review")
    st.caption("Human-in-the-loop: nothing becomes a final learning package until a teacher decides.")
    if st.session_state.get("review_msg"):
        st.success(st.session_state.pop("review_msg"))
    pending = db.list_packages(PENDING)
    if not pending:
        st.info("No packages are waiting for review. Generate a quiz first.")
        _history()
        return
    pid = st.selectbox("Pending learning package", [p["id"] for p in pending],
                       format_func=lambda i: next(f"#{p['id']} - {p['subject']} ({p['created_at']})" for p in pending if p["id"] == i))
    pkg = db.get_package(pid)
    data = pkg["data"]
    m = st.columns(4)
    m[0].metric("Status", pkg["status"])
    m[1].metric("Topics with notes", len(data["notes"]))
    m[2].metric("Questions", len(data["quiz"]))
    m[3].metric("Flagged items", len(data["flags"]))
    if data["flags"]:
        st.subheader("🚩 Flagged for your decision")
        for f in data["flags"]:
            label = {"unsupported_question": "Unsupported question", "missing_evidence": "Missing evidence",
                     "conflict": "Contradictory sources"}[f["type"]]
            st.error(f"**{label}** - {f['topic']} ({f['item_id']})\n\n{f['detail']}")
    tab1, tab2, tab3 = st.tabs(["Study notes", "Quiz questions", "Agent communication log"])
    with tab1:
        for i, n in enumerate(data["notes"]):
            with st.expander(f"📘 {n['topic']}", expanded=n["status"] != "ok"):
                _note_editor(pid, i, n)
    with tab2:
        for i, q in enumerate(data["quiz"]):
            with st.container(border=True):
                _question_editor(pid, i, q)
    with tab3:
        c.agent_log(data.get("messages", []))

    st.divider()
    st.subheader("Final decision")
    comment = st.text_area("Overall review comment", key=f"{pid}-overall")
    b = st.columns(3)
    decision = None
    if b[0].button("✅ Approve package", type="primary",
                   help="Becomes 'Revised' automatically if you edited or removed agent-verified content."):
        decision = "approve"
    if b[1].button("✏️ Save as revised"):
        decision = "revise"
    if b[2].button("⛔ Reject package"):
        decision = "reject"
    if decision:
        res = hr.apply_review(pid, decision, comment, _collect(pid, data))
        extra = "" if not res["final"] else (f" Final package: {len(res['final']['quiz'])} questions, "
                                              f"{len(res['final']['excluded_items'])} item(s) excluded.")
        st.session_state["review_msg"] = f"Package #{pid} saved with status **{res['status']}**.{extra}"
        st.rerun()
    _history()

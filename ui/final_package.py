import json

import streamlit as st

from database import db
from database.models import FINAL_STATUSES
from ui import components as c
from workflow.human_review import package_to_markdown


def render():
    st.header("Final Learning Package")
    pk = [p for p in db.list_packages() if p["status"] in FINAL_STATUSES]
    if not pk:
        st.info("No approved or revised packages yet. A teacher must approve a package in **Teacher Review** first.")
        return
    pid = st.selectbox("Package", [p["id"] for p in pk],
                       format_func=lambda i: next(f"#{p['id']} - {p['subject']} [{p['status']}]" for p in pk if p["id"] == i))
    f = next(p for p in pk if p["id"] == pid)["final"]
    c.show_badges((f"Review status: {f['status']}", "green" if f["status"] == "Approved" else "blue"),
                  (f"Reviewed {f['reviewed_at']}", "grey"))
    if f["teacher_comment"]:
        st.info(f"Teacher comment: {f['teacher_comment']}")
    d = st.columns(2)
    d[0].download_button("⬇ Download JSON", json.dumps(f, indent=2), f"learning_package_{pid}.json", "application/json")
    d[1].download_button("⬇ Download Markdown", package_to_markdown(f), f"learning_package_{pid}.md", "text/markdown")

    st.subheader("Study plan")
    for u in f["study_plan"].get("units", []):
        st.markdown(f"**{u['unit']}: {u['title']}**")
        for t in u["topics"]:
            st.markdown(f"- Day {t['day']}: {t['topic']} (~{t['est_minutes']} min)")
    st.subheader("Topic-wise notes")
    for n in f["notes"]:
        with st.expander(f"📘 {n['topic']}  ·  {n['review_status']}"):
            st.markdown(f"**Summary.** {n['summary']}")
            for p in n["study_notes"]:
                st.markdown(f"- {p['text']}")
            for k in n["concepts"]:
                st.markdown(f"- **{k['term']}** - {k['explanation']}")
            st.caption(" · ".join(f"📄 {x}" for x in n["citations"]))
            if n["teacher_comment"]:
                st.caption(f"Teacher: {n['teacher_comment']}")
    st.subheader("Quiz")
    for i, q in enumerate(f["quiz"], 1):
        with st.container(border=True):
            c.render_question({**q, "verification": {}}, i)
            c.show_badges((f"review: {q['review_status']}", "green" if q["review_status"] != "edited" else "blue"))
            if q["teacher_comment"]:
                st.caption(f"Teacher: {q['teacher_comment']}")
    if f["excluded_items"]:
        st.subheader("Excluded by the review")
        for e in f["excluded_items"]:
            st.warning(f"{e['type']} **{e['id']}** - {e['reason']}" + (f"\n\n> {e['question']}" if e.get("question") else ""))

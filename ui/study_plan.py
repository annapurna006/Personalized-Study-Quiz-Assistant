import pandas as pd
import streamlit as st

from database import db
from ui import components as c
from workflow.langgraph_workflow import run_planning


def render():
    st.header("Generate Study Plan")
    st.caption("Agent 1 - the Planning Agent reads the syllabus, finds units and topics and orders them.")
    syl = [d["name"] for d in db.list_documents() if d["doc_type"] == "syllabus" and d["status"] == "Indexed"]
    choice = st.selectbox("Subject / syllabus", syl or ["(no syllabus - use headings of the study material)"])
    if st.button("Run Planning Agent", type="primary"):
        with st.spinner("Planning Agent is reading the syllabus..."):
            s = run_planning(choice if syl else None)
        if s.get("error"):
            st.error(s["error"])
        else:
            st.session_state["plan"] = s["plan"]
            st.session_state["topics"] = s["topics"]
            st.session_state["plan_messages"] = s["messages"]
    plan = st.session_state.get("plan")
    if not plan or not plan.get("units"):
        st.info("No plan yet. Index documents, then run the Planning Agent.")
        return
    c.show_badges((f"mode: {plan['generation_mode']}", "grey"), (f"sources: {', '.join(plan['source_docs'])}", "blue"))
    st.subheader(plan["subject"])
    rows = []
    for u in plan["units"]:
        with st.expander(f"{u['unit']}: {u['title']}", expanded=True):
            for t in u["topics"]:
                icon = "✅" if t["covered"] else "⚠️"
                st.markdown(f"{icon} **{t['topic']}** - day {t['day']}, ~{t['est_minutes']} min"
                            + ("" if t["covered"] else "  _(not covered by the uploaded material)_"))
        rows += [{"Day": t["day"], "Unit": u["unit"], "Topic": t["topic"], "Minutes": t["est_minutes"],
                  "Covered": t["covered"], "Sources": "; ".join(t["sources"])} for t in u["topics"]]
    st.subheader("Topic-wise study plan")
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    if st.session_state.get("plan_messages"):
        with st.expander("Hand-off to the Tutor Agent"):
            c.agent_log(st.session_state["plan_messages"])
    st.button("Next: study notes →", on_click=c.go, args=(c.PAGE_NOTES,))

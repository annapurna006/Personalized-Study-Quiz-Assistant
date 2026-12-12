import streamlit as st

from agents.tutor_agent import answer_question
from ui import components as c
from workflow.langgraph_workflow import run_notes


def topic_options() -> list[str]:
    plan = st.session_state.get("plan") or {}
    return [t["topic"] for u in plan.get("units", []) for t in u["topics"]]


def render():
    st.header("Generate Study Notes")
    st.caption("Agent 2 - the Tutor Agent retrieves passages from your PDFs and writes cited notes. It never adds outside facts.")
    options = topic_options()
    chosen = st.multiselect("Topics", options, default=options[:1] if options else [])
    custom = st.text_input("…or type your own topic (comma-separated)")
    topics = chosen + [t.strip() for t in custom.split(",") if t.strip()]
    if st.button("Run Tutor Agent", type="primary", disabled=not topics):
        with st.spinner("Retrieving evidence and writing notes..."):
            s = run_notes(topics)
        if s.get("error"):
            st.error(s["error"])
        else:
            st.session_state["notes_result"] = s["notes"]
    for note in st.session_state.get("notes_result", []):
        with st.expander(f"📘 {note['topic']}", expanded=True):
            c.render_note(note)

    st.divider()
    st.subheader("Ask a question about your uploaded materials")
    q = st.text_input("Your question", placeholder="e.g. What is cross-validation?  /  How does a transformer work?")
    if st.button("Ask") and q.strip():
        with st.spinner("Searching your documents..."):
            r = answer_question(q.strip())
        if r["status"] == "ok":
            st.success(r["answer"])
            st.caption(" · ".join(f"📄 {x}" for x in r["citations"]))
        elif r["status"] == "conflict":
            st.error("⚠️ " + r["answer"])
            for cf in r["conflicts"]:
                st.markdown(f"- **{cf['source_a']}**: {cf['claim_a']}\n- **{cf['source_b']}**: {cf['claim_b']}")
        else:
            st.warning(r["answer"])
            st.caption(f"Reason: {r['reason']}")
        with st.expander("Retrieved passages"):
            for e in r["evidence"]:
                st.markdown(f"**{e['citation']}** (coverage {e['coverage']})")
                st.write(e["text"])
    st.button("Next: quiz →", on_click=c.go, args=(c.PAGE_QUIZ,))

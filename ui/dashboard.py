import streamlit as st

from agents import llm
from database import db
from database.models import ALL_STATUSES
from rag import embeddings, ingest, vector_store
from ui import components as c


def _run_demo():
    with st.spinner("Indexing sample documents and running all three agents..."):
        ingest.ingest_samples(include_conflict=False)
        from workflow.langgraph_workflow import run_full
        s = run_full(num_questions=8, inject_unsupported_demo=True)
    if s.get("error"):
        st.error(s["error"])
        return
    st.session_state["plan"] = s["plan"]
    st.session_state["quiz_result"] = s
    st.success(f"Demo pipeline finished. Learning package #{s['package_id']} is waiting in Teacher Review.")


def render():
    st.title("🎓 Personalized Study and Quiz Assistant")
    st.write("Upload your syllabus and study PDFs. Three cooperating AI agents (built with **LangGraph**) plan your studies, "
             "write source-cited notes and create verified quizzes - and a teacher reviews everything before it is final.")
    docs = db.list_documents()
    indexed = [d for d in docs if d["status"] == "Indexed"]
    counts = {s: len(db.list_packages(s)) for s in ALL_STATUSES}
    col = st.columns(5)
    col[0].metric("Documents indexed", len(indexed))
    col[1].metric("Text chunks", vector_store.count())
    col[2].metric("Pending review", counts["Pending"])
    col[3].metric("Approved / Revised", counts["Approved"] + counts["Revised"])
    col[4].metric("Rejected", counts["Rejected"])

    status = llm.ollama_status()
    emb = embeddings.backend()
    with st.container(border=True):
        st.markdown("**System status**")
        if status["reachable"] and status["llm_ready"]:
            st.success(f"Ollama is running - LLM `{llm.settings.llm_model}` ready. Embeddings: **{emb}**.")
        elif status["reachable"]:
            st.warning(f"Ollama is running but model `{llm.settings.llm_model}` is not installed "
                       f"(`ollama pull {llm.settings.llm_model}`). Using built-in extractive mode. Embeddings: **{emb}**.")
        else:
            st.info("Ollama is not running - the app works in built-in **extractive mode** (every sentence is quoted "
                    f"from your PDFs). Start Ollama for LLM-written notes. Embeddings: **{emb}**.")
        if st.button("Re-check Ollama and re-index documents"):
            llm.ollama_status(force=True)
            embeddings.reset_backend_cache()
            res = ingest.reindex_all()
            st.toast(f"Re-indexed {len(res)} document(s) with embedding backend: {embeddings.backend()}")
            st.rerun()

    st.subheader("Quick start")
    q = st.columns(3)
    if q[0].button("Load sample documents"):
        for r in ingest.ingest_samples(False):
            (st.success if r["status"] == "Indexed" else st.error)(f"{r['doc_name']}: {r['status']} {r['message']}")
    if q[1].button("Load samples + contradictory source",
                   help="Adds conflicting_notes.pdf, which disagrees with sample.pdf (Scenario 3)."):
        for r in ingest.ingest_samples(True):
            (st.success if r["status"] == "Indexed" else st.error)(f"{r['doc_name']}: {r['status']} {r['message']}")
    if q[2].button("▶ Run complete demo pipeline", type="primary"):
        _run_demo()

    st.subheader("How it works")
    st.markdown(
        "1. **Upload** PDFs → text is extracted page by page, chunked, embedded and stored in ChromaDB.\n"
        "2. **Planning Agent** reads the syllabus → units, topics and a day-by-day study plan.\n"
        "3. **Tutor Agent** retrieves evidence (RAG) → notes, concept explanations and summaries with *document + page* citations.\n"
        "4. **Assessment Agent** writes four-option MCQs and **verifies each one against the evidence**; unsupported ones are rejected and flagged.\n"
        "5. **Teacher review** → approve, edit or reject; only then does a **final learning package** exist.")
    from pathlib import Path
    img = Path(__file__).resolve().parent.parent / "images" / "workflow.png"
    if img.exists():
        st.image(str(img), caption="Architecture and agent workflow")
    st.subheader("Go to")
    nav = st.columns(6)
    for i, p in enumerate([c.PAGE_UPLOAD, c.PAGE_PLAN, c.PAGE_NOTES, c.PAGE_QUIZ, c.PAGE_REVIEW, c.PAGE_FINAL]):
        nav[i].button(p, key=f"nav{i}", on_click=c.go, args=(p,))

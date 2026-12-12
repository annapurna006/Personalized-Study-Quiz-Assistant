import pandas as pd
import streamlit as st

from database import db
from rag import ingest


def _process(files, doc_type):
    for f in files:
        with st.status(f"Processing {f.name} ...", expanded=False) as s:
            r = ingest.ingest_bytes(f.getvalue(), f.name, doc_type)
            if r["status"] == "Indexed":
                s.update(label=f"✅ {f.name}: {r['pages']} pages → {r['chunks']} chunks indexed", state="complete")
            else:
                s.update(label=f"❌ {f.name}: {r['message']}", state="error")


def render():
    st.header("Upload Study Materials")
    st.caption("Steps run for every file: extract text → keep page numbers → chunk → embed → store in ChromaDB.")
    a, b = st.columns(2)
    with a:
        syl = st.file_uploader("Syllabus PDF", type="pdf", accept_multiple_files=True, key="syl_up")
    with b:
        mats = st.file_uploader("Study material PDFs (several allowed)", type="pdf", accept_multiple_files=True, key="mat_up")
    if syl or mats:
        st.write("Selected:", ", ".join(f.name for f in [*syl, *mats]))
    if st.button("Extract, chunk, embed and index", type="primary", disabled=not (syl or mats)):
        _process(syl, "syllabus")
        _process(mats, "material")
    st.divider()
    st.subheader("Document processing status")
    docs = db.list_documents()
    if not docs:
        st.info("Nothing uploaded yet. Upload PDFs above, or use **Load sample documents** on the Home page.")
        return
    st.dataframe(pd.DataFrame(docs)[["name", "doc_type", "pages", "chunks", "status", "message", "indexed_at"]],
                 hide_index=True)
    victim = st.selectbox("Remove a document from the index", [""] + [d["name"] for d in docs])
    if victim and st.button(f"Delete {victim}"):
        ingest.remove_document(victim)
        st.rerun()

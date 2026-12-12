"""Personalized Study and Quiz Assistant - Streamlit entry point.  Run:  streamlit run app.py"""
import streamlit as st

from config import ensure_dirs
from ui import components as c
from ui import dashboard, final_package, notes, quiz, review, study_plan, upload

ensure_dirs()
st.set_page_config(page_title="Personalized Study & Quiz Assistant", page_icon="🎓", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1150px;}
.badge {display:inline-block; padding:2px 10px; margin:0 4px 6px 0; border-radius:12px; color:#fff; font-size:0.78rem; font-weight:600;}
div[data-testid="stMetric"] {background: rgba(128,128,128,0.08); padding: 10px 14px; border-radius: 10px;}
h1, h2, h3 {letter-spacing: -0.01em;}
</style>
""", unsafe_allow_html=True)

PAGES = {c.PAGE_HOME: dashboard.render, c.PAGE_UPLOAD: upload.render, c.PAGE_PLAN: study_plan.render,
         c.PAGE_NOTES: notes.render, c.PAGE_QUIZ: quiz.render, c.PAGE_REVIEW: review.render,
         c.PAGE_FINAL: final_package.render}

st.session_state.setdefault("page", c.PAGE_HOME)
st.sidebar.title("🎓 Study Assistant")
st.sidebar.radio("Navigate", list(PAGES), key="page")
st.sidebar.caption("Agents: Planning → Tutor → Assessment\nOrchestration: LangGraph · RAG: ChromaDB")
PAGES[st.session_state["page"]]()

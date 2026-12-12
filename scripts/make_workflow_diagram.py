"""Draws images/workflow.png (run: python scripts/make_workflow_diagram.py)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent.parent / "images" / "workflow.png"
fig, ax = plt.subplots(figsize=(15, 9.4))
ax.set_xlim(0, 15); ax.set_ylim(0, 9.4); ax.axis("off")

C = {"rag": "#dbeafe", "agent": "#dcfce7", "check": "#fef3c7", "human": "#fce7f3", "out": "#ede9fe", "db": "#e5e7eb"}


def box(x, y, w, h, text, kind, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc=C[kind], ec="#374151", lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10.5,
            fontweight="bold" if bold else "normal", linespacing=1.3)


def arrow(p, q, label=None, style="-|>", color="#374151", rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=16, lw=1.6, color=color,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls))
    if label:
        ax.text((p[0] + q[0]) / 2 + 0.08, (p[1] + q[1]) / 2 + 0.08, label, fontsize=8.5, color=color, style="italic")


ax.text(7.5, 9.1, "Personalized Study and Quiz Assistant - Architecture and Agent Workflow", ha="center",
        fontsize=15, fontweight="bold")

# ---- left lane: indexing pipeline
ax.text(2.1, 8.5, "A. RAG INDEXING (once per upload)", ha="center", fontsize=11, fontweight="bold", color="#1e40af")
left = [("Student uploads\nPDF study material + syllabus", "rag"), ("PDF text extraction\n(PyMuPDF, page numbers kept)", "rag"),
        ("Text chunking\n(section + page per chunk)", "rag"), ("Embedding generation\n(Ollama embedding model)", "rag"),
        ("ChromaDB vector storage", "db")]
ys = [7.4, 6.2, 5.0, 3.8, 2.6]
for (t, k), y in zip(left, ys):
    box(0.4, y, 3.4, 0.85, t, k)
for a, b in zip(ys, ys[1:]):
    arrow((2.1, a), (2.1, b + 0.85))

# ---- right lane: agent workflow
ax.text(9.6, 8.5, "B. LANGGRAPH AGENT WORKFLOW (per student request)", ha="center", fontsize=11, fontweight="bold", color="#166534")
box(6.2, 7.5, 3.0, 0.75, "Student request\n(plan / notes / quiz)", "out")
box(5.4, 6.0, 4.6, 1.0, "AGENT 1 - PLANNING AGENT\nunits - topics - study plan", "agent", True)
box(5.4, 4.4, 4.6, 1.0, "AGENT 2 - TUTOR AGENT\nRAG retrieval - cited notes - summaries", "agent", True)
box(5.4, 2.8, 4.6, 1.0, "AGENT 3 - ASSESSMENT AGENT\nMCQs - answers - explanations", "agent", True)
box(5.4, 1.4, 4.6, 0.9, "Evidence and citation verification\nunsupported / missing / conflicting -> FLAG", "check")
box(10.9, 1.4, 3.7, 0.9, "HUMAN REVIEW (teacher)\nApprove / Edit / Reject + comments", "human", True)
box(10.9, 3.1, 3.7, 0.9, "Review status saved (SQLite)\nPending - Approved - Revised - Rejected", "db")
box(10.9, 4.8, 3.7, 0.9, "FINAL LEARNING PACKAGE\nplan - notes - quiz - citations - status", "out", True)

arrow((7.7, 7.5), (7.7, 7.0))
arrow((7.7, 6.0), (7.7, 5.4), "topics + plan")
arrow((7.7, 4.4), (7.7, 3.8), "notes + evidence")
arrow((7.7, 2.8), (7.7, 2.3), "MCQs")
arrow((10.0, 1.85), (10.9, 1.85))
arrow((12.75, 2.3), (12.75, 3.1))
arrow((12.75, 4.0), (12.75, 4.8), "approved / revised")

# ChromaDB feeds retrieval
arrow((3.8, 3.0), (5.4, 4.7), "retrieve top-k chunks", color="#1e40af", rad=-0.15)
arrow((3.8, 3.0), (5.4, 6.4), "syllabus text", color="#1e40af", rad=-0.25)
arrow((3.8, 2.9), (5.4, 1.85), "evidence check", color="#1e40af", rad=0.2)
# rejection loop
ax.text(12.75, 0.9, "Flagged items go to the teacher. Rejected -> excluded from the final package; teacher edits replace agent output",
        ha="center", fontsize=8.8, color="#9d174d")
ax.text(7.5, 0.35, "Agents communicate only through the shared LangGraph state (plan, topics, notes, evidence, quiz, flags, messages).",
        ha="center", fontsize=9.5, color="#374151")
fig.savefig(OUT, dpi=140, bbox_inches="tight", facecolor="white")
print("saved", OUT)

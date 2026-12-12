"""Small reusable Streamlit pieces."""
import streamlit as st

PAGE_HOME = "🏠 Home Dashboard"
PAGE_UPLOAD = "📤 Upload Study Materials"
PAGE_PLAN = "🗺️ Generate Study Plan"
PAGE_NOTES = "📝 Generate Study Notes"
PAGE_QUIZ = "❓ Generate Quiz"
PAGE_REVIEW = "👩‍🏫 Teacher Review"
PAGE_FINAL = "📦 Final Learning Package"

COLORS = {"green": "#1b7f3b", "red": "#b3261e", "amber": "#9a6700", "blue": "#1f5fbf", "grey": "#5f6368"}


def go(page: str) -> None:
    st.session_state["page"] = page


def badge(text: str, color: str = "grey") -> str:
    return f"<span class='badge' style='background:{COLORS.get(color, color)}'>{text}</span>"


def show_badges(*items: tuple[str, str]) -> None:
    st.markdown(" ".join(badge(t, c) for t, c in items), unsafe_allow_html=True)


NOTE_BADGE = {"ok": ("Grounded in sources", "green"), "conflict": ("Conflicting sources", "red"),
              "insufficient_evidence": ("Insufficient evidence", "amber")}
REVIEW_BADGE = {"pending": ("Review: pending", "grey"), "approved": ("Teacher approved", "green"),
                "edited": ("Teacher edited", "blue"), "rejected": ("Teacher rejected", "red")}


def cite_text(evidence: list[dict], ids: list[str]) -> str:
    by_id = {e["eid"]: e["citation"] for e in evidence}
    return " · ".join(f"📄 {by_id[i]}" for i in ids if i in by_id)


def render_note(note: dict, show_evidence: bool = True) -> None:
    label, color = NOTE_BADGE.get(note["status"], ("?", "grey"))
    show_badges((label, color), (f"generated: {note.get('mode', '-')}", "grey"))
    if note["status"] == "insufficient_evidence":
        st.warning(note["message"])
        return
    for c in note.get("conflicts", []):
        st.error(f"**Conflict - teacher review requested.**\n\n• {c['source_a']}: “{c['claim_a']}”\n\n"
                 f"• {c['source_b']}: “{c['claim_b']}”")
    ev = note["evidence"]
    if note["summary"]:
        st.markdown(f"**Summary.** {note['summary']}")
        st.caption(cite_text(ev, note["summary_cites"]))
    if note["study_notes"]:
        st.markdown("**Study notes**")
        for p in note["study_notes"]:
            st.markdown(f"- {p['text']}")
            if p.get("cites"):
                st.caption("   " + cite_text(ev, p["cites"]))
    if note["concepts"]:
        st.markdown("**Key concepts explained**")
        for c in note["concepts"]:
            st.markdown(f"- **{c['term']}** - {c['explanation']}")
            if c.get("cites"):
                st.caption("   " + cite_text(ev, c["cites"]))
    if show_evidence:
        with st.expander("Retrieved evidence (what the Tutor Agent was allowed to use)"):
            for e in ev:
                st.markdown(f"**{e['eid']} - {e['citation']}**  _(similarity {e['similarity']}, term coverage {e['coverage']})_")
                st.write(e["text"])


def render_question(q: dict, number: int | None = None, reveal: bool = True) -> None:
    v = q.get("verification", {})
    title = f"**{number}. {q['question']}**" if number else f"**{q['question']}**"
    st.markdown(title)
    for k, val in q["options"].items():
        st.markdown(f"&nbsp;&nbsp;&nbsp;**{k})** {val}")
    if reveal:
        with st.expander("Show answer, explanation and sources"):
            st.success(f"Correct answer: **{q['correct']}) {q['options'].get(q['correct'], '')}**")
            st.write(q["explanation"])
            st.caption(" · ".join(f"📄 {c}" for c in q.get("citations", [])) or "No citation")
    if v:
        color = "green" if v.get("status") == "verified" else "red"
        label = "Verified against evidence" if v.get("status") == "verified" else "REJECTED - unsupported, flagged for human review"
        show_badges((label, color), (f"support {v.get('support', 0):.0%}", "grey"), (f"origin: {q.get('origin', '-')}", "grey"))
        for r in v.get("reasons", []):
            st.error(r)


def agent_log(messages: list[dict]) -> None:
    for m in messages:
        st.markdown(f"**{m['from']} → {m['to']}**  \n{m['content']}")

from agents.assessment_agent import _simulated_unsupported, assessment_agent, verification_node, verify_question
from agents.planning_agent import parse_syllabus, planning_agent
from agents.tutor_agent import answer_question, build_note, tutor_agent
from rag.text_utils import coverage


def test_parse_syllabus_rules():
    text = "Course: Demo\nUnit 1: Basics\nTopics: A; B\nUnit 2: More\n- C\n- D"
    parsed = parse_syllabus(text)
    assert parsed["subject"] == "Demo"
    assert [(u["unit"], u["topics"]) for u in parsed["units"]] == [("Unit 1", ["A", "B"]), ("Unit 2", ["C", "D"])]


def test_planning_agent_builds_a_plan_from_the_syllabus(indexed):
    out = planning_agent({})
    plan = out["plan"]
    assert plan["subject"] == "Introduction to Machine Learning"
    assert [len(u["topics"]) for u in plan["units"]] == [3, 3, 4]
    assert all(t["covered"] for u in plan["units"] for t in u["topics"])
    assert out["topics"][0] == "What is Machine Learning" and len(out["topics"]) == 10
    assert out["messages"][0]["to"] == "Tutor Agent"


def test_planning_agent_marks_uncovered_topics(indexed):
    # a syllabus topic that is not in the study material must be shown as not covered
    from agents import planning_agent as pa
    original = pa.parse_syllabus
    pa.parse_syllabus = lambda text: {"subject": "X", "units": [{"unit": "Unit 1", "title": "T", "topics": ["Quantum Computing", "Cross-Validation"]}]}
    try:
        topics = {t["topic"]: t["covered"] for u in planning_agent({})["plan"]["units"] for t in u["topics"]}
    finally:
        pa.parse_syllabus = original
    assert topics == {"Quantum Computing": False, "Cross-Validation": True}


def test_tutor_agent_notes_are_grounded_and_cited(indexed):
    note = build_note("Overfitting and Underfitting")
    assert note["status"] == "ok" and note["study_notes"] and note["summary"]
    by_id = {e["eid"]: e for e in note["evidence"]}
    for item in note["study_notes"] + note["concepts"]:
        text = item.get("text") or item["explanation"]
        assert item["cites"] and all(c in by_id for c in item["cites"])
        assert coverage(text, " ".join(by_id[c]["text"] for c in item["cites"])) >= 0.9
    assert all(c.startswith("sample.pdf, p.") for c in note["citations"])


def test_tutor_agent_refuses_to_invent_notes(indexed):
    note = build_note("Quantum Computing")
    assert note["status"] == "insufficient_evidence"
    assert note["study_notes"] == [] and note["summary"] == ""
    assert "do not contain sufficient information" in note["message"]


def test_question_answering_scenarios(indexed):
    ok = answer_question("What is overfitting?")
    assert ok["status"] == "ok" and ok["citations"] and "Overfitting is a problem" in ok["answer"]
    missing = answer_question("How does a transformer use self-attention?")
    assert missing["status"] == "insufficient_evidence" and missing["citations"] == []


def test_assessment_agent_generates_four_option_questions(indexed):
    notes = tutor_agent({"selected_topics": ["Decision Trees", "Cross-Validation"]})["notes"]
    quiz = assessment_agent({"notes": notes, "num_questions": 4})["quiz"]
    assert len(quiz) == 4
    for q in quiz:
        assert len(q["options"]) == 4 and q["correct"] in q["options"] and q["explanation"]
    ids = [q["id"] for q in quiz]
    assert ids == sorted(set(ids), key=ids.index)


def test_verification_accepts_supported_and_rejects_unsupported(indexed):
    notes = tutor_agent({"selected_topics": ["Decision Trees"]})["notes"]
    good = assessment_agent({"notes": notes, "num_questions": 2})["quiz"]
    bad = _simulated_unsupported(notes[0], 90)
    ev = notes[0]["evidence"]
    assert all(verify_question(q, ev)["status"] == "verified" for q in good)
    for q in bad:
        v = verify_question(q, ev)
        assert v["status"] == "flagged" and v["reasons"]


def test_verification_catches_an_invented_citation(indexed):
    notes = tutor_agent({"selected_topics": ["Decision Trees"]})["notes"]
    q = assessment_agent({"notes": notes, "num_questions": 1})["quiz"][0]
    q["evidence_ids"] = ["E42"]
    v = verify_question(q, notes[0]["evidence"])
    assert v["status"] == "flagged" and any("invented citation" in r for r in v["reasons"])


def test_verification_catches_a_wrong_answer_that_is_not_in_the_source(indexed):
    notes = tutor_agent({"selected_topics": ["Cross-Validation"]})["notes"]
    q = next(q for q in assessment_agent({"notes": notes, "num_questions": 6})["quiz"] if q["question"].startswith("Complete"))
    wrong = next(k for k in q["options"] if k != q["correct"])
    q["correct"] = wrong
    assert verify_question(q, notes[0]["evidence"])["status"] == "flagged"


def test_verification_node_flags_unsupported_and_missing_evidence(indexed):
    notes = tutor_agent({"selected_topics": ["Decision Trees", "Quantum Computing"]})["notes"]
    out = assessment_agent({"notes": notes, "num_questions": 2, "inject_unsupported_demo": True})
    res = verification_node({"notes": notes, "quiz": out["quiz"]})
    types = sorted(f["type"] for f in res["flags"])
    assert types == ["missing_evidence", "unsupported_question", "unsupported_question"]


# ---------------------------------------------------------------- LLM code path (Ollama mocked)
import re  # noqa: E402

from agents import llm  # noqa: E402


def _first_sentence(prompt: str, eid: str = "E1") -> str:
    body = re.search(rf"\[{eid}\] \([^)]*\) (.+)", prompt).group(1)
    return body.split(". ")[0].rstrip(".") + "."


def test_llm_notes_keep_grounded_points_and_drop_hallucinations(indexed, monkeypatch):
    def fake(system, prompt, temperature=0.2):
        s = _first_sentence(prompt)
        return {"summary": s, "summary_cites": ["E1"],
                "study_notes": [{"text": s, "cites": ["E1"]},
                                {"text": "Quantum computers use qubits to break encryption.", "cites": ["E1"]},
                                {"text": s, "cites": ["E77"]}],
                "concepts": []}
    monkeypatch.setattr(llm, "complete_json", fake)
    note = build_note("Overfitting and Underfitting")
    assert note["mode"] == "llm" and len(note["study_notes"]) == 1
    assert all("Quantum" not in p["text"] for p in note["study_notes"])


def test_llm_notes_fall_back_to_extractive_when_summary_is_ungrounded(indexed, monkeypatch):
    monkeypatch.setattr(llm, "complete_json", lambda *a, **k: {
        "summary": "Neural networks were invented on Mars.", "summary_cites": ["E1"],
        "study_notes": [{"text": "Neural networks were invented on Mars.", "cites": ["E1"]}], "concepts": []})
    note = build_note("Overfitting and Underfitting")
    assert note["mode"] == "extractive" and "Mars" not in note["summary"]


def test_llm_generated_unsupported_question_is_flagged(indexed, monkeypatch):
    notes = tutor_agent({"selected_topics": ["Decision Trees"]})["notes"]
    monkeypatch.setattr(llm, "complete_json", lambda *a, **k: {"questions": [{
        "question": "What colour is the sky on a clear day?", "options": ["Blue", "Green", "Red", "Black"],
        "correct_index": 0, "explanation": "Rayleigh scattering.", "evidence_id": "E1"}]})
    quiz = assessment_agent({"notes": notes, "num_questions": 1})["quiz"]
    assert quiz[0]["origin"] == "llm"
    assert verify_question(quiz[0], notes[0]["evidence"])["status"] == "flagged"

import copy

import pytest

from database import db
from database.models import APPROVED, PENDING, REJECTED, REVISED
from workflow import human_review as hr
from workflow.langgraph_workflow import build_graph, run_full, run_notes, run_planning, run_quiz


def _pending(state):
    pkg = db.get_package(state["package_id"])
    assert pkg["status"] == PENDING and pkg["final"] is None
    return pkg


def test_langgraph_graph_contains_the_three_agents_and_review_gate():
    nodes = set(build_graph().get_graph().nodes)
    assert {"planning", "tutor", "assessment", "verification", "human_review"} <= nodes


def test_agents_pass_outputs_to_each_other(indexed):
    s = run_full(num_questions=4)
    hops = [(m["from"], m["to"]) for m in s["messages"]]
    assert hops == [("Planning Agent", "Tutor Agent"), ("Tutor Agent", "Assessment Agent"),
                    ("Assessment Agent", "Verification"), ("Verification", "Human Review"),
                    ("Human Review", "Teacher")]
    # Tutor consumed the Planning Agent's topics; Assessment consumed the Tutor Agent's notes/evidence.
    assert [n["topic"] for n in s["notes"]] == s["topics"]
    assert {q["topic"] for q in s["quiz"]} <= set(s["topics"])
    assert s["status"] == PENDING and s["package_id"]


def test_partial_runs_stop_where_requested(indexed):
    plan_only = run_planning()
    assert "plan" in plan_only and "notes" not in plan_only
    notes_only = run_notes(["Decision Trees"])
    assert notes_only["notes"] and "quiz" not in notes_only
    assert run_notes([])["error"]


def test_workflow_reports_error_when_no_topics():
    assert "error" in run_quiz([], 3)


def test_scenario1_unsupported_question_is_flagged_and_teacher_rejects_it(indexed):
    s = run_quiz(["Decision Trees", "Cross-Validation"], 4, inject_unsupported_demo=True)
    flagged = [q for q in s["quiz"] if q["verification"]["status"] == "flagged"]
    assert {q["question"] for q in flagged} >= {"What is the capital city of France?"}
    assert any(f["type"] == "unsupported_question" for f in s["flags"])

    pkg = _pending(s)
    data = copy.deepcopy(pkg["data"])
    for q in data["quiz"]:                                    # teacher rejects flagged questions explicitly
        if q["verification"]["status"] == "flagged":
            q["review"] = {"decision": "rejected", "comment": "Not in the syllabus PDF"}
    res = hr.apply_review(pkg["id"], "approve", "Looks good now", data)
    assert res["status"] == APPROVED                          # rejecting flagged items is not a revision
    final_questions = {q["question"] for q in res["final"]["quiz"]}
    assert "What is the capital city of France?" not in final_questions
    assert {e["reason"] for e in res["final"]["excluded_items"]} == {"rejected by teacher"}
    assert db.list_reviews(pkg["id"])[0]["comment"] == "Looks good now"


def test_flagged_items_are_excluded_unless_teacher_approves_them(indexed):
    s = run_quiz(["Decision Trees"], 2, inject_unsupported_demo=True)
    pkg = _pending(s)
    res = hr.apply_review(pkg["id"], "approve", "", copy.deepcopy(pkg["data"]))   # teacher touched nothing
    assert all(q["verification"]["status"] == "verified" for q in db.get_package(pkg["id"])["data"]["quiz"]
               if q["question"] in {x["question"] for x in res["final"]["quiz"]})
    assert len(res["final"]["excluded_items"]) == 2


def test_teacher_can_correct_a_flagged_question_and_it_becomes_part_of_the_package(indexed):
    s = run_quiz(["Decision Trees"], 2, inject_unsupported_demo=True)
    pkg = _pending(s)
    data = copy.deepcopy(pkg["data"])
    fixed = next(q for q in data["quiz"] if q["verification"]["status"] == "flagged")
    fixed["question"] = "Which measure is the reduction in entropy obtained by splitting on a feature?"
    fixed["options"] = {"A": "Information gain", "B": "Gini impurity", "C": "Root node", "D": "Leaf node"}
    fixed["correct"], fixed["explanation"] = "A", "Information gain is the reduction in entropy."
    fixed["review"] = {"decision": "edited", "comment": "Rewritten from p.1"}
    res = hr.apply_review(pkg["id"], "approve", "", data)
    assert res["status"] == REVISED                           # edits turn an approval into 'Revised'
    edited = next(q for q in res["final"]["quiz"] if q["review_status"] == "edited")
    assert edited["question"].startswith("Which measure") and edited["teacher_comment"] == "Rewritten from p.1"


def test_rejected_package_has_no_final_package(indexed):
    pkg = _pending(run_quiz(["Decision Trees"], 2))
    res = hr.apply_review(pkg["id"], "reject", "Please regenerate", copy.deepcopy(pkg["data"]))
    assert res["status"] == REJECTED and res["final"] is None and res["teacher_comment"] == "Please regenerate"
    with pytest.raises(ValueError):                           # a reviewed package cannot be reviewed twice
        hr.apply_review(pkg["id"], "approve", "", pkg["data"])


def test_final_package_contains_plan_notes_quiz_citations_and_status(indexed):
    s = run_full(num_questions=5)
    pkg = _pending(s)
    res = hr.apply_review(pkg["id"], "approve", "Great", copy.deepcopy(pkg["data"]))
    final = res["final"]
    assert final["status"] == APPROVED and final["study_plan"]["units"]
    assert final["notes"] and final["quiz"]
    for q in final["quiz"]:
        assert q["citations"] and all(c.startswith("sample.pdf, p.") for c in q["citations"])
    md = hr.package_to_markdown(final)
    assert "Review status:** Approved" in md and "## Quiz" in md


def test_scenario3_contradictory_documents_trigger_review_not_a_guess(with_conflict):
    s = run_notes(["Cross-Validation"])
    note = s["notes"][0]
    assert note["status"] == "conflict" and note["conflicts"]
    sources = {note["conflicts"][0]["source_a"].split(",")[0], note["conflicts"][0]["source_b"].split(",")[0]}
    assert sources == {"sample.pdf", "conflicting_notes.pdf"}
    quiz = run_quiz(["Cross-Validation"], 6)
    assert any(f["type"] == "conflict" for f in quiz["flags"])
    # no generated question may ask for the contested value
    assert not any("k = ____" in q["question"] for q in quiz["quiz"])
    pkg = _pending(quiz)
    res = hr.apply_review(pkg["id"], "approve", "", copy.deepcopy(pkg["data"]))
    assert any(e["type"] == "notes" and e["id"] == "Cross-Validation" for e in res["final"]["excluded_items"])

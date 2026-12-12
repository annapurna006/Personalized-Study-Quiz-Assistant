"""LangGraph orchestration of the three agents.

   START -> planning -> tutor -> assessment -> verification -> human_review -> END
            (Agent 1)   (Agent 2)  (Agent 3)    (evidence check)   (teacher gate)

`mode` decides where the run starts and stops, so every Streamlit page reuses the same graph:
   plan  : planning only          notes : tutor only (topics supplied by the user)
   quiz  : tutor -> assessment -> verification -> review gate
   full  : the complete pipeline
"""
from langgraph.graph import END, START, StateGraph

from agents.agent_state import AgentState
from agents.assessment_agent import assessment_agent, verification_node
from agents.planning_agent import planning_agent
from agents.tutor_agent import tutor_agent
from workflow.human_review import human_review_gate


def _entry(state: AgentState) -> str:
    return "planning" if state.get("mode") in ("plan", "full") else "tutor"


def _after_planning(state: AgentState) -> str:
    return END if state.get("error") or state.get("mode") == "plan" else "tutor"


def _after_tutor(state: AgentState) -> str:
    return END if state.get("error") or state.get("mode") == "notes" else "assessment"


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("planning", planning_agent)
    g.add_node("tutor", tutor_agent)
    g.add_node("assessment", assessment_agent)
    g.add_node("verification", verification_node)
    g.add_node("human_review", human_review_gate)
    g.add_conditional_edges(START, _entry, {"planning": "planning", "tutor": "tutor"})
    g.add_conditional_edges("planning", _after_planning, {"tutor": "tutor", END: END})
    g.add_conditional_edges("tutor", _after_tutor, {"assessment": "assessment", END: END})
    g.add_edge("assessment", "verification")
    g.add_edge("verification", "human_review")
    g.add_edge("human_review", END)
    return g.compile()


_graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


def run_workflow(mode: str, **inputs) -> dict:
    return get_graph().invoke({"mode": mode, "messages": [], **inputs})


def run_planning(syllabus_doc: str | None = None) -> dict:
    return run_workflow("plan", syllabus_doc=syllabus_doc)


def run_notes(topics: list[str]) -> dict:
    return run_workflow("notes", selected_topics=topics)


def run_quiz(topics: list[str], num_questions: int = 5, plan: dict | None = None,
             inject_unsupported_demo: bool = False) -> dict:
    return run_workflow("quiz", selected_topics=topics, num_questions=num_questions, plan=plan or {},
                        inject_unsupported_demo=inject_unsupported_demo)


def run_full(num_questions: int = 8, inject_unsupported_demo: bool = False, syllabus_doc: str | None = None) -> dict:
    return run_workflow("full", num_questions=num_questions, syllabus_doc=syllabus_doc,
                        inject_unsupported_demo=inject_unsupported_demo)

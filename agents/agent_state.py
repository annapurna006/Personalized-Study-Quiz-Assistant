"""The shared state object that LangGraph passes from agent to agent."""
import operator
from typing import Annotated, TypedDict


class AgentState(TypedDict, total=False):
    # ---- inputs ----
    mode: str                      # plan | notes | quiz | full
    subject: str
    syllabus_doc: str | None
    selected_topics: list[str]
    num_questions: int
    inject_unsupported_demo: bool  # failure-handling demo: add fake questions

    # ---- hand-offs between agents ----
    plan: dict                     # Planning Agent  -> Tutor Agent
    topics: list[str]              # Planning Agent  -> Tutor Agent
    notes: list[dict]              # Tutor Agent     -> Assessment Agent (notes + retrieved evidence)
    quiz: list[dict]               # Assessment Agent-> Verification -> Human review
    flags: list[dict]              # items that need a human decision

    # ---- bookkeeping ----
    messages: Annotated[list, operator.add]   # agent-to-agent communication log (append-only)
    error: str
    package_id: int
    status: str

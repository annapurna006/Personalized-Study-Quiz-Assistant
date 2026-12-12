
import streamlit as st

from ui import components as c
from ui.notes import topic_options
from workflow.langgraph_workflow import run_quiz


def render():
    st.header("Generate Quiz")

    st.caption(
        "The Assessment Agent generates questions using the Tutor "
        "Agent's evidence and verifies them before teacher review."
    )

    options = topic_options()

    topics = st.multiselect(
        "Select topics / units",
        options,
        default=options[:3] if options else []
    )

    custom = st.text_input("Or type your own topic")

    topics += [
        topic.strip()
        for topic in custom.split(",")
        if topic.strip()
    ]

    topics = list(dict.fromkeys(topics))

    n = st.slider(
        "Number of questions",
        min_value=3,
        max_value=20,
        value=6
    )

    demo = st.checkbox(
        "Failure-handling demo: inject unsupported questions",
        value=True
    )

    if st.button(
        "Run Assessment Agent",
        type="primary",
        disabled=not topics
    ):
        try:
            with st.spinner("Generating quiz..."):
                result = run_quiz(
                    topics,
                    n,
                    st.session_state.get("plan"),
                    demo
                )

            if not isinstance(result, dict):
                st.error("Invalid result returned by quiz workflow.")
                return

            if result.get("error"):
                st.error(result["error"])
                return

            st.session_state["quiz_result"] = result

        except Exception as error:
            st.error(f"Quiz generation failed: {error}")
            st.exception(error)
            return

    result = st.session_state.get("quiz_result")

    if not result:
        st.info("Select topics and click Run Assessment Agent.")
        return

    quiz = result.get("quiz", [])

    if not quiz:
        st.warning("No questions were generated.")
        with st.expander("Debug workflow result"):
            st.json(result)
        return

    verified = [
        q for q in quiz
        if q.get("verification", {}).get("status") == "verified"
    ]

    flagged = [
        q for q in quiz
        if q.get("verification", {}).get("status") != "verified"
    ]

    st.success(
        f"Quiz package #{result.get('package_id', 'N/A')} generated."
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Generated", len(quiz))
    col2.metric("Verified", len(verified))
    col3.metric("Flagged", len(flagged))

    st.subheader("Verified Questions")

    for i, question in enumerate(verified, start=1):
        with st.container(border=True):
            c.render_question(question, i)

    if flagged:
        st.subheader("Questions flagged for teacher review")

        for question in flagged:
            with st.container(border=True):
                c.render_question(question)

    with st.expander("Agent communication"):
        c.agent_log(result.get("messages", []))

    st.button(
        "Go to Teacher Review →",
        on_click=c.go,
        args=(c.PAGE_REVIEW,)
    )

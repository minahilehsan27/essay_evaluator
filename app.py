"""Streamlit UI for the essay evaluator.

Run with:  streamlit run app.py
"""

import io
import os
from pathlib import Path

import streamlit as st

from workflow import ANALYSIS, CLARITY, FINAL, LANGUAGE, MODEL_NAME, workflow

GRAPH_IMAGE = Path(__file__).parent / "assets" / "workflow_graph.png"
MIN_WORDS = 80

# criterion key -> (title, node name, feedback key in the state)
CRITERIA = {
    "language": ("Language quality", LANGUAGE, "language_feedback"),
    "analysis": ("Depth of analysis", ANALYSIS, "analysis_feedback"),
    "clarity": ("Clarity of thought", CLARITY, "clarity_feedback"),
}

st.set_page_config(page_title="Essay Evaluator · LangGraph", page_icon="📝", layout="wide")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def read_uploaded_file(uploaded) -> str:
    """Return the text of an uploaded .txt, .pdf or .docx file."""
    name = uploaded.name.lower()
    data = uploaded.getvalue()
    if name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    if name.endswith(".docx"):
        from docx import Document

        doc = Document(io.BytesIO(data))
        return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())
    return data.decode("utf-8", errors="replace")


def score_color(score: float) -> str:
    if score >= 8:
        return "green"
    if score >= 5:
        return "orange"
    return "red"


@st.cache_data
def graph_png() -> bytes:
    """Use the saved graph image; draw it from the compiled graph if it is missing."""
    if GRAPH_IMAGE.exists():
        return GRAPH_IMAGE.read_bytes()
    return workflow.get_graph().draw_mermaid_png()


def run_workflow(essay: str) -> dict:
    """Run the graph and show each node as it finishes."""
    final_state = {}
    finished = 0
    with st.status("Running the workflow…", expanded=True) as status:
        st.write("⚡ Sending the essay to the three evaluators **in parallel**…")
        # "updates" tells us which node just finished; "values" gives the full state.
        for mode, chunk in workflow.stream({"essay": essay}, stream_mode=["updates", "values"]):
            if mode == "values":
                final_state = chunk
                continue
            for node, update in chunk.items():
                if node == FINAL:
                    st.write(f"✅ **{node}**: combined feedback and average score ready")
                else:
                    (score,) = update["individual_scores"].values()
                    st.write(f"✅ **{node}** finished: {score:g}/10")
                    finished += 1
                    if finished == 3:
                        st.write("🧩 All three done: running the **Final Evaluation** node…")
        status.update(label="Evaluation complete", state="complete", expanded=False)
    return final_state


def build_report(state: dict) -> str:
    lines = ["# Essay evaluation\n", f"**Overall score: {state['avg_score']:g}/10**\n"]
    for key, (title, _, fb_key) in CRITERIA.items():
        lines.append(f"## {title}: {state['individual_scores'][key]:g}/10\n\n{state[fb_key]}\n")
    lines.append(f"## Overall feedback\n\n{state['overall_feedback']}\n")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
st.title("📝 Essay Evaluator")
st.caption(
    "A LangGraph **parallel workflow**: three LLM evaluators score your essay at the same "
    "time, then a final node combines their feedback."
)

with st.sidebar:
    st.header("About")
    st.markdown(
        f"""
- **Framework:** LangGraph + LangChain
- **Model:** `{MODEL_NAME}` on Groq
- **Criteria:** language, depth of analysis, clarity of thought
- **Overall score:** average of the three scores
"""
    )
    if not os.getenv("GROQ_API_KEY"):
        st.error("`GROQ_API_KEY` is not set. Add it to a `.env` file and restart the app.")

input_col, graph_col = st.columns([3, 2], gap="large")

with graph_col:
    st.subheader("Workflow graph")
    st.image(graph_png(), width="stretch")
    st.caption(
        "START fans out to three evaluator nodes that run in parallel. Each writes its "
        "feedback and adds its score to `individual_scores` through a reducer. "
        "**Final Evaluation** waits for all three, then writes the overall feedback and average."
    )

with input_col:
    st.subheader("Your essay")
    paste_tab, upload_tab = st.tabs(["✍️ Paste text", "📄 Upload file"])
    with paste_tab:
        pasted = st.text_area("Paste your essay", height=320, label_visibility="collapsed",
                              placeholder="Paste your essay here…")
    with upload_tab:
        uploaded = st.file_uploader("Upload a .txt, .pdf or .docx file", type=["txt", "pdf", "docx"])
        uploaded_text = ""
        if uploaded:
            try:
                uploaded_text = read_uploaded_file(uploaded).strip()
            except Exception as exc:  # unreadable or corrupt file
                st.error(f"Could not read this file: {exc}")
            if uploaded_text:
                with st.expander(f"Preview: {uploaded.name}"):
                    st.write(uploaded_text)

    # An uploaded file wins over pasted text.
    essay = uploaded_text or pasted.strip()
    word_count = len(essay.split())
    st.caption(f"{word_count} words" + (" · using the uploaded file" if uploaded_text else ""))

    evaluate = st.button("Evaluate essay", type="primary", width="stretch",
                         disabled=not os.getenv("GROQ_API_KEY"))

if evaluate:
    if word_count < MIN_WORDS:
        st.warning(f"Please provide at least {MIN_WORDS} words so the evaluation is meaningful.")
    else:
        try:
            st.session_state["result"] = run_workflow(essay)
        except Exception as exc:  # API errors, rate limits, network problems
            st.session_state.pop("result", None)
            st.error(f"The evaluation failed: {exc}")

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
result = st.session_state.get("result")
if result:
    st.divider()
    st.header("Results")

    avg = result["avg_score"]
    st.markdown(f"### Overall score: :{score_color(avg)}[**{avg:g} / 10**]")
    st.progress(avg / 10)

    cols = st.columns(3, gap="medium")
    for col, (key, (title, _, fb_key)) in zip(cols, CRITERIA.items()):
        score = result["individual_scores"][key]
        with col, st.container(border=True):
            st.markdown(f"#### {title}")
            st.markdown(f"## :{score_color(score)}[{score:g}/10]")
            st.progress(score / 10)
            st.write(result[fb_key])

    with st.container(border=True):
        st.subheader("Overall feedback")
        st.markdown(result["overall_feedback"])

    st.download_button("⬇️ Download report (.md)", build_report(result),
                       file_name="essay_evaluation.md", mime="text/markdown")

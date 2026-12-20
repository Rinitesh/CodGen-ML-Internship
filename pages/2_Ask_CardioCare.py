"""Streamlit page: chat with the CardioCare agent (RAG + model + data tools).
Streamlit shows this automatically as a second page next to app.py.
"""
import sys
import uuid
from pathlib import Path

import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent.parent / "genai"))
from agent import build_agent, ask  # noqa: E402

st.set_page_config(page_title="Ask CardioCare", page_icon="💬", layout="wide")
st.title("💬 Ask CardioCare")
st.caption("RAG over the project knowledge base + the trained model as a tool. "
           "Screening aid only; a doctor must make the final decision.")


@st.cache_resource
def get_agent():
    return build_agent()


if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.history = []

for role, text in st.session_state.history:
    st.chat_message(role).write(text)

if question := st.chat_input("e.g. What does oldpeak mean? / Predict risk for age 63, ..."):
    st.chat_message("user").write(question)
    with st.spinner("Thinking..."):
        try:
            answer, used = ask(get_agent(), question, st.session_state.thread_id)
        except Exception as e:  # e.g. Ollama not running
            answer, used = f"Error: {e}. Is Ollama running (`ollama serve`)?", []
    st.chat_message("assistant").write(answer)
    if used:
        st.caption(f"Tools used: {', '.join(used)}")
    st.session_state.history += [("user", question), ("assistant", answer)]

"""Streamlit chat interface. Run with: streamlit run app.py"""
import json
import os

import streamlit as st
from dotenv import load_dotenv
from groq import Groq

import rag

load_dotenv()
st.set_page_config(page_title="QA Support Chatbot", page_icon="🤖")

BADGES = {
    "answered": ("Answered from the knowledge base", "green"),
    "escalated": ("Sent to the QA team", "orange"),
    "chitchat": ("Small talk", "blue"),
    "out_of_scope": ("Out of scope", "red"),
}
EXAMPLES = [
    "I can't remember my password",
    "What does error code LH-03 mean?",
    "How do I connect the platform to Slack?",
    "Recommend a movie for tonight",
]


@st.cache_resource
def setup():
    entries = rag.load_knowledge_base()
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    return entries, rag.Retriever(entries), client, rag.pick_model(client)


def show(message):
    with st.chat_message(message["role"]):
        if "route" in message:
            text, color = BADGES[message["route"]]
            source = f" · entry {message['source']}" if message["source"] else ""
            st.badge(text + source, color=color)
        st.markdown(message["content"])


st.title("QA Support Chatbot")
st.caption("Answers from a knowledge base and passes what it cannot answer to the QA team.")

if not os.getenv("GROQ_API_KEY"):
    st.error("Set GROQ_API_KEY in a .env file (see .env.example).")
    st.stop()

entries, retriever, client, model = setup()

with st.sidebar:
    st.metric("Knowledge base entries", len(entries))
    st.caption(f"Model: {model}")
    st.subheader("Try")
    picked = next((q for q in EXAMPLES if st.button(q, width="stretch")), None)
    if rag.ESCALATION_LOG.exists():
        tickets = json.loads(rag.ESCALATION_LOG.read_text(encoding="utf-8"))
        st.subheader(f"Escalations ({len(tickets)})")
        for ticket in tickets[-5:]:
            st.caption(f"{ticket['id']}: {ticket['question']}")

history = st.session_state.setdefault("history", [])
question = st.chat_input("Type your question") or picked

for message in history:
    show(message)

if question:
    history.append({"role": "user", "content": question})
    show(history[-1])
    try:
        with st.spinner("Thinking..."):
            result = rag.route(question, retriever, client, model)
    except Exception as error:  # show API problems instead of a wrong answer
        st.error(f"The language model request failed: {error}")
        st.stop()
    history.append({"role": "assistant", "content": result["answer"],
                    "route": result["route"], "source": result["source"]})
    st.rerun()

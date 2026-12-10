"""Routing logic: answer from the knowledge base, escalate to QA, or politely decline."""
import csv
import json
import os
import re
import uuid
from datetime import datetime
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent
KB_FILE = ROOT / "knowledge_base.csv"
ESCALATION_LOG = ROOT / "escalations.json"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
TOP_K = 3
# Minimum cosine similarity for an entry to be offered to the LLM.
MIN_SIMILARITY = 0.30
# First one the account can use wins. Override with GROQ_MODEL in .env.
PREFERRED_MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]

CLASSIFY_PROMPT = """You sort messages sent to the support chatbot of an online learning platform.

Reply with exactly one label:
SUPPORT - anything about the platform, its apps, accounts, payments, courses, errors, or about software testing and QA. Use it even if you are not sure the answer is known.
CHITCHAT - greetings, thanks and small talk.
OUT_OF_SCOPE - anything unrelated to the platform or to software testing."""

ANSWER_PROMPT = """You are a support assistant. You are given numbered knowledge base entries and a user question.

If one entry answers the question, reply with "SOURCE: <entry number>" on the first line, then a short answer based only on that entry.
If none of the entries answers the question, reply with exactly: NOT_FOUND
Never add information that is not in the entries."""


def load_knowledge_base(path=KB_FILE):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Retriever:
    def __init__(self, entries):
        self.entries = entries
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        vectors = self.embed([e["question"] for e in entries])
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def embed(self, texts):
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False).astype("float32")

    def search(self, question, k=TOP_K):
        """Return up to k (cosine similarity, entry) pairs, best first."""
        scores, ids = self.index.search(self.embed([question]), k)
        return [(float(s), self.entries[i]) for s, i in zip(scores[0], ids[0])]


def pick_model(client):
    if os.getenv("GROQ_MODEL"):
        return os.environ["GROQ_MODEL"]
    available = {m.id for m in client.models.list().data}
    for name in PREFERRED_MODELS:
        if name in available:
            return name
    raise RuntimeError(f"None of {PREFERRED_MODELS} is available. Set GROQ_MODEL in .env.")


def ask_llm(client, model, system, user, max_tokens):
    # The gpt-oss models think before replying; keep that short.
    options = {"reasoning_effort": "low"} if "gpt-oss" in model else {}
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0,
        max_completion_tokens=max_tokens,
        **options,
    )
    return (response.choices[0].message.content or "").strip()


def classify(client, model, question):
    reply = ask_llm(client, model, CLASSIFY_PROMPT, question, 500).upper()
    for label in ("OUT_OF_SCOPE", "CHITCHAT", "SUPPORT"):
        if label in reply:
            return label
    return "SUPPORT"  # when unsure, a person should see it rather than refuse it


def answer_from(client, model, question, matches):
    """Return (entry id, answer text), or None if the entries do not answer the question."""
    context = "\n\n".join(f"Entry {e['id']}: {e['question']}\n{e['answer']}" for _, e in matches)
    reply = ask_llm(client, model, ANSWER_PROMPT, f"{context}\n\nUser question: {question}", 1500)
    found = re.match(r"\W*SOURCE:\s*(?:Entry\s*)?(\d+)\W*\n(.+)", reply, re.S | re.I)
    if not found or found.group(1) not in {e["id"] for _, e in matches}:
        return None
    return found.group(1), found.group(2).strip()


def escalate(question, log=ESCALATION_LOG):
    ticket = {
        "id": f"ESC-{uuid.uuid4().hex[:8].upper()}",
        "time": datetime.now().isoformat(timespec="seconds"),
        "question": question,
        "status": "pending",
    }
    log = Path(log)
    tickets = json.loads(log.read_text(encoding="utf-8")) if log.exists() else []
    log.write_text(json.dumps(tickets + [ticket], indent=2, ensure_ascii=False), encoding="utf-8")
    return ticket["id"]


def route(question, retriever, client, model, log=ESCALATION_LOG):
    """Return a dict with: route (answered | escalated | chitchat | out_of_scope), answer, source."""
    label = classify(client, model, question)
    if label == "CHITCHAT":
        return {"route": "chitchat", "source": None,
                "answer": "Hi! Ask me about your account, the apps, your courses or software testing."}
    if label == "OUT_OF_SCOPE":
        return {"route": "out_of_scope", "source": None,
                "answer": "I can only help with the platform and software testing."}

    matches = [(s, e) for s, e in retriever.search(question) if s >= MIN_SIMILARITY]
    result = answer_from(client, model, question, matches) if matches else None
    if result:
        return {"route": "answered", "source": result[0], "answer": result[1]}
    ticket = escalate(question, log)
    return {"route": "escalated", "source": None,
            "answer": f"I don't have an answer for that yet, so I sent it to the QA team (ticket {ticket})."}

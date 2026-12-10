# QA Support Chatbot (RAG with routing)

A support chatbot that answers from a knowledge base, sends what it cannot answer to the QA team, and declines off-topic questions instead of guessing.

**37 of 38 held-out test questions handled correctly (97.4%)**, up from 28 of 38 with the first version's logic ([details](VERIFICATION.md)).

![The chatbot answering one question, escalating one and declining one](docs/chat-demo.png)

## How it works

1. **Classify:** an LLM labels the message as a support question, small talk or off-topic.
2. **Search:** for support questions, MiniLM embeddings and FAISS find the 3 closest entries in the knowledge base (50 entries).
3. **Answer or escalate:** the LLM answers only if one of those entries covers the question, and names the entry it used. Otherwise a ticket is logged for the QA team.

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env        # add your free Groq key
streamlit run app.py
```

Tested with Python 3.11.

## Test it

```bash
python tests/evaluate.py               # full pipeline, needs the key
python tests/evaluate.py --retrieval   # search only, no key
```

The questions are in `tests/questions.csv`: half were used to adjust the system, half were held back for the score.

## Files

| File | What it is |
|---|---|
| `app.py` | Streamlit chat interface |
| `rag.py` | Classification, search, answering and escalation |
| `knowledge_base.csv` | 50 sample entries for a fictional learning platform |
| `tests/` | Test questions and the scoring script |

## Limits

- The test set is small (38 held-out questions), so one question changes the score by about 3 points.
- The knowledge base is sample data.
- It needs the Groq API, and the available models change over time (set `GROQ_MODEL` in `.env` if needed).
- Each message is handled on its own; it does not remember the conversation.

## Author

Odai Ayyad · [LinkedIn](https://linkedin.com/in/odai-ayyad) · [GitHub](https://github.com/OdaiAyyad)

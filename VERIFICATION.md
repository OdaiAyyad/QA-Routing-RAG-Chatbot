# Verification log

## 10 December 2026

**Setup:** Python 3.11, sentence-transformers 6.3.0 (all-MiniLM-L6-v2), faiss-cpu 1.16.1, groq 1.7.0, model `openai/gpt-oss-20b` on the Groq API. Intel Core i5-10300H.
**Command:** `python tests/evaluate.py`

### Held-out questions (38)

A question passes only if it takes the right route, and for answerable questions, uses the right knowledge base entry.

| Question type | First version, as it was | First version's logic with a working model | Now |
|---|:---:|:---:|:---:|
| Answerable, worded differently from the knowledge base | 0 / 20 | 10 / 20 | **19 / 20** |
| On topic but not in the knowledge base (should escalate) | 2 / 10 | 10 / 10 | **10 / 10** |
| Small talk | 3 / 4 | 4 / 4 | **4 / 4** |
| Off topic | 4 / 4 | 4 / 4 | **4 / 4** |
| **Total** | 9 / 38 (23.7%) | 28 / 38 (73.7%) | **37 / 38 (97.4%)** |

The fair comparison is the last two columns. The first column mostly shows that the old code no longer works with the models available today: it limits the reply to 50 tokens, too few for the model it ends up selecting.

The one remaining miss: "I was charged twice for one order" was escalated instead of answered.

Median time per question: 0.65 s, including the network calls to Groq.

### How the test was kept honest

- The questions were written before the logic was changed.
- The similarity threshold was chosen using the 38 tuning questions only (38 / 38 on those, which is optimistic and not reported as the score).
- The held-out set was run once on the final version.
- All three columns use the same knowledge base.

### Fixes

1. The similarity score was `1 - squared L2 distance`, so the "0.3" threshold really required a cosine similarity of 0.65. It now uses cosine similarity directly, with a threshold of 0.30.
2. Only the closest entry reached the LLM. It now sees the top 3 and says which one it used, or that none of them answers.
3. The preferred models had been retired. The list is updated.
4. API errors were silently treated as "out of scope". They are now shown.
5. The requirements file was outdated and missed Streamlit.
6. Duplicate scripts removed; one app and one logic module remain.
7. Internal company content in the knowledge base was replaced with sample data.

### Not covered

- A larger or independently written question set.
- Repeated runs; LLM replies can vary slightly between runs.

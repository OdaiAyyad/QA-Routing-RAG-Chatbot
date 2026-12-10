"""Score the chatbot on tests/questions.csv.

python tests/evaluate.py               full pipeline on the held-out questions (needs GROQ_API_KEY)
python tests/evaluate.py --retrieval   knowledge base search only, no API key needed
Add --split tune to see the questions used while adjusting the system.
"""
import argparse
import csv
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import rag  # noqa: E402

EXPECTED_ROUTE = {"answerable": "answered", "missing": "escalated",
                  "chitchat": "chitchat", "offtopic": "out_of_scope"}


def load(split):
    with open(ROOT / "tests" / "questions.csv", encoding="utf-8") as f:
        return [row for row in csv.DictReader(f) if row["split"] == split]


def retrieval(rows, retriever):
    """Is the right entry among those offered to the LLM?"""
    answerable = [r for r in rows if r["type"] == "answerable"]
    found = 0
    for row in answerable:
        ids = {e["id"] for s, e in retriever.search(row["question"]) if s >= rag.MIN_SIMILARITY}
        found += bool(ids & set(row["expected"].split("|")))
    print(f"Right entry found: {found}/{len(answerable)}")


def full(rows, retriever):
    from dotenv import load_dotenv
    from groq import Groq

    load_dotenv(ROOT / ".env")
    client = Groq(api_key=os.environ["GROQ_API_KEY"], max_retries=8)
    model = rag.pick_model(client)
    print(f"Model: {model}\n")
    scores, times = {}, []
    with tempfile.TemporaryDirectory() as tmp:
        for row in rows:
            started = time.perf_counter()
            result = rag.route(row["question"], retriever, client, model, log=Path(tmp) / "log.json")
            times.append(time.perf_counter() - started)
            ok = result["route"] == EXPECTED_ROUTE[row["type"]]
            if ok and row["type"] == "answerable":
                ok = result["source"] in row["expected"].split("|")
            scores.setdefault(row["type"], []).append(ok)
            if not ok:
                print(f"MISS [{row['type']}] {row['question']} -> {result['route']} {result['source'] or ''}")
            time.sleep(2)  # stay inside the free API rate limit
    print()
    for kind, results in scores.items():
        print(f"{kind:<11}{sum(results)}/{len(results)}")
    total = [ok for results in scores.values() for ok in results]
    print(f"total      {sum(total)}/{len(total)} = {100 * sum(total) / len(total):.1f}%")
    print(f"median time per question {statistics.median(times):.2f}s (includes API retries)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval", action="store_true")
    parser.add_argument("--split", default="test", choices=["test", "tune"])
    args = parser.parse_args()
    rows = load(args.split)
    retriever = rag.Retriever(rag.load_knowledge_base())
    (retrieval if args.retrieval else full)(rows, retriever)


if __name__ == "__main__":
    main()

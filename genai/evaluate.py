"""Evaluate the GenAI layer on a small labelled question set.

1. Retrieval hit@k: is the expected source file among the top-k retrieved chunks?
   (no LLM needed, runs in seconds)
2. Tool-selection accuracy: did the agent call the expected tool?  (needs Ollama)

Run:  python genai/evaluate.py            (retrieval only)
      python genai/evaluate.py --agent    (retrieval + agent)
"""
import json
import sys
from pathlib import Path

import config
import retriever

QUESTIONS = [json.loads(l) for l in (Path(__file__).parent / "eval" / "questions.jsonl").read_text().splitlines() if l.strip()]


def eval_retrieval(k=config.TOP_K):
    rows = [q for q in QUESTIONS if "expected_source" in q]
    hits = 0
    for q in rows:
        sources = [src for src, _, _ in retriever.search(q["question"], k=k)]
        ok = q["expected_source"] in sources
        hits += ok
        print(f"{'HIT ' if ok else 'MISS'} {q['question']}  -> {sources}")
    print(f"\nRetrieval hit@{k}: {hits}/{len(rows)} = {hits/len(rows):.0%}\n")


def eval_agent():
    from agent import build_agent, ask
    agent = build_agent()
    correct = 0
    for i, q in enumerate(QUESTIONS):
        answer, used = ask(agent, q["question"], thread_id=f"eval-{i}")   # fresh memory each
        ok = q["expected_tool"] in used
        correct += ok
        print(f"{'OK  ' if ok else 'FAIL'} {q['question'][:60]}  tools={used}")
    print(f"\nTool-selection accuracy: {correct}/{len(QUESTIONS)} = {correct/len(QUESTIONS):.0%}")


if __name__ == "__main__":
    eval_retrieval()
    if "--agent" in sys.argv:
        eval_agent()

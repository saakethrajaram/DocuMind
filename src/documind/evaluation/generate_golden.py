"""Draft golden questions from random chunks with an LLM. YOU MUST REVIEW THE OUTPUT BY HAND.

The script verifies each evidence quote really appears in the source chunk, but it cannot verify
that the question is good or the reference answer is right. Edit, delete, and add unanswerable ones.

Usage: python -m documind.evaluation.generate_golden --n 60 --out eval/golden_draft.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re

from documind.config import get_settings
from documind.evaluation.metrics import covers
from documind.generation.llm import LLMClient
from documind.retrieval.hybrid import load_chunks

SYSTEM = """From the passage, write 1 question a financial analyst might ask that the passage answers.
Prefer numeric or comparison questions. Return JSON only:
{"question": "...", "reference_answer": "...", "evidence": ["<short VERBATIM quote (<=25 words) from the passage that contains the answer>"], "type": "factual|numeric|multi_hop"}
The question must be self-contained and name the company."""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--out", default="eval/golden_draft.jsonl")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    chunks = [c for c in load_chunks(get_settings().chunks_path) if len(c["text"].split()) > 150]
    random.Random(args.seed).shuffle(chunks)
    llm, kept = LLMClient(), 0
    with open(args.out, "w") as f:
        for c in chunks[: args.n * 2]:
            if kept >= args.n:
                break
            m = re.search(r"\{.*\}", llm.generate(SYSTEM, c["text"], max_tokens=400).text, re.S)
            try:
                d = json.loads(m.group(0))
            except (AttributeError, json.JSONDecodeError):
                continue
            if not d.get("evidence") or not all(covers(c["text"], e) for e in d["evidence"]):
                continue  # drop hallucinated evidence
            d |= {"id": f"q{kept:03d}", "filters": {"ticker": c["metadata"].get("ticker")}}
            f.write(json.dumps(d) + "\n")
            kept += 1
    print(f"Wrote {kept} draft questions to {args.out}. Now review them manually.")


if __name__ == "__main__":
    main()

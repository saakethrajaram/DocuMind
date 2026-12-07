"""LLM-as-judge with an explicit rubric. Judge with a different model than the generator if you can."""

from __future__ import annotations

import json
import re

from documind.generation.llm import LLMClient

JUDGE_SYSTEM = """You grade a question-answering system. Return JSON only:
{"correctness": 1-5, "faithfulness": 1-5, "reason": "<one sentence>"}
correctness: does the answer match the reference answer's facts and numbers? (5 = fully, 1 = wrong)
faithfulness: is every claim supported by the provided context? (5 = fully, 1 = invented claims)
If the reference says the question is unanswerable, a refusal is correct (5) and a confident answer is wrong (1)."""


def judge(llm: LLMClient, question: str, reference: str, answer: str, context: str) -> dict:
    user = f"Question: {question}\nReference answer: {reference}\nSystem answer: {answer}\nContext:\n{context[:6000]}"
    raw = llm.generate(JUDGE_SYSTEM, user, max_tokens=200).text
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
        return {"correctness": (int(d["correctness"]) - 1) / 4, "faithfulness": (int(d["faithfulness"]) - 1) / 4}
    except (KeyError, ValueError, json.JSONDecodeError):
        return {"correctness": None, "faithfulness": None}

"""Evaluate retrieval (and optionally generation) on a golden set; run ablations.

Golden format (JSONL): {"id","question","reference_answer","evidence":[snippets],"type","filters"?}
Questions with empty "evidence" are treated as unanswerable (skipped for retrieval metrics).

Examples:
  python -m documind.evaluation.run_eval --config hybrid+rerank --generate --out eval/results/latest.json
  python -m documind.evaluation.run_eval --config all --out eval/results/ablation.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from documind.evaluation.metrics import evidence_recall, hit_rate, percentile, reciprocal_rank
from documind.retrieval.hybrid import Retriever

CONFIGS = {
    "bm25": {"mode": "bm25", "rerank": False},
    "dense": {"mode": "dense", "rerank": False},
    "hybrid": {"mode": "hybrid", "rerank": False},
    "hybrid+rerank": {"mode": "hybrid", "rerank": True},
}


def load_golden(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def run_config(name: str, retriever: Retriever, golden: list[dict], k: int, generate: bool) -> dict:
    cfg = CONFIGS[name]
    rec, rr, hr, lat = [], [], [], []
    judged, tok_in, tok_out = [], 0, 0
    pipeline = judge_fn = None
    if generate:
        from documind.evaluation.judge import judge as judge_fn
        from documind.generation.rag import RAGPipeline, format_context

        pipeline = RAGPipeline(retriever)

    for q in golden:
        filters = q.get("filters")
        t0 = time.perf_counter()
        hits = retriever.retrieve(q["question"], k=k, filters=filters, **cfg)
        lat.append((time.perf_counter() - t0) * 1000)
        texts = [h.text for h in hits]
        if q.get("evidence"):
            rec.append(evidence_recall(texts, q["evidence"], k))
            rr.append(reciprocal_rank(texts, q["evidence"]))
            hr.append(hit_rate(texts, q["evidence"], k))
        if generate:
            a = pipeline.answer_from_hits(q["question"], hits)
            tok_in, tok_out = tok_in + a.input_tokens, tok_out + a.output_tokens
            judged.append(judge_fn(pipeline.llm, q["question"], q["reference_answer"], a.text, format_context(hits)))

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return round(sum(xs) / len(xs), 4) if xs else None

    metrics = {
        f"recall@{k}": mean(rec),
        "mrr": mean(rr),
        f"hit_rate@{k}": mean(hr),
        "retrieval_latency_p50_ms": round(percentile(lat, 50), 1),
        "retrieval_latency_p95_ms": round(percentile(lat, 95), 1),
    }
    if generate:
        metrics |= {
            "correctness": mean([j["correctness"] for j in judged]),
            "faithfulness": mean([j["faithfulness"] for j in judged]),
            "avg_input_tokens": round(tok_in / len(golden)),
            "avg_output_tokens": round(tok_out / len(golden)),
        }
    return {"config": name, "k": k, "n_questions": len(golden), "metrics": metrics}


def to_markdown(results: list[dict]) -> str:
    cols = list(results[0]["metrics"])
    lines = ["| config | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for r in results:
        lines.append(f"| {r['config']} | " + " | ".join(str(r["metrics"][c]) for c in cols) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="hybrid+rerank", choices=[*CONFIGS, "all"])
    ap.add_argument("--golden", default="eval/golden.jsonl")
    ap.add_argument("--chunks", default=None)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--generate", action="store_true", help="also run generation + LLM judge (costs API calls)")
    ap.add_argument("--out", default="eval/results/latest.json")
    args = ap.parse_args()

    golden = load_golden(Path(args.golden))[: args.limit]
    retriever = Retriever(args.chunks)
    names = list(CONFIGS) if args.config == "all" else [args.config]
    results = [run_config(n, retriever, golden, args.k, args.generate) for n in names]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    payload = results[0] if len(results) == 1 else {"results": results}
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(to_markdown(results))


if __name__ == "__main__":
    main()

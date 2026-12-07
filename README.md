<<<<<<< HEAD
# DocuMind: RAG + Agents over SEC 10-K Filings, with an Evaluation Harness

[![CI](https://github.com/YOUR_USERNAME/documind/actions/workflows/ci.yml/badge.svg)](https://github.com/YOUR_USERNAME/documind/actions)

> Ask questions about public-company annual reports and get **cited** answers. The point of this repo is not the chatbot. It is the **measurement**: every retrieval and prompting decision is backed by a number on a golden dataset, and CI blocks changes that make quality worse.

**Live demo:** _<link>_ · **Demo GIF:** _<add docs/demo.gif>_

## Results

Evaluated on a hand-reviewed golden set of **N questions** (factual, numeric, multi-hop, unanswerable) over **M** 10-K filings.

| Config | Recall@5 | MRR | Faithfulness | Correctness | p95 retrieval latency |
|---|---|---|---|---|---|
| BM25 only | _x_ | _x_ | – | – | _x ms_ |
| Dense only | _x_ | _x_ | – | – | _x ms_ |
| Hybrid (RRF) | _x_ | _x_ | – | – | _x ms_ |
| **Hybrid + reranker** | **_x_** | **_x_** | **_x_** | **_x_** | _x ms_ |

_Generate with `make ablate` then `make eval`. Paste real numbers. Add a short paragraph on what helped, what did not, and why._

## Architecture

```mermaid
flowchart LR
  A[SEC EDGAR 10-K HTML] --> B[Parse + table flattening]
  B --> C[Section-aware chunking]
  C --> D[Embeddings -> Qdrant]
  C --> E[BM25 index]
  Q[User question] --> F[FastAPI]
  F --> G{Agent router - LangGraph}
  G -->|rag| H[Hybrid retrieval + RRF]
  G -->|calc| H
  H --> I[Cross-encoder rerank]
  I --> J[LLM with citations]
  G -->|calc| K[Safe calculator]
  K --> J
  D --> H
  E --> H
  J --> R[Answer + sources]
```

## Quick start

```bash
git clone https://github.com/YOUR_USERNAME/documind && cd documind
cp .env.example .env            # add ANTHROPIC_API_KEY and your SEC_USER_AGENT
make install && make download && make index
make serve                      # http://localhost:8000/docs
```

```bash
curl -X POST localhost:8000/query -H 'content-type: application/json' \
  -d '{"question": "What was Apple total net sales in fiscal 2024?", "ticker": "AAPL"}'
```

Or with Docker: `docker compose -f docker/docker-compose.yml up --build`

## Evaluation

- **Golden set** (`eval/golden.jsonl`): drafted with `generate_golden.py`, then manually reviewed. Evidence is a verbatim snippet, so retrieval metrics survive re-chunking.
- **Retrieval:** Recall@k, MRR, hit rate. **Generation:** LLM-as-judge (correctness, faithfulness) with a written rubric. **System:** latency p50/p95, tokens per query.
- **CI gate:** `eval/thresholds.json` + `make ci-eval` fail the PR if retrieval quality regresses.

## Design decisions

| Decision | Why | Trade-off |
|---|---|---|
| Hybrid retrieval with RRF | Filings mix semantic text and exact tokens (line items, years) | Two indexes to maintain |
| Section-aware chunking + header prefix | Keeps "Item 7" context in each chunk | Depends on heading regex quality |
| Evidence-snippet relevance labels | Metrics survive chunk-size changes | Needs careful snippet selection |
| Whitelisted AST calculator | Never `eval` model output | Limited operators |
| Provider fallback (hosted -> Ollama) | Resilience, cost control | Local model quality is lower |
| Retrieved text treated as untrusted | Prompt-injection defense | Cannot fully eliminate risk |

## Limitations & future work

- Tables are flattened to text; a layout-aware parser (Docling) would improve numeric Qs.
- No streaming endpoint yet; no semantic cache; tracing (Langfuse) not wired.
- Judge model shares a family with the generator, which can bias scores.

## Project layout

```
src/documind/{ingestion,retrieval,generation,agents,api,evaluation}/
eval/        golden set, thresholds, CI fixtures, results
tests/       unit tests (chunking, fusion, metrics, calculator)
docker/      Dockerfile + compose (API + Qdrant)
```

## License
MIT
=======
# DocuMind
Most candidates' LLM projects are "chat with your PDF" demos built on a tutorial. Hiring managers have seen hundreds of them. What stands out is evidence that you can measure, improve, and ship an LLM system.
>>>>>>> 00a22e637719fc667a60499747d5385aa3978e1f

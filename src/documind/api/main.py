"""FastAPI service. Run: uvicorn documind.api.main:app --reload"""

from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from documind.config import get_settings
from documind.generation.rag import RAGPipeline
from documind.retrieval.hybrid import Retriever


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    k: int = Field(5, ge=1, le=20)
    ticker: str | None = Field(None, description="Restrict retrieval to one company, e.g. AAPL")
    agent: bool = Field(False, description="Use the LangGraph agent (routing + calculator)")


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]
    latency_ms: float
    steps: list[str] = []


class Feedback(BaseModel):
    question: str
    answer: str
    thumbs_up: bool
    comment: str | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.pipeline = RAGPipeline(Retriever())
    app.state.agent = None
    yield


app = FastAPI(title="DocuMind", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(app.state.pipeline.retriever.chunks)}


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    t0 = time.perf_counter()
    try:
        if req.agent:
            if app.state.agent is None:
                from documind.agents.graph import build_graph

                app.state.agent = build_graph(app.state.pipeline)
            out = app.state.agent.invoke({"question": req.question})
            text, sources, steps = out["answer"], out.get("sources", []), out.get("steps", [])
        else:
            filters = {"ticker": req.ticker.upper()} if req.ticker else None
            a = app.state.pipeline.answer(req.question, k=req.k, filters=filters)
            text, sources, steps = a.text, a.sources, []
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    return QueryResponse(answer=text, sources=sources, steps=steps, latency_ms=(time.perf_counter() - t0) * 1000)


@app.post("/feedback", status_code=202)
def feedback(fb: Feedback):
    path = get_settings().data_dir / "feedback.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": time.time(), **fb.model_dump()}) + "\n")
    return {"status": "recorded"}

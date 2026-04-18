"""
api/main.py
-----------
FastAPI backend exposing:
  POST /ingest  — trigger ingestion pipeline
  POST /query   — query the RAG agent
  DELETE /history — reset conversation history
  GET  /health  — liveness check
"""

import logging
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from ingestion.ingest import run_ingestion
from agent.rag_agent import RAGAgent

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Lifespan: initialize agent once at startup ────────────────────────────────
agent: Optional[RAGAgent] = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global agent
    logger.info("Initializing RAG agent...")
    agent = RAGAgent()
    logger.info("RAG agent ready.")
    yield
    logger.info("Shutting down.")

app = FastAPI(
    title="LLM Context-Optimization RAG Agent",
    description="Semantic querying over codebases and documentation via LangChain + Claude + Pinecone",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Request / Response models ─────────────────────────────────────────────────

class IngestRequest(BaseModel):
    code_dir: str = Field(..., description="Absolute path to code directory inside container")
    doc_dir:  Optional[str] = Field(None, description="Absolute path to docs directory inside container")

class IngestResponse(BaseModel):
    status:       str
    chunks_indexed: int
    duration_s:   float

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3, description="Natural language question about the codebase or docs")

class ChunkSource(BaseModel):
    source:    str
    file_type: str
    language:  str

class QueryResponse(BaseModel):
    answer:               str
    query_type:           str
    retrieval_latency_ms: float
    chunks_used:          int
    sources:              list[ChunkSource]
    total_latency_ms:     float

# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "agent_ready": agent is not None}


@app.post("/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest):
    """
    Trigger the ingestion pipeline synchronously.
    For large codebases, consider wrapping in a BackgroundTask.
    """
    t0 = time.perf_counter()
    try:
        total = run_ingestion(req.code_dir, req.doc_dir)
    except Exception as e:
        logger.exception("Ingestion failed")
        raise HTTPException(status_code=500, detail=str(e))
    duration = time.perf_counter() - t0
    return IngestResponse(
        status="success",
        chunks_indexed=total,
        duration_s=round(duration, 2),
    )


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    """
    Run a query through the RAG pipeline:
    classify → retrieve (Pinecone) → generate (Claude).
    """
    if agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    t0 = time.perf_counter()
    try:
        result = agent.query(req.query)
    except Exception as e:
        logger.exception("Query failed")
        raise HTTPException(status_code=500, detail=str(e))
    total_ms = (time.perf_counter() - t0) * 1000
    return QueryResponse(
        **result,
        total_latency_ms=round(total_ms, 2),
    )


@app.delete("/history")
def reset_history():
    """Reset multi-turn conversation history."""
    if agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    agent.reset_history()
    return {"status": "history cleared"}

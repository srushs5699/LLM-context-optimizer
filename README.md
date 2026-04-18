# LLM Context-Optimization Agent & Codebase RAG System

A production-grade Retrieval-Augmented Generation (RAG) agent for semantic querying across large codebases and API documentation, built with LangChain, Claude (Anthropic), Pinecone, and FastAPI.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                      FastAPI Backend                     │
│   POST /ingest       POST /query       DELETE /history   │
└────────────┬────────────────┬──────────────────────────-─┘
             │                │
    ┌────────▼──────┐  ┌──────▼───────────────────────────┐
    │  Ingestion    │  │         RAG Agent                 │
    │  Pipeline     │  │  1. classify_query (router)       │
    │               │  │  2. retrieve top-k (Pinecone)     │
    │  code files   │  │  3. generate answer (Claude)      │
    │  + PDF/docs   │  └──────────────────────────────────-┘
    │               │
    │  chunking     │
    │  embedding    │
    │  upsert       │
    └───────────────┘
```

## Stack

| Layer | Technology |
|---|---|
| LLM | Anthropic Claude (claude-sonnet-4-20250514) |
| Router | Claude Haiku (lightweight classification) |
| Embeddings | OpenAI text-embedding-3-small (1536-dim) |
| Vector DB | Pinecone (serverless, cosine similarity) |
| Orchestration | LangChain |
| API | FastAPI + Uvicorn |
| Containerization | Docker + docker-compose |
| Deployment | AWS EC2 |

---

## Quickstart

### 1. Clone and configure

```bash
git clone <your-repo>
cd rag-agent
cp .env.example .env
# Fill in your API keys in .env
```

### 2. Run with Docker

```bash
docker-compose up --build
```

### 3. Ingest your codebase

```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"code_dir": "/data/myrepo", "doc_dir": "/data/mydocs"}'
```

### 4. Query

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "How does the authentication middleware work?"}'
```

---

## Benchmarking

Run the token reduction benchmark after ingestion:

```bash
python -m benchmark.token_benchmark --code-dir /data/myrepo --doc-dir /data/mydocs
```

This compares tokens consumed by RAG (top-5 chunks) vs. naive full-corpus ingestion across 10 held-out queries.

---

## Deploy on AWS EC2

```bash
# On EC2 instance (Ubuntu 22.04)
sudo apt update && sudo apt install -y docker.io docker-compose
git clone <your-repo> && cd rag-agent
cp .env.example .env && nano .env   # add API keys
docker-compose up -d
```

---

## Project Structure

```
rag-agent/
├── ingestion/
│   └── ingest.py          # chunking + embedding + Pinecone upsert
├── agent/
│   ├── router.py          # query classification (code vs doc)
│   └── rag_agent.py       # retrieve + generate pipeline
├── api/
│   └── main.py            # FastAPI endpoints
├── benchmark/
│   └── token_benchmark.py # token reduction measurement
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

"""
benchmark/token_benchmark.py
-----------------------------
Measures token consumption:
  - Naive baseline: full file ingestion (all tokens from matched files)
  - RAG retrieval:  top-k chunks only

Prints per-query stats and aggregate reduction %.
Run AFTER ingestion is complete.
"""

import os
import json
import tiktoken
from pathlib import Path
from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from agent.router import classify_query

load_dotenv()

enc = tiktoken.get_encoding("cl100k_base")

TOP_K = 5

HELD_OUT_QUERIES = [
    "How does the chunking pipeline handle Python files differently from Markdown?",
    "Where is the Pinecone index initialized and what are its parameters?",
    "What does the query router return for an ambiguous query?",
    "How is multi-turn conversation history managed in the agent?",
    "What FastAPI endpoints are exposed and what do they accept?",
    "How are PDF files loaded during ingestion?",
    "What embedding model is used and what dimension does it produce?",
    "How is retrieval latency measured and reported?",
    "What happens if the Pinecone index already exists during ingestion?",
    "How does the context block get formatted before being sent to Claude?",
]


def count_tokens(text: str) -> int:
    return len(enc.encode(text))


def naive_baseline_tokens(code_dir: str, doc_dir: str) -> int:
    """Count total tokens across ALL files — simulates naive full-corpus ingestion."""
    total = 0
    for root in [code_dir, doc_dir]:
        if not root:
            continue
        for path in Path(root).rglob("*"):
            if path.suffix in {".py", ".js", ".ts", ".cpp", ".c", ".md", ".txt", ".rst"} and path.is_file():
                try:
                    text = path.read_text(encoding="utf-8", errors="ignore")
                    total += count_tokens(text)
                except Exception:
                    pass
    return total


def run_benchmark(code_dir: str, doc_dir: str = None):
    embeddings   = OpenAIEmbeddings(model="text-embedding-3-small")
    index_name   = os.environ["PINECONE_INDEX_NAME"]
    vectorstore  = PineconeVectorStore(index_name=index_name, embedding=embeddings)

    print("\n" + "="*70)
    print("TOKEN CONSUMPTION BENCHMARK")
    print("="*70)

    # Naive baseline: all tokens in corpus
    naive_total = naive_baseline_tokens(code_dir, doc_dir)
    print(f"\nNaive baseline (full corpus): {naive_total:,} tokens\n")

    results = []
    for query in HELD_OUT_QUERIES:
        query_type = classify_query(query)
        filter_dict = {"file_type": {"$eq": query_type.value}}
        docs = vectorstore.similarity_search(query=query, k=TOP_K, filter=filter_dict)
        rag_tokens = sum(count_tokens(d.page_content) for d in docs)
        reduction  = (1 - rag_tokens / naive_total) * 100 if naive_total > 0 else 0

        results.append({
            "query":       query,
            "query_type":  query_type.value,
            "rag_tokens":  rag_tokens,
            "reduction_%": round(reduction, 1),
        })

        print(f"  [{query_type.value:4s}] {query[:60]}")
        print(f"         RAG tokens: {rag_tokens:,}  |  Reduction vs baseline: {reduction:.1f}%\n")

    avg_reduction = sum(r["reduction_%"] for r in results) / len(results)
    avg_rag_tokens = sum(r["rag_tokens"] for r in results) / len(results)

    print("="*70)
    print(f"SUMMARY")
    print(f"  Queries tested:          {len(results)}")
    print(f"  Avg RAG tokens/query:    {avg_rag_tokens:,.0f}")
    print(f"  Naive baseline tokens:   {naive_total:,}")
    print(f"  Avg token reduction:     {avg_reduction:.1f}%")
    print("="*70)

    # Save JSON results
    out_path = Path("benchmark/results.json")
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({
            "naive_total_tokens": naive_total,
            "avg_reduction_pct":  round(avg_reduction, 1),
            "avg_rag_tokens":     round(avg_rag_tokens, 1),
            "queries":            results,
        }, f, indent=2)
    print(f"\nResults saved to {out_path}")
    return avg_reduction


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--code-dir", required=True)
    parser.add_argument("--doc-dir",  default=None)
    args = parser.parse_args()
    run_benchmark(args.code_dir, args.doc_dir)

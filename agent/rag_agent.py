"""
agent/rag_agent.py
------------------
Core RAG agent:
  1. Classifies query via router
  2. Retrieves top-k chunks from Pinecone (filtered by file_type)
  3. Generates answer with Claude claude-sonnet-4-20250514 using retrieved context
Supports multi-turn conversation history.
"""

import os
import time
import logging
from typing import List, Optional, Tuple

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.documents import Document
from anthropic import Anthropic

from agent.router import classify_query, QueryType

load_dotenv()
logger = logging.getLogger(__name__)

TOP_K = 5

SYSTEM_PROMPT = """You are an expert software engineer and technical documentation assistant.
You are given retrieved context chunks from a codebase and/or documentation.
Answer the user's question accurately and concisely using ONLY the provided context.
If the context is insufficient, say so clearly — do not hallucinate implementations.
When referencing code, cite the source file path from the metadata if available.
Format code blocks with appropriate language tags."""


def build_context_block(docs: List[Document]) -> str:
    """Format retrieved chunks into a structured context block for the prompt."""
    blocks = []
    for i, doc in enumerate(docs, 1):
        source    = doc.metadata.get("source", "unknown")
        file_type = doc.metadata.get("file_type", "unknown")
        language  = doc.metadata.get("language", "")
        header    = f"[Chunk {i} | {file_type} | {source}" + (f" | {language}" if language else "") + "]"
        blocks.append(f"{header}\n{doc.page_content}")
    return "\n\n---\n\n".join(blocks)


class RAGAgent:
    def __init__(self):
        self.embeddings   = OpenAIEmbeddings(model="text-embedding-3-small")
        self.index_name   = os.environ["PINECONE_INDEX_NAME"]
        self.vectorstore  = PineconeVectorStore(
            index_name=self.index_name,
            embedding=self.embeddings,
        )
        self.llm_client   = Anthropic()
        self.history: List[dict] = []   # multi-turn conversation history

    def retrieve(self, query: str, query_type: QueryType) -> Tuple[List[Document], float]:
        """
        Retrieve top-k chunks from Pinecone, filtered by file_type.
        Returns (docs, retrieval_latency_ms).
        """
        filter_dict = {"file_type": {"$eq": query_type.value}}
        t0 = time.perf_counter()
        docs = self.vectorstore.similarity_search(
            query=query,
            k=TOP_K,
            filter=filter_dict,
        )
        latency_ms = (time.perf_counter() - t0) * 1000
        logger.info(f"Retrieved {len(docs)} chunks in {latency_ms:.1f}ms (type={query_type.value})")
        return docs, latency_ms

    def generate(self, query: str, context: str) -> str:
        """Generate answer from Claude using retrieved context + conversation history."""
        # Build message list: history + current query with context
        messages = list(self.history)
        messages.append({
            "role": "user",
            "content": f"<context>\n{context}\n</context>\n\nQuestion: {query}",
        })

        response = self.llm_client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            messages=messages,
        )
        answer = response.content[0].text

        # Update multi-turn history (store clean query, not context-injected version)
        self.history.append({"role": "user",      "content": query})
        self.history.append({"role": "assistant",  "content": answer})

        return answer

    def query(self, user_query: str) -> dict:
        """
        Full pipeline: classify → retrieve → generate.
        Returns structured response dict.
        """
        # Step 1: classify
        query_type = classify_query(user_query)
        logger.info(f"Query classified as: {query_type.value}")

        # Step 2: retrieve
        docs, retrieval_latency_ms = self.retrieve(user_query, query_type)

        # Step 3: build context + generate
        context = build_context_block(docs)
        answer  = self.generate(user_query, context)

        return {
            "answer":              answer,
            "query_type":          query_type.value,
            "retrieval_latency_ms": round(retrieval_latency_ms, 2),
            "chunks_used":         len(docs),
            "sources": [
                {
                    "source":    d.metadata.get("source", "unknown"),
                    "file_type": d.metadata.get("file_type", "unknown"),
                    "language":  d.metadata.get("language", ""),
                }
                for d in docs
            ],
        }

    def reset_history(self) -> None:
        """Clear multi-turn conversation history."""
        self.history = []

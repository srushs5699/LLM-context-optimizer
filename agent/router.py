"""
agent/router.py
---------------
Classifies an incoming query as 'code' or 'doc' before retrieval,
so the vector search can be filtered to the relevant namespace.
Uses a lightweight Claude call (haiku-class) to avoid latency overhead.
"""

import os
import re
from enum import Enum
from dotenv import load_dotenv
from anthropic import Anthropic

load_dotenv()

client = Anthropic()

ROUTER_SYSTEM_PROMPT = """You are a query classification router for a codebase RAG system.
Classify the user query into exactly one of two categories:

- code  : questions about implementation, functions, classes, logic, bugs, algorithms, imports, API usage
- doc   : questions about concepts, architecture, setup, configuration, tutorials, explanations, requirements

Respond with ONLY the single word: code  OR  doc
No explanation. No punctuation. Just the word."""


class QueryType(str, Enum):
    CODE = "code"
    DOC  = "doc"


def classify_query(query: str) -> QueryType:
    """
    Classify query as 'code' or 'doc' using Claude.
    Falls back to 'doc' on any error.
    """
    try:
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=5,
            system=ROUTER_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": query}],
        )
        raw = response.content[0].text.strip().lower()
        # Robust extraction in case model adds extra whitespace
        match = re.search(r"\b(code|doc)\b", raw)
        if match:
            return QueryType(match.group(1))
    except Exception:
        pass
    return QueryType.DOC


if __name__ == "__main__":
    test_queries = [
        "How does the authentication middleware work?",
        "What is the architecture of the ingestion pipeline?",
        "Show me where the embedding batch size is configured",
        "How do I set up the project from scratch?",
        "Why is the chunker using CHUNK_OVERLAP = 64?",
    ]
    for q in test_queries:
        label = classify_query(q)
        print(f"[{label.value:4s}]  {q}")

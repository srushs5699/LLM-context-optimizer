"""
ingestion/ingest.py
-------------------
Crawls a GitHub repo (local clone or remote) + PDF/text docs,
chunks with recursive sentence-boundary splitting, embeds via
OpenAI text-embedding-3-small, and upserts into Pinecone.
"""

import os
import hashlib
import logging
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from tqdm import tqdm

from langchain_text_splitters import RecursiveCharacterTextSplitter, Language
from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    DirectoryLoader,
)
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────
CODE_EXTENSIONS = {
    ".py": Language.PYTHON,
    ".js": Language.JS,
    ".ts": Language.JS,
    ".cpp": Language.CPP,
    ".c": Language.C,
    ".java": Language.JAVA,
    ".go": Language.GO,
    ".rs": Language.RUST,
}
DOC_EXTENSIONS = {".md", ".txt", ".rst", ".pdf"}

CHUNK_SIZE = 512        # tokens
CHUNK_OVERLAP = 64
TOP_K = 5


def _hash_content(content: str) -> str:
    return hashlib.md5(content.encode()).hexdigest()


def load_code_files(root_dir: str) -> List[Document]:
    """Load all code files from a directory, tagging each with source metadata."""
    docs: List[Document] = []
    root = Path(root_dir)
    for path in root.rglob("*"):
        if path.suffix in CODE_EXTENSIONS and path.is_file():
            try:
                loader = TextLoader(str(path), encoding="utf-8", autodetect_encoding=True)
                loaded = loader.load()
                for doc in loaded:
                    doc.metadata["file_type"] = "code"
                    doc.metadata["language"] = path.suffix.lstrip(".")
                docs.extend(loaded)
            except Exception as e:
                logger.warning(f"Skipping {path}: {e}")
    logger.info(f"Loaded {len(docs)} code files from {root_dir}")
    return docs


def load_doc_files(root_dir: str) -> List[Document]:
    """Load markdown, text, rst, and PDF documentation files."""
    docs: List[Document] = []
    root = Path(root_dir)
    for path in root.rglob("*"):
        if path.suffix in DOC_EXTENSIONS and path.is_file():
            try:
                if path.suffix == ".pdf":
                    loader = PyPDFLoader(str(path))
                else:
                    loader = TextLoader(str(path), encoding="utf-8", autodetect_encoding=True)
                loaded = loader.load()
                for doc in loaded:
                    doc.metadata["file_type"] = "doc"
                docs.extend(loaded)
            except Exception as e:
                logger.warning(f"Skipping {path}: {e}")
    logger.info(f"Loaded {len(docs)} doc files from {root_dir}")
    return docs


def chunk_documents(docs: List[Document]) -> List[Document]:
    """
    Recursive sentence-boundary-aware chunking:
    - Code files: language-aware splitter preserving function/class boundaries
    - Doc files: recursive character splitter with sentence boundary awareness
    """
    chunked: List[Document] = []

    code_docs = [d for d in docs if d.metadata.get("file_type") == "code"]
    doc_docs  = [d for d in docs if d.metadata.get("file_type") == "doc"]

    # Code: language-aware splitting
    for doc in code_docs:
        lang_ext = "." + doc.metadata.get("language", "py")
        lang = CODE_EXTENSIONS.get(lang_ext, Language.PYTHON)
        splitter = RecursiveCharacterTextSplitter.from_language(
            language=lang,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )
        chunks = splitter.split_documents([doc])
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i
            chunk.metadata["chunk_id"] = _hash_content(chunk.page_content)
        chunked.extend(chunks)

    # Docs: sentence-boundary recursive splitter
    doc_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
    )
    doc_chunks = doc_splitter.split_documents(doc_docs)
    for i, chunk in enumerate(doc_chunks):
        chunk.metadata["chunk_index"] = i
        chunk.metadata["chunk_id"] = _hash_content(chunk.page_content)
    chunked.extend(doc_chunks)

    logger.info(f"Total chunks produced: {len(chunked)}")
    return chunked


def init_pinecone_index(index_name: str, dimension: int = 1536) -> None:
    """Create Pinecone index if it doesn't exist."""
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    existing = [idx.name for idx in pc.list_indexes()]
    if index_name not in existing:
        pc.create_index(
            name=index_name,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        logger.info(f"Created Pinecone index: {index_name}")
    else:
        logger.info(f"Using existing Pinecone index: {index_name}")


def upsert_to_pinecone(chunks: List[Document], batch_size: int = 100) -> PineconeVectorStore:
    """Embed chunks and upsert into Pinecone in batches."""
    index_name = os.environ["PINECONE_INDEX_NAME"]
    embeddings  = OpenAIEmbeddings(model="text-embedding-3-small")

    init_pinecone_index(index_name)

    logger.info(f"Upserting {len(chunks)} chunks to Pinecone in batches of {batch_size}...")
    vectorstore = None
    for i in tqdm(range(0, len(chunks), batch_size)):
        batch = chunks[i : i + batch_size]
        if vectorstore is None:
            vectorstore = PineconeVectorStore.from_documents(
                documents=batch,
                embedding=embeddings,
                index_name=index_name,
            )
        else:
            vectorstore.add_documents(batch)

    logger.info("Upsert complete.")
    return vectorstore


def run_ingestion(code_dir: str, doc_dir: Optional[str] = None) -> int:
    """
    Full ingestion pipeline.
    Returns total number of chunks indexed.
    """
    docs: List[Document] = []
    docs.extend(load_code_files(code_dir))
    if doc_dir:
        docs.extend(load_doc_files(doc_dir))

    chunks = chunk_documents(docs)
    upsert_to_pinecone(chunks)
    return len(chunks)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Ingest codebase + docs into Pinecone")
    parser.add_argument("--code-dir", required=True, help="Path to code directory")
    parser.add_argument("--doc-dir",  default=None,  help="Path to docs directory")
    args = parser.parse_args()
    total = run_ingestion(args.code_dir, args.doc_dir)
    print(f"\n✅ Ingestion complete. {total} chunks indexed.")

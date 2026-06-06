"""
ChromaDB vector store backed by sentence-transformers (local, no API cost).

Collection name: financial_filings
Persistent storage: data/chroma_db/

Metadata filters supported:
  ticker, form, fiscal_year, section
"""

import logging
from functools import lru_cache
from typing import Optional

import chromadb
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

from src.config import CHROMA_DIR, EMBED_MODEL

log = logging.getLogger(__name__)
COLLECTION_NAME = "financial_filings"


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Singleton sentence-transformers embedder (local, CPU)."""
    import os
    device = os.getenv("DEVICE", "cpu")
    log.info(f"Loading embedding model '{EMBED_MODEL}' on {device}")
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True},
    )


@lru_cache(maxsize=1)
def get_vectorstore() -> Chroma:
    """Return (or create) the persistent Chroma collection."""
    embeddings = get_embeddings()
    vs = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )
    log.info(f"Chroma collection '{COLLECTION_NAME}' ready at {CHROMA_DIR}")
    return vs


def ingest_documents(docs: list[Document], batch_size: int = 100) -> int:
    """
    Add *docs* to the vector store in batches.
    Returns total number of documents ingested.
    """
    vs = get_vectorstore()
    total = 0
    for i in range(0, len(docs), batch_size):
        batch = docs[i : i + batch_size]
        vs.add_documents(batch)
        total += len(batch)
        log.info(f"Ingested batch {i//batch_size + 1}: {total}/{len(docs)} docs")
    log.info(f"Ingestion complete. Total docs: {total}")
    return total


def retrieve(
    query: str,
    k: int = 6,
    filter_dict: Optional[dict] = None,
) -> list[Document]:
    """
    Similarity search with optional metadata filter.

    filter_dict examples:
        {"ticker": "MSFT"}
        {"ticker": {"$in": ["MSFT", "GOOGL"]}, "form": "10-K"}
    """
    vs = get_vectorstore()
    try:
        results = vs.similarity_search(query, k=k, filter=filter_dict)
        return results
    except Exception as e:
        log.warning(f"Retrieval failed (filter={filter_dict}): {e}")
        # Retry without filter
        return vs.similarity_search(query, k=k)


def collection_size() -> int:
    """Return the number of embeddings currently stored."""
    try:
        vs = get_vectorstore()
        return vs._collection.count()
    except Exception:
        return 0

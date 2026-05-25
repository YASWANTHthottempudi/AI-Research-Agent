import hashlib
import logging

import chromadb
from chromadb.utils import embedding_functions
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.agents.state import ResearchState
from src.config import settings
from src.models.schemas import SearchResult

logger = logging.getLogger(__name__)

CHUNK_SIZE = 512
CHUNK_OVERLAP = 64
COLLECTION_NAME = "research_chunks"
MIN_CONTENT_LENGTH = 50


def get_chroma_collection():
    client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )


def _chunk_text(text: str, metadata: dict) -> tuple[list[str], list[dict]]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
    )
    chunks = splitter.split_text(text)
    metas = [
        {**metadata, "chunk_index": i, "chunk_total": len(chunks)}
        for i in range(len(chunks))
    ]
    return chunks, metas


def extractor_node(state: ResearchState) -> ResearchState:
    collection = get_chroma_collection()
    results: list[SearchResult] = state["search_results"]
    all_chunk_ids: list[str] = []

    for result in results:
        if not result.content or len(result.content.strip()) < MIN_CONTENT_LENGTH:
            continue

        metadata = {
            "url": result.url,
            "title": result.title,
            "source": result.source,
            "score": result.score,
            "job_id": state["job_id"],
        }

        chunks, metas = _chunk_text(result.content, metadata)
        ids = [
            hashlib.md5(f"{result.url}::{i}".encode()).hexdigest()
            for i in range(len(chunks))
        ]

        collection.upsert(documents=chunks, metadatas=metas, ids=ids)
        all_chunk_ids.extend(ids)
        logger.info(f"[Extractor] {result.url[:60]} → {len(chunks)} chunks")

    logger.info(f"[Extractor] Total chunks stored: {len(all_chunk_ids)}")
    return {**state, "chunk_ids": all_chunk_ids, "status": "done"}
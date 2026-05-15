"""
Deduplication Node - Remove duplicates using ChromaDB persistent vector store.

Two-layer dedup strategy:
  Layer 1 (CROSS-DAY): Query ChromaDB for previously published articles.
  Layer 2 (SAME-DAY): Detect near-duplicate items within today's batch.

ChromaDB persists to disk so history survives across daily runs.
Uses OpenAI text-embedding-3-small for fast, high-quality embeddings.
"""
from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timezone

import chromadb
from openai import OpenAI
import numpy as np
from numpy.linalg import norm

from config import (
    DEDUP_SIMILARITY_THRESHOLD,
    CHROMA_PERSIST_DIR,
    CHROMA_COLLECTION_NAME,
    EMBEDDING_MODEL_NAME,
    EMBEDDING_DIMENSIONS,
    OPENAI_API_KEY,
)
from state import NewsletterState

logger = logging.getLogger(__name__)

_openai_client = None
_chroma_client = None


def _get_openai_client():
    global _openai_client
    if _openai_client is None:
        logger.info(f"Initializing OpenAI client for embeddings (model={EMBEDDING_MODEL_NAME})")
        _openai_client = OpenAI(api_key=OPENAI_API_KEY)
    return _openai_client


def _get_embeddings(texts: list[str]) -> list[list[float]]:
    """Get embeddings from OpenAI API. Handles batching automatically."""
    client = _get_openai_client()
    # OpenAI batch limit is 2048 texts; we'll never hit that with ~80 items
    response = client.embeddings.create(
        model=EMBEDDING_MODEL_NAME,
        input=texts,
        dimensions=EMBEDDING_DIMENSIONS,
    )
    return [item.embedding for item in response.data]


def _get_embedding(text: str) -> list[float]:
    """Get embedding for a single text."""
    return _get_embeddings([text])[0]


def _get_chroma_client():
    global _chroma_client
    if _chroma_client is None:
        logger.info(f"Initializing ChromaDB at: {CHROMA_PERSIST_DIR}")
        import os
        os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)
        try:
            _chroma_client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
        except Exception as e:
            logger.warning(f"ChromaDB init failed ({e}), resetting data directory...")
            import shutil
            shutil.rmtree(CHROMA_PERSIST_DIR, ignore_errors=True)
            os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)
            _chroma_client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
            logger.info("ChromaDB re-initialized with fresh directory")
    return _chroma_client


def _get_collection():
    client = _get_chroma_client()
    return client.get_or_create_collection(
        name=CHROMA_COLLECTION_NAME,
        metadata={"description": "Published newsletter articles for dedup"},
    )


def _make_text(item):
    return f"{item.get('title', '')} {item.get('raw_content', '')}"


def _make_id(item):
    key = item.get("url") or item.get("title", "")
    return hashlib.md5(key.encode()).hexdigest()


def deduplicate_items(state: NewsletterState) -> dict:
    """
    Two-layer dedup using ChromaDB.
    Layer 1: Check against persistent history (cross-day).
    Layer 2: Check within today's batch (same-day).
    """
    raw_items = state.get("raw_items", [])

    if not raw_items:
        logger.warning("No raw items to deduplicate")
        return {
            "deduped_items": [],
            "stats": {**state.get("stats", {}), "raw_count": 0, "deduped_count": 0},
        }

    logger.info(f"Deduplicating {len(raw_items)} items (threshold={DEDUP_SIMILARITY_THRESHOLD})")

    collection = _get_collection()
    history_count = collection.count()
    logger.info(f"ChromaDB history contains {history_count} previously published articles")

    # Generate embeddings for all new items via OpenAI API (single batch call)
    texts = [_make_text(item) for item in raw_items]
    logger.info(f"Generating embeddings for {len(texts)} items via OpenAI {EMBEDDING_MODEL_NAME}")
    embeddings = _get_embeddings(texts)

    # Layer 1: Cross-day dedup against history
    cross_day_dupes = 0
    survived_layer1 = []
    survived_embeddings = []

    if history_count > 0:
        for i, (item, embedding) in enumerate(zip(raw_items, embeddings)):
            results = collection.query(
                query_embeddings=[embedding],
                n_results=1,
                include=["distances", "metadatas"],
            )

            if results["distances"] and results["distances"][0]:
                distance = results["distances"][0][0]
                similarity = 1 - distance

                if similarity >= DEDUP_SIMILARITY_THRESHOLD:
                    prev_meta = results["metadatas"][0][0] if results["metadatas"][0] else {}
                    logger.info(
                        f"  X Cross-day dupe: '{item['title'][:60]}...' "
                        f"(sim={similarity:.3f}, prev_date={prev_meta.get('published_date', '?')})"
                    )
                    cross_day_dupes += 1
                    continue

            survived_layer1.append(item)
            survived_embeddings.append(embedding)
    else:
        logger.info("No history in ChromaDB - skipping cross-day check")
        survived_layer1 = raw_items
        survived_embeddings = embeddings

    logger.info(f"Layer 1 (cross-day): {len(raw_items)} -> {len(survived_layer1)} ({cross_day_dupes} history dupes)")

    # Layer 2: Same-day dedup within today's batch
    same_day_dupes = 0
    is_duplicate = [False] * len(survived_layer1)

    if len(survived_layer1) > 1:
        emb_array = np.array(survived_embeddings)
        norms_arr = norm(emb_array, axis=1, keepdims=True)
        norms_arr[norms_arr == 0] = 1
        emb_normalized = emb_array / norms_arr
        sim_matrix = emb_normalized @ emb_normalized.T

        for i in range(len(survived_layer1)):
            if is_duplicate[i]:
                continue
            for j in range(i + 1, len(survived_layer1)):
                if is_duplicate[j]:
                    continue
                if sim_matrix[i][j] >= DEDUP_SIMILARITY_THRESHOLD:
                    score_i = survived_layer1[i].get("score", 0)
                    score_j = survived_layer1[j].get("score", 0)
                    if score_i >= score_j:
                        is_duplicate[j] = True
                    else:
                        is_duplicate[i] = True
                        break

        same_day_dupes = sum(is_duplicate)

    deduped = [item for item, dup in zip(survived_layer1, is_duplicate) if not dup]
    total_removed = cross_day_dupes + same_day_dupes

    logger.info(
        f"Dedup complete: {len(raw_items)} -> {len(deduped)} total "
        f"({cross_day_dupes} history + {same_day_dupes} same-day = {total_removed} removed)"
    )

    return {
        "deduped_items": deduped,
        "stats": {
            **state.get("stats", {}),
            "raw_count": len(raw_items),
            "deduped_count": len(deduped),
            "duplicates_removed": total_removed,
            "cross_day_duplicates": cross_day_dupes,
            "same_day_duplicates": same_day_dupes,
            "history_size": history_count,
        },
    }


def archive_published_items(state: NewsletterState) -> dict:
    """
    After newsletter is generated, store all featured items in ChromaDB
    so future runs can detect them as duplicates.
    """
    classified_items = state.get("classified_items", [])
    run_date = state.get("run_date", datetime.now(timezone.utc).strftime("%Y-%m-%d"))

    if not classified_items:
        logger.warning("No items to archive")
        return {"stats": state.get("stats", {})}

    logger.info(f"Archiving {len(classified_items)} published items to ChromaDB")

    collection = _get_collection()

    ids = []
    documents = []
    texts_to_embed = []
    metadatas = []

    for item in classified_items:
        item_id = _make_id(item)

        existing = collection.get(ids=[item_id])
        if existing and existing["ids"]:
            continue

        text = _make_text(item)

        ids.append(item_id)
        documents.append(text[:5000])
        texts_to_embed.append(text)
        metadatas.append({
            "title": item.get("title", "")[:200],
            "url": item.get("url", ""),
            "source": item.get("source", ""),
            "category": item.get("category", ""),
            "published_date": run_date,
            "score": float(item.get("score", 0)),
        })

    if ids:
        # Batch embed all new items in a single API call
        embeddings_list = _get_embeddings(texts_to_embed)
        collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings_list,
            metadatas=metadatas,
        )
        logger.info(f"Archived {len(ids)} new items (total in DB: {collection.count()})")
    else:
        logger.info("All items already in archive")

    return {
        "stats": {
            **state.get("stats", {}),
            "archived_count": len(ids),
            "total_history": collection.count(),
        },
    }


def get_archive_stats():
    """Get statistics about the persistent archive."""
    try:
        collection = _get_collection()
        count = collection.count()

        if count > 0:
            sample = collection.peek(limit=min(count, 100))
            dates = [m.get("published_date", "") for m in sample.get("metadatas", []) if m]
            dates = sorted([d for d in dates if d])
            return {
                "total_articles": count,
                "earliest_date": dates[0] if dates else "unknown",
                "latest_date": dates[-1] if dates else "unknown",
                "status": "active",
            }
        return {"total_articles": 0, "status": "empty"}
    except Exception as e:
        return {"total_articles": 0, "status": f"error: {e}"}


def clear_archive():
    """Clear the entire archive."""
    try:
        client = _get_chroma_client()
        client.delete_collection(CHROMA_COLLECTION_NAME)
        logger.info("Archive cleared successfully")
        return {"status": "cleared"}
    except Exception as e:
        logger.error(f"Failed to clear archive: {e}")
        return {"status": f"error: {e}"}

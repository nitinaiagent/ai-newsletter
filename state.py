"""
LangGraph State Schema for the AI Newsletter Pipeline
"""
from __future__ import annotations

import operator
from dataclasses import dataclass, field
from datetime import datetime
from typing import Annotated, Literal
from langgraph.graph import MessagesState


# ─── Data Models ────────────────────────────────────────────

@dataclass
class NewsItem:
    """Normalized schema for a single news item from any source."""
    title: str
    url: str
    source: str                # e.g., "OpenAI Blog", "HackerNews", "Tavily"
    source_tier: str           # "authoritative", "news", "community", "search"
    published_at: str          # ISO format string
    raw_content: str           # snippet or summary text
    score: float = 0.0        # relevance score (0-1)
    category: str = "uncategorized"  # assigned by classifier
    embedding: list[float] = field(default_factory=list)
    is_duplicate: bool = False

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "url": self.url,
            "source": self.source,
            "source_tier": self.source_tier,
            "published_at": self.published_at,
            "raw_content": self.raw_content,
            "score": self.score,
            "category": self.category,
            "is_duplicate": self.is_duplicate,
        }


# ─── Custom reducer: merge lists ───────────────────────────

def merge_lists(a: list, b: list) -> list:
    """Reducer that merges two lists together."""
    return a + b


# ─── Graph State ────────────────────────────────────────────

from typing import TypedDict

class NewsletterState(TypedDict):
    """The state that flows through the LangGraph pipeline."""
    # Collected raw items from all sources (accumulates via reducer)
    raw_items: Annotated[list[dict], merge_lists]
    # Items after deduplication
    deduped_items: list[dict]
    # Items after classification
    classified_items: list[dict]
    # Final markdown newsletter
    newsletter_markdown: str
    # Metadata
    run_date: str
    errors: Annotated[list[str], merge_lists]
    stats: dict

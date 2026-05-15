"""
Collector Nodes — Fetch AI news from multiple sources in parallel.

Each collector returns a partial state update with `raw_items` list.
LangGraph's fan-out runs them concurrently, and the merge_lists reducer
accumulates all items into one list.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

import feedparser
import httpx
from tavily import TavilyClient

from config import (
    TAVILY_API_KEY,
    TAVILY_QUERIES,
    RSS_FEEDS,
    HN_MIN_SCORE,
    HN_MAX_ITEMS,
)
from state import NewsletterState

logger = logging.getLogger(__name__)

# ─── Helper ─────────────────────────────────────────────────

def _today_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _is_recent(date_str: str, max_days: int = 2) -> bool:
    """Check if a date string is within the last N days."""
    try:
        # Handle various date formats
        for fmt in ["%Y-%m-%dT%H:%M:%S", "%Y-%m-%d", "%a, %d %b %Y %H:%M:%S %z",
                     "%a, %d %b %Y %H:%M:%S GMT"]:
            try:
                dt = datetime.strptime(date_str[:25], fmt)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return (datetime.now(timezone.utc) - dt) < timedelta(days=max_days)
            except ValueError:
                continue
        return True  # If we can't parse, include it
    except Exception:
        return True


# ═══════════════════════════════════════════════════════════
# 1. TAVILY COLLECTOR — Web search for real-time AI news
# ═══════════════════════════════════════════════════════════

def collect_tavily(state: NewsletterState) -> dict:
    """
    Uses Tavily Search API to find the latest AI news across the web.
    Runs multiple themed queries to cover trending, policy, and releases.
    """
    items = []
    errors = []

    if not TAVILY_API_KEY:
        return {
            "raw_items": [],
            "errors": ["Tavily API key not configured — skipping Tavily collector"],
        }

    client = TavilyClient(api_key=TAVILY_API_KEY)

    for query_config in TAVILY_QUERIES:
        try:
            logger.info(f"Tavily search: {query_config['query']}")
            response = client.search(
                query=query_config["query"],
                search_depth="basic",
                max_results=5,
                include_answer=False,
                include_raw_content=False,
            )

            for result in response.get("results", []):
                items.append({
                    "title": result.get("title", "Untitled"),
                    "url": result.get("url", ""),
                    "source": f"Tavily ({query_config['category']})",
                    "source_tier": "search",
                    "published_at": result.get("published_date", _today_str()),
                    "raw_content": result.get("content", "")[:1000],
                    "score": result.get("score", 0.5),
                    "category": "uncategorized",
                    "is_duplicate": False,
                })

        except Exception as e:
            error_msg = f"Tavily query '{query_config['query']}' failed: {str(e)}"
            logger.error(error_msg)
            errors.append(error_msg)

    logger.info(f"Tavily collected {len(items)} items")
    return {"raw_items": items, "errors": errors}


# ═══════════════════════════════════════════════════════════
# 2. RSS COLLECTOR — AI blogs and news feeds
# ═══════════════════════════════════════════════════════════

def collect_rss(state: NewsletterState) -> dict:
    """
    Fetches and parses RSS feeds from AI company blogs and tech news sites.
    Filters to items published in the last 48 hours.
    """
    items = []
    errors = []

    for feed_config in RSS_FEEDS:
        try:
            logger.info(f"Fetching RSS: {feed_config['name']}")
            feed = feedparser.parse(feed_config["url"])

            if feed.bozo and not feed.entries:
                errors.append(f"RSS feed '{feed_config['name']}' returned errors")
                continue

            for entry in feed.entries[:10]:  # Cap per feed
                # Extract published date
                pub_date = ""
                if hasattr(entry, "published"):
                    pub_date = entry.published
                elif hasattr(entry, "updated"):
                    pub_date = entry.updated
                else:
                    pub_date = _today_str()

                # Filter for recent items only
                if not _is_recent(pub_date):
                    continue

                # Extract content
                content = ""
                if hasattr(entry, "summary"):
                    content = entry.summary
                elif hasattr(entry, "description"):
                    content = entry.description

                # Strip HTML tags (basic)
                import re
                content = re.sub(r"<[^>]+>", " ", content)
                content = re.sub(r"\s+", " ", content).strip()

                items.append({
                    "title": entry.get("title", "Untitled"),
                    "url": entry.get("link", ""),
                    "source": feed_config["name"],
                    "source_tier": feed_config["tier"],
                    "published_at": pub_date,
                    "raw_content": content[:1000],
                    "score": 0.7 if feed_config["tier"] == "authoritative" else 0.5,
                    "category": "uncategorized",
                    "is_duplicate": False,
                })

        except Exception as e:
            error_msg = f"RSS feed '{feed_config['name']}' failed: {str(e)}"
            logger.error(error_msg)
            errors.append(error_msg)

    logger.info(f"RSS collected {len(items)} items")
    return {"raw_items": items, "errors": errors}


# ═══════════════════════════════════════════════════════════
# 3. HACKERNEWS COLLECTOR — Community signal for AI topics
# ═══════════════════════════════════════════════════════════

HN_API_BASE = "https://hacker-news.firebaseio.com/v0"

# Keywords to filter HN stories for AI relevance
AI_KEYWORDS = {
    "ai", "artificial intelligence", "llm", "gpt", "claude", "gemini",
    "machine learning", "deep learning", "neural", "transformer",
    "openai", "anthropic", "deepmind", "meta ai", "hugging face",
    "diffusion", "language model", "chatbot", "copilot", "agent",
    "rag", "fine-tune", "fine-tuning", "embedding", "vector",
    "stable diffusion", "midjourney", "sora", "reasoning model",
    "agi", "alignment", "safety", "regulation",
}


def _is_ai_related(title: str) -> bool:
    """Check if a HN story title is related to AI."""
    title_lower = title.lower()
    return any(kw in title_lower for kw in AI_KEYWORDS)


def collect_hackernews(state: NewsletterState) -> dict:
    """
    Fetches top HackerNews stories and filters for AI-related items.
    Uses the official HN Firebase API (no auth needed).
    """
    items = []
    errors = []

    try:
        logger.info("Fetching HackerNews top stories")
        with httpx.Client(timeout=15) as client:
            # Get top story IDs
            resp = client.get(f"{HN_API_BASE}/topstories.json")
            resp.raise_for_status()
            story_ids = resp.json()[:HN_MAX_ITEMS]

            # Fetch each story's details
            for story_id in story_ids:
                try:
                    story_resp = client.get(f"{HN_API_BASE}/item/{story_id}.json")
                    story_resp.raise_for_status()
                    story = story_resp.json()

                    if not story or story.get("type") != "story":
                        continue

                    title = story.get("title", "")
                    score = story.get("score", 0)

                    # Filter: must be AI-related and have minimum score
                    if not _is_ai_related(title) or score < HN_MIN_SCORE:
                        continue

                    # Convert Unix timestamp
                    timestamp = story.get("time", 0)
                    pub_date = datetime.fromtimestamp(
                        timestamp, tz=timezone.utc
                    ).strftime("%Y-%m-%dT%H:%M:%S")

                    if not _is_recent(pub_date, max_days=2):
                        continue

                    items.append({
                        "title": title,
                        "url": story.get("url", f"https://news.ycombinator.com/item?id={story_id}"),
                        "source": "HackerNews",
                        "source_tier": "community",
                        "published_at": pub_date,
                        "raw_content": f"{title} (HN Score: {score}, Comments: {story.get('descendants', 0)})",
                        "score": min(score / 500, 1.0),  # Normalize score to 0-1
                        "category": "uncategorized",
                        "is_duplicate": False,
                    })

                except Exception as e:
                    continue  # Skip individual story failures silently

    except Exception as e:
        error_msg = f"HackerNews API failed: {str(e)}"
        logger.error(error_msg)
        errors.append(error_msg)

    logger.info(f"HackerNews collected {len(items)} AI-related items")
    return {"raw_items": items, "errors": errors}

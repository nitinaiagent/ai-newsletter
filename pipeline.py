"""
LangGraph Pipeline - The main newsletter generation graph.

Architecture:
    START -> [Tavily | RSS | HackerNews] (parallel)
          -> Deduplicate (ChromaDB)
          -> Classify (LLM)
          -> Format Newsletter
          -> Archive to ChromaDB
          -> END
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timezone

from langgraph.graph import StateGraph, START, END

from state import NewsletterState
from nodes.collectors import collect_tavily, collect_rss, collect_hackernews
from nodes.dedup import deduplicate_items, archive_published_items
from nodes.classifier import classify_items
from nodes.formatter import format_newsletter
from config import OUTPUT_DIR

logger = logging.getLogger(__name__)


def build_newsletter_graph():
    """
    Build and compile the newsletter generation graph.
    Fan-out for parallel collection, sequential for dedup/classify/format/archive.
    """
    graph = StateGraph(NewsletterState)

    # Add Nodes
    graph.add_node("collect_tavily", collect_tavily)
    graph.add_node("collect_rss", collect_rss)
    graph.add_node("collect_hackernews", collect_hackernews)
    graph.add_node("deduplicate", deduplicate_items)
    graph.add_node("classify", classify_items)
    graph.add_node("format", format_newsletter)
    graph.add_node("archive", archive_published_items)

    # Fan-out: START -> 3 collectors in parallel
    graph.add_edge(START, "collect_tavily")
    graph.add_edge(START, "collect_rss")
    graph.add_edge(START, "collect_hackernews")

    # Fan-in: All collectors -> deduplicate
    graph.add_edge("collect_tavily", "deduplicate")
    graph.add_edge("collect_rss", "deduplicate")
    graph.add_edge("collect_hackernews", "deduplicate")

    # Sequential: dedup -> classify -> format -> archive
    graph.add_edge("deduplicate", "classify")
    graph.add_edge("classify", "format")
    graph.add_edge("format", "archive")
    graph.add_edge("archive", END)

    return graph.compile()


def run_pipeline(save_output=True):
    """Execute the full newsletter pipeline and optionally save output."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    logger.info("=" * 60)
    logger.info("Starting AI Newsletter Pipeline")
    logger.info("=" * 60)

    graph = build_newsletter_graph()

    initial_state = {
        "raw_items": [],
        "deduped_items": [],
        "classified_items": [],
        "newsletter_markdown": "",
        "run_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "errors": [],
        "stats": {},
    }

    result = graph.invoke(initial_state)

    output_path = None
    if save_output and result.get("newsletter_markdown"):
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        date_str = result.get("run_date", "unknown")
        filename = f"newsletter_{date_str}.md"
        output_path = os.path.join(OUTPUT_DIR, filename)

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(result["newsletter_markdown"])

        logger.info(f"Newsletter saved to: {output_path}")

    stats = result.get("stats", {})
    errors = result.get("errors", [])

    logger.info("=" * 60)
    logger.info("Pipeline Complete!")
    logger.info(f"  Raw items collected:  {stats.get('raw_count', 'N/A')}")
    logger.info(f"  After dedup:          {stats.get('deduped_count', 'N/A')}")
    logger.info(f"    Cross-day dupes:    {stats.get('cross_day_duplicates', 'N/A')}")
    logger.info(f"    Same-day dupes:     {stats.get('same_day_duplicates', 'N/A')}")
    logger.info(f"  After classification: {stats.get('classified_count', 'N/A')}")
    logger.info(f"  Archived to ChromaDB: {stats.get('archived_count', 'N/A')}")
    logger.info(f"  Total history:        {stats.get('total_history', 'N/A')}")
    logger.info(f"  Errors:               {len(errors)}")
    logger.info("=" * 60)

    return {
        "newsletter_markdown": result.get("newsletter_markdown", ""),
        "stats": stats,
        "errors": errors,
        "output_path": output_path,
    }


if __name__ == "__main__":
    result = run_pipeline()
    if result["errors"]:
        print("\nWarnings during pipeline run:")
        for err in result["errors"]:
            print(f"  - {err}")
    if result["output_path"]:
        print(f"\nNewsletter saved to: {result['output_path']}")

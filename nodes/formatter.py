"""
Formatter Node — Assemble classified items into a polished Markdown newsletter.

Organizes items by category into sections, picks the top story,
and generates the final newsletter with proper formatting.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from collections import defaultdict

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from config import (
    LLM_PROVIDER,
    WRITER_MODEL,
    OPENAI_API_KEY,
    ANTHROPIC_API_KEY,
    NEWSLETTER_NAME,
    NEWSLETTER_TAGLINE,
    MAX_ITEMS_PER_SECTION,
)
from state import NewsletterState

logger = logging.getLogger(__name__)


def _format_date(date_str: str) -> str:
    """Convert various date formats to a readable format like 'May 14, 2026'."""
    if not date_str:
        return "Unknown date"
    for fmt in ["%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d",
                "%a, %d %b %Y %H:%M:%S %z", "%a, %d %b %Y %H:%M:%S GMT"]:
        try:
            dt = datetime.strptime(date_str[:25], fmt)
            return dt.strftime("%B %d, %Y")
        except ValueError:
            continue
    return date_str[:10]  # Fallback: return first 10 chars


# ─── Section Config ─────────────────────────────────────────

SECTIONS = {
    "research_models": {
        "emoji": "🧠",
        "title": "Research & Models",
        "description": "New models, papers, and technical breakthroughs",
    },
    "world_leaders_policy": {
        "emoji": "🌍",
        "title": "World Leaders & Policy",
        "description": "What governments and leaders are saying about AI",
    },
    "industry_moves": {
        "emoji": "💼",
        "title": "Industry Moves",
        "description": "Funding, acquisitions, and strategic plays",
    },
    "tools_frameworks": {
        "emoji": "🔧",
        "title": "Builder's Corner",
        "description": "Tools, frameworks, and resources for AI practitioners",
    },
}

# ─── Writer Prompt ──────────────────────────────────────────

WRITER_SYSTEM_PROMPT = """You are the editor of "The AI Pulse", a daily AI newsletter.
Given a list of news items for a section, write a concise, engaging summary.

Rules:
- Write 2-3 sentences per item — punchy and informative
- Include the source name and link in markdown format: [Source](url)
- Include the published date for each item in italics, e.g. *Published: May 14, 2026*
- Highlight WHY each item matters
- Use a professional but conversational tone
- Do NOT add any items that aren't in the provided list
- Return ONLY the formatted items, no extra text"""


def _get_writer_llm():
    """Get the LLM for newsletter writing."""
    if LLM_PROVIDER == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model=WRITER_MODEL,
            api_key=ANTHROPIC_API_KEY,
            temperature=0.3,
            max_tokens=2000,
        )
    else:
        return ChatOpenAI(
            model=WRITER_MODEL,
            api_key=OPENAI_API_KEY,
            temperature=0.3,
            max_tokens=2000,
        )


def _format_section_with_llm(llm, section_key: str, items: list[dict]) -> str:
    """Use LLM to write engaging summaries for a section's items."""
    section_info = SECTIONS[section_key]

    # Build items text for the LLM
    items_text = ""
    for i, item in enumerate(items[:MAX_ITEMS_PER_SECTION], 1):
        pub_date = _format_date(item.get("published_at", ""))
        items_text += f"""
Item {i}:
- Title: {item['title']}
- Source: {item['source']}
- Published: {pub_date}
- URL: {item['url']}
- Content: {item['raw_content'][:400]}
"""

    try:
        response = llm.invoke([
            SystemMessage(content=WRITER_SYSTEM_PROMPT),
            HumanMessage(content=f"Section: {section_info['title']}\n\nItems:\n{items_text}"),
        ])
        return response.content.strip()
    except Exception as e:
        logger.error(f"LLM writing failed for section {section_key}: {e}")
        # Fallback: simple formatting
        return _format_section_simple(items)


def _format_section_simple(items: list[dict]) -> str:
    """Simple fallback formatting without LLM."""
    lines = []
    for item in items[:MAX_ITEMS_PER_SECTION]:
        pub_date = _format_date(item.get("published_at", ""))
        lines.append(f"**[{item['title']}]({item['url']})** — {item['source']}")
        lines.append(f"*Published: {pub_date}*")
        if item.get("raw_content"):
            snippet = item["raw_content"][:200].strip()
            lines.append(f"  {snippet}...")
        lines.append("")
    return "\n".join(lines)


def format_newsletter(state: NewsletterState) -> dict:
    """
    Assemble the final newsletter in Markdown format.

    1. Pick the top story (highest relevance across all categories)
    2. Group remaining items by category
    3. Use LLM to write engaging summaries per section
    4. Assemble into final markdown
    """
    classified_items = state.get("classified_items", [])
    run_date = state.get("run_date", datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    stats = state.get("stats", {})

    if not classified_items:
        return {
            "newsletter_markdown": f"# {NEWSLETTER_NAME}\n\n*No AI news found for {run_date}*",
            "stats": stats,
        }

    logger.info(f"Formatting newsletter with {len(classified_items)} items")

    # ── Pick Top Story ───────────────────────────────────────
    sorted_items = sorted(classified_items, key=lambda x: x.get("score", 0), reverse=True)
    top_story = sorted_items[0]
    remaining = sorted_items[1:]

    # ── Group by Category ────────────────────────────────────
    by_category = defaultdict(list)
    for item in remaining:
        cat = item.get("category", "industry_moves")
        if cat in SECTIONS:
            by_category[cat].append(item)

    # ── Build Newsletter ─────────────────────────────────────
    date_display = datetime.strptime(run_date, "%Y-%m-%d").strftime("%B %d, %Y") if "-" in run_date else run_date

    md_parts = []

    # Header
    md_parts.append(f"# {NEWSLETTER_NAME}")
    md_parts.append(f"### {NEWSLETTER_TAGLINE}")
    md_parts.append(f"📅 **{date_display}**")
    md_parts.append("")
    md_parts.append("---")
    md_parts.append("")

    # Top Story
    top_date = _format_date(top_story.get("published_at", ""))
    md_parts.append("## 🚀 Top Story")
    md_parts.append("")
    md_parts.append(f"### [{top_story['title']}]({top_story['url']})")
    md_parts.append(f"*Source: {top_story['source']} | Published: {top_date}*")
    md_parts.append("")
    if top_story.get("raw_content"):
        md_parts.append(top_story["raw_content"][:500])
    md_parts.append("")
    md_parts.append("---")
    md_parts.append("")

    # Use LLM for section writing (if items exist)
    llm = None
    if any(by_category.values()):
        try:
            llm = _get_writer_llm()
        except Exception as e:
            logger.warning(f"Could not initialize writer LLM: {e}")

    # Sections
    for section_key, section_info in SECTIONS.items():
        items = by_category.get(section_key, [])
        if not items:
            continue

        md_parts.append(f"## {section_info['emoji']} {section_info['title']}")
        md_parts.append("")

        if llm:
            section_content = _format_section_with_llm(llm, section_key, items)
        else:
            section_content = _format_section_simple(items)

        md_parts.append(section_content)
        md_parts.append("")
        md_parts.append("---")
        md_parts.append("")

    # Footer
    md_parts.append("## 📊 Today's Stats")
    md_parts.append("")
    md_parts.append(f"- Sources scanned: {stats.get('raw_count', 'N/A')}")
    md_parts.append(f"- Duplicates removed: {stats.get('duplicates_removed', 'N/A')}")
    md_parts.append(f"- Items featured: {stats.get('classified_count', len(classified_items))}")
    md_parts.append("")
    md_parts.append("---")
    md_parts.append(f"*Generated by {NEWSLETTER_NAME} — Powered by LangGraph*")

    newsletter = "\n".join(md_parts)
    logger.info(f"Newsletter formatted: {len(newsletter)} characters")

    return {
        "newsletter_markdown": newsletter,
        "stats": {**stats, "newsletter_length": len(newsletter)},
    }

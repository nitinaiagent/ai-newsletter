"""
Classifier Node — Categorize news items using an LLM.

Each item is classified into one of the newsletter sections:
- top_story: The biggest AI news of the day
- research_models: New models, papers, benchmarks
- world_leaders_policy: Government policy, regulation, leader statements
- industry_moves: Funding, acquisitions, product launches
- tools_frameworks: Developer tools, open source, frameworks
- skip: Not relevant enough for the newsletter

Uses structured output (JSON mode) for reliable classification.
"""
from __future__ import annotations

import json
import logging
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from config import LLM_PROVIDER, CLASSIFIER_MODEL, OPENAI_API_KEY, ANTHROPIC_API_KEY
from state import NewsletterState

logger = logging.getLogger(__name__)

# ─── Classification Prompt ──────────────────────────────────

CLASSIFIER_SYSTEM_PROMPT = """You are an AI news classifier for a daily newsletter called "The AI Pulse".

Given a news item (title + content snippet), classify it into EXACTLY ONE category:

- "research_models": New AI model releases, research papers, benchmarks, technical breakthroughs
- "world_leaders_policy": Government officials, policy makers, world leaders discussing AI; AI regulation, laws, executive orders, EU AI Act, safety summits
- "industry_moves": Company funding rounds, acquisitions, major product launches, partnerships, business strategy
- "tools_frameworks": Developer tools, open-source releases, frameworks, SDKs, APIs, tutorials
- "skip": Not AI-related enough, too niche, clickbait, or low-quality

Also assign a relevance score from 0.0 to 1.0 where:
- 1.0 = Breaking, industry-shaping news
- 0.7-0.9 = Important, worth featuring
- 0.4-0.6 = Interesting but not critical
- 0.0-0.3 = Low relevance, likely skip

Respond with ONLY a JSON object: {"category": "...", "relevance": 0.X, "reason": "one line reason"}
"""


def _get_llm():
    """Get the LLM for classification based on provider config."""
    if LLM_PROVIDER == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model=CLASSIFIER_MODEL,
            api_key=ANTHROPIC_API_KEY,
            temperature=0,
            max_tokens=200,
        )
    else:
        return ChatOpenAI(
            model=CLASSIFIER_MODEL,
            api_key=OPENAI_API_KEY,
            temperature=0,
            max_tokens=200,
        )


def classify_items(state: NewsletterState) -> dict:
    """
    Classify each deduped item into newsletter categories using an LLM.
    Items classified as 'skip' are dropped.
    Remaining items are sorted by relevance within their category.
    """
    deduped_items = state.get("deduped_items", [])

    if not deduped_items:
        logger.warning("No items to classify")
        return {"classified_items": [], "stats": state.get("stats", {})}

    logger.info(f"Classifying {len(deduped_items)} items")
    llm = _get_llm()

    classified = []
    skipped = 0

    for item in deduped_items:
        try:
            # Build the classification prompt
            user_msg = f"""Title: {item['title']}
Source: {item['source']} ({item['source_tier']})
Content: {item['raw_content'][:500]}"""

            response = llm.invoke([
                SystemMessage(content=CLASSIFIER_SYSTEM_PROMPT),
                HumanMessage(content=user_msg),
            ])

            # Parse the JSON response
            response_text = response.content.strip()
            # Handle markdown code blocks
            if response_text.startswith("```"):
                response_text = response_text.split("```")[1]
                if response_text.startswith("json"):
                    response_text = response_text[4:]
                response_text = response_text.strip()

            result = json.loads(response_text)

            category = result.get("category", "skip")
            relevance = float(result.get("relevance", 0.5))

            if category == "skip" or relevance < 0.3:
                skipped += 1
                continue

            item["category"] = category
            item["score"] = relevance  # Override with LLM-assessed relevance
            classified.append(item)

        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse classifier response for '{item['title']}': {e}")
            # Keep the item with default category based on source
            item["category"] = "industry_moves"
            item["score"] = 0.5
            classified.append(item)
        except Exception as e:
            logger.error(f"Classification failed for '{item['title']}': {e}")
            item["category"] = "industry_moves"
            item["score"] = 0.4
            classified.append(item)

    # Sort by relevance within each category
    classified.sort(key=lambda x: x.get("score", 0), reverse=True)

    logger.info(f"Classification complete: {len(classified)} kept, {skipped} skipped")

    return {
        "classified_items": classified,
        "stats": {
            **state.get("stats", {}),
            "classified_count": len(classified),
            "skipped_count": skipped,
        },
    }

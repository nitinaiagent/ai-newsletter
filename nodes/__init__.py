# Lazy imports to avoid loading heavy libs (PyTorch, sentence-transformers) on module scan
def __getattr__(name):
    if name in ("collect_tavily", "collect_rss", "collect_hackernews"):
        from .collectors import collect_tavily, collect_rss, collect_hackernews
        return locals()[name]
    elif name in ("deduplicate_items", "archive_published_items", "get_archive_stats", "clear_archive"):
        from .dedup import deduplicate_items, archive_published_items, get_archive_stats, clear_archive
        return locals()[name]
    elif name == "classify_items":
        from .classifier import classify_items
        return classify_items
    elif name == "format_newsletter":
        from .formatter import format_newsletter
        return format_newsletter
    raise AttributeError(f"module 'nodes' has no attribute {name}")

__all__ = [
    "collect_tavily",
    "collect_rss",
    "collect_hackernews",
    "deduplicate_items",
    "archive_published_items",
    "get_archive_stats",
    "clear_archive",
    "classify_items",
    "format_newsletter",
]

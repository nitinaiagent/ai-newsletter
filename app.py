"""
Streamlit App - Manual trigger and viewer for The AI Pulse newsletter.
Run with: streamlit run app.py
"""
import os
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

import logging
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)

import streamlit as st
import glob
from datetime import datetime, timezone

st.set_page_config(
    page_title="The AI Pulse - Newsletter Generator",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Cache heavy imports so they only load ONCE across reruns ---
@st.cache_resource(show_spinner=False)
def _load_dedup_module():
    """Lazy-load the dedup module (triggers PyTorch/sentence-transformers load)."""
    from nodes.dedup import get_archive_stats, clear_archive, _get_collection
    return get_archive_stats, clear_archive, _get_collection

@st.cache_resource(show_spinner=False)
def _load_pipeline():
    """Lazy-load the pipeline builder."""
    from pipeline import build_newsletter_graph
    return build_newsletter_graph


st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .tagline { font-size: 1.1rem; color: #888; margin-top: -10px; }
    .stat-card {
        background: #f8f9fa; border-radius: 10px; padding: 15px;
        text-align: center; border: 1px solid #e9ecef;
    }
    .stat-number { font-size: 2rem; font-weight: 700; color: #667eea; }
    .stat-label { font-size: 0.85rem; color: #6c757d; }
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-header">🤖 The AI Pulse</p>', unsafe_allow_html=True)
st.markdown('<p class="tagline">Your daily dose of AI intelligence - Powered by LangGraph + ChromaDB</p>', unsafe_allow_html=True)
st.markdown("---")

# --- Sidebar ---
with st.sidebar:
    st.header("Settings")

    tavily_key = os.getenv("TAVILY_API_KEY", "")
    openai_key = os.getenv("OPENAI_API_KEY", "")

    if not tavily_key:
        tavily_key = st.text_input("Tavily API Key", type="password", help="Get one at tavily.com")
        if tavily_key:
            os.environ["TAVILY_API_KEY"] = tavily_key

    if not openai_key:
        openai_key = st.text_input("OpenAI API Key", type="password", help="For classification and writing")
        if openai_key:
            os.environ["OPENAI_API_KEY"] = openai_key

    st.markdown("---")
    st.subheader("Sources")
    use_tavily = st.checkbox("Tavily (Web Search)", value=True)
    use_rss = st.checkbox("RSS Feeds (AI Blogs)", value=True)
    use_hn = st.checkbox("HackerNews", value=True)

    st.markdown("---")
    st.subheader("Archive (ChromaDB)")
    try:
        get_archive_stats, clear_archive, _ = _load_dedup_module()
        archive_stats = get_archive_stats()
        if archive_stats["status"] == "active":
            st.metric("Articles in DB", archive_stats["total_articles"])
            st.caption(f"From {archive_stats['earliest_date']} to {archive_stats['latest_date']}")
        elif archive_stats["status"] == "empty":
            st.info("No articles archived yet")
        else:
            st.warning(f"Archive: {archive_stats['status']}")
        if st.button("Clear Archive", help="Reset dedup history"):
            clear_archive()
            st.success("Archive cleared!")
            st.rerun()
    except Exception as e:
        st.caption(f"Archive not available: {e}")

    st.markdown("---")
    st.caption("v1.0 - Collect > Dedup (ChromaDB) > Classify > Format > Archive")


# --- Main Tabs ---
tab_generate, tab_history, tab_archive, tab_arch = st.tabs([
    "Generate Newsletter", "Past Issues", "Archive Explorer", "Architecture"
])

# --- Tab 1: Generate ---
with tab_generate:
    col1, col2 = st.columns([3, 1])
    with col1:
        st.subheader("Generate Today's Newsletter")
        st.write("Run the full pipeline: collect > deduplicate (ChromaDB) > classify > format > archive.")
    with col2:
        today = datetime.now(timezone.utc).strftime("%B %d, %Y")
        st.metric("Date", today)

    if st.button("Generate Newsletter", type="primary", use_container_width=True):
        if not os.getenv("TAVILY_API_KEY") and use_tavily:
            st.error("Tavily API key required. Add it in the sidebar or set TAVILY_API_KEY env var.")
            st.stop()
        if not os.getenv("OPENAI_API_KEY") and not os.getenv("ANTHROPIC_API_KEY"):
            st.error("An LLM API key is required. Set OPENAI_API_KEY or ANTHROPIC_API_KEY.")
            st.stop()

        with st.spinner("Loading pipeline (first run may take a moment)..."):
            build_newsletter_graph = _load_pipeline()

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

        progress_bar = st.progress(0, text="Starting pipeline...")
        status_container = st.container()

        step_names = {
            "collect_tavily": ("Searching with Tavily...", 10),
            "collect_rss": ("Fetching RSS feeds...", 25),
            "collect_hackernews": ("Scanning HackerNews...", 35),
            "deduplicate": ("Checking ChromaDB for duplicates...", 50),
            "classify": ("Classifying items with AI...", 65),
            "format": ("Writing newsletter...", 80),
            "archive": ("Archiving to ChromaDB...", 95),
        }

        accumulated_state = {}
        all_stats = {}
        try:
            for event in graph.stream(initial_state, stream_mode="updates"):
                for node_name, node_output in event.items():
                    # Merge each node's output into accumulated state
                    accumulated_state.update(node_output)
                    if node_name in step_names:
                        label, pct = step_names[node_name]
                        progress_bar.progress(pct, text=label)
                        if node_name.startswith("collect_") and "raw_items" in node_output:
                            count = len(node_output["raw_items"])
                            with status_container:
                                st.info(f"{label} Found {count} items")
                        if node_name == "deduplicate" and "stats" in node_output:
                            s = node_output["stats"]
                            with status_container:
                                st.info(
                                    f"Dedup: {s.get('cross_day_duplicates', 0)} history dupes, "
                                    f"{s.get('same_day_duplicates', 0)} same-day dupes removed"
                                )
                    if "stats" in node_output:
                        all_stats.update(node_output["stats"])
            progress_bar.progress(100, text="Done!")
            final_state = accumulated_state
        except Exception as e:
            st.error(f"Pipeline failed: {str(e)}")
            st.exception(e)
            st.stop()

        st.markdown("---")

        # Stats row
        stats = all_stats
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            st.markdown(f'<div class="stat-card"><div class="stat-number">{stats.get("raw_count", "N/A")}</div><div class="stat-label">Collected</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="stat-card"><div class="stat-number">{stats.get("cross_day_duplicates", 0)}</div><div class="stat-label">History Dupes</div></div>', unsafe_allow_html=True)
        with c3:
            st.markdown(f'<div class="stat-card"><div class="stat-number">{stats.get("same_day_duplicates", 0)}</div><div class="stat-label">Same-Day Dupes</div></div>', unsafe_allow_html=True)
        with c4:
            st.markdown(f'<div class="stat-card"><div class="stat-number">{stats.get("classified_count", "N/A")}</div><div class="stat-label">Featured</div></div>', unsafe_allow_html=True)
        with c5:
            st.markdown(f'<div class="stat-card"><div class="stat-number">{stats.get("total_history", "N/A")}</div><div class="stat-label">In Archive</div></div>', unsafe_allow_html=True)

        st.markdown("---")

        if final_state and "newsletter_markdown" in final_state:
            newsletter_md = final_state["newsletter_markdown"]
            st.subheader("Newsletter Preview")
            st.markdown(newsletter_md)

            date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            output_dir = os.getenv("OUTPUT_DIR", "./output")
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, f"newsletter_{date_str}.md")
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(newsletter_md)

            st.success(f"Saved to {output_path} | Articles archived to ChromaDB for future dedup")
            st.download_button(
                label="Download Newsletter (.md)",
                data=newsletter_md,
                file_name=f"ai_pulse_{date_str}.md",
                mime="text/markdown",
            )

        if final_state and final_state.get("errors"):
            with st.expander("Warnings and Errors", expanded=False):
                for err in final_state["errors"]:
                    st.warning(err)

# --- Tab 2: History ---
with tab_history:
    st.subheader("Past Newsletter Issues")
    output_dir = os.getenv("OUTPUT_DIR", "./output")
    if os.path.exists(output_dir):
        files = sorted(glob.glob(os.path.join(output_dir, "newsletter_*.md")), reverse=True)
        if files:
            for filepath in files:
                filename = os.path.basename(filepath)
                date_part = filename.replace("newsletter_", "").replace(".md", "")
                with st.expander(f"Issue: {date_part}"):
                    with open(filepath, "r", encoding="utf-8") as f:
                        content = f.read()
                    st.markdown(content)
                    st.download_button(
                        label="Download",
                        data=content,
                        file_name=filename,
                        mime="text/markdown",
                        key=f"dl_{filename}",
                    )
        else:
            st.info("No past issues found. Generate your first newsletter!")
    else:
        st.info("No output directory found. Generate your first newsletter!")


# --- Tab 3: Archive Explorer ---
with tab_archive:
    st.subheader("ChromaDB Archive Explorer")
    st.write("Browse all articles in the persistent vector database. "
             "These will be detected as duplicates in future runs.")
    try:
        _, _, _get_collection = _load_dedup_module()
        collection = _get_collection()
        total = collection.count()
        if total > 0:
            st.metric("Total Archived Articles", total)
            page_size = st.slider("Articles per page", 10, 50, 20, key="archive_page_size")
            results = collection.peek(limit=min(total, page_size))
            if results and results.get("metadatas"):
                import pandas as pd
                rows = []
                for meta in results["metadatas"]:
                    rows.append({
                        "Title": meta.get("title", "N/A"),
                        "Source": meta.get("source", "N/A"),
                        "Category": meta.get("category", "N/A"),
                        "Date": meta.get("published_date", "N/A"),
                        "Score": meta.get("score", 0),
                        "URL": meta.get("url", ""),
                    })
                df = pd.DataFrame(rows).sort_values("Date", ascending=False)
                categories = ["All"] + sorted(df["Category"].unique().tolist())
                selected_cat = st.selectbox("Filter by category", categories)
                if selected_cat != "All":
                    df = df[df["Category"] == selected_cat]
                st.dataframe(df, use_container_width=True)
                st.caption(f"Showing {len(df)} of {total} archived articles")
        else:
            st.info("Archive is empty. Generate a newsletter to start building history.")
    except Exception as e:
        st.error(f"Could not connect to ChromaDB: {e}")


# --- Tab 4: Architecture ---
with tab_arch:
    st.subheader("Pipeline Architecture")
    st.code("""
START
  |---> Tavily Search (parallel)
  |---> RSS Feeds x9  (parallel)
  |---> HackerNews     (parallel)
  |
  v  (merge via reducer)
DEDUPLICATE (ChromaDB + sentence-transformers)
  Layer 1: Cross-day check vs persistent history
  Layer 2: Same-day check within today's batch
  |
  v
CLASSIFY (LLM - structured JSON)
  Categories: research | policy | industry | tools | skip
  |
  v
FORMAT (LLM writer + Markdown)
  |
  v
ARCHIVE (Store featured items in ChromaDB)
  Persists for future cross-day dedup
  |
  v
END (Save .md + Display in UI)
""", language="text")

    st.markdown("---")
    st.markdown("**How Dedup Works:**")
    st.markdown(
        "Every published article is stored as an embedding in ChromaDB. "
        "New articles are compared against this history using cosine similarity. "
        "If similarity exceeds the threshold (0.82), the article is dropped. "
        "Within each day's batch, near-duplicates from different sources are also "
        "detected and the higher-scored version is kept. "
        "The embedding model (all-MiniLM-L6-v2) runs locally with no API calls needed."
    )
    st.markdown("---")
    st.markdown("**Version Roadmap:**")
    st.markdown(
        "| Version | Features | Status |\n"
        "|---------|----------|--------|\n"
        "| **V1** | 3 collectors, ChromaDB dedup, classify, Streamlit UI, persistent archive | Current |\n"
        "| **V2** | Clustering, editor agent, WhatsApp delivery, HITL | Next |\n"
        "| **V3** | Paid newsletter, full source coverage, PostgreSQL | Planned |"
    )

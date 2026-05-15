"""
Configuration for AI Newsletter Pipeline v1
"""
import os
from dotenv import load_dotenv

load_dotenv()

# --- API Keys ---
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

# --- LLM Settings ---
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai")
CLASSIFIER_MODEL = os.getenv("CLASSIFIER_MODEL", "gpt-4o-mini")
WRITER_MODEL = os.getenv("WRITER_MODEL", "gpt-4o-mini")

# --- Source Configuration ---
RSS_FEEDS = [
    {"name": "OpenAI Blog", "url": "https://openai.com/blog/rss.xml", "tier": "authoritative"},
    {"name": "Anthropic News", "url": "https://www.anthropic.com/rss.xml", "tier": "authoritative"},
    {"name": "Google AI Blog", "url": "https://blog.google/technology/ai/rss/", "tier": "authoritative"},
    {"name": "Meta AI Blog", "url": "https://ai.meta.com/blog/rss/", "tier": "authoritative"},
    {"name": "Hugging Face Blog", "url": "https://huggingface.co/blog/feed.xml", "tier": "authoritative"},
    {"name": "MIT Tech Review AI", "url": "https://www.technologyreview.com/topic/artificial-intelligence/feed", "tier": "news"},
    {"name": "The Verge AI", "url": "https://www.theverge.com/rss/ai-artificial-intelligence/index.xml", "tier": "news"},
    {"name": "Ars Technica AI", "url": "https://feeds.arstechnica.com/arstechnica/technology-lab", "tier": "news"},
    {"name": "VentureBeat AI", "url": "https://venturebeat.com/category/ai/feed/", "tier": "news"},
]

TAVILY_QUERIES = [
    {"query": "latest AI artificial intelligence news today", "category": "trending"},
    {"query": "world leaders government AI policy regulation", "category": "policy"},
    {"query": "new AI model release launch announcement", "category": "releases"},
    {"query": "AI startup funding acquisition", "category": "industry"},
]

HN_MIN_SCORE = 50
HN_MAX_ITEMS = 30

# --- Newsletter Settings ---
NEWSLETTER_NAME = "The AI Pulse"
NEWSLETTER_TAGLINE = "Your daily dose of AI intelligence"
MAX_ITEMS_PER_SECTION = 5
DEDUP_SIMILARITY_THRESHOLD = 0.82

# --- ChromaDB / Vector Store Settings ---
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./data/chromadb")
CHROMA_COLLECTION_NAME = "published_articles"

# --- Embedding Settings ---
# Using OpenAI embeddings (text-embedding-3-small) instead of local sentence-transformers
# This eliminates the PyTorch/torchvision dependency and speeds up startup significantly
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
EMBEDDING_DIMENSIONS = int(os.getenv("EMBEDDING_DIMENSIONS", "512"))

# --- Output Settings ---
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "./output")

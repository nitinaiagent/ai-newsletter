# The AI Pulse — Daily AI Newsletter Generator

A LangGraph-powered pipeline that collects, deduplicates, classifies, and formats AI news into a daily newsletter.

## Version 1 Features

- **3 Parallel Collectors**: Tavily (web search), RSS feeds (9 AI blogs), HackerNews (community signal)
- **Smart Deduplication**: TF-IDF cosine similarity removes near-duplicate stories
- **LLM Classification**: Categorizes items into Research, Policy, Industry, Tools, or Skip
- **LLM Writer**: Generates engaging summaries per section
- **Streamlit UI**: Manual trigger with live progress, stats dashboard, and history viewer

## Quick Start

```bash
# 1. Clone and enter the project
cd ai_newsletter

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set up environment variables
cp .env.example .env
# Edit .env with your API keys

# 4. Run the Streamlit app
streamlit run app.py

# Or run via CLI
python pipeline.py
```

## Required API Keys

| Key | Purpose | Get it at |
|-----|---------|-----------|
| `TAVILY_API_KEY` | Web search for real-time AI news | [tavily.com](https://tavily.com) |
| `OPENAI_API_KEY` | Classification & newsletter writing | [platform.openai.com](https://platform.openai.com) |

## Project Structure

```
ai_newsletter/
├── app.py              # Streamlit UI
├── pipeline.py         # LangGraph pipeline (main entry point)
├── state.py            # State schema & data models
├── config.py           # Configuration & source lists
├── nodes/
│   ├── collectors.py   # Tavily, RSS, HackerNews collectors
│   ├── dedup.py        # TF-IDF deduplication
│   ├── classifier.py   # LLM-based classification
│   └── formatter.py    # Newsletter markdown formatter
├── requirements.txt
├── .env.example
└── output/             # Generated newsletters saved here
```

## Version Roadmap

- **V1** (current): 3 collectors → dedup → classify → Streamlit UI
- **V2** (next): Clustering, editor agent, WhatsApp delivery, human-in-the-loop
- **V3** (planned): Paid newsletter, PostgreSQL, full source coverage, scheduling

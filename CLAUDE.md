# Financial News RAG — Project Knowledge File
 
## What this project is
A RAG (Retrieval-Augmented Generation) system over live financial news. Users query natural language questions like "What's been happening with Nvidia this week?" and get a grounded, cited, sentiment-aware answer. The closest real-world analogy is Bloomberg Terminal AI features.
 
## Tech stack
| Layer | Tool |
|---|---|
| News source | NewsAPI (primary), Alpha Vantage or RSS as fallbacks |
| Storage | SQLite (raw articles + metadata) |
| Chunking | Paragraph-level (articles are short, no need for complex chunking) |
| Embeddings | OpenAI `text-embedding-3-small` or HuggingFace `bge-small` |
| Vector store | ChromaDB (local) |
| Sentiment | finBERT (HuggingFace) — financial-domain trained; fallback: VADER |
| LLM | Claude or GPT-4o via API |
| UI | Streamlit |
| Scheduler | APScheduler (auto re-ingest every few hours) |
| Environment | Local + Python venv (no cloud needed for v1) |
 
## Architecture (data flow)
```
NewsAPI / RSS
     ↓
Pull + clean articles
     ↓
SQLite (title, source, timestamp, ticker mentions, sector)
     ↓
Chunk → Embed → finBERT sentiment score
     ↓
ChromaDB (chunks + metadata + sentiment)
     ↓
User query → embed query → top-k vector retrieval
     ↓
LLM (retrieved chunks + sentiment + user question)
     ↓
Answer + cited sources + sentiment breakdown
     ↓
Streamlit UI
```
 
## Folder structure
```
financial-news-rag/
├── venv/
├── .env                  # API keys (never commit)
├── .env.example
├── .gitignore            # .env is listed here
├── requirements.txt
├── main.py               # CLI entry: `python main.py ingest` / `python main.py stats`
├── ingestion/
│   └── fetch.py          # NewsAPI pull, clean, SQLite store
├── pipeline/
│   ├── chunker.py
│   ├── embedder.py
│   ├── vector_store.py   # ChromaDB wrapper
│   └── retriever.py      # retrieve(query) → top-k chunks
├── sentiment/
│   └── scorer.py         # finBERT scoring on chunks
├── generation/
│   └── rag.py            # RAG prompt + LLM call + citation formatting
├── app.py                # Streamlit UI
└── articles.db           # SQLite (gitignored)
```
 
## 7-day build plan
 
| Day | Focus | Done-when |
|---|---|---|
| 1 | Setup + data ingestion | `python main.py stats` shows 50+ articles in SQLite |
| 2 | Embedding + vector store | `retrieve("What's happening with Nvidia?")` returns relevant chunks in terminal |
| 3 | LLM generation layer | Full RAG pipeline works end-to-end in a Python script with cited sources |
| 4 | Sentiment layer | Every retrieved chunk has a finBERT sentiment score in metadata |
| 5 | Streamlit UI | Non-technical person can use it; answer + sources + sentiment shown |
| 6 | Polish + hardening | Auto-scheduler, dedup, error handling, README with arch diagram + setup instructions |
| 7 | Buffer + launch | Demo video, GitHub push, LinkedIn post |
 
## Key constraints and gotchas
- **NewsAPI free tier**: 100 requests/day max — enough for a portfolio project, plan ingestion cadence accordingly
- **finBERT is slow locally** — if it's painful, swap for VADER on Day 4 and note finBERT as a planned improvement
- **Don't over-engineer the Streamlit UI** — it's easy to sink time into it; keep it clean and functional
- **Dedup is important** — articles will repeat across ingest runs; deduplicate by article ID or URL before embedding
- **Never push `.env` to GitHub** — double-check `.gitignore` before first push
## Interview talking points
> "I built a RAG system over live financial news with continuous ingestion, a finBERT sentiment layer on retrieved chunks, and a conversational interface."
 
Key points to hit:
- **Problem**: LLMs have stale knowledge; financial markets move daily
- **Solution**: RAG over live data — retrieve fresh relevant chunks before generating any answer
- **Differentiator**: Domain-specific sentiment (finBERT, not generic VADER) — understands financial language nuance
- **Engineering challenge**: Keeping the vector store fresh without re-embedding everything — solved with incremental ingest (dedup by article ID) and APScheduler
- **Production relevance**: This is essentially what Bloomberg Terminal AI features do
## Current status
- Day 1 in progress
- GitHub repo created, cloned locally
- Virtual environment set up
- Working on NewsAPI ingestion script → SQLite storage
## Decisions log
- Local over cloud for v1 (lower complexity, no cost)
- ChromaDB over Pinecone for v1 (local, no API needed)
- Paragraph-level chunking (articles are short, simpler than earnings transcripts)
- finBERT scored at ingest time (not at query time) — stored in metadata for fast retrieval
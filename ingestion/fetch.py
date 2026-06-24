"""NewsAPI ingestion: pull financial news articles and store them in SQLite."""
import os
import sqlite3
from datetime import datetime, timezone

import requests
from dotenv import load_dotenv

load_dotenv()

NEWSAPI_KEY = os.getenv("NEWSAPI_KEY")
NEWSAPI_URL = "https://newsapi.org/v2/everything"
DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "articles.db"
)

DEFAULT_QUERY = "stocks OR earnings OR markets OR \"Federal Reserve\" OR Nasdaq OR \"S&P 500\""


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS articles (
            url TEXT PRIMARY KEY,
            source TEXT,
            author TEXT,
            title TEXT,
            description TEXT,
            content TEXT,
            published_at TEXT,
            fetched_at TEXT
        )
        """
    )
    return conn


def fetch_articles(query=DEFAULT_QUERY, page_size=100, language="en"):
    if not NEWSAPI_KEY:
        raise RuntimeError("NEWSAPI_KEY not set — check your .env file")

    params = {
        "q": query,
        "language": language,
        "pageSize": page_size,
        "sortBy": "publishedAt",
        "apiKey": NEWSAPI_KEY,
    }
    response = requests.get(NEWSAPI_URL, params=params, timeout=15)
    response.raise_for_status()
    payload = response.json()
    if payload.get("status") != "ok":
        raise RuntimeError(f"NewsAPI error: {payload.get('message', 'unknown error')}")
    return payload.get("articles", [])


def store_articles(articles):
    conn = get_connection()
    fetched_at = datetime.now(timezone.utc).isoformat()
    inserted = 0
    for article in articles:
        url = article.get("url")
        if not url:
            continue
        source = (article.get("source") or {}).get("name")
        cursor = conn.execute(
            """
            INSERT OR IGNORE INTO articles
                (url, source, author, title, description, content, published_at, fetched_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                url,
                source,
                article.get("author"),
                article.get("title"),
                article.get("description"),
                article.get("content"),
                article.get("publishedAt"),
                fetched_at,
            ),
        )
        if cursor.rowcount:
            inserted += 1
    conn.commit()
    conn.close()
    return inserted


def run_ingest(query=None, page_size=100):
    articles = fetch_articles(query=query or DEFAULT_QUERY, page_size=page_size)
    inserted = store_articles(articles)
    return len(articles), inserted


def get_stats():
    conn = get_connection()
    total = conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
    by_source = conn.execute(
        "SELECT source, COUNT(*) FROM articles GROUP BY source ORDER BY COUNT(*) DESC"
    ).fetchall()
    latest = conn.execute("SELECT MAX(fetched_at) FROM articles").fetchone()[0]
    conn.close()
    return {"total": total, "by_source": by_source, "latest_fetch": latest}

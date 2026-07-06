"""Read articles from SQLite and split them into paragraph-level chunks."""
import hashlib
import os
import re
import sqlite3

DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "articles.db"
)

# NewsAPI free-tier truncates `content` and appends a "[+1234 chars]" marker.
_TRUNCATION_SUFFIX = re.compile(r"\s*\[\+\d+ chars\]\s*$")
_MIN_CHUNK_LENGTH = 20


def _clean(text):
    if not text:
        return ""
    return _TRUNCATION_SUFFIX.sub("", text).strip()


def _split_into_paragraphs(text):
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if len(paragraphs) <= 1:
        paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    return paragraphs


def _chunk_id(url, index):
    return hashlib.sha256(f"{url}::{index}".encode("utf-8")).hexdigest()[:16]


def fetch_all_articles():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT url, source, title, description, content, published_at FROM articles"
    ).fetchall()
    conn.close()
    return rows


def chunk_articles():
    """Returns a list of {id, text, metadata} dicts, one per paragraph-level chunk."""
    chunks = []
    for url, source, title, description, content, published_at in fetch_all_articles():
        body = "\n\n".join(p for p in (_clean(description), _clean(content)) if p)
        if not body:
            continue

        seen = set()
        index = 0
        for paragraph in _split_into_paragraphs(body):
            if paragraph in seen or len(paragraph) < _MIN_CHUNK_LENGTH:
                continue
            seen.add(paragraph)
            # Prepend the title so embeddings retain entity/company context
            # even when a chunk's paragraph text alone doesn't mention it.
            text = f"{title}\n\n{paragraph}" if title else paragraph
            chunks.append(
                {
                    "id": _chunk_id(url, index),
                    "text": text,
                    "metadata": {
                        "url": url,
                        "source": source or "",
                        "title": title or "",
                        "published_at": published_at or "",
                    },
                }
            )
            index += 1
    return chunks

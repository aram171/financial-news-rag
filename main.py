"""CLI entry point: `python main.py ingest` / `python main.py stats`"""
import argparse
import sys

from ingestion.fetch import get_stats, run_ingest
from pipeline.chunker import chunk_articles
from pipeline.embedder import embed_texts
from pipeline.retriever import retrieve
from pipeline.vector_store import VectorStore
from generation.rag import generate_answer
from sentiment.scorer import score_batch


def cmd_ingest(args):
    try:
        fetched, inserted = run_ingest(query=args.query, page_size=args.page_size)
    except Exception as exc:
        print(f"Ingest failed: {exc}", file=sys.stderr)
        sys.exit(1)
    print(f"Fetched {fetched} articles from NewsAPI, inserted {inserted} new rows into SQLite.")


def cmd_stats(args):
    stats = get_stats()
    print(f"Total articles in SQLite: {stats['total']}")
    print(f"Last fetch: {stats['latest_fetch'] or 'never'}")
    if stats["by_source"]:
        print("\nBy source:")
        for source, count in stats["by_source"]:
            print(f"  {source or 'unknown'}: {count}")


def cmd_embed(args):
    chunks = chunk_articles()
    if not chunks:
        print("No chunks to embed — run `python main.py ingest` first.")
        return

    store = VectorStore()
    existing = store.existing_ids([c["id"] for c in chunks])
    new_chunks = [c for c in chunks if c["id"] not in existing]
    if not new_chunks:
        print(f"All {len(chunks)} chunks are already indexed in ChromaDB. Nothing to do.")
        return

    print(f"Scoring sentiment on {len(new_chunks)} chunks (loading finBERT — takes ~30s on first run)...")
    sentiments = score_batch([c["text"] for c in new_chunks])
    for chunk, sentiment in zip(new_chunks, sentiments):
        chunk["metadata"]["sentiment_label"] = sentiment["label"]
        chunk["metadata"]["sentiment_score"] = sentiment["score"]

    try:
        vectors = embed_texts([c["text"] for c in new_chunks])
    except Exception as exc:
        print(f"Embedding failed: {exc}", file=sys.stderr)
        sys.exit(1)

    store.upsert(new_chunks, vectors)
    print(
        f"Embedded {len(new_chunks)} new chunks with sentiment "
        f"({len(chunks)} total chunks, {len(existing)} already indexed)."
    )


def cmd_retrieve(args):
    try:
        results = retrieve(args.query, top_k=args.top_k)
    except Exception as exc:
        print(f"Retrieve failed: {exc}", file=sys.stderr)
        sys.exit(1)

    if not results:
        print("No results — have you run `python main.py embed` yet?")
        return

    for i, chunk in enumerate(results, start=1):
        sentiment = chunk.get("sentiment_label")
        score = chunk.get("sentiment_score")
        sentiment_str = f" | {sentiment} ({score:.2f})" if sentiment else ""
        print(f"\n[{i}] {chunk['title']} ({chunk['source']}) — distance={chunk['distance']:.4f}{sentiment_str}")
        print(f"    {chunk['url']}")
        print(f"    {chunk['text'][:300]}")


def cmd_rescore(args):
    """Backfill finBERT sentiment onto chunks that are already in ChromaDB."""
    store = VectorStore()
    all_items = store.get_all()
    ids = all_items.get("ids") or []
    if not ids:
        print("ChromaDB is empty — run `python main.py embed` first.")
        return

    documents = all_items["documents"]
    embeddings = all_items["embeddings"]
    metadatas = all_items["metadatas"]

    print(f"Rescoring {len(ids)} chunks (loading finBERT — takes ~30s on first run)...")
    sentiments = score_batch(documents)
    for meta, sentiment in zip(metadatas, sentiments):
        meta["sentiment_label"] = sentiment["label"]
        meta["sentiment_score"] = sentiment["score"]

    store.upsert_raw(ids, embeddings, documents, metadatas)
    counts = {}
    for s in sentiments:
        counts[s["label"]] = counts.get(s["label"], 0) + 1
    breakdown = ", ".join(f"{v} {k}" for k, v in counts.items())
    print(f"Rescored {len(ids)} chunks — {breakdown}.")


def cmd_ask(args):
    try:
        answer, sources = generate_answer(args.query, k=args.top_k)
    except Exception as exc:
        print(f"Generation failed: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"\n{answer}\n")
    if sources:
        print("Sources:")
        for s in sources:
            date_str = f" ({s['published_at']})" if s["published_at"] else ""
            print(f"  [{s['index']}] {s['title'] or 'No title'} — {s['source'] or 'Unknown'}{date_str}")
            if s["url"]:
                print(f"       {s['url']}")


def main():
    parser = argparse.ArgumentParser(description="Financial News RAG CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Pull articles from NewsAPI into SQLite")
    ingest_parser.add_argument("--query", default=None, help="NewsAPI search query")
    ingest_parser.add_argument(
        "--page-size", type=int, default=100, help="Number of articles to fetch (max 100)"
    )
    ingest_parser.set_defaults(func=cmd_ingest)

    stats_parser = subparsers.add_parser("stats", help="Show SQLite ingestion stats")
    stats_parser.set_defaults(func=cmd_stats)

    embed_parser = subparsers.add_parser(
        "embed", help="Chunk articles, embed new chunks, and index them into ChromaDB"
    )
    embed_parser.set_defaults(func=cmd_embed)

    rescore_parser = subparsers.add_parser(
        "rescore", help="Backfill finBERT sentiment scores onto already-embedded chunks"
    )
    rescore_parser.set_defaults(func=cmd_rescore)

    retrieve_parser = subparsers.add_parser(
        "retrieve", help="Query the vector store and print the top-k matching chunks"
    )
    retrieve_parser.add_argument("query", help="Natural language query")
    retrieve_parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to return")
    retrieve_parser.set_defaults(func=cmd_retrieve)

    ask_parser = subparsers.add_parser("ask", help="Ask a question and get a cited RAG answer")
    ask_parser.add_argument("query", help="Natural language question")
    ask_parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve")
    ask_parser.set_defaults(func=cmd_ask)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

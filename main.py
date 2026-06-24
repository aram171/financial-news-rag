"""CLI entry point: `python main.py ingest` / `python main.py stats`"""
import argparse
import sys

from ingestion.fetch import get_stats, run_ingest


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

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

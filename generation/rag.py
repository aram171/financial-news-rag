"""RAG generation layer: retrieve → prompt → LLM → cited answer."""
import os

from openai import OpenAI

from pipeline.retriever import retrieve

_client = None


def _get_client():
    global _client
    if _client is None:
        _client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    return _client


def _sentiment_tag(chunk):
    label = chunk.get("sentiment_label")
    score = chunk.get("sentiment_score")
    if not label:
        return ""
    score_str = f" {score:.2f}" if score is not None else ""
    return f" [sentiment: {label}{score_str}]"


def _aggregate_sentiment(chunks):
    counts = {"positive": 0, "negative": 0, "neutral": 0}
    for chunk in chunks:
        label = chunk.get("sentiment_label")
        if label in counts:
            counts[label] += 1
    scored = [v for v in counts.values() if v > 0]
    if not scored:
        return ""
    parts = [f"{v} {k}" for k, v in counts.items() if v > 0]
    return "Sentiment across retrieved sources: " + ", ".join(parts) + "."


def build_context(chunks):
    """Format retrieved chunks into a numbered context block with sentiment tags."""
    lines = []
    for i, chunk in enumerate(chunks, start=1):
        source = chunk.get("source") or "Unknown"
        published = chunk.get("published_at", "")[:10] if chunk.get("published_at") else ""
        date_str = f", {published}" if published else ""
        sentiment = _sentiment_tag(chunk)
        lines.append(f'[{i}] Source: {source}{date_str}{sentiment}\n"{chunk["text"].strip()}"')
    return "\n\n".join(lines)


def build_prompt(query, context, sentiment_summary=""):
    system = (
        "You are a financial news analyst. Answer the user's question using ONLY the "
        "provided context articles. Cite each claim with the source number in brackets "
        "(e.g. [1], [2]). Each source may carry a sentiment tag (positive/negative/neutral) "
        "reflecting market tone — reference it when relevant to the question. "
        "If the context does not contain enough information to answer the question, "
        "say so explicitly — do not guess or use outside knowledge."
    )
    sentiment_line = f"\n\n{sentiment_summary}" if sentiment_summary else ""
    user = f"Context articles:\n\n{context}{sentiment_line}\n\n---\n\nQuestion: {query}"
    return system, user


def generate_answer(query, k=5):
    """
    Full RAG pipeline: retrieve → prompt → LLM.
    Returns (answer_text, sources_list).
    sources_list entries: {index, title, source, url, published_at}
    """
    chunks = retrieve(query, top_k=k)
    if not chunks:
        return (
            "I couldn't find any relevant articles in the knowledge base. "
            "Try running `python main.py ingest` and `python main.py embed` first.",
            [],
        )

    context = build_context(chunks)
    sentiment_summary = _aggregate_sentiment(chunks)
    system_prompt, user_prompt = build_prompt(query, context, sentiment_summary)

    response = _get_client().chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
    )

    answer = response.choices[0].message.content.strip()

    sources = [
        {
            "index": i,
            "title": chunk.get("title"),
            "source": chunk.get("source"),
            "url": chunk.get("url"),
            "published_at": chunk.get("published_at", "")[:10] if chunk.get("published_at") else "",
        }
        for i, chunk in enumerate(chunks, start=1)
    ]

    return answer, sources

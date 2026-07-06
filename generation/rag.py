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


def build_context(chunks):
    """Format retrieved chunks into a numbered context block."""
    lines = []
    for i, chunk in enumerate(chunks, start=1):
        source = chunk.get("source") or "Unknown"
        published = chunk.get("published_at", "")[:10] if chunk.get("published_at") else ""
        date_str = f", {published}" if published else ""
        lines.append(f'[{i}] Source: {source}{date_str}\n"{chunk["text"].strip()}"')
    return "\n\n".join(lines)


def build_prompt(query, context):
    system = (
        "You are a financial news analyst. Answer the user's question using ONLY the "
        "provided context articles. Cite each claim with the source number in brackets "
        "(e.g. [1], [2]). If the context does not contain enough information to answer "
        "the question, say so explicitly — do not guess or use outside knowledge."
    )
    user = f"Context articles:\n\n{context}\n\n---\n\nQuestion: {query}"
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
    system_prompt, user_prompt = build_prompt(query, context)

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
